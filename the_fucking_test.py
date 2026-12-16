import ast, random
from dataclasses import dataclass, field
from typing import Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. Primitives and tree nodes
# ============================================================
@dataclass(frozen=True)
class Primitive:
    """One operator/variable in the expression language."""
    name: str
    arity: int
    fn: Callable | None = None       # None for leaves (arity 0)


@dataclass
class ExprNode:
    """A hard, discrete expression tree node."""
    prim: Primitive
    children: list["ExprNode"] = field(default_factory=list)

    def __post_init__(self):
        assert len(self.children) == self.prim.arity, \
            f"{self.prim.name} expects {self.prim.arity} children"

    def flatten_postorder(self):
        """Children before parent; root is last.
        Returns (nodes, edges) where edges are (parent_idx, child_idx)."""
        nodes, edges = [], []

        def visit(node):
            child_idxs = [visit(c) for c in node.children]
            my_idx = len(nodes)
            nodes.append(node)
            edges.extend((my_idx, ci) for ci in child_idxs)
            return my_idx

        visit(self)
        return nodes, edges

    def to_infix_string(self) -> str:
        if self.prim.arity == 0:
            return self.prim.name
        if self.prim.arity == 1:
            return f"{self.prim.name}({self.children[0].to_infix_string()})"
        left, right = (c.to_infix_string() for c in self.children)
        return f"({left} {self.prim.name} {right})"


# ============================================================
# 2. Infix parser (uses Python's ast)
# ============================================================
_BINARY_OPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Pow: "**"}
_UNARY_OPS  = {ast.USub: "-", ast.UAdd: "+"}


def parse_infix_expression(source: str, primitives: Sequence[Primitive]) -> ExprNode:
    """Parse Python-style infix like 'sin(x) + x * x' into an ExprNode tree."""
    by_name = {p.name: p for p in primitives}
    ast_root = ast.parse(source, mode="eval").body

    def convert(node) -> ExprNode:
        if isinstance(node, ast.Constant):
            raise ValueError("numeric literals are not allowed; use a constant primitive")
        if isinstance(node, ast.Name):
            if node.id not in by_name:
                raise ValueError(f"unknown name: {node.id}")
            return ExprNode(by_name[node.id])
        if isinstance(node, ast.BinOp):
            op_name = _BINARY_OPS[type(node.op)]
            return ExprNode(by_name[op_name],
                            [convert(node.left), convert(node.right)])
        if isinstance(node, ast.UnaryOp):
            op_name = _UNARY_OPS[type(node.op)]
            operand = convert(node.operand)
            # no dedicated unary minus in the primitive set -> reuse binary "-"
            return ExprNode(by_name[op_name], [operand, operand]) \
                if by_name[op_name].arity == 2 else ExprNode(by_name[op_name], [operand])
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("only named function calls supported")
            fn_name = node.func.id
            if fn_name not in by_name:
                raise ValueError(f"unknown function: {fn_name}")
            return ExprNode(by_name[fn_name], [convert(a) for a in node.args])
        raise ValueError(f"unsupported expression: {ast.dump(node)}")

    return convert(ast_root)


# ============================================================
# 3. Differentiable "soft" tree  (the DGP representation)
# ============================================================
class SoftTreeModel(nn.Module):
    """
    Continuous relaxation of an ExprNode tree.

    Each node has:
      - node_logits: soft choice of WHICH primitive it is (softmax over prims)
      - child_logits: soft choice of WHO its children are (softmax over earlier nodes)
    The forward pass mixes all valid primitives by their softmax weights.
    After training, argmax/sample the distributions to recover a discrete tree.
    """

    def __init__(self, tree: ExprNode, primitives: Sequence[Primitive], initial_constant: float = 1.0):
        super().__init__()
        self.primitives = list(primitives)
        self.n_prims = len(self.primitives)

        nodes, edges = tree.flatten_postorder()
        self.n_nodes = len(nodes)
        self.node_arities = [n.prim.arity for n in nodes]
        self.max_arity = max(self.node_arities) if self.node_arities else 0

        # valid_prims[i, k] = True iff primitive k has the right arity for node i
        valid_prims = torch.zeros(self.n_nodes, self.n_prims, dtype=torch.bool)
        for i, arity in enumerate(self.node_arities):
            valid_prims[i] = torch.tensor([p.arity == arity for p in self.primitives])
        self.register_buffer("valid_prims", valid_prims)

        # child_mask[i, slot, j] = True means node i's `slot` CANNOT use node j as child
        # post-order => only earlier indices j < i are legal children
        child_mask = torch.ones(self.n_nodes, max(1, self.max_arity),
                                self.n_nodes, dtype=torch.bool)
        for i in range(self.n_nodes):
            child_mask[i, :, :i] = False
            if self.node_arities[i] == 0:
                child_mask[i, :, :] = True          # leaves have no children
        self.register_buffer("child_mask", child_mask)

        # parent pointers for decode
        self.parent_of = [-1] * self.n_nodes
        for p, c in edges:
            self.parent_of[c] = p

        # ---- trainable parameters ----
        self.node_logits = nn.Parameter(torch.randn(self.n_nodes, self.n_prims)) # node_mat N (n_nodes × n_prims)
        self.child_logits = nn.Parameter(torch.randn(self.n_nodes, self.max_arity, self.n_nodes)) # adj_mat AA (n_nodes × n_nodes)
        self.constant_value = nn.Parameter(torch.tensor(float(initial_constant)))

    # ---- probability distributions ----
    def primitive_probabilities(self):
        return F.softmax(
            self.node_logits.masked_fill(~self.valid_prims, float("-inf")), dim=-1)

    def child_probabilities(self):
        if self.child_logits is None:
            return None
        return F.softmax(
            self.child_logits.masked_fill(self.child_mask, float("-inf")), dim=-1)

    # ---- differentiable forward pass ----
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        prim_probs = self.primitive_probabilities()
        child_probs = self.child_probabilities()
        values = []

        for i in range(self.n_nodes):
            arity = self.node_arities[i]

            if arity == 0:
                # leaf: soft mix of the arity-0 primitives ("x" and "c")
                out = torch.zeros_like(x)
                for k, p in enumerate(self.primitives):
                    if p.arity != 0:
                        continue
                    leaf_value = x if p.name == "x" else self.constant_value
                    out = out + prim_probs[i, k] * leaf_value
                values.append(out)
                continue

            # gather one soft child per slot
            args = []
            for slot in range(arity):
                weights = child_probs[i, slot, :i]
                weights = weights / (weights.sum() + 1e-9)
                child_value = (weights.unsqueeze(-1) * torch.stack(values)).sum(0)
                args.append(child_value)

            # soft mix over all primitives of this arity
            out = torch.zeros_like(x)
            for k, p in enumerate(self.primitives):
                if p.arity == arity:
                    out = out + prim_probs[i, k] * p.fn(*args)
            values.append(out)

        return values[-1]              # root is last in post-order

    # ---- decoding ----
    def _children_lists(self):
        children = [[] for _ in range(self.n_nodes)]
        for child, parent in enumerate(self.parent_of):
            if parent >= 0:
                children[parent].append(child)
        return children

    def decode_argmax(self) -> str:
        """Deterministic decode: pick the most likely primitive at each node."""
        prim_probs = self.primitive_probabilities()
        picks = [prim_probs[i].argmax().item() for i in range(self.n_nodes)]
        children = self._children_lists()

        def build(i):
            return ExprNode(self.primitives[picks[i]], [build(c) for c in children[i]])
        return build(self.n_nodes - 1).to_infix_string()

    def decode_sample(self) -> str:
        """Stochastic decode: sample each node's primitive from its distribution."""
        prim_probs = self.primitive_probabilities()
        picks = [torch.multinomial(prim_probs[i], 1).item()
                 for i in range(self.n_nodes)]
        children = self._children_lists()

        def build(i):
            return ExprNode(self.primitives[picks[i]], [build(c) for c in children[i]])
        return build(self.n_nodes - 1).to_infix_string()


# ============================================================
# 4. Fit a fixed tree's soft weights (gradient step)
# ============================================================
def fit_fixed_tree(expression: str, primitives: Sequence[Primitive],
                   x, y, epochs=1500, lr=0.05, verbose=True):
    """Build a SoftTreeModel for `expression` and train it with MSE."""
    tree = parse_infix_expression(expression, primitives)
    model = SoftTreeModel(tree, primitives)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    for epoch in range(epochs):
        loss = loss_fn(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if verbose and epoch % 400 == 0:
            print(f"epoch {epoch:4d}  loss {loss.item():.6f}")
    return model


# ============================================================
# 5. Diversification + search (the missing DGP loop)
# ============================================================
def evaluate_hard_tree(tree: ExprNode, x: torch.Tensor,
                       constant_value: float = 1.0) -> torch.Tensor:
    """Evaluate a discrete ExprNode tree on x."""
    if tree.prim.arity == 0:
        if tree.prim.name == "x":
            return x
        if tree.prim.name == "c":
            return torch.full_like(x, constant_value)
        raise ValueError(tree.prim.name)
    args = [evaluate_hard_tree(c, x, constant_value) for c in tree.children]
    return tree.prim.fn(*args)


def random_tree(primitives: Sequence[Primitive], n_nodes: int) -> ExprNode:
    """Random valid tree with approximately `n_nodes` nodes."""
    leaves = [p for p in primitives if p.arity == 0]
    operators = [p for p in primitives if p.arity > 0]

    def grow(budget: int) -> ExprNode:
        if budget <= 1 or not operators:
            return ExprNode(random.choice(leaves))
        if budget == 2:
            unary = [p for p in operators if p.arity == 1]
            if unary:
                return ExprNode(random.choice(unary),
                                [ExprNode(random.choice(leaves))])
            return ExprNode(random.choice(leaves))
        op = random.choice(operators)
        if op.arity == 1:
            return ExprNode(op, [grow(budget - 1)])
        left_budget = random.randint(1, budget - 2)
        return ExprNode(op, [grow(left_budget), grow(budget - 1 - left_budget)])

    return grow(n_nodes)


def diversify(model: SoftTreeModel, x, y, n_samples: int = 20):
    """Sample `n_samples` discrete trees from a trained SoftTreeModel and score them.
    This is the DGP `diversification` step: stochastic decode + evaluation."""
    best_mse = float("inf")
    best_expression = None

    for _ in range(n_samples):
        expression = model.decode_sample()
        try:
            hard_tree = parse_infix_expression(expression, model.primitives)
            with torch.no_grad():
                prediction = evaluate_hard_tree(hard_tree, x,
                                                model.constant_value.item())
            mse = ((prediction - y) ** 2).mean().item()
            if mse < best_mse:
                best_mse, best_expression = mse, expression
        except Exception:
            continue

    return best_mse, best_expression


def search_expressions(primitives: Sequence[Primitive], x, y, *,
                       n_nodes: int = 15, rounds: int = 100,
                       epochs_per_round: int = 300, n_samples: int = 20):
    """Outer DGP loop: random tree -> gradient fit -> diversify -> keep best."""
    best = (float("inf"), None)

    for round_idx in range(rounds):
        tree = random_tree(primitives, n_nodes)
        model = SoftTreeModel(tree, primitives)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
        loss_fn = nn.MSELoss()

        for _ in range(epochs_per_round):
            loss = loss_fn(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        mse, expression = diversify(model, x, y, n_samples=n_samples)
        if expression is not None and mse < best[0]:
            best = (mse, expression)
            print(f"\nround {round_idx:3d}  new best  mse={mse:.6f}  {expression}")
        else:
            print('.', end='', flush=True)

    return best


import numpy as np
from pysr import PySRRegressor

# ============================================================
# 6. Demo
# ============================================================
if __name__ == "__main__":
    random.seed(0)
    torch.manual_seed(0)

    primitives = [
        Primitive("x", 0),
        Primitive("c", 0),
        Primitive("+", 2, lambda a, b: a + b),
        Primitive("-", 2, lambda a, b: a - b),
        Primitive("*", 2, lambda a, b: a * b),
        Primitive("sin", 1, torch.sin),
    ]

    # multi-dimensional
    # n_samples, n_features = 2000, 10
    # X = torch.empty(n_samples, n_features).uniform_(-2, 2)   # torch.rand-like
    # y = X[:, 0] ** 2 + X[:, 3] * X[:, 7] + torch.sin(X[:, 5])

    # single-dimensional
    X = torch.linspace(-10, 10, 2000)
    y = torch.sin(X) ** 2 + X ** 5 + X
    # XXX x⁵ - x³·sin²(x) VS exact
    # reason: On [-10, 10]: x⁵ ranges up to 100000; sin² ≤ 1; x ≤ 10.
    #          MSE is computed on raw values, so the x⁵ term contributes ~10⁸ to the sum of squares, 
    #          sin² contributes ~2000 — a factor of ~50,000. 
    #          The gradient w.r.t. the sin branch is ~10⁻⁵ of the gradient w.r.t. the x⁵ branch. 
    #          The model spends all its capacity fitting x⁵ and ignores sin² entirely

    # ---- (b) search from scratch (DGP loop) ----
    print("\n=== search from scratch ===")
    mse, expression = search_expressions(primitives, X, y, n_nodes=15, rounds=50, epochs_per_round=200, n_samples=1000)
    print("BEST:", mse, expression)

    # ------------------------------------------
    
    y_np = y.detach().cpu().numpy()
    X_np = X.detach().cpu().numpy()
    if X_np.ndim == 1: X_np = X_np.reshape(-1, 1)

    model = PySRRegressor(
        niterations=100,
        binary_operators=["+", "-", "*"],
        unary_operators=["sin"],
        maxsize=25,
        model_selection="best",
        progress=True,
    )
    model.fit(X_np, y_np)

    print(model.sympy())          # best equation
    print(model.equations[["complexity", "loss", "equation"]])
