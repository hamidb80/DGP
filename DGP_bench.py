import ast
import random
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **kw):
        return x


# ============================================================
# 1. Primitives and ExprNode
# ============================================================
@dataclass(frozen=True)
class Primitive:
    name: str
    arity: int
    fn: Optional[Callable] = None


@dataclass
class ExprNode:
    prim: Primitive
    children: list = field(default_factory=list)

    def __post_init__(self):
        assert len(self.children) == self.prim.arity, (
            f"{self.prim.name} expects {self.prim.arity} children")

    def flatten_postorder(self):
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
# 2. Infix parser
# ============================================================
_BINARY_OPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*",
               ast.Div: "/", ast.Pow: "**"}
_UNARY_OPS = {ast.USub: "-", ast.UAdd: "+"}


def parse_infix_expression(source: str,
                           primitives: Sequence[Primitive]) -> ExprNode:
    by_name = {p.name: p for p in primitives}
    ast_root = ast.parse(source, mode="eval").body

    def convert(node):
        if isinstance(node, ast.Constant):
            raise ValueError("numeric literals not allowed; use a constant primitive")
        if isinstance(node, ast.Name):
            if node.id not in by_name:
                raise ValueError(f"unknown name: {node.id}")
            return ExprNode(by_name[node.id])
        if isinstance(node, ast.BinOp):
            op = _BINARY_OPS[type(node.op)]
            return ExprNode(by_name[op], [convert(node.left), convert(node.right)])
        if isinstance(node, ast.UnaryOp):
            op = _UNARY_OPS[type(node.op)]
            operand = convert(node.operand)
            if by_name[op].arity == 2:
                return ExprNode(by_name[op], [operand, operand])
            return ExprNode(by_name[op], [operand])
        if isinstance(node, ast.Call):
            fn = node.func.id
            return ExprNode(by_name[fn], [convert(a) for a in node.args])
        raise ValueError(f"unsupported expression: {ast.dump(node)}")

    return convert(ast_root)


# ============================================================
# 3. SoftTreeModel
# ============================================================
class SoftTreeModel(nn.Module):
    """
    Soft relaxation of an ExprNode tree.

    Per node i:
      node_logits[i, k]        - soft choice of primitive k at node i
      child_logits[i, slot, j] - soft choice of child j for slot `slot` of node i

    Topology is NOT frozen: training updates child_logits, and decoding
    uses them (with validity repair) to recover a discrete tree.
    """

    def __init__(self, tree: ExprNode, primitives: Sequence[Primitive],
                 initial_constant: float = 1.0):
        super().__init__()
        self.primitives = list(primitives)
        self.n_prims = len(self.primitives)
        self.max_arity = max((p.arity for p in self.primitives), default=0)

        nodes, _ = tree.flatten_postorder()
        self.n_nodes = len(nodes)

        # child_mask[i, slot, j] = True  -> j CANNOT be child of i (post-order)
        child_mask = torch.ones(self.n_nodes, max(1, self.max_arity),
                                self.n_nodes, dtype=torch.bool)
        for i in range(self.n_nodes):
            child_mask[i, :, :i] = False
        self.register_buffer("child_mask", child_mask)

        self.node_logits = nn.Parameter(
            torch.randn(self.n_nodes, self.n_prims) * 0.1)
        self.child_logits = nn.Parameter(
            torch.randn(self.n_nodes, max(1, self.max_arity),
                        self.n_nodes) * 0.1)
        self.constant_value = nn.Parameter(torch.tensor(float(initial_constant)))

    # ---- probabilities ----
    def primitive_probabilities(self, temperature: float = 1.0):
        return F.softmax(self.node_logits / temperature, dim=-1)

    def child_probabilities(self, temperature: float = 1.0):
        logits = self.child_logits / temperature
        masked = logits.masked_fill(self.child_mask, float("-inf"))
        probs = F.softmax(masked, dim=-1)
        # node 0 has no valid children -> softmax of all -inf is NaN.
        return torch.nan_to_num(probs, nan=0.0)

    # ---- leaf value ----
    def _leaf_value(self, prim: Primitive, x: torch.Tensor):
        n = x.shape[0]
        if prim.name == "c":
            return self.constant_value.expand(n)
        if prim.name.startswith("x_"):
            idx = int(prim.name[2:])
            if x.dim() == 1:
                if idx != 0:
                    raise ValueError(f"x_{idx} invalid for 1D input")
                return x
            return x[:, idx]
        raise ValueError(prim.name)

    # ---- differentiable forward ----
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, device, dtype = x.shape[0], x.device, x.dtype

        prim_probs = self.primitive_probabilities()
        child_probs = self.child_probabilities()

        values = []
        for i in range(self.n_nodes):
            child_vals = []
            for slot in range(self.max_arity):
                if i == 0:
                    child_vals.append(torch.zeros(n, device=device, dtype=dtype))
                    continue
                w = child_probs[i, slot, :i]
                w_sum = w.sum()
                if w_sum > 1e-9:
                    w = w / w_sum
                    stacked = torch.stack(values[:i])
                    val = (w.unsqueeze(-1) * stacked).sum(0)
                else:
                    val = torch.zeros(n, device=device, dtype=dtype)
                child_vals.append(val)

            out = torch.zeros(n, device=device, dtype=dtype)
            for k, p in enumerate(self.primitives):
                if p.arity == 0:
                    leaf = self._leaf_value(p, x)
                else:
                    leaf = p.fn(*child_vals[:p.arity])
                out = out + prim_probs[i, k] * leaf
            values.append(out)

        return values[-1]

    def decode(self, deterministic: bool = True,
               temperature: float = 1.0) -> Optional[ExprNode]:
        prim_probs = self.primitive_probabilities(temperature)
        child_probs = self.child_probabilities(temperature)

        n = self.n_nodes
        device = self.node_logits.device
        used = torch.zeros(n, dtype=torch.bool, device=device)
        used[n - 1] = True
        children_of = [[] for _ in range(n)]
        prim_k_of = [None] * n

        arity_to_ks = {}
        for k, p in enumerate(self.primitives):
            arity_to_ks.setdefault(p.arity, []).append(k)

        stack = [n - 1]
        while stack:
            node = stack.pop()

            avail = []
            for slot in range(self.max_arity):
                p = child_probs[node, slot].clone()
                p[used] = float("-inf")
                p[node:] = float("-inf")
                avail.append(p if (p > 0).any() else None)

            best_k = (prim_probs[node].argmax().item() if deterministic
                      else torch.multinomial(prim_probs[node], 1).item())
            preferred_arity = self.primitives[best_k].arity
            n_avail = sum(a is not None for a in avail)
            arity = min(preferred_arity, n_avail)

            if arity == preferred_arity and arity in arity_to_ks:
                ks = arity_to_ks[arity]
                prim_k_of[node] = (best_k if best_k in ks else
                                   max(ks, key=lambda k: prim_probs[node, k].item()))
            else:
                feasible = [a for a in arity_to_ks if a <= n_avail]
                if not feasible:
                    return None
                arity = max(feasible)
                ks = arity_to_ks[arity]
                if deterministic:
                    prim_k_of[node] = max(ks, key=lambda k: prim_probs[node, k].item())
                else:
                    w = torch.softmax(prim_probs[node, ks], dim=-1)
                    prim_k_of[node] = ks[torch.multinomial(w, 1).item()]

            chosen = []
            for slot in range(arity):
                p = avail[slot]
                if p is None:
                    return None
                child = (p.argmax().item() if deterministic
                         else torch.multinomial(torch.softmax(p, -1), 1).item())
                chosen.append(child)

            for c in chosen:
                children_of[node].append(c)
                used[c] = True
                stack.append(c)

        leaf_k = next(
            (k for k, p in enumerate(self.primitives) if p.arity == 0), None)
        if leaf_k is None:
            return None

        def build(node):
            prim = self.primitives[prim_k_of[node]]
            kids = [build(c) for c in children_of[node]]
            kids = [k for k in kids if k is not None]
            if len(kids) < prim.arity:
                kids = kids + [ExprNode(self.primitives[leaf_k])
                               for _ in range(prim.arity - len(kids))]
            elif len(kids) > prim.arity:
                kids = kids[:prim.arity]
            return ExprNode(prim, kids)

        return build(n - 1)# ============================================================
# 4. Fit one soft model (with progress bar)
# ============================================================
def fit_model(model: SoftTreeModel, x, y, epochs: int = 200,
              lr: float = 0.05, desc: str = "", leave: bool = False):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    for _ in tqdm(range(epochs), desc=desc, leave=leave, unit="ep"):
        loss = loss_fn(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()


# ============================================================
# 5. Hard evaluation + random tree
# ============================================================
def evaluate_hard_tree(tree: ExprNode, x: torch.Tensor,
                       constant_value: float = 1.0) -> torch.Tensor:
    n, device, dtype = x.shape[0], x.device, x.dtype

    def eval_node(node):
        if node.prim.arity == 0:
            if node.prim.name == "c":
                return torch.full((n,), float(constant_value),
                                  device=device, dtype=dtype)
            if node.prim.name.startswith("x_"):
                idx = int(node.prim.name[2:])
                if x.dim() == 1:
                    return x
                return x[:, idx]
            raise ValueError(node.prim.name)
        return node.prim.fn(*[eval_node(c) for c in node.children])

    return eval_node(tree)


def random_tree(primitives: Sequence[Primitive], n_nodes: int) -> ExprNode:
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
        lb = random.randint(1, budget - 2)
        return ExprNode(op, [grow(lb), grow(budget - 1 - lb)])

    return grow(n_nodes)


# ============================================================
# 6. Diversify: sample from a trained model
# ============================================================
def diversify(model: SoftTreeModel, x, y, n_samples: int = 15,
              temperatures=(0.5, 1.0, 2.0)):
    best_mse, best_expr = float("inf"), None

    def score(tree):
        nonlocal best_mse, best_expr
        if tree is None:
            return
        with torch.no_grad():
            pred = evaluate_hard_tree(tree, x, model.constant_value.item())
        mse = ((pred - y) ** 2).mean().item()
        if mse < best_mse:
            best_mse, best_expr = mse, tree.to_infix_string()

    score(model.decode(deterministic=True))
    for temp in temperatures:
        for _ in range(n_samples):
            try:
                score(model.decode(deterministic=False, temperature=temp))
            except Exception:
                continue
    return best_mse, best_expr


# ============================================================
# 7. Population-based DGP loop (with progress bar)
# ============================================================
def clone_model(model: SoftTreeModel) -> SoftTreeModel:
    new = SoftTreeModel.__new__(SoftTreeModel)
    nn.Module.__init__(new)
    new.primitives = model.primitives
    new.n_prims = model.n_prims
    new.max_arity = model.max_arity
    new.n_nodes = model.n_nodes
    new.node_logits = nn.Parameter(model.node_logits.detach().clone())
    new.child_logits = nn.Parameter(model.child_logits.detach().clone())
    new.constant_value = nn.Parameter(model.constant_value.detach().clone())
    new.register_buffer("child_mask", model.child_mask.clone())
    return new


def mutate(model: SoftTreeModel, rate: float = 0.2, scale: float = 0.5):
    with torch.no_grad():
        m = (torch.rand_like(model.node_logits) < rate).float()
        model.node_logits.add_(torch.randn_like(model.node_logits) * scale * m)
        m = (torch.rand_like(model.child_logits) < rate).float()
        model.child_logits.add_(torch.randn_like(model.child_logits) * scale * m)
        if random.random() < rate:
            model.constant_value.add_(
                torch.randn_like(model.constant_value) * scale)


def evolve(primitives, x, y, *, pop_size=10, n_nodes=15, generations=1, 
           epochs_per_gen=200, n_samples=15, elitism=3, mutation_rate=0.2):
    population = [SoftTreeModel(random_tree(primitives, n_nodes), primitives)
                  for _ in range(pop_size)]
    best = (float("inf"), None)

    gen_bar = tqdm(range(generations), desc="generation", unit="gen",
                   leave=True)

    for gen in gen_bar:
        for i, m in enumerate(population):
            fit_model(m, x, y, epochs=epochs_per_gen,
                      desc=f"gen {gen} fit[{i}/{pop_size}]")

        scored = []
        for m in population:
            mse, expr = diversify(m, x, y, n_samples=n_samples)
            scored.append((mse, expr, m))
        scored.sort(key=lambda t: t[0])

        if scored[0][0] < best[0]:
            best = (scored[0][0], scored[0][1])
            if hasattr(gen_bar, "set_postfix"):
                gen_bar.set_postfix(best=f"{best[0]:.2e}")

        elites = [s[2] for s in scored[:elitism]]
        new_pop = elites[:]
        while len(new_pop) < pop_size:
            parent = random.choice(elites)
            child = clone_model(parent)
            mutate(child, rate=mutation_rate)
            new_pop.append(child)
        population = new_pop

    return best


# ============================================================
# 8. Demo
# ============================================================
if __name__ == "__main__":
    random.seed(0)
    torch.manual_seed(0)

    # ---------- univariate ----------
    X = torch.linspace(-10, 10, 2000)
    y = torch.sin(X) ** 2 + X ** 5 + X

    primitives = [
        Primitive("x_0", 0),
        Primitive("c", 0),
        Primitive("+", 2, lambda a, b: a + b),
        Primitive("-", 2, lambda a, b: a - b),
        Primitive("*", 2, lambda a, b: a * b),
        Primitive("sin", 1, torch.sin),
    ]

    print("=== DGP population search (univariate) ===")
    mse, expr = evolve(primitives, X, y)
    print("BEST:", mse, expr)

    # ---------- multivariate ----------
    n_samples, n_features = 2000, 10
    Xm = torch.empty(n_samples, n_features).uniform_(-2, 2)
    ym = Xm[:, 0] ** 2 + Xm[:, 3] * Xm[:, 7] + torch.sin(Xm[:, 5])

    primitives_m = (
        [Primitive(f"x_{i}", 0) for i in range(n_features)]
        + [Primitive("c", 0),
           Primitive("+", 2, lambda a, b: a + b),
           Primitive("*", 2, lambda a, b: a * b),
           Primitive("sin", 1, torch.sin)]
    )

    print("\n=== DGP population search (multivariate) ===")
    mse, expr = evolve(primitives_m, Xm, ym)
    print("BEST:", mse, expr)

    # Optional PySR comparison
    try:
        from pysr import PySRRegressor
        model = PySRRegressor(
            niterations=50,
            binary_operators=["+", "-", "*"],
            unary_operators=["sin"],
            maxsize=25,
            model_selection="best",
            progress=True,
        )
        model.fit(Xm.numpy(), ym.numpy())
        print("\nPySR best:", model.sympy())
    except ImportError:
        print("\n(pysr not installed; skipping PySR comparison)")