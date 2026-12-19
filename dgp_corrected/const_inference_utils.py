import torch
from const_model import GPNN, DEVICE
from const_utils import expr2dst, construct_from_idxlst, tree2expr
from const_parallelgp import GP
from const_TreefromExpr import BinOp, Num
import torch.nn.functional as F
import sympy as sp
import re
import numpy as np
import copy
import time
import random

torch.manual_seed(37)

TAG = 'const_inference_utils'

BINARY_OP_MAP = {
    "Add": "+",
    "Sub": "-",
    "Mul": "*",
    "SafeDiv": "/",
}

UNARY_OP_MAP = {
    "Sin": "sin",
    "Cos": "cos",
    "Exp": "exp",
    "Log": "log",
}

def find_by_id(tree, id):
    if tree is not None:
        if tree.nodeID == id:
            return tree
        else:
            if type(tree) == BinOp:
                if find_by_id(tree.left, id) is not None:
                    return find_by_id(tree.left, id)
                else:
                    return find_by_id(tree.right, id)

def extract_symbolic_expression_tree_string(model, n_arity=117, eps=1e-3, sampling=True):
    # sampling=True  -> original stochastic discretisation (paper's sampling strategy).
    # sampling=False -> "without sampling" ablation: deterministic argmax discretisation,
    #                   everything else (gradient-optimised DST) unchanged.
    normalized_node_mat = torch.softmax(model.node_matrix, dim=1)
    # B1-adjacent: when the extra gate is disabled, do not multiply by an unused random matrix.
    if getattr(model, "use_weight_gate", True):
        weight_node = model.weight_matrix
    else:
        weight_node = torch.ones_like(model.node_matrix)

    def build_expr_str_mapped(node_id, k_op=2, eps=1e-6):
        node = (model.node_list[node_id] if hasattr(model, "node_list")
                else find_by_id(model.tree, node_id))
        weights = normalized_node_mat[node_id]
        weights_without_soft = weight_node[node_id]

        if isinstance(node, Num):
            val = model.num_params[node.param_idx].item()
            return f"{val:.6f}"

        if node.node_type == 0:
            mode = "random_topk" if sampling else "deterministic_top1"
            var_weights = weights[model.total_op_len : n_arity + model.total_op_len]
            var_weights_without_softmax = weights_without_soft[model.total_op_len : n_arity + model.total_op_len]
            # B1 fix: topk must not exceed the number of variables (was hard-coded 5).
            topk = max(1, min(5, int(var_weights.numel())))

            pw_weights = var_weights * var_weights_without_softmax
            abs_pw_weight = torch.abs(pw_weights)

            indices = []
            topk_weights = None

            if mode == "deterministic_top1":
                # No-sampling ablation: pick the single most probable variable deterministically.
                best_idx = int(torch.argmax(abs_pw_weight))
                indices = [best_idx]
                topk_weights = pw_weights[indices]

            elif mode == "deterministic":
                sorted_weights, sorted_idx = torch.sort(abs_pw_weight, descending=True)
                topk_idx = sorted_idx[:topk]
                indices = topk_idx.tolist()
                topk_weights = pw_weights[topk_idx]

            elif mode == "random_topk":
                sorted_weights, sorted_idx = torch.sort(abs_pw_weight, descending=True)
                topk_idx = sorted_idx[:topk]
                num_to_pick = random.randint(1, topk)
                picked_idx = random.sample(topk_idx.tolist(), num_to_pick)
                indices = picked_idx
                topk_weights = pw_weights[indices]

            elif mode == "probabilistic":
                probs = abs_pw_weight / abs_pw_weight.sum()
                sampled_idx = torch.multinomial(probs, num_samples=topk, replacement=False)
                indices = sampled_idx.tolist()
                topk_weights = pw_weights[sampled_idx]

            else:
                raise ValueError(f"Unsupported mode: {mode}")

            terms = []
            for i in indices:
                pw = pw_weights[i]
                s = f"{pw:.6f}"
                if s.startswith("0.000000") or s.startswith("-0.000000"):
                    continue
                terms.append(f"{s}*x{i}")

            if len(terms) == 0:
                terms.append(f"{0.000000}")

            return "(" + "+".join(terms) + ")"

        all_ops = model.op_list_binary + model.op_list_unary
        all_weights = weights[:model.total_op_len]
        all_weights_without_softmax = weights_without_soft[:model.total_op_len]

        pw_all_weight = all_weights * all_weights_without_softmax
        pw_all_weight_abs = torch.abs(pw_all_weight)

        child_count = (1 if node.left is not None else 0) + (1 if node.right is not None else 0)
        if child_count == 1:
            valid_indices = range(model.binary_op_len, model.total_op_len)
        elif child_count == 2:
            valid_indices = range(0, model.total_op_len)
        else:
            raise ValueError(f"node {node_id} has no valid children")

        filtered_indices = list(valid_indices)
        filtered_weights = pw_all_weight_abs[filtered_indices]
        k_top = min(k_op, len(filtered_weights))
        if sampling:
            probs = torch.softmax(torch.abs(filtered_weights), dim=0)
            sampled_idx = torch.multinomial(probs, num_samples=k_top, replacement=False)
            topk_indices = [filtered_indices[i] for i in sampled_idx.tolist()]
            topk_weights = filtered_weights[sampled_idx]
        else:
            # No-sampling ablation: deterministic argmax over the valid primitives.
            best_local = int(torch.argmax(filtered_weights))
            topk_indices = [filtered_indices[best_local]]
            topk_weights = filtered_weights[best_local:best_local + 1]

        OP_MAP = {**BINARY_OP_MAP, **UNARY_OP_MAP}

        def build_expr_for_op(node, op_idx):
            op_obj = all_ops[op_idx]
            op_name = op_obj.__class__.__name__
            op_symbol = OP_MAP.get(op_name, op_name)
            new_arity = getattr(op_obj, "arity", 2 if op_idx < model.binary_op_len else 1)
            old_arity = child_count

            if new_arity < old_arity:
                if old_arity == 1:
                    return build_expr_str_mapped(node.left.nodeID, k_op, eps)
                elif old_arity == 2:
                    aw = torch.sigmoid(model.adj_matrix)[:, node.nodeID]
                    lw = aw[node.left.nodeID]
                    rw = aw[node.right.nodeID]
                    best = node.left if lw >= rw else node.right
                    return build_expr_str_mapped(best.nodeID, k_op, eps)
                else:
                    return ""

            elif new_arity == old_arity:
                if new_arity == 1:
                    sub = build_expr_str_mapped(node.left.nodeID, k_op, eps)
                    return f"{op_symbol}({sub})"
                else:
                    sub1 = build_expr_str_mapped(node.left.nodeID, k_op, eps)
                    sub2 = build_expr_str_mapped(node.right.nodeID, k_op, eps)
                    return f"({sub1} {op_symbol} {sub2})"

            else:
                if new_arity == 1:
                    base = build_expr_str_mapped(node.left.nodeID, k_op, eps) if node.left else "x0"
                    return f"{op_symbol}({base})"
                elif new_arity == 2:
                    left_expr = build_expr_str_mapped(node.left.nodeID, k_op, eps) if node.left else "x0"
                    return f"({left_expr} {op_symbol} x0)"

        expr = build_expr_for_op(node, topk_indices[0])
        return f"{pw_all_weight[topk_indices[0]]:.3f}*({expr})"

    return build_expr_str_mapped(0, 1)

def optimize_with_gradient(current_set, epochs, train_data, train_target, n_arity, primitive_lst, exprs_num,
                           lr=0.005, loss_mode="nrmse", lambda01=0.1,
                           use_weight_gate=False, early_stop_patience=200, sampling=True):
    train_data = torch.FloatTensor(train_data).to(DEVICE)
    train_target = torch.FloatTensor(train_target).to(DEVICE)
    best_r2_all = -999.0
    best_begin_expr = None
    return_exprs = []

    for expr in current_set:

        tree, idx_lst, node_mat, adj_mat, _ = expr2dst(expr, primitive_lst)
        node_mat = torch.FloatTensor(node_mat)
        adj_mat = torch.FloatTensor(adj_mat)

        model = GPNN(tree, node_mat, adj_mat, n_arity, idx_lst, primitive_lst,
                     use_weight_gate=use_weight_gate)
        model.to(DEVICE)
        model.train()

        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        loss_func = torch.nn.MSELoss()
        best_r2_score = float('-inf')
        best_model = None

        best_loss = float('inf')
        patience = early_stop_patience
        counter = 0

        for epoch in range(epochs):
            start_epoch = time.time()
            preds = model.forward(train_data)

            eps = 1e-6
            mse_loss = loss_func(preds, train_target)
            rmse_loss = torch.sqrt(torch.clamp(mse_loss, min=eps))
            # Paper Eq.6: NRMSE = RMSE / std(y). Optional plain RMSE for the original behavior.
            if loss_mode == "nrmse":
                sigma = torch.std(train_target)
                base_loss = rmse_loss / (sigma + eps)
            else:
                base_loss = rmse_loss
            # Paper Eq.7: Loss_0-1 on the node matrix softmax (not the extra gate).
            node_soft = torch.softmax(model.node_matrix, dim=1)
            loss01 = -torch.mean((node_soft - 0.5) ** 2)
            loss = base_loss + lambda01 * loss01
            
            ss_res = torch.sum((train_target - preds) ** 2)
            ss_tot = torch.sum((train_target - torch.mean(train_target)) ** 2)
            r2_score = 1 - ss_res / ss_tot

            if r2_score > best_r2_score or best_model is None:
                best_r2_score = r2_score
                best_model = copy.deepcopy(model)
                counter = 0
            else:
                counter = counter + 1
            
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"Loss is NaN or Inf!")
                continue
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            model.update_tree_constants()
            epoch_time = time.time() - start_epoch

            if counter >= patience:
                print(f"Early stopping at epoch {epoch} as loss has not improved for {patience} epochs.")
                break

            if epoch % 200 == 0:
                print(TAG, epoch, f"Loss={loss.item():.6f}", f"Loss1(MSE)={mse_loss.item():.6f}", 
                      f"RMSE={rmse_loss.item():.6f}", f"Loss01={loss01.item():.6f}",
                      f"R2={r2_score.item():.6f}", f"Time={epoch_time:.2f}s")

        new_expr = [extract_symbolic_expression_tree_string(best_model, n_arity, sampling=sampling)
                        for _ in range(exprs_num)]

        if best_r2_score > best_r2_all:
            print(TAG, 'best r2 score:', best_r2_score, 'expr:', expr)
            best_r2_all = best_r2_score
            best_begin_expr = expr
            return_exprs = new_expr
        else:
            print(TAG, 'finded r2 score:', best_r2_score, 'expr:', expr)

    print(TAG, 'all best r2 score:', best_r2_all, 'expr:', best_begin_expr)
    print(return_exprs)
    return return_exprs

def diversification(model, expr_lst, train_data, train_target, primitive_lst, gen=20):
    tree_lst = []
    tree_const_num_lst = []
    for expr in expr_lst:
        _, idx_lst, _, _, const_num_lst = expr2dst(expr, primitive_lst, with_gradient = False)
        tree_lst.append(idx_lst)
        tree_const_num_lst.append(const_num_lst)
    max_value = max(max(sublist) for sublist in tree_lst if sublist)
    t_lst, scores_lst, best_indi = model(tree_lst, tree_const_num_lst, train_data, train_target, gen)
    trees = [construct_from_idxlst(idxlst) for idxlst in t_lst]
    exprs = [tree2expr(tree[0]) for tree in trees]
    exprs_with_scores = []
    for i in range(len(scores_lst)):
        exprs_with_scores.append([exprs[i], scores_lst[i]])
    return exprs, exprs_with_scores, best_indi

def compute_r2_score(expr, data, target, model):
    r2_score = model.evaluate(expr, data, target)
    return r2_score

def compute_r2_score_with_strexpr(expr, primitive_lst, data, target, model):
    _, idx_lst, _, _, const_num_lst = expr2dst(expr, primitive_lst, with_gradient = False)

    r2_score = model.evaluate_from_strexpr(idx_lst, const_num_lst, data, target)

    return r2_score

def optimize_const_value(expr, primitive_lst, data, target, model):
    _, idx_lst, _, _, const_num_lst = expr2dst(expr, primitive_lst, with_gradient = False)

    opt_expr = model.optimize_constant(idx_lst, const_num_lst, data, target)

    return opt_expr
