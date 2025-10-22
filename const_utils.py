import copy
import random

import numpy

from const_TreefromExpr import get_tree, BinOp, Num
import numpy as np
import torch
import re

TAG = 'const_utils'

op_list_binary = ['+', '-', '*', '/']

op_list_unary = ['sin', 'cos', 'exp', 'log']

def replace_const(expr: str):
    def repl(match):
        num = round(random.uniform(-10, 10), 3)
        # print(TAG, 'replace_const', num)
        if num < 0:
            return '(' + str(num) + ')'
        else:
            return str(num)

    expr = re.sub(r'\bconst\b', repl, expr)
    expr = re.sub(r'\br_\d+\b', repl, expr)
    
    return expr

def expr2dst(expr, primitive_lst, with_gradient=True):
    expr = replace_const(expr)
    tree = get_tree(expr)

    idx_lst = []
    const_num_lst = []
    global nodeID, num_count
    nodeID = 0
    num_count = 0

    def visit(node):
        global nodeID, num_count
        if node is not None and type(node) == BinOp:
            idx_lst.append(primitive_lst.index(node.op))
            node.nodeID = nodeID
            nodeID += 1
            if node.left is not None:
                visit(node.left)
            if node.right is not None:
                visit(node.right)
        elif node is not None and type(node) == Num:
            if with_gradient:
                r_name = f'r_{num_count}'
                num_count += 1
                if r_name not in primitive_lst:
                    primitive_lst.append(r_name)
                idx_lst.append(primitive_lst.index(r_name))
                node.nodeID = nodeID
                nodeID += 1
            else:
                idx_lst.append(len(primitive_lst))
                const_num_lst.append(node.op)
                node.nodeID = nodeID
                nodeID += 1

    visit(tree)
    N = len(idx_lst)
    L = len(primitive_lst)
    node_matrix = np.zeros((N, L))
    for i, v in enumerate(idx_lst):
        if v < L:
            node_matrix[i, v] = 1.0

    adj_matrix = np.zeros((N, N), dtype=np.int32)

    def visit_adj(node):
        if node is not None and type(node) == BinOp:
            if node.left is not None:
                leftID = node.left.nodeID
                adj_matrix[leftID][node.nodeID] = 1.0
            if node.right is not None:
                rightID = node.right.nodeID
                adj_matrix[rightID][node.nodeID] = 1.0
        if type(node) == BinOp and node.left is not None:
            visit_adj(node.left)
        if type(node) == BinOp and node.right is not None:
            visit_adj(node.right)

    visit_adj(tree)
    return tree, idx_lst, node_matrix, adj_matrix, const_num_lst

def tree2expr(tree, visited=None, path=None):
    if tree is None:
        return ''
    
    if visited is None:
        visited = set()
        path = []

    if id(tree) in visited:
        raise ValueError(
            f"Cycle detected at node: {tree.op}\n"
            f"Path: {' -> '.join(str(n.op) for n in path)} -> {tree.op}"
        )
    visited.add(id(tree))
    path.append(tree)

    op = tree.op
    if isinstance(tree, Num):
        val = float(op)
        if val == 0.0:
            s = "0.0"
        elif val < 0:
            s = f"({val})"
        else:
            s = str(val)
        path.pop()
        return s

    if tree.node_type == 0:
        path.pop()
        return op
    elif tree.node_type == 1:
        left_expr = tree2expr(tree.left, visited, path) if tree.left else ''
        path.pop()
        return f"{op}({left_expr})"
    elif tree.node_type == 2:
        left_expr = tree2expr(tree.left, visited, path) if tree.left else ''
        right_expr = tree2expr(tree.right, visited, path) if tree.right else ''
        path.pop()
        return f"({left_expr}{op}{right_expr})"
    else:
        path.pop()
        raise ValueError(f"Unknown node_type: {tree.node_type}")

def find_by_id(tree, node_id):
    if tree is None:
        return None

    if tree.nodeID == node_id:
        return tree

    if isinstance(tree, BinOp):
        left_result = find_by_id(tree.left, node_id)
        if left_result is not None:
            return left_result

        right_result = find_by_id(tree.right, node_id)
        if right_result is not None:
            return right_result

    return None


def construct_from_idxlst(idx_lst, n_arity=None):
    if '.' in idx_lst[0][1]:
        node = Num(idx_lst[0][1])
        idx_lst = idx_lst[1:]
    else:
        node = BinOp(left=None, op=idx_lst[0][1], right=None, node_type=None)
        idx_lst = idx_lst[1:]
        if node.op == '+' or node.op == '-' or node.op == '*' or node.op == '/':
            node.node_type = 2
            node.left, right_idx_lst = construct_from_idxlst(idx_lst)
            node.right, idx_lst = construct_from_idxlst(right_idx_lst)
        elif node.op == 'sin' or node.op == 'cos' or node.op == 'exp' or node.op == 'log':
            node.node_type = 1
            node.left, idx_lst = construct_from_idxlst(idx_lst)
        else:
            node.node_type = 0

    return node, idx_lst