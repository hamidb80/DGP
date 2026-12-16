import copy
import random

import numpy

from const_TreefromExpr import get_tree, Func, Num
import numpy as np
import torch
import re

TAG = 'const_utils'
op_list_binary = ['+', '-', '*', '/']
op_list_unary = ['sin', 'cos', 'exp', 'log']

def replace_const(expr: str):
    def repl(match): return '(' + str(round(random.uniform(-10, 10), 3)) + ')'
    expr = re.sub(r'\bconst\b', repl, expr)
    expr = re.sub(r'\br_\d+\b', repl, expr)
    return expr

def expr2dst(expr: str, primitive_lst: list, with_gradient=True):
    """
    convert math expression to AST + some other information
    """
    
    expr = replace_const(expr)
    tree = get_tree(expr)

    idx_lst = []
    const_num_lst = []
    nodeID = 0
    num_count = 0

    def incNodeID():
        nonlocal nodeID
        t = nodeID
        nodeID += 1
        return t

    def visit_node(node):
        nonlocal nodeID, num_count
        if node is None: 
            return
        
        elif type(node) == Func:
            idx_lst.append(primitive_lst.index(node.op))
            node.nodeID = incNodeID()
            visit_node(node.left)
            visit_node(node.right)
        
        elif type(node) == Num:
            if with_gradient:
                r_name = f'r_{num_count}'
                num_count += 1
                if r_name not in primitive_lst:
                    primitive_lst.append(r_name)
                idx_lst.append(primitive_lst.index(r_name))
                node.nodeID = incNodeID()
            else:
                idx_lst.append(len(primitive_lst))
                const_num_lst.append(node.op)
                node.nodeID = incNodeID()

    def visit_adj(node):
        nonlocal adj_matrix
        if type(node) == Func:
            if node.left: adj_matrix[node.left.nodeID][node.nodeID] = 1.0
            if node.right: adj_matrix[node.right.nodeID][node.nodeID] = 1.0
            visit_adj(node.left)
            visit_adj(node.right)

    visit_node(tree)

    N, L = len(idx_lst), len(primitive_lst)
    node_matrix = np.zeros((N, L))
    adj_matrix = np.zeros((N, N), dtype=np.int32)

    for i, v in enumerate(idx_lst):
        if v < L:
            node_matrix[i, v] = 1.0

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
    if isinstance(tree, Num): # number
        val = float(op)
        if val == 0.0: s = "0.0"
        elif val < 0: s = f"({val})"
        else: s = str(val)
        path.pop()
        return s

    if tree.node_type == 0: # variable
        path.pop()
        return op
    
    elif tree.node_type == 1: # single
        left_expr = tree2expr(tree.left, visited, path) if tree.left else ''
        path.pop()
        return f"{op}({left_expr})"
    
    elif tree.node_type == 2: # binary
        left_expr = tree2expr(tree.left, visited, path) if tree.left else ''
        right_expr = tree2expr(tree.right, visited, path) if tree.right else ''
        path.pop()
        return f"({left_expr}{op}{right_expr})"
    
    else:
        path.pop()
        raise ValueError(f"Unknown node_type: {tree.node_type}")

def find_by_id(tree, node_id):
    if tree is None: return None
    if tree.nodeID == node_id: return tree

    if isinstance(tree, Func):
        if left_result  := find_by_id(tree.left, node_id): return left_result
        if right_result := find_by_id(tree.right, node_id): return right_result

    return None


def construct_from_idxlst(idx_lst, n_arity=None):
    if '.' in idx_lst[0][1]:
        node = Num(idx_lst[0][1])
        idx_lst = idx_lst[1:]
    else:
        node = Func(left=None, op=idx_lst[0][1], right=None, node_type=None)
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