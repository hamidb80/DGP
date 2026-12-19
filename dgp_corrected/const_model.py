from torch.autograd import Variable
from const_operations import *
from const_TreefromExpr import BinOp, Num
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
import random

DEVICE = torch.device("cpu")

TAG = 'const_model'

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

class GPNN(nn.Module):
    def __init__(self, tree, node_matrix, adj_matrix, n_arity, idx_lst, primitive_lst,
                 use_weight_gate=True):
        super().__init__()
        self.tree = tree
        self.n_arity = n_arity
        self.idx_lst = idx_lst
        self.primitive_lst = primitive_lst
        # Paper Eq.5 uses only the node-matrix weight w_ij. The original code multiplies an
        # extra learned gate (weight_matrix). Set False for paper-aligned forward.
        self.use_weight_gate = use_weight_gate

        self.op_list_binary = [Add(), Sub(), Mul() ,]# SafeDiv()]
        self.op_list_unary  = [Sin()]#, Cos(), Exp(), Log()]
        self.op_list = self.op_list_binary + self.op_list_unary
        self.binary_op_len = len(self.op_list_binary)
        self.unary_op_len  = len(self.op_list_unary)
        self.total_op_len  = self.binary_op_len + self.unary_op_len
        self.const_num_len = len(primitive_lst) - n_arity - self.total_op_len

        self.weight_matrix = nn.Parameter(torch.empty_like(node_matrix))
        nn.init.xavier_uniform_(self.weight_matrix)

        self.node_matrix = nn.Parameter(node_matrix)
        self.adj_matrix  = nn.Parameter(adj_matrix)
        self.params = [
            self.node_matrix,
            self.adj_matrix,
        ]
        self.register_buffer("mask", adj_matrix.clone())
        # Engineering fix: precompute node list to avoid O(K^2) tree search every forward.
        self.node_list = [find_by_id(tree, i) for i in range(len(node_matrix))]

        num_param_list = []

        for node_id in range(len(node_matrix)):
            node = find_by_id(tree, node_id)
            if isinstance(node, Num):
                p = nn.Parameter(torch.tensor(float(node.op)))
                num_param_list.append(p)
                node.param_idx = len(num_param_list)-1

        self.num_params = nn.ParameterList(num_param_list)

    def forward(self, inputs):
        device = inputs.device
        normalized_node_mat = torch.softmax(self.node_matrix, dim=1)
        adj_matrix = self.mask.to(device) * torch.sigmoid(self.adj_matrix)

        node_num = len(self.node_matrix)
        outputs = [0] * node_num

        for node_id in range(node_num - 1, -1, -1):
            node = self.node_list[node_id]
            node_weight = normalized_node_mat[node_id]
            weight_matrix = (self.weight_matrix[node_id] if self.use_weight_gate
                             else torch.ones_like(self.weight_matrix[node_id]))

            if isinstance(node, BinOp):
                if node.node_type == 0:
                    val = 0.
                    for i in range(self.n_arity):
                        val = val + weight_matrix[i + len(self.op_list)] * node_weight[i + len(self.op_list)] * Pass().forward(inputs[:, i], None)
                    outputs[node_id] = val

                elif node.node_type == 1:
                    in_id = node.left.nodeID
                    x = outputs[in_id]
                    val = 0.
                    for i in range(self.total_op_len):
                        op = self.op_list[i]
                        val = val + weight_matrix[i] * node_weight[i] * op.forward(x, x)
                    outputs[node_id] = val

                else:
                    l_id = node.left.nodeID
                    r_id = node.right.nodeID
                    aw = adj_matrix[:, node_id]
                    x1 = aw[l_id] * outputs[l_id]
                    x2 = aw[r_id] * outputs[r_id]
                    max_in = torch.where(aw[l_id] > aw[r_id], x1, x2)

                    val = 0.
                    for i in range(self.binary_op_len):
                        op = self.op_list[i]
                        val = val + weight_matrix[i] * node_weight[i] * op.forward(x1, x2)
                    for i in range(self.binary_op_len, self.total_op_len):
                        op = self.op_list[i]
                        val = val + weight_matrix[i] * node_weight[i] * op.forward(max_in, None)
                    outputs[node_id] = val

            elif isinstance(node, Num):
                val = 0.
                base = self.total_op_len + self.n_arity
                for i, p in enumerate(self.num_params):
                    val = val + weight_matrix[i + base] * node_weight[i + base] * Pass().forward(p.to(device).expand(inputs.shape[0]), None)
                outputs[node_id] = val

            else:
                outputs[node_id] = node.op

        return outputs[0]

    def update_tree_constants(self):
        for node_id in range(len(self.node_matrix)):
            node = self.node_list[node_id]
            if isinstance(node, Num):
                node.op = self.num_params[node.param_idx].item()
