import re

TAG = "const_TreefromExpr"

def get_tree(expr):
    token_lst = get_token_lst(expr)
    s = infix(token_lst)
    root = s.tree()
    return root


class Num(object):
    def __init__(self, value):
        self.op = value
        self.nodeID = None


class BinOp(object):
    def __init__(self, left, op, right, node_type):
        self.left = left
        self.op = op
        self.right = right
        self.nodeID = None
        self.node_type = node_type

def get_token_lst(expr):
    idx = 0
    token_lst = []
    while idx < len(expr):
        if expr[idx].isspace():
            idx += 1
            continue
        m = re.match(r'x\d+', expr[idx:])
        if m:
            token_lst.append(m.group(0))
            idx += len(m.group(0))
            continue
        m = re.match(r'(sin|cos|log|exp)', expr[idx:])
        if m:
            token_lst.append(m.group(0))
            idx += len(m.group(0))
            continue
        m = re.match(r'-?\d+(\.\d+)?([eE][+-]?\d+)?', expr[idx:])
        if m:
            token_lst.append(m.group(0))
            idx += len(m.group(0))
            continue
        token_lst.append(expr[idx])
        idx += 1
    return token_lst


class infix(object):
    def __init__(self, token_lst):
        self.token_lst = token_lst
        self.operand = []
        self.operator = []

    def eval(self):
        a = self.operand.pop()
        # print(a.op)
        b = self.operand.pop()
        if self.operator[-1] == '+':
            self.operator.pop()
            self.operand.append(BinOp(b, '+', a, node_type=2))
        elif self.operator[-1] == '-':
            self.operator.pop()
            self.operand.append(BinOp(b, '-', a, node_type=2))
        elif self.operator[-1] == '*':
            self.operator.pop()
            self.operand.append(BinOp(b, '*', a, node_type=2))
        elif self.operator[-1] == '/':
            self.operator.pop()
            self.operand.append(BinOp(b, '/', a, node_type=2))

    def tree(self):
        for token in self.token_lst:
            try:
                val = float(token)
                # print(val)
                self.operand.append(Num(val))
                continue
            except ValueError:
                pass
            if token[0] == 'x':
                self.operand.append(BinOp(None, token, None, node_type=0))
            elif token == '(' or token == 'sin' or token == 'cos' or token == 'exp' or token == 'log':
                self.operator.append(token)
            elif token == ')':
                while self.operator[-1] != '(':
                    self.eval()
                self.operator.pop()
                if self.operator and (self.operator[-1] == 'sin' or self.operator[-1] == 'cos' or
                                      self.operator[-1] == 'exp' or self.operator[-1] == 'log'):
                    op = self.operator.pop()
                    child = self.operand.pop()
                    self.operand.append(BinOp(left=child, op=op, right=None, node_type=1))
            elif token == '*' or token == '/':
                while self.operator and (self.operator[-1] == '*' or self.operator[-1] == '/'):
                    self.eval()
                self.operator.append(token)
            elif token == '+' or token == '-':
                while self.operator and self.operator[-1] != '(':
                    self.eval()
                self.operator.append(token)

        while self.operator:
            self.eval()

        return self.operand[-1]
