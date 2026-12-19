import torch
import numpy as np

CLAMP_MIN, CLAMP_MAX = -1e3, 1e3
EPS = 1e-6

class Pass(object):
    def __init__(self):
        self.arity = 1

    def forward(self, in1, in2):
        return in1


class Add(object):
    def __init__(self):
        self.arity = 2

    def forward(self, x1, x2):
        return (x1 + x2).clamp(CLAMP_MIN, CLAMP_MAX)


class Sub(object):
    def __init__(self):
        self.arity = 2

    def forward(self, x1, x2):
        return (x1 - x2).clamp(CLAMP_MIN, CLAMP_MAX)


class Mul(object):
    def __init__(self):
        self.arity = 2

    def forward(self, x1, x2):
        return (x1 * x2).clamp(CLAMP_MIN, CLAMP_MAX)


class Sin(object):
    def __init__(self):
        self.arity = 1

    def forward(self, in1, in2):
        x = in1.float().clamp(CLAMP_MIN, CLAMP_MAX)
        return torch.sin(x)


class Cos(object):
    def __init__(self):
        self.arity = 1

    def forward(self, in1, in2):
        x = in1.float().clamp(CLAMP_MIN, CLAMP_MAX)
        return torch.cos(x)


class SafeDiv(object):
    def __init__(self, theta=1e-4):
        self.arity = 2
        self.theta = theta

    def forward(self, in1, in2):
        one = torch.ones_like(in2) * self.theta
        in2_safe = torch.where(torch.abs(in2) > self.theta, in2, one)
        return torch.div(in1, in2_safe)


class Exp(object):
    def __init__(self):
        self.arity = 1

    def forward(self, in1, in2):
        # B2 fix: do NOT wrap a tensor in torch.tensor() (that detaches autograd).
        x = in1 if torch.is_tensor(in1) else torch.as_tensor(in1)
        x = torch.clamp(x.float(), max=10.)
        return torch.exp(x)


class Log(object):
    def __init__(self):
        self.arity = 1

    def forward(self, in1, in2):
        # B2 fix: preserve the autograd graph.
        x = in1 if torch.is_tensor(in1) else torch.as_tensor(in1)
        x = x.float()
        one = torch.ones_like(x)
        x = torch.where(x == 0, one, x)
        return torch.log(torch.abs(x))


class Log_no_grad(object):
    def __init__(self):
        self.arity = 1

    def forward(self, in1, in2):
        in1 = torch.tensor(in1)
        one = torch.ones_like(in1)
        in1 = torch.where(in1 == 0, one, in1)
        return torch.tensor(np.log(np.abs(in1.detach().numpy())))


class Sqrt(object):
    def __init__(self):
        self.arity = 1

    def forward(self, in1, in2):
        return torch.sqrt(abs(in1))


class Pow(object):
    def __init__(self):
        self.arity = 1

    def forward(self, in1, in2):
        return torch.pow(in1, 2)


class Tan(object):
    def __init__(self):
        self.arity = 1

    def forward(self, in1, in2):
        return torch.tan(in1)
