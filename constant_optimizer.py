from functools import partial

import numpy as np
from scipy.optimize import minimize
import multiprocessing as mp


def make_const_optimizer(name, **kwargs):

    const_optimizers = {
        None: Dummy,
        "dummy": Dummy,
        "scipy": ScipyMinimize,
    }

    return const_optimizers[name](**kwargs)


class ConstOptimizer(object):
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def __call__(self, f, x0):
        raise NotImplementedError


class Dummy(ConstOptimizer):

    def __init__(self, **kwargs):
        super(Dummy, self).__init__(**kwargs)

    def __call__(self, f, x0):
        return x0


class ScipyMinimize(ConstOptimizer):

    def __init__(self, maxiter=20, **kwargs):
        super(ScipyMinimize, self).__init__(**kwargs)
        self.maxiter = maxiter

    def __call__(self, f, x0):
        method = self.kwargs.get("method", "L-BFGS-B")

        with np.errstate(divide='ignore'):
            opt_result = minimize(
                f, x0,
                **self.kwargs,
            )

        return opt_result['x']