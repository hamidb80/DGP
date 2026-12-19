import numpy as np
import sklearn.metrics
from deap import gp, creator, base, tools
import numpy
import math
import sys
import os
from inspect import isclass
import operator
import multiprocessing
import const_gpbase as gpbase
from constant_optimizer import make_const_optimizer
from functools import partial
import random

TAG = 'const_parallelgp'

def protectedDiv(x1, x2, theta=1e-4):
    x2_safe = np.where(np.abs(x2) > theta, x2, theta)
    # B3 fix: divide by the protected denominator, not the raw one.
    return np.divide(x1, x2_safe)


def protectedExp(x, max_val=10.0):
    x = np.clip(x, a_min=None, a_max=max_val)
    return np.exp(x)

def protectedLog(x):
    x_safe = np.where(x == 0, 1.0, x)
    return np.log(np.abs(x_safe))

def _optim_const(package):
    indi = package[0]
    primitiveset = package[1]
    train_X = package[2]
    train_y = package[3]
    const_opt = package[4]
    const_idxs = [i for i, node in enumerate(indi)
                  if isinstance(node, gp.Terminal) and not isinstance(node.value, str)]

    consts = [node.value for node in indi
              if isinstance(node, gp.Terminal) and not isinstance(node.value, str)]
    if len(const_idxs) > 0:
        def obj(consts):
            for i, const in zip(const_idxs, consts):
                indi[i].name = str(const)
                indi[i].value = const
            f = gp.compile(indi, primitiveset)
            preds = []
            for i in range(len(train_y)):
                try:
                    pred = f(*train_X[i])
                except:
                    pred = 0.
                preds.append(pred)
            preds = np.asarray(preds)
            if np.isfinite(preds).all():
                return -1 / (1 + np.mean((train_y - preds) ** 2))
            else:
                return 0

        x0 = np.asarray(consts)
        optimized_const = const_opt(obj, x0)
        optimized_const = np.round(optimized_const, 3)
        for i, const in zip(const_idxs, optimized_const):
            indi[i].name = str(const)
            indi[i].value = const

    return indi

def generate_uniform_int(low=0, high=10):
    return np.random.randint(low, high + 1)

def generate_rounded_uniform(low=0, high=10, decimals=3):
    const_float = np.round(np.random.uniform(low, high), decimals)
    return const_float

class GP(object):
    def __init__(self, n_arity):
        super(GP, self).__init__()
        self.n_arity = n_arity
        self.pset = gp.PrimitiveSet('MAIN', arity=n_arity, prefix="x")
        self.pset.addPrimitive(np.add, 2, name='add')
        self.pset.addPrimitive(np.subtract, 2, name='sub')
        self.pset.addPrimitive(np.multiply, 2, name='mul')
        self.pset.addPrimitive(protectedDiv, 2, name='div')
        self.pset.addPrimitive(np.sin, 1, name='sin')
        self.pset.addPrimitive(np.cos, 1, name='cos')
        self.pset.addPrimitive(protectedExp, 1, name='exp')
        self.pset.addPrimitive(protectedLog, 1, name='log')
        for _ in range(1):
            self.pset.addEphemeralConstant(
                f"rand101", partial(generate_rounded_uniform, -1, 1, 6)
            )

        creator.create('FitnessMin', base.Fitness, weights=(-1.0,))
        creator.create('Individual', gp.PrimitiveTree, fitness=creator.FitnessMin)

        self.num_primitives = sum(len(funcs) for funcs in self.pset.primitives.values())

        self.num_terminals = len(self.pset.terminals)

        self.pset_size = self.num_primitives + self.num_terminals

        def initIterate(container, generator, idx_lst, init_values):
            return container(generator(idx_lst=idx_lst, init_values=init_values))

        def initRepeat(container, all_treeidx, all_init_values):
            return container(
                initIterate(creator.Individual, self.toolbox.expr, all_treeidx[i], all_init_values[i]) for i in range(len(all_treeidx)))

        self.toolbox = base.Toolbox()
        self.toolbox.register('expr', self.genfromtree, pset=self.pset)
        self.toolbox.register('population', initRepeat, list)
        self.toolbox.register('compile', gp.compile, pset=self.pset)

        self.toolbox.register('select_tournament', tools.selTournament, tournsize=5)
        self.toolbox.register('select_random', tools.selRandom)
        self.toolbox.register('mate', gp.cxOnePoint)
        self.toolbox.register('expr_mut', gp.genFull, min_=0, max_=2)
        self.toolbox.register('mutate', gp.mutUniform, expr=self.toolbox.expr_mut, pset=self.pset)

        self.toolbox.decorate("mate", gp.staticLimit(key=operator.attrgetter("height"), max_value=17))
        self.toolbox.decorate("mutate", gp.staticLimit(key=operator.attrgetter("height"), max_value=17))

        # B6 fix: do not oversubscribe cores (was cpu_count()*3). Allow env override.
        n_proc = int(os.environ.get("DGP_NUM_PROCS", max(1, min(multiprocessing.cpu_count(), 8))))
        self.pool = multiprocessing.Pool(processes=n_proc)
        map_fn = self.pool.map if self.pool is not None else map
        self.toolbox.register("cmap", map_fn)

        self.algorithm = gpbase.RunOneStepAlgorithm(toolbox=self.toolbox,
                                                    cxpb=0.5,
                                                    mutpb=0.5,
                                                    verbose=False,
                                                    pset=self.pset)
        self.hof = tools.HallOfFame(500, similar=lambda a, b: a.fitness.wvalues == b.fitness.wvalues)
        self.last_pop = None
        self.const_opt = make_const_optimizer("scipy")

    def __call__(self, tree_lst, tree_const_num_lst, train_data, train_target, gen=20):
        pop = self.toolbox.population(tree_lst, tree_const_num_lst)

        if self.last_pop is None:
            self.last_pop = tools.HallOfFame(500, similar=lambda a, b: a.fitness.wvalues == b.fitness.wvalues)
        else:
            if len(self.last_pop) > 0:
                n_best = min(50, len(self.last_pop))
                best_individuals = list(self.last_pop.items[:n_best])
                pop.extend(best_individuals)
            self.last_pop = None
            self.last_pop = tools.HallOfFame(500, similar=lambda a, b: a.fitness.wvalues == b.fitness.wvalues)

        if len(self.hof) > 0:
            n_best = min(50, len(self.hof))
            best_individuals = list(self.hof.items[:n_best])
            pop.extend(best_individuals)

        self.algorithm.set_population(pop)
        for i in range(20):
            self.algorithm(hof=self.hof, last_pop_hof=self.last_pop, iter=i, train_data=train_data, train_target=train_target)

        trees = []
        r2_scores = []
        for individual in self.hof:
            idx_lst = []
            for node_id in range(len(individual)):
                if 'ARG' in individual[node_id].name:
                    idx_lst.append([node_id, 'x' + individual[node_id].name[3:]])
                elif individual[node_id].name == 'add':
                    idx_lst.append([node_id, '+'])
                elif individual[node_id].name == 'sub':
                    idx_lst.append([node_id, '-'])
                elif individual[node_id].name == 'mul':
                    idx_lst.append([node_id, '*'])
                elif individual[node_id].name == 'div':
                    idx_lst.append([node_id, '/'])
                elif individual[node_id].name == 'sin':
                    idx_lst.append([node_id, 'sin'])
                elif individual[node_id].name == 'cos':
                    idx_lst.append([node_id, 'cos'])
                elif individual[node_id].name == 'exp':
                    idx_lst.append([node_id, 'exp'])
                elif individual[node_id].name == 'log':
                    idx_lst.append([node_id, 'log'])
                elif individual[node_id].name == 'rand101':
                    idx_lst.append([node_id, str(individual[node_id].value)])
                else:
                    idx_lst.append([node_id, individual[node_id].name])
            trees.append(idx_lst)
            r2_scores.append(self.compute_r2_score(individual, train_data, train_target))

        return trees, r2_scores, self.hof[0]

    def genfromtree(self, pset, idx_lst, init_values=None, type_=None, probs_random=False):
            if type_ is None:
                type_ = pset.ret
            expr = []
            rand101_counter = 0
            for node_id, node_type in enumerate(idx_lst):
                if node_type > self.n_arity + self.num_primitives - 1:
                    term = pset.terminals[type_][self.n_arity]
                    if isclass(term):
                        term = term()
                    if getattr(term, "name", None) == "rand101":
                        if init_values is not None:
                            if probs_random == True:
                                if random.random() < 0.8:
                                    term.value = init_values[rand101_counter]
                                else:
                                    term.value = generate_rounded_uniform(-1, 1, 6)
                            else:
                                term.value = init_values[rand101_counter]
                        else:
                            term.value = generate_rounded_uniform(-1, 1, 6)
                        rand101_counter += 1
                    expr.append(term)
                elif node_type > self.num_primitives - 1 and node_type < self.n_arity + self.num_primitives:
                    try:
                        term = pset.terminals[type_][node_type - self.num_primitives]
                    except IndexError:
                        _, _, traceback = sys.exc_info()
                        raise IndexError("The gp.generate function tried to add " \
                                         "a terminal of type '%s', but there is " \
                                         "none available." % (type_,)).with_traceback(traceback)
                    if isclass(term):
                        term = term()
                    expr.append(term)
                else:
                    try:
                        prim = pset.primitives[type_][node_type]
                    except IndexError:
                        _, _, traceback = sys.exc_info()
                        raise IndexError("The gp.generate function tried to add " \
                                         "a primitive of type '%s', but there is " \
                                         "none available." % (type_,)).with_traceback(traceback)
                    expr.append(prim)
            return expr

    def compute_r2_score(self, indi, data, target):
        func = self.toolbox.compile(expr=indi)
        preds = []
        for i in range(len(target)):
            try:
                pred = func(*data[i])
                preds.append(pred)
            except:
                preds.append(0.)
        if np.isfinite(preds).all():
            r2_score = sklearn.metrics.r2_score(target, numpy.asarray(preds))
        else:
            return -999.0
        return r2_score

    def evaluate(self, expr, inputs, outputs):
        func = self.toolbox.compile(expr=expr)
        preds = []
        for i in range(len(outputs)):
            try:
                pred = func(*inputs[i])
                preds.append(pred)
            except:
                preds.append(0.)
        preds = np.asarray(preds)
        r2_score = sklearn.metrics.r2_score(outputs, preds)
        return r2_score

    def evaluate_from_strexpr(self, idx_lst, init_values, inputs, outputs):
        deap_expr_list = self.genfromtree(self.pset, idx_lst, init_values, None, False)
        deap_tree = gp.PrimitiveTree(deap_expr_list)
        func = self.toolbox.compile(expr=deap_tree)
        preds = []
        for i in range(len(outputs)):
            try:
                pred = func(*inputs[i])
                preds.append(pred)
            except:
                preds.append(0.)
        preds = np.asarray(preds)
        r2_score = sklearn.metrics.r2_score(outputs, preds)
        return r2_score

    def optimize_constant(self, idx_lst, init_values, inputs, outputs):
        deap_expr_list = self.genfromtree(self.pset, idx_lst, init_values, None, False)
        deap_tree = gp.PrimitiveTree(deap_expr_list)

        indi = deap_tree
        primitiveset = self.pset
        train_X = inputs
        train_y = outputs
        const_opt = self.const_opt

        const_idxs = [i for i, node in enumerate(indi)
                      if isinstance(node, gp.Terminal) and not isinstance(node.value, str)]

        consts = [node.value for node in indi
                  if isinstance(node, gp.Terminal) and not isinstance(node.value, str)]
        if len(const_idxs) > 0:
            def obj(consts):
                for i, const in zip(const_idxs, consts):
                    indi[i].name = str(const)
                    indi[i].value = const
                f = gp.compile(indi, primitiveset)
                preds = []
                for i in range(len(train_y)):
                    try:
                        pred = f(*train_X[i])
                    except:
                        pred = 0.
                    preds.append(pred)
                preds = np.asarray(preds)
                if np.isfinite(preds).all():
                    return -1 / (1 + np.mean((train_y - preds) ** 2))
                else:
                    return 0

            x0 = np.asarray(consts)
            optimized_const = const_opt(obj, x0)
            optimized_const = np.round(optimized_const, 3)
            for i, const in zip(const_idxs, optimized_const):
                indi[i].name = str(const)
                indi[i].value = const

        # B4 fix: `individual` was undefined and `idx_lst` was never initialized.
        idx_lst = []
        for node_id in range(len(indi)):
            if 'ARG' in indi[node_id].name:
                idx_lst.append([node_id, 'x' + indi[node_id].name[3:]])
            elif indi[node_id].name == 'add':
                idx_lst.append([node_id, '+'])
            elif indi[node_id].name == 'sub':
                idx_lst.append([node_id, '-'])
            elif indi[node_id].name == 'mul':
                idx_lst.append([node_id, '*'])
            elif indi[node_id].name == 'div':
                idx_lst.append([node_id, '/'])
            elif indi[node_id].name == 'sin':
                idx_lst.append([node_id, 'sin'])
            elif indi[node_id].name == 'cos':
                idx_lst.append([node_id, 'cos'])
            elif indi[node_id].name == 'exp':
                idx_lst.append([node_id, 'exp'])
            elif indi[node_id].name == 'log':
                idx_lst.append([node_id, 'log'])
            elif indi[node_id].name == 'rand101':
                idx_lst.append([node_id, str(indi[node_id].value)])
            else:
                idx_lst.append([node_id, indi[node_id].name])

        return idx_lst
