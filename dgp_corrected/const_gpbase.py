import random
from constant_optimizer import make_const_optimizer
import numpy as np
import sklearn
from collections import deque, defaultdict
from deap import tools, gp
from scipy.stats import pearsonr
from deap.algorithms import varAnd
from functools import partial
from itertools import compress

best_r2 = 100

def _eval_step(indi, pset, X, y, average_size):
    global best_r2
    func = gp.compile(indi, pset)
    preds = []
    for i in range(len(y)):
        try:
            pred = func(*X[i])
        except:
            pred = 0.
        preds.append(pred)
    preds = np.asarray(preds)
    if np.isfinite(preds).all():
        r2_score = sklearn.metrics.r2_score(y, preds)
        return -r2_score + 0.01 * max(len(indi), average_size) / average_size,
    else:
        return 100.,


class RunOneStepAlgorithm:
    def __init__(self, toolbox, cxpb, mutpb, verbose=__debug__, pset=None):
        self.toolbox = toolbox
        self.cxpb = cxpb
        self.mutpb = mutpb
        self.verbose = verbose

        self.logbook = tools.Logbook()
        self.logbook.header = ['gen', 'iter', 'pop_size', 'nevals', 'uncached_size', 'best_val', 'timer']

        self.population = None
        self.gen = 0
        self.pset = pset
        self.const_opt = make_const_optimizer("scipy")
        self.average_size = -1

    def set_population(self, population):
        self.population = population

    def __call__(self, hof=None, last_pop_hof=None, iter=None, train_data=None, train_target=None):
        self.train_data = train_data
        self.train_target = train_target
        offspring = self.toolbox.select_tournament(self.population, len(self.population))

        offspring = self._var_and(offspring)

        self.average_size = np.mean([len(p) for p in offspring])
        population, invalid_indi = self._eval(offspring)

        pop_size = len(population)
        nevals = len(invalid_indi)

        self.population[:] = offspring

        if hof is not None:
            hof.update(self.population)
            last_pop_hof.update(self.population)
            best_val = hof[0].fitness.values
        else:
            best_val = None

        self.logbook.record(gen=self.gen, iter=iter, pop_size=pop_size, nevals=nevals, best_val=best_val)

        if self.verbose:
            print(self.logbook.stream)

        self.gen += 1

        return nevals

    def _var_and(self, population):
        offspring = [self.toolbox.clone(indi) for indi in population]

        for i in range(1, len(offspring), 2):
            if random.random() < self.cxpb:
                offspring[i - 1], offspring[i] = self.toolbox.mate(offspring[i - 1], offspring[i])
                del offspring[i - 1].fitness.values, offspring[i].fitness.values

        for i in range(len(offspring)):
            if random.random() < self.mutpb:
                offspring[i], = self.toolbox.mutate(offspring[i])
                del offspring[i].fitness.values

        return offspring

    def _eval(self, population):
        evaluator = partial(_eval_step, 
                    pset=self.pset, 
                    X=self.train_data, 
                    y=self.train_target, 
                    average_size=self.average_size)
        invalid_indi = [indi for indi in population if not indi.fitness.valid]
        fitness = list(self.toolbox.cmap(evaluator, invalid_indi))
        for indi, fit in zip(invalid_indi, fitness):
            indi.fitness.values = fit

        return population, invalid_indi