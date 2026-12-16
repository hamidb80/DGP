import time
import warnings
from const_inference_utils import optimize_with_gradient, diversification, compute_r2_score, compute_r2_score_with_strexpr, optimize_const_value
from dataloader import get_dataset, getDLBCL
from const_parallelgp import GP
import random
import re
import time

TAG = 'const_main'

pattern = re.compile(r'(?<![A-Za-z0-9_])-?\d+(?:\.\d+)?(?![A-Za-z0-9_])')
def normalize(expr: str) -> str:
    return pattern.sub('rand101', expr)

def train(start_expr, num_gen, num_epoch, train_d, train_t, test_d, test_t, num_fea, primitive_lst, initial_samples=50):
    variables = [f"x{i}" for i in range(num_fea)]
    unary_ops = ['sin'] # , 'cos', 'log', 'exp']
    binary_ops = ['+', '-', '*'] # , '/']
    primitive_lst_op = unary_ops + binary_ops

    def generate_expr(depth=0, max_depth=3):
        if depth >= max_depth:
            return random.choice(variables)

        op = random.choice(primitive_lst_op)
        
        if op in binary_ops:
            left = generate_expr(depth + 1, max_depth)
            right = generate_expr(depth + 1, max_depth)
            return f"({left} {op} {right})"
        else:  # unary op
            operand = generate_expr(depth + 1, max_depth)
            return f"{op}({operand})"
    
    start_expr = [generate_expr() for _ in range(initial_samples)]

    best_individual = None
    best_expr = ['x1', -100]
    current_set = set(start_expr)
    existing_set = set(start_expr)
    gp_model = GP(n_arity=num_fea)
    normalized_existing = None
    start_time = time.time()

    for gen in range(num_gen):
        expr_lst = []
        print('current_set', current_set)
        if gen == 0:
            exprs_num = 500
        else:
            exprs_num = 400
            aux_expr = [generate_expr() for _ in range(2)]
            for expr in aux_expr:
                current_set.add(expr)

        begin_gd_time = time.time()
        print(TAG, 'gradient optimize begin time:', time.asctime(time.localtime(begin_gd_time)))
        new_expr = optimize_with_gradient(current_set, num_epoch, train_d, train_t, num_fea, primitive_lst.copy(), exprs_num)
        print(current_set)
        expr_lst.extend(new_expr)
        total_gd_time = time.time() - begin_gd_time
        print(TAG, f"Gradient Optimize Time={total_gd_time:.2f}s")

        begin_diver_time = time.time()
        print(TAG, 'diversification optimize begin time:', time.asctime(time.localtime(begin_diver_time)))
        expr_lst, exprwithscore_lst, best_indi = diversification(gp_model, expr_lst, train_d, train_t, primitive_lst, gen)
        total_diver_time = time.time() - begin_diver_time
        print(TAG, f"Diversification Optimize Time={total_diver_time:.2f}s")

        exprwithscore_lst = sorted(exprwithscore_lst, key=lambda x: x[1], reverse=True)

        top1_expr_in_gen = exprwithscore_lst[0][0]
        top1_score_in_gen = exprwithscore_lst[0][1]

        if top1_score_in_gen > best_expr[1]:
            best_expr = [top1_expr_in_gen, top1_score_in_gen]
            best_individual = best_indi
            r2_from_str = compute_r2_score_with_strexpr(top1_expr_in_gen, primitive_lst, train_d, train_t, gp_model)
            print('New Best! generation:{}, best expression:{}, r2_score:{}, r2_score_from_str:{}'.format(gen, top1_expr_in_gen, top1_score_in_gen, r2_from_str))
        else:
            print('generation:{}, best expression:{}, r2_score:{}'.format(gen, top1_expr_in_gen, top1_score_in_gen))

        compare_similar_time = time.time()
        if normalized_existing is None:
            normalized_existing = {normalize(e) for e in existing_set}
        next_expr = None
        new_expr_score = None
        for expr, score in exprwithscore_lst:
            norm_expr = normalize(expr)
            if norm_expr not in normalized_existing:
                next_expr, new_expr_score = expr, score
                normalized_existing.add(norm_expr)
                existing_set.add(expr)
                break
        current_set = {next_expr}
        total_compare_similar_time = time.time() - compare_similar_time
        print(TAG, 'start_expr=', next_expr, new_expr_score, f"Compare Similar Time={total_compare_similar_time:.2f}s")

    print(TAG, 'search is ended, search time=', time.time() - start_time)
    test_r2_score = compute_r2_score(best_individual, test_d, test_t, gp_model)
    test_r2_score_whit_strexpr = compute_r2_score_with_strexpr(best_expr[0], primitive_lst, test_d, test_t, gp_model)
    found_expression = best_expr[0]
    print(TAG, 'Finally found expression is {}, \n training R2 score is {}, test R2 score is {}, size is {}'
          .format(found_expression, best_expr[1], test_r2_score, best_individual.__len__()))
    gp_model.pool.close()


def training_with_time_limit(max_iters, initial_exprlst, max_gen, max_epoch, dataset_name):
    import torch
    for i in range(max_iters):
        print('-------------------------turn{}--------------------'.format(i))
        # primitive_lst = ['+', '-', '*', '/', 'sin', 'cos', 'exp', 'log']
        # X, y, num_points, num_fea = get_dataset(dataset_name, seed=32)
        primitive_lst = ['+', '-', '*', 'sin'] # 'cos', 'exp', 'log']
        num_points, num_fea = 2000, 1
        X = torch.linspace(-10, 10, 2000)
        y = torch.sin(X) ** 2 + X ** 5 + X
        y = y.detach().cpu().numpy()
        X = X.detach().cpu().numpy()
        if X.ndim == 1: X = X.reshape(-1, 1)

        # X, y, num_points, num_fea = getDLBCL()
        for j in range(num_fea):
            primitive_lst.append('x' + str(j))
        slice = int(num_points * 0.75)
        train_data = X[:slice]
        train_target = y[:slice]
        test_data = X[slice:]
        test_target = y[slice:]
        start_time = time.time()
        train(initial_exprlst, max_gen, max_epoch, train_data, train_target, test_data, test_target, num_fea,
              primitive_lst)
        end_time = time.time()
        print('Search Time:', end_time - start_time)


if __name__ == "__main__":
    warnings.filterwarnings('ignore')
    generations = 10
    start_expr_lst = ['']
    epochs = 5000
    dataset_name = '616_fri_c4_500_50'
    iterations = 10
    training_with_time_limit(iterations, start_expr_lst, generations, epochs, dataset_name)
