"""RB-IPOP-CMA-ES (Biedrzycki, CEC 2017) with an exchangeable step-size rule.

The first start of the evolution strategy begins at the best of one hundred uniformly random points
of the search space, and every restart begins at a new uniformly random point. Every start begins
with the step size seven. The first start has four times the default CMA-ES population, and every
restart doubles the population of the previous start: this is the IPOP restart scheme. A start ends
when the termination criteria of the cmaes library fire, or when the mean of the search
distribution stagnates. The mean is evaluated every 10 + ceil(30 * dimension / population size)
generations, and it stagnates when two consecutive evaluations differ by less than 1e-8. Every
evaluation counts in the budget, the random starting candidates and the evaluations of the mean as
well. The run ends early once the error reaches ERROR_FLOOR, because nothing more can be recorded
after that.
"""

import math
from contextlib import suppress

import numpy as np
from numpy.typing import NDArray
from pydes.ECDFVisualize import ERROR_FLOOR, AllTargetsHit, CheckpointRecorder

from cma_csa_comparison.cma_step_size import CMAWithStepSize, make_step_size

INITIAL_STEP_SIZE = 7.0
NUMBER_OF_RANDOM_START_CANDIDATES = 100
MEAN_STAGNATION_TOLERANCE = 1e-8
LARGEST_RESTART_SEED = 2**31


def run_rb_ipop_cmaes(
    problem, budget, initial_population_size, seed, step_size_rule: str
) -> NDArray:
    """Best error at every budget checkpoint; initial_population_size None means the RB-IPOP one."""
    recorder = CheckpointRecorder(
        problem.evaluate_batch, problem.f_global, budget, stop_error=ERROR_FLOOR
    )
    random_generator = np.random.default_rng(seed)
    population_size = initial_population_size or rb_ipop_initial_population_size(problem.n_dims)
    with suppress(AllTargetsHit):
        starting_point = best_of_random_points(problem, recorder, budget, random_generator)
        while not budget_is_exhausted(recorder, budget):
            restart_seed = int(random_generator.integers(LARGEST_RESTART_SEED))
            optimizer = make_optimizer(
                problem, starting_point, population_size, restart_seed, step_size_rule
            )
            run_until_restart(optimizer, recorder, budget)
            population_size *= 2
            starting_point = random_generator.uniform(problem.lb, problem.ub)
    return recorder.checkpoint_errors()


def run_until_restart(optimizer, recorder, budget) -> None:
    generations_between_mean_checks = 10 + math.ceil(
        30 * optimizer.dim / optimizer.population_size
    )
    previous_mean_value = math.inf
    while not budget_is_exhausted(recorder, budget) and not optimizer.should_stop():
        run_generation(optimizer, recorder, budget)
        mean_check_is_due = optimizer.generation % generations_between_mean_checks == 0
        if budget_is_exhausted(recorder, budget) or not mean_check_is_due:
            continue
        mean_as_one_point_batch = optimizer.mean[np.newaxis, :]
        mean_value = float(recorder.evaluate_batch(mean_as_one_point_batch)[0])
        mean_has_stagnated = abs(mean_value - previous_mean_value) < MEAN_STAGNATION_TOLERANCE
        if mean_has_stagnated:
            return
        previous_mean_value = mean_value


def run_generation(optimizer, recorder, budget) -> None:
    population = np.array([optimizer.ask() for _ in range(optimizer.population_size)])
    remaining_evaluations = budget - recorder.n_evals
    affordable_population = population[:remaining_evaluations]
    objective_values = recorder.evaluate_batch(affordable_population)
    whole_population_was_evaluated = len(affordable_population) == len(population)
    if whole_population_was_evaluated:
        optimizer.tell(list(zip(population, objective_values, strict=True)))


def make_optimizer(problem, starting_point, population_size, seed, step_size_rule):
    step_size_adaptation = make_step_size(step_size_rule)
    search_space_bounds = np.column_stack([problem.lb, problem.ub])
    return CMAWithStepSize(
        starting_point,
        INITIAL_STEP_SIZE,
        step_size=step_size_adaptation,
        record_mean_shift=step_size_adaptation.needs_mean_shift_history,
        active=False,
        bounds=search_space_bounds,
        seed=seed,
        population_size=population_size,
    )


def best_of_random_points(problem, recorder, budget, random_generator) -> NDArray:
    candidate_count = min(NUMBER_OF_RANDOM_START_CANDIDATES, budget)
    candidates = random_generator.uniform(
        problem.lb, problem.ub, size=(candidate_count, problem.n_dims)
    )
    objective_values = recorder.evaluate_batch(candidates)
    best_candidate_index = np.argmin(objective_values)
    return candidates[best_candidate_index]


def rb_ipop_initial_population_size(dimension) -> int:
    default_cmaes_population_size = 4 + math.floor(3 * math.log(dimension))
    return 4 * default_cmaes_population_size


def budget_is_exhausted(recorder, budget) -> bool:
    return recorder.n_evals >= budget
