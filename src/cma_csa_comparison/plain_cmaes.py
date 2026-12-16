"""Plain CMA-ES with an exchangeable step-size rule: a single start, without restarts.

The start begins in the centre of the search space. The initial step size is the standard deviation
of the uniform distribution over the search space, that is the mean width of the space divided by
the square root of twelve. The population has the default CMA-ES size, unless it is given. The run
ends when the termination criteria of the cmaes library fire or when the budget is used up, and
the checkpoints after an early end keep the final best error. The run also ends once the error
reaches ERROR_FLOOR, because nothing more can be recorded after that.
"""

import math
from contextlib import suppress

import numpy as np
from numpy.typing import NDArray
from pydes.ECDFVisualize import ERROR_FLOOR, AllTargetsHit, CheckpointRecorder

from cma_csa_comparison.cma_step_size import CMAWithStepSize, make_step_size
from cma_csa_comparison.cmaes_generation import budget_is_exhausted, run_generation


def run_plain_cmaes(
    problem, budget, initial_population_size, seed, step_size_rule: str, d_sigma_factor: float
) -> NDArray:
    """Best error at every budget checkpoint; initial_population_size None means the default."""
    recorder = CheckpointRecorder(
        problem.evaluate_batch, problem.f_global, budget, stop_error=ERROR_FLOOR
    )
    optimizer = make_optimizer(
        problem, initial_population_size, seed, step_size_rule, d_sigma_factor
    )
    with suppress(AllTargetsHit):
        while not budget_is_exhausted(recorder, budget) and not optimizer.should_stop():
            run_generation(optimizer, recorder, budget)
    return recorder.checkpoint_errors()


def make_optimizer(
    problem, population_size, seed, step_size_rule, d_sigma_factor
) -> CMAWithStepSize:
    if step_size_rule == "my":
        step_size_adaptation = make_step_size(step_size_rule, d_sigma_factor=d_sigma_factor)
    elif step_size_rule == "myalpha":
        step_size_adaptation = make_step_size(step_size_rule, alpha=d_sigma_factor)
    else:
        step_size_adaptation = make_step_size(step_size_rule)
    centre_of_search_space = (problem.lb + problem.ub) / 2
    mean_width_of_search_space = float(np.mean(problem.ub - problem.lb))
    standard_deviation_of_uniform_search = mean_width_of_search_space / math.sqrt(12)
    search_space_bounds = np.column_stack([problem.lb, problem.ub])
    return CMAWithStepSize(
        centre_of_search_space,
        standard_deviation_of_uniform_search,
        step_size=step_size_adaptation,
        record_mean_shift=step_size_adaptation.needs_mean_shift_history,
        active=False,
        bounds=search_space_bounds,
        seed=seed,
        population_size=population_size,
    )
