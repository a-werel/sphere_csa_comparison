"""One generation of CMA-ES under an evaluation budget, shared by the plain and the RB-IPOP runs.

A generation samples a whole population and evaluates as much of it as the remaining budget
allows. Only a fully evaluated population updates the search distribution: when the budget ends in
the middle of a generation, the evaluated points still count for the recorded errors, but the
distribution is left as it was, because the run is over anyway.
"""

import numpy as np


def run_generation(optimizer, recorder, budget) -> None:
    population = np.array([optimizer.ask() for _ in range(optimizer.population_size)])
    remaining_evaluations = budget - recorder.n_evals
    affordable_population = population[:remaining_evaluations]
    objective_values = recorder.evaluate_batch(affordable_population)
    whole_population_was_evaluated = len(affordable_population) == len(population)
    if whole_population_was_evaluated:
        optimizer.tell(list(zip(population, objective_values, strict=True)))


def budget_is_exhausted(recorder, budget) -> bool:
    return recorder.n_evals >= budget
