"""CMA-ES (cmaes) with different step-size rules on CEC2017; result files and ECDF plots.

The optimizer of the experiment is chosen by the environment variable CMA_OPTIMIZER: "cmaes", the
default, is a single CMA-ES start without restarts, and "rb-ipop-cmaes" is RB-IPOP-CMA-ES with
restarts. Every optimizer keeps its results in its own directory, so the two never mix.

Run: ``uv run python -m cma_csa_comparison.compare_cma [variant ...]``
or:  ``CMA_OPTIMIZER=rb-ipop-cmaes uv run python -m cma_csa_comparison.compare_cma [variant ...]``
"""

import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from pydes.CECProblem import CECProblem
from pydes.ECDFVisualize import (
    make_targets,
    plot_ecdf_from_experiments_results,
    results_file,
)

from cma_csa_comparison.plain_cmaes import run_plain_cmaes
from cma_csa_comparison.rb_ipop_cmaes import run_rb_ipop_cmaes

SEED = 2137
N_RUNS = 25
DIMS = [10, 30, 50, 100]
# SLURM sets this to --cpus-per-task; locally fall back to all cores
N_WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
BUDGET_PER_DIM = 10000  # budget = BUDGET_PER_DIM * n_dims

OPTIMIZERS = {
    "cmaes": run_plain_cmaes,
    "rb-ipop-cmaes": run_rb_ipop_cmaes,
}
DEFAULT_OPTIMIZER = "cmaes"
OPTIMIZER_LABELS = {
    "cmaes": "CMA",
    "rb-ipop-cmaes": "RB-IPOP-CMA",
}
TARGETS = make_targets()

# Official CEC2017 groups (cecpy numbering, F2 kept)
PSETS = {
    "F1-F3 (unimodal)": range(1, 4),
    "F4-F10 (multimodal)": range(4, 11),
    "F11-F20 (hybrid)": range(11, 21),
    "F21-F30 (composition)": range(21, 31),
}
PSET_NAMES = list(PSETS)

# Compared variants: name (used in result file names and on the command line) -> step-size rule
# of cma_step_size.STEP_SIZE_RULES. A constant-sigma variant ("none") is left out: with
# sigma0 ~ 58 nearly every point falls outside the bounds and is resampled, so runs are very slow.
CMA_VARIANTS = {
    "csa": ["csa", None],
    "sfa": ["my", 1.0],
    "sfa_alpha_0.01": ["myalpha", 0.01],
    "sfa_alpha_0.1": ["myalpha", 0.1],
    "sfa_alpha_0.05": ["myalpha", 0.05],
}
STEP_SIZE_LABELS = {
    "csa": "CSA",
    "sfa": "SFA",
    "sfa_alpha_0.01": "SFA, alpha = 0.01",
    "sfa_alpha_0.1": "SFA, alpha=0.1",
    "sfa_alpha_0.05": "SFA, alpha=0.05",
}


def results_directory(optimizer: str) -> Path:
    """CMA_RESULTS_DIR when it is set, ~/cmaes_results/<optimizer> otherwise. Not relative to
    __file__: with `uv sync --no-editable` (cluster) this module lives in site-packages. Not
    pydes' DEFAULT_RESULTS_DIR either: it holds the DES experiments, with their own *_cma.txt."""
    explicitly_chosen_directory = os.environ.get("CMA_RESULTS_DIR")
    if explicitly_chosen_directory:
        return Path(explicitly_chosen_directory)
    return Path.home() / "cmaes_results" / optimizer


def run_cmaes(problem, budget, popsize, seed, variant: str, optimizer: str) -> NDArray:
    """One run of the chosen optimizer. Returns the best error f - f* at each checkpoint of
    BUDGET_FRACTIONS."""
    run_optimizer = OPTIMIZERS[optimizer]
    return run_optimizer(
        problem, budget, popsize, seed, CMA_VARIANTS[variant][0], CMA_VARIANTS[variant][1]
    )


class Task(NamedTuple):
    """One independent run: one CMA-ES variant on one CEC2017 function, dimension and seed."""

    fn: int  # CEC2017 function number, 1..30
    n_dims: int
    pset_name: str  # function group, used for the result file name
    variant: str  # key of CMA_VARIANTS
    seed: int
    optimizer: str  # key of OPTIMIZERS


def _run_task(task: Task):
    """Worker: one run of one variant. Returns the task and its checkpoint errors; the main
    process writes them."""
    start = time.perf_counter()
    problem = CECProblem(task.fn, task.n_dims)
    budget = BUDGET_PER_DIM * task.n_dims
    errors = run_cmaes(problem, budget, None, task.seed, task.variant, task.optimizer)
    return task, errors, time.perf_counter() - start


def make_tasks(
    dims=DIMS, n_runs=N_RUNS, variants=tuple(CMA_VARIANTS), optimizer=DEFAULT_OPTIMIZER
) -> list[Task]:
    """Every run of the experiment, the most expensive first."""
    tasks = [
        # the same seeds for every variant
        Task(fn, n_dims, pset_name, variant, seed=SEED + run, optimizer=optimizer)
        for n_dims in dims
        for pset_name, fns in PSETS.items()
        for fn in fns
        for variant in variants
        for run in range(n_runs)
    ]
    return sorted(tasks, key=lambda task: (task.n_dims, task.fn), reverse=True)


def generate_ecdf_data(results_dir, tasks=None, n_workers=N_WORKERS):
    tasks = make_tasks() if tasks is None else tasks
    results_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(tasks)} runs on {n_workers} workers, saving to {results_dir}", flush=True)
    start = time.perf_counter()
    with mp.Pool(n_workers) as pool:
        # imap_unordered: a failing run raises here instead of being lost silently, and every
        # result is written as soon as it arrives (only this process writes the files)
        for done, (task, errors, seconds) in enumerate(pool.imap_unordered(_run_task, tasks), 1):
            file = results_file(results_dir, task.n_dims, task.pset_name, task.variant)
            # one line per run: fn, seed, best error at each checkpoint of BUDGET_FRACTIONS
            with open(file, "a") as f:
                np.savetxt(f, np.concatenate([[task.fn, task.seed], errors])[np.newaxis, :])
            print(
                f"[{done}/{len(tasks)}, {time.perf_counter() - start:.0f}s] D={task.n_dims} "
                f"F{task.fn} {task.variant} seed={task.seed}: {seconds:.1f}s",
                flush=True,
            )


def plot_results(results_dir, optimizer=DEFAULT_OPTIMIZER, dims=DIMS, fixed_targets=TARGETS):
    """ecdf.png: targets of the DES paper (per function, between the lowest and the highest error
    of the compared variants); ecdf_fixed_targets.png: the same targets f - f* for every function."""
    common = dict(
        dims=tuple(dims),
        pset_names=tuple(PSET_NAMES),
        budget_per_dim=BUDGET_PER_DIM,
        algs=tuple(CMA_VARIANTS),
        labels=tuple(
            f"{OPTIMIZER_LABELS[optimizer]} + {STEP_SIZE_LABELS[variant]}"
            for variant in CMA_VARIANTS
        ),
    )
    plot_ecdf_from_experiments_results(
        results_dir,
        targets=None,
        path=results_dir / "ecdf.png",
        title="Targets per function: 10^0.2 steps between the best and the worst error",
        **common,
    )
    plot_ecdf_from_experiments_results(
        results_dir,
        targets=fixed_targets,
        path=results_dir / "ecdf_fixed_targets.png",
        title="Fixed targets f - f* from 1e2 to 1e-8",
        **common,
    )


def main():
    """No arguments: every variant; `csa sfa`: only these variants, e.g. to add a new variant to
    the results of the others (same seeds). PYDES_DIMS=10,30 runs only these dimensions and
    CMA_OPTIMIZER chooses the optimizer. The plots always show every variant of CMA_VARIANTS and
    every dimension of DIMS."""
    optimizer = os.environ.get("CMA_OPTIMIZER", DEFAULT_OPTIMIZER)
    if optimizer not in OPTIMIZERS:
        raise SystemExit(f"unknown optimizer {optimizer!r}, known: {list(OPTIMIZERS)}")
    variants = tuple(sys.argv[1:]) or tuple(CMA_VARIANTS)
    unknown = [v for v in variants if v not in CMA_VARIANTS]
    if unknown:
        raise SystemExit(f"unknown variants {unknown}, known: {list(CMA_VARIANTS)}")
    dims = (
        [int(d) for d in os.environ["PYDES_DIMS"].split(",")]
        if os.environ.get("PYDES_DIMS")
        else DIMS
    )
    unknown = [d for d in dims if d not in DIMS]
    if unknown:
        raise SystemExit(f"unknown dimensions {unknown}, known: {DIMS}")
    results_dir = results_directory(optimizer)
    tasks = make_tasks(dims=dims, variants=variants, optimizer=optimizer)
    generate_ecdf_data(results_dir, tasks=tasks)
    plot_results(results_dir, optimizer=optimizer)


if __name__ == "__main__":
    main()
