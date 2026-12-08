import os
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


class AllTargetsHit(Exception):
    """Raised by TargetRecorder(stop_when_all_hit=True): nothing more to record, end the run."""


class TargetRecorder:
    """Wraps a fitness function and records after how many evaluations each target was hit.

    __call__(x) evaluates one point; evaluate_batch(X) evaluates rows of X with one call to
    batch_fn and records exactly the same evaluation indices as calling __call__ row by row.
    """

    def __init__(self, fitness_fn, f_global, targets, batch_fn=None, stop_when_all_hit=False):
        self.fitness_fn, self.f_global, self.targets = fitness_fn, f_global, targets
        self.batch_fn = batch_fn
        self.stop_when_all_hit = stop_when_all_hit
        self.n_evals = 0
        self.best_error = np.inf
        self.hit_evals = np.full(len(targets), np.inf)

    def __call__(self, x):
        f = self.fitness_fn(x)
        self.n_evals += 1
        error = f - self.f_global
        if error < self.best_error:
            self.best_error = error
            newly_hit = (error <= self.targets) & np.isinf(self.hit_evals)
            self.hit_evals[newly_hit] = self.n_evals
            self._check_all_hit()
        return f

    def evaluate_batch(self, X):
        assert self.batch_fn is not None, "evaluate_batch needs batch_fn"
        f = np.asarray(self.batch_fn(X), dtype=float)
        # best error so far after each evaluation of the batch (non-increasing)
        running_best = np.minimum.accumulate(np.minimum(f - self.f_global, self.best_error))
        pending = np.isinf(self.hit_evals)
        if np.any(pending):
            # first index with running_best <= target, via searchsorted on the non-decreasing -running_best
            first = np.searchsorted(-running_best, -self.targets[pending], side="left")
            hit = first < len(f)
            idx = np.flatnonzero(pending)[hit]
            self.hit_evals[idx] = self.n_evals + first[hit] + 1
        self.n_evals += len(f)
        self.best_error = float(running_best[-1]) if len(f) else self.best_error
        self._check_all_hit()
        return f

    def _check_all_hit(self):
        if self.stop_when_all_hit and not np.any(np.isinf(self.hit_evals)):
            raise AllTargetsHit


# CEC checkpoints: fractions of the budget at which the ECDF is evaluated (as in the DES paper)
BUDGET_FRACTIONS = np.array(
    [0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
)


def make_targets(n_targets=51, log_max=2.0, log_min=-8.0, power=1.0):
    """Targets 10^k with k from log_max down to log_min.

    k = log_min + (log_max - log_min) * (1 - u)^power, u = linspace(0, 1, n_targets).
    Default power = 1: evenly spaced exponents (10^2, 10^1.8, ..., 10^-8, as in COCO/BBOB), so
    the ECDF value is the mean fraction of the 10 decades between 10^2 and 10^-8 that a run
    got through (0.5 ~ best error 10^-3). power > 1 packs more targets near 10^log_min.
    """
    u = np.linspace(0.0, 1.0, n_targets)
    return 10.0 ** (log_min + (log_max - log_min) * (1.0 - u) ** power)


def checkpoint_evals(budget):
    """Numbers of evaluations at which CheckpointRecorder stores the best error."""
    return np.rint(BUDGET_FRACTIONS * budget).astype(np.int64)


class CheckpointRecorder:
    """Records the best error (f - f_global) after each checkpoint of the budget.

    Raw data for the ECDF: hits of any set of targets can be computed from it afterwards
    (see ecdf_curves).
    """

    def __init__(self, batch_fn, f_global, budget, stop_error=None):
        self.batch_fn, self.f_global = batch_fn, f_global
        self.checkpoints = checkpoint_evals(budget)
        # end the run once the error is this small: no target below it, nothing to record
        self.stop_error = stop_error
        self.n_evals = 0
        self.best_error = np.inf
        self.errors = np.full(len(self.checkpoints), np.nan)

    def evaluate_batch(self, X):
        f = np.asarray(self.batch_fn(X), dtype=float)
        if len(f) == 0:
            return f
        # best error so far after each evaluation of the batch (non-increasing)
        running_best = np.minimum.accumulate(np.minimum(f - self.f_global, self.best_error))
        n_before, self.n_evals = self.n_evals, self.n_evals + len(f)
        reached = (self.checkpoints > n_before) & (self.checkpoints <= self.n_evals)
        self.errors[reached] = running_best[self.checkpoints[reached] - n_before - 1]
        self.best_error = float(running_best[-1])
        if self.stop_error is not None and self.best_error <= self.stop_error:
            raise AllTargetsHit
        return f

    def checkpoint_errors(self):
        """Best error at every checkpoint; checkpoints after the end of the run (early stop,
        stalled run) keep the final best error, as the run would not get any worse."""
        return np.where(np.isnan(self.errors), self.best_error, self.errors)


# CEC convention: an error below 1e-8 counts as 0, i.e. the optimum is found
ERROR_FLOOR = 1e-8
# DES paper, p. 93: neighbouring targets differ by a factor of 10^0.2
PAPER_TARGET_STEP = 0.2


def paper_targets(q_low, q_high, step=PAPER_TARGET_STEP):
    """Targets of the DES paper (p. 93) for one problem and dimension.

    q_low, q_high: the lowest and the highest error reported by all compared algorithms. The
    targets form a log scale from q_high down to q_low, neighbours differ by a factor 10^step.
    """
    log_high, log_low = np.log10(q_high), np.log10(q_low)
    k = np.arange(int(np.floor((log_high - log_low) / step + 1e-9)) + 1)
    return 10.0 ** (log_high - step * k)


def problem_curve(errors, targets):
    """(runs, checkpoints) best errors -> fraction of (run, target) pairs hit at each checkpoint.

    The relative tolerance keeps a target computed as 10^log10(q) from missing q by rounding.
    """
    hit = np.asarray(errors)[:, :, np.newaxis] <= np.asarray(targets) * (1 + 1e-9)
    return hit.mean(axis=(0, 2))


def ecdf_curves(errors_per_alg, dims, pset_names, targets=None):
    """ECDF of every algorithm at the BUDGET_FRACTIONS checkpoints.

    errors_per_alg[i][n_dims][pset_name]: rows fn, seed, best error f - f* at each checkpoint.
    targets:
        None  - the DES paper definition (p. 93): per function and dimension, targets from
                paper_targets() between the lowest and the highest error of all algorithms in
                errors_per_alg, in all runs and at all checkpoints. The result depends on which
                algorithms are compared.
        array - the same error targets for every function.
    Errors are floored at ERROR_FLOOR. The curve of a function is the mean over its runs and
    targets; the curve of a group is the mean over its functions (each function weighs the same).

    Returns curves[i][n_dims][pset_idx], an array with one value per checkpoint.
    """
    curves = [{n_dims: [] for n_dims in dims} for _ in errors_per_alg]
    for n_dims in dims:
        for pset_name in pset_names:
            tables = [errors[n_dims][pset_name] for errors in errors_per_alg]
            fns = np.unique(np.concatenate([table[:, 0] for table in tables]))
            per_fn = np.zeros((len(tables), len(fns), len(BUDGET_FRACTIONS)))
            for j, fn in enumerate(fns):
                runs = [np.maximum(t[t[:, 0] == fn, 2:], ERROR_FLOOR) for t in tables]
                if targets is None:
                    everything = np.concatenate(runs)
                    fn_targets = paper_targets(everything.min(), everything.max())
                else:
                    fn_targets = np.asarray(targets)
                for i, run_errors in enumerate(runs):
                    # an algorithm without runs of fn (missing file) counts as hitting nothing
                    if len(run_errors):
                        per_fn[i, j] = problem_curve(run_errors, fn_targets)
            # no results at all for the group: a 0 line instead of the NaN of an empty mean
            group = per_fn.mean(axis=1) if len(fns) else per_fn.sum(axis=1)
            for i, curve in enumerate(group):
                curves[i][n_dims].append(curve)
    return curves


CURVE_STYLES = [
    dict(color="tab:blue", marker="s", ls="-"),
    dict(color="tab:orange", marker="o", ls="--", markerfacecolor="white"),
    dict(color="tab:green", marker="^", ls="-."),
    dict(color="tab:red", marker="D", ls=":"),
    dict(color="tab:purple", marker="v", ls="-", markerfacecolor="white"),
]


def plot_ecdf(curves, pset_names, budget_per_dim, labels, path="ecdf.png", title=None):
    """Grid of ECDF plots: rows = function groups, columns = dimensions, one curve per algorithm.

    curves[i][n_dims][pset_idx]: ECDF of the algorithm labels[i] at each BUDGET_FRACTIONS
    checkpoint (see ecdf_curves).
    """
    dims = list(curves[0])
    n_rows, n_cols = len(pset_names), len(dims)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(3.6 * n_cols, 3.0 * n_rows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    # Like in the DES paper: despite the "log10" label the x axis is linear in the budget,
    # x = log10(budget_per_dim) * fraction, so x = 4 is the full budget and x = 0.4 is 10% of it.
    x_grid = np.log10(budget_per_dim) * BUDGET_FRACTIONS

    for col, n_dims in enumerate(dims):
        for row, pset_name in enumerate(pset_names):
            ax = axes[row, col]
            for i, (alg_curves, label) in enumerate(zip(curves, labels, strict=True)):
                ax.plot(
                    x_grid,
                    alg_curves[n_dims][row],
                    markersize=4,
                    lw=1.8,
                    label=label,
                    **CURVE_STYLES[i % len(CURVE_STYLES)],
                )
            ax.set_ylim(-0.02, 1.02)
            ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            ax.grid(alpha=0.3)
            if row == 0:
                ax.set_title(f"D = {n_dims}")
            if col == 0:
                ax.set_ylabel(f"{pset_name}\n\nProportion of\nfunction + target pairs")
            if row == n_rows - 1:
                ax.set_xlabel("log10 of (f-evals / dimension)")

    # title (optional) on top, the legend below it (as many entries per row as fit, ~2.6 inch
    # each), the plots below the legend
    top = 1.0
    if title is not None:
        fig.suptitle(title, y=top, va="top", fontsize=10)
        top -= 0.25 / fig.get_figheight()
    ncol = max(1, min(len(labels), int(fig.get_figwidth() / 2.6)))
    legend_rows = -(-len(labels) // ncol)
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, top),
        ncol=ncol,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, top - 0.3 * legend_rows / fig.get_figheight()))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def results_file(results_dir, n_dims, pset_name, alg) -> Path:
    """Result file of one (dimension, function group, algorithm): one line per run."""
    name = f"D{n_dims}_{pset_name}_{alg}.txt".replace(":", "").replace(" ", "_")
    return Path(results_dir) / name


def _load_checkpoint_errors(results_dir, dims, pset_names, alg):
    """errors[n_dims][pset_name] -> (runs, 2 + checkpoints) array, rows: fn, seed, best errors.

    Rows are written by generate_ecdf_data(); a missing file gives an empty array (with a warning).
    """
    errors = {}
    for n_dims in dims:
        errors[n_dims] = {}
        for pset_name in pset_names:
            file = results_file(results_dir, n_dims, pset_name, alg)
            if file.exists() and file.stat().st_size > 0:
                rows = np.loadtxt(file, ndmin=2)
                if rows.shape[1] != 2 + len(BUDGET_FRACTIONS):
                    raise ValueError(
                        f"{file}: {rows.shape[1]} columns, expected {2 + len(BUDGET_FRACTIONS)} "
                        "(fn, seed, best error at each checkpoint) - written by an older pydes?"
                    )
                errors[n_dims][pset_name] = rows
            else:
                warnings.warn(f"missing results file {file}, plotting it as 0", stacklevel=2)
                errors[n_dims][pset_name] = np.empty((0, 2 + len(BUDGET_FRACTIONS)))
    return errors


# <project>/results, independent of the current working directory
DEFAULT_RESULTS_DIR = Path(
    os.environ.get("PYDES_RESULTS_DIR", Path(__file__).resolve().parents[2] / "results")
)


def plot_ecdf_from_experiments_results(
    results_dir=DEFAULT_RESULTS_DIR,
    dims=(10, 30, 50, 100),
    pset_names=(
        "F1-F3 (unimodal)",
        "F4-F10 (multimodal)",
        "F11-F20 (hybrid)",
        "F21-F30 (composition)",
    ),
    budget_per_dim=10000,
    algs=("cma", "cma + csa", "cma + sfa", "step"),
    labels=("CMA-ES", "CMA-ES + CSA", "CMA-ES + SFA"),
    targets=None,
    path="ecdf.png",
    title=None,
):
    """Load the result files written by generate_ecdf_data() and plot them with plot_ecdf.

    targets: None - targets of the DES paper, per function, between the lowest and the highest
    error of `algs` (see ecdf_curves); an array - the same error targets f - f* for every function.
    """
    if not Path(results_dir).is_dir():
        raise FileNotFoundError(f"results directory {Path(results_dir).resolve()} does not exist")
    errors_per_alg = [_load_checkpoint_errors(results_dir, dims, pset_names, alg) for alg in algs]
    curves = ecdf_curves(errors_per_alg, dims, pset_names, targets)
    plot_ecdf(curves, list(pset_names), budget_per_dim, labels=labels, path=path, title=title)
