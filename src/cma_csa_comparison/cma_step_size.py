"""CMA-ES from ``cmaes`` with a pluggable step-size adaptation.

``cmaes.CMA`` has CSA hard-coded inside ``tell()``. ``CMAWithStepSize``
overrides ``tell()`` (a copy of the one from cmaes 0.13.1) and delegates the
sigma update to a ``StepSizeAdaptation`` object. It also records the history
of the mean shift m(g+1) - m(g).

To add your own rule: subclass ``StepSizeAdaptation``, implement ``setup``
(constants that depend on the dimension / population size) and ``update``
(return the new sigma), then register it in ``STEP_SIZE_RULES``. See
``MyStepSize`` below.

Choosing the rule::

    CMAWithStepSize(x0, 1.0, step_size="csa")      # default, same as cmaes.CMA
    CMAWithStepSize(x0, 1.0, step_size="none")     # constant sigma (or None)
    CMAWithStepSize(x0, 1.0, step_size=make_step_size("csa", c_sigma=0.3))

Usage::

    es = CMAWithStepSize(mean=x0, sigma=1.0, step_size="csa", seed=1)
    while not es.should_stop():
        solutions = [(x := es.ask(), f(x)) for _ in range(es.population_size)]
        es.tell(solutions)
    es.mean_shift_history   # (n_generations, n_dim)
    es.mean_shift_norms     # (n_generations,)
    es.mean_history         # (n_generations + 1, n_dim), starting at x0
"""

from __future__ import annotations

import copy
import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
from cmaes import CMA
from cmaes._cma import _EPS, _MEAN_MAX, _SIGMA_MAX


@dataclass(frozen=True)
class StepSizeContext:
    """Everything a step-size rule may need, for one generation.

    Solutions are sorted by fitness (best first). ``y_k`` are the steps
    (x_k - mean_old) / sigma ~ N(0, C), ``y_w`` is their weighted recombination,
    so mean_new = mean_old + cm * sigma * y_w.
    """

    generation: int  # already incremented: 1 for the first tell()
    n_dim: int
    popsize: int
    mu: int
    mu_eff: float
    weights: np.ndarray
    chi_n: float  # E||N(0, I)||
    sigma: float  # sigma used to sample this generation
    mean_old: np.ndarray
    mean_new: np.ndarray
    x_k: np.ndarray  # (popsize, n_dim), sorted
    y_k: np.ndarray  # (popsize, n_dim), sorted
    y_w: np.ndarray  # (n_dim,)
    fitness: np.ndarray  # (popsize,), sorted ascending
    C_inv_sqrt: np.ndarray  # C^(-1/2) = B D^(-1) B^T
    # Mean shifts m(g+1) - m(g) of the optimizer so far, the current one last
    # (mean_shift_history[-1] == mean_new - mean_old). Read only. Empty when
    # the optimizer runs with record_mean_shift=False.
    mean_shift_history: Sequence[np.ndarray]


class StepSizeAdaptation(ABC):
    """Base class for step-size rules. One instance holds the state of one run."""

    # Set to True in rules that read ctx.mean_shift_history: the optimizer then
    # refuses record_mean_shift=False.
    needs_mean_shift_history: bool = False

    @abstractmethod
    def setup(self, n_dim: int, popsize: int, mu_eff: float) -> None:
        """Called once by the optimizer, before the first generation."""

    @abstractmethod
    def update(self, ctx: StepSizeContext) -> float:
        """Return the sigma for the next generation."""


class NoAdaptation(StepSizeAdaptation):
    """No step-size adaptation: sigma stays at its initial value."""

    def setup(self, n_dim: int, popsize: int, mu_eff: float) -> None:
        pass

    def update(self, ctx: StepSizeContext) -> float:
        return ctx.sigma


class CSA(StepSizeAdaptation):
    """Cumulative step-size adaptation, exactly as in cmaes.CMA.

    With default arguments it reproduces cmaes.CMA bit for bit; pass
    ``c_sigma`` / ``d_sigma`` to change the constants.
    """

    def __init__(self, c_sigma: float | None = None, d_sigma: float | None = None):
        self._c_sigma_arg = c_sigma
        self._d_sigma_arg = d_sigma

    def setup(self, n_dim: int, popsize: int, mu_eff: float) -> None:
        default_c = (mu_eff + 2) / (n_dim + mu_eff + 5)
        self.c_sigma = self._c_sigma_arg if self._c_sigma_arg is not None else default_c
        self.d_sigma = (
            self._d_sigma_arg
            if self._d_sigma_arg is not None
            else 1 + 2 * max(0, math.sqrt((mu_eff - 1) / (n_dim + 1)) - 1) + self.c_sigma
        )
        self.p_sigma = np.zeros(n_dim)

    def update(self, ctx: StepSizeContext) -> float:
        c = self.c_sigma
        self.p_sigma = (1 - c) * self.p_sigma + math.sqrt(c * (2 - c) * ctx.mu_eff) * (
            ctx.C_inv_sqrt.dot(ctx.y_w)
        )
        norm_p_sigma = np.linalg.norm(self.p_sigma)
        return ctx.sigma * np.exp((c / self.d_sigma) * (norm_p_sigma / ctx.chi_n - 1))


class MyStepSize(StepSizeAdaptation):
    """Sigma rule driven by the directions of the last H mean shifts.

    S = H * ||mean of the last H unit shift directions||^2 is 1 on average under
    random selection (for any sampling shape), > 1 for consistent directions and
    < 1 for opposed ones. sqrt(S) plays the role of |p_sigma| / chi_n in CSA:
        ln sigma += (c_sigma / d_sigma) * (sqrt(S) - 1), clipped to [-1, 1] as in CSA.
    H = (2 - c_sigma) / c_sigma is the effective number of steps in CSA's path.
    """

    needs_mean_shift_history = True

    def __init__(self, history: int | None = None, d_sigma_factor: float | None = None):
        if history is not None and history < 2:
            raise ValueError("history must be at least 2")
        self.history = history
        self.d_sigma_factor = d_sigma_factor

    def setup(self, n_dim: int, popsize: int, mu_eff: float) -> None:
        self.c_sigma = (mu_eff + 2) / (n_dim + mu_eff + 5)
        # self.d_sigma_factor = (
        #     self.d_sigma_factor
        #     if self.d_sigma_factor is not None
        #     else math.sqrt(2 * ((1 - self.c_sigma) ** 2) / (1 + (1 - self.c_sigma) ** 2))
        # )
        self.d_sigma_factor = (
            self.d_sigma_factor
            if self.d_sigma_factor is not None
            else self._setup_d_sigma_factor(n_dim)
        )
        self.d_sigma = 1 + 2 * max(0, math.sqrt((mu_eff - 1) / (n_dim + 1)) - 1) + self.c_sigma
        self.d_sigma *= self.d_sigma_factor
        if self.history is None:
            self.history_size = math.ceil(np.log(0.05) / np.log(1 - self.c_sigma))
            # self.history_size = max(2, math.floor((2 - self.c_sigma) / self.c_sigma))
        else:
            self.history_size = self.history

    def _setup_d_sigma_factor(self, n_dim):
        d_sigma_factor = {10: 1.761131, 30: 2.117407, 50: 1.670831, 100: 1.256138}
        return d_sigma_factor.get(n_dim, 1.0)

    def update(self, ctx: StepSizeContext) -> float:
        recent = [s for s in ctx.mean_shift_history[-self.history_size :] if np.any(s)]
        if len(recent) < self.history_size:
            return ctx.sigma  # not enough (non-zero) shifts yet
        units = np.asarray(
            [
                ((1 - self.c_sigma) ** (self.history_size - 1 - i)) * (s / np.linalg.norm(s))
                for i, s in enumerate(recent)
            ]
        )
        # units = [s / np.linalg.norm(s) for s in recent]
        # signal = self.history_size * np.sum(np.mean(units, axis=0) ** 2)
        signal = (
            1
            / (np.sum([(1 - self.c_sigma) ** (2 * i) for i in range(self.history_size)]))
            * np.linalg.norm(np.sum(units, axis=0)) ** 2
        )  # S = H * a^2 >= 0
        log_step = (self.c_sigma / self.d_sigma) * ((signal - 1) / 2)
        return ctx.sigma * math.exp(min(1.0, max(-1.0, log_step)))


class MyStepSizeAlpha(StepSizeAdaptation):
    """Sigma rule driven by the directions of the last H mean shifts.

    S = H * ||mean of the last H unit shift directions||^2 is 1 on average under
    random selection (for any sampling shape), > 1 for consistent directions and
    < 1 for opposed ones. sqrt(S) plays the role of |p_sigma| / chi_n in CSA:
        ln sigma += (c_sigma / d_sigma) * (sqrt(S) - 1), clipped to [-1, 1] as in CSA.
    H = (2 - c_sigma) / c_sigma is the effective number of steps in CSA's path.
    """

    needs_mean_shift_history = True

    def __init__(self, history: int | None = None, alpha: float = 0.0):
        if history is not None and history < 2:
            raise ValueError("history must be at least 2")
        self.history = history
        self.alpha = alpha

    def setup(self, n_dim: int, popsize: int, mu_eff: float) -> None:
        self.c_sigma = (mu_eff + 2) / (n_dim + mu_eff + 5)
        self.d_sigma = 1 + 2 * max(0, math.sqrt((mu_eff - 1) / (n_dim + 1)) - 1) + self.c_sigma
        if self.history is None:
            self.history_size = math.ceil(np.log(0.05) / np.log(1 - self.c_sigma))
            # self.history_size = max(2, math.floor((2 - self.c_sigma) / self.c_sigma))
        else:
            self.history_size = self.history

    def update(self, ctx: StepSizeContext) -> float:
        recent = [s for s in ctx.mean_shift_history[-self.history_size :] if np.any(s)]
        if len(recent) < self.history_size:
            return ctx.sigma  # not enough (non-zero) shifts yet
        units = np.asarray(
            [
                ((1 - self.c_sigma) ** (self.history_size - 1 - i)) * (s / np.linalg.norm(s))
                for i, s in enumerate(recent)
            ]
        )
        # units = [s / np.linalg.norm(s) for s in recent]
        # signal = self.history_size * np.sum(np.mean(units, axis=0) ** 2)
        signal = (
            1
            / (np.sum([(1 - self.c_sigma) ** (2 * i) for i in range(self.history_size)]))
            * np.linalg.norm(np.sum(units, axis=0)) ** 2
        )  # S = H * a^2 >= 0
        if signal >= 1.5:
            return (1 + self.alpha) * ctx.sigma
        elif signal <= 0.5:
            return (1 - self.alpha) * ctx.sigma
        else:
            return ctx.sigma


# Names accepted by make_step_size() and CMAWithStepSize(step_size=...).
# Register every new rule here.
STEP_SIZE_RULES: dict[str, type[StepSizeAdaptation]] = {
    "none": NoAdaptation,
    "csa": CSA,
    "my": MyStepSize,
    "myalpha": MyStepSizeAlpha,
}


def make_step_size(name: str, **params) -> StepSizeAdaptation:
    """Build a rule by name, e.g. ``make_step_size("csa", c_sigma=0.3)``."""
    try:
        rule = STEP_SIZE_RULES[name]
    except KeyError:
        raise ValueError(
            f"unknown step-size rule {name!r}, available: {', '.join(STEP_SIZE_RULES)}"
        ) from None
    return rule(**params)


HSigmaMode = Literal["csa_path", "always_one"]


class CMAWithStepSize(CMA):
    """``cmaes.CMA`` with the CSA step replaced by ``step_size.update``.

    ``h_sigma``: CMA stalls the update of ``pc`` when the CSA path is long.
    - "csa_path": a CSA path with default constants is still accumulated, only
      for this test (it does not change sigma). With ``CSA()`` the run is
      identical to ``cmaes.CMA``.
    - "always_one": no stalling.

    ``step_size`` selects the sigma rule:
    - a name from ``STEP_SIZE_RULES`` ("csa", "none", "my", ...), built with
      default parameters;
    - ``None``: no adaptation, same as "none";
    - a ``StepSizeAdaptation`` instance, for non-default parameters, e.g.
      ``make_step_size("csa", c_sigma=0.3)`` or ``CSA(c_sigma=0.3)``.
    An instance is deep-copied, so one can be passed to many runs.

    ``active=False`` turns off the active (negative-weight) covariance update,
    like pycma's ``CMA_active=False``; cmaes.CMA always uses it.

    Learning-rate adaptation (``lr_adapt``) is not supported: it changes sigma.
    """

    def __init__(
        self,
        mean: np.ndarray,
        sigma: float,
        step_size: StepSizeAdaptation | str | None = "csa",
        h_sigma_mode: HSigmaMode = "csa_path",
        record_mean_shift: bool = True,
        active: bool = True,
        **kwargs,
    ):
        if kwargs.get("lr_adapt"):
            raise ValueError("lr_adapt changes sigma and is not supported")
        super().__init__(mean, sigma, **kwargs)
        if not active:
            # No negative weights: the covariance matrix only learns from the best mu
            # solutions (pycma CMA_active=False). The mean already uses only those.
            self._weights = np.maximum(self._weights, 0.0)
        if step_size is None:
            step_size = NoAdaptation()
        elif isinstance(step_size, str):
            step_size = make_step_size(step_size)
        if step_size.needs_mean_shift_history and not record_mean_shift:
            raise ValueError(
                f"{type(step_size).__name__} reads the mean shift history: "
                "record_mean_shift must be True"
            )
        self.step_size = copy.deepcopy(step_size)
        self.step_size.setup(self._n_dim, self._popsize, self._mu_eff)
        self._h_sigma_mode = h_sigma_mode
        self._record_mean_shift = record_mean_shift
        self._initial_mean = self._mean.copy()
        self._mean_shifts: list[np.ndarray] = []
        # cache of B·diag(D) for _sample_solution, valid while B is the same object
        self._BD: np.ndarray | None = None
        self._BD_source: np.ndarray | None = None

    @property
    def sigma(self) -> float:
        return self._sigma

    @property
    def c_sigma(self) -> float:
        return self.step_size.c_sigma

    def _sample_solution(self) -> np.ndarray:
        # Same as CMA._sample_solution, but B·diag(D) is computed once per eigendecomposition
        # instead of on every draw: it is an n^3 product, and with bounds ask() draws up to
        # n_max_resampling + 1 times per point. B * D gives bitwise the same matrix.
        B, D = self._eigen_decomposition()
        BD = self._BD
        if BD is None or self._BD_source is not B:
            BD = self._BD = B * D
            self._BD_source = B
        z = self._rng.randn(self._n_dim)  # ~ N(0, I)
        y = BD.dot(z)  # ~ N(0, C)
        return self._mean + self._sigma * y  # ~ N(m, σ^2 C)

    @property
    def mean_shift_history(self) -> np.ndarray:
        """Shift of the mean m(g+1) - m(g) per generation, shape (n_gen, n_dim)."""
        if not self._mean_shifts:
            return np.empty((0, self._n_dim))
        return np.array(self._mean_shifts)

    @property
    def mean_shift_norms(self) -> np.ndarray:
        """Euclidean length of the mean shift per generation, shape (n_gen,)."""
        return np.linalg.norm(self.mean_shift_history, axis=1)

    @property
    def mean_history(self) -> np.ndarray:
        """Mean before the first and after every generation, shape (n_gen + 1, n_dim)."""
        return self._initial_mean + np.vstack(
            [np.zeros(self._n_dim), np.cumsum(self.mean_shift_history, axis=0)]
        )

    def tell(self, solutions: list[tuple[np.ndarray, float]]) -> None:
        # Copy of cmaes 0.13.1 CMA.tell(); changes are marked with "CHANGED".
        assert len(solutions) == self._popsize, "Must tell popsize-length solutions."
        for s in solutions:
            assert np.all(np.abs(s[0]) < _MEAN_MAX), (
                f"Abs of all param values must be less than {_MEAN_MAX} to avoid overflow errors"
            )

        self._g += 1
        solutions.sort(key=lambda s: s[1])

        funhist_idx = 2 * (self.generation % self._funhist_term)
        self._funhist_values[funhist_idx] = solutions[0][1]
        self._funhist_values[funhist_idx + 1] = solutions[-1][1]

        B, D = self._eigen_decomposition()
        self._B, self._D = None, None

        x_k = np.array([s[0] for s in solutions])  # ~ N(m, σ^2 C)
        y_k = (x_k - self._mean) / self._sigma  # ~ N(0, C)

        # Selection and recombination
        mean_old = self._mean.copy()  # CHANGED
        y_w = np.sum(y_k[: self._mu].T * self._weights[: self._mu], axis=1)  # eq.41
        mean_shift = self._cm * self._sigma * y_w  # CHANGED
        self._mean += mean_shift
        if self._record_mean_shift:  # CHANGED
            self._mean_shifts.append(mean_shift)

        C_2 = cast(
            np.ndarray, cast(np.ndarray, B.dot(np.diag(1 / D))).dot(B.T)
        )  # C^(-1/2) = B D^(-1) B^T

        # CHANGED: step-size control delegated to the strategy.
        ctx = StepSizeContext(
            generation=self._g,
            n_dim=self._n_dim,
            popsize=self._popsize,
            mu=self._mu,
            mu_eff=self._mu_eff,
            weights=self._weights,
            chi_n=self._chi_n,
            sigma=self._sigma,
            mean_old=mean_old,
            mean_new=self._mean.copy(),
            x_k=x_k,
            y_k=y_k,
            y_w=y_w,
            fitness=np.array([s[1] for s in solutions]),
            C_inv_sqrt=C_2,
            mean_shift_history=self._mean_shifts,  # CHANGED
        )
        self._sigma = min(float(self.step_size.update(ctx)), _SIGMA_MAX)

        # CHANGED: h_sigma according to h_sigma_mode.
        if self._h_sigma_mode == "csa_path":
            self._p_sigma = (1 - self._c_sigma) * self._p_sigma + math.sqrt(
                self._c_sigma * (2 - self._c_sigma) * self._mu_eff
            ) * C_2.dot(y_w)
            norm_p_sigma = np.linalg.norm(self._p_sigma)
            h_sigma_cond_left = norm_p_sigma / math.sqrt(
                1 - (1 - self._c_sigma) ** (2 * (self._g + 1))
            )
            h_sigma_cond_right = (1.4 + 2 / (self._n_dim + 1)) * self._chi_n
            h_sigma = 1.0 if h_sigma_cond_left < h_sigma_cond_right else 0.0  # (p.28)
        else:
            h_sigma = 1.0

        # (eq.45)
        self._pc = (1 - self._cc) * self._pc + h_sigma * math.sqrt(
            self._cc * (2 - self._cc) * self._mu_eff
        ) * y_w

        # (eq.46)
        w_io = self._weights * np.where(
            self._weights >= 0,
            1,
            self._n_dim / (np.linalg.norm(C_2.dot(y_k.T), axis=0) ** 2 + _EPS),
        )

        delta_h_sigma = (1 - h_sigma) * self._cc * (2 - self._cc)  # (p.28)
        assert delta_h_sigma <= 1

        # (eq.47)
        rank_one = np.outer(self._pc, self._pc)
        rank_mu = np.sum(w_io.reshape(-1, 1, 1) * np.einsum("...i,...j->...ij", y_k, y_k), axis=0)

        self._C = (
            (1 + self._c1 * delta_h_sigma - self._c1 - self._cmu * np.sum(self._weights)) * self._C
            + self._c1 * rank_one
            + self._cmu * rank_mu
        )
