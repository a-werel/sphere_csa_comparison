from functools import cache

import numpy as np
from cecpy.benchmark import CECEdition, CECEvaluator
from numpy.typing import NDArray

# Official CEC2017 numbering (F1..F30, F2 included); cecpy is checked against the organisers'
# C code.
# NOTE: opfunu's cec2017.Fk2017 is NOT the official Fk (it drops F2 and renumbers the rest).
CEC2017_NAMES = {
    1: "Bent Cigar",
    2: "Sum of Different Power",
    3: "Zakharov",
    4: "Rosenbrock",
    5: "Rastrigin",
    6: "Expanded Schaffer F6",
    7: "Lunacek Bi-Rastrigin",
    8: "Non-Continuous Rastrigin",
    9: "Levy",
    10: "Schwefel",
    **{fn: f"Hybrid Function {fn - 10}" for fn in range(11, 21)},
    **{fn: f"Composition Function {fn - 20}" for fn in range(21, 31)},
}


@cache
def _evaluator(n_dims: int) -> CECEvaluator:
    # The evaluator is not picklable and loads all CEC2017 data for n_dims (shifts, rotations),
    # so each worker process builds it once, on first use.
    return CECEvaluator(CECEdition.CEC2017, [n_dims])


class CECProblem:
    """CEC2017 problem `fn` in `n_dims` dimensions, on [-100, 100]^n, optimum value 100 * fn.

    Holds only (fn, n_dims), so it can be sent to worker processes.
    """

    def __init__(self, fn: int, n_dims: int):
        self.fn, self.n_dims = fn, n_dims
        self.lb = np.full(n_dims, -100.0)
        self.ub = np.full(n_dims, 100.0)
        self.f_global = 100.0 * fn
        self.name = f"F{fn}: {CEC2017_NAMES[fn]}"

    def evaluate_batch(self, X: NDArray) -> NDArray:
        """X: (k, n_dims), one point per row -> (k,) raw f values (with the 100 * fn offset)."""
        # cecpy reads its input as row-major (n_dims, k) memory, one point per COLUMN. A plain X.T
        # view is not C-contiguous and gives silently wrong values, so copy it explicitly.
        columns = np.ascontiguousarray(np.asarray(X, dtype=np.float64).T)
        return np.asarray(_evaluator(self.n_dims)(self.fn, columns))

    def evaluate(self, x: NDArray) -> float:
        return float(self.evaluate_batch(np.asarray(x).reshape(1, -1))[0])
