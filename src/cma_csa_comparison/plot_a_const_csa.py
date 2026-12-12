import matplotlib.pyplot as plt
import numpy as np

import cma_csa_comparison.cma_step_size as cmaes


def y(t, cma):
    return (1 - cma.c_sigma) ** t


def main():
    cma = cmaes.CMAWithStepSize(np.asarray([0.0] * 10), 1.0)
    print(cma.c_sigma)
    x_val = np.linspace(1, 20)
    y_val = y(x_val, cma)
    under_error = np.where(y_val < 0.02, 1, 0)
    print(y_val)
    print(under_error)
    plt.plot(x_val, y_val)
    plt.scatter(3, y(3, cma), color="red")
    plt.scatter(4, y(4, cma), color="orange")
    print(y(4, cma))
    plt.show()


if __name__ == "__main__":
    main()
