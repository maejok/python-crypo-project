import numpy as np
import math


def compute_jacobian_lipschitz(sigma_2: float, n: int, m: int) -> float:
    """Compute the Jacobian Lipschitz constant for a smooth-activation network.

    Parameters
    ----------
    sigma_2 : float
        Supremum of the activation second derivative.
    n : int
        Number of training samples (all assumed unit-norm).
    m : int
        Network width.

    Returns
    -------
    float
        The Jacobian Lipschitz constant L.
    """
    # L = sigma_2 * sqrt(sum_j ||x_j||^4) / sqrt(m)
    # With unit-norm inputs: sum_j ||x_j||^4 = n
    sum_x4 = float(n)
    return sigma_2 * math.sqrt(sum_x4) / math.sqrt(m)


if __name__ == "__main__":
    result = compute_jacobian_lipschitz(2.0, 50, 400)
    assert abs(result - 0.7071067811865476) < 1e-8
    print(f"PASS: L = {result}")
