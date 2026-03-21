import numpy as np
import math


def compute_convergence_exponents(lam_sq: float, nu: float) -> float:
    """Compute the sum of the two convergence rate exponents.

    Parameters
    ----------
    lam_sq : float
        Minimum eigenvalue parameter (lambda-squared) of the kernel.
    nu : float
        Strong convexity parameter of the loss.

    Returns
    -------
    float
        Sum of the two convergence rate exponents R_c + R_a.
    """
    # Optimal constant damping: rho* = lam_sq / (1 + lam_sq)
    # Rate simplifies to R_c = nu * (1 + lam_sq)
    R_c = nu * (1.0 + lam_sq)

    # Adaptive damping with a=1: R_a = 2*nu*(1+a*lam_sq)/(1+a) = nu*(1+lam_sq)
    a = 1.0
    R_a = 2.0 * nu * (1.0 + a * lam_sq) / (1.0 + a)

    return R_c + R_a


if __name__ == "__main__":
    result = compute_convergence_exponents(0.005, 1.0)
    assert abs(result - 2.01) < 1e-8
    print(f"PASS: R_c + R_a = {result}")
