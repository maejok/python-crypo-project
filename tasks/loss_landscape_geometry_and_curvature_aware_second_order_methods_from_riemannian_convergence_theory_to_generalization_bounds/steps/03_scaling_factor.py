import numpy as np
import math


def compute_log_scaling_factor(mu: float, sigma_2: float, g0: float,
                               n: int, nu: float, lam_sq: float) -> float:
    """Compute the base-10 logarithm of the minimum output scaling.

    Parameters
    ----------
    mu : float
        Gradient Lipschitz constant of the loss.
    sigma_2 : float
        Activation second-derivative bound.
    g0 : float
        Initial empirical risk value.
    n : int
        Number of unit-norm training samples.
    nu : float
        Strong convexity parameter.
    lam_sq : float
        Kernel minimum eigenvalue parameter.

    Returns
    -------
    float
        log10 of the minimum scaling factor alpha_min * sqrt(m).
    """
    # sum ||x_j||^4 = n for unit-norm inputs
    sum_x4 = float(n)
    # alpha_min * sqrt(m) = mu * sigma_2 * sqrt(2*g0*sum_x4) / nu^{3/2} / lam_sq
    alpha_min_sqrtm = mu * sigma_2 * math.sqrt(2.0 * g0 * sum_x4) / (nu ** 1.5) / lam_sq
    return math.log10(alpha_min_sqrtm)


if __name__ == "__main__":
    result = compute_log_scaling_factor(1.0, 2.0, 2.0, 50, 1.0, 0.005)
    assert abs(result - 3.752574989159953) < 1e-6
    print(f"PASS: log10(alpha_min*sqrt(m)) = {result}")
