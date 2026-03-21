import numpy as np
import math


def compute_log_stability_interaction(sigma_0: float, sigma_1: float,
                                       sigma_2: float, zeta_C: float,
                                       kappa_C: float, m: int, H: int,
                                       B: int) -> float:
    """Compute log10(1 + epsilon) for the curvature interaction term.

    Parameters
    ----------
    sigma_0 : float
        Activation function bound.
    sigma_1 : float
        Activation first-derivative bound.
    sigma_2 : float
        Activation second-derivative bound.
    zeta_C : float
        Local output layer norm bound.
    kappa_C : float
        Local weight matrix norm bound (scaled).
    m : int
        Network width.
    H : int
        Network depth.
    B : int
        Mini-batch size.

    Returns
    -------
    float
        log10(1 + epsilon).
    """
    # Hessian Lipschitz: Lip_grad_phi = 8*(sigma_2*sigma_0 + sigma_1^2*zeta_C) * [term + term^2]
    # where term = H * kappa_C^{H-1} / sqrt(m)
    term_hess = H * kappa_C ** (H - 1) / math.sqrt(m)
    lip_grad_phi = 8.0 * (sigma_2 * sigma_0 + sigma_1 ** 2 * zeta_C) * (term_hess + term_hess ** 2)

    # Loss Lipschitz for squared loss in bounded predictor regime
    lip_ell = 1.0 + sigma_0  # = 2 for tanh

    # Batch-normalized curvature interaction
    epsilon = B * lip_ell * lip_grad_phi

    return math.log10(1.0 + epsilon)


if __name__ == "__main__":
    result = compute_log_stability_interaction(1.0, 2.0, 2.0, 1.01, 1.01, 400, 1, 10)
    assert abs(result - 1.7137928479390603) < 1e-6
    print(f"PASS: log10(1+epsilon) = {result}")
