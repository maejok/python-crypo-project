import numpy as np
import math


def compute_predictor_lipschitz(sigma_0: float, sigma_1: float,
                                 kappa_0: float, zeta_0: float,
                                 lam_sq: float, L: float,
                                 m: int, H: int) -> float:
    """Compute the Lipschitz constant of the neural network predictor.

    Parameters
    ----------
    sigma_0 : float
        Activation function bound.
    sigma_1 : float
        Activation first-derivative bound.
    kappa_0 : float
        Initialization weight matrix norm (scaled).
    zeta_0 : float
        Initialization output layer norm.
    lam_sq : float
        Kernel minimum eigenvalue parameter.
    L : float
        Jacobian Lipschitz constant.
    m : int
        Network width.
    H : int
        Network depth.

    Returns
    -------
    float
        The predictor Lipschitz constant Lip_phi.
    """
    lam_val = math.sqrt(lam_sq)
    # Positively invariant set radius
    r_C = 2.0 * lam_val / L
    # Local geometry parameters
    kappa_C = kappa_0 + r_C / math.sqrt(m)
    zeta_C = zeta_0 + r_C / math.sqrt(m)
    # Lip_phi = sigma_0 + zeta_C * (sigma_0*sigma_1/sqrt(m)) * sqrt(H) * (sigma_1*kappa_C)^{H-1}
    lip_phi = sigma_0 + zeta_C * (sigma_0 * sigma_1 / math.sqrt(m)) * math.sqrt(H) * (sigma_1 * kappa_C) ** (H - 1)
    return lip_phi


if __name__ == "__main__":
    L = 2.0 * math.sqrt(50) / math.sqrt(400)
    result = compute_predictor_lipschitz(1.0, 2.0, 1.0, 1.0, 0.005, L, 400, 1)
    assert abs(result - 1.101) < 1e-8
    print(f"PASS: Lip_phi = {result}")
