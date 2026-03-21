import numpy as np
import math


def compute_final_diagnostic(R_c: float, R_a: float, log_alpha: float,
                              lip_phi: float, log_eps: float,
                              w_dist: float, eta: float, T: int,
                              beta: float, r: float, rho_flat: float) -> float:
    """Compute the composite convergence-stability-generalization diagnostic.

    Parameters
    ----------
    R_c : float
        Constant-damping convergence exponent.
    R_a : float
        Adaptive-damping convergence exponent.
    log_alpha : float
        log10 of the minimum scaling factor.
    lip_phi : float
        Predictor Lipschitz constant.
    log_eps : float
        log10(1 + epsilon) stability interaction.
    w_dist : float
        Initial distance to optimum.
    eta : float
        Step size for SA-GD.
    T : int
        Number of SA-GD iterations.
    beta : float
        Smoothness parameter.
    r : float
        Perturbation radius.
    rho_flat : float
        Flatness radius of the objective.

    Returns
    -------
    float
        The composite diagnostic S.
    """
    # SA-GD empirical risk bound: ||w1 - w*||^2 / (eta*T) + 4*beta*max(r-rho,0)^2
    saer_bound = w_dist ** 2 / (eta * T) + 4.0 * beta * max(r - rho_flat, 0.0) ** 2
    inv_saer = 1.0 / saer_bound

    # Composite diagnostic
    S = R_c + R_a + log_alpha + lip_phi + log_eps + inv_saer
    return round(S, 4)


if __name__ == "__main__":
    result = compute_final_diagnostic(
        R_c=1.005, R_a=1.005, log_alpha=3.752574989159953,
        lip_phi=1.101, log_eps=1.7137928479390603,
        w_dist=1.0, eta=0.25, T=1000, beta=1.0, r=0.1, rho_flat=0.05
    )
    assert abs(result - 80.0059) < 0.001
    print(f"PASS: S = {result}")
