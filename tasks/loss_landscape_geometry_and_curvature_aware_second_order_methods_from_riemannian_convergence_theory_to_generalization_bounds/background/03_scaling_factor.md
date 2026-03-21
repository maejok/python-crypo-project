# Background: Minimum Scaling Factor for Kernel Non-Degeneracy

To ensure the neural tangent kernel K_t remains positive definite for all t ≥ 0
(i.e., the exit time T = ∞), the output scaling α must satisfy:

  α√m ≥ μσ₂√(2g(0)Σ||xⱼ||⁴) / (ν^{3/2} λ²)

This bound comes from controlling the parameter drift ||w_t - w₀|| ≤ λ/L,
which keeps the iterates inside the ball where the NTK is non-degenerate.
Larger α constrains parameter movement more tightly, acting as implicit
regularization in the underparameterized regime.

**Source:** arXiv:2412.14031, Theorem 1, Equation (18).
