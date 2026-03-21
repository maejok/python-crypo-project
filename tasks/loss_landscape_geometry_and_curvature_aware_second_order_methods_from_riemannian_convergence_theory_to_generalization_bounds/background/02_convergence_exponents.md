# Background: Convergence Exponents Under Damped Gauss-Newton

## Constant Damping (Theorem 1, arXiv:2412.14031)

The Levenberg-Marquardt dynamics with constant ρ yield convergence:
  V_t ≤ V₀ · exp(-2νλ²t / (ρ + (1-ρ)λ²))

The optimal choice ρ* = λ²/(1+λ²) minimizes the denominator, giving:
  Rate exponent = ν(1 + λ²)

This is independent of λ² in the sense that even for very small λ²,
the rate stays close to ν (rather than collapsing to 0 as with gradient flow).

## Adaptive Damping (Theorem 3, arXiv:2412.14031)

The schedule ρ_t = aλ_t²/(1+aλ_t²) with a=1 yields:
  Rate exponent = 2ν(1+aλ²)/(1+a) = ν(1+λ²)

Both rates coincide at the optimal choices, demonstrating robustness.
