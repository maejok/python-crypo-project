# Background: Stability Curvature Interaction

The uniform stability analysis of SGN (Theorem 2, arXiv:2511.03972) introduces
the curvature interaction term:

  ε = B · Lip_{ℓ,C} · Lip_{∇φ,C}

where:
- Lip_{∇φ,C} is the Hessian Lipschitz constant of the predictor
- Lip_{ℓ,C} is the local Lipschitz constant of the loss

The Hessian Lipschitz constant captures second-order sensitivity:

  Lip_{∇φ,C} = 8(σ₂σ₀ + σ₁²ζ_C) [Hκ_C^{H-1}/√m + (Hκ_C^{H-1}/√m)²]

This term governs the approximate non-expansivity of the GN update map
and appears in the stability recursion that bounds ||w_k - w'_k||.
