# Background: Predictor Lipschitz Constant

For a depth-H network with 1/√m scaling, the gradient of the predictor
satisfies (Lemma 1, arXiv:2511.03972):

  sup_{w∈C} ||∇_w φ(x;w)|| ≤ σ₀ + ζ_C · (σ₀σ₁/√m) · √H · (σ₁κ_C)^{H-1}

where:
- κ_C = κ₀ + r_C/√m  (local weight norm bound)
- ζ_C = ζ₀ + r_C/√m  (local output norm bound)
- r_C = 2λ/L          (positively invariant set radius)

For H=1 (single hidden layer), (σ₁κ_C)^0 = 1, so the depth-dependent
term vanishes and the bound simplifies considerably.
