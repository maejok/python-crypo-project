# Background: Sharpness-Aware Gradient Descent Empirical Risk Bound

Theorem 2 of arXiv:2511.03548 establishes that SA-GD with step size η ≤ 1/(4β)
and perturbation radius r achieves, for the average iterate:

  F_S(ŵ) ≤ ||w₁ - w*||² / (ηT) + 4β·max{r - ρ, 0}²

where ρ is the flatness radius. Key observations:

1. When r ≤ ρ, the second term vanishes and SA-GD achieves O(1/T) rate.
2. When r > ρ, the excess (r - ρ)² penalizes over-perturbation.
3. Despite SA-GD operating on the non-smooth SAER objective, convergence
   matches smooth GD rates — a dimension-independent result.

The reciprocal 1/SAER quantifies how "tight" the bound is: larger values
indicate better empirical convergence guarantees.
