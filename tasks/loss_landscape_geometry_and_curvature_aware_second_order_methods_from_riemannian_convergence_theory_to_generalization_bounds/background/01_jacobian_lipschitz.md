# Background: Jacobian Lipschitz Constant

For a single-hidden-layer network with smooth activation σ satisfying ||σ''||∞ ≤ σ₂,
the Jacobian map w ↦ Df(w) is globally L-Lipschitz continuous where:

L = σ₂ · √(Σⱼ ||xⱼ||⁴) / √m

This follows from bounding the second-order Taylor remainder of the network output
with respect to parameter perturbations. When all inputs have unit norm (||xⱼ|| = 1),
the sum simplifies to n.

**Source:** arXiv:2412.14031, Equation (3).
