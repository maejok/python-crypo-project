# Golden Solution

**Step 1: Compute the Jacobian Lipschitz constant $L$.**

For a single-hidden-layer network with activation second-derivative bound $\sigma_2 = 2$, width $m = 400$, and $n = 50$ unit-norm inputs, the Jacobian Lipschitz constant is (arXiv:2412.14031, Eq. 3):

$$L = \frac{\sigma_2 \sqrt{\sum_{j=1}^n \|x_j\|^4}}{\sqrt{m}} = \frac{2\sqrt{50}}{\sqrt{400}} = \frac{2 \times 7.07107}{20} = 0.70711$$

**Step 2: Compute the optimal constant damping factor and convergence exponent $R_c$.**

In the overparameterized Levenberg-Marquardt framework (arXiv:2412.14031), the optimal constant damping is $\rho^\star = \lambda^2/(1+\lambda^2)$. With $\lambda^2 = 0.005$:

$$\rho^\star = \frac{0.005}{1.005} = 0.0049751$$

The convergence rate exponent simplifies to:

$$R_c = \frac{2\nu\lambda^2}{\rho^\star + (1-\rho^\star)\lambda^2} = \nu(1+\lambda^2) = 1 \times 1.005 = 1.005$$

**Step 3: Compute the adaptive damping convergence exponent $R_a$.**

Under the adaptive schedule with design parameter $a = 1$ (arXiv:2412.14031), the rate exponent is:

$$R_a = \frac{2\nu(1 + a\lambda^2)}{1 + a} = \frac{2 \times 1.005}{2} = 1.005$$

**Step 4: Compute the minimum scaling factor $\alpha_{\min}\sqrt{m}$.**

The kernel non-degeneracy condition (arXiv:2412.14031) requires:

$$\alpha_{\min}\sqrt{m} = \frac{\mu \sigma_2 \sqrt{2 g(0) \sum \|x_j\|^4}}{\nu^{3/2} \lambda^2} = \frac{1 \times 2 \times \sqrt{200}}{1 \times 0.005} = \frac{28.2843}{0.005} = 5656.854$$

$$\log_{10}(5656.854) = 3.75257$$

**Step 5: Compute the parameter neighborhood radius and predictor Lipschitz constant.**

The positively invariant set has radius $r_C = 2\lambda/L = 2 \times 0.07071/0.70711 = 0.2$. The local geometry parameters are:

$$\kappa_C = \kappa_0 + r_C/\sqrt{m} = 1.0 + 0.2/20 = 1.01$$
$$\zeta_C = \zeta_0 + r_C/\sqrt{m} = 1.0 + 0.2/20 = 1.01$$

For depth $H = 1$ (arXiv:2511.03972, Lemma 1):

$$\text{Lip}_\phi = \sigma_0 + \zeta_C \frac{\sigma_0 \sigma_1}{\sqrt{m}} \sqrt{H} (\sigma_1 \kappa_C)^{H-1} = 1.0 + 1.01 \times \frac{2}{20} \times 1 \times 1 = 1.101$$

**Step 6: Compute the Hessian Lipschitz constant and stability curvature term.**

The second-order Lipschitz constant (arXiv:2511.03972, Lemma 1) with $H = 1$:

$$\text{Lip}_{\nabla\phi} = 8(\sigma_2\sigma_0 + \sigma_1^2\zeta_C)\left[\frac{1}{\sqrt{m}} + \frac{1}{m}\right] = 8(2 + 4 \times 1.01)(0.05 + 0.0025) = 8 \times 6.04 \times 0.0525 = 2.5368$$

**Step 7: Compute the batch-normalized curvature interaction $\varepsilon$.**

With batch size $B = 10$ and loss Lipschitz constant $\text{Lip}_\ell = 1 + \sigma_0 = 2$ (arXiv:2511.03972, Theorem 2):

$$\varepsilon = B \times \text{Lip}_\ell \times \text{Lip}_{\nabla\phi} = 10 \times 2 \times 2.5368 = 50.736$$

$$\log_{10}(1 + 50.736) = \log_{10}(51.736) = 1.71379$$

**Step 8: Compute the sharpness-aware empirical risk bound.**

For the sharpness-aware gradient method (arXiv:2511.03548) with $\beta=1$, $\eta=0.25$, $r=0.1$, $\rho=0.05$, $T=1000$:

$$\text{SAER} = \frac{\|w_1 - w^\star\|^2}{\eta T} + 4\beta\max\{r - \rho, 0\}^2 = \frac{1}{250} + 4 \times 0.0025 = 0.004 + 0.01 = 0.014$$

$$1/\text{SAER} = 71.42857$$

**Step 9: Assemble the final diagnostic.**

$$S = R_c + R_a + \log_{10}(\alpha_{\min}\sqrt{m}) + \text{Lip}_\phi + \log_{10}(1+\varepsilon) + 1/\text{SAER}$$
$$= 1.005 + 1.005 + 3.75257 + 1.101 + 1.71379 + 71.42857$$
$$= 80.0059$$

<final_answer>80.0059</final_answer>
