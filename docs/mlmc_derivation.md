# MLMC Derivation

## Problem Statement

We want to estimate the discounted option value

\[
V = \mathbb{E}[P(X)]
\]

where \(X\) is the discretized path of an SDE and \(P\) is a payoff functional. A naive Monte Carlo estimator on a fine mesh has cost that scales poorly as the bias tolerance tightens.

## Multilevel Estimator

Let \(P_\ell\) denote the payoff evaluated on level \(\ell\), with timestep \(h_\ell = h_0 M^{-\ell}\). Then

\[
\mathbb{E}[P_L] = \mathbb{E}[P_0] + \sum_{\ell=1}^{L} \mathbb{E}[P_\ell - P_{\ell-1}].
\]

MLMC estimates each term separately:

\[
\widehat{Y} = \sum_{\ell=0}^{L} \widehat{Y}_\ell,
\qquad
\widehat{Y}_0 = \frac{1}{N_0}\sum_{i=1}^{N_0} P_0^{(i)},
\qquad
\widehat{Y}_\ell = \frac{1}{N_\ell}\sum_{i=1}^{N_\ell} \left(P_\ell^{(i)} - P_{\ell-1}^{(i)}\right).
\]

The key coupling is that \(P_\ell\) and \(P_{\ell-1}\) are driven by the same Brownian path, so their difference has much smaller variance than either payoff alone.

## Variance Reduction

For Euler-type discretizations, the level correction variance typically decays like

\[
\operatorname{Var}(P_\ell - P_{\ell-1}) = \mathcal{O}(M^{-\beta \ell}),
\]

while the weak bias decays like

\[
|\mathbb{E}[P - P_L]| = \mathcal{O}(M^{-\alpha L}).
\]

If the cost per path on level \(\ell\) grows as

\[
C_\ell = \mathcal{O}(M^{\gamma \ell}),
\]

then the optimal allocation puts many samples on cheap coarse levels and fewer on expensive fine levels.

## Optimal Allocation

Given target RMSE \(\varepsilon\), choose \(L\) to make the bias smaller than \(\varepsilon / \sqrt{2}\). For the variance part, minimize

\[
\sum_{\ell=0}^{L} N_\ell C_\ell
\]

subject to

\[
\sum_{\ell=0}^{L} \frac{V_\ell}{N_\ell} \le \frac{\varepsilon^2}{2},
\qquad
V_\ell = \operatorname{Var}(P_\ell - P_{\ell-1}).
\]

The Lagrange multiplier solution gives

\[
N_\ell \propto \sqrt{\frac{V_\ell}{C_\ell}},
\]

which is the allocation implemented in `MLMCPricer.optimal_n_levels`.

## Convergence Rates

For smooth payoffs under Euler discretization, a common empirical regime is:

- \(\alpha \approx 1\): weak error decay
- \(\beta \approx 1\): variance decay of corrections
- \(\gamma \approx 1\): linear growth in path cost

Under these rates, MLMC reaches RMSE \(\varepsilon\) with complexity \(\mathcal{O}(\varepsilon^{-2})\), compared with the \(\mathcal{O}(\varepsilon^{-3})\) behavior of a single-level Euler Monte Carlo estimator.

## Reference

M. B. Giles, “Multilevel Monte Carlo Path Simulation,” *Operations Research*, 56(3), 2008.
