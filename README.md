# Sublinear-Round High-Accuracy Parallel Convex Optimization via Shrinking Gaussian Frames

[Qian Peng](https://orcid.org/0009-0009-2486-2485) and [Peiwei Wu](https://orcid.org/0009-0008-3096-1669) · 21 December 2026

[Paper](main.pdf) · [LaTeX source](main.tex) · [Companion checks](verify.py) · [Zenodo archive for all editions](https://doi.org/10.5281/zenodo.25423143)

## A uniform square-root round bound

Theorem 1 gives one randomized algorithm for minimizing a fixed convex 1-Lipschitz function on the closed Euclidean unit ball. Choose either exact values alone or arbitrary interior subgradients alone. Ties may be resolved using the entire current batch and all past replies. All queries in a batch are fixed before any answer arrives.

Write $P=2d/\varepsilon$ and $L=\log P$. The worst-case bounds are $O(\sqrt d\,L^{13/4})$ adaptive rounds, $P^{O(1)}$ queries per round and $P^{O(1)}$ sequential local arithmetic operations per round. The degrees are universal. The output $X$ is always feasible and satisfies

$$
\Pr\{f(X)-f_*\le\varepsilon\}\ge0.99,\qquad \mathbb E[f(X)-f_*]\le\varepsilon .
$$

The algorithm uses no advice, prior on objectives, minimax game, exact integration or optimization oracle. One subtraction of the common value offset before rounding and each comparison at the oracle boundary have unit cost. The work polynomial has very large degrees and depends on $1/\varepsilon$. The round count measures oracle adaptivity. Sequential work within a round can be substantial.

## Guide to the proof

- Section 2 fits a Gaussian law into a new frame at each doubling of inverse temperature. A continuous spectral correction is used only for auxiliary measurements.
- Section 3 turns a rejected local step into a separating cut. Two convex minimizations control the change of prediction at a fixed price.
- Section 4 uses signed interpolation for a curvature residual, absolute weights for the matrix to invert and positive weights for the tangent potential.
- Section 5 computes the price before predicting. A product of nonnegative processes controls simultaneous repetitions under joint replies.
- Section 6 estimates the drift of the conditional square with two probes sharing an outer Gaussian point. It gives the finite arithmetic, worst-case guards and final selection rule.

## Other bounds

Theorem 1 improves the logarithmic exponent of the fixed-polynomial query result and removes the growing degree needed to approach square-root rounds in the uniform array tradeoff. The earlier constructions retain separate guarantees for batch size, arithmetic and very high precision. Put $u=(2d)^{1/k}$ for integers $1\le k\le\lceil\log(2d)\rceil$ and $n_f=e^{16}P$.

| Theorem and construction | Adaptive rounds | Queries per round | Local computation |
| --- | --- | --- | --- |
| 1 · Two probes and priced cuts | $O(\sqrt d\,L^{13/4})$ | $P^{O(1)}$ | Uniform, $P^{O(1)}$ |
| 2 · Squared nodes and two probes | $O(\sqrt d\,L^{7/2})$ | $n_f^{320}$ | Unrestricted, finite advice allowed |
| 3 · Squared nodes and an array | $O(\sqrt d\,uL^{7/2})$ | $n_f^{320}(2d)^{3k/4}$ | Unrestricted, finite advice allowed |
| 4 · Spectral floor | $O(d^{7/12}L^5)$ | $P^{O(1)}$ | Uniform, $P^{O(1)}$ |
| 4 · Priced cuts and an array | $O(\sqrt d\,uL^{48})$ | $P^{O(k)}$ | Uniform, $P^{O(k)}$ |
| 5 · Continuous array | $O(\sqrt d\,uL^{60})$ | $P^{O(k)}$ | Unrestricted, finite advice allowed |
| 6 · Joint Gaussian optimization | $O(d^{7/12}L^5)$ | $O(d^5L^9/\varepsilon^2)$ | Unrestricted |

For $\ell=\log(1/\varepsilon)\ge(1/4+c)\log d$ with fixed $c>0$, Theorem 8 requires $\Omega(\min\{\sqrt{d\ell},d\})$ rounds at every fixed polynomial width in $d,1/\varepsilon$. For $\varepsilon=d^{-p}$ with fixed $p>1/4$, the upper and lower scales differ by a factor of order $\log^{11/4}(2d)$. For $\ell=\Omega(d)$, Theorems 7 and 8 give order $d$. Theorem 9 studies the cost of charging Gaussian displacements across subdivisions of one doubling and gives a separate upper bound under covariance stability. Its displacement estimate limits that proof method.

## Reproduce the checks

Run from the directory containing the paper. Python 3.8 or later and its standard library suffice.

~~~sh
python3 -I -B -W error verify.py --quick
python3 -I -B -W error verify.py
~~~

Both commands run five suites and finish with `PASS | five finite suites and regression cases`. The four comparison suites are `frame_checks`, `residual_checks`, `node_checks` and `uniform_checks`. The fifth suite, `square_root_checks`, exercises Theorem 1. Its fixed runs use seed 913 and 8 workloads in quick mode or 64 in the default mode. To run only the fifth suite on a clock, use

~~~sh
python3 -I -B -W error verify.py --square-root-only --seed 913 --seconds 60
~~~

The timed mode runs at least two workloads and checks elapsed time between workloads. It may skip the scalar chart experiment near the end. The number of completed tests and the overrun vary by machine. Each workload uses seed $19000+913+j$ for the component tests and $913+j$ for the scalar experiment at zero-based index $j$ with the default seed.

| Fifth-suite routine | Scope |
| --- | --- |
| `algebra`, `ray_ties`, `product_tree` | Rational interpolation, slack and tie examples, a finite product tree, and numerical radial and schedule checks |
| `integrated`, `solve`, `Predict.cut` | Rescaled scalar problems with variable mean and factor, four temperature doublings, both interfaces, acceptances and cuts |
| `compare_aux` | Differences in auxiliary inputs divided by $\eta$ against a fixed reference. The forced first pass is counted separately. At the last resolution both formulas share the outer grid. |
| `drift`, `raw_pair`, `fourier_price` | Scalar and two-dimensional drift examples, noisy probe pairs and negative controls |
| `matrix_path`, `guard_controls` | Inverse increments, noncommuting updates, trace resets, the proposed covariance column and low-curvature examples |

The polygon search returns an attained value, an upper bound on the minimum. A second search looks for a smaller value on the frozen objective. Neither this diagnostic nor the fixed-reference comparison certifies minimizer or price accuracy. The experiments use rescaled constants, a reference bin and selected numerical examples. The general guarantees, including the work cap and the probability bound over all histories, are proved analytically. Appendix E describes the scope of all five suites.

## Lean 4 companion library

The archive `SPILL1Lean_4K.tar.gz` (21 `.lean` files, 5,758 lines, 128 audited declarations, Lean `4.35.0`, Mathlib `56a005855ea17e0b0958f73ec801ae140b0a1679`) formally verifies core lemmas, exact identities (including the explicit `Lagrange.basis` → `lagrangeWeight` bridge), parameter and budget inequalities, 1D/product-Gaussian Hermite foundations, finite-law concentration/unbiasedness/amplification steps, and guard checks from the proof of Theorem 1 (Sections 2–6). It is a modular foundation library rather than an end-to-end machine verification of Theorem 1 as an executable algorithm over an adaptive transcript space, a RAM bit-complexity model, the matrix-exponential Duhamel trace inequality, infinite-dimensional $L^2(\varphi_d)$ Hermite completeness, full spectral perturbation/discretization proofs, or Theorems 2–9. All 128 audited declarations contain 0 `sorry`, 0 `admit`, 0 custom axioms, and 0 `native_decide`, depend strictly on `[propext, Classical.choice, Quot.sound]`, and pass four independent kernels: `lake build` (0 code warnings; only Mathlib module-system import notices on Lean `4.35.0`), `lake env leanchecker --verbose`, `lake env leanchecker-paranoid --verbose`, and Rust `nanoda_bin` (`Checked 50470 declarations with no typechecker errors`).

## Build and cite

~~~sh
tectonic -X compile main.tex
~~~

The bibliography is embedded in the source. [Citation metadata](CITATION.cff) and [archive metadata](.zenodo.json) accompany the paper.
