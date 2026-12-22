# Parallel Convex Minimization at and across the Accuracy Threshold

[Qian Peng](https://orcid.org/0009-0009-2486-2485) and [Peiwei Wu](https://orcid.org/0009-0008-3096-1669) · 22 December 2026

Correspondence goes to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au).

[Paper](main.pdf) · [LaTeX source](main.tex) · [Companion checks](verify.py) · [Lean 4 archive](SPILL1Lean_v500_4K.tar.gz) · [Project concept DOI](https://doi.org/10.5281/zenodo.25423143)

## How many batches are necessary?

A convex 1-Lipschitz function is fixed on the Euclidean unit ball before the first random draw. A batch consists of simultaneous queries. The algorithms use either exact values alone or interior subgradients alone. Even at a tie, the reply rule may use the full batch and the past. The output is feasible on every execution. Its gap is at most $\varepsilon$ with probability at least $0.99$ and in expectation.

Fix the polynomial width cap before letting $d$ grow. The matching results assume a cap large enough to contain the upper algorithms. For instance, tolerance $1/2$ takes exactly three rounds in sufficiently high dimension. Even a strategy receiving both values and gradients cannot always achieve this tolerance in two rounds.

Write $D_d=\log(2d)$, $b_d=\sqrt{d/D_d}$, $L=\log(2d/\varepsilon)$ and $J_L=\log(2+L)$. With polynomial sequential work per batch, Theorem A gives the round bound

$$
O\!\left(\min\left\{\varepsilon^{-2},\ (b_d/\varepsilon)^{2/3},\
\sqrt d\, L^{11/4}J_L^{-1/4}\right\}\right).
$$

| Accuracy | Worst-case adaptive rounds |
|---|---|
| Fixed $0<\varepsilon<1$ | Eventually exactly $\lceil\varepsilon^{-2}\rceil-1$ |
| $\varepsilon\to0$ with $\varepsilon^{-2}=o(b_d)$ | $(1+o(1))\varepsilon^{-2}$ |
| $\varepsilon\asymp(D_d/d)^{1/4}$ | $\Theta(b_d)$ |
| $\varepsilon=d^{-1/4}$ | Between $\Omega(b_d\log D_d)$ and $O(\sqrt d/D_d^{1/3})$ |
| $\varepsilon=d^{-\alpha}$ for fixed $\alpha>1/4$ | Between $\Omega(\sqrt{dD_d})$ and $O(\sqrt d\,D_d^{11/4}/(\log D_d)^{1/4})$ |

At $\varepsilon=1$ the origin suffices with zero queries. For each fixed $\alpha>0$, the dimension exponent at $d^{-\alpha}$ is $\theta(\alpha)=\min\{2\alpha,1/2\}$. The logarithmic factors at $d^{-1/4}$ and $1/d$ remain open.

The uniform polynomial bounds have large existence-only degrees, including for the value-only integer result. They count sequential arithmetic and comparisons at the oracle boundary. A relative value may be formed by subtracting the baseline exactly before rounding. Theorem A needs a dyadic lower approximation to the tolerance within a factor of two. Theorem C uses the exact integer $\lceil\varepsilon^{-2}\rceil$ or exact comparisons of $j\varepsilon^2$ with one.

## Reading the proof

- Sections 0.1–0.3 show how one Gaussian batch supports a whole local optimization. Section 0.4 uses nearby probes to obtain a strict error margin even at a reciprocal square root. Section 9.9 proves the matching lower bound.
- Sections 1–4 turn a failed local solve into a pair of convex prediction problems. Sections 5–8 control the changing inverse curvature, implement a positive quadrature rule and bound the work on every branch.
- Section 9 constructs a finite distribution of smooth strictly convex functions. The lower bound permits exact replies on entire neighborhoods. Section 10 isolates limitations of two proof steps. Section 11 separates the point-query implications from the stronger neighborhood statement.
- Section 12 explains the checks, including negative controls, and reports the results for two seeds.

## Reproduction

The source contains its own bibliography. With Tectonic installed and its packages available, build from this directory.

~~~sh
tectonic main.tex
~~~

The checker is a single-threaded Python 3.8+ program using only the standard library. It reads no external data. Run the following commands sequentially. The first invocation runs the full default suite.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
nice -n 20 python3 -I -B verify.py
nice -n 20 python3 -I -B -W error verify.py
nice -n 20 python3 -I -B -W error -O verify.py
nice -n 20 python3.12 -I -B -W error verify.py --seed 618931 --trials 1600
~~~

The default seed is 20261222 with 800 trials. Required checks raise explicit exceptions and stay active under `-O`. A successful run exits zero and ends with `PASS`. The default suite checks 75 dimension–horizon pairs, all 2,046 mixed-step subsets at horizons 2 through 11, 225 squared-tolerance comparisons and 320 direct rational covariance columns. The rational tests also include strict output inequalities, quadrature moments, finite gap bounds and substitutions into the phase diagram.

Floating-point decisions in `chart_tests` can change by a few units in the last place (ULPs) across Python or `libm` builds. The following runs illustrate the variation.

| Python | Seed | Trials | Cuts | Local refinements | Price refinements |
|---|---:|---:|---:|---:|---:|
| 3.8.10 | 20261222 | 800 | 201 | 470 | 408 |
| 3.12.14 and 3.13.15 | 20261222 | 800 | 197 | 467 | 404 |
| 3.12.14 | 618931 | 1,600 | 273 | 542 | 528 |

For the same seed and trial count, the independent exact rational tests agreed. The number of rational certificates for rounded chart data follows the floating-point path.

## Verification scope

The proofs are self-contained. The Lean 4.35.0 library `SPILL1Lean_v500_4K.tar.gz` extends the earlier Gaussian-frame core library to verify the strict error margin in Section 0.4 under the stated path assumptions, the dyadic iteration bound in Section 0.3, the Gaussian round cap in Section 8, and selected Hermite moment identities and quadratic form inequalities. For an abstract feasibility relation, Lean derives the eventual minimum $\lceil\varepsilon^{-2}\rceil-1$ at fixed $0<\varepsilon<1$ and the exponent $\min\{2\alpha,1/2\}$ at $\varepsilon=d^{-\alpha}$ for fixed $\alpha>0$ from explicit upper and lower estimates; the proof of $T/\sqrt{d}\to 0$ at $\alpha=1/4$ also assumes feasibility of the dyadic schedule. The package contains 371 audited declarations (including 97 new proofs and 31 new specification checks with 26 direct `rfl` locks), zero `sorry`, zero custom axioms, zero `native_decide`, standard axioms only (`propext`, `Classical.choice`, `Quot.sound`), and passes `lake --wfail build` (0 warnings), `leanchecker`, `leanchecker-paranoid`, and Rust `nanoda_bin` (51,073 declarations including dependencies, 0 errors).

The oracle algorithms, their probability and work guarantees, and the hard instances remain proved analytically in the manuscript. The standalone script `verify.py` checks finite instances of their estimates in `phase_scales`, `critical_integers`, `reciprocal_paths`, `boundary_tests`, `metric_tests`, `true_column_tests`, `quadrature` and related tests, without executing the full polynomial-budget algorithm. Neither the Lean archive nor any external certificate is needed to read the proofs, build the paper or run the Python checks.

[Citation metadata](CITATION.cff) and [archive metadata](.zenodo.json) accompany the manuscript.
