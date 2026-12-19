# Sublinear-Round High-Accuracy Parallel Convex Optimization via Shrinking Gaussian Frames

Qian Peng (corresponding author) and Peiwei Wu · December 20, 2026

Release **1.1.0** · [Zenodo concept](https://doi.org/10.5281/zenodo.25423143) · [Previous release](https://doi.org/10.5281/zenodo.25423144)

## Result

For every integer $d\ge 1$, $0<\varepsilon\le 1$, and convex $1$-Lipschitz function on the closed Euclidean unit ball in $\mathbb R^d$, the randomized algorithm returns a feasible point with objective gap at most $\varepsilon$ with probability at least $0.99$. Its expected gap is also at most $\varepsilon$. The worst-case number of adaptive rounds is

$$
O\!\left(\min\left\{d^{2/3}\log^{4/3}(2d/\varepsilon),\;d^{11/12}\log(2d/\varepsilon)\right\}\right).
$$

Each round uses at most $\operatorname{poly}(d,1/\varepsilon)$ simultaneous queries. Exact values alone or arbitrary valid subgradients at interior points alone suffice. Both caps hold on every execution. The bound concerns oracle rounds, not arithmetic depth or practical batch size.

No measurable subgradient selector is required. Before any replies, each ray uses an independent uniform location in every open mesh cell. Only the scalar slope along the ray is retained. These slopes and the direct Gaussian cut normals are almost surely unique, simultaneously across the finite execution. The ray error bound holds even at ties.

Shrinking Gaussian frames give $O_p(d^{2/3}\log^{4/3}(2d))$ rounds with polynomial-in-$d$ batches for $\varepsilon=d^{-p}$ and fixed $p>1$. A separate volume-cut argument gives the second bound at extreme precision. Together the bounds are $o(d\log(1/\varepsilon))$ uniformly for $\varepsilon\le 1/d$ as $d\to\infty$.

Both proofs use only classical or published inputs. The manuscript derives the needed one-sided special case of the Bizeul–Klartag Gaussian comparison by localization from [Klartag's published Poincaré inequality](https://doi.org/10.15781/jsjy-0b06). The dimension threshold for the cut argument is existential.

## Reproduce

Run the finite checks with Python 3.8 or later (standard library only):

```sh
python3 -I -B verify.py
```

The default seed is `117`. The checks cover open-cell ray quadrature including exact ties, drift identities, Gaussian scores, noncommuting covariance updates, perturbed box-facet containment (not a polar covering), and a stationary cap example. Two sets of update diagnostics serve different purposes:

- **Admissible updates:** 33 analytic instances in the actual Gaussian regime use two active coordinates, exact rational step residuals and a bound for the radial-extension tail. The script reports saturation counts and minimum normalized slacks. The potential check reserves half the allowed budget for the omitted tail. No high-dimensional arrays are needed.
- **Stress tests:** 696 rescaled hinge trials in dimensions 4–32 exercise empty, partial and full saturation. They do **not** enforce all hypotheses of the update proposition. Use `--seed 117 --seconds 60` for a longer sweep.

These finite diagnostics are neither a formal proof nor a solver for the theoretical batch sizes. In particular, a finite sample cannot establish measurability.

Build [the manuscript](main.pdf) from [its LaTeX source](main.tex) with Tectonic:

```sh
tectonic main.tex
```

The bibliography is included in `main.tex`. Release metadata for `zxcipo753/parallel-convex-optimization-shrinking-gaussian-frames` is in `CITATION.cff` and `.zenodo.json`.
