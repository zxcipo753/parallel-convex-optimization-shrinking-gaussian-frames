# Sublinear-Round High-Accuracy Parallel Convex Optimization via Shrinking Gaussian Frames

Qian Peng (corresponding author) and Peiwei Wu · December 20, 2026

## Result

For every integer $d\ge 1$, $0<\varepsilon\le 1$, and convex $1$-Lipschitz function on the closed Euclidean unit ball in $\mathbb R^d$, the randomized algorithm returns a feasible point with objective gap at most $\varepsilon$ with probability at least $0.99$. Its expected gap is also at most $\varepsilon$. The worst-case number of adaptive rounds is

$$
O\!\left(\min\left\{d^{2/3}\log^{4/3}(2d/\varepsilon),\;d^{11/12}\log(2d/\varepsilon)\right\}\right).
$$

Each round uses at most $\operatorname{poly}(d,1/\varepsilon)$ simultaneous queries. Exact values alone or arbitrary valid subgradients at interior points alone suffice. The bound concerns oracle rounds, not arithmetic depth or practical batch size.

Shrinking Gaussian frames give $O_p(d^{2/3}\log^{4/3}(2d))$ rounds with polynomial-in-$d$ batches for $\varepsilon=d^{-p}$ and fixed $p>1$. A separate volume-cut argument gives the second bound at extreme precision. Together the bounds are $o(d\log(1/\varepsilon))$ uniformly for $\varepsilon\le 1/d$ as $d\to\infty$.

## Reproduce

Run the finite checks with Python 3.8 or later (standard library only):

```sh
python3 -I -B verify.py
```

The default seed is `117`. The checks cover algebra and constants, Gaussian score quadrature, noncommuting covariance updates, rotated boxes, a stationary cap example, and 696 analytic hinge trials across dimensions 4–32. Use `--seed 117 --seconds 60` for a longer sweep. These are diagnostics, not a formal proof or a solver for the theoretical batch sizes.

Build [the manuscript](main.pdf) from [its LaTeX source](main.tex) with Tectonic:

```sh
tectonic main.tex
```

The bibliography is included in `main.tex`. Release metadata for `zxcipo753/parallel-convex-optimization-shrinking-gaussian-frames` is in `CITATION.cff` and `.zenodo.json`.
