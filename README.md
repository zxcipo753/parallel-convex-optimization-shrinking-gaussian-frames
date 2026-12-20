# Sublinear-Round High-Accuracy Parallel Convex Optimization via Shrinking Gaussian Frames

Qian Peng (corresponding author) and Peiwei Wu

[Manuscript](main.pdf) · [LaTeX source](main.tex) · [Companion checks](verify.py) · [Zenodo concept DOI](https://doi.org/10.5281/zenodo.25423143)

The concept DOI identifies the series. The citation metadata for this draft is in [CITATION.cff](CITATION.cff).

## What one batch buys

Let $f$ be a fixed convex 1-Lipschitz function on the closed Euclidean unit ball in dimension $d$. A round fixes all its queries before any replies arrive. Each algorithm uses either exact values on the ball or arbitrary valid subgradients at interior points. Write $L=\log(2d/\varepsilon)$ and $\ell=\log(1/\varepsilon)$ for $0<\varepsilon\le1$.

**Theorem 1** gives the following worst-case caps for every integer $1\le k\le\lceil\log(2d)\rceil$.

$$
O\!\left(\sqrt d\,(2d)^{1/k}L^{60}\right)\ \text{rounds},
\qquad (2d/\varepsilon)^{O(k)}\ \text{queries per round}.
$$

The output always belongs to the ball. Its gap is at most $\varepsilon$ with probability at least $0.99$, and its expected gap is at most $\varepsilon$. The algorithms use private randomness and unrestricted local computation. Theorem 1 may use nonuniform finite advice. It gives no bound on the computational cost of constructing the finite games.

| Choice of $k$ | Rounds | Width at $\varepsilon=d^{-p}$ for fixed $p>0$ |
|---|---|---|
| $24$ | $O(d^{13/24}L^{60})$ | Polynomial |
| Fixed $k>1/\eta$ | $O_\eta(d^{1/2+\eta}L^{60})$ | Polynomial with degree depending on $p,\eta$ |
| $\lceil\log(2d)/\log\log(2d)\rceil$ for large $d$ | $O(\sqrt d\,L^{61})$ | $\exp(O_p(\log^2(2d)/\log\log(2d)))$ |
| $\lceil\log(2d)\rceil$ | $O(\sqrt d\,L^{60})$ | $\exp(O_p(\log^2(2d)))$ |

Truncate a fixed choice at the upper endpoint for small dimensions. For general accuracy, $k=\lfloor1/\eta\rfloor+1$ gives width $(2d/\varepsilon)^{O(1+1/\eta)}$. The shorter of the two growing choices of $k$ in the table gives width $\exp(O(L\log(2d)/\log\log(2d)))$. The strict choice $1/k<\eta$ gives ordinary $O_{p,\eta}(d^{1/2+\eta})$ depth at $\varepsilon=d^{-p}$. At equality the displayed power retains logarithmic factors. Whether a single fixed polynomial width attains square-root depth up to logarithms for the full class remains open.

## Comparison at high accuracy

Section 1.2 of Bubeck, Jiang, Lee, Li and Sidford proposes $d^{1/3}\varepsilon^{-2/3}$ as the optimal depth on $[d^{-1},d^{-1/4}]$ in the [proceedings](https://proceedings.neurips.cc/paper_files/paper/2019/file/3c0cd9bcd0686e8bc0a9047eae120cc5-Paper.pdf) and on $[d^{-1},d^{-1/2}]$ in the [full paper](https://arxiv.org/abs/1906.10655). Theorem 2 improves that depth uniformly throughout the latter interval at polynomial width. Theorem 1 improves the dimension exponent at every fixed $\varepsilon=d^{-p}$ with $1/4<p\le1$. At $p=1/4$ the proposed depth is already $\sqrt d$.

## Other bounds

| Result | Adaptive rounds | Queries per round |
|---|---|---|
| Theorem 2, joint Gaussian optimization | $O(d^{7/12}L^5)$ | $O(d^5L^9/\varepsilon^2)$ |
| Theorem 3, all precisions | $O(d^{7/10}L)$ | Polynomial in $d,1/\varepsilon$ |
| Theorem 3, Gaussian envelope for $L\ge\sqrt d$ | $O(\sqrt d\log(2d+2)L)$ | $O(n^{20})$ values or $O(n^{23})$ subgradients |
| Theorem 3, midpoint cuts for $\ell\ge c'd$ with fixed $c'>0$ | $O(d)$ | Polynomial in $d,1/\varepsilon$ depending on $c'$ |
| Theorem 5, under both covariance comparisons in (1.5) | $O(\sqrt d\,L^4)$ | $O(d^{11/2}L^9/\varepsilon^2)$ |

Here $n=\lceil e^{10^6}(d+1)/\varepsilon\rceil$ and $\lambda=\log n$. The full envelope bound is $O(\sqrt d\log(2d+2)(1+d/L^2)^{1/4}L)$, with the logarithmic factor in $d$ removable for $L\le d^{1/4}$. Appendices A–D give $O(d^{2/3}L^{4/3})$ rounds for $\lambda\le d$ using $O(n^{340})$ values or $O(n^{540})$ subgradients per round.

**Theorem 4** proves an oracle lower bound of $\Omega(\min\{\sqrt{d\ell},d\})$ when $\ell\ge(1/4+c)\log d$ for fixed $c>0$, for every fixed polynomial width in $d,1/\varepsilon$. Even joint exact values and unique gradients are covered. Together with Theorem 3 this gives order $\Theta(d)$ for $\ell\ge c'd$.

**Theorem 5** also proves a limitation of one way of accounting for movement. At $\varepsilon=d^{-100}$ one objective forces a sum of powered mean displacements of order at least $d^{7/12}$ for every subdivision of a specified doubling with Gaussian gaps at most $0.01$. This does not imply an oracle lower bound. Sections 4–10 count changes in conditional predictions, so a long move already predicted by the transcript need not incur a cut. Section 11 gives a polynomial-width endpoint under a supplied covering hypothesis and a packing that limits this approach.

## Reproduce locally

```sh
tectonic main.tex
python3 -I -B -W error verify.py
python3 -I -B -W error -O verify.py
```

The verifier uses the Python 3.8+ standard library and reads no files. Both suites use seed 20261220. The default 12,000 trials can be selected explicitly with `--trials 12000`. Checks raise exceptions directly and remain active under optimization. Floating-point diagnostics may vary between platforms.

- Exact checks cover determinant products and a strict Schur comparison, a noncommuting inverse identity, scalar and Hermite moments, diagonal projection trees, Gaussian derivative identities, acceleration, slab margins and the Legendre kernel.
- Numerical checks include rotated constraints, likelihood changes, projected steps, parabolic quadrature, staggered grids, partition examples and comparisons of full and visible oracle replies.
- Four stress searches follow selected trajectories and replay twelve recorded extrema. They test overshoots, clipping, adaptive matrix sums and a terminal polynomial example. The scalar inverse example evaluates a lower estimate only.

Appendix E describes the scope. The program does not run the full game, allocate the theoretical batches, prove concentration or certify all objectives, paths and partitions.
