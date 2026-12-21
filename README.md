# Sublinear-Round High-Accuracy Parallel Convex Optimization via Shrinking Gaussian Frames

[Qian Peng](https://orcid.org/0009-0009-2486-2485) and [Peiwei Wu](https://orcid.org/0009-0008-3096-1669) · 21 December 2026

[Read the paper](main.pdf) · [LaTeX source](main.tex) · [Companion checks](verify.py) · [Zenodo archive for all editions](https://doi.org/10.5281/zenodo.25423143)

## How many batches are needed?

Consider a fixed convex 1-Lipschitz function on the Euclidean unit ball in dimension $d$. Each batch is chosen before any of its answers arrive. The algorithms use either exact function values alone or arbitrary interior subgradients alone. The output has expected error at most $\varepsilon$ and achieves error at most $\varepsilon$ with probability at least 0.99.

Write $P=2d/\varepsilon$, $L=\log P$, and $u=(2d)^{1/k}$ for an integer $1\le k\le\lceil\log(2d)\rceil$.

| Result | Adaptive rounds | Queries per round | Local computation |
| --- | --- | --- | --- |
| Theorem 1, two probes | $O(\sqrt d\,L^{7/2})$ | $(e^{16}P)^{320}$ | Unrestricted, finite advice allowed |
| Theorem 2, coefficient array | $O(\sqrt d\,uL^{7/2})$ | $(e^{16}P)^{320}(2d)^{3k/4}$ | Unrestricted, finite advice allowed |
| Theorem 3, spectral floor | $O(d^{7/12}L^5)$ | $P^{O(1)}$ | Uniform, $P^{O(1)}$ total work |
| Theorem 3, priced cuts | $O(\sqrt d\,uL^{48})$ | $P^{O(k)}$ | Uniform, $P^{O(k)}$ total work |

Theorem 1 uses a standard split-sample identity. Two conditionally independent probes share an outer Gaussian draw. Their inner product estimates a squared curvature residual for each objective. Averaging these squares over the posterior preserves linearity in its weights and avoids reconstructing high-degree Hermite tensors.

The uniform algorithms count sequential local work. They charge unit cost for subtracting $f(0)$ before rounding a value and for comparisons at the oracle boundary. The round bounds measure adaptivity. Parallel computational depth remains open. For fixed $k$, the polynomial bounds on batch size and uniform work are in $d$ and $1/\varepsilon$. At exponentially small error these bounds can be exponential in $\log(1/\varepsilon)$.

For $\varepsilon=d^{-p}$ with fixed $p>1/4$, Theorem 7 gives a lower bound of $\Omega_p(\sqrt{d\log d})$ rounds at any fixed polynomial width. This leaves a factor of order $\log^3 d$ between the lower bound and Theorem 1.

## Reproduce the checks

Run these commands from the directory containing the paper. The verifier uses Python 3.8 or later and the standard library. The quick run reduces the number of numerical trials. Both runs use fixed seeds.

```sh
python3 -I -B -W error verify.py --quick
python3 -I -B -W error verify.py
```

A successful run ends with `PASS | four finite suites and regression cases`. The four suites cover Gaussian frame identities, paired residual observations, interpolation at squared nodes, and steps of the uniform algorithms. Exact identities and numerical examples test parts of the analytic proofs. The script does not solve the full minimax game or certify the theorems for all inputs.

## Build and cite

```sh
tectonic -X compile main.tex
```

The bibliography is included in the source. See [CITATION.cff](CITATION.cff) for citation metadata and [.zenodo.json](.zenodo.json) for the archive description.
