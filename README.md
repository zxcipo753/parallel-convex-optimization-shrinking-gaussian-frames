# The Query Depth of Parallel Convex Minimization on the Euclidean Ball

Qian Peng and Peiwei Wu  
[Correspondence](mailto:qianpeng@student.unimelb.edu.au)

[Paper](main.pdf) · [LaTeX source](main.tex) · [Finite checks](verify.py)

## Results

The objective is fixed before the private random draws. Each batch uses either exact values on the Euclidean unit ball or arbitrary subgradients at interior points. The replies may depend jointly on the current batch and on the past. Depth counts adaptive batches. The upper bounds include polynomial sequential work per round in $d$ and $1/\varepsilon$, with exact subtraction of the value at zero and comparisons at the oracle boundary. The polynomial degree can be very large.

* Theorems A and B give the depth exponent $\min(2\alpha,1/2)$ at $\varepsilon=d^{-\alpha}$ for each fixed $\alpha>0$ under a sufficiently large fixed polynomial width cap. The bounds in Table 1 retain the logarithms. Sections 1–8 give the high-accuracy algorithm. Section 10 gives the other two upper bounds.
* Theorem E in Section 9 gives a finite lower bound for an oracle revealing whole neighborhoods. The short-run construction in Section 9.9 gives a different bound with quadratic loss in the angle. Equation (B11) is a sufficient test for an integer lower bound.
* Theorem C uses the exact input $N=\lceil\varepsilon^{-2}\rceil$. It needs $N-1$ rounds with at most two subgradients or $2d+3$ values per round. This is eventually optimal at fixed tolerance when the width cap admits the algorithm. It is also eventually exact at $\varepsilon=k^{-1/2}$ for $2\le k=o((d/\log(2d))^{1/3})$.
* Theorem D measures the improvement over $1/\sqrt{k}$ after $k-1$ rounds at fixed $k\ge2$. For the joint probability and expectation requirements it is of order $\log(2Q)/d$ with $2\le Q\le d^c$ subgradient queries per round. For values it is of order $(\log d)/d$ with $d^{1+\gamma}\le Q\le d^c$, for fixed positive $\gamma,c$. The expectation-only comparison for subgradients requires $Q\ge d^\gamma$. Sections 11.2–11.3 give the algorithm and the matching comparisons.

## Reproduction

The bibliography and figure are embedded in the source. Use Tectonic and Python 3 with the standard library. The checks were run with Python 3.12.

~~~sh
tectonic main.tex
python3 -I -B -W error verify.py
python3 -I -B -O -W error verify.py --seed 618931 --trials 1600
~~~

The last line of a successful check begins with PASS. Required tests raise explicit exceptions and remain active under optimization. Integer and rational checks include measured rank-one identities, moment recurrences, interpolation, finite-grid and projection errors, and the budgets in (B10), (B11) and (C2). An inconclusive (B11) case falls outside the sufficient test.

Floating-point diagnostics include small matrix paths and comparisons of constrained support values. Branches can vary across platforms. Some refinements use reference optima. These calculations illustrate selected inequalities. They neither execute the full sampling schedules nor certify the general theorems.

## Formal results

The [project repository](https://github.com/zxcipo753/parallel-convex-optimization-shrinking-gaussian-frames) hosts the companion Lean 4 sources and their pinned dependencies. The archive corresponding to Section 14 has SHA-256 digest `e46de21c15765989ff043fe163cebc2a887d37a7a8e6bf6117fb6372d9cbdb6a`. See the declarations under Frame, HermiteWalk, Column, Sharp, Boundary and Phase.

The conditional matrix estimates take inverse and metric identities as hypotheses. The formal strict gap concerns the coordinate construction in Section 11.4. The asymptotic conclusions use explicit feasibility and lower-bound inputs. The oracle implementations, hard distributions, short-run estimates (B10)–(B11) and Theorem D have analytic proofs. Building the paper and running the finite checks require no proof assistant.
