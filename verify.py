#!/usr/bin/env python3
"""Finite checks for The Query Depth of Parallel Convex Minimization on the Euclidean Ball.

Python 3.8+ standard library only. Run on one thread with
nice -n 20 python3 -I -B -W error verify.py
Exact checks use integers and fractions. Floating-point diagnostics, in
particular chart_tests, may follow different paths across libm versions.
All required checks remain active under -O.
"""

from fractions import Fraction as F
from random import Random
from math import isqrt, log, log1p, exp, sqrt
import itertools, math, random, functools, collections, argparse
from collections import Counter

counts = Counter()


def require(cond, tag, info=None):
    if not cond:
        raise ArithmeticError((tag, info))
    counts[tag] += 1


def tr(M):
    return sum(r[i] for i, r in enumerate(M))


def diag(ds):
    return [[q if i == j else F(0) for j, q in enumerate(ds)] for i in range(len(ds))]


def eye(n):
    return diag([F(1)] * n)


def transpose(A):
    return list(map(list, zip(*A)))


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def add(A, B, k=1):
    return [[x + k * y for x, y in zip(a, b)] for a, b in zip(A, B)]


def sub(A, B):
    return add(A, B, -1)


def scale(A, q):
    return [[q * x for x in r] for r in A]


def mul(A, B):
    return [[dot(r, c) for c in transpose(B)] for r in A]


def mv(A, x):
    return [dot(a, x) for a in A]


def outer(x):
    return [[a * b for b in x] for a in x]


def inv(A):
    n = len(A)
    M = [r + w for r, w in zip(A, eye(n))]
    for j in range(n):
        p = M[j][j]
        M[j] = [F(x, p) for x in M[j]]
        for i in range(n):
            if i == j:
                continue
            M[i] = [x - M[i][j] * y for x, y in zip(M[i], M[j])]
    return [r[n:] for r in M]


def psd(A):
    while A:
        if A != transpose(A) or A[0][0] < 0:
            return False
        if not A[0][0]:
            if any(A[0]):
                return False
            A = [r[1:] for r in A[1:]]
        else:
            A = add([r[1:] for r in A[1:]], outer(A[0][1:]), -F(1, A[0][0]))
    return True


def vec(rng, n):
    return [
        F(rng.randint(-3, 3)) * rng.choice([F(1, 16), F(1), F(5)]) for _ in range(n)
    ]


def gram(rng, n, a):
    A = scale(eye(n), F(a))
    for _ in range(rng.randrange(n + 1)):
        A = add(A, outer(vec(rng, n)))
    return A


def metric_tests(rng, m):
    for j in range(m):
        n = 2 + j % 3
        G = gram(rng, n, F(1, 8))
        G1 = gram(rng, n, F(1, 8))
        D = gram(rng, n, 1)
        R = inv(D)
        u, u0 = vec(rng, n), vec(rng, n)
        D1 = add(add(D, outer(u), 2), outer(u0), 2)
        R1 = inv(D1)
        U = inv(G)
        V = inv(add(G, R))
        V1 = inv(add(G1, R1))
        K = inv(add(D, U))
        Kalt = mul(G, mul(V, R))
        require(
            K == Kalt and psd(sub(R, K)) and psd(sub(scale(K, 9), R)), "parallel sum"
        )
        z = mv(V, mv(R, u))
        a = dot(u, mv(K, u))
        require(mv(G, z) == mv(K, u), "exact payment")
        L = mul(V, mul(sub(R, R1), V))
        require(psd(add(L, outer(z), -1 / (9 * (1 + a)))), "rank charge")
        dV = sub(V1, V)
        residue = add(dV, mul(V, mul(sub(G1, G), V)))
        require(sub(residue, L) == mul(dV, mul(add(G1, R1), dV)), "inverse residual")
        require(
            psd(add(sub(residue, L), mul(dV, dV), -F(1, 8))), "noncommutative square"
        )
        b = F(1, 1024)
        c = b / 32
        # Check BOTH endpoints of a segment enclosing the analytic W.
        # X -> X+X^2 is matrix convex and need not be operator monotone.
        T = scale(outer(z), 1 / (1 + a))
        rhs = scale(mul(V, mul(sub(G1, G), V)), b)
        for endpoint in (0, 1):
            X = add(scale(T, endpoint * c), dV, -b)
            cap = scale(eye(n), F(1, 8))
            require(psd(sub(cap, X)) and psd(add(cap, X)), "endpoint increment norm")
            slack = sub(sub(rhs, X), mul(X, X))
            require(psd(slack), "square segment endpoint %d" % endpoint)
        require(psd(add(eye(n), mul(V, mul(G, V)), -b)), "failure mark sign")
        if j % 10 == 0:
            B = 1 + sqrt(1 + float(a))
            h = B - 2 - log(B / 2)
            mu = float(dot(u, mv(R, u)))
            require(min(h, log(B / 2)) + 1e-11 >= log1p(2 * mu) / 72, "endpoint cost")


def true_column_tests():
    """Direct rational test of (17)–(18) for nonzero columns in dimension two.

    Choose the displacement AFTER fixing the measured metric, so that
    sqrt(1 + u.Ku) is rational. No surrogate or rounding in this check.
    """
    rng = Random(320027)
    I = eye(2)
    zeta, xi = F(1, 1024), F(1, 32768)

    def det(A):
        return A[0][0] * A[1][1] - A[1][0] * A[0][1]

    def positive(A):
        return A[0][1] == A[1][0] and A[0][0] >= 0 and A[1][1] >= 0 and det(A) >= 0

    def vector():
        return [F(rng.randint(1, 9), 7), F(rng.choice((-1, 1)) * rng.randint(1, 9), 5)]

    for j in range(320):
        G, child = (add(scale(I, F(1, 8)), outer(vector())) for _ in range(2))
        D = add(I, outer(vector()))
        R = inv(D)
        perturb = F(j % 2, 1 << 80)
        h = vector()
        measured = add(G, outer(h), perturb)
        K = inv(add(D, inv(measured)))
        x, u0 = vector(), vector()
        q = dot(x, mv(K, x))
        t = F(rng.randint(1, 8), 8)
        while q * t * t >= 1:
            t /= 2
        u = [2 * t * a / (1 - q * t * t) for a in x]
        root = (1 + q * t * t) / (1 - q * t * t)
        require(root > 1 and root**2 == 1 + dot(u, mv(K, u)), "exact metric root")
        R1 = inv(add(add(D, outer(u), 2), outer(u0), 2))
        V = inv(add(G, R))
        V1 = inv(add(child, R1))
        E = sub(V1, V)
        v = [a / (1 + root) for a in mv(K, u)]
        z = [a / (1 + root) for a in mv(V, mv(R, u))]
        zhat = mv(inv(measured), v)
        require(
            zhat == [a / (1 + root) for a in mv(inv(add(measured, R)), mv(R, u))],
            "measured column identity",
        )
        err = [a - b for a, b in zip(z, zhat)]
        require(
            dot(err, err) <= (192 * perturb * dot(h, h)) ** 2, "true to measured error"
        )
        L = mul(V, mul(sub(R, R1), V))
        rhs = scale(mul(V, mul(sub(child, G), V)), zeta)
        W = outer(z)
        larger = scale(W, ((1 + root) / root) ** 2)
        values = []
        for rank in (W, larger):
            X = add(scale(rank, xi), E, -zeta)
            values.append(add(X, mul(X, X)))
            require(
                positive(sub(scale(L, 9), rank)) and positive(sub(rhs, values[-1])),
                "direct rank and square" if rank is W else "larger rank and square",
            )
        if det(sub(values[1], values[0])) < 0:
            counts["indefinite square differences"] += 1
        if perturb:
            counts["direct perturbed metrics"] += 1
    require(counts["indefinite square differences"] > 0, "monotonicity rejected")


def check_constants():
    for p in [16, 17, 18, 32, 60, 128, 10**2, 10**4]:
        lam = p**4
        for d0 in (1, 2, 100, 2**20, 10**30):
            d = d0 * d0
            k = lam.bit_length() - 1
            nu = 1 + isqrt((lam - 1) // k)
            H = d0 * p * p * (1 + isqrt(nu - 1))
            B = 4096 * p * p
            C = 1024 * d0 * p * p
            T = 2**70 * lam * H
            kappa = F(H, 2**42 * lam**2 * nu)
            beta = 4096
            require(kappa * (1 + F(40 * C * d, H * H)) <= d, "root payment reserve")
            require(kappa * T / (4 * beta) >= 2**14 * d, "cut cap")
            require(
                2**22 * lam * H < T / 2 and (1 / 4 + 81 / (B * B)) < 0.5,
                "stopping margin",
            )
            require(log(d) + log(lam) * 10 < lam, "scale range")
            require((512 * lam / 4 - 8 / 1024) > 150 * lam * log(2), "large mark")
            require(2 ** (-9 * 16) <= 2 ** (-100), "product tail")

    # Include exact threshold ties for both independent error budgets.
    for measurement, bisection in itertools.product((-1, 0, 1), repeat=2):
        for result in (F(1, 4) - F(1, 2**80), F(1, 4), F(1, 4) + F(1, 2**80)):
            measured = result - F(bisection, 64)
            true = measured - F(measurement, 64)
            if result >= F(1, 4):
                require(
                    measured >= F(15, 64) and true >= F(7, 32), "inverse guard pass"
                )
            else:
                require(
                    F(1, 2) - true > F(7, 32) and (F(1, 2) - true) ** 2 > F(1, 32),
                    "inverse guard failure",
                )
    # Exercise the outer step budgets at much smaller scales than in the proof.
    for n in (2, 3, 16):
        for D, M, root_steps in ((2, 6, 120 * n**1200), (n**4, n**50, 10 * n**1254)):
            step = F(D, M * root_steps)
            error = F(1, n**2600)
            gap = (
                F(D * M, root_steps)
                + F(D, n**2000)
                + (2 * D * error + error**2) / (2 * step)
            )
            require(gap < F(1, n**1200), "outer solver budget")


def quadrature():
    # Monomial moments from weighted walks on the Jacobi matrix, in the monic basis.
    for m in list(range(2, 30)) + [65, 128]:
        v = [1] + [0] * (m - 1)
        # Start another truncated walk at H_1, the coefficient of 1/L_0
        # in the tilted measure. Compare to closed Gaussian moments.
        tilted = [0, 1] + [0] * (m - 2)
        moment = [1, 0]
        for i in range(2, 2 * m + 2):
            moment.append((i - 1) * moment[-2])
        for i in range(2 * m + 1):
            if i < 2 * m:
                require(v[0] == moment[i], "ordinary moment walk")
            else:
                require(moment[i] - v[0] == math.factorial(m), "first missing moment")
            if i <= 2 * m - 2:
                require(
                    (v[0], tilted[0]) == (moment[i], moment[i + 1]),
                    "symbolic tilted walk",
                )
            elif i == 2 * m - 1:
                require(
                    moment[i + 1] - tilted[0] == math.factorial(m), "first tilt miss"
                )

            def nxt(a):
                return [
                    (a[j - 1] if j else 0)
                    + ((j + 1) * a[j + 1] if j + 1 < len(a) else 0)
                    for j in range(len(a))
                ]

            v, tilted = nxt(v), nxt(tilted)
    for p in [16, 17, 31, 32, 33, 128, 500, 2**10, 2**22, 2**40, 2**64, 2**128]:
        lam = p**4
        k = lam.bit_length() - 1
        nu = 1 + isqrt((lam - 1) // k)
        m = 4096 * nu**2
        require(
            m * k >= 4096 * lam and m <= 1024 * lam and 256 * nu == 4 * isqrt(m),
            "quadrature parameters",
        )
        require(9 * sqrt(2) * 4 * sqrt(exp(1)) < 4096 / 32, "Taylor factor")
        require(2 * m * (k // 2 + 5) >= 4096 * lam, "analytic remainder")


def boundary_tests(rng):
    # theta is dyadic with S^2 = theta, r = theta*S.
    for j, h in itertools.product([0, 1, 5, 22, 40, 70], [1, 3, 20, 70]):
        S = F(1, 2**j)
        th = S * S
        r = S * th
        delta = F(1, 2**h)
        err = th * delta / 1024
        for sign, nu, pct in itertools.product(
            [-1, 1], [0, F(1, 10**12), F(1, 2), 1, 5], [0, 1, 5, 520, 1025]
        ):
            # The true comparison here is with F(x_*), not the unsmoothed minimum.
            g = delta * (F(15, 32) + pct)
            if nu == 0:
                require(th * g - err * 3 >= th * delta / 8, "zero slope")
                continue
            # Lower bound on the cut pairing at the threshold, even if value estimates err.
            pairing = (th * g + nu * r - err - (th * delta / 8 + 2 * err * sign)) / (
                th * nu
            )
            require(2 * S * pairing - S * S >= th, "boundary cut")
        require(
            th * delta / 8 - 2 * err >= th * delta / 10 and 3 * 10 + 2 < 40,
            "stage budget",
        )
    for _ in range(400):
        q = F(rng.randrange(-1000, 1001), 1000)
        v = F(rng.randrange(-1000, 1001), 1000)
        g = F(rng.randrange(-1000, 1001), 1000)
        a = F(1, 2 ** rng.randrange(1, 25))
        vp = min(1, max(-1, v - a * g))
        require(
            2 * a * g * (v - q) <= (v - q) ** 2 - (vp - q) ** 2 + a * a * g * g,
            "projected step",
        )
    for d in [1, 2, 3, 1024, 10**6, 10**22, 10**60, 10**100]:
        l = (2 * d).bit_length()
        for j in [1, 4, 10, 21, 60]:
            delta = 2.0**-j
            sig = delta / (256 * (1 + isqrt(d - 1)))
            r = 1.0
            while r > sig * isqrt(l):
                r /= 8
            require(
                6 * (r / sig) ** 2 <= 6 * l and sig * sqrt(d) * 5 < delta / 32,
                "window and bias",
            )
            require(
                0.999999 * r ** (-2 / 3) <= 4 * (sig * isqrt(l)) ** (-2 / 3),
                "dyadic radius",
            )


def obstruction_tests():
    # Chebyshev endpoint witness. Exact rational nodes include the interpolation set.
    for k in range(1, 35):
        for i in range(1, k + 1):
            t = F(i * i, k * k)
            x = 1 - 2 * t
            a, b = F(1), x
            for _ in range(1, k):
                a, b = b, 2 * x * b - a
            p = (1 - b) / (2 * k * k * t)
            require(0 <= p and p * t <= F(1, k * k), "endpoint witness")
    # For monic Hermites the signed square has a simple unnormalised variant.
    import math

    def inner(a, b, shift):
        if not shift:
            return sum(c * y * math.factorial(i) for i, (c, y) in enumerate(zip(a, b)))
        return sum(
            c * y * math.factorial(max(i, j))
            for i, c in enumerate(a)
            for j, y in enumerate(b)
            if abs(j - i) == 1
        )

    for m in [1, 2, 3, 4, 5, 9, 13, 25, 32]:
        a = [0] * (m - 1) + [-isqrt(m), 1]
        require(inner(a, a, 1) == -2 * isqrt(m) * math.factorial(m), "linear tilt sign")
        require(
            inner(a, a, 0) == math.factorial(m) + isqrt(m) ** 2 * math.factorial(m - 1),
            "square norm",
        )
    for j in range(16, 300):
        lam = 2**j
        m = lam // (128 * j)
        require(2 * m * (12 + j + 10) <= lam / 8, "inverse heat loss")
        require(64 * m < lam and m >= 1, "witness range")


def quadrature_rule(m):
    # Independent Sturm bisection, orthogonal polynomial weights, small orders only.
    import math

    def count(x):
        sign = 1
        n = 0
        prev, cur = 1.0, x
        for i in range(1, m + 1):
            if cur:
                s = 1 if cur > 0 else -1
                if s != sign:
                    n += 1
                sign = s
            prev, cur = cur, x * cur - i * prev
        return m - n

    rule = []
    for i in range(m):
        a, b = -2 * sqrt(m), 2 * sqrt(m)
        for _ in range(90):
            x = (a + b) / 2
            if count(x) <= i:
                a = x
            else:
                b = x
        x = (a + b) / 2
        v = [1.0, x]
        for j in range(1, m - 1):
            v.append((x * v[-1] - sqrt(j) * v[-2]) / sqrt(j + 1))
        rule.append((x, 1 / math.fsum(y * y for y in v)))
    return rule


def quadrature_numeric():
    for m in (2, 3, 4, 9, 16, 28, 50):
        L = 4 * sqrt(m)
        rule = quadrature_rule(m)
        exact = [1.0]
        for j in range(1, 2 * m + 1):
            exact.append((j - 1) * exact[j - 2] if j % 2 == 0 else 0.0)
        for k in range(2 * m - 1):
            obs = math.fsum(p * (1 + z / L) * z**k for z, p in rule)
            target = exact[k] + exact[k + 1] / L
            require(abs(obs - target) < 1e-10 * max(1, target), "numeric Jacobi rule")
        for a in (0.01, 0.1, 0.3, 1.0):
            t = 1 / (4096 * sqrt(32))
            val = sum(p * (1 + z / L) * math.sin(a * z * t) for z, p in rule) * exp(
                -0.5 * a * a * (1 - t * t)
            )
            require(abs(val - a * t * exp(-0.5 * a * a) / L) < 1e-14, "heat direction")
            require(
                all(abs(z) <= 2 * sqrt(m) and 1 + z / L >= 0.5 for z, _ in rule),
                "tilt positivity",
            )

    # Inverting the heat kernel on the bounded-test obstruction before truncation.
    # Polynomials are little-endian coefficient vectors.
    def prod(x, y):
        z = [F(0)] * (len(x) + len(y) - 1)
        for j, v in enumerate(x):
            for i, u in enumerate(y):
                z[i + j] += v * u
        return z

    def heat(x, t, s2):
        out = [F(0)] * len(x)
        for j, c in enumerate(x):
            M = F(1)
            for k in range(0, j + 1, 2):
                if k:
                    M *= s2 * (k - 1)
                out[j - k] += c * math.comb(j, k) * M * t ** (j - k)
        return out

    for m in range(1, 13):
        h0, h1 = [1], [0, 1]
        for j in range(1, m):
            nxt = [0] + h1
            for i, v in enumerate(h0):
                nxt[i] -= j * v
            h0, h1 = h1, nxt
        for i, v in enumerate(h0):
            h1[i] -= isqrt(m) * v
        sq = prod(h1, h1)
        for t in [F(1, 4), F(1, 4096), F(1, 2**50)]:
            invheat = heat(sq, 1 / t, 1 - 1 / t**2)
            require(heat(invheat, t, 1 - t * t) == sq, "inverse heat polynomial")


def lower_tests(rng, trials):
    # Finite-family tests for the lifted support functions of Section 9.
    from math import exp, expm1, floor, fsum, hypot, isfinite, log, log1p, sqrt

    def check(ok, *witness):
        if not ok:
            raise AssertionError(witness)

    def close(a, b, tag, rel=1e-10, absolute=1e-13):
        check(
            isfinite(a)
            and isfinite(b)
            and abs(a - b) <= absolute + rel * max(abs(a), abs(b)),
            tag,
            a,
            b,
        )

    def exact():
        # Section 13 uses different geometric ratios for point queries.
        for t in (F(1, 2**28), F(1, 53), F(1, 4), F(1, 2), F(49, 50), 1 - F(1, 2**20)):
            b, c = (1 - t) / (1 + t), (1 + t) / 2
            R, M = (3 + t) / (2 * (1 + t)), (1 - t) * (2 + t) / (2 * (1 + t))
            require(R - c == 1 - t * R == M and c * (1 - b) == t, "pointwise crossing")
            for n in (1, 2, 5, 13, 32):
                a2 = 1 / sum(b ** (2 * i) for i in range(n))
                require(
                    n * a2 >= 1 and a2 * sum(b ** (2 * i) for i in range(n)) == 1,
                    "pointwise normalization",
                )
                s = b**n
                margin = min(M - s * (s + t * R), M - s * (R - s * c))
                require(
                    margin >= t * (1 - t) / 4 and M - t * (1 - t) / 64 > 0,
                    "pointwise smoothing margin",
                )
        # Endpoints of the residual intervals and both crossing slopes.
        for t in (
            F(1, 2**28),
            F(1, 53),
            F(1, 4),
            F(2, 5),
            F(7, 10),
            F(49, 50),
            1 - F(1, 2**20),
        ):
            p = t / (2 - t)
            q = (p + t) / 2
            for c in (
                1,
                (1 + t) / 2,
                (t + 1 / t) / 2,
                t + (1 / t - t) / 2**20,
                1 / t - (1 / t - t) / 2**20,
            ):
                b, s = 1 - t / c, (1 - t * c) / (1 + 2 * t + t * c)
                M, R = (1 - t * c) / (1 + t), (1 + c) / (1 + t)
                check(0 < b < 1 and 0 < s < 1 and R > 1, "admissibility", t, c)
                check(M == 1 - t * R == R - c == s * (1 + t * R), "crossing")
                check((1 + q) * 4 * (t - p) / 16 <= t - q, "lift slack")
                for k in (1, 2, 3, 5, 9, 15, 25):
                    v, z = b**k, s**k
                    check(
                        (1 / z - 1) * M >= 2 * k * t * R >= k * t >= c * (1 - v),
                        "future support",
                        t,
                        c,
                        k,
                    )
                    for x in (
                        0,
                        R / 2,
                        R * (1 - F(1, 10**8)),
                        R,
                        R * (1 + F(1, 10**8)),
                        10**9 * R,
                    ):
                        V = max(1 - t * x, x - c)
                        check(
                            V >= M and z * (v + t * x) <= V and z * (x - v * c) <= V,
                            "hidden score",
                            t,
                            c,
                            k,
                            x,
                        )
                        counts["exact score comparisons (pairs)"] += 1
                for n in (1, 2, 5, 13):
                    a2 = 1 / (4 * sum(b ** (2 * j) for j in range(n)))
                    check(a2 >= (1 - b * b) / 4 and a2 >= F(1, 4 * n), "norm")
                    check(sum(a2 * b ** (2 * j) for j in range(n)) == F(1, 4))
                    for i in range(n):
                        check(
                            t * sum(b**j for j in range(i, n)) + c * b**n == c * b**i,
                            "tail slack",
                            t,
                            c,
                            n,
                            i,
                        )
                        counts["exact comparator tail identities"] += 1
        check((F(11, 16) - F(1, 32)) / F(9, 8) == F(7, 12) > F(1, 2), "smooth gap")

    def parameter_tests():
        # Use logarithms even if a physical t would round to 1 in binary64.
        for d in (10**6, 10**9, 10**12, 10**15):
            D = log(d)
            for a in (1, 4, 32, 512):
                for ell in (
                    D / 4,
                    0.251 * D,
                    0.5 * D,
                    D,
                    8 * D,
                    d ** (1 / 3),
                    d**0.8,
                    d,
                    150 * d,
                    float(d * d),
                ):
                    cap = a * (log(2) + D + ell)
                    U = log(1000) + 2 * D + cap + log1p(exp(-cap))
                    p = sqrt(-expm1(-4 * U / d))
                    t = 2 * p / (1 + p)
                    lm = -4 * U / d - 2 * log1p(p)  # log(1-t)
                    logM = lm - log1p(t)
                    B = -2 * lm + log1p(3 * t)
                    check(B <= (8 * U / d + 20 * sqrt(U / d)) * (1 + 1e-14), "B")
                    numerator = ell + 0.5 * log(t) + logM - log(8)
                    check(
                        numerator + 1e-10 >= ell - D / 4 - 4 * U / d - log(64),
                        "numerator",
                        a,
                        d,
                        ell,
                    )
                    if numerator > 0:
                        T = min(d // 2 - 1, floor(numerator / B))
                        check(0 <= T <= d // 2 - 1, "depth")
                        log_ratio = logM + 0.5 * log(t) - log(2) - T * B + ell
                        check(log_ratio >= log(4) - 1e-7, "gap", d, ell, T, log_ratio)
                        if ell == D:
                            check(T > 0, "1/d")
                        counts["positive precision numerators (numeric)"] += 1
                    else:
                        counts["nonpositive finite numerators skipped"] += 1
                    if lm < -750:
                        counts["cases beyond binary64 exponent range"] += 1
        # Test near the cutoffs of (B9) in the moderate-accuracy range.
        for D in (25.0, 45.0, 80.0, 200.0, 500.0):
            U = 8 * D + log(1000)
            p = sqrt(-expm1(-4 * U / exp(D)))
            t = 2 * p / (1 + p)
            B = -2 * log1p(-t) + log1p(3 * t)
            logM = log1p(-t) - log1p(t)
            for z in (-1.0, -0.000001, 0.0, 0.000001, 1.0, 5.0, 0.25 * D, D):
                ell = -0.5 * log(t) + z
                T = floor(min(exp(min(2 * ell, 700.0)), (1 + max(0.0, z)) / t) / 4096)
                if T:
                    la = -0.5 * log(
                        4 * (-expm1(2 * (T + 1) * log1p(-t))) / (t * (2 - t))
                    )
                    check(logM + la - B * T + ell > log(4), "transition")
                    counts["transition gaps"] += 1

    def dot(x, y):
        return fsum(a * b for a, b in zip(x, y))

    def norm(x):
        return sqrt(dot(x, x))

    def add(x, a, y):
        return [u + a * v for u, v in zip(x, y)]

    def direction(rng, d):
        v = [rng.gauss(0, 1) for _ in range(d)]
        n = norm(v)
        return [u / n for u in v]

    def support(x, t, lift, start, stop, independent=False):
        """Hidden frame coordinates, then arbitrary orthogonal-complement entries.

        Clip just the coordinates in [start,stop). The independent solver
        bisects the norm of the clipped vector instead of choosing an active set.
        """
        ix = range(start, stop)
        free = lift * lift + dot(x[stop:], x[stop:])
        v = [0.0] * len(x)
        if independent:
            lo, hi = sqrt(free), sqrt(free + dot(x[start:stop], x[start:stop]))
            for _ in range(85):
                mid = (lo + hi) * 0.5
                value = free + fsum(min(abs(x[i]), t * mid) ** 2 for i in ix)
                if value > mid * mid:
                    lo = mid
                else:
                    hi = mid
            scale = hi
            for i in ix:
                v[i] = max(-t, min(t, x[i] / scale))
            for i in range(stop, len(x)):
                v[i] = x[i] / scale
            active = sum(abs(v[i]) >= t - 1e-12 for i in ix)
        else:
            order = sorted(ix, key=lambda i: -abs(x[i]))
            active = 0
            for i in order:
                rem = 1 - active * t * t
                check(rem > 0, "saturated cap", t, active)
                scale = sqrt((free + fsum(x[j] ** 2 for j in order[active:])) / rem)
                if abs(x[i]) <= t * scale:
                    break
                v[i] = t if x[i] > 0 else -t
                active += 1
            scale = sqrt(
                (free + fsum(x[j] ** 2 for j in order[active:])) / (1 - active * t * t)
            )
            for i in order[active:]:
                v[i] = x[i] / scale
            for i in range(stop, len(x)):
                v[i] = x[i] / scale
        z = lift / scale
        close(dot(v, v) + z * z, 1, "support norm", rel=2e-10)
        check(all(abs(v[i]) <= t + 1e-12 for i in ix), "slab", t, v)
        return dot(x, v) + lift * z, v, active

    class Profile:
        def __init__(self, n, t, C):
            self.n, self.t, self.C = n, t, C
            self.p = t / (2 - t)
            self.q = (self.p + t) / 2
            b = 1 - t / C
            s = (1 - t * C) / (1 + 2 * t + t * C)
            A = 0.5 / sqrt(fsum(b ** (2 * i) for i in range(n)))
            self.a = [A * b**i for i in range(n)]
            self.w = [s**i for i in range(n)]
            self.lift = C * A * b**n
            self.radius = (t - self.p) * self.lift / 16
            self.gap = (1 - t * C) / (1 + t) * self.a[-1] * self.w[-1]

        def raw(self, x, layer=None, independent=False):
            """Full objective when layer=None. Otherwise use only the prefix."""
            top = self.n if layer is None else layer + 1
            stop = self.n if layer is None else layer
            result = (0.0, "zero", [0.0] * len(x))
            for l in range(top):
                w = self.w[l]
                v = w * (self.a[l] - x[l])
                if v > result[0]:
                    g = [0.0] * len(x)
                    g[l] = -w
                    result = v, ("affine", l), g
                score, g, _ = support(x, self.t, self.lift, l, stop, independent)
                v = w * (score - self.C * self.a[l])
                if v > result[0]:
                    result = v, ("wall", l), [w * j for j in g]
            return result

    def compare_probe(P, center, x, i, independent=False):
        n = P.n
        check(
            norm(add(x, -1, center)) <= 4 * P.radius * (1 + 1e-9) + 1e-14,
            "outside neighborhood",
            P.radius,
        )
        D = hypot(norm(x[i:]), P.lift)
        check(max(map(abs, x[i:n])) <= P.t * D * (1 + 2e-12), "lift failed", i)
        for l in range(i + 1):
            a, ga, active = support(x, P.t, P.lift, l, n)
            b, gb, _ = support(x, P.t, P.lift, l, i, independent)
            close(a, b, "older support value")
            check(norm(add(ga, -1, gb)) <= 2e-9, "support gradient", i, l, ga, gb)
            if active >= 2:
                counts["multiple binding old slabs"] += 1
            counts["individual support comparisons"] += 1
        full = P.raw(x)
        vis = P.raw(x, i)
        close(full[0], vis[0], "maximum", rel=2e-12, absolute=1e-18)
        check(
            full[1] == vis[1] and norm(add(full[2], -1, vis[2])) <= 2e-9,
            "raw transcript",
            full,
            vis,
            i,
        )
        check(full[0] >= P.gap * (1 - 1e-10), "gap", i, P.gap, full[0])
        if full[1][0] == "wall" and full[1][1] < i:
            counts["earlier wall wins"] += 1
        counts["neighborhood probes"] += 1

    def hidden_tests(rng, trials):
        for k in range(trials):
            n = rng.randrange(3, 12)
            t = rng.choice((0.011, 0.07, 0.125, 0.21, 0.37, 0.52, 0.71))
            C = rng.choice(((1 + t) / 2, 1.0, 0.7 / t + 0.3 * t))
            P = Profile(n, t, C)
            # Guard against a large apparent optimum due to an invalid tail sum.
            u = P.a + [0.0, 0.0]
            close(norm(u), 0.5, "comparator")
            check(P.raw(u)[0] < 1e-13, "comparator value")
            i = rng.randrange(n)
            scale = rng.choice((0.0, 1e-18, 1e-10, P.a[i], 1.0, 1e3))
            old = rng.choice((0.0, 0.125, 1.0, 4.0, 10.0))
            prefix = [
                old * P.a[j] if j % 2 == 0 else old * rng.uniform(-1, 1)
                for j in range(i)
            ]
            sfx = [rng.uniform(-P.q, P.q) for _ in range(n - i)]
            if k % 2 == 0:
                sfx[0] = P.q
            if k % 3 == 0:
                sfx[-1] = -P.q
            factor = max(norm(sfx), 1.0)
            sfx = [x / factor for x in sfx]
            rest = sqrt(max(0, 1 - dot(sfx, sfx)))
            y = prefix + [scale * x for x in sfx] + [scale * rest, 0.0]
            check(max(map(abs, y[i:n])) <= P.q * norm(y[i:]) * (1 + 1e-12), "center")
            v = direction(rng, n + 2)
            d = [0.0] * (n + 2)
            d[rng.randrange(i, n)] = -1 if k % 2 else 1
            # At large centers shrink the requested floating-point displacement
            # if rounding put it outside the exact test ball.
            points = [y]
            for delta in (d, v):
                test = add(y, 4 * P.radius, delta)
                for factor in (3.9, 3.0, 2.0, 1.0, 0.0):
                    if norm(add(test, -1, y)) <= 4 * P.radius:
                        break
                    test = add(y, factor * P.radius, delta)
                points.append(test)
            for x in points:
                compare_probe(P, y, x, i, independent=(k % 17 == 0))
            # The conditional tail proof controls all drops. An independent
            # full-support solve checks against the active-set implementation.
            if k % 11 == 0:
                a = P.raw(y)
                b = P.raw(y, independent=True)
                close(a[0], b[0], "bisected cap")
                counts["independent whole maxima"] += 1
        check(
            counts["earlier wall wins"] and counts["multiple binding old slabs"],
            "coverage",
        )

    def adaptive_tests(rng, runs):
        # Physical frames use different signs and permutations. A public
        # algorithm combines older observed gradients, affine steps and
        # radial probes. Only the analysis projects onto unseen directions.
        d, n = 96, 9
        for k in range(runs):
            P = Profile(n, 0.42, 1.0)
            perm = list(range(d))
            rng.shuffle(perm)
            signs = [rng.choice((-1.0, 1.0)) for _ in range(d)]

            def physical(v, perm=perm, signs=signs):
                out = [0.0] * d
                for j in range(d):
                    out[perm[j]] = v[j] * signs[j]
                return out

            def coord(v, perm=perm, signs=signs):
                return [v[perm[j]] * signs[j] for j in range(d)]

            x = [0.0] * d
            replay = [0.0] * d
            complete = True
            for i in range(n):
                if i == n - 1:
                    queries, shadow = [x], [replay]
                else:
                    noise = [rng.choice((-1, 1)) / sqrt(d) for _ in range(d)]

                    def batch(point, noise=noise, radius=P.radius):
                        return [
                            point,
                            add(point, 0.1, noise),
                            add(point, -radius, noise),
                        ]

                    # Same policy and seed, each fed only its own previous replies.
                    queries, shadow = batch(x), batch(replay)
                replies = []
                for y, other in zip(queries, shadow):
                    check(norm(add(y, -1, other)) < 1e-10, "adaptive probes")
                    u, other_u = coord(y), coord(other)
                    if max(map(abs, other_u[i:n])) > P.q * norm(other_u[i:]) * (
                        1 + 1e-12
                    ):
                        complete = False
                        break
                    a = P.raw(u)
                    b = P.raw(other_u, i)
                    close(a[0], b[0], "adaptive value", absolute=2e-15)
                    check(
                        a[1] == b[1] and norm(add(a[2], -1, b[2])) < 1e-11,
                        "adaptive gradient",
                        a[1],
                        b[1],
                    )
                    if i == n - 1:
                        check(a[0] >= P.gap * (1 - 1e-10), "output probe")
                    replies.append((a, b))
                    counts["adaptive replies and outputs"] += 1
                if not complete or i == n - 1:
                    break
                # On the first steps advance by the observed affine displacement.
                # On later steps use another reply, including older walls.
                j = 0 if i < 3 or k % 2 == 0 else i % 3
                a, b = replies[j]

                def advance(probe, answer):
                    value, _, grad = answer
                    step = min(1e12, value / max(1e-30, dot(grad, grad)))
                    return add(probe, -step, physical(grad))

                x = advance(queries[j], a)
                replay = advance(shadow[j], b)
                check(norm(add(x, -1, replay)) < 1e-10, "adaptive replay")
            counts["complete adaptive paths" if complete else "irregular paths"] += 1
        check(counts["complete adaptive paths"] > 0, "adaptive coverage")

    def mutations():
        # Old slab active at y, with zero residual. Dropping the extra
        # coordinate makes a tiny displacement disclose a future column.
        P = Profile(4, 0.5, 1.0)
        y = [0.99, 0.0, 0.0, 0.0, 0.0]
        x = y[:]
        x[3] = 1e-5
        check(norm(x) < 1 and 1e-5 < P.radius, "leak test in ball")
        compare_probe(P, y, x, 1, True)
        P.lift = 0.0
        # The last free entry prevents 0/0 in the zero-lift mutant solver.
        x[-1] = 1e-16
        a, b = P.raw(x), P.raw(x, 1)
        check(
            a[1] == b[1] == ("wall", 0) and b[0] - a[0] > 3e-6,
            "undetected zero-lift leak",
            a,
            b,
        )
        counts["mutants rejected"] += 1
        # Without weights, opposite signs at a crossing allow a future affine
        # score to win. Use regular *center* coordinates, not just a slab test.
        P = Profile(3, 0.2, 1.0)
        P.w = [1.0] * P.n
        R = (1 + P.C) / (1 + P.t) * P.a[0]
        v = 0.98 * P.q * sqrt(R * R - P.lift**2)
        x = [v, -v] + [0.0] * (P.n - 2) + [sqrt(R * R - P.lift**2 - 2 * v * v)]
        check(
            v <= P.q * norm(x)
            and P.raw(x)[1] == ("affine", 1)
            and P.raw(x)[0] > P.raw(x, 0)[0] + 0.01,
            "undetected constant weights",
        )
        counts["mutants rejected"] += 1
        # Removing the walls permits a distant, still regular probe to expose
        # the second affine term before it is allowed.
        P = Profile(20, 0.1, 1.0)
        v = 0.99 * P.q
        x = [v, -v] + [0.0] * (P.n - 2) + [sqrt(1 - 2 * v * v)]
        check(
            v <= P.q * norm(x)
            and P.w[1] * (P.a[1] + v) > P.a[0] - v
            and P.raw(x)[1] == ("wall", 0),
            "undetected no-wall leak",
        )
        counts["mutants rejected"] += 1

    def prox_interval(P, x, layer):
        """Numerical primal and affine dual bounds for H at first-piece crossings.

        A pair g,h represents the affine minorant h + g.(w-x). Optimize a
        mixture of the first affine plane and a freshly linearized first wall,
        retaining ALL the scores in the upper bound. No convergence assumption.
        """
        mu = min(P.radius, P.gap / 8)
        g = [0.0] * len(x)
        h = 0.0
        a = [-1.0] + [0.0] * (len(x) - 1)
        ha = P.a[0] - x[0] - P.gap / 4
        stop = P.n if layer is None else layer
        mixed = False
        for _ in range(80):
            z = add(x, -mu, g)
            check(norm(add(z, -1, x)) <= mu + 1e-14, "prox displacement")
            raw, _, _ = P.raw(z, layer)
            lower = h - 0.5 * mu * dot(g, g)
            upper = max(0.0, raw - P.gap / 4) + 0.5 * mu * dot(g, g)
            check(lower <= upper + 2e-14, "dual violation", lower, upper)
            if upper - lower < 2e-14:
                return lower, upper, g, mixed
            value, v, _ = support(z, P.t, P.lift, 0, stop)
            hv = value - P.C * P.a[0] + mu * dot(v, g) - P.gap / 4
            diff = add(v, -1, a)
            alpha = (hv - ha - mu * dot(a, diff)) / (mu * dot(diff, diff))
            alpha = max(0.0, min(1.0, alpha))
            mixed = 1e-6 < alpha < 1 - 1e-6
            h = (1 - alpha) * ha + alpha * hv
            g = add(a, alpha, diff)
        raise AssertionError(("prox did not reach tolerance", upper - lower, layer))

    def smoothing_tests():
        for n in (2, 4, 7):
            for t in (0.08, 0.21, 0.45):
                for C in (1.0, (1 + t) / 2, (t + 1 / t) / 2):
                    P = Profile(n, t, C)
                    mu = min(P.radius, P.gap / 8)
                    # At this radius the first wall and affine term tie.
                    D = (1 + C) * P.a[0]
                    a = sqrt(D * D - P.lift**2)
                    for factor in (-0.8, -0.01, 0.0, 0.01, 0.8):
                        for shift in (-0.9, 0.0, 0.9):
                            x = [0.0] * n + [a + factor * mu]
                            x[-2] = shift * mu
                            lo, hi, g, mixed = prox_interval(P, x, None)
                            vl, vh, v, _ = prox_interval(P, x, 0)
                            check(
                                max(lo, vl) <= min(hi, vh) + 2e-14,
                                "prox intervals disjoint",
                                lo,
                                hi,
                                vl,
                                vh,
                            )
                            check(norm(add(g, -1, v)) <= 1e-6, "prox gradients")
                            check(lo >= 11 * P.gap / 16 - 3e-12, "envelope gap", lo)
                            counts["prox intervals"] += 1
                            counts["prox tests mixing active pieces"] += int(mixed > 0)
                    # A sample within the mollifier support around the comparator.
                    y = P.a + [mu]
                    lo, hi, _, _ = prox_interval(P, y, None)
                    check(abs(lo) + abs(hi) < 1e-13, "comparator smoothing")
        check(counts["prox tests mixing active pieces"] > 0, "no prox transitions")

    def tilted_scores():
        """Compare the full and prefix scores with disjoint numerical solvers."""
        for n in (1, 2, 3, 5, 8, 11):
            for t in (0.25/n, 0.125/n, 0.001/n):
                lift = t/sqrt(n)
                q = (t + t/(2-t))/2
                radius = (t-t/(2-t))*lift/16
                c = [(2*(n-i)-1)*t for i in range(n)]
                target = [(1-t*t)/sqrt(n)]*n+[0.0]
                full = max(-target[j]+c[j]*support(target,t,lift,j,n)[0]
                           for j in range(n))
                require(full <= -(1-4*n*n*t*t)/sqrt(n)+1e-13,
                        "tilted target (numeric)")
                for i in range(n):
                    for scale in (0.0, lift, 1.0, 1000.0):
                        # A zero residual and nearly extremal adjacent signs.
                        center = [(-1)**j * (j+1) for j in range(i)]
                        center += [(-1)**(j-i)*q*scale for j in range(i,n)]
                        center += [scale]
                        for shift in (-4, 0, 4):
                            x = center[:]
                            x[i] += shift*radius
                            scores = [-x[j]+c[j]*support(x,t,lift,j,n)[0]
                                      for j in range(n)]
                            visible = [-x[j]+c[j]*support(x,t,lift,j,i,True)[0]
                                       for j in range(i+1)]
                            for a,b in zip(scores,visible):
                                close(a,b,"tilted support retained",absolute=1e-12)
                            require(scores[i] >= -1e-12
                                    and scores[i]+1e-12 >= max(scores[i:]),
                                    "tilted dominance (numeric)")
                            close(max(scores),max(visible),"tilted maximum",
                                  absolute=1e-12)
        # Without the decrease in coefficients the second score can be exposed.
        t = 0.05
        lift = t/sqrt(2)
        x = [0.03,-0.03,1.0]
        require(0.03 < (t+t/(2-t))/2
                and -x[1]+t*support(x,t,lift,1,2)[0]
                > -x[0]+t*support(x,t,lift,0,2)[0],
                "constant tilted coefficients rejected (numeric)")

    tilted_scores()

    exact()
    parameter_tests()
    mutations()
    smoothing_tests()
    hidden_tests(rng, trials)
    adaptive_tests(rng, trials // 5)


def chart_tests(seed, paths):
    # Rescaled Gaussian charts with the metric, stops, mark and scalar law of Sections 4-6.
    from math import exp, log, log1p, sqrt, fsum, hypot, erf, erfc, pi, sin, cos

    worst = collections.defaultdict(float)

    def check(condition, *why):
        if not condition:
            raise AssertionError(why)

    def close(name, err, limit):
        check(math.isfinite(err) and abs(err) <= limit, name, err, limit)
        worst[name] = max(worst[name], abs(err))

    def nodes(n, rho):
        c = type(rho)(2)
        out = []
        for i in range(1, n + 1):
            c = c * (n - i + 1) / (n + i)
            out.append((rho * i * i / (n * n), c, c / (4 * i * i), c if i % 2 else -c))
        return out

    def algebra():
        for n in list(range(1, 21)) + [26, 32, 40]:
            row = nodes(n, F(1, 64))
            for k in range(n):
                check(
                    sum(c * t**k for t, _, _, c in row) == int(k == 0), "endpoint", n, k
                )
                counts["rational_moments"] += 1
            check(sum(g for _, _, g, _ in row) <= 1, "tangent mass")
            for t, b, g, c in row:
                check(
                    0 < b == abs(c) <= 2 and g * t == b * F(1, 256 * n * n), "weights"
                )
        # Exact scalar slack and frozen derivative at rational switches.
        for r in [F(i, 2) for i in range(-4, 13)]:
            for t in [F(0), F(1, 4), F(2), max(0, r) ** 2]:
                for x in [F(i, 3) for i in range(-18, 19)] + (
                    [(r * r - t) / (2 * r)] if r > 0 else []
                ):
                    y = max(0, max(r, 0) ** 2 - t)
                    new = max(0, max(r - x, 0) ** 2 - t - x * x)
                    slopes = ([0] if not y else []) + (
                        [-2 * r] if r > 0 and r * r >= t else []
                    )
                    check(all(new >= y + g * x for g in slopes), "support", r, t, x)
                    if r > 0:
                        sw = (r * r - t) / (2 * r)
                        check((new > 0) == (x < sw), "switch")
                        check((max(0, r - x) ** 2 == t + x * x) == (x == sw), "tie")
                    else:
                        check(new == 0, "inactive replacement")
                    counts["rational_slacks"] += 1
        for j in range(-60, 601):
            l = 2.0**j
            z = sqrt(1 + l)
            # Stable evaluation of the radial function and its conjugate gap.
            delta = l / (1 + z)
            dual = log1p(delta / 2)
            check(
                min(delta - dual, dual) >= log1p(2 * l) / 8 - 1e-14, "radial bound", j
            )
            check((1 + z) ** 2 >= 1 + l - 1e-14 * (1 + l), "rank one")
        # A control where the previous square-root penalty cannot pay a fixed
        # multiple of the log for an arbitrarily large second endpoint.
        check(512 * (1 - 1 / sqrt(1 + 2.0**200)) < 18 * log1p(2.0**201), "control")

    def plus(x, y, a=1.0):
        return (x[0] + a * y[0], x[1] + a * y[1])

    def times(x, a):
        return x[0] * a, x[1] * a

    def dot(x, y):
        return x[0] * y[0] + x[1] * y[1]

    def dist(x, y):
        return hypot(x[0] - y[0], x[1] - y[1])

    def clip_poly(poly, u, b):
        """Intersect a closed polygon with u.z >= b."""
        out = []
        p = poly[-1]
        a = dot(u, p) - b
        for q in poly:
            t = dot(u, q) - b
            if (a < 0) != (t < 0):
                out.append(plus(p, plus(q, p, -1), a / (a - t)))
            if t >= 0:
                out.append(q)
            p, a = q, t
        return out

    def minimize(poly, fg):
        """Return the best sampled primal point/value, never a lower bound."""
        val = math.inf
        for _ in range(150):
            x = (
                fsum(p[0] for p in poly) / len(poly),
                fsum(p[1] for p in poly) / len(poly),
            )
            f, g = fg(x)
            if f < val:
                val, z = f, x
            if max(dot(g, plus(x, p, -1)) for p in poly) < 3.0e-11:
                break
            sub = clip_poly(poly, times(g, -1), -dot(x, g))
            if not sub:
                break
            poly = sub
        return z, val

    def phi(a, s, t):
        return max(0.0, max(0.0, 4 * a - s) ** 2 - t) / (16 * a * a)

    BETA = 4096.0
    TAU = 0.0001

    def log_upper(x):
        """Rational upper bound for log(x), x >= 1."""

        def series(s):
            t = (s - 1) / (s + 1)
            terms = 12
            total = sum(t ** (2 * i + 1) / (2 * i + 1) for i in range(terms))
            tail = t ** (2 * terms + 1) / ((2 * terms + 1) * (1 - t * t))
            return 2 * (total + tail)

        check(x >= 1, "log range")
        k = x.numerator.bit_length() - x.denominator.bit_length()
        if x < 2**k:
            k -= 1
        return k * series(F(2)) + series(x / 2**k)

    def rational_payment(pred, sample):
        """Certify the rounded model at a cut, independently of the primal solve.

        Treat every stored binary float as an exact rational. The recorded box
        clipped by the stored halfspaces is maintained by exact intersections.
        A point below the payment must satisfy every tangent cut below.
        """
        rows = [(tuple(map(F, e)), F(b), F(a), F(t)) for e, b, a, t, _ in pred.rows]
        e, b, _, _ = rows[-1]
        pred.exact_poly = clip_poly(pred.exact_poly, e, b + 1)
        poly = pred.exact_poly
        check(poly, "empty rational polygon")
        paid = (
            F(9, 16) * len(rows)
            + F(BETA) / 2 * sum(F(row[4][1]) ** 2 for row in pred.rows)
            + 18 * log_upper(F(pred.D))
        )
        z = tuple(map(F, sample))
        for _ in range(80):
            x, y = z
            value = (
                (F(BETA) * y * y + F(TAU) * x * x) / 2 + F(pred.lin) * x + F(pred.off)
            )
            g = (F(TAU) * x + F(pred.lin), F(BETA) * y)
            for e, b, a, t in rows:
                r = max(0, 4 * a - dot(e, z) + b)
                if r * r > t:
                    value += (r * r - t) / (16 * a * a)
                    g = plus(g, e, -r / (8 * a * a))
            counts["rational payment planes"] += 1
            # Keep value + g.(p-z) <= paid. An empty polygon excludes
            # every such p without using feasibility of the sample.
            poly = clip_poly(poly, times(g, -1), value - dot(g, z) - paid)
            if not poly:
                counts["rounded model payments certified"] += 1
                return
            # Any rational evaluation point is valid. Rounding limits bit growth.
            z = tuple(F(float(sum(p[i] for p in poly) / len(poly))) for i in (0, 1))
        raise ArithmeticError(("payment not certified", len(rows)))

    class Predict:
        def __init__(self, box):
            self.poly = box
            self.exact_poly = [tuple(map(F, z)) for z in box]
            self.rows = []
            self.D = 1.0
            self.lin = self.off = self.v2 = self.paid = 0.0
            self.y2 = self.reward = 0.0

        def fg(self, z, price=None, base=None, new=None):
            x, y = z
            val = 0.5 * (BETA * y * y + TAU * x * x) + self.lin * x + self.off
            g = (TAU * x + self.lin, BETA * y)
            for e, b, a, t, _ in self.rows:
                s = dot(e, z) - b
                if base is not None:
                    r = 4 * a - dot(e, base) + b
                    if r <= 0:
                        continue
                    t = (0.5 * (r + t / r)) ** 2
                part = phi(a, s, t)
                val += part
                if part:
                    g = plus(g, e, -(4 * a - s) / (8 * a * a))
            if price is not None:
                u = x - price
                l = u * u / self.DK
                den = 1 + sqrt(1 + l)
                val += BETA * (l / den - log1p(0.5 * l / den))
                g = plus(g, (BETA * u / (self.DK * den), 0.0))
            if new:
                e, b = new
                s = dot(e, z) - b
                val -= 0.375 * log(s)
                g = plus(g, e, -0.375 / s)
            return val, g

        def predict(self, price, G):
            self.DK = self.D + 1 / G
            self.price = price
            self.m, _ = minimize(self.poly, lambda z: self.fg(z, price))
            return self.m

        def cut(self, e, star):
            m, c = self.m, self.price
            b = dot(e, m)
            check(
                dot(e, star) - b >= 2 - 1.0e-7 and hypot(*e) <= 1 + 1.0e-9,
                "target cut",
                m,
                e,
                star,
            )
            self.poly = clip_poly(self.poly, e, b + 1.0)
            check(self.poly, "empty polygon")
            z, _ = minimize(self.poly, lambda x: self.fg(x, c, m, (e, b)))
            p = plus(z, m, -1)
            a = dot(e, p)
            check(a >= 1 - 1.0e-7, "infeasible update")
            u, u0 = z[0] - c, m[0] - c
            v = u / (self.DK * (1 + sqrt(1 + u * u / self.DK)))
            old = self.D
            self.D += 2 * (u * u + u0 * u0)
            self.v2 += v * v
            self.lin += BETA * v
            self.off -= BETA * v * c
            self.y2 += p[1] * p[1]
            self.reward += v * (star[0] - c)
            for row in self.rows:
                row[3] += dot(row[0], p) ** 2
                counts["old_cut_updates"] += 1
            self.rows.append([e, b, a, 0.0, p])
            self.paid += 0.5625 + BETA * 0.5 * p[1] ** 2 + 18 * log(self.D / old)
            sample, primal = minimize(self.poly, self.fg)
            close("transfer", self.fg(z)[0] - primal, 3.0e-5)
            check(primal >= self.paid - 5.0e-5, "primal diagnostic", primal, self.paid)
            rational_payment(self, sample)
            check(self.v2 + 1 / self.D <= 9 + 1.0e-10, "scalar diagnostic")
            xx, xy, yy = 1.0, 0.0, 1.0
            total = 0.0
            for e1, b1, a1, t1, p1 in reversed(self.rows):
                x, y = e1
                close(
                    "future_squares",
                    (x * x * (xx - 1) + 2 * x * y * xy + y * y * (yy - 1) - t1)
                    / (1 + t1),
                    1e-8,
                )
                total += phi(a1, dot(e1, star) - b1, t1)
                xx += p1[0] ** 2
                xy += p1[0] * p1[1]
                yy += p1[1] ** 2
            ld = log(xx * yy - xy * xy)
            check(
                total <= 18 * ld + 1.0e-7 and ld <= log(self.D) + self.y2 + 1.0e-7,
                "reverse count",
            )
            check(
                0.5 * len(self.rows)
                <= 0.5 * TAU * star[0] ** 2
                + BETA * (0.5 * star[1] ** 2 + self.reward)
                + 1.0e-6,
                "prefix",
            )
            counts["cuts"] += 1
            return v

    def normal_pdf(z):
        return exp(-z * z / 2) / sqrt(2 * pi)

    @functools.lru_cache(None)
    def rule(m):
        # m points per Gaussian standard deviation. Extend to nine deviations.
        return [(j / m, normal_pdf(j / m) / m) for j in range(-9 * m, 9 * m + 1)]

    class Oracle:
        """f(u)=offset+l*u+k*abs(u). The physical extension is piecewise affine."""

        def __init__(self, l, k, grad):
            self.l, self.k, self.grad = l, k, grad
            self.offset = 37.0
            self.calls = 0

        def batch(self, points):
            endpoints = [p / max(1.0, abs(p)) for p in points]
            self.calls += len(points)
            if self.grad:
                flip = -1 if sum(endpoints) < 0 else 1
                ans = []
                for u in endpoints:
                    check(abs(0.5 * u) < 1, "open ray")
                    # One cell is exact on each such ray, ties may see the batch.
                    slope = self.l + self.k * (1 if u > 0 else -1 if u < 0 else flip)
                    ans.append(slope * u)
            else:
                self.calls += 1
                ans = [
                    (self.offset + self.l * u + self.k * abs(u)) - self.offset
                    for u in endpoints
                ]
            return [(2 + v) * max(1.0, abs(p)) for p, v in zip(points, ans)]

    class Chart:
        def __init__(self, oracle, x, R, A, sigma, mu, correction=0.0):
            self.o, self.x, self.R, self.A = oracle, x, R, A
            self.sigma, self.mu, self.corr = sigma, mu, correction
            # Exact cell integration for the toy oracle by linear interpolation.
            # The analytic cross-check below uses l,k instead of these replies.
            v = oracle.batch([-2.0, -1.0, 0.0, 1.0, 2.0])
            self.base = v[0]
            self.slope = v[1] - v[0]
            self.jumps = [(i - 1.0, v[i + 2] - 2 * v[i + 1] + v[i]) for i in range(3)]
            self.lines = [
                (v[i] - (i - 2) * (v[i + 1] - v[i]), v[i + 1] - v[i]) for i in range(4)
            ]

        def score(self, y, extra=0.0):
            """Integrate (22) on four affine cells, independently of obs().
            Given the standardized sum of the two Gaussian noises, the
            conditional second score is (z^2-1)/s^2. Its first two integrals
            at a cell endpoint use -z phi(z) and -(1+z^2) phi(z)."""
            p = self.x + self.R * y
            s = hypot(self.sigma, self.R * extra)
            lo = lo1 = total = 0.0
            for i, (a, b) in enumerate(self.lines):
                if i < 3:
                    z = (i - 1.0 - p) / s
                    phi = normal_pdf(z)
                    hi, hi1 = -z * phi, -(1 + z * z) * phi
                else:
                    hi = hi1 = 0.0
                total += (a + b * p) * (hi - lo) + b * s * (hi1 - lo1)
                lo, lo1 = hi, hi1
            return self.A * self.R**2 * (total / (s * s) + self.mu)

        def obs(self, y, extra=0.0):
            """Conditional value, slope and Hessian from an oracle stencil.
            The positive-part integral and its two Gaussian scores are exact."""
            x = self.x + self.R * y
            s = hypot(self.sigma, self.R * extra)
            f, g, h = self.base + self.slope * (x + 2), self.slope, 0.0
            for t, b in self.jumps:
                z = (x - t) / s
                w, p = 0.5 * erfc(-z / sqrt(2)), normal_pdf(z)
                f += b * ((x - t) * w + s * p)
                g += b * w
                h += b * p / s
            return (
                self.A * (f + 0.5 * self.mu * (x * x + (self.R * extra) ** 2)),
                self.A * self.R * (g + self.mu * x),
                self.A * self.R**2 * (h + self.mu),
            )

        def exact(self, z):
            a, p = z
            x, l, k = self.x + self.R * a, self.o.l, self.o.k
            s = hypot(self.sigma, p * self.R)
            f, g, h = l * x, l, 0.0
            # 2 max(1,|x|) = |x+1|+|x-1|.
            for v, w in [(x + 1, 1.0), (x - 1, 1.0), (x, k)]:
                t = erf(v / (sqrt(2) * s))
                u = sqrt(2 / pi) * exp(-0.5 * (v / s) ** 2)
                f += w * (v * t + s * u)
                g += w * t
                h += w * u / s
            return (
                self.A * (f + 0.5 * self.mu * (x * x + (self.R * p) ** 2)) - log(p),
                (
                    self.A * self.R * (g + self.mu * x),
                    self.A * self.R**2 * (h + self.mu) * p - 1 / p,
                ),
            )

        def target(self):
            # Independent bisections for the reference optimum and correct bin only.
            pl, pu = FLOOR, CEIL
            for _ in range(50):
                p = (pl + pu) / 2
                al, au = -LIMIT, LIMIT
                for _ in range(50):
                    a = 0.5 * (al + au)
                    if self.exact((a, p))[1][0] > 0:
                        au = a
                    else:
                        al = a
                if self.exact((a, p))[1][1] > 0:
                    pu = p
                else:
                    pl = p
            return a, p

        def local_pool(self, y, m):
            a, p = y
            pool = [
                (a + p * w, wt * self.obs(a + p * w)[0], 0.5 * w * w)
                for w, wt in rule(m)
            ]

            def fg(z):
                a1, p1 = z
                t, g, h = 0.0, 0.0, 0.0
                for v, w, c in pool:
                    u = (v - a1) / p1
                    obs = w * exp(min(40.0, c - u * u * 0.5)) * p / p1
                    t += obs
                    g += u * obs
                    h += (u * u - 1) * obs
                return t - log(p1), (g / p1, (h - 1) / p1)

            return fg

    LIMIT, FLOOR, CEIL = 8.0, 0.0625, 4.0
    HX, H, RAD = 0.069, 0.049, 0.040
    THETA = RAD / (4 * H)
    TOL = 1.0e-5

    def local(chart, y, cur, b):
        """Refine any suspect local constraint or gap against closed formulas."""
        for m in (1, 2, 4, 8, 16, 32, 64):
            fg = chart.local_pool(y, m)
            ref = chart.local_pool(cur, m)(cur)[0]

            def project(x):
                v = ((x[0] - y[0]) * H / HX, x[1] - y[1])
                v = times(v, min(1.0, RAD / max(hypot(*v), 1.0e-25)))
                return max(-LIMIT, min(LIMIT, y[0] + v[0] * HX / H)), max(
                    FLOOR, min(CEIL, y[1] + v[1])
                )

            z = y
            for _ in range(90):
                f, g = fg(z)
                # Steepest step in local coordinates. The test boxes are inactive.
                q = project(plus(z, ((HX / H) ** 2 * g[0], g[1]), -0.11 * z[1] ** 2))
                if dist(q, z) < 1.0e-10:
                    break
                z = q
            f, g = fg(z)
            val, gg = chart.exact(z)
            err = max(abs(f - val), dist(g, gg), abs(ref - chart.exact(cur)[0]))
            vi = dot(g, plus(z, y, -1)) + RAD * hypot(g[0] * HX / H, g[1])
            fail = f > (1 - THETA) * ref + THETA * b + TOL
            if err > 1.0e-8 or vi > TOL / 100:
                counts["local_refinements"] += 1
                if fail and val <= (1 - THETA) * chart.exact(cur)[0] + THETA * b + TOL:
                    counts["spurious_cuts"] += 1
                continue
            close("local_score", err, 1e-8)
            check(
                hypot((z[0] - y[0]) * H / HX, z[1] - y[1]) <= RAD + 1.0e-9, "locality"
            )
            if not fail:
                return z, None
            direction = (-THETA * HX * g[0], -THETA * H * g[1])
            rhs = dot(g, plus(y, z, -1)) + TOL / 3
            check(
                rhs > 3 * hypot(*direction), "invalid empirical plane", rhs, direction
            )
            # In these tests the plane itself gives the separating normal.
            return cur, times(direction, 1 / hypot(*direction))
        raise AssertionError(("local unresolved", y, cur, err, vi))

    def residual(chart, v, nd, score=False):
        if not score:
            return chart.obs(0.0, 1.0)[2] - fsum(
                c * chart.obs(t * v, sqrt(1 - t * t))[2] for t, _, _, c in nd
            )
        # Integrate the uniform random index and the inner Gaussian noises.
        return (
            chart.score(0.0, 1.0)
            + chart.corr
            - fsum(
                c * (chart.score(t * v, sqrt(1 - t * t)) + chart.corr)
                for t, _, _, c in nd
            )
        )

    def aux(chart, M, S, nd, m, q=0.0, direct=False, score=False):
        """Integrate both independent copies conditional on each shared v.
        direct=True evaluates the tangent at q for a separate drift test."""
        G = dG = tangent = b0 = energy = de = 0.0
        for t, b, g, _ in nd:
            s = sqrt(1 - t * t * S)
            for z, r in rule(m):
                y = t * M + s * z
                if score and not direct:
                    h = chart.score(y)
                else:
                    f, gf, h = chart.obs(y)
                h += chart.corr
                G += b * r * h
                dG += b * t * r * h * z / s
                b0 += g * t * r * y * h
                if direct:
                    gf += y * chart.corr
                    tangent += (
                        g
                        * r
                        * (
                            chart.obs(q)[0]
                            + 0.5 * chart.corr * (q * q - y * y)
                            - f
                            + gf * (y - q)
                        )
                    )
        s = sqrt(1 - S)
        for z, r in rule(m):
            v = M + s * z
            # Independence given v lets us take this product of conditional
            # integrals. raw_pair() separately samples the signed probes.
            obs = residual(chart, v, nd, score) * residual(chart, v, nd, score)
            energy += r * obs
            de += r * z * obs / s
        return G, dG, b0, energy, de, tangent

    def refined_aux(chart, M, S, nd, eta):
        ref = aux(chart, M, S, nd, 24)
        prev = None
        for m in (1, 2, 4, 8, 16, 24):
            a = aux(chart, M, S, nd, m, score=True)
            err = max(abs(i - j) for i, j in zip(ref, a)) / eta
            if prev is not None and err < 2.0e-8:
                close("price_inputs", err, 2.0e-8)
                return a
            prev = a
            counts["price_refinements"] += 1
        raise AssertionError("price refinement")

    class Mark:
        def __init__(self):
            self.G = None
            self.total = None
            self.b = 1 / 1024

        def move(self, G, D, S):
            V = 1 / (G + 1 / D)
            new = exp(self.b * (25 * S / 32 - V))
            if self.G is not None:
                before = self.total + self.Q * (G - self.G)
                check(before > 0 and new <= before + 2e-11, "new scalar mark")
                counts["scalar_resets"] += 1
            self.G = G
            self.total = new
            self.Q = self.b * V * V * new

    scalar_rule = quadrature_rule(4)

    def tilted(rng, L):
        return rng.choices(
            [z for z, _ in scalar_rule], [p * (1 + z / L) for z, p in scalar_rule]
        )[0]

    def solve(chart, rng):
        nd = nodes(3, 0.5)
        eta = nd[0][0] / 4
        q, pstar = chart.target()
        star = (q / HX, pstar / H)
        optimum = chart.exact((q, pstar))[0]
        b = math.ceil(optimum * 1.0e7) / 1.0e7
        cur = (0.0, 1.0)
        box = [
            (x / HX, y / H)
            for x, y in [(-LIMIT, FLOOR), (LIMIT, FLOOR), (LIMIT, CEIL), (-LIMIT, CEIL)]
        ]
        pred = Predict(box)
        M = S = 0.0
        marks = Mark()
        accepted = 0
        for _ in range(160):
            G, dG, b0, E, bE, _ = refined_aux(chart, M, S, nd, eta)
            check(G > 0.25 and E >= 0, "auxiliary guard")
            marks.move(G, pred.D, S)
            price = (b0 + 10 * bE + 0.05 * dG * marks.Q) / (eta * HX * G)
            m = pred.predict(price, G)
            while True:
                y = plus(times(cur, 1 - THETA), (HX * m[0], H * m[1]), THETA)
                z, e = local(chart, y, cur, b)
                if e is not None:
                    break
                check(
                    chart.exact(z)[0]
                    <= (1 - THETA) * chart.exact(cur)[0] + THETA * b + 1.01 * TOL,
                    "acceptance",
                )
                cur = z
                accepted += 1
                counts["acceptances"] += 1
                if (
                    accepted >= 38
                    or chart.obs(cur[0], cur[1])[0] - log(cur[1]) - b < 2.0e-6
                ):
                    gap = chart.exact(cur)[0] - optimum
                    close("box_gap", gap, 0.002)
                    return cur
            v = pred.cut(e, star)
            w = v / (5 * G)
            S += w * w
            check(S <= 0.5, "covariance", S)
            M += w * tilted(rng, 8)
            counts["biased_steps"] += 1
        raise AssertionError("toy horizon")

    def integrated(grad, seed):
        rng = random.Random(seed)
        sign = rng.choice([-1, 1])
        o = Oracle(sign * rng.uniform(0.58, 0.78), rng.uniform(0.055, 0.18), grad)
        A, mu, sig = 0.5, 0.28, 0.33
        x, R = 0.0, 1 / sqrt(mu * A)
        before = counts["cuts"]
        for j in range(4):
            A *= 2
            ch = Chart(o, x, R, A, sig, mu)
            a, p = solve(ch, rng)
            x, R = x + R * a, R * p
            check(R > 0 and abs(x) < 5, "frame")
            counts["chart_updates"] += 1
        out = x / max(1.0, abs(x))
        gap = o.l * out + o.k * abs(out) + abs(o.l) - o.k
        check(abs(out) <= 1 and 0 <= gap + 1.0e-12 and gap < 0.55, "projected gap", gap)
        counts["mixed_runs"] += int(counts["cuts"] - before >= 2)
        worst["toy_output_gap"] = max(worst["toy_output_gap"], gap)
        counts["stencil_calls"] += o.calls
        counts["gradient_runs" if grad else "value_runs"] += 1

    def drift(rng):
        ch = Chart(
            Oracle(0.47, 0.27, False),
            rng.uniform(-0.5, 0.6),
            0.79,
            1.2,
            0.6,
            0.24,
            0.11,
        )
        M, S = rng.uniform(-1.3, 1.3), rng.uniform(0.02, 0.21)
        nd = nodes(2, 0.7)
        eta = nd[0][0] / 4
        q = rng.uniform(-1, 1)
        G, dG, b0, E, bE, T = aux(ch, M, S, nd, 8, q, True)
        check(T >= 0, "tangent")
        # Explicitly test the common outer score and an incorrect replacement.
        vals = [(z, wt, residual(ch, M + sqrt(1 - S) * z, nd)) for z, wt in rule(8)]
        wrong = (
            2
            * sum(p * r for z, p, r in vals)
            * sum(z * p * r for z, p, r in vals)
            / sqrt(1 - S)
        )
        check(E >= -1.0e-12, "negative energy")
        if abs(wrong - bE) > 1.0e-5:
            counts["independent_outer_detected"] += 1
        Q = rng.uniform(0.3, 1.5)
        ew, gw = 4.2, 0.7
        c = (b0 + ew * bE + gw * Q * dG) / (eta * HX * G)
        v = rng.choice([-1, 1]) * rng.uniform(0.3, 0.7)
        B, L = 2.0, 9.0
        w = v / (B * G)
        check(S + w * w <= 0.5, "scalar size")
        expected = -(eta * HX / (B * L)) * v * (q / HX - c)
        kept = False
        for m in (1, 2, 3, 4, 6, 8):
            total = 0.0
            opposite = 0.0
            for z, wt in rule(m):
                G1, _, _, E1, _, T1 = aux(ch, M + w * z, S + w * w, nd, m, q, True)
                total += (
                    wt
                    * (1 + min(1, max(-1, z / L)))
                    * ((T1 - T) + ew * (E1 - E) + gw * Q * (G1 - G))
                )
                opposite += (
                    wt
                    * (1 - min(1, max(-1, z / L)))
                    * ((T1 - T) + ew * (E1 - E) + gw * Q * (G1 - G))
                )
            if abs(total - expected) < 3.0e-10:
                close("drift", total - expected, 3.0e-10)
                counts["drift_identities"] += 1
                if abs(expected) > 1.0e-5:
                    check(abs(opposite - expected) > 1.0e-5, "reversed bias undetected")
                    counts["reversed_bias_detected"] += 1
                kept = True
                break
            counts["drift_refinements"] += 1
        check(kept, "drift unresolved", total, expected)

    def raw_pair(rng, n=5000):
        # Genuine unintegrated two-probe rows, both query points fixed first.
        # Random stencils cover both oracle interfaces. This is a moment
        # diagnostic. It has sampling noise even for correct code.
        o = Oracle(0.25, 0.66, rng.randrange(2))
        ch = Chart(o, 0.23, 0.95, 1.0, 0.81, 0.45, 0.13)
        M, S = 0.94, 0.18
        nd = nodes(1, 0.77)
        true = aux(ch, M, S, nd, 16)
        sq = sqrt(1 - S)
        sums, sqs = [0.0] * 3, [0.0] * 3
        for _ in range(n):
            z = rng.gauss(0.0, 1.0)
            v = M + sq * z
            args = []
            for j in range(2):
                b = 0.77 if rng.getrandbits(1) else 0.0
                y = b * v + sqrt(1 - b * b) * rng.gauss(0.0, 1.0)
                p = ch.x + ch.R * y
                noise = rng.gauss(0.0, 1.0)
                args.append((p + ch.sigma * noise, (noise**2 - 1), -2 if b else 2))
            replies = o.batch([a[0] for a in args])
            a, b = [
                sg * (ch.A * ch.R**2 * (r * score / ch.sigma**2 + ch.mu) + ch.corr)
                for r, (_, score, sg) in zip(replies, args)
            ]
            for i, u in enumerate((a * b, a * b * z / sq, a * a)):
                sums[i] += u
                sqs[i] += u * u
        for i, y in enumerate((true[3], true[4])):
            dev = abs(sums[i] - n * y) / sqrt(max(1.0e-30, sqs[i] - sums[i] ** 2 / n))
            close("pair_studentized", dev, 10.0)
        check(sums[2] / n > true[3] + 1.0, "single-probe variance control")
        counts["single_probe_detected"] += 1
        counts["raw_pairs"] += n

    # Dense symmetric two-by-two matrices are stored in (11,12,22) order.
    I = (1.0, 0.0, 1.0)
    ZERO = (0.0, 0.0, 0.0)

    def add(A, B, t=1.0):
        return tuple(a + t * b for a, b in zip(A, B))

    def scale(A, t):
        return tuple(t * a for a in A)

    def mv(A, v):
        return A[0] * v[0] + A[1] * v[1], A[1] * v[0] + A[2] * v[1]

    def rank(v):
        return v[0] * v[0], v[0] * v[1], v[1] * v[1]

    def pair(A, B):
        return A[0] * B[0] + 2 * A[1] * B[1] + A[2] * B[2]

    def tr(A):
        return A[0] + A[2]

    def eig(A):
        m = tr(A) * 0.5
        s = hypot(A[0] - m, A[1])
        return m - s, m + s

    def inv(A):
        a, b, c = A
        return scale((c, -b, a), 1 / (a * c - b * b))

    def sandwich(A, B):
        x, y = A[:2], A[1:]
        return dot(x, mv(B, x)), dot(x, mv(B, y)), dot(y, mv(B, y))

    def expm(A):
        lo, hi = eig(A)
        if hi - lo < 1.0e-14:
            return scale(I, exp(lo))
        return add(scale(I, exp(lo)), add(A, I, -lo), (exp(hi) - exp(lo)) / (hi - lo))

    def matrix_path(rng, k=32):
        def fresh():
            angle = rng.random() * pi
            return add(
                scale(I, rng.uniform(0.125, 0.4)),
                rank((cos(angle), sin(angle))),
                10 ** rng.uniform(-1.0, 2.0),
            )

        G = fresh()
        D = I
        U = inv(G)
        V = inv(add(G, I))
        spent = ZERO
        b = 1 / 1024
        c = b / 32
        for i in range(k):
            u0, u = [(rng.uniform(-2, 2), rng.uniform(-2, 2)) for _ in range(2)]
            K = inv(add(D, U))
            v = times(mv(K, u), 1 / (1 + sqrt(1 + dot(u, mv(K, u)))))
            z = mv(U, v)
            A = add(scale(spent, c), V, -b)
            P = expm(A)
            Q = scale(sandwich(V, P), b)
            D = add(add(D, rank(u), 2), rank(u0), 2)
            spent = add(spent, rank(z))
            newG = fresh()
            newV = inv(add(newG, inv(D)))
            delta = add(newG, G, -1)
            mark = tr(P) + pair(Q, delta)
            new = tr(expm(add(scale(spent, c), newV, -b)))
            check(new <= mark + 2.0e-11 and mark >= 0, "matrix mark", new, mark)
            check(tr(P) - pair(Q, G) > 0, "low-child mark")
            if abs(P[1] * (V[0] - V[2]) - V[1] * (P[0] - P[2])) > 1.0e-10:
                counts["noncommuting"] += 1
            counts["matrix_resets"] += 1
            G, U, V = newG, inv(newG), newV
        counts["matrix_paths"] += 1

    def fourier_price(rng):
        """Check the complete vector price against a second calculation of
        the tilted tangent and unreset marks in an oblique 2D chart.
        F(y)=y'Ky/2 - sum amp*cos(a'y+b). Its Hessian is positive by norm."""
        K = (1.38, 0.19, 1.17)
        waves = [
            ((1.25, 0.74), rng.random() * 4.0, 0.19),
            ((-0.63, 1.42), rng.random() * 5.0, 0.16),
        ]
        check(eig(K)[0] > sum(dot(u, u) * c for u, b, c in waves), "Fourier PSD")
        nd = nodes(2, 0.73)
        eta = nd[0][0] / 4
        M = (rng.uniform(-2, 2), rng.uniform(-2, 2))
        S = (0.14, -0.056, 0.19)
        Q = (0.39, -0.29, 1.4)
        q = (0.63, -0.71)
        ew, gw = 13.0, 0.8
        fq = dot(q, mv(K, q)) / 2 - sum(c * cos(dot(u, q) + b) for u, b, c in waves)
        # Matrix cosine series of the conditional residual. The two factors
        # share V, so their averaged dot product uses sum AND difference waves.
        terms = []
        for u, b, c in waves:
            r2 = dot(u, u)
            terms.append(((0.0, 0.0), b, scale(rank(u), c * exp(-0.5 * r2))))
            for t, _, _, l in nd:
                terms.append(
                    (
                        times(u, t),
                        b,
                        scale(rank(u), -l * c * exp(-0.5 * (1 - t * t) * r2)),
                    )
                )
        pairs = []
        for u, b, A in terms:
            for v, e, D in terms:
                for sign in (1, -1):
                    pairs.append((plus(u, v, sign), b + sign * e, 0.5 * pair(A, D)))

        def evaluate(x, H):
            G = ZERO
            b0 = dq = de = (0.0, 0.0)
            tang = energy = 0.0
            for t, w, g, _ in nd:
                m, C = times(x, t), add(I, H, -t * t)
                mat = K
                hy = mv(K, m)
                lval = fq + 0.5 * (dot(m, mv(K, m)) + pair(K, C)) - dot(q, mv(K, m))
                for u, b, c in waves:
                    var = dot(u, mv(C, u))
                    a = dot(u, m)
                    h = c * exp(-0.5 * var)
                    co, si = cos(a + b), sin(a + b)
                    mat = add(mat, rank(u), h * co)
                    hy = plus(hy, u, h * (a * co - var * si))
                    lval += h * ((a - dot(q, u)) * si + (1 + var) * co)
                    dq = plus(dq, u, -w * h * si * t * dot(u, mv(Q, u)))
                G = add(G, mat, w)
                b0 = plus(b0, hy, t * g)
                tang += g * lval
            C = add(I, H, -1)
            for u, b, c in pairs:
                k = c * exp(-0.5 * dot(u, mv(C, u)))
                energy += k * cos(dot(u, x) + b)
                de = plus(de, u, -k * sin(dot(u, x) + b))
            check(tang >= -1.0e-9 and energy >= -1.0e-9, "nonnegative potentials")
            return tang + ew * energy + gw * pair(Q, G), G, b0, de, dq

        # First obtain the parent G, then recompute the price contraction
        # and the old affine value with the resulting parent Q.
        G = evaluate(M, S)[1]
        U = inv(G)
        D = (1.71, 0.24, 1.19)
        V = inv(add(G, inv(D)))
        Q = scale(sandwich(V, expm(add(scale(S, 1 / 32), V, -1))), 0.03)
        old, G, b0, de, dq = evaluate(M, S)
        u = (rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0))
        uu = mv(inv(add(D, U)), u)
        v = times(uu, 1 / (1 + sqrt(1 + dot(u, uu))))
        B, L = 3.0, 9.0
        w = times(mv(U, v), 1 / B)
        nextS = add(S, rank(w))
        check(eig(nextS)[1] < 0.5, "2D covariance")
        c = times(mv(U, plus(plus(b0, de, ew), dq, gw)), 1 / (eta * HX))
        drift0 = -eta * HX / (B * L) * dot(v, plus(times(q, 1 / HX), c, -1))
        for m in (1, 2, 4, 8):
            drift1 = fsum(
                p
                * (1 + max(-1, min(z / L, 1)))
                * (evaluate(plus(M, w, z), nextS)[0] - old)
                for z, p in rule(m)
            )
            if abs(drift1 - drift0) < 5.0e-11:
                break
            counts["vector_refinements"] += 1
        close("vector_price", drift1 - drift0, 5.0e-11)
        L2 = 16.0
        drift2 = fsum(
            p * (1 + z / L2) * (evaluate(plus(M, w, z), nextS)[0] - old)
            for z, p in quadrature_rule(16)
        )
        close("positive_cubature_price", drift2 - drift0 * L / L2, 5.0e-11)
        counts["Jacobi price drifts"] += 1
        for vec, factor, key in (
            (de, ew, "missing_square_detected"),
            (dq, gw, "missing_mark_detected"),
        ):
            if abs(drift1 - (drift0 - factor * dot(w, vec) / L)) > 1.0e-7:
                counts[key] += 1
        counts["vector_drifts"] += 1

    def product_tree():
        """Adaptive, coupled stake choices with exact independent step coins."""
        states = {(F(1), F(1)): F(1)}
        for j in range(4):
            nxt = collections.defaultdict(F)
            for (x, y), prob in states.items():
                for public in [-1, 1]:
                    s = x * (1 if x < y else -1) * public / 3
                    t = y * (1 if y < 2 * x else -1) * public / 2
                    for i in [-1, 1]:
                        for k in [-1, 1]:
                            nxt[x + i * s, y + k * t] += prob / 8
            states = nxt
            check(
                sum(x * y * prob for (x, y), prob in states.items()) == 1,
                "product process",
            )
            check(
                sum(prob for (x, y), prob in states.items() if min(x, y) >= 2)
                <= F(1, 4),
                "product tail",
            )
            counts["coupled_states"] += len(states)
        check(
            sum((1 + F(i, 3)) * (1 + F(i, 2)) / 2 for i in [-1, 1]) > 1,
            "shared coin control",
        )

    def ray_ties():
        # Deliberately put the same kink at some queried midpoints. Use four
        # legal whole-batch rules and every chain length in a short range.
        for m in range(1, 41):
            for k in range(m):
                b = F(2 * k + 1, 2 * m)
                true = 1 - 2 * b
                for tie in (F(1), F(-1), F(0), F((-1) ** (m + k), 3)):
                    approx = (m - 1 - 2 * k + tie) / m
                    check(abs(approx - true) <= 2 * F(1, m), "midpoint tie")
                    counts["ray_ties"] += 1

    def guard_controls():
        # Construct actual sharp small-curvature states using a positive
        # Hessian bump. A low G must give a large conditional square.
        for n in (1, 2, 3, 4, 8):
            nd = nodes(n, 0.5)
            M, S = 14.0 / nd[0][0], 0.48

            def H(m, s):
                return sqrt(2 / (1 + s * s)) * exp(-0.5 * m * m / (1 + s * s))

            G = sum(b * H(t * M, sqrt(1 - t * t * S)) for t, b, _, _ in nd)
            E = 0.0
            for z, wt in rule(8):
                v = M + sqrt(1 - S) * z
                E += (
                    wt
                    * (1 - sum(c * H(t * v, sqrt(1 - t * t)) for t, _, _, c in nd)) ** 2
                )
            check(
                G < 0.25 and E > 0.9 and G + sqrt(E) >= 1 - 1.0e-9,
                "low curvature",
                G,
                E,
            )
            counts["low_guard_controls"] += 1

    algebra()
    product_tree()
    ray_ties()
    guard_controls()
    for j in range(paths):
        rng = random.Random(19000 + seed + j)
        drift(rng)
        fourier_price(rng)
        raw_pair(rng)
        for _ in range(8):
            matrix_path(rng)
        if j < 4:
            integrated(bool(j % 2), seed + j)
    check(
        counts["mixed_runs"] and counts["old_cut_updates"] and counts["noncommuting"],
        "insufficient exercised paths",
        counts,
    )
    check(
        counts["missing_square_detected"]
        and counts["missing_mark_detected"]
        and counts["independent_outer_detected"]
        and counts["reversed_bias_detected"]
        and counts["single_probe_detected"],
        "mutation control",
    )
    for key, val in sorted(worst.items()):
        print("max %-28s %.9g" % (key, val))


def critical_integers():
    """Exact checks for Section 11.4. Never loop up to the potentially huge horizon."""
    for d in (1, 2, 100, 3, 10**10):
        k = (1 << 20) * d**2
        for n in (
            2,
            3,
            4,
            10,
            157,
            1000000,
            k - 1,
            k,
            k + 1,
            2 * k - 1,
            2 * k,
            2 * k + 1,
            2 * k + 2,
            4 * k,
            1024 * k,
        ):
            p = 4096 * d * n
            u = F(1, p)
            h, e, delta = u**4, u**24, u**10
            R = u**2 / (8 * n)
            base = n * delta + 3 * n * n * e + n * (n + 1) * e / 2
            # Negative controls only. A coarse bound charges 2n^2 h and the
            # all-mixed RHS charges n(n-1)h, against a single saving R.
            coarse = n * delta + 6 * n * n * e + n * n * (2 * h + e)
            full = base + n * (n - 1) * h
            require(
                (coarse < R) == (n < k) and (full < R) == (n <= 2 * k), "threshold", (d, n)
            )
            require(
                base < R / 2 and 2 * n * h <= R / (1 << 20),
                "mixed-step coefficients",
                (d, n),
            )
            if n == k:
                require(
                    2 * n * n * h == R and coarse > R and full < R,
                    "coarse comparison fails at k",
                    (d, n),
                )
            if n == 2 * k + 1:
                require(
                    n * (n - 1) * h == R and full > R,
                    "all-mixed RHS fails at 2k+1",
                    (d, n),
                )
            if d == 1 and n == 1 << 22:
                require(
                    F(1, 2**11) ** 2 * n == 1 and full > R,
                    "overcharge at a reciprocal square",
                )
            # Exact ceiling input convention at and around reciprocal squares.
            for offset, answer in ((-1, n + 1), (0, n), (1, n)):
                eps2 = F(1, n) + F(offset, 4 * n * n)
                lo, hi = 0, 1
                while hi * eps2 < 1:
                    hi *= 2
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    if mid * eps2 >= 1:
                        hi = mid
                    else:
                        lo = mid
                require(
                    hi == answer and lo * eps2 < 1 <= hi * eps2, "ceiling comparison"
                )
            # The largest eligible indices are n-m,...,n-1. The last step
            # is fictitious and central. Compare to m savings, including m=1.
            for m in sorted({1, n // 2, n - 1}):
                worst = base + m * (2 * n - m - 1) * h
                require(
                    worst <= base + 2 * n * h * m < m * R, "mixed aggregate", (d, n, m)
                )
                if m == n - 1:
                    require(worst == full, "eligible mixed weights")
            require(h < F(1, 2 * n) and base <= 2 * n * delta < R, "central steps")
            require(4 * n * n * delta < 1 - F(99, 100) ** 2, "first gradient norm")
            require(
                d * n * (u + (2 * n * delta + 2 * e) / h) < F(1, 100),
                "neighbor certificate",
            )
            require(
                4 * n * n * delta < u**2 and F(95, 100) ** 2 * n > (1 + u + n * e) ** 2,
                "terminal distance",
            )
            require(
                5 * (isqrt(d - 1) + 1) + 8 < p**16 and 2 * u**40 < delta,
                "support error and expected slack",
            )

    # Exhaust the actual weights and possible mixed positions for short paths.
    for n in range(2, 12):
        u = F(1, 4096 * n)
        delta, h, e = u**10, u**4, u**24
        for bits in itertools.product((0, 1), repeat=n - 1):
            m = sum(bits)
            lhs_floor = m * u * u / (8 * n)
            rhs = (
                n * delta
                + 3 * n * n * e
                + sum(i * (e + 2 * h * b) for i, b in enumerate(bits + (0,), 1))
            )
            require(
                rhs < (lhs_floor if m else 2 * n * delta),
                "short mixed subsets",
                (n, bits),
            )


def upper_sqrt(t, denominator):
    """An exact upper enclosure with error strictly below 1/denominator."""
    z = t * denominator**2
    r = isqrt(z.numerator // z.denominator)
    if r * r < z:
        r += 1
    require(r * r >= z and (not r or (r - 1) ** 2 < z), "sqrt enclosure")
    return F(r, denominator)


def strict_output(N, x):
    # x is an upper bound on the gap plus P^-10. No floating subtraction.
    return x <= 0 or N * x * x < 1


def more_tests(rng, trials):
    require(
        not strict_output(4, F(1, 2))
        and not strict_output(4, F(1, 2) + F(1, 2**160))
        and strict_output(4, F(1, 2) - F(1, 2**160))
        and strict_output(4, F(-1)),
        "strict endpoint controls",
    )
    reciprocal_paths(rng, trials)
    reciprocal_paths(Random(271828), 480, perturb=True)
    phase_paths(rng, trials)
    geometry(rng, trials)
    # Wrong metric order can never be fixed by a larger scalar if the ranges differ.
    G = [[F(2), F(1)], [F(1), F(2)]]
    R = eye(2)
    w = mv(inv(G), [1, 0])
    t = mv(inv(add(G, R)), [1, 0])
    require(
        not psd(add(scale(outer(t), 10**25), outer(w), -1)), "incorrect metric rejected"
    )
    # With G unchanged the RHS of (18) vanishes. Omitting -zeta E fails
    # on this actual, nonzero rank update, even before taking the trace.
    x = [F(1), F(0)]
    K = inv(add(R, inv(G)))
    q = dot(x, mv(K, x))
    u = [2 * a / (1 - q) for a in x]
    z = [a / (1 + (1 + q) / (1 - q)) for a in mv(inv(add(G, R)), u)]
    wrong = scale(outer(z), F(1, 32768))
    require(
        not psd(sub(diag([F(0), F(0)]), add(wrong, mul(wrong, wrong)))),
        "no inverse term rejected",
    )
    for N in [2, 3, 4, 8, 10, 16, 31, 64, 1000]:
        for d in [10**14, 10**20, 10**40, 10**120]:
            U = math.log(1000) + (3 + 5) * log(d) + log(2)
            p = sqrt(-math.expm1(-4 * U / d))
            t = 2 * p / (1 + p)
            B = -2 * log1p(-t) + log1p(3 * t)
            A = (1 - 1 / d) * sqrt(t * (2 - t) / (-math.expm1(2 * N * log1p(-t))))
            G = A * (1 - t) / (1 + t) * exp(-(N - 1) * B)
            require(
                G
                >= (1 - 1 / d) * (1 - t) / (1 + t) * exp(-7 * t * (N - 1)) / sqrt(N)
                - 1e-14,
                "sharp lower",
            )
            if d >= 10**40:
                require(
                    (1 - 0.002 / d) * (1 - 3 / d**2) * G > 1 / sqrt(N + 1),
                    "reciprocal lower",
                )


def reciprocal_paths(rng, trials, perturb=False):
    # Compare regret with any q, but certify the output against a lower bound
    # on min f. A value at a feasible q would give the opposite inequality.
    for j in range(max(48, trials // 5)):
        d = (1, 2, 4, 9)[j % 4]
        N = (2, 3, 4, 6, 9, 16)[(j // 4) % 6]
        P = 4096 * d * N
        H = F(1, P**4)
        u = F(1, P)
        e0 = u**24

        def zero(d=d):
            return [F(0)] * d

        def unit(k):
            e = zero()
            e[k] = F(1)
            return e

        den = P**40
        a = F(isqrt((P**80) // N), den)
        require(N * a * a <= 1 < N * (a + F(1, den)) ** 2, "step enclosure")

        def clip(v, den=den):
            n = dot(v, v)
            if n <= 1:
                return v
            scale = F(isqrt(den**2 * n.denominator // n.numerator), den)
            return [x * scale for x in v]

        def axpy(x, y, t):
            return [a + t * b for a, b in zip(x, y)]

        q = clip([F(rng.randint(-5, 5), 3) for _ in range(d)])
        mode = (j // 24) % 4
        if mode == 0:
            planes = [(unit(i), F(0)) for i in range(d)]
            q = [-F(isqrt(P**80 // d), P**40)] * d
        elif mode == 1:
            planes = [(unit(0), F(0))]
            q = [-x for x in unit(0)]
        elif mode == 2:
            planes = [(unit(0), F(0)), ([-v for v in unit(0)], -H / F(2))]
        else:
            planes = [
                (
                    clip([F(rng.randint(-5, 5), 5) for _ in range(d)]),
                    F(rng.randint(-4, 4), 7),
                )
                for _ in range(6)
            ]
        require(all(dot(w, w) <= 1 for w, _ in planes), "Lipschitz planes")

        def affine_floor(w, b, den=den):
            return b - upper_sqrt(dot(w, w), den)

        if mode == 0:
            # max_i x_i has minimum -1/sqrt(d).
            lower = -upper_sqrt(F(1, d), den)
        elif mode == 1:
            lower = F(-1)
        elif mode == 2:
            lower = -H / 4
        else:
            lower = max(affine_floor(w, b) for w, b in planes)

        def oracle(x, planes=planes, e0=e0):
            vs = [(dot(v, x) + b, v) for v, b in planes]
            f = max(t[0] for t in vs)
            active = rng.choice([v for val, v in vs if val == f])
            if perturb:
                # Inward perturbation, at most e_0/4 in norm. The resulting
                # global supporting loss on the ball is at most e_0/2.
                active = [(1 - e0 / 4) * a for a in active]
            return f, active

        fq = oracle(q)[0]
        oldx, oldf = zero(), F(0)
        v = zero()
        total = zero()
        loss = F(0)
        cost = F(0)
        credits = F(0)
        intercept = squares = residuals = F(0)
        slope = zero()
        for i in range(1, N + 1):
            total = axpy(total, v, 1)
            x = [y / i for y in total]
            f, c = oracle(x)
            g = c
            E = e0 if perturb else F(0)
            if i < N:
                answers = []
                for k in range(d):
                    for sign in (-1, 1):
                        y = axpy(x, unit(k), sign * H)
                        require(dot(y, y) < 1, "probe interior")
                        answers.append(oracle(y)[1])
                for b in answers:
                    diff = axpy(b, c, -1)
                    if dot(diff, diff) > u * u:
                        g = [(s + t) / 2 for s, t in zip(b, c)]
                        require(
                            1 - dot(g, g) > u * u / 4,
                            "perturbed midpoint" if perturb else "midpoint savings",
                        )
                        E += 2 * H
                        break
            slack = F(0) if i == 1 else oldf - f - dot(g, axpy(oldx, x, -1))
            require(
                slack >= -E and dot(g, axpy(x, q, -1)) >= f - fq - E, "support pair"
            )
            cost += i * E
            # Every g gives the global minorant f(x)-E + g.(y-x).
            slope = axpy(slope, g, 1)
            intercept += f - E - dot(g, x)
            squares += dot(g, g)
            credits += (i - 1) * (slack + E)
            loss += dot(g, axpy(v, q, -1))
            require(loss + cost >= i * (f - fq) + credits, "online average")
            raw = axpy(v, g, -a)
            nxt = clip(raw)
            require(dot(nxt, nxt) <= 1, "feasible projection")
            # Bound the true residual at step 1/sqrt(N) using a norm
            # enclosure and the distance between the two unprojected inputs.
            residuals += (max(0, upper_sqrt(dot(raw, raw), den) - 1) + F(1, den)) ** 2
            v = nxt
            oldx, oldf = x, f
        final = axpy(v, q, -1)
        loss_upper = a * loss + max(F(0), loss) / den
        require(
            2 * loss_upper + residuals
            <= dot(q, q) - dot(final, final) + squares / N + 5 * N * e0,
            "rational regret with residuals",
        )
        if mode == 3:
            lower = max(lower, affine_floor(slope, intercept) / N)
        require(lower <= min(fq, f), "lower versus feasible values")
        label = "perturbed support" if perturb else "strict output"
        require(strict_output(N, f - lower + u**10), label + " paths", (d, N, j, mode))
        counts[label + " mode %d" % mode] += 1


def phase_paths(rng, trials):
    # Full cheap phases on absolute value + affine examples, including tilted kinks.
    # Smoothed values are closed Gaussian integrals of the perspective extension.
    from math import erfc, pi

    for k in range(max(25, trials // 15)):
        t = rng.choice([-1, 1, 0, rng.uniform(-1, 1)])
        b = rng.choice([0.0, 0.01, 0.38, 0.5, 0.86, 1.0])
        a = (1 - b) * rng.choice([-1, 1])

        def f(x, a=a, b=b, t=t):
            return 2 + b * (abs(x - t) - abs(t)) + a * x

        q = min([-1.0, 1.0, t], key=f)
        x = 0.0
        for delta in [0.5, 0.25, 0.125, 0.0625, 0.03125]:
            sig = delta / 256
            jumps = [(-1, a - b + f(-1)), (t, 2 * b), (1, f(1) - a - b)]

            def smooth(w, jumps=jumps, sig=sig):
                y, g = -f(-1) * w, -f(-1)
                for pos, h in jumps:
                    z = (w - pos) / sig
                    mass = erfc(-z / sqrt(2)) / 2
                    y += h * ((w - pos) * mass + sig * exp(-z * z / 2) / sqrt(2 * pi))
                    g += h * mass
                return y, g

            require(f(x) - f(q) <= 2 * delta + 1e-11, "phase entry")
            require(f(q) - 1e-11 <= smooth(q)[0] <= f(q) + delta / 32, "phase bias")
            s = 1.0
            while s**3 > sig:
                s /= 2
            theta = s * s
            r = s**3
            v = 0.0
            # Stop when the desired inequality has become true; subsequent accepts only decrease F.
            for _ in range(int(40 / theta)):
                base = smooth(x)[0]
                if base - f(q) <= delta * 0.5:
                    break
                y = (1 - theta) * x + theta * v
                lo, hi = y - r, y + r
                if smooth(lo)[1] >= 0:
                    z = lo
                elif smooth(hi)[1] <= 0:
                    z = hi
                else:
                    for j in range(55):
                        z = (lo + hi) / 2
                        if smooth(z)[1] < 0:
                            lo = z
                        else:
                            hi = z
                val, g = smooth(z)
                drop = base - val
                require(g * (y - z) >= abs(g) * r - 1e-12, "local boundary inequality")
                require(
                    drop
                    >= theta * (base - smooth(q)[0])
                    + r * abs(g)
                    + theta * g * (q - v)
                    - 1e-11,
                    "phase tangent",
                )
                if drop >= theta * delta / 8:
                    x = z
                    counts["phase accepts"] += 1
                else:
                    require(g != 0, "nonzero on rejection")
                    new = min(1, max(-1, v - math.copysign(s, g)))
                    require(
                        (v - q) ** 2 - (new - q) ** 2 >= theta - 1e-12, "phase rejects"
                    )
                    v = new
            x = min(1, max(-1, x))
            require(f(x) - f(q) <= delta + 1.0e-11, "phase exits")
    require(
        counts["phase accepts"] > 0 and counts["phase rejects"] > 0, "phase coverage"
    )


def geometry(rng, trials):
    # Scalar extremal bounds and diagonal Gaussian examples, including floor and ceiling.
    for p in [17, 18, 31, 1000]:
        L = p**4
        for d in [1, 3, 10**4, 10**10]:
            C = 1024 * (isqrt(d - 1) + 1) * p**2
            require(
                1 / 16 + 40 / C < 0.08 and 0.16 + 0.4 + 1 - log(2) < 1, "handoff gap"
            )
            require(
                log(80) + 6.25**2 / 2 < 24
                and 400 * d * 16 * p * p / C <= 6.25 * sqrt(d),
                "ramp price",
            )
            require(
                10 / 16 + 1 / (512 * L) < log(2)
                and (10 * sqrt(L) - 1 / (16 * sqrt(L))) ** 2 / 2 > 30 * L * log(2),
                "density comparison",
            )
            for g in [0, d / 2, d, 1.0e10 * d]:
                require(
                    5 * g + 35 * d + 200 * (g + 4 * d) / C <= 40 * (d + g), "all laws"
                )
    for _ in range(trials):
        p = 10 ** rng.uniform(-9, 9)
        jp = p - 1 - log(p)
        require(jp >= -1e-13 and jp + log(p) >= -1 - 1e-13, "entropy tangent")
        require(2 * jp + log(p) > log(2) - 1 - 1e-12, "doubling minimum")
        if p >= 1:
            require(log(p) <= sqrt(2 * max(0, jp)) + 1e-12, "positive log")
        lam = 10 ** rng.uniform(-14, 7)
        C = 2048.0
        x = max(1 / 16, min(C, 1 / sqrt(lam)))
        E = max(0, x * x * lam - 1)
        D = max(0, 1 - x * x * lam)
        gap = lam * (1 - x * x) / 2 + log(x)
        require(15 * E + (1 - 1 / C) * D <= gap + 1.0e-9, "spectral transfer")
        y = 1 + rng.uniform(-0.032, 0.032)
        m = rng.uniform(-1, 1)
        r4 = -1.5 * log(y) - 0.5 * log(4 - 3 * y) + 6 * m * m / (4 - 3 * y)
        require(
            -1e-12 <= r4 <= 10 * (y - 1) ** 2 + 7 * m * m + 1.0e-12,
            "local likelihood ratio",
        )
        # Ordinary Gaussian reweighting and drift use different likelihoods.
        v = rng.uniform(-2, 2)
        A = rng.uniform(-2, 2)
        B = rng.uniform(-2, 2)
        q = rng.uniform(-1, 1)

        def extension(z, q=q):
            p = max(1, abs(z))
            return p * (2 + q * (z / p))

        require(
            extension(v * A + (1 - v) * B)
            <= v * extension(A) + (1 - v) * extension(B) + 1.0e-10
            if 0 <= v <= 1
            else abs(extension(A) - extension(B)) <= 5 * abs(A - B) + 1.0e-10,
            "perspective checks",
        )


def rotated_tests():
    """Rational rotations of diagonal SPD geodesics and rounded parent curvature.
    Along a fixed eigenbasis these dyadic powers are points of a geodesic
    for the affine-invariant metric. The algorithm uses Euclidean coordinates.
    """
    I = eye(2)

    def rot(x):
        f = (1 - x * x) / (1 + x * x)
        g = 2 * x / (1 + x * x)
        return [[f, -g], [g, f]]

    def frame(a, b, T):
        return mul(T, mul(diag([a, b]), transpose(T)))

    for k in (0, 1, 4, 10, 24, 52, 99):
        for r in (F(0), F(1, 7), F(1, 2), F(1, 2**25), F(999, 1000)):
            P = rot(r)
            O = rot(r + F(1, 3))
            M = 2**k
            require(mul(P, transpose(P)) == I, "orthogonal change")
            R = frame(F(M), F(1, M), P)
            require(mul(R, frame(F(1, M), F(M), P)) == I, "SPD inverse")
            G = add(R, I, F(1, 8))
            D = frame(F(1), F(M), O)
            J = inv(D)
            V = inv(add(G, J))
            for t in (F(0), F(1, 2**100), F(1, 3), F(2**90)):
                h = [t, -t / 2]
                u = mv(P, h)
                A = outer(u)
                S = inv(add(D, A, 2))
                L = mul(V, mul(sub(J, S), V))
                measured = add(G, outer([F(1, 3), F(2, 3)]), F(1, 2**90))
                K = inv(add(D, inv(measured)))
                z = mv(V, mv(J, u))
                require(
                    psd(add(scale(L, 9), outer(z), -1 / (1 + dot(u, mv(K, u))))),
                    "empirical column",
                )
                V0 = inv(add(measured, J))
                err = mv(sub(V, V0), mv(J, u))
                require(
                    dot(err, err) <= (1 + dot(u, mv(K, u))) * (F(192, 2**90)) ** 2,
                    "rounded resolvent",
                )
            # Floor, ceiling and interior eigenvalues. E and depletion have opposite signs.
            C = F(2**14)
            floor = F(1, 16)
            for x, y in ((floor, C), (floor, F(1)), (F(1, 2), C), (F(1), F(2))):
                P0 = frame(x, y, P)
                E = frame(F(1, 15) if x == floor else F(0), F(0), P)
                depletion = frame(F(0), F(1, 2) if y == C else F(0), P)
                Z = sub(scale(E, 16), scale(depletion, 1 / C))
                H = mul(inv(P0), mul(sub(add(I, E), depletion), inv(P0)))
                require(sub(mul(H, P0), inv(P0)) == Z, "spectral signs")
                require(
                    tr(mul(Z, sub(I, P0))) == 15 * tr(E) + (1 - 1 / C) * tr(depletion),
                    "spectral trace identity",
                )
                rotated = mul(R, P0)
                require(mul(inv(P0), inv(R)) == inv(rotated), "physical frame order")
    # Check precision and bias inequalities on a logarithmic scale.
    for h in [17, 20, 1000, 10**6]:
        lam = h**4
        require(257 * lam < (3800 - 3000 - 1) * lam * log(2), "settlement rounding")
        require(
            9 * (F(1, 32768) + 144 * F(1, 32768) ** 2) < F(1, 1024), "rank coefficients"
        )
        require(2 * F(1, 1024) ** 2 < F(1, 8192), "inverse coefficients")
        require(
            160000 - 2 * 48300 - 24000 > 20 and 300000 - 161000 > 1000,
            "sampling margins",
        )
        require(
            201 + (1 - 192000) / 2 < -30000 and 200 - 48000 < -30000, "clipping margins"
        )
        require(
            2 * (128 * lam) * 6 - 18 * lam - 2 * log(256 * lam, 2) > 1000 * lam,
            "Hermite root",
        )
        require(5 * sqrt(2) * 9 * sqrt(exp(1)) < 4096 / 32, "signed Taylor margin")


def phase_scales():
    """Exact finite substitutions in the phase diagram, Sections 10.3, 8 and 9.9."""
    for alpha in (F(1, 20), F(1, 6), F(24, 100), F(1, 4), F(26, 100), F(1), F(8)):
        descent, boundary, frame = 2 * alpha, (1 + 2 * alpha) / 3, F(1, 2)
        power = min(descent, boundary, frame)
        require(power == (descent if alpha < F(1, 4) else frame), "power exponents")
    for j in (1, 2, 4, 8, 16, 31, 63, 127, 257):
        # Final phase at epsilon = d^(-1/4), with d an exact fourth power.
        d = 1 << (4 * j)
        bits = (2 * d).bit_length()
        window = F(isqrt(bits), 1024 * (1 << (3 * j)))
        s = F(1)
        while s**3 > window:
            s /= 2
        steps = 40 / (s * s)
        require(
            s**3 <= window < 8 * s**3
            and steps**3 * bits < 4 * 40**3 * 8192**2 * isqrt(d)**3,
            "boundary logarithmic saving",
        )
    for h in (17, 18, 27, 64, 127, 1000, 10**5):
        lam = h**4
        k = lam.bit_length() - 1
        nu = 1 + isqrt((lam - 1) // k)
        for d in (1, 2, 3, 64, 65, 10**20 + 1):
            d0 = isqrt(d - 1) + 1
            H = d0 * h * h * (1 + isqrt(nu - 1))
            rounds = 4 * lam * (2 * (2**70 * lam * H) + 2)
            # Fourth powers clear the fractional exponents and the log divisor.
            scale4 = d0**4 * lam**11
            require(
                2**(4 * 73) * scale4 <= k * rounds**4 < 2**(4 * 76) * scale4,
                "frame logarithmic saving",
            )
    for j in (16, 20, 24):
        d, t = 1 << (4 * j), F(1, 1 << j)
        # For Q=d^3, N <= 64, xi=.002/d, U <= 8+24j for j >= 16.
        # The chosen t upper bounds the angle in the short-run lemma.
        require(t * t * d >= 16 * (8 + 24 * j), "finite angular bound")
        for n in (1, 2, 3, 4, 8, 16, 32, 64):
            require(1 > 22*(n+1)**3*t*t, "exact reciprocal lower")

def grid_and_integer_tests():
    """Rational checks for the probes in Section 11 and the short-run bound in Section 9."""
    for d in (1, 2, 3, 4, 5, 7, 8, 63, 64, 65, 32768, 10**8, 2**257):
        root = 1 + isqrt(d - 1)
        for n in (2, 3, 9, 64, 2**20, 2**40 + 1):
            p = 4096*d*n
            e = F(1, p**24)
            cells = 1 << (p**80 - 1).bit_length()
            mesh = F(1, p**40 * cells)
            require(
                F(1,4*n) + F(2*root,p**40) < F(1,n)
                and F(2*root,p**160) / mesh < F(1,p**30)
                and F(4*root,p**40) + F(6,p**30) < e,
                "grid domain rounding and support",
            )
            require(F(n*(2*d+1)*2*d*p**30,cells) < F(1,2*p**40),
                    "grid union estimate")
            for m in sorted({1, d, max(1,d//2)}):
                b = isqrt(m.bit_length())
                tau = F(b,2**26*n*n*root)
                u = tau/(1024*n**3)
                h, delta = u/(64*n**2), u*u
                require(1 <= b**2 <= m <= d and h < F(1,4*n)
                        and e < delta/(1000*n) and F(1,p**40) < delta/100,
                        "pair parameters")
                require(
                    4*n*e+n**3*h*h < delta/100 and e+3*n*h*u <= delta
                    and 8*n*n*delta < 1-F(99,100)**2 and 2*n*u+n*e < F(1,50),
                    "C2 absorption and residual",
                )
                require(6*n*u+2*(3*n*delta+e)/h < tau
                        and 256*n*tau <= F(b,2**18*n*root)
                        and F(2*root,p**80)+F(1,p**40) < tau/2
                        and F(m*d,p**80)+F(m,p**20) < F(1,2048*n),
                        "direction error budget")
                if b <= 64*n:
                    # b <= m <= 2048^(m-1). No huge power is formed.
                    require(F(b,2**17*n) <= F(1,2048)
                            and b <= m and b <= 2048**min(m-1,b),
                            "small projection threshold")
                else:
                    # log(2) >= 1/2, exp(-x) <= 1/x.
                    require((F(b,16)+1)**2/2 <= F(b*b-1,4)
                            and isqrt(m) >= 8*2048*n,
                            "large projection threshold")
                require((n+1)**3*delta**2 < 1
                        and delta/100+F(1,p**40) < (F(99,100)-F(1,2))*delta,
                        "moving tolerance and mean slack")
    for n in (1,2,3,5,8,16,63,256,4097):
        for t in (F(1,4*n), F(1,8*n), F(1,2**20*n), F(1,2**54*n)):
            p = t/(2-t)
            q = (t+p)/2
            x = n*n*t*t
            require((1+q)*(t-p)/4 <= t-q and x <= F(1,16), "B10 lift")
            for i in sorted({1, n, max(1,n//2)}):
                c = (2*(n-i)+1)*t
                require(1+2*c*t+c*c <= (1+2*x)**2
                        and 1-t*t-c*(n-i+2)*t >= 1-4*x
                        and c >= t, "B10 Lipschitz and comparator")
                for j in sorted({i+1,n}):
                    if i < j <= n:
                        cj = (2*(n-j)+1)*t
                        require(c-t >= cj+t, "B10 visible score")
            # Work in units of 1/sqrt(n). Bound the radial denominator by 1+t^2.
            lower = ((1-4*x)/(1+2*x)-2*t*t)/(1+t*t)
            require(lower >= 1-10*x and lower*(1-t*t) >= 1-11*x,
                    "B10 retained fraction")
            for offset in (F(1), F(1,3), F(1,2**22), F(1,2**128)):
                a = n+offset
                if offset > 22*a**3*t*t:
                    require(a*(1-11*x)**2 > n, "B11 strict sufficient test")
                else:
                    counts["B11 inconclusive"] += 1


    # A direction test beyond the crossover, without creating the Gaussian grid.
    for b,n in ((129,2),(193,3),(4097,64)):
        require(b>64*n and (F(b,16)+1)**2/2 <= F(b*b-1,4)
                and (b*b-1)//2 >= (8*2048*n).bit_length(),
                "large projection inequality")
    # Sharp one-sided constants for orders with rational cosine data.
    # The domination rule keeps the odd indices of the derivative formula.
    for nodes in ([F(1)], [F(1,2), F(1)], [F(1,4), F(3,4), F(1)]):
        order = len(nodes)
        weights = [math.prod(y/(y-x) for y in nodes if y != x)
                   for x in nodes]
        require(sum(weights[j]/nodes[j] for j in range(0, order, 2))
                == order**2, "odd Chebyshev node cost")
        for k in range(order):
            require(sum(w*x**k for w,x in zip(weights,nodes)) == (k == 0),
                    "Chebyshev interpolation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument("--trials", type=int, default=800)
    args = parser.parse_args()
    if args.trials < 200:
        parser.error("at least 200 trials")
    rng = Random(args.seed)
    print("seed", args.seed, "trials", args.trials, flush=True)
    critical_integers()
    grid_and_integer_tests()
    phase_scales()
    metric_tests(rng, args.trials)
    true_column_tests()
    check_constants()
    rotated_tests()
    quadrature()
    quadrature_numeric()
    boundary_tests(rng)
    obstruction_tests()
    lower_tests(rng, args.trials)
    chart_tests(args.seed, max(6, args.trials // 75))
    more_tests(rng, args.trials)
    for key, val in sorted(counts.items()):
        print("%7d  %s" % (val, key))
    print("PASS. Exact finite checks and numerical diagnostics completed.")


if __name__ == "__main__":
    main()
