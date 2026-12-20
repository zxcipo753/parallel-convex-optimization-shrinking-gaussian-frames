#!/usr/bin/env python3
"""Finite checks for Sublinear-Round High-Accuracy Parallel Convex Optimization.

Python 3.8+ standard library. Fixed seeds, no files or network required.
The tests exercise identities and finite models. They do not implement the
full optimization algorithms or certify their probabilistic quantifiers.
"""

import argparse
import math
import random
from fractions import Fraction as Rat
from functools import lru_cache


def require(ok, *data):
    if not ok:
        raise AssertionError(data)


def close(x, y, tol=4e-9):
    require(
        math.isfinite(x)
        and math.isfinite(y)
        and abs(x - y) <= tol * (1 + abs(x) + abs(y)),
        x,
        y,
    )


def add(x, y):
    return tuple(a + b for a, b in zip(x, y))


def sub(x, y):
    return tuple(a - b for a, b in zip(x, y))


def mul(t, x):
    return tuple(t * a for a in x)


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def norm(x):
    return math.sqrt(dot(x, x))


# Matrices in row order. Frobenius pairing uses both off-diagonal entries.
I = (1, 0, 0, 1)


def tr(A):
    return A[0] + A[3]


def det(A):
    return A[0] * A[3] - A[1] * A[2]


def tp(A):
    return A[0], A[2], A[1], A[3]


def inv(A):
    return mul(1 / det(A), (A[3], -A[1], -A[2], A[0]))


def mm(A, B):
    a, b, c, d = A
    e, f, g, h = B
    return (a * e + b * g, a * f + b * h, c * e + d * g, c * f + d * h)


def mv(A, x):
    return A[0] * x[0] + A[1] * x[1], A[2] * x[0] + A[3] * x[1]


def outer(x, y):
    return x[0] * y[0], x[0] * y[1], x[1] * y[0], x[1] * y[1]


def unit(t):
    return math.cos(t), math.sin(t)


def spectral(t, p, q):
    u = unit(t)
    return add(mul(q, I), mul(p - q, outer(u, u)))


def psi(A):
    return tr(A) - 2 - math.log(det(A))


def exact_polynomial():
    # Rational polynomials in two standard normals. Integrate products
    # from monomials, independently of score or derivative formulas.
    def plus(*args):
        z = {}
        for p in args:
            for m, x in p.items():
                z[m] = z.get(m, 0) + x
        return z

    def times(c, p):
        return {m: c * x for m, x in p.items()}

    def prod(*args):
        z = {(0, 0): 1}
        for p in args:
            w = {}
            for (i, j), x in z.items():
                for (k, l), y in p.items():
                    w[i + k, j + l] = w.get((i + k, j + l), 0) + x * y
            z = w
        return z

    def grad(p, i):
        return {
            (a - (i == 0), b - (i == 1)): x * (a, b)[i]
            for (a, b), x in p.items()
            if (a, b)[i]
        }

    def moment(k):
        return 0 if k % 2 else math.prod(range(1, k, 2))

    def mean(p):
        return sum(x * moment(i) * moment(j) for (i, j), x in p.items())

    def quad(A, x):
        return plus(
            *(times(A[2 * i + j], prod(x[i], x[j])) for i in range(2) for j in range(2))
        )

    def linear(A, x):
        return [plus(*(times(A[2 * i + j], x[j]) for j in range(2))) for i in range(2)]

    W = [{(1, 0): 1}, {(0, 1): 1}]
    u = (Rat(3, 5), Rat(-4, 5))
    A = (Rat(7, 5), Rat(1, 3), Rat(1, 3), Rat(5, 6))
    B = (Rat(2, 5), Rat(-1, 4), Rat(-1, 4), Rat(-1, 7))
    y = linear(A, W)
    y = [plus(p, {(0, 0): v}) for p, v in zip(y, u)]
    p = quad(I, y)
    ell = plus(prod(p, p, p), prod(y[0], y[0]), prod(y[1], y[1]))
    L = [grad(grad(ell, i), j) for i in range(2) for j in range(2)]
    M = tuple(map(mean, L))
    BW = linear(B, W)
    BL = plus(*(times(b, p) for b, p in zip(B, L)))
    actual = mean(
        plus(*(prod(BW[i], BW[j], L[2 * i + j]) for i in range(2) for j in range(2)))
    )
    uncentered = mean(prod(quad(B, W), BL))
    first = dot(mm(B, B), M)
    correction = tr(B) * mean(BL)
    require(actual == first + uncentered - correction, "fourth derivative")
    require(
        actual != first + uncentered and actual != first + uncentered + correction,
        "missing or wrong centering undetected",
    )
    vgrad = sum(t * mean(grad(BL, i)) for i, t in enumerate(u))
    orient = sum(
        u[i] * mean(prod(L[2 * i + j], BW[j])) for i in range(2) for j in range(2)
    )
    require(orient == vgrad and orient != 0, "third derivative")
    # Check that replacing the physical frame by a commuting product fails.
    R = (Rat(1), Rat(2, 7), Rat(-1, 9), Rat(4, 3))
    P = A
    C = mm(mm(R, mm(P, P)), tp(R))
    require(
        C == mm(mm(R, P), tp(mm(R, P))) and C != mm(mm(P, P), mm(R, tp(R))),
        "frame order",
    )
    print("rational Gaussian identities passed, centered fourth moment =", actual)


def temperatures_and_prox(rng):
    # Exact sign-sensitive primal/dual drift using an affine objective
    # minimized over a box. The local ball is inactive in this test.
    x = (Rat(1, 4), Rat(1, 3))
    v = (Rat(1, 5), Rat(1, 2))
    z = (Rat(-1), Rat(1))
    t, w = Rat(1, 3), Rat(3, 2)
    g = (Rat(1, 2), Rat(-2, 3))
    w1 = w / (1 - t)
    y = add(mul(1 - t, x), mul(t, v))
    s = mul(-w1 * t * t, g)
    x1 = add(y, s)
    v1 = add(v, mul(1 / t, s))

    def V(a, b, c):
        return c * dot(g, sub(a, z)) + dot(sub(b, z), sub(b, z)) / 2

    deduction = dot(s, s) / (2 * t * t)
    require(V(x1, v1, w1) + deduction == V(x, v, w) and deduction > 0)
    require(
        V(x1, sub(v, mul(1 / t, s)), w1) + deduction > V(x, v, w),
        "wrong dual sign undetected",
    )
    # Nonlinear projected steps with an active face allowed.
    active = 0
    for _ in range(1200):
        b = 1 + rng.random()
        t = rng.uniform(0.03, 0.49)
        w = 10 ** rng.uniform(-1, 3)
        w1 = w / (1 - t)
        y = tuple(rng.uniform(-1, 1) for _ in range(2))
        v = tuple(rng.uniform(-1, 1) for _ in range(2))
        x = y
        y = add(mul(1 - t, x), mul(t, v))
        d = tuple(10 ** rng.uniform(-1, 1) for _ in range(2))
        c = tuple(rng.uniform(-3, 3) for _ in range(2))

        def proj(a):
            return tuple(min(1, max(-1, e)) for e in a)

        opt = proj(c)

        def G(a, d=d, c=c):
            return sum(q * (i - j) ** 2 / 2 for q, i, j in zip(d, a, c))

        kap = w1 * t * t
        x1 = proj(tuple((e + kap * q * h) / (1 + kap * q) for e, q, h in zip(y, d, c)))
        active += int(max(map(abs, x1)) == 1)
        s = sub(x1, y)
        v1 = proj(add(v, mul(1 / t, s)))

        def pot(a, h, k, opt=opt, G=G):
            return k * (G(a) - G(opt)) + 0.5 * dot(sub(h, opt), sub(h, opt))

        rhs = pot(x, v, w)
        lhs = pot(x1, v1, w1) + dot(s, s) / (2 * t * t)
        require(lhs <= rhs + 1e-9 * (1 + rhs), "projected step", lhs, rhs)
        p = 10 ** rng.uniform(-3, 3)
        val = b * (p - 1 - math.log(p)) + (b - 1) * math.log(p)
        require(val >= math.log(b) - (b - 1) - 1e-12, "temperature")
        close(
            b * (1 / b - 1 - math.log(1 / b)) + (b - 1) * math.log(1 / b),
            math.log(b) - (b - 1),
        )
    require(active > 0)
    print("acceleration and temperature checks passed, active boxes =", active)


def gauss(t):
    return math.exp(-t * t / 2) / math.sqrt(2 * math.pi)


def cdf(t):
    return math.erfc(-t / math.sqrt(2)) / 2


def sqrt_spd(A):
    # 2 x 2 SPD, Cayley-Hamilton. Both matrices in products are retained.
    t = math.sqrt(det(A))
    return mul(1 / math.sqrt(tr(A) + 2 * t), add(A, mul(t, I)))


def floor_instance(x):
    """A constrained quadratic with an active eigendirection and rotated test."""
    c = 0.25
    p = c + 10 ** (3 * x[0] - 2)
    s = 10 ** (4 * x[1] - 2)
    P = (c, 0.0, 0.0, p)
    Q = ((1 + s) / c**2, 0.0, 0.0, 1 / p**2)
    # Constrained minimizer P, excess s in the first coordinate.
    uncon = (c / math.sqrt(1 + s), 0.0, 0.0, p)

    def obj(B):
        return 0.5 * dot(B, mm(Q, B)) - math.log(det(B))

    gap = obj(I) - obj(uncon)
    mid = mul(0.5, add(I, uncon))
    price = s / c * (mid[0] - c)
    require(
        s <= price + 1e-9
        and price <= obj(mid) - obj(P) + 1e-8
        and obj(mid) - obj(P) <= gap / 2 + 1e-8,
        "midpoint multiplier",
        x,
    )
    theta = (2 * x[2] - 1) * math.pi * 10 ** (-4 * x[3])
    other = max(c, p * math.exp((2 * x[4] - 1) * 0.35))
    B = spectral(theta, c + 10 ** (-7 * x[5]), other)
    L = mm(inv(P), B)
    T = sqrt_spd(mm(L, tp(L)))
    diff = sub(T, mul(c, inv(P)))
    require(
        diff[0] >= -1e-10
        and diff[3] >= -1e-10
        and det(diff) >= -1e-8 * (1 + norm(diff)),
        "root order",
        x,
    )
    delta = obj(B) - obj(P)
    charge = psi(T) + s * (T[0] - 1)
    require(delta + 1e-8 * (1 + abs(delta)) >= charge >= -1e-8, "recenter", x)
    pinv = inv(T)
    if delta <= 0.01:
        require(norm(pinv) < 2.84 and norm(sub(T, I)) <= 0.3, "approximate frame", x)
    # The wrong square root, formed from L^T L, need not carry the active sign.
    # A second mutation removes the lower floor from the comparison point.
    wrong = sqrt_spd(mm(tp(L), L))
    below = psi(sqrt_spd(mm(mm(inv(P), uncon), tp(mm(inv(P), uncon))))) > obj(
        uncon
    ) - obj(P)
    # Check covariance chart composition for an arbitrary second target.
    V = spectral(x[6] * math.pi, 0.34 + 2 * x[7], 0.45 + 2 * x[8])
    D = mm(inv(L), V)
    rel = sqrt_spd(mm(D, tp(D)))
    # min_O ||factor O-I||_F <= ||L^{-1}(V-T)||_F using the polar rotation.
    require(norm(sub(rel, I)) <= norm(mm(inv(L), sub(V, T))) + 1e-7, "polar", x)
    return (
        max(0.0, 1 - wrong[0]),
        price / max(gap, 1e-15),
        norm(sub(T, I)) / math.sqrt(delta + 1.0e-10),
        int(below),
        int(delta <= 0.01),
    )


def damped_and_score(rng):
    t = Rat(1, 4)
    x = (Rat(1, 6), Rat(1, 3))
    v = (Rat(1, 2), Rat(-1, 3))
    g = (Rat(2, 3), Rat(-1, 2))
    w = Rat(7, 3)
    opt = (-1, 1)

    def V(a, b, c):
        return c * dot(g, sub(a, opt)) + dot(sub(b, opt), sub(b, opt)) / 2

    for i in range(1, 32):
        alpha = Rat(i, 31)
        B = w / (1 - t)
        gamma = alpha * B * t * t
        s = mul(-gamma, g)
        z = add(add(mul(1 - t, x), mul(t, v)), s)
        wp = w + alpha * B * t
        xp = mul(1 / wp, add(mul((1 - alpha) * w, x), mul(alpha * B, z)))
        vp = add(v, mul(1 / t, s))
        require(V(xp, vp, wp) + dot(s, s) / (2 * t * t) == V(x, v, w), "damping")
        if alpha < 1:
            require(
                V(xp, add(v, mul(alpha / t, s)), wp) + dot(s, s) / (2 * t * t)
                != V(x, v, w),
                "damped dual mutation",
            )
    # Differentiate the log density at a fixed observation, even when B,P do not commute.
    for _ in range(360):
        P = spectral(rng.random() * 3, 0.25 + rng.random(), 0.25 + 2 * rng.random())
        B = spectral(rng.random() * 3, rng.uniform(-1, 1), rng.uniform(-1, 1))
        W = (rng.gauss(0, 1), rng.gauss(0, 1))
        u = (rng.uniform(-1, 1), rng.uniform(-1, 1))

        def logpdf(t, P=P, W=W, B=B, u=u):
            L = add(P, mul(t, B))
            w = mv(inv(L), sub(mv(P, W), mul(t, u)))
            return -math.log(det(L)) - 0.5 * dot(w, w)

        h = 2e-6
        direct = (logpdf(h) - logpdf(-h)) / (2 * h)
        score = dot(W, mv(inv(P), add(u, mv(B, W)))) - tr(mm(inv(P), B))
        close(direct, score, 2e-8)
    print("damped affine identities 31, noncommuting score derivatives 360")


def homogeneous(m):
    # Density in t = ||Y||-sqrt(m). Conditional z integration is analytic.
    root = math.sqrt(m)
    data = []
    for i in range(-2304, 2305):
        t = i / 256
        r = root + t
        weight = math.exp((m - 1) * math.log1p(t / root) - root * t - 0.5 * t * t)
        data.append((r * r / m, 0.5 * t * (r + root), weight))
    total = sum(w for _, _, w in data)

    def params(k):
        p = u = v = 0.0
        for rr, x, w in data:
            q = w * cdf(x / k)
            p += q
            u += rr * q
            v += k * w * gauss(x / k)
        return p / total, u / total, v / total

    lo = 0.1 * m**0.25
    hi = 3 * m**0.25
    for _ in range(43):
        k = (lo + hi) / 2
        p, u, v = params(k)
        if v < u:
            lo = k
        else:
            hi = k
    close(u, v, 1.0e-10)
    for delta in (m ** (-0.5), m ** (-0.25), 1.0):
        b = 1 + delta
        h = -m * delta / (2 * k * b)
        pp = 1 / b
        q = math.sqrt(pp)
        g = y = z = 0.0
        for rr, x, w in data:
            a = (q * q * (x + m / 2) - m / 2 - k * h) / (k * pp)
            g += w * (p - cdf(a)) * k
            y += w * rr * cdf(a)
            z += w * k * gauss(a) / pp
        close(g / (total * u), 0.0, 1e-9)
        close(b * q * q * y / (total * u), 1.0, 1e-9)
        close(b * pp * pp * z / (total * u), 1.0, 1e-9)
        require(0.1 < abs(h) / (m**0.75 * delta) < 1)
    require(0.5 <= k / m**0.25 <= 2, "root outside analytic bracket")
    print(f"quadrature m={m}  k/m^.25={k / m**0.25:.8f}  p={p:.8f}  u={u:.8f}")


def path_and_moment(rng):
    # l''(w)=(1+(w-h)^2)/(2+h^2). A linear correction makes E l'=0.
    # Solve the differentiated mean/factor equations in one dimension.
    for i in range(1, 128):
        h = Rat(i, 37)
        d = 2 + h * h
        cross = -2 * h / d
        factor = (4 + h * h) / d
        B = -1 / (factor + 1 - cross**2)
        v = -cross * B
        require(v + cross * B == 0 and cross * v + (factor + 1) * B == -1)
        # Independently integrate l''(w)(v+Bw)^2 using the first four moments.
        nonnegative = (
            (1 + h * h) * v * v
            + v * v
            - 4 * h * v * B
            + (1 + h * h) * B * B
            + 3 * B * B
        ) / d
        require(nonnegative > 0 and nonnegative + B * B == -B and B * B <= 1 and v != 0)
        require(nonnegative - B * B != -B, "omitted entropy or wrong sign")
    # Complete the fourth likelihood tilt with full two-dimensional matrices.
    for _ in range(512):
        t = rng.uniform(-3.0, 3.0)
        p = rng.uniform(0.25, 1.3)
        q = rng.uniform(0.25, 1.3)
        P0 = spectral(t, p, q)
        P = add(P0, spectral(t + 0.37, 0.0005, -0.00046))
        m = mv(inv(P0), (0.00028, -0.00042))
        C = mm(mm(inv(P0), mm(P, P)), inv(P0))
        G = inv(C)
        L = sub(mul(4, G), mul(3, I))
        H = sub(mul(4, I), mul(3, C))
        vec = mul(4, mv(G, m))
        direct = math.exp(0.5 * dot(vec, mv(inv(L), vec)) - 2 * dot(m, mv(G, m))) / (
            det(C) ** 2 * math.sqrt(det(L))
        )
        simple = math.exp(6 * dot(m, mv(inv(H), m))) / math.sqrt(det(C) ** 3 * det(H))
        close(direct, simple, 1e-12)
        close(norm(sub(mv(inv(L), vec), mul(4, mv(inv(H), m)))), 0.0, 1e-12)
        require(1 <= simple < 1.002)
    print("exact scalar path velocities 127, floating fourth likelihood tilts 512")


def noisy_damped(rng):
    # Inexact quadratic gradient, constrained Newton root for the perturbed
    # objective, arbitrary damping. No test relies on tiny theorem-scale numbers.
    active = 0
    for _ in range(1200):
        v = tuple(rng.uniform(-1, 1) for _ in range(2))
        x = tuple(rng.uniform(-1, 1) for _ in range(2))
        d = tuple(10 ** rng.uniform(-1, 1) for _ in range(2))
        target = tuple(rng.uniform(-2, 2) for _ in range(2))

        def proj(a):
            return tuple(min(1, max(-1, e)) for e in a)

        opt = proj(target)

        def f(a, d=d, target=target):
            return sum(c * (i - j) ** 2 / 2 for i, j, c in zip(a, target, d))

        def energy(a, b, w, opt=opt, f=f):
            return w * (f(a) - f(opt)) + 0.5 * dot(sub(b, opt), sub(b, opt))

        t = rng.uniform(0.03, 0.35)
        w = 10 ** rng.uniform(-2, 3)
        B = w / (1 - t)
        y = add(mul(1 - t, x), mul(t, v))
        e = mul(0.013, unit(6 * rng.random()))
        alpha = rng.uniform(0.05, 1.0)
        while True:
            gamma = alpha * B * t * t
            z = proj(
                tuple(
                    (i + gamma * (j * k - l)) / (1 + gamma * k)
                    for i, j, k, l in zip(y, target, d, e)
                )
            )
            s = sub(z, y)
            if norm(s) <= t * 2:
                break
            alpha /= 2
        wp = w + alpha * B * t
        xp = mul(1 / wp, add(mul((1 - alpha) * w, x), mul(alpha * B, z)))
        vp = proj(add(v, mul(1 / t, s)))
        active += int(max(map(abs, vp)) == 1 or max(map(abs, z)) == 1)
        val = energy(xp, vp, wp) + dot(s, s) / (2 * t * t)
        budget = energy(x, v, w) + 4 * 2 * norm(e) * (wp - w)
        require(val <= budget + 1e-9 * (1 + budget), "noisy damped step")
    require(active > 0)
    print("noisy projected damped updates 1200, active =", active)


def staggered_tests(rng):
    # With K = 100 beta N, beta/K = 1/(100 N).
    # Work in units of m. Exact arithmetic for the breakpoints and slopes.
    tables = {}
    for j in range(10):
        n = 2**j
        ts = [1 + Rat(i, n) for i in range(n + 1)]
        roots = [1 / (2 * b * (1 - Rat(i, 100 * n))) for i, b in enumerate(ts)]
        walls = [(a + b) / 2 for a, b in zip(roots, roots[1:])]
        for i, x in enumerate(roots):
            require(Rat(1, 4) <= x <= 1 and 2 * x * ts[i] * (1 - Rat(i, 100 * n)) == 1)
            if i < n:
                require(
                    x - walls[i] >= Rat(1, 20 * n)
                    and walls[i] - roots[i + 1] >= Rat(1, 20 * n)
                )
        tables[n] = (ts, roots, walls)
    cases = 0

    # Adaptive, highly uneven partitions. Check that every long interval
    # contains a full activation and that its two endpoint bounds follow
    # from the explicit subgradient conditions for the scalar cost.
    def root(b, n, table):
        _, _, walls = table
        lo, hi = 0, n
        while lo < hi:
            i = (lo + hi) // 2
            if b * (1 - Rat(i + 1, 100 * n)) >= 1 / (2 * walls[i]):
                lo = i + 1
            else:
                hi = i
        i = lo
        x = 1 / (2 * b * (1 - Rat(i, 100 * n)))
        if i < n:
            x = max(x, walls[i])
        if i:
            x = min(x, walls[i - 1])
        return x

    for _ in range(150):
        cuts = sorted(
            {0, 1000000}
            | {rng.randrange(1, 1000000) for _ in range(rng.randrange(1, 34))}
        )
        for l, r in zip(cuts, cuts[1:]):
            x, y = 1 + Rat(l, 1000000), 1 + Rat(r, 1000000)
            if y - x < Rat(4, 512):
                continue
            n = 1
            while n * (y - x) < 2:
                n *= 2
            require(2 <= n * (y - x) < 4)
            i = math.ceil((x - 1) * n)
            ts, roots, walls = tables[n]
            require(x <= ts[i] and ts[i + 1] <= y)
            u0 = root(x, n, tables[n])
            u1 = root(y, n, tables[n])
            require(u0 >= roots[i] and u1 <= roots[i + 1] and u0 > walls[i] > u1)
            cases += 1
    print("staggered walls, scalar dyadic grids through 512, crossing intervals", cases)


def gram_and_tilt():
    """Check the tilted precision and fourth moment in two different bases."""
    r = Rat
    Pc = (r(3, 5), r(1, 7), r(1, 7), r(6, 5))
    P = add(Pc, (r(1, 3000), r(1, 5000), r(1, 5000), -r(1, 3000)))
    L = mm(inv(Pc), P)
    m = mv(inv(Pc), (r(1, 6000), -r(1, 4000)))
    C = mm(L, tp(L))
    D = mm(tp(L), L)
    A = sub(mul(4, inv(C)), mul(3, I))
    H = sub(mul(4, I), mul(3, D))
    U = inv(H)
    nu = mul(3, mv(U, mv(tp(L), m)))
    require(C != D and H == mm(mm(tp(L), A), L), "Gram order")
    require(mm(mm(L, U), tp(L)) == inv(A), "covariance congruence")
    mu = mv(inv(A), mul(4, mv(inv(C), m)))
    require(add(m, mv(L, nu)) == mu, "tilted mean")
    require(det(A) * det(C) ** 4 == det(H) * det(C) ** 3, "density determinant")
    # Compute E[S^4] by integrating noncentral normal monomials, first
    # in candidate coordinates, then in proposal coordinates.
    a, B = (r(2, 5), -r(1, 3)), (r(2, 9), r(1, 8), r(1, 8), -r(1, 3))
    h, B = mv(inv(P), a), mm(inv(P), B)
    B = mul(r(1, 2), add(B, tp(B)))

    def fourth(mean, cov, R, z):
        # score of R X+z under X ~ N(mean,cov)
        @lru_cache(None)
        def moment(i, j):
            if i == j == 0:
                return 1
            if i:
                ans = mean[0] * moment(i - 1, j)
                if i >= 2:
                    ans += (i - 1) * cov[0] * moment(i - 2, j)
                if j:
                    ans += j * cov[1] * moment(i - 1, j - 1)
                return ans
            return mean[1] * moment(0, j - 1) + (
                (j - 1) * cov[3] * moment(0, j - 2) if j >= 2 else 0
            )

        Q = mm(mm(tp(R), B), R)
        lin = mv(tp(R), add(h, mul(2, mv(B, z))))
        terms = {
            (0, 0): dot(h, z) + dot(z, mv(B, z)) - tr(B),
            (1, 0): lin[0],
            (0, 1): lin[1],
            (2, 0): Q[0],
            (1, 1): Q[1] + Q[2],
            (0, 2): Q[3],
        }
        poly = {(0, 0): 1}
        for _ in range(4):
            prod = {}
            for (i, j), v in poly.items():
                for (k, l), u in terms.items():
                    power = (i + k, j + l)
                    prod[power] = prod.get(power, 0) + v * u
            poly = prod
        return sum(coef * moment(i, j) for (i, j), coef in poly.items())

    f1 = fourth(nu, U, I, (0, 0))
    f2 = fourth(mu, inv(A), inv(L), mul(-1, mv(inv(L), m)))
    wrong = fourth(nu, inv(sub(mul(4, I), mul(3, C))), I, (0, 0))
    require(0 < f1 == f2 < 20**4 and f1 != wrong, "fourth tilt")
    print("exact tilted score fourth moment agrees in both bases, reversed Gram fails")


def geometric_checks(rng):
    # Rotated floor tests include a feasible approximate point, an
    # unrestricted comparator and a deliberately transposed Gram matrix.
    near = wrong = 0
    for _ in range(640):
        ans = floor_instance([rng.random() for _ in range(9)])
        near += ans[4]
        wrong += int(ans[0] > 1e-7)
    require(near > 0 and wrong > 0, "inactive floor tests")
    print(
        "floating floor tests 640, gap at most .01 =",
        near,
        "reversed Gram sign violations =",
        wrong,
    )
    # Exact verification of staggered allocation and both tail exponents
    # at a compressed scale. The dimension is never allocated.
    d = 2**128
    alpha = Rat(1, 2**20)
    top = int(alpha * 2**32)
    used = d // 2 + 1
    for j in range(top.bit_length()):
        n = 2**j
        m = math.isqrt(2**224 * n) // 40
        used += m + n
        require(80**2 * m * m >= 2**224 * n and (4096 * n) ** 4 <= m, "allocation")
        require((32 * 40 * n) ** 4 < m, "margin")
        h = Rat(m, 80 * n)
        for exponent in [h * h / (384 * m), h * h / (2 * (200 * n) ** 2)]:
            require(exponent**2 >= 36 * m, "transverse or axial tail")
    require(used < d, "dimension")
    # Highly uneven partitions with reversing endpoint errors in the
    # parabolic mean. Check the signed accounting without a per-edge tax.
    m = d // 2
    k = 2**32  # surrogate within the proved bracket, not a fitted root
    H = 4 / top
    reversals = 0
    for _ in range(40):
        cuts = [Rat(1), Rat(2)]
        for _ in range(16):
            p = 1 + Rat(rng.randint(1, 2**32 - 1), 2**32)
            cuts.extend((p, p + Rat(1, 2**82), p + Rat(1, 2**81)))
        cuts.sort()
        positions = [
            m / (2 * k) * (1 / b - 1) + (-1) ** i * 80 * k for i, b in enumerate(cuts)
        ]
        bill = 0
        for i, (x, y) in enumerate(zip(cuts, cuts[1:])):
            q = positions[i] - positions[i + 1]
            reversals += int(q < 0)
            if y - x < H:
                charge = (abs(q) / 2) ** (2 / 3)
            else:
                n = 2 ** math.ceil(math.log2(2 / (y - x)))
                require(n <= top and n < 4 / (y - x))
                mn = math.isqrt(2**224 * n) // 40
                charge = (mn / (48000 * n * n)) ** (2 / 3)
            require(charge >= 2**-19 * m ** (-1 / 6) * q, "edge")
            bill += charge
        require(bill >= 2**-19 * m ** (-1 / 6) * (positions[0] - positions[-1]))
    require(reversals > 0, "signed partition")
    print("exact compressed allocation and tail arithmetic at d=2^128")
    print("floating signed partition checks 40, reversing edges =", reversals)


def stationary_checks(rng):
    # Orthogonal frame in standard coordinates, with two free coordinates.
    # The simulator removes suffix constraints AND suppresses future scores.
    def project_ball_slabs(y, start, stop, t, sig):
        def clipped(lam):
            return tuple(
                0.0 if j < start else max(-t, min(t, x / lam)) if j < stop else x / lam
                for j, x in enumerate(y)
            )

        if norm(clipped(sig)) <= 1:
            return clipped(sig)
        lo, hi = sig, sig + norm(y)
        for _ in range(66):
            v = (lo + hi) / 2
            if norm(clipped(v)) > 1:
                lo = v
            else:
                hi = v
        return clipped(hi)

    def slack_simplex(values, sig):
        pos = [max(0.0, x / sig) for x in values]
        if sum(pos) <= 1:
            return pos
        ordered = sorted(values, reverse=True)
        # Subtract the largest entry first to resolve nearly tied scores.
        base = ordered[0]
        shifted = [(x - base) / sig for x in values]
        running = 0.0
        for k, val in enumerate(sorted(shifted, reverse=True), 1):
            running += val
            if val > (running - 1) / k:
                threshold = (running - 1) / k
        return [max(0.0, x - threshold) for x in shifted]

    tests = 0
    for t in (0.04, 0.21, 0.51, 0.8, 0.95):
        b = (1 - t) / (1 + t)
        c = (1 + t) / 2
        N = 4
        weights = [b**i for i in range(N)]
        aa = [0.5 * math.sqrt(t) * w for w in weights]
        sig = weights[-1] * aa[-1] * t * (1 - t) / 64

        def oracle(y, limit=None, *, N=N, weights=weights, t=t, sig=sig, aa=aa, c=c):
            values, grads = [], []
            for j in range(N if limit is None else limit + 1):
                w = weights[j]
                v = project_ball_slabs(y, j, N if limit is None else limit, t, sig)
                values.extend(
                    (
                        w * (aa[j] - y[j]),
                        w * (dot(v, y) - sig * dot(v, v) / 2 - c * aa[j]),
                    )
                )
                grads.extend(
                    (tuple(-w if k == j else 0.0 for k in range(N + 2)), mul(w, v))
                )
            prob = slack_simplex(values, sig)
            value = dot(prob, values) - sig * dot(prob, prob) / 2
            grad = tuple(dot(prob, x) for x in zip(*grads))
            return value, grad

        close(oracle(tuple(aa) + (0.0, 0.0))[0], 0.0, 1e-13)
        for i in range(N):
            for amp in (0.0, 1e-13, 0.003, 0.17, 0.49):
                prefix = [rng.uniform(-0.21, 0.21) for j in range(i)]
                suffix = [amp * rng.uniform(-t / 2, t / 2) for j in range(i, N)]
                y = tuple(prefix + suffix + [amp, 0.1 * amp])
                require(norm(y) < 1 and max(map(abs, suffix)) <= t * norm(y[i:]))
                real, g = oracle(y)
                vis, h = oracle(y, i)
                close(vis, real, 2e-11)
                require(
                    norm(sub(g, h)) < 1e-9 and norm(g) <= 1 + 1e-10, "full gradient"
                )
                require(real >= weights[i] * aa[i] * (1 - t) / 2 - sig - 1e-15)
                tests += 1
        # A deliberately aligned suffix is outside the regularity event.
        bad = (0.0, 1.0, 0.0, 0.0, 0.0, 0.0)
        require(abs(oracle(bad)[0] - oracle(bad, 0)[0]) > 1e-6, "hidden-column control")
    # Rational comparison at the crossing, where either affine difference
    # takes its minimum. Includes a slab arbitrarily close to width one.
    for t in (Rat(1, 1000), Rat(7, 19), 1 - Rat(1, 2**80)):
        c = (1 + t) / 2
        b = (1 - t) / (1 + t)
        R = (3 + t) / (2 * (1 + t))
        require(1 - t * R == R - c and R - c >= (1 - t) / 2)
        for s in (b, b * b):
            for score in (s * (s + t * R), s * (R - s * c)):
                require(1 - t * R - score >= t * (1 - t) / 4)
        require(t / (1 - b) == c and t / (4 * (1 - b * b)) == (1 + t) ** 2 / 16)
    print("exact slab margins and comparator, floating joint reply probes =", tests)


def budget_checks():
    # Exponents in d, lambda, inverse error. These are bookkeeping
    # identities only. Rounding groups, guards and adaptive events need proof.
    half, third = Rat(1, 2), Rat(1, 3)

    def rates(dpower, stages):
        width = add(add((2, 2, 2), mul(2, (dpower, 3, 0))), (2, 1, 0))
        depth = add(stages, (2 * third * dpower, 3, 0))
        return width, depth

    require(rates(half, (Rat(1, 4), 2, 0)) == ((5, 9, 2), (Rat(7, 12), 5, 0)))
    require(rates(Rat(3, 4), (0, 1, 0)) == ((Rat(11, 2), 9, 2), (half, 4, 0)))
    require(Rat(2, 3) + Rat(1, 30) == Rat(3, 4) - Rat(1, 20) == Rat(7, 10))
    require(
        Rat(37, 10) + 2 * Rat(52, 10) - 16
        == Rat(67, 10) + 2 * Rat(52, 10) - 19
        == Rat(-19, 10)
    )
    require(Rat(1, 4) + 2 * third * half == Rat(7, 12))
    # The smallest median margin using log 2 > .69, log 15 < 3.
    require(Rat(4096, 2) * Rat(69, 100) - 1000 - Rat(3, 1000) > 30)
    print(
        "exact exponents, interpolation crossover, group variance and entropy margins"
    )
    # Check constants in logs and at representative scales, without building
    # any high-dimensional matrix, direction net or theoretical sample pool.
    settings = [
        (1, 0.0),
        (8, 2.0),
        (127, 14.0),
        (2**22, 1e3),
        (10**16, 1e8),
        (2**128, 100 * 128 * math.log(2.0)),
        (2**160, 1e28),
    ]
    for d, ell in settings:
        lam = 10**6 + math.log(d + 1) + ell
        rho = 1e-4 * math.sqrt(lam)
        r = 1e-8 * min(math.sqrt(lam / (d + lam)), 1 / math.sqrt(lam))
        star = 1 / (10 * math.sqrt(lam))
        j = math.ceil(6 * math.log(2 * d + 2) / math.log(star / r))
        theta = 1e-8 * math.sqrt(rho * r / d) / j
        h = rho / (100 * theta)
        close(
            1 / theta,
            1e14 * j * math.sqrt(d) * max(1, ((d + lam) / lam**2) ** 0.25),
            1e-13,
        )
        require(j >= 1 and j <= 1 + math.log(2 * d + 2) and h >= math.sqrt(d))
        require(
            32 * theta + r * r <= 1e-5 / math.sqrt(d)
            and 100 * r * math.sqrt(d + lam) <= rho
        )
        xi = 2 * math.sqrt(d) * (2 * d + 2) ** -6
        # Use n>=d to bound the last summand, avoiding the exponential baseline.
        charge = (
            40
            * theta
            * d
            * (1200 * j * j / (h * r) + 4 * j * j * xi + 2 * math.sqrt(d) / d**2)
        )
        require(charge < 0.001 < math.log(1.02))
        p = d * (d + 3) // 2
        require(4096 * math.log(2) / 2 - 1000 - math.log(15) / lam > 30 / p)
        require(
            4 * math.sqrt(d) * 2 ** (-math.ceil(10 * math.log(2 * d)) - 4) + 0.002
            < 0.01
        )
        bits = max(64, d, math.ceil(64 + (math.log(d) + ell) / math.log(2)))
        require((d + 1 - 1.25 * bits) * math.log(2) <= -bits / 8)
        require(-4 * d * bits + d * (math.log(128) + ell) < -2 * bits * math.log(2))
    print("floating frame, group and midpoint budgets at", len(settings), "scales")


def envelope_checks():
    # The law for a real interval is flat in the middle with Gaussian
    # outer tails. Differentiate its integral numerically and compare to
    # the expectation of the projection derivative in normalized units.
    for lo, hi, h, R, delta, t in [
        (-0.4, 0.9, 2.0, 0.8, 0.5, 0.2),
        (0.1, 0.6, 3.0, 0.4, 0.6, 0.7),
    ]:

        def logZ(x, hi=hi, lo=lo, h=h, R=R, delta=delta):
            return math.log1p((hi - lo) * gauss(0) / (h * R * (1 - x * delta)))

        step = 1e-5
        measured = (logZ(t + step) - logZ(t - step)) / (2 * step)
        mass = (hi - lo) / (h * R * (1 - t * delta))
        interior = mass / (mass + math.sqrt(2 * math.pi))
        close(measured, delta / (1 - t * delta) * interior, 1e-9)
        # Monotone quantile map from a standard normal to the envelope.
        # The additive displacement lies between the interval endpoints.
        a, b = lo / (h * R * (1 - t * delta)), hi / (h * R * (1 - t * delta))

        def prob(x, a=a, b=b):
            normc = 1 + (b - a) * gauss(0.0)
            if x < a:
                return cdf(x - a) / normc
            if x > b:
                return 1 - cdf(b - x) / normc
            return (0.5 + (x - a) * gauss(0)) / normc

        prev = -math.inf
        for v in (-3.0, -1.2, -0.2, 0.3, 0.8, 2.2, 3.0):
            left, right = v + a - 1.0, v + b + 1.0
            for _ in range(70):
                mid = (left + right) / 2
                if prob(mid) < cdf(v):
                    left = mid
                else:
                    right = mid
            y = (left + right) / 2 - v
            require(a - 1e-10 <= y <= b + 1e-10 and y >= prev - 1e-10)
            prev = y
    # Noncommuting case of the cross-covariance contraction.
    P = (Rat(49, 50), 0, 0, Rat(99, 100))
    Pt = mul(Rat(1, 2), add(I, P))
    H = (3, 1, 1, 2)
    C = mul(Rat(1, 2), mm(inv(P), Pt))
    pair = mm(mm(mm(Pt, H), P), C)
    require(pair == mul(Rat(1, 2), mm(mm(Pt, H), Pt)) and pair == tp(pair))
    bad = mm(mm(Pt, H), P)
    require(tp(bad) != bad, "missing cross-covariance factor")

    # Recover the endpoint of a polynomial by the shifted Legendre kernel
    # using rational polynomial multiplication and exact integration.
    def combine(a, b):
        return [
            (a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0)
            for i in range(max(len(a), len(b)))
        ]

    def product(a, b):
        c = [0] * (len(a) + len(b) - 1)
        for i, x in enumerate(a):
            for j, y in enumerate(b):
                c[i + j] += x * y
        return c

    def integral(p):
        return sum(Rat(x, i + 1) for i, x in enumerate(p))

    polys = [[1], [-1, 2]]
    for i in range(1, 9):
        polys.append(
            list(
                mul(
                    Rat(1, i + 1),
                    combine(
                        mul(2 * i + 1, product([-1, 2], polys[-1])), mul(-i, polys[-2])
                    ),
                )
            )
        )
    kernel = [0]
    for j, p in enumerate(polys):
        require(integral(product(p, p)) == Rat(1, 2 * j + 1))
        kernel = combine(kernel, mul((2 * j + 1) * p[0], p))
    squares = product([2, -9, 4, 3, -5], [2, -9, 4, 3, -5])
    require(
        integral(product(kernel, squares))
        == squares[0]
        <= len(polys) ** 2 * integral(squares)
    )
    print(
        "floating interval envelope and quantiles, exact covariance pairing and Legendre kernel"
    )


def appendix_drift():
    # Independent rational test of the acceleration identity in old
    # coordinates with nonzero proximal residual, including its sign.
    theta = Rat(3, 10)
    B = Rat(5, 4)
    a = B * theta
    s = (Rat(2, 9), Rat(-3, 8))
    g = (Rat(-2, 3), Rat(5, 11))
    p = (Rat(6, 7), Rat(-3, 4))
    h = sub(mul(theta, p), s)
    r = add(s, mul(theta * a, g))
    updated = add(p, mul(a, g))
    require(add(h, r) == mul(theta, updated))
    lhs = -B * dot(g, h) + (dot(updated, updated) - dot(p, p)) / 2
    rhs = (dot(r, r) - dot(s, s)) / (2 * theta**2)
    require(lhs == rhs and dot(r, r) > 0)
    # On a convex broken line, the exact open-cell integral is bracketed
    # by the two one-sided sums, including an internal kink at a grid edge.
    slopes = [Rat(-1), Rat(-1, 7), Rat(1, 2), Rat(1)]
    edges = [Rat(0), Rat(1, 8), Rat(3, 7), Rat(7, 8), Rat(1)]
    exact = sum(q * (b - a) for q, a, b in zip(slopes, edges, edges[1:]))
    cells = 24
    low = high = 0
    for i in range(cells):
        cand = [
            q
            for q, a, b in zip(slopes, edges, edges[1:])
            if max(a, Rat(i, cells)) < min(b, Rat(i + 1, cells))
        ]
        low += min(cand) / cells
        high += max(cand) / cells
    require(low <= exact <= high and high - low <= Rat(2, cells))
    print("exact old-frame drift and piecewise-linear ray integral")


def gaussian_frames():
    rng = random.Random(20261220)
    exact_polynomial()
    gram_and_tilt()
    damped_and_score(rng)
    path_and_moment(rng)
    noisy_damped(rng)
    temperatures_and_prox(rng)
    geometric_checks(rng)
    staggered_tests(rng)
    homogeneous(256)
    homogeneous(4096)
    stationary_checks(rng)
    envelope_checks()
    appendix_drift()
    budget_checks()


# The two suites share row-major matrix operations. Keep the stricter
# default tolerance on the conditional-mean examples.
zero = (0,) * 4


def signal_close(x, y, tol=3e-9):
    close(x, y, tol)


def quadratic(x):
    return outer(x, x)


def top(a):
    return (tr(a) + math.hypot(a[0] - a[3], a[1] + a[2])) * 0.5


def exact_core():
    # Reverse and forward determinant decompositions, with correlated columns.
    points = [
        (Rat(5, 3), Rat(1, 7)),
        (Rat(-1, 6), Rat(3, 4)),
        (Rat(100, 9), Rat(-2, 3)),
        (Rat(-5, 3), Rat(-1, 7)),
        (Rat(-5, 3), Rat(-1, 7)),
        (Rat(5, 8), Rat(-4, 9)),
    ]
    products = []
    for path in (points, list(reversed(points))):
        A = mul(Rat(1), I)
        total = zero
        prod = Rat(1)
        for x in path:
            e = dot(x, mv(inv(A), x))
            prod *= 1 + e
            A1 = add(A, quadratic(x))
            v = mv(inv(A1), x)
            require(dot(x, v) == e / (1 + e))
            require(sub(inv(A), inv(A1)) == mul(1 + e, quadratic(v)))
            total = add(total, quadratic(v))
            A = A1
        require(prod == det(A))
        slack = sub(sub(I, inv(A)), total)
        require(tr(slack) >= 0 and det(slack) >= 0)
        products.append(prod)
    require(products[0] == products[1])
    # Split each point into two scalar blocks. Forward and reverse
    # products use the same columns. The first block alone gives a smaller determinant.
    require(A[0] < det(A) < A[0] * A[3])
    single = add(I, quadratic((1, 1)))
    require((det(single), single[0], single[0] * single[3]) == (3, 2, 4))
    # Matrix martingale inverse identity without commuting endpoints.
    U = (Rat(3), Rat(-1, 2), Rat(-1, 2), Rat(2))
    V = (Rat(1), Rat(2, 3), Rat(2, 3), Rat(5))
    require(mm(U, V) != mm(V, U))
    p = Rat(3, 11)
    M = add(mul(p, U), mul(1 - p, V))
    im = inv(M)
    A = zero
    B = zero
    wrong = zero
    for prob, X in [(p, U), (1 - p, V)]:
        d = sub(inv(X), im)
        A = add(A, mul(prob, mm(d, mm(X, d))))
        B = add(B, mul(prob, d))
        wrong = add(wrong, mul(prob, mm(X, mm(d, d))))
    require(A == B and A != wrong)

    # Exact integration by parts for a shifted Gaussian signal. Conditional
    # scalar innovation Z with untruncated linear weight, residual variance
    # decreases by w^2. Each monomial compared to an independent integral.
    def moment(n):
        return 0 if n % 2 else math.prod(range(1, n, 2))

    def normal(n, mu, var):
        return sum(
            math.comb(n, i) * mu ** (n - i) * var ** (i // 2) * moment(i)
            for i in range(0, n + 1, 2)
        )

    mu, var, w = Rat(-5, 7), Rat(9, 10), Rat(3, 11)
    for j in range(1, 19):
        for zpower in (0, 1):
            val = sum(
                math.comb(j, i)
                * w**i
                * moment(i + zpower)
                * normal(j - i, mu, var - w * w)
                for i in range(j + 1)
            )
            expected = (
                normal(j, mu, var) if not zpower else w * j * normal(j - 1, mu, var)
            )
            require(val == expected)

    # Orthogonal Gaussian score and OU attenuation using the explicit
    # unnormalized probabilists' Hermite polynomial coefficients.

    def hermite(j):
        return [
            (
                j - 2 * k,
                Rat(
                    (-1) ** k * math.factorial(j),
                    (2**k) * math.factorial(k) * math.factorial(j - 2 * k),
                ),
            )
            for k in range(j // 2 + 1)
        ]

    rho = Rat(2, 7)
    x = Rat(-4, 3)
    for j in range(1, 20):
        lhs = sum(c * normal(i, rho * x, 1 - rho * rho) for i, c in hermite(j))
        require(lhs == rho**j * sum(c * x**i for i, c in hermite(j)))
        n = j + 4
        # H_j paired with the ordinary second derivative of X^n
        require(
            n * (n - 1) * sum(c * moment(i + n - 2) for i, c in hermite(j))
            == sum(c * moment(i + n) for i, c in hermite(j + 2))
        )
    print(
        "exact: both determinant orders",
        products[0],
        "noncommuting inverse identity, 36 scalar moments, 19 OU/score tests",
    )


def conditional_means(rng):
    exact_core()
    cap_active = 0
    for _ in range(600):
        # Smooth quadratic with designed positive lower and upper multipliers.
        t = 6 * rng.random()
        c = 1 / 8
        C = 4 + 12 * rng.random()
        P = spectral(t, c, C)
        e = rng.uniform(0.02, 40.0)
        d = rng.uniform(0.1, 0.99)
        L = spectral(t, (1 + e) / c**2, (1 - d) / C**2)
        Z = sub(mul(0.5, add(mm(L, P), mm(P, L))), inv(P))
        expected = spectral(t, e / c, -d / C)
        require(max(map(abs, sub(Z, expected))) < 1e-8)
        require(max(map(abs, sub(mm(P, mm(L, P)), spectral(t, 1 + e, 1 - d)))) < 1e-8)

        def gap(X, L=L):
            return (
                tr(mm(L, mm(X, X))) - 2 - math.log(det(L)) - 2 * math.log(det(X))
            ) / 2

        require((1 / c - 1) * e + (1 - 1 / C) * d <= gap(I) + 1e-7)
        # Projection after transfer uses a Gram square root. Inspect row norm
        # by the quadratic form, without constructing a numerically tiny root.
        Q = spectral(6 * rng.random(), rng.uniform(0.2, 10.0), rng.uniform(0.2, 9.0))
        u = (-math.sin(t), math.cos(t))
        R = mm(inv(P), Q)
        signal_close(dot(u, mv(mm(R, tp(R)), u)), dot(mv(Q, u), mv(Q, u)) / C**2, 1e-8)
        cap_active += 1

    # A posterior walking up only in the same direction cannot be
    # charged a fresh factor of 2 on every such move.
    repeated = [Rat(1)] * 300
    require(1 + sum(x * x for x in repeated) < 2 ** len(repeated))
    # Operator norm of row collection under rapidly changing inverses.
    # All individual norm caps hold, but the adaptive product can grow.
    d = 64
    x = Rat(1, 3)
    require(d * x * x > 1)
    # e_j, j=2..d+1, mixed with e_1 by 2x2 inverse blocks
    # [[1/2,1/3],[1/3,1/2]], other diagonal entries 1/2.
    print("cap/floor active", cap_active, "uncontrolled row operator lower", d * x * x)


def reverse_case(x):
    # Build a nonnegative multiplicative martingale with very rare jumps.
    # Follow one candidate path, test the local square-root bound, and
    # optimize the probability of a path with small reverse leverage.
    alpha = 10 ** (3 * x[0])
    low = 1 - 10 ** (-4 * x[1])
    high = 1 + 10 ** (4 * x[2] - 2)
    p = (1 - low) / (high - low)
    mean = p * high + (1 - p) * low
    signal_close(mean, 1)
    h = 1 - p * math.sqrt(high) - (1 - p) * math.sqrt(low)
    require(h >= -1e-12)
    a = alpha
    y = a
    logp = 0.0
    sq = 0.0
    paid = 0.0
    entered = False
    for z in x[3:13]:
        up = z > 0.5
        prob = p if up else (1 - p)
        logp += math.log(max(1e-300, prob))
        y1 = y * (high if up else low)
        old = math.sqrt(y)
        r = (math.sqrt(y1) - old) ** 2 / (2 * old) if y > 0 else 0
        if not entered and y1 <= 4 * a:
            require((y1 - y) ** 2 <= 64 * a**1.5 * r + 1e-8 * (1 + (y1 - y) ** 2))
        sq += (y1 - y) ** 2
        paid += r
        y = y1
        if y > 4 * a:
            entered = True
    reverse = alpha**2 / (1 + sq)
    if sq <= 1024 * alpha**2:
        require(reverse >= 1 / 1025 - 1e-12)
    # Numerical one-step crossing bound, including huge overshoots.
    require((p if high > 4 else 0) <= 0.250000001)
    bad = int(alpha**2 > 2 and reverse < 0.001)
    require(sq >= 0 and paid >= 0)
    return (1 / (1 + reverse), logp if bad else -1e5, h), bad


def signal_case(x):
    # Tilted scalar chooses one of two full conditional means under a
    # nonquadratic 2D potential.  Exact clipped-normal truncated moments
    # (computed by recursion) vs the Stein formula and its explicit tail.
    angle = 6.28 * x[0]
    u = unit(angle)
    v = unit(6.28 * x[1])
    t = 0.025 + 0.86 * x[2]
    L = 2 + 4 * x[3]
    Q = spectral(6.28 * x[4], 0.08 + 1.3 * x[5], 0.2 + 1.4 * x[6])
    w = mul(0.65 * x[7], unit(6 * x[8]))
    A = (2 * x[9] - 1, 2 * x[10] - 1)
    D = mul(0.55 * x[11], quadratic(unit(6.28 * x[12])))
    require(top(add(D, quadratic(w))) <= 1.0)
    mu = t * dot(A, u)
    nu = 1 - t * t * dot(u, mv(D, u))
    s = t * dot(w, u)
    r = nu - s * s
    require(r > 0)
    # l(x)= x'Qx/2 + (u'x)^4/4.  First moment of child gradient.
    g0 = add(mv(Q, mul(t, A)), mul(mu**3 + 3 * mu * nu, u))
    H = add(Q, mul(3 * (mu * mu + nu), quadratic(u)))
    # Conditional E[g|Z] cubic coefficients
    co = [
        add(mv(Q, mul(t, A)), mul(mu**3 + 3 * mu * r, u)),
        add(mv(Q, mul(t, w)), mul(3 * s * (mu * mu + r), u)),
        mul(3 * mu * s * s, u),
        mul(s**3, u),
    ]
    for b, c in zip(add(co[0], co[2]), g0):
        signal_close(b, c)
    # chi(z)=clip(z/L); E[chi Z], E[chi Z^3].
    tail = 0.5 * math.erfc(L / math.sqrt(2))
    pdf = math.exp(-L * L / 2) / math.sqrt(2 * math.pi)
    i2 = L * pdf + tail
    i3 = (L * L + 2) * pdf
    i4 = L**3 * pdf + 3 * i2
    a1 = (1 - 2 * i2) / L + 2 * pdf
    a3 = (3 - 2 * i4) / L + 2 * i3
    clipped = dot(v, add(mul(a1, co[1]), mul(a3, co[3])))
    linear = dot(v, add(co[1], mul(3, co[3]))) / L
    predicted = t * dot(v, mv(H, w)) / L
    signal_close(linear, predicted, 1e-11)
    exact_tail = dot(
        v, add(mul(-2 * tail / L, co[1]), mul(-2 * L * pdf / L - 6 * tail / L, co[3]))
    )
    signal_close(clipped - linear, exact_tail, 1e-11)
    bad = abs(3 * mu * s * s * dot(u, v))  # omitted covariance restoration in mean
    # Integrate t H(t) over uniform [0,t] with two-point Gauss quadrature
    Hbar = add(
        Q, mul(3 * (1 + t * t * (dot(A, u) ** 2 - dot(u, mv(D, u))) / 2), quadratic(u))
    )
    U = inv(Hbar)
    z = mv(U, v)
    raw = 0.0
    for node in (-1, 1):
        a = t * (0.5 + node / math.sqrt(12))
        Ht = add(
            Q, mul(3 * (1 + a * a * (dot(A, u) ** 2 - dot(u, mv(D, u)))), quadratic(u))
        )
        raw += a * dot(v, mv(Ht, z)) / 2
    signal_close(raw, t / 2, 1e-10)
    wrong = add(
        Q, mul(3 * (1 + t * t * (dot(A, u) ** 2 - dot(u, mv(D, u))) / 3), quadratic(u))
    )
    loss = abs(dot(v, mv(wrong, z)) - 1)
    return (abs(exact_tail), bad, loss), int(bad > 0.01 and loss > 0.001)


def allocation_case(x):
    # At each chosen node the matrix law has two positive children.
    # Check their conditional average and follow a stress path.
    B = spectral(6 * x[0], 0.55 + x[1], 1 + x[2])
    D = I
    load = zero
    wrong = zero
    cost = 0.0
    lost = 0.0
    mixed = 0.0
    it = 3
    for _ in range(6):
        # subtract no more than 90% of current excess in any direction.
        u = unit(6.28 * x[it])
        h = dot(u, mv(inv(sub(B, mul(0.25, I))), u))
        step = 0.9 * x[it + 1] / h
        p = 0.04 + 0.92 * x[it + 2]
        plus = add(B, mul((1 - p) * step, quadratic(u)))
        minus = sub(B, mul(p * step, quadratic(u)))
        U = inv(B)
        b = mul(10 ** (2 * x[it + 3] - 1), unit(6 * x[it + 4]))
        c = mul(-p / (1 - p), b)
        vecs = []
        direct = 0.0
        local = 0.0
        avg = zero
        for prob, child, delta in [(p, plus, b), (1 - p, minus, c)]:
            dU = sub(inv(child), U)
            expect = mm(dU, mm(child, dU))
            avg = add(avg, mul(prob, expect))
            require(top(mul(-1.0, child)) < -0.249999)
            Y = add(D, quadratic(delta))
            v = mv(inv(Y), delta)
            local += prob * dot(delta, v)
            direct += prob * dot(delta, mv(B, mv(U, v)))
            vecs.append((delta, v, Y))
        require(
            max(
                map(
                    abs,
                    sub(avg, sub(add(mul(p, inv(plus)), mul(1 - p, inv(minus))), U)),
                )
            )
            < 1e-7
        )
        signal_close(local, direct)
        # Iid peer correction, including draws in which both children coincide.
        payoff = p * (1 - p) * dot(sub(b, c), mv(B, mv(U, sub(vecs[0][1], vecs[1][1]))))
        signal_close(payoff, local, 1e-7)
        # Wrong choice uses next inverse after the fact.
        broken = (
            p
            * (1 - p)
            * dot(
                sub(b, c),
                mv(B, sub(mv(inv(plus), vecs[0][1]), mv(inv(minus), vecs[1][1]))),
            )
        )
        lost += abs(broken - local)
        child = 0 if x[it + 5] < 0.5 else 1
        delta, v, D = vecs[child]
        B = plus if child == 0 else minus
        load = add(load, quadratic(mv(U, v)))
        wrong = add(wrong, quadratic(v))
        cost += dot(delta, v)
        mixed += abs(det(U) * dot(v, delta))
        it += 6
    require(top(wrong) <= 1 + 1e-8 and cost <= math.log(det(D)) + 1e-8)
    return (top(load), lost, mixed), int(lost > 0.015)


def family_case(x):
    # Polynomial at the end of an adaptive two-stage Gaussian allocation.
    # Covariance of the second shift and the test direction depend on the
    # actual first scalar. Integrate remaining coordinates analytically.
    u = unit(6 * x[0])
    a = mul(0.6 * x[1], unit(6 * x[2]))
    bp = mul(0.65 * x[3], unit(6 * x[4]))
    bm = mul(0.65 * x[5], unit(6 * x[6]))
    testp, testm = unit(6 * x[7]), unit(6 * x[8])
    r = 0.05 + 0.9 * x[9]
    beta = 0.2 + 20 * x[10]
    # H=I+5 beta (u'W)^4 uu'.  Terminal projection depends on both signs.
    # Conditional means of the powers of |Z| through 4.
    moment = (1, math.sqrt(2 / math.pi), 1, 2 * math.sqrt(2 / math.pi), 3)
    coef = [0.0] * 5
    signed = 1.0
    delta = 1.0
    for first, b, test in [(1, bp, testp), (-1, bm, testm)]:
        A = first * dot(u, a)
        for second in (1, -1):
            B = second * dot(u, b)
            v = test if second > 0 else unit(6 * (x[11] if first > 0 else x[12]))
            s = A * A + B * B
            m2 = A * A + B * B + 2 * A * B * moment[1] ** 2
            m4 = sum(
                math.comb(4, i) * A**i * B ** (4 - i) * moment[i] * moment[4 - i]
                for i in range(5)
            )
            q = 5 * beta * dot(u, v) ** 2
            coef[0] += (1 + 3 * q) / 4
            coef[2] += q * (6 * m2 - 6 * s) / 4
            coef[4] += q * (m4 - 6 * s * m2 + 3 * s * s) / 4
            delta += (
                q
                * (
                    r**4 * m4
                    + 6 * r * r * (1 - r * r * s) * m2
                    + 3 * (1 - r * r * s) ** 2
                )
                / 4
            )
            signed += q * (r**4 * m4 + 6 * r * r * m2 + 3) / 4
    value = coef[0] + r * r * coef[2] + r**4 * coef[4]
    signal_close(value, delta)
    avg = coef[0] + r * r * coef[2] / 2 + r**4 * coef[4] / 3
    require(avg >= coef[0] / (32 * 4**4) and value >= 1 - 1e-8)
    return (coef[0] / avg, abs(coef[4]) * r**4, abs(value - signed)), int(
        value < 0.8 * coef[0]
    )


def stress_paths(trials, rng):
    families = [reverse_case, signal_case, allocation_case, family_case]
    sizes = [13, 13, 39, 13]
    archive = [[(-math.inf, None) for _ in range(3)] for _ in families]
    controls = [0] * len(families)
    n = local = records = 0
    while n < trials:
        j = n % len(families)
        target = (n // len(families)) % 3
        inc = archive[j][target][1]
        if inc is None or rng.random() < 0.22:
            pt = [rng.random() for _ in range(sizes[j])]
        else:
            pt = inc[:]
            local += 1
            step = 10 ** rng.uniform(-4.8, -0.15)
            for _ in range(rng.randint(1, 7)):
                i = rng.randrange(len(pt))
                pt[i] = max(0.0, min(1.0, pt[i] + rng.gauss(0, step)))
        values, killed = families[j](pt)
        for i, s in enumerate(values):
            require(math.isfinite(s), s)
            if s > archive[j][i][0]:
                archive[j][i] = (s, pt[:])
                records += 1
        controls[j] += killed
        n += 1
    require(all(controls), controls)
    print(f"search trials={n} refinements={local} records={records}")
    for j, f in enumerate(families):
        for i, (s, pt) in enumerate(archive[j]):
            require(f(pt)[0][i] == s, "replay", j, i)
        print(
            f.__name__,
            "maxima",
            *(format(t[0], ".9g") for t in archive[j]),
            "controls",
            controls[j],
        )
    require(
        archive[1][1][0] > 0.01 and archive[1][2][0] > 0.01 and archive[2][1][0] > 0.01
    )
    print("replayed", sum(len(row) for row in archive), "incumbents")


def elementary_checks():
    # A binary tree compressed by the first tails time. At step i, X_i
    # equals I if the first i flips were heads and zero otherwise.
    # The maximizing event is the all-heads leaf, with W=diag(1,0).
    # On this ray Z_i is diagonal, so use scalar spectral thresholds.
    for levels in range(1, 5):
        H = 2
        T = 8 * H * (levels + 1) ** 2 + 1
        prob = Rat(1, 2**T)
        before = paid = telescoped = 0
        discarded = [0] * levels
        for i in range(1, T + 1):
            alive = Rat(1, 2**i)
            Z = prob / alive
            for r in range(1, levels + 1):
                if Z > Rat(1, 2**r) and not discarded[r - 1]:
                    discarded[r - 1] = alive
            trace_A = (levels + 1) * (
                Rat(2, 2**levels)
                + sum(Rat(1, 2**r) for r, v in enumerate(discarded) if v)
            )
            require(trace_A >= before and trace_A - Rat(levels + 1, 2**levels) >= Z)
            tail = 2 - Rat(1, 2 ** (T - i))
            require(tail <= H)
            paid += alive * trace_A
            telescoped += alive * (trace_A - before) * tail
            before = trace_A
        require(paid == telescoped and prob * T <= paid)
        require(all(x <= 2 ** (i + 1) * prob for i, x in enumerate(discarded)))
        require(paid <= H * (levels + 1) * (Rat(2, 2**levels) + 4 * levels * prob))
        require(prob <= Rat(2, 2**levels))
    # He_s by recurrence, multiplied out before integration. The pairing
    # bound for its eighth moment counts all (8s-1)!! matchings.
    prev, cur = [0], [1]
    for s in range(25):
        poly = [1]
        for _ in range(8):
            nxt = [0] * (len(poly) + len(cur) - 1)
            for i, a in enumerate(poly):
                for j, b in enumerate(cur):
                    nxt[i + j] += a * b
            poly = nxt
        eighth = sum(
            c * math.prod(range(1, i, 2)) for i, c in enumerate(poly) if i % 2 == 0
        )
        require(0 < eighth <= math.prod(range(1, 8 * s, 2)), s)
        prev, cur = cur, [x - s * y for x, y in zip([0] + cur, prev + [0, 0])]
    print(
        "exact Schur comparison, 4 diagonal projection trees, 25 Hermite eighth moments"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trials",
        type=int,
        default=12000,
        help="number of stress trials, at least 2000",
    )
    args = parser.parse_args()
    if args.trials < 2000:
        parser.error("use at least 2000 trials")
    print("Gaussian frames, displacement and oracle bounds | seed 20261220")
    gaussian_frames()
    print("Conditional means, matrix allocation and Gaussian scores | seed 20261220")
    rng = random.Random(20261220)
    conditional_means(rng)
    elementary_checks()
    stress_paths(args.trials, rng)
    print("PASS | both suites, finite identities and numerical stress tests")


if __name__ == "__main__":
    main()
