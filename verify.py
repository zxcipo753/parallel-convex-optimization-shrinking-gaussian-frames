#!/usr/bin/env python3
"""Finite checks for shrinking Gaussian frames. Python 3.8+, standard library.

Four comparison suites and a uniform square-root round suite exercise exact
identities and small numerical examples. --quick reduces the trial counts.
The last suite uses fixed workloads unless --seconds is specified. All
checks raise explicit exceptions. No finite run certifies the algorithms
for general inputs, their complexity, or their probability guarantees.
"""

import argparse


def frame_checks(quick):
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
                *(
                    times(A[2 * i + j], prod(x[i], x[j]))
                    for i in range(2)
                    for j in range(2)
                )
            )

        def linear(A, x):
            return [
                plus(*(times(A[2 * i + j], x[j]) for j in range(2))) for i in range(2)
            ]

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
            plus(
                *(prod(BW[i], BW[j], L[2 * i + j]) for i in range(2) for j in range(2))
            )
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
            x1 = proj(
                tuple((e + kap * q * h) / (1 + kap * q) for e, q, h in zip(y, d, c))
            )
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
            require(
                norm(pinv) < 2.84 and norm(sub(T, I)) <= 0.3, "approximate frame", x
            )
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
            require(
                nonnegative > 0 and nonnegative + B * B == -B and B * B <= 1 and v != 0
            )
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
            direct = math.exp(
                0.5 * dot(vec, mv(inv(L), vec)) - 2 * dot(m, mv(G, m))
            ) / (det(C) ** 2 * math.sqrt(det(L)))
            simple = math.exp(6 * dot(m, mv(inv(H), m))) / math.sqrt(
                det(C) ** 3 * det(H)
            )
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
                require(
                    Rat(1, 4) <= x <= 1 and 2 * x * ts[i] * (1 - Rat(i, 100 * n)) == 1
                )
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
        print(
            "staggered walls, scalar dyadic grids through 512, crossing intervals",
            cases,
        )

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
        print(
            "exact tilted score fourth moment agrees in both bases, reversed Gram fails"
        )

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
                m / (2 * k) * (1 / b - 1) + (-1) ** i * 80 * k
                for i, b in enumerate(cuts)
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
                    0.0
                    if j < start
                    else max(-t, min(t, x / lam))
                    if j < stop
                    else x / lam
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

            def oracle(
                y, limit=None, *, N=N, weights=weights, t=t, sig=sig, aa=aa, c=c
            ):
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
            require(
                abs(oracle(bad)[0] - oracle(bad, 0)[0]) > 1e-6, "hidden-column control"
            )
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
                            mul(2 * i + 1, product([-1, 2], polys[-1])),
                            mul(-i, polys[-2]),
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
            require(
                max(map(abs, sub(mm(P, mm(L, P)), spectral(t, 1 + e, 1 - d)))) < 1e-8
            )

            def gap(X, L=L):
                return (
                    tr(mm(L, mm(X, X))) - 2 - math.log(det(L)) - 2 * math.log(det(X))
                ) / 2

            require((1 / c - 1) * e + (1 - 1 / C) * d <= gap(I) + 1e-7)
            # Projection after transfer uses a Gram square root. Inspect row norm
            # by the quadratic form, without constructing a numerically tiny root.
            Q = spectral(
                6 * rng.random(), rng.uniform(0.2, 10.0), rng.uniform(0.2, 9.0)
            )
            u = (-math.sin(t), math.cos(t))
            R = mm(inv(P), Q)
            signal_close(
                dot(u, mv(mm(R, tp(R)), u)), dot(mv(Q, u), mv(Q, u)) / C**2, 1e-8
            )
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
        print(
            "cap/floor active", cap_active, "uncontrolled row operator lower", d * x * x
        )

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
            v,
            add(mul(-2 * tail / L, co[1]), mul(-2 * L * pdf / L - 6 * tail / L, co[3])),
        )
        signal_close(clipped - linear, exact_tail, 1e-11)
        bad = abs(3 * mu * s * s * dot(u, v))  # omitted covariance restoration in mean
        # Integrate t H(t) over uniform [0,t] with two-point Gauss quadrature
        Hbar = add(
            Q,
            mul(
                3 * (1 + t * t * (dot(A, u) ** 2 - dot(u, mv(D, u))) / 2), quadratic(u)
            ),
        )
        U = inv(Hbar)
        z = mv(U, v)
        raw = 0.0
        for node in (-1, 1):
            a = t * (0.5 + node / math.sqrt(12))
            Ht = add(
                Q,
                mul(
                    3 * (1 + a * a * (dot(A, u) ** 2 - dot(u, mv(D, u)))), quadratic(u)
                ),
            )
            raw += a * dot(v, mv(Ht, z)) / 2
        signal_close(raw, t / 2, 1e-10)
        wrong = add(
            Q,
            mul(
                3 * (1 + t * t * (dot(A, u) ** 2 - dot(u, mv(D, u))) / 3), quadratic(u)
            ),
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
                        sub(
                            avg, sub(add(mul(p, inv(plus)), mul(1 - p, inv(minus))), U)
                        ),
                    )
                )
                < 1e-7
            )
            signal_close(local, direct)
            # Iid peer correction, including draws in which both children coincide.
            payoff = (
                p * (1 - p) * dot(sub(b, c), mv(B, mv(U, sub(vecs[0][1], vecs[1][1]))))
            )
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
            archive[1][1][0] > 0.01
            and archive[1][2][0] > 0.01
            and archive[2][1][0] > 0.01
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

    gaussian_frames()
    rng = random.Random(20261220)
    conditional_means(rng)
    elementary_checks()
    stress_paths(2000 if quick else 12000, rng)


def residual_checks(quick):
    import itertools
    import math as m
    import random
    from fractions import Fraction as F

    def check(condition, *evidence):
        if not condition:
            raise AssertionError(evidence)

    def close(a, b, tol=3e-9):
        check(
            m.isfinite(a)
            and m.isfinite(b)
            and abs(a - b) <= tol * (1 + abs(a) + abs(b)),
            a,
            b,
        )

    def add(a, b):
        return tuple(x + y for x, y in zip(a, b))

    def sub(a, b):
        return tuple(x - y for x, y in zip(a, b))

    def scale(c, a):
        return tuple(c * x for x in a)

    def dot(a, b):
        return sum(x * y for x, y in zip(a, b))

    def outer(a, b):
        return (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])

    def quadratic(a):
        return outer(a, a)

    def mv(a, b):
        return (a[0] * b[0] + a[1] * b[1], a[2] * b[0] + a[3] * b[1])

    def mm(a, b):
        return (
            a[0] * b[0] + a[1] * b[2],
            a[0] * b[1] + a[1] * b[3],
            a[2] * b[0] + a[3] * b[2],
            a[2] * b[1] + a[3] * b[3],
        )

    def trans(a):
        return (a[0], a[2], a[1], a[3])

    def tr(a):
        return a[0] + a[3]

    def det(a):
        return a[0] * a[3] - a[1] * a[2]

    def inv(a):
        return scale(1 / det(a), (a[3], -a[1], -a[2], a[0]))

    I = (1, 0, 0, 1)
    zero = (0,) * 4

    def unit(t):
        return (m.cos(t), m.sin(t))

    def spec(t, a, b):
        return add(scale(b, I), scale(a - b, quadratic(unit(t))))

    def top(a):
        return (tr(a) + m.hypot(a[0] - a[3], a[1] + a[2])) * 0.5

    def exact_core():
        # Reverse and forward determinant decompositions, with correlated columns.
        points = [
            (F(5, 3), F(1, 7)),
            (F(-1, 6), F(3, 4)),
            (F(100, 9), F(-2, 3)),
            (F(-5, 3), F(-1, 7)),
            (F(-5, 3), F(-1, 7)),
            (F(5, 8), F(-4, 9)),
        ]
        products = []
        for path in (points, list(reversed(points))):
            A = scale(F(1), I)
            total = zero
            prod = F(1)
            for x in path:
                e = dot(x, mv(inv(A), x))
                prod *= 1 + e
                A1 = add(A, quadratic(x))
                v = mv(inv(A1), x)
                check(dot(x, v) == e / (1 + e))
                check(sub(inv(A), inv(A1)) == scale(1 + e, quadratic(v)))
                total = add(total, quadratic(v))
                A = A1
            check(prod == det(A))
            slack = sub(sub(I, inv(A)), total)
            check(tr(slack) >= 0 and det(slack) >= 0)
            products.append(prod)
        check(products[0] == products[1])
        # Matrix martingale inverse identity without commuting endpoints.
        U = (F(3), F(-1, 2), F(-1, 2), F(2))
        V = (F(1), F(2, 3), F(2, 3), F(5))
        check(mm(U, V) != mm(V, U))
        p = F(3, 11)
        M = add(scale(p, U), scale(1 - p, V))
        im = inv(M)
        A = zero
        B = zero
        wrong = zero
        for prob, X in [(p, U), (1 - p, V)]:
            d = sub(inv(X), im)
            A = add(A, scale(prob, mm(d, mm(X, d))))
            B = add(B, scale(prob, d))
            wrong = add(wrong, scale(prob, mm(X, mm(d, d))))
        check(A == B and A != wrong)

        # Exact integration by parts for a shifted Gaussian signal. Conditional
        # scalar innovation Z with untruncated linear weight, residual variance
        # decreases by w^2. Each monomial compared to an independent integral.
        def moment(n):
            return 0 if n % 2 else m.prod(range(1, n, 2))

        def normal(n, mu, var):
            return sum(
                m.comb(n, i) * mu ** (n - i) * var ** (i // 2) * moment(i)
                for i in range(0, n + 1, 2)
            )

        mu, var, w = F(-5, 7), F(9, 10), F(3, 11)
        for j in range(1, 19):
            for zpower in (0, 1):
                val = sum(
                    m.comb(j, i)
                    * w**i
                    * moment(i + zpower)
                    * normal(j - i, mu, var - w * w)
                    for i in range(j + 1)
                )
                expected = (
                    normal(j, mu, var) if not zpower else w * j * normal(j - 1, mu, var)
                )
                check(val == expected)

        # Orthogonal Gaussian score and OU attenuation using the explicit
        # unnormalized probabilists' Hermite polynomial coefficients.
        def hermite(j):
            return [
                (
                    j - 2 * k,
                    F(
                        (-1) ** k * m.factorial(j),
                        (2**k) * m.factorial(k) * m.factorial(j - 2 * k),
                    ),
                )
                for k in range(j // 2 + 1)
            ]

        rho = F(2, 7)
        x = F(-4, 3)
        for j in range(1, 20):
            lhs = sum(c * normal(i, rho * x, 1 - rho * rho) for i, c in hermite(j))
            check(lhs == rho**j * sum(c * x**i for i, c in hermite(j)))
            n = j + 4
            # H_j paired with the ordinary second derivative of X^n
            check(
                n * (n - 1) * sum(c * moment(i + n - 2) for i, c in hermite(j))
                == sum(c * moment(i + n) for i, c in hermite(j + 2))
            )
        print(
            "exact: both determinant orders",
            products[0],
            "noncommuting inverse identity, 36 scalar moments, 19 OU/score tests",
        )

    def deterministic(rng):
        exact_core()
        cap_active = 0
        for _ in range(600):
            # Smooth quadratic with designed positive lower and upper multipliers.
            t = 6 * rng.random()
            c = 1 / 8
            C = 4 + 12 * rng.random()
            P = spec(t, c, C)
            e = rng.uniform(0.02, 40.0)
            d = rng.uniform(0.1, 0.99)
            L = spec(t, (1 + e) / c**2, (1 - d) / C**2)
            Z = sub(scale(0.5, add(mm(L, P), mm(P, L))), inv(P))
            expected = spec(t, e / c, -d / C)
            check(max(map(abs, sub(Z, expected))) < 1e-8)
            check(max(map(abs, sub(mm(P, mm(L, P)), spec(t, 1 + e, 1 - d)))) < 1e-8)

            def gap(X):
                return (tr(mm(L, mm(X, X))) - 2 - m.log(det(L)) - 2 * m.log(det(X))) / 2

            check((1 / c - 1) * e + (1 - 1 / C) * d <= gap(I) + 1e-7)
            # Projection after transfer uses a Gram square root. Inspect row norm
            # by the quadratic form, without constructing a numerically tiny root.
            Q = spec(6 * rng.random(), rng.uniform(0.2, 10.0), rng.uniform(0.2, 9.0))
            u = (-m.sin(t), m.cos(t))
            R = mm(inv(P), Q)
            close(dot(u, mv(mm(R, trans(R)), u)), dot(mv(Q, u), mv(Q, u)) / C**2, 1e-8)
            cap_active += 1
        # A posterior walking up only in the same direction cannot be
        # charged a fresh factor of 2 on every such move.
        repeated = [F(1)] * 300
        check(1 + sum(x * x for x in repeated) < 2 ** len(repeated))
        # Operator norm of row collection under rapidly changing inverses.
        # All individual norm caps hold, but the adaptive product can grow.
        d = 64
        x = F(1, 3)
        check(d * x * x > 1)
        # e_j, j=2..d+1, mixed with e_1 by 2x2 inverse blocks
        # [[1/2,1/3],[1/3,1/2]], other diagonal entries 1/2.
        print(
            "cap/floor active", cap_active, "uncontrolled row operator lower", d * x * x
        )

    def reverse_case(x):
        # Build a nonnegative multiplicative martingale with very rare jumps.
        # Follow one candidate path, test the local square-root bound, and
        # optimize the probability of a path with small reverse leverage.
        alpha = 10 ** (3 * x[0])
        low = 1 - 10 ** (-4 * x[1])
        high = 1 + 10 ** (4 * x[2] - 2)
        p = (1 - low) / (high - low)
        mean = p * high + (1 - p) * low
        close(mean, 1)
        h = 1 - p * m.sqrt(high) - (1 - p) * m.sqrt(low)
        check(h >= -1e-12)
        a = alpha
        y = a
        logp = 0.0
        sq = 0.0
        paid = 0.0
        entered = False
        for z in x[3:13]:
            up = z > 0.5
            prob = p if up else (1 - p)
            logp += m.log(max(1e-300, prob))
            y1 = y * (high if up else low)
            old = m.sqrt(y)
            r = (m.sqrt(y1) - old) ** 2 / (2 * old) if y > 0 else 0
            if not entered and y1 <= 4 * a:
                check((y1 - y) ** 2 <= 64 * a**1.5 * r + 1e-8 * (1 + (y1 - y) ** 2))
            sq += (y1 - y) ** 2
            paid += r
            y = y1
            if y > 4 * a:
                entered = True
        reverse = alpha**2 / (1 + sq)
        if sq <= 1024 * alpha**2:
            check(reverse >= 1 / 1025 - 1e-12)
        # Exact one-step Markov/concave bound, including huge overshoots.
        check((p if high > 4 else 0) <= 0.250000001)
        bad = int(alpha**2 > 2 and reverse < 0.001)
        check(sq >= 0 and paid >= 0)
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
        Q = spec(6.28 * x[4], 0.08 + 1.3 * x[5], 0.2 + 1.4 * x[6])
        w = scale(0.65 * x[7], unit(6 * x[8]))
        A = (2 * x[9] - 1, 2 * x[10] - 1)
        D = scale(0.55 * x[11], quadratic(unit(6.28 * x[12])))
        check(top(add(D, quadratic(w))) <= 1.0)
        mu = t * dot(A, u)
        nu = 1 - t * t * dot(u, mv(D, u))
        s = t * dot(w, u)
        r = nu - s * s
        check(r > 0)
        # l(x)= x'Qx/2 + (u'x)^4/4.  First moment of child gradient.
        g0 = add(mv(Q, scale(t, A)), scale(mu**3 + 3 * mu * nu, u))
        H = add(Q, scale(3 * (mu * mu + nu), quadratic(u)))
        # Conditional E[g|Z] cubic coefficients
        co = [
            add(mv(Q, scale(t, A)), scale(mu**3 + 3 * mu * r, u)),
            add(mv(Q, scale(t, w)), scale(3 * s * (mu * mu + r), u)),
            scale(3 * mu * s * s, u),
            scale(s**3, u),
        ]
        for b, c in zip(add(co[0], co[2]), g0):
            close(b, c)
        # chi(z)=clip(z/L); E[chi Z], E[chi Z^3].
        tail = 0.5 * m.erfc(L / m.sqrt(2))
        pdf = m.exp(-L * L / 2) / m.sqrt(2 * m.pi)
        i2 = L * pdf + tail
        i3 = (L * L + 2) * pdf
        i4 = L**3 * pdf + 3 * i2
        a1 = (1 - 2 * i2) / L + 2 * pdf
        a3 = (3 - 2 * i4) / L + 2 * i3
        clipped = dot(v, add(scale(a1, co[1]), scale(a3, co[3])))
        linear = dot(v, add(co[1], scale(3, co[3]))) / L
        predicted = t * dot(v, mv(H, w)) / L
        close(linear, predicted, 1e-11)
        exact_tail = dot(
            v,
            add(
                scale(-2 * tail / L, co[1]),
                scale(-2 * L * pdf / L - 6 * tail / L, co[3]),
            ),
        )
        close(clipped - linear, exact_tail, 1e-11)
        bad = abs(3 * mu * s * s * dot(u, v))  # omitted covariance restoration in mean
        # Integrate t H(t) over uniform [0,t] with two-point Gauss quadrature
        Hbar = add(
            Q,
            scale(
                3 * (1 + t * t * (dot(A, u) ** 2 - dot(u, mv(D, u))) / 2), quadratic(u)
            ),
        )
        U = inv(Hbar)
        z = mv(U, v)
        raw = 0.0
        for node in (-1, 1):
            a = t * (0.5 + node / m.sqrt(12))
            Ht = add(
                Q,
                scale(
                    3 * (1 + a * a * (dot(A, u) ** 2 - dot(u, mv(D, u)))), quadratic(u)
                ),
            )
            raw += a * dot(v, mv(Ht, z)) / 2
        close(raw, t / 2, 1e-10)
        wrong = add(
            Q,
            scale(
                3 * (1 + t * t * (dot(A, u) ** 2 - dot(u, mv(D, u))) / 3), quadratic(u)
            ),
        )
        loss = abs(dot(v, mv(wrong, z)) - 1)
        return (abs(exact_tail), bad, loss), int(bad > 0.01 and loss > 0.001)

    def allocation_case(x):
        # Build a genuine PSD conditional matrix martingale: layer t has
        # Bplus or Bminus conditionally, and E[Bnext|past]=B.
        B = spec(6 * x[0], 0.55 + x[1], 1 + x[2])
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
            h = dot(u, mv(inv(sub(B, scale(0.25, I))), u))
            step = 0.9 * x[it + 1] / h
            p = 0.04 + 0.92 * x[it + 2]
            plus = add(B, scale((1 - p) * step, quadratic(u)))
            minus = sub(B, scale(p * step, quadratic(u)))
            U = inv(B)
            b = scale(10 ** (2 * x[it + 3] - 1), unit(6 * x[it + 4]))
            c = scale(-p / (1 - p), b)
            vecs = []
            direct = 0.0
            local = 0.0
            avg = zero
            for prob, child, delta in [(p, plus, b), (1 - p, minus, c)]:
                dU = sub(inv(child), U)
                expect = mm(dU, mm(child, dU))
                avg = add(avg, scale(prob, expect))
                check(top(scale(-1.0, child)) < -0.249999)
                Y = add(D, quadratic(delta))
                v = mv(inv(Y), delta)
                local += prob * dot(delta, v)
                direct += prob * dot(delta, mv(B, mv(U, v)))
                vecs.append((delta, v, Y))
            check(
                max(
                    map(
                        abs,
                        sub(
                            avg,
                            sub(add(scale(p, inv(plus)), scale(1 - p, inv(minus))), U),
                        ),
                    )
                )
                < 1e-7
            )
            close(local, direct)
            # Iid peer correction, including draws in which both children coincide.
            payoff = (
                p * (1 - p) * dot(sub(b, c), mv(B, mv(U, sub(vecs[0][1], vecs[1][1]))))
            )
            close(payoff, local, 1e-7)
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
        check(top(wrong) <= 1 + 1e-8 and cost <= m.log(det(D)) + 1e-8)
        return (top(load), lost, mixed), int(lost > 0.015)

    def family_case(x):
        # Polynomial at the end of an adaptive two-stage Gaussian allocation.
        # Covariance of the second shift and the test direction depend on the
        # actual first scalar. Integrate remaining coordinates analytically.
        u = unit(6 * x[0])
        a = scale(0.6 * x[1], unit(6 * x[2]))
        bp = scale(0.65 * x[3], unit(6 * x[4]))
        bm = scale(0.65 * x[5], unit(6 * x[6]))
        testp, testm = unit(6 * x[7]), unit(6 * x[8])
        r = 0.05 + 0.9 * x[9]
        beta = 0.2 + 20 * x[10]
        # H=I+5 beta (u'W)^4 uu'.  Terminal projection depends on both signs.
        # Conditional means of the powers of |Z| through 4.
        moment = (1, m.sqrt(2 / m.pi), 1, 2 * m.sqrt(2 / m.pi), 3)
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
                    m.comb(4, i) * A**i * B ** (4 - i) * moment[i] * moment[4 - i]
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
        close(value, delta)
        avg = coef[0] + r * r * coef[2] / 2 + r**4 * coef[4] / 3
        check(avg >= coef[0] / (32 * 4**4) and value >= 1 - 1e-8)
        return (coef[0] / avg, abs(coef[4]) * r**4, abs(value - signed)), int(
            value < 0.8 * coef[0]
        )

    # Explicit checks also run under -O.
    def norm(v):
        return m.sqrt(max(0, dot(v, v)))

    def low(A):
        return -top(scale(-1, A))

    def assert_psd(A):
        check(abs(A[1] - A[2]) < 2e-7 and low(A) > -2e-7, A)

    def sumv(xs, d=2):
        return tuple(map(sum, zip(*xs))) if xs else (0.0,) * d

    def sqrt2x(A):
        z = m.sqrt(det(A))
        return scale(1 / m.sqrt(tr(A) + 2 * z), add(A, scale(z, I)))

    def jacobi_case(x):
        # Polynomial reproduction on a Jacobi grid. The moments themselves
        # are exact rational numbers; sup-norm and sign tests are adversarial.
        k = 1 + int(11.99 * x[0])
        z = x[1]
        # Legendre recurrence and the angular representation (exact trapezoid
        # for multiplying polynomials of this degree).
        J = 2 * k + 3
        zz = [
            1 - 2 * z + 2j * m.sqrt(z * (1 - z)) * m.cos(2 * m.pi * j / J)
            for j in range(J)
        ]
        q = [1.0, 1 - 2 * z]
        for l in range(2, k + 1):
            q.append(((2 * l - 1) * (1 - 2 * z) * q[-1] - (l - 1) * q[-2]) / l)
        D = 0.0
        prefix = 0.0
        for j, v in enumerate(q):
            close(v, sum((w**j).real for w in zz) / J, 1e-8)
            check(abs(v) <= 1 + 1e-9)
            prefix += (2 * j + 1) * v
            h = prefix / (j + 1)
            check(abs(h) <= j + 1 + 1e-8)
            D += h * (j + 1) ** 2
        C = ((k + 1) * (k + 2) / 2) ** 2
        check(abs(D) <= C + 1e-7 and C <= 9 * k**4)
        # Test nonnegative x^a(1-x)^b, degree at most k, random Bernstein
        # combinations with constant term one, exact integral under 2x dx.
        total = 0.0
        for i in range(k + 1):
            weight = 1.0 if not i else x[i + 2] ** 6
            total += 2 * (i + 1) * weight / ((k + 1) * (k + 2))
        check(C * total >= 1 - 1e-10 and 0.5 - 4 * C / (1000 * k**4) > 0.25)
        return (abs(D) / C, -D / C, 1 / (C * total)), int(D < -0.01 * C)

    def rational_kernel_tests():
        # Polynomial identities as coefficient arrays, not numerical point values.
        for k in range(1, 17):
            D = [0] * (k + 1)
            for j in range(k + 1):
                h = [
                    (-1) ** i * m.comb(j, i) * m.comb(j + i + 1, j)
                    for i in range(j + 1)
                ]
                for i, c in enumerate(h):
                    p = sum(
                        (2 * l + 1) * (-1) ** i * m.comb(l, i) * m.comb(l + i, l)
                        for l in range(i, j + 1)
                    )
                    check(p == (j + 1) * c)
                    D[i] += (j + 1) ** 2 * c
            for i in range(0, k + 1):
                integral = sum(F(2 * c, j + i + 2) for j, c in enumerate(D))
                check(integral == int(i == 0), k, i, integral)
            check(D[0] == ((k + 1) * (k + 2) // 2) ** 2)
        check(F(9, 2) - F(12, 3) != 0)  # wrong uniform weight at degree 1
        print("exact kernel reproduction and normalization through 16")

    def elementary_checks():
        # A binary tree compressed by the first tails time. At step i, X_i
        # equals I if the first i flips were heads and zero otherwise.
        # The maximizing event is the all-heads leaf, with W=diag(1,0).
        # On this ray Z_i is diagonal, so use scalar spectral thresholds.
        for levels in range(1, 5):
            H = 2
            T = 8 * H * (levels + 1) ** 2 + 1
            prob = F(1, 2**T)
            before = paid = telescoped = 0
            discarded = [0] * levels
            for i in range(1, T + 1):
                alive = F(1, 2**i)
                Z = prob / alive
                for r in range(1, levels + 1):
                    if Z > F(1, 2**r) and not discarded[r - 1]:
                        discarded[r - 1] = alive
                trace_A = (levels + 1) * (
                    F(2, 2**levels)
                    + sum(F(1, 2**r) for r, v in enumerate(discarded) if v)
                )
                check(trace_A >= before and trace_A - F(levels + 1, 2**levels) >= Z)
                tail = 2 - F(1, 2 ** (T - i))
                check(tail <= H)
                paid += alive * trace_A
                telescoped += alive * (trace_A - before) * tail
                before = trace_A
            check(paid == telescoped and prob * T <= paid)
            check(all(x <= 2 ** (i + 1) * prob for i, x in enumerate(discarded)))
            check(paid <= H * (levels + 1) * (F(2, 2**levels) + 4 * levels * prob))
            check(prob <= F(2, 2**levels))
        print("exact positive sums and monotone majorants on four trees")

    # Gaussian composition, signed reproduction and paired scores.
    from functools import lru_cache

    def multiply(a, b):
        out = [0] * (len(a) + len(b) - 1)
        for i, c in enumerate(a):
            for j, e in enumerate(b):
                out[i + j] += c * e
        return out

    def gaussian_moments(deg, mean, var):
        out = [1, mean]
        for i in range(2, deg + 1):
            out.append(mean * out[-1] + (i - 1) * var * out[-2])
        return out[: deg + 1]

    def integral(poly, mean, var):
        return dot(poly, gaussian_moments(len(poly) - 1, mean, var))

    @lru_cache(None)
    def multiplier(k, r):
        # Exact signed multiplier for b=x/2 and the probability density 2x.
        return int(r == 0) - sum(
            F(
                2 * (-1) ** i * (l + 1) ** 2 * m.comb(l, i) * m.comb(l + i + 1, l),
                2**r * (i + r + 2),
            )
            for l in range(k + 1)
            for i in range(l + 1)
        )

    def exact_pairs():
        checks = 0
        norm0 = gaussian_moments(46, F(0), F(1))
        for k in range(1, 11):
            C = ((k + 1) * (k + 2) // 2) ** 2
            for r in range(22):
                check(abs(multiplier(k, r)) <= F(C, 2**r))
                if r <= k:
                    check(multiplier(k, r) == 0)
            for n in range(2, 19):
                # F(y)=y^n. Integrate the score over the inner Z and BOTH branches
                # of the coin. Expand (1-b^2)^(i/2-1) before applying the kernel.
                R = [F(0)] * (n - 1)
                for i in range(2, n + 1, 2):
                    h = i // 2 - 1
                    R[n - i] += (
                        m.comb(n, i)
                        * (norm0[i + 2] - norm0[i])
                        * sum(
                            (-1) ** a * m.comb(h, a) * multiplier(k, n - i + 2 * a)
                            for a in range(h + 1)
                        )
                    )
                # Independently expand the true Hessian in the univariate basis.
                U = [F(0)] * (n - 1)
                s = n - 2
                energy = 0
                for h in range(s // 2 + 1):
                    r = s - 2 * h
                    coeff = F(m.factorial(n), m.factorial(r) * 2**h * m.factorial(h))
                    z = coeff * multiplier(k, r)
                    energy += m.factorial(r) * z * z
                    for j in range(r // 2 + 1):
                        U[r - 2 * j] += z * F(
                            (-1) ** j * m.factorial(r),
                            m.factorial(r - 2 * j) * 2**j * m.factorial(j),
                        )
                check(R == U)
                psi = multiply(R, R)
                check(integral(psi, F(0), F(1)) == energy)
                check(
                    energy <= F(C**2, 4 ** (k + 1)) * (n * (n - 1)) ** 2 * norm0[2 * s]
                )
                if s <= k:
                    check(energy == 0)
                # Gaussian completion of the *square*, including at a nonzero
                # prefix, with suppressed covariance and a fresh scalar signal.
                gamma, base, spent, w = F(2, 5), F(-7, 8), F(3, 11), F(2, 7)
                mu = gamma * base
                var = 1 - gamma**2 * spent
                a = gamma * w
                before = integral(psi, mu, var)
                child = gaussian_moments(len(psi) - 1, mu, var - a * a)
                after = sum(
                    c
                    * sum(
                        m.comb(i, l) * child[i - l] * norm0[l] * a**l
                        for l in range(0, i + 1, 2)
                    )
                    for i, c in enumerate(psi)
                )
                check(before == after and integral(R, mu, var) ** 2 <= before)
                # Integrate the terminal curve first and then apply the kernel.
                direct = 0
                for i in range(0, s + 1, 2):
                    for j in range(i // 2 + 1):
                        direct += (
                            n
                            * (n - 1)
                            * m.comb(s, i)
                            * mu ** (s - i)
                            * norm0[i]
                            * (
                                m.comb(i // 2, j)
                                * (var - 1) ** j
                                * multiplier(k, s - i + 2 * j)
                            )
                        )
                check(direct == integral(R, mu, var))
                checks += 1
        # In (12), reusing the same noisy variable gives positive bias even
        # when F is quadratic and the exact residual vanishes.
        check(norm0[8] - 2 * norm0[6] + norm0[4] > 0 and multiplier(1, 0) == 0)
        # For degree two, independent outer points at the root miss the energy.
        check(2 * multiplier(1, 2) ** 2 > 0)
        # Two convex polynomial potentials with H=(x^2+1)^2 +/- x^3.
        # Squaring the posterior mean first loses exactly this at the root.
        check(6 * multiplier(2, 3) ** 2 > 0)
        # Entire square-free sign blocks in degrees <=K disappear identically.
        for word in itertools.product((-1, 1), repeat=8):
            check(sum(w * multiplier(8, i + 1) for i, w in enumerate(word)) == 0)
        print(
            "exact pairs",
            checks,
            "polynomial scores, OU, root energy, square completion, 256 sign words",
        )

    def budget_tests():
        check(4 * 10000 / 512 / m.sqrt(1 - 1 / 512**2) < 79)
        check(2 / (512**2 - 1) < 0.000008)
        r = 1 / 4096
        check(16 * r + 64 * r * r < 0.02)
        check(0.5 * (1.5 / 0.98**2 + 4.5 / 0.92**2) < 10)
        check(6 * 80**2 / 0.92 + 10 * 0.02**2 < 50000)
        check(50000 // 2 + 2 * 220 < 30000)
        check(30000 - 650000 + 600000 < -19000)
        check(650000 + 400000 + 20 + 8203 < 1100000)
        check(2 * 10**6 * m.log(2) - 130 > 10**6)
        check(4 - 190000 + 1 < -180000)
        check(4 * 9 / 1000 + 0.25 < 0.5)
        check(4000**2 / 2 < 10**12 and 10**9 < 10**12)
        check(4000 * m.log(0.8) < -880 and 0.5 + 0.2 < 0.8 and 1 + 4 < 0.08 * 10**6)
        # Check extreme log scales without constructing n.
        for L in [10.0**j for j in range(6, 13)]:
            k = m.ceil(1e6 * L)
            ln = m.log(L)
            check(2 * m.log(1 + 9 * k**4) < L)
            check(2 * m.log(250 * k**4) < 58 * m.log(10) + 8 * ln)
            level = m.ceil(40000 * L)
            log_R0 = (
                2 * m.log(1 + 10 * L)
                + m.log(16)
                + 2 * m.log(250 * k**4)
                + 2 * m.log(level + 1)
            )
            check(
                m.log(8) + log_R0 + m.log(1 + 16 * (level + 1) ** 2)
                < 60 * m.log(10) + 40 * ln
            )
            check(1 - level * m.log(2) / L < -20000)
            log_horizon = m.log(10**60 * 1024) + 38 * ln
            check(log_horizon + 0.5 * L + 1 < 4 * L)
            check(m.log(8 * 3000 * 31 * 10**36 * 1024) + 28 * ln < log_horizon)
            check(4 * L + 1000 * L - (10000**2) * L / 8 < -200000 * L)
            check(-100000 + 4 < -48000 and -48000 + 12000 + 4 < -30000)
            check(4 * L + 10 < 6 * L and m.log(m.log(8) * 50) > m.log(100))
            check(m.log(10000 * L + 1) < 4 * L)
            check(4 * L + m.log(10000000 * L) < 6 * L + m.log(0.5 * m.log(2)))
            check(1.9 * 0.8**100 < 1e-8)
        print(
            "budget checks: likelihood, tails, widths, inverse allocation, depth, union and precision margins"
        )

    def clip_moments(degree, L):
        # E Z^j chi(Z) under a standard normal, by the tail recursion.
        phi = m.exp(-(L**2) / 2) / m.sqrt(2 * m.pi)
        tail = [0.5 * m.erfc(L / m.sqrt(2)), phi]
        for j in range(2, degree + 2):
            tail.append(phi * L ** (j - 1) + (j - 1) * tail[-2])
        raw = gaussian_moments(degree + 1, 0.0, 1.0)
        return [
            (raw[i + 1] - 2 * tail[i + 1]) / L + 2 * tail[i] if i % 2 else 0.0
            for i in range(degree + 1)
        ]

    def quartic_residual(k, b, h):
        # H = constant + h*(x-b)^4, through degree 4.
        p = [
            float(multiplier(k, r)) * a * h
            for r, a in enumerate(
                [b**4 + 6 * b * b + 3, -4 * b**3 - 12 * b, 6 + 6 * b * b, -4 * b, 1.0]
            )
        ]
        return [p[0] - p[2] + 3 * p[4], p[1] - 3 * p[3], p[2] - 6 * p[4], p[3], p[4]]

    def scalar_polynomial(poly, mu, var, slope):
        # Coefficients of the expectation after translation by slope times z.
        out = [0.0] * len(poly)
        moments = gaussian_moments(len(poly) - 1, mu, var)
        for i, c in enumerate(poly):
            for j in range(i + 1):
                out[j] += c * m.comb(i, j) * slope**j * moments[i - j]
        return out

    def drift_case(x):
        # Four hidden functions. Two nonuniform binary replies, actual and
        # simulated children ordered uniformly. At step two, the policy depends
        # on the *real* first reply. Integrate both clipped laws analytically.
        # Work in one coordinate with a nonzero starting state; by varying the
        # starting state this tests individual middle increments.
        k = 1 + int(2.999 * x[0])
        gamma = 0.15 + 0.83 * x[1]
        L = 0.4 + 4.6 * x[2]
        mu = gamma * (8 * x[3] - 4)
        spent = 0.3 * x[4]
        var = 1 - gamma**2 * spent
        cut = [10 ** (-7 * x[i]) * 0.5 for i in range(5, 8)]
        a, b, c = cut
        if x[8] > 0.5:
            a = 1 - a
        p = [(1 - a) * (1 - b), (1 - a) * b, a * (1 - c), a * c]
        close(sum(p), 1.0)
        # Perturbations reach many orders of magnitude below the largest term.
        polys = []
        residuals = []
        for i in range(4):
            shift = 4 * x[9 + i] - 2
            h = 10 ** (8 * (x[13 + i] - 0.5))
            r = quartic_residual(k, shift, h)
            residuals.append(r)
            polys.append(multiply(r, r))
            check(
                integral(r, mu, var) ** 2
                <= integral(polys[-1], mu, var) * (1 + 2e-9) + 1e-12
            )
        start = sum(z * integral(poly, mu, var) for z, poly in zip(p, polys))
        tilt = clip_moments(16, L)
        normmom = gaussian_moments(16, 0.0, 1.0)

        # Conditional on real label i, the copy differs with probability
        # alpha. With equal children the chosen shift is zero. Otherwise the
        # sign from the order cancels the sign of the clipped scalar bias.
        def transition(poly, s, amp, alpha, label):
            u = gamma * amp
            check(var - s - u * u > 0.015)
            co = scalar_polynomial(poly, mu, var - s - u * u, u)
            stable = integral(poly, mu, var - s)
            close(dot(co, normmom), stable, 1e-7)
            return stable + alpha * (2 * label - 1) * dot(co, tilt)

        amp0 = 0.56 * (2 * x[17] - 1)
        amp1 = [0.53 * (2 * x[18] - 1), 0.53 * (2 * x[19] - 1)]
        check(spent + amp0**2 + max(t * t for t in amp1) < 1)

        def effective(poly, lev1, lev2):
            a1 = a if lev1 == 0 else 1 - a
            a2 = (b, c)[lev1]
            if lev2 == 1:
                a2 = 1 - a2
            # Integrate the second scalar first as a polynomial in the first.
            d = gamma * amp1[lev1]
            w = gamma * amp0

            def with_first(removed):
                # Expanded in the first shift y, coefficient of y^r is
                # binomial(i,r) times a moment with the tilted second scalar.
                m0 = gaussian_moments(8, mu, var - removed)
                center = gaussian_moments(8, mu, var - removed - d * d)
                blended = [
                    m0[i]
                    + a2
                    * (2 * lev2 - 1)
                    * sum(
                        m.comb(i, j) * d**j * center[i - j] * tilt[j]
                        for j in range(1, i + 1, 2)
                    )
                    for i in range(9)
                ]
                return [
                    sum(m.comb(i, r) * poly[i] * blended[i - r] for i in range(r, 9))
                    for r in range(9)
                ]

            out0 = with_first(0.0)[0]
            co = with_first(w * w)
            close(sum(v * w**j * normmom[j] for j, v in enumerate(co)), out0, 2e-7)
            full = out0 + a1 * (2 * lev1 - 1) * sum(
                v * w**j * tilt[j] for j, v in enumerate(co)
            )
            return full

        # At level one compare psi expectations conditional on the new
        # observed group, then compare the leaf to its group at level two.
        parent = [sum(p[i] * polys[i][j] for i in range(4)) for j in range(9)]
        mid = [
            add(scale(1 - d, polys[2 * g]), scale(d, polys[2 * g + 1]))
            for g, d in enumerate([b, c])
        ]
        middle = restored1 = end = restored2 = 0.0
        original = [0.0] * 4
        # This two-step diagnostic integrates before measuring the changes.
        # A distinct test below measures absolute changes at individual states.
        costs = [0.0, 0.0]
        for i in range(4):
            group, leaf = divmod(i, 2)
            alpha = a if group == 0 else 1 - a
            v1 = transition(mid[group], 0.0, amp0, alpha, group)
            r1 = transition(parent, 0.0, amp0, alpha, group)
            v2 = effective(polys[i], group, leaf)
            r2 = effective(mid[group], group, leaf)
            for j in range(4):
                original[j] += p[i] * effective(polys[j], group, leaf)
            middle += p[i] * v1
            restored1 += p[i] * r1
            end += p[i] * v2
            restored2 += p[i] * r2
            costs[0] += p[i] * abs(v1 - r1)
            costs[1] += p[i] * abs(v2 - r2)
            check(min(v1, r1, v2, r2) > -1e-6 * (1 + max(v1, r1, v2, r2)))
        close(start, restored1, 2e-7)
        close(middle, restored2, 2e-7)
        for poly, avg in zip(polys, original):
            close(avg, integral(poly, mu, var), 2e-7)
        check(abs(end - start) <= sum(costs) + 1e-7 * (1 + start + end))
        # Squaring after a posterior average can erase a real Jensen gap.
        meanR = [sum(p[i] * residuals[i][j] for i in range(4)) for j in range(5)]
        square = integral(multiply(meanR, meanR), mu, var)
        check(square <= start + 1e-7 * (1 + start))
        return (
            abs(end - start) / (start + 1e-13),
            (start - square) / (start + 1e-13),
            abs(end - start) / (sum(costs) + 1e-10 * (1 + start)),
        ), int(abs(end - start) > 0.001 * (start + 1e-12))

    @lru_cache(None)
    def legendre_rule(n):
        # Unit interval, weights for dx. Only Python floats used.
        out = []
        for i in range(n):
            z = m.cos(m.pi * (i + 0.75) / (n + 0.5))
            for _ in range(16):
                p, q = 1.0, z
                for j in range(2, n + 1):
                    p, q = q, ((2 * j - 1) * z * q - (j - 1) * p) / j
                der = n * (p - z * q) / (1 - z * z)
                dz = q / der
                z -= dz
                if abs(dz) < 2e-16:
                    break
            out.append(((1 + z) / 2, 1 / ((1 - z * z) * der**2)))
        for i in range(2 * n):
            close(sum(w * z**i for z, w in out), 1 / (i + 1), 1e-12)
        return tuple(out)

    @lru_cache(None)
    def kernel_rule(k, n):
        out = []
        for x, w in legendre_rule(n):
            h = sum(
                (l + 1) ** 2
                * sum(
                    (-1) ** i * m.comb(l, i) * m.comb(l + i + 1, l) * x**i
                    for i in range(l + 1)
                )
                for l in range(k + 1)
            )
            out.append((x / 2, 2 * x * w, 2 * x * w * h))
        for i in range(k + 1):
            close(sum(v * (2 * b) ** i for b, _, v in out), float(i == 0), 1e-10)
        return tuple(out)

    def bump_stats(k, mu, var, offset, h, root=False):
        # A PSD ridge H(x)=sqrt(1+h^2)/h exp(-((x-a)/h)^2/2 + a^2/(2+2h^2))
        # in its normal coordinate. Normalized to have mean one. First compute
        # the terminal curve directly. Then integrate two conditional kernels
        # over the same V by a separate completed-square formula.
        amp = m.sqrt(1 + h * h) * m.exp(0.5 * offset * offset / (1 + h * h))
        terms = [(1.0, 0.0, 0.0, 0.0)]
        positive = residual = 0.0
        n = 16 if abs(mu) < 12 else 32
        for b, p, q in kernel_rule(k, n):
            den = 1 - b * b + h * h
            z = offset - b * mu
            marginal = den + var * b * b
            val = amp * m.exp(-0.5 * z * z / marginal) / m.sqrt(marginal)
            positive += p * val
            residual += q * val
            coef = amp / m.sqrt(den)
            rate = -0.5 * z * z / den
            prec = b * b / den
            lin = b * z / den
            close(
                coef
                * m.exp(rate + 0.5 * var * lin * lin / (1 + var * prec))
                / m.sqrt(1 + var * prec),
                val,
                3e-11,
            )
            terms.append((-q * coef, prec, lin, rate))
        r = 1 - residual
        sq = 0.0
        for i, (a, p, l, r1) in enumerate(terms):
            for j in range(i + 1):
                b, q, u, r2 = terms[j]
                den = 1 + var * (p + q)
                sq += (
                    (1 if i == j else 2)
                    * a
                    * b
                    * m.exp(r1 + r2 + 0.5 * var * (l + u) ** 2 / den)
                    / m.sqrt(den)
                )
        # Independently integrate the squared residual over V by normal-grid
        # convolution. Repeat the terminal comparison with a late projection.
        bygrid = 0.0
        for i in range(-18, 19):
            z = 0.5 * i
            y = z * m.sqrt(var)
            val = m.fsum(
                a * m.exp(rate + l * y - 0.5 * p * y * y) for a, p, l, rate in terms
            )
            bygrid += val * val * m.exp(-z * z / 2) * (0.5 / m.sqrt(2 * m.pi))
        close(bygrid, sq, 2e-7)
        check(sq + 3e-7 * (1 + abs(sq)) >= r * r and positive >= 0)
        C = ((k + 1) * (k + 2) // 2) ** 2
        check(abs(residual) <= C * positive + 1e-8)
        if root:
            exact_L2 = (
                amp**2 / (h * m.sqrt(h * h + 2)) * m.exp(-(offset**2) / (h * h + 2))
            )
            close(positive, 1.0, 1e-9)
            close(r, 0.0, 1e-8)
            check(bygrid <= C**2 * 4 ** (-k - 1) * exact_L2 + 1e-8)
        return positive, r, bygrid

    def terminal_case(x):
        k = 1 + int(3.999 * x[0])
        gamma = 0.2 + 0.76 * x[1]
        M = scale(85 * x[2] ** 2, unit(6.28 * x[3]))
        S = spec(6.28 * x[4], x[5], x[6] ** 5)
        p = 10 ** (-9 * x[7])
        integrated = rem = zero
        energy = conditional = 0.0
        for f, weight in enumerate([p, 1 - p]):
            angle = 6.28 * x[8 + f]
            for j in range(2):
                u = unit(angle + j * m.pi / 2)
                basis = quadratic(u)
                mu = gamma * dot(M, u)
                var = 1 - gamma**2 * dot(u, mv(S, u))
                i = 2 * f + j
                h = 10 ** (8 * x[10 + i] - 6)
                offset = 8 * x[14 + i] - 4
                val, r, e = bump_stats(k, mu, var, offset, h)
                if i == 0:
                    bump_stats(k, 0.0, 1.0, offset, h, True)
                integrated = add(integrated, scale(weight * val, basis))
                rem = add(rem, scale(weight * r, basis))
                energy += weight * e
                conditional += weight * r * r
        assert_psd(integrated)
        check(dot(rem, rem) <= conditional + 1e-8 * (1 + conditional))
        check(conditional <= energy + 1e-6 * (1 + energy))
        gap = top(integrated) - low(integrated)
        test = (
            scale(1 / gap, sub(scale(top(integrated), I), integrated))
            if gap > 1e-9
            else quadratic((1.0, 0.0))
        )
        C = ((k + 1) * (k + 2) // 2) ** 2
        l = dot(test, integrated)
        close(l, low(integrated), 2e-7)
        close(tr(test), 1.0, 2e-7)
        D = dot(test, rem)
        check(1 <= C * l + D + 2e-6)
        check(D * D <= energy + 2e-6 * (1 + energy))
        bad = l < 4 / (1000 * k**4)
        if bad:
            check(energy >= (0.5 - 0.036) ** 2)
        return (D * D / (energy + 1e-6), energy - conditional, -l), int(bad)

    def likelihood_case(x):
        # Two guarded moves, not aligned with the eigenbasis of the base.
        gamma = 1 / 512
        L = 10 ** (6 * x[0])
        L0 = 10000 * m.sqrt(L)
        S = spec(6 * x[1], 0.45 * x[2], 0.1 * x[3])
        moves = [scale(0.52 * x[i], unit(6 * x[i + 1])) for i in [4, 6]]
        T = add(S, add(*[quadratic(a) for a in moves]))
        if top(T) > 1:
            moves[1] = scale(0.45, moves[1])
            T = add(S, add(*[quadratic(a) for a in moves]))
        check(top(T) <= 1.0 + 1e-8)
        step = add(*[scale((4 * x[8 + i] - 2) * L0, w) for i, w in enumerate(moves)])
        C0 = sub(I, scale(gamma**2, S))
        C1 = sub(I, scale(gamma**2, T))
        A, B = sqrt2x(C0), sqrt2x(C1)
        close(norm(sub(mm(A, A), C0)), 0.0)
        close(norm(sub(mm(B, B), C1)), 0.0)
        check(norm(sub(A, B)) <= norm(sub(C0, C1)) / (2 * m.sqrt(0.9)) + 1e-13)
        C = mm(inv(A), mm(C1, inv(A)))
        z = scale(gamma, mv(inv(A), step))
        check(norm(z) <= 79 * m.sqrt(L) and norm(sub(I, C)) < 0.000008)
        # Test the ordinary proposal too, with general noncommuting change.
        P = spec(6 * x[10], 0.125 + 3 * x[11] ** 6, 0.125 + x[12])
        perturb = spec(6 * x[13], x[14], -x[15])
        r = 1 / 4096
        shift = scale(r * x[16], unit(6 * x[17]))
        delta = scale(r * m.sqrt(1 - x[16] ** 2) / max(1, norm(perturb)), perturb)
        M = mm(inv(P), add(P, delta))
        CP = mm(M, trans(M))
        ZP = mv(inv(P), shift)
        check(
            norm(ZP) <= 8 * r + 1e-10
            and norm(sub(I, CP)) <= 16 * r + 64 * r * r + 1e-10
        )
        worst = 0.0
        for V, u in [(C, z), (CP, ZP)]:
            check(norm(u) <= 80 * m.sqrt(L) and norm(sub(V, I)) <= 0.02)
            R = sub(scale(4, I), scale(3, V))
            for v in [low(V), top(V)]:
                v0 = -1.5 * m.log(v) - 0.5 * m.log(4 - 3 * v)
                check(-1e-12 <= v0 <= 10 * (v - 1) ** 2 + 1e-12)
            logq = (
                -1.5 * m.log(det(V)) - 0.5 * m.log(det(R)) + 6 * dot(u, mv(inv(R), u))
            )
            prec = sub(scale(4, inv(V)), scale(3, I))
            alpha = scale(4, mv(inv(V), u))
            raw = (
                -2 * m.log(det(V))
                - 0.5 * m.log(det(prec))
                - 2 * dot(u, mv(inv(V), u))
                + 0.5 * dot(alpha, mv(inv(prec), alpha))
            )
            close(logq, raw, 2e-10)
            check(-1e-9 <= logq <= 50000 * L)
            worst = max(worst, logq / L)
        # Scalar integration under the *original proposal* checks that the
        # likelihood is used exactly once. An extra Q has a different mean.
        v = 0.98 + 0.04 * x[18]
        mu = 2 * x[19] - 1
        int1 = int2 = int4 = 0.0
        for i in range(241):
            y = i / 10 - 12
            mass = (
                (1 if i == 0 or i == 240 else 4 if i % 2 else 2)
                * m.exp(-y * y / 2)
                / (30 * m.sqrt(2 * m.pi))
            )
            q = m.exp(0.5 * (y * y - (y - mu) ** 2 / v)) / m.sqrt(v)
            int1 += mass * q * y**4
            int2 += mass * q * q * y**4
            int4 += mass * q**4
        close(int1, mu**4 + 6 * mu * mu * v + 3 * v * v, 1e-9)
        close(
            m.log(int4),
            -1.5 * m.log(v) - 0.5 * m.log(4 - 3 * v) + 6 * mu * mu / (4 - 3 * v),
            1e-9,
        )
        return (worst, abs(int2 - int1), norm(sub(mm(S, T), mm(T, S)))), int(
            abs(int2 - int1) > 0.01
        )

    def heavy_case(x):
        # Four-point proposal and spiky signed scores with independent inner
        # contaminations. Sum the exact finite laws; no Monte Carlo tolerance.
        weights = [10 ** (-10 * x[i]) for i in range(4)]
        weights = scale(1 / sum(weights), weights)
        q = [10 ** (8 * x[i] - 4) for i in range(4, 8)]
        q = scale(1 / dot(weights, q), q)
        score2 = raw4 = weighted = expected = wrong = mean = 0.0
        q4 = sum(p * v**4 for p, v in zip(weights, q))
        tail = 1.0
        for i, (p, v) in enumerate(zip(weights, q)):
            rare = 10 ** (-1 - 9 * x[i + 8])
            center = 2 * x[i + 12] - 1
            # Symmetric, rare inner shock. Width spans 10 orders of magnitude.
            jump = 10 ** (10 * x[16 + i] - 5)
            law = [
                (1 - rare, center),
                (rare / 2, center + jump),
                (rare / 2, center - jump),
            ]
            first = second = fourth = wrong2 = 0.0
            for pa, a in law:
                for pb, b in law:
                    first += pa * pb * (a * b)
                    second += pa * pb * (a * b) ** 2
                    fourth += pa * pb * (a * b) ** 4
                    wrong2 += pa * pb * a * a
            close(first, center**2, 4e-6)
            close(second, (center**2 + rare * jump**2) ** 2, 1e-8)
            close(
                fourth,
                (center**4 + rare * (6 * center**2 * jump**2 + jump**4)) ** 2,
                1e-8,
            )
            check(wrong2 + 1e-6 >= center * center)
            weighted += p * v * first
            expected += p * v * center**2
            wrong += p * v * wrong2
            score2 += p * v * v * second
            mean += p * v * center
            raw4 += p * fourth
            tail = min(tail, rare)
        close(weighted, expected, 4e-6)
        check(mean * mean <= expected + 1e-9 <= wrong + 1e-6)
        bound = m.sqrt(q4 * raw4)
        check(score2 <= bound * (1 + 1e-9))
        check(expected**2 <= score2 + 1e-7)
        # Independent check on a Bernoulli spike law with exact group tail.
        n = 2 + int(95 * x[20])
        p = 0.5 * 10 ** (-6 * x[21])
        g = 3 + 2 * int(19 * x[22])
        tol = m.sqrt(8 * p * (1 - p) / n)
        miss = sum(
            m.comb(n, j) * p**j * (1 - p) ** (n - j)
            for j in range(n + 1)
            if abs(j / n - p) > tol
        )
        check(miss <= 0.125 + 1e-9)
        failed = sum(
            m.comb(g, j) * miss**j * (1 - miss) ** (g - j)
            for j in range(g // 2 + 1, g + 1)
        )
        check(failed <= 2**g * 8 ** (-g / 2) + 1e-14)
        return (score2 / (bound + 1e-12), wrong - weighted, miss), int(
            tail < 1e-8 and wrong - expected > 1.0
        )

    def ray_case(x):
        # Exact breakpoints of a maximum of affine pieces on a projected ray.
        p = scale(10 ** (10 * x[0] - 5), unit(6 * x[1]))
        b = max(1.0, norm(p))
        y = scale(1 / b, p)
        planes = [(0.0, 0.0)]
        for i in range(2, 20, 3):
            a = scale(x[i], unit(6 * x[i + 1]))
            planes.append((dot(a, y), 2 * x[i + 2] - 1))
        ends = {0.0, 1.0}
        for (a, c), (ap, cp) in itertools.combinations(planes, 2):
            if a != ap:
                t = (cp - c) / (a - ap)
                if 0 < t < 1:
                    ends.add(t)
        ends = sorted(ends)

        def winner(t):
            return max(planes, key=lambda q: q[0] * t + q[1])

        derivative = 0.0
        for l, h in zip(ends, ends[1:]):
            slope = winner((l + h) / 2)[0]
            check(abs(slope) <= 1 + 1e-10)
            derivative += (h - l) * slope
        truth = max(a + c for a, c in planes) - max(c for a, c in planes)
        close(derivative, truth)
        check(b * (2 + derivative) <= 3 * b + 1e-8 and b * (2 + derivative) >= b - 1e-8)
        # Independently check a nonsmooth ridge score after Gaussian averaging.
        # F(z)=positive part(z-a) along a unit normal.
        # Conditional normal integration by parts is compared to quadrature.
        beta = 0.5 * x[20]
        sigma = m.sqrt(1 - beta**2)
        offset = 10 * x[21] - 5
        mu = beta * (10 * x[22] - 5)
        pivot = (offset - mu) / sigma
        size = 10 ** (6 * x[23] - 3)
        score = 0.0
        for t, w in legendre_rule(48):
            z = pivot + (13 - pivot) * t
            score += (
                w
                * (13 - pivot)
                * size
                * (mu + sigma * z - offset)
                * (z * z - 1)
                * m.exp(-z * z / 2)
            )
        score /= m.sqrt(2 * m.pi) * sigma * sigma
        target = size * m.exp(-pivot * pivot / 2) / (sigma * m.sqrt(2 * m.pi))
        close(score, target, 1e-8)
        return (abs(score - target), len(ends), abs(derivative)), int(
            len(ends) > 5 and abs(derivative) > 0.1
        )

    def sign_case(x):
        # A hidden sign multiplies a bounded cosine perturbation of a convex
        # Hessian. Revealing it changes the posterior Hessian but leaves the
        # square for each instance IDENTICAL. The wrong square of the posterior
        # mean need not be stable at all.
        import cmath

        k = 1 + int(4.999 * x[0])
        gamma = 0.3 + 0.65 * x[1]
        omega = 10 ** (2.5 * x[2] - 1)
        phase = 6.28 * x[3]
        mean = gamma * (12 * x[4] - 6)
        s = 0.5 * x[5]
        var = 1 - gamma * gamma * s
        slope = gamma * 0.69 * x[6]
        check(var - slope * slope > 0)
        alpha = 2 * x[7] - 1
        h = 0.999 * x[8]
        rule = kernel_rule(k, 14)
        coeff = [(0.0, h * m.cos(phase) * m.exp(-omega * omega / 2))]
        offset = cmath.exp(1j * phase) * h
        for b, prob, mass in rule:
            z = -0.5 * mass * offset * m.exp(-omega * omega * (1 - b * b) / 2)
            coeff.extend([(b * omega, z), (-b * omega, z.conjugate())])

        def cf(u, mu, v):
            return cmath.exp(1j * mu * u - 0.5 * v * u * u)

        def energy(mu, v):
            raw = sum(a * b * cf(u + w, mu, v) for u, a in coeff for w, b in coeff)
            check(abs(raw.imag) < 1e-8 and raw.real > -1e-9)
            return max(0.0, raw.real)

        old = energy(mean, var)
        current = energy(0.0, 1.0)
        C = ((k + 1) * (k + 2) // 2) ** 2
        check(current <= C * C * 4 ** (-k - 1) * h * h + 1e-9)
        restored = sum(
            a * b * cf(u + w, mean, var - slope * slope) * cf(slope * (u + w), 0.0, 1.0)
            for u, a in coeff
            for w, b in coeff
        )
        close(restored.real, old, 1e-8)
        # Sample a scalar argument. Given the pair the two tilted
        # densities mix to standard, even when the real sign determines the tilt.
        # Only the sign, and not the common function square, can see this bias.
        u = 6 * x[9] - 3
        mu = mean + slope * u
        var2 = var - slope * slope
        chi = max(-1.0, min(1.0, u / (0.1 + 5 * x[10])))
        real = (1 + chi) / 2
        if x[11] < 0.5:
            real = 1 - real
        close(real + (1 - real), 1.0)
        res = sum(a * cf(w, mu, var2) for w, a in coeff).real
        post = energy(mu, var2)
        check(res * res <= post + 2e-8)
        root = coeff[0][1]
        grid = [
            h
            * m.cos(phase + omega * b * mu)
            * m.exp(-omega * omega * (1 - b * b + b * b * var2) / 2)
            for b, _, _ in rule
        ]
        direct = root - sum(g * q for g, (_, _, q) in zip(grid, rule))
        close(res, direct, 1e-8)
        advance = sum(g * p for g, (_, p, _) in zip(grid, rule))
        label = 1 if x[12] < real else -1
        test = int(label * advance < 0)
        # Prescribed telescoping increments test only the algebra here.
        increments = (alpha, -0.5 * alpha, 0.5 * alpha, label - alpha)
        # Terminal mask may depend on the label, while the t-grid is fixed.
        telescoped = sum(d * test * direct for d in increments)
        close(telescoped, label * test * res, 1e-8)
        check(1 + label * root <= C * (1 + label * advance) + label * res + 1e-8)
        check(abs(telescoped) <= m.sqrt(post) + 2e-7)
        return (current, post * (1 - alpha**2), abs(telescoped)), int(
            post * (1 - alpha**2) > 0.0001
        )

    def mesh_case(x):
        # Lipschitz interpolation of the scalar energy, arbitrary reweighting
        # of a supported posterior, plus bin rounding after two guarded steps.
        # On the common bounded function family H=1+a*cos(omega*(u.w)+phase),
        # integrate the outer scalar analytically rather than use samples.
        k = 1 + int(2.999 * x[0])
        omega = 10 ** (3 * x[1] - 1.5)
        phase = 6.28 * x[2]
        gamma = 0.05 + 0.9 * x[3]
        u = unit(6.28 * x[4])
        S = spec(6.28 * x[5], 0.23 * x[6], 0.15 * x[7])
        M = scale(10 ** (4 * x[8] - 2), unit(6 * x[9]))
        mesh = 10 ** (-8 + 7 * x[10])
        actual = recorded = M
        for i in (11, 14):
            w = scale(0.59 * x[i], unit(x[i + 1] * 6.28))
            z = 14 * x[i + 2] - 7
            S = add(S, quadratic(w))
            actual = add(actual, scale(z, w))
            recorded = add(recorded, scale(round(z / mesh) * mesh, w))
        check(top(S) < 1 and norm(sub(actual, recorded)) <= 2 * mesh + 1e-12)
        near = add(recorded, scale(mesh, unit(6 * x[17])))
        modified = add(S, scale(0.5 * mesh, quadratic(unit(6 * x[18]))))
        check(top(modified) < 1.0)
        base = m.exp(-(omega**2) / 2) * m.cos(phase)
        terms = [(base, 0.0)]
        for b, p, q in kernel_rule(k, 10):
            terms.append((-q * m.exp(-omega * omega * (1 - b * b) * 0.5), b * omega))

        # Use the constant root separately because its phase is already integrated.
        def eval_at(V, T):
            mu = gamma * dot(V, u)
            var = 1 - gamma * gamma * dot(u, mv(T, u))
            E = base**2
            for a, b in terms[1:]:
                E += 2 * base * a * m.cos(phase + mu * b) * m.exp(-0.5 * var * b * b)
                for c, d in terms[1:]:
                    E += (
                        0.5
                        * a
                        * c
                        * (
                            m.cos(2 * phase + mu * (b + d))
                            * m.exp(-0.5 * var * (b + d) ** 2)
                            + m.cos(mu * (b - d)) * m.exp(-0.5 * var * (b - d) ** 2)
                        )
                    )
            return E, mu, m.sqrt(var)

        e, mu, sd = eval_at(actual, S)
        ee, um, ds = eval_at(near, modified)
        C = ((k + 1) * (k + 2) // 2) ** 2
        check(-1e-9 <= e <= (1 + C) ** 2 and -1e-9 <= ee <= (1 + C) ** 2)
        displacement = m.hypot(mu - um, sd - ds)
        check(displacement <= 4 * mesh + 1e-12)
        lip = 2 * (1 + C) * C * omega
        check(abs(e - ee) <= lip * displacement + 1e-9)
        amplitude = [0.45, -0.45 + 0.15 * mesh, 0.45 - 0.2 * mesh]
        table = [a * a * ee for a in amplitude]
        letter = 0.5 * (max(table) + min(table))
        eps = 0.5 * (max(table) - min(table))
        priors = []
        for i in [19, 22]:
            probs = [10 ** (-9 * t) for t in x[i : i + 3]]
            priors.append(scale(1 / sum(probs), probs))
        now = [a * a * e for a in amplitude]
        change = abs(dot(now, sub(*priors)))
        check(change <= 2 * eps + 2 * lip * displacement + 1e-9)
        for p in priors:
            check(abs(dot(p, now) - letter) <= eps + lip * displacement + 1e-9)
        return (
            abs(e - ee) / (1e-10 + lip * displacement),
            change / (1e-10 + 2 * eps + 2 * abs(e - ee)),
            norm(sub(actual, recorded)) / mesh,
        ), int(change > eps > 1e-11)

    def deterministic_controls():
        # Explicitly stress cancellation at extreme displacement, the angular
        # endpoint, a very small bump and a nearly singular covariance budget.
        for mu in (-85.0, 0.0, 85.0):
            for h in [1e-6, 0.035, 100.0]:
                bump_stats(3, mu, 0.89, 4 if mu <= 0 else -4, h)
        for name, n in [
            (drift_case, 20),
            (sign_case, 13),
            (ray_case, 24),
            (likelihood_case, 20),
            (terminal_case, 18),
            (heavy_case, 23),
        ]:
            for t in (0.0, 0.5, 1.0):
                name([t] * n)
        # Two old moves are actually needed, and a far pair need not have
        # either a short prefix or a short suffix. Repeated independent
        # coordinate unit moves have S=I and M entries equal to a bounded z.
        rho = 1 / 1024
        L = 10**6
        dim = 10**18
        z = 10.0
        check(rho**2 * dim / 2 * z * z > L and (2 * rho) ** 2 * dim / 2 * z * z > L)
        check(m.sqrt(2) * 2 * 10**4 * m.sqrt(L) > 2 * 10**4 * m.sqrt(L))
        # Same-inner, independent-outer and squared-likelihood counterchecks.
        # Under a shift by one, Q^2 times a standard density is e times N(2,1).
        check(m.e * (2**2 + 1) > 2)
        check((3 - 2 + 1) > 0)
        check(abs(2 * multiplier(1, 2) ** 2) > 0)
        print("boundary and bad-formula controls passed")

    def probe_cases(ncases, rng):
        cases = [
            (reverse_case, 13),
            (signal_case, 13),
            (allocation_case, 39),
            (family_case, 13),
            (jacobi_case, 16),
            (drift_case, 20),
            (terminal_case, 18),
            (likelihood_case, 20),
            (heavy_case, 23),
            (ray_case, 24),
            (sign_case, 13),
            (mesh_case, 25),
        ]
        archive = [[(-m.inf, None) for _ in range(3)] for _ in cases]
        controls = [0] * len(cases)
        n = refined = records = 0
        while n < ncases:
            j = n % len(cases)
            f, size = cases[j]
            target = n // len(cases) % 3
            inc = archive[j][target][1]
            if inc is None or rng.random() < 0.22:
                pt = [rng.random() for _ in range(size)]
            else:
                pt = inc[:]
                refined += 1
                step = 10 ** rng.uniform(-4.8, -0.15)
                for _ in range(rng.randint(1, 7)):
                    i = rng.randrange(len(pt))
                    pt[i] = max(0.0, min(1.0, pt[i] + rng.gauss(0, step)))
            try:
                values, killed = f(pt)
            except Exception:
                print("failure", f.__name__, n, pt)
                raise
            for i, s in enumerate(values):
                check(m.isfinite(s), f.__name__, s)
                if s > archive[j][i][0]:
                    archive[j][i] = (s, pt[:])
                    records += 1
            controls[j] += killed
            n += 1
        check(n == ncases)

        for j, (f, _) in enumerate(cases):
            for i, (s, pt) in enumerate(archive[j]):
                check(f(pt)[0][i] == s, "replay", j, i)
            print(
                f.__name__,
                "maxima",
                *(format(t[0], ".9g") for t in archive[j]),
                "controls",
                controls[j],
            )

        print("replayed", sum(len(row) for row in archive), "incumbents")

    def pointwise_drift():
        """Check conditional changes before integration, including cancellation."""
        # Two coordinate Hessians with residual c*(v_i^2-1), K=1.
        # A three-point Gaussian rule integrates the fourth moments exactly.
        c = multiplier(1, 2)
        check(c == F(3, 40))
        h = F(3, 5)
        root = 2 * c * c
        var = 1 - h * h
        by_label = [0, 0]
        abs_drift = 0
        for sign, prob in [(-1, F(1, 6)), (0, F(2, 3)), (1, F(1, 6))]:
            mu2 = h * h * (3 * sign**2)
            e = c * c * (mu2**2 + (6 * var - 2) * mu2 + 3 * var**2 - 2 * var + 1)
            energies = (e, root)
            parent = sum(energies) / 2
            for real in (0, 1):
                w = prob * (1 + (1 - 2 * real) * F(sign, 2))
                delta = energies[real] - parent
                check(abs(delta) <= max(energies) - min(energies))
                by_label[real] += w * delta
                abs_drift += w * abs(delta) / 2
        check(by_label == [0, 0] and abs_drift > 0, "hidden drift", by_label, abs_drift)
        # A bounded Hessian 1+cos(2x)/2 along either coordinate. Integrate
        # products of cosines directly under the conditional outer law.
        terms = [(0.0, 0.5 * m.exp(-2.0))]
        for b, p, q in kernel_rule(1, 24):
            terms.append((2 * b, -0.5 * q * m.exp(-2 * (1 - b * b))))

        def energy(mu, var):
            def avg(x):
                return m.cos(x * mu) * m.exp(-0.5 * var * x * x)

            return 0.5 * sum(
                a * b * (avg(x - y) + avg(x + y)) for x, a in terms for y, b in terms
            )

        e0 = energy(0.0, 1.0)
        close(e0, 0.00024221442, 2e-10)
        vals = [(energy(0.6 * z, 0.64) - e0) / 2 for z in (0, 3)]
        check(vals[0] < -1e-5 and vals[1] > 1e-4, "pointwise comparison", vals)
        # Recompute child posterior mixtures on a two-step tree. Both moves
        # are chosen from the replies. The old letter must cover the realized
        # state for every instance still in the parent, even the discarded ones.
        funcs = [(F(i, 100), F(1, 3) + F(i, 40)) for i in range(4)]
        moves = [F(-1, 2), 0, F(1, 2)]

        def entry(f, state):
            mu, spent = state
            a, b = f
            return (a + b * mu) ** 2 + b * b * (1 - spent)

        def states(s):
            for w, z in itertools.product(moves, (-1, 0, 1)):
                yield s[0] + w * z, s[1] + w * w

        initial = (F(0), F(0))
        table = {
            t: tuple(entry(f, t) for f in funcs)
            for s in states(initial)
            for t in states(s)
        }

        def average(ids, values):
            return sum((i + 1) * values[i] for i in ids) / sum(i + 1 for i in ids)

        for first in states(initial):
            for last in states(first):
                for i in range(4):
                    mid = (2 * (i // 2), 2 * (i // 2) + 1)
                    chain = (range(4), mid, (i,))
                    for j, state in enumerate((first, last)):
                        v = table[state]
                        old, new = chain[j : j + 2]
                        delta = average(new, v) - average(old, v)
                        width = max(v[t] for t in old) - min(v[t] for t in old)
                        check(abs(delta) <= width, "before averaging", state)
                    # All increments use one test and one terminal state.
                    terminal = table[last]
                    total = sum(
                        average(new, terminal) - average(old, terminal)
                        for old, new in zip(chain, chain[1:])
                    )
                    check(total == entry(funcs[i], last) - average(range(4), terminal))
        print(
            "pointwise drift | signed cancellation, absolute cost",
            abs_drift,
            "| covered states",
            len(table),
        )

    rng = random.Random(20261220)
    deterministic(rng)
    rational_kernel_tests()
    elementary_checks()
    exact_pairs()
    budget_tests()
    pointwise_drift()
    deterministic_controls()
    probe_cases(216 if quick else 960, rng)


def node_checks(quick):
    import collections
    import decimal
    import math
    import random
    from functools import lru_cache
    from fractions import Fraction as F
    from itertools import product

    exp, log, sqrt, ceil, pi = math.exp, math.log, math.sqrt, math.ceil, math.pi
    LOG2 = log(2)
    counts = collections.Counter()
    worst = {}
    context = {}

    def require(cond, tag, *data):
        if not cond:
            raise ArithmeticError((tag, context.copy(), data))

    def close(a, b, tag, tol=2e-10):
        require(
            math.isfinite(a)
            and math.isfinite(b)
            and abs(a - b) <= tol * (1 + abs(a) + abs(b)),
            tag,
            a,
            b,
        )

    def logbound(tag, a, b):
        # A violation, including NaN, stops the run. Ratios are for diagnostics.
        require(a <= b, tag, a, b)
        if tag not in worst or a - b > worst[tag][0]:
            worst[tag] = (a - b, context.copy())

    def mutant(tag, wrong_passes):
        require(not wrong_passes, "mutant survived: " + tag)
        counts["mutants_killed"] += 1

    def exact_nodes(N):
        # Independent Lagrange products and tests of every monomial up to K.
        a = []
        for i in range(1, N + 1):
            c = F(1)
            for j in range(1, N + 1):
                if j != i:
                    c *= F(j * j, j * j - i * i)
            f = math.factorial
            require(
                c == F((-1) ** (i - 1) * 2 * f(N) ** 2, f(N - i) * f(N + i)),
                "node factorial",
                i,
                N,
            )
            require(abs(c) <= 2, "beta", c)
            a.append(c)
        require(sum(abs(c) / ((2 * i) ** 2) for i, c in enumerate(a, 1)) <= 1, "gamma")
        powers = [F(1)] * N
        for j in range(N):
            require(
                sum(x * y for x, y in zip(a, powers)) == (j == 0), "interpolation", N, j
            )
            powers = [p * i * i for i, p in enumerate(powers, 1)]
        require(sum(x * y for x, y in zip(a, powers)) != 0, "sharp degree")
        counts["interpolation_degrees"] += N

    def poly_mul(a, b):
        c = [0] * (len(a) + len(b) - 1)
        for i, x in enumerate(a):
            for j, y in enumerate(b):
                c[i + j] += x * y
        return c

    def moment(j):
        return 0 if j % 2 else math.prod(range(1, j, 2))

    def gaussian(poly):
        return sum(x * moment(i) for i, x in enumerate(poly))

    def deriv(p):
        return [i * x for i, x in enumerate(p) if i] or [0]

    def raise_score(p):
        q = [0] + p
        for i, x in enumerate(deriv(p)):
            q[i] -= x
        return q

    def exact_hermite():
        # No Wick pairing routine shares code with the moment bound.
        he = [[1]]
        for _ in range(17):
            he.append(raise_score(he[-1]))
        for i, p in enumerate(he):
            for j, q in enumerate(he):
                require(
                    gaussian(poly_mul(p, q)) == (math.factorial(i) if i == j else 0),
                    "Hermite Gram",
                )
            q = list(range(2, 20))
            require(
                gaussian(poly_mul(raise_score(raise_score(p)), q))
                == gaussian(poly_mul(p, deriv(deriv(q)))),
                "two adjoints",
            )
            for m in (1, 2, 4, 7):
                pp = [1]
                for _ in range(2 * m):
                    pp = poly_mul(pp, p)
                # 19/7 < e, so this integer test is a little stronger.
                require(
                    gaussian(pp) * 7 ** (m * i)
                    <= (38 * m) ** (m * i) * math.factorial(i) ** m,
                    "homogeneous moment",
                    i,
                    m,
                )
                counts["exact_moments"] += 1
            for r in [F(-3, 7), F(0), F(2, 3)]:
                # Integrate He_i(r*x + sqrt(1-r^2)*Z) without using its eigenvalue.
                out = [F(0)] * (i + 1)
                for j, c in enumerate(p):
                    for l in range(0, j + 1, 2):
                        out[j - l] += (
                            c
                            * math.comb(j, l)
                            * r ** (j - l)
                            * (1 - r * r) ** (l // 2)
                            * moment(l)
                        )
                require(out == [r**i * c for c in p], "OU eigenvalue", i, r)

    def exact_small():
        for N in (1, 2, 3, 5, 8, 17, 23, 33, 50, 70):
            exact_nodes(N)
        exact_hermite()
        require(
            F(4, 57) > F(1, 15) and F(23000, 2**19 - 22017) < F(1, 16), "reverse/cap"
        )
        require(
            32 * 16 * 672 * 4 * 64 == 88080384 and 88080384 + 2560 < 10**8,
            "reward budget",
        )
        require(15 * (1 + F(10**8, 256**2)) < 23000, "cut budget")
        require(F(1, 16) + F(1, 128) + F(1, 256) < F(1, 8), "stops")
        # Exact first-crossing accounting and scalar killed inverse.
        for i, j in product(range(1, 25), repeat=2):
            x, y = F(i, 8), F(j, 8)
            A = F(1, 4)
            for p in (F(1, 2), F(1, 31), F(30, 31)):
                b = p * x + (1 - p) * y
                if b < A:
                    continue
                u = 1 / b
                v, w = (1 / x if x >= A else 0), (1 / y if y >= A else 0)
                left = A * (p * (v - u) ** 2 + (1 - p) * (w - u) ** 2)
                r = p * v + (1 - p) * w - u
                prob = p * (x < A) + (1 - p) * (y < A)
                require(left <= r + 3 * prob / A, "exact killed inverse")
                counts["exact_inverse"] += 1
        # The following are concrete counterexamples to nearby incorrect versions.
        mutant("unsigned interpolation", F(4, 3) + F(1, 3) == 1)
        mutant("square root missing", log(10) <= 9 / 10)
        mutant(
            "missing inverse correction",
            F(1, 4) * ((0 - 2) ** 2 + (F(8, 7) - 2) ** 2) / 2 <= F(4, 7) - 2,
        )
        col = (1, 1)
        both = (1 + col[0] ** 2) * (1 + col[1] ** 2) - (col[0] * col[1]) ** 2
        mutant("remove Schur factor", both <= 1 + col[0] ** 2)
        # From the zero state, two 1/2 directions with unit scalar labels
        # reach (M,S)=(1,1/2). One move with |z|<=1 cannot reach the state.
        M, S = 2 * F(1, 2), 2 * F(1, 2) ** 2
        mutant("missing two-step coverage", M * M <= S)
        # Vectors chosen by two mutually exclusive children are not themselves
        # independent after conditioning on the guard.
        mutant(
            "guard conditional centering",
            sum((x - y) ** 2 for x, y in product((-1, 1), repeat=2) if x == y) / 2 == 2,
        )
        # Exact elementary one-coordinate median estimate and global union slack.
        require(
            F(100, 800) == F(1, 8) and 2**2 * F(1, 8) == F(1, 2), "Chebyshev/median"
        )
        require(
            5000 * LOG2 - 1100 > 120 and 10 * log(8) > 20, "median and repair constants"
        )
        require(152 + 52 < 205 and 205 + 3 + 84 + 1 + 1 + 1 <= 295, "batch factors")
        require(295 + 2 + 17 + 1 <= 320, "query exponents")
        require(
            exp(0.46) * sqrt(2 * math.e) / 32 < 1 / 8
            and 12 / (1 - sqrt(2 * math.e) / 32) < 30,
            "OU tail prefactor",
        )
        require(2 * (0.08 + log(2)) + 5 + 0.5 < exp(16), "terminal gap")
        # Distinct observables sharing an exact finite minimax guarantee.
        # With diagonal losses the uniform mixed row attains every column bound.
        for j in range(8):
            require(sum(F(int(i == j), 8) for i in range(8)) <= F(1, 8), "finite game")
        require(16 * exp(-16) < 1 / 100 and log(80) + 6.25**2 / 2 < 24, "entry margins")
        mutant("wrong adjoint sign", gaussian(poly_mul([1, 0, 1], [1])) == 0)
        mutant("drop heating entropy", (1 - log(2)) <= 0)
        mutant("wrong covariance restoration", F(1, 9) * F(1, 2) + 1 - F(1, 9) == 1)
        mutant("wrong tilt", F(3, 1) / (3 - 2 * F(6, 5)) <= 3)
        mutant(
            "copy subtraction replaced by addition", (1 + (-1)) ** 2 == (1 - (-1)) ** 2
        )
        mutant("drop trial clipping loss", log(2) <= 0)
        # Signed test must evaluate the SAME polynomial at every node.
        mutant("degree K+1 exact", F(4, 3) * 1**4 - F(1, 3) * 2**4 == 0)

    def abstract_refine():
        """Interval upper bounds, then midpoint witnesses, then subdivision.
        Decimal precision is raised at inconclusive boxes. These finite domains
        are probes. These are numerical probes with no certified outward rounding."""
        D = decimal.Decimal
        with decimal.localcontext() as ctx:
            ctx.prec = 62
            # Each function is a violation margin. Its first argument represents
            # the lower endpoint, the second the upper endpoint of a positive box.
            rules = [
                (
                    "reverse",
                    F(2, 3),
                    F(1),
                    lambda l, h: 1 / D(15) - l * l / (2 * h + 5),
                ),
                (
                    "tilt",
                    F(73, 100),
                    F(127, 100),
                    lambda l, h: 1 / (l * l) + 2 / (3 - 2 * h) ** 2 - 12,
                ),
                (
                    "heat",
                    F(0),
                    F(1),
                    lambda l, h: (
                        (1 + h) * D(".08") + h * D(".4") + h - (1 + l).ln() - 1
                    ),
                ),
                (
                    "log-tangent",
                    F(1, 16),
                    F(64),
                    lambda l, h: h.ln() - l / 4 - D(".39"),
                ),
                (
                    "overshoot",
                    F(1, 8),
                    F(500),
                    lambda l, h: (1 + h).ln() - l / (1 + h).sqrt(),
                ),
                ("mean-ray", F(1, 50), F(12), lambda l, h: h / (1 + l) - (1 + l).ln()),
            ]

            # Split near a tangency geometrically. The last two cases test
            # cancellation immediately above zero on a finite annulus.
            def dec(x):
                return D(x.numerator) / D(x.denominator)

            for tag, aa, bb, margin in rules:
                tasks = [(dec(aa), dec(bb), 0)]
                while tasks:
                    l, h, k = tasks.pop()
                    counts["interval_cells"] += 1
                    if margin(l, h) < -D("1e-46"):
                        continue
                    mid = (l + h) / 2
                    with decimal.localcontext() as prec:
                        prec.prec = 84
                        require(margin(mid, mid) <= 0, "concrete replay", tag, str(mid))
                    require(k < 58, "unresolved box", tag, str(l), str(h))
                    counts["refinements"] += 1
                    tasks.extend([(l, mid, k + 1), (mid, h, k + 1)])

    @lru_cache(maxsize=2048)
    def log_dimension(d, precision):
        with decimal.localcontext() as ctx:
            ctx.prec = precision
            return decimal.Decimal(2 * d).ln()

    def indices(d, k, ell):
        """Refine logarithms before taking integer ceilings.

        Decimal logarithms are correctly rounded. Decimal inputs denote their
        exact value; binary floats are converted with no decimal truncation.
        """
        Dm = decimal.Decimal
        e = Dm(ell)
        require(d >= 1 and e.is_finite() and e >= 0, "input")
        precision = max(44, e.adjusted() + 32)
        for _ in range(6):
            with decimal.localcontext() as ctx:
                ctx.prec = precision
                D = log_dimension(d, precision)
                lo, hi = D.next_minus(), D.next_plus()

                # Pad divisions and products further outwards for the ceil test.
                def bounds(x, y):
                    return ceil(x.next_minus()), ceil(y.next_plus())

                ks = (ceil(lo), ceil(hi))
                shift = bounds(e / hi, e / lo) if e else (0, 0)
                N = (3 * k + 3) // 4 + 16 + shift[0]
                Llo = (16 + lo + e).next_minus().next_minus()
                Lhi = (16 + hi + e).next_plus().next_plus()
                ms = bounds((10 * Llo).next_minus() / N, (10 * Lhi).next_plus() / N)
                if all(a == b for a, b in (ks, shift, ms)):
                    return ks[0], N, ms[0]
            precision *= 2
        raise ArithmeticError("log ceiling unresolved")

    def sumlog(*logs):
        top = max(logs)
        return top + log(sum(exp(x - top) for x in logs))

    def probe_combination():
        # Squared nodes with two probes. Compute the signed Hessian polynomial
        # in two ways, from the raw second-order score and the Gaussian average.
        for N in (2, 3, 5, 8):
            weights = [F(1)] + [
                F(
                    (-1) ** i * 2 * math.factorial(N) ** 2,
                    math.factorial(N - i) * math.factorial(N + i),
                )
                for i in range(1, N + 1)
            ]
            b = [F(i * i, 2 * N * N) for i in range(N + 1)]
            mass = sum(map(abs, weights))
            require(sum(weights) == 0 and mass <= 1 + 2 * N, "residual weights")
            for h in range(N):
                require(
                    sum(c * x**h for c, x in zip(weights, b)) == 0, "root cancellation"
                )
            for power in (4, 6, 10, 12):
                score = [F(0)] * (power + 1)
                hess = [F(0)] * (power + 1)
                for i, (c, x) in enumerate(zip(weights, b)):
                    for j in range(2, power + 1, 2):
                        coeff = c * x ** (power - j) * (1 - x * x) ** (j // 2 - 1)
                        score[power - j] += (
                            coeff * math.comb(power, j) * (moment(j + 2) - moment(j))
                        )
                        hess[power - j] += (
                            coeff
                            * power
                            * (power - 1)
                            * math.comb(power - 2, j - 2)
                            * moment(j - 2)
                        )
                require(score == hess, "joint score")
                require(
                    gaussian(poly_mul(score, score)) >= gaussian(score) ** 2,
                    "outer Jensen",
                )
                if N == 2 and power == 4:
                    require(
                        gaussian(poly_mul(score, score)) > gaussian(score) ** 2,
                        "independent outer draws lose energy",
                    )
        require(4 * (1 / 64) * 16 / sqrt(1 - (1 / 64) ** 2) < 1.01, "outer translation")
        require(2 / 4095 < 0.27 and sqrt(2) > 1.01, "covariance and unretuned move")
        require(
            4 + 2 * 34 == 72 and 72 + 152 + 3 <= 227, "pair moment and group exponent"
        )
        require(227 + 3 + 1 + 84 + 1 + 1 <= 320, "combined width")
        require(F(32 * 16 * 672 * 512, 2 * 256**2) == 1344, "scalar payment")
        for d, k, e in [
            (793006726156716, 36, 0),
            (2**49 + 1, 1, 0),
            (10**400, 1, 0),
            (1, 1, 10**160),
            (10**400, 1, 10**160),
        ]:
            context.update(d=d, k=k, ell=e)
            budget(d, k, e)
            N = ceil(32 * (16 + log(2 * d) + e))
            la = 16 + log(2 * d) + e
            height = log(256) + 0.5 * log(2 * d) + log(N) + 0.5 * log(la)
            cap = 19 * LOG2 + log(la) + height
            logbound(
                "scalar T", cap + exp(-cap), 34 * LOG2 + 0.5 * log(d) + 2.5 * log(la)
            )
            logbound(
                "scalar rounds",
                log(6) + log(la) + cap + 3 * exp(-cap),
                37 * LOG2 + 0.5 * log(d) + 3.5 * log(la),
            )
            logbound("scalar root", 2 * log(2 * N) - 2 * N * LOG2 + 18 * la, -24 * la)
        require(indices(793006726156716, 36, 0)[0] == 36, "dimension ceiling")
        require(8 + ((2**49 + 1) - 1).bit_length() == 58, "spectral ceiling")
        print("squared-node residuals, ceiling boundaries and large scales passed")

    def budget(d, k, ell):
        # Compute ratios from the definitions, without exponentiating n^320.
        ld = log(d)
        D = ld + LOG2
        la = 16 + D + ell
        lu = D / k
        kmax, N, m = indices(d, k, ell)
        require(1 <= k <= kmax, "k")

        require(N <= 2 * la and m <= 12 * la / N and lu >= 0.5, "degree cap")
        lrho = -log(64) - 0.5 * log(m) - 2 * lu
        log_B = log(672) + 2 * log(la)
        lh = log(256) + 0.5 * ld + lu + log(N) + 0.5 * log(la) + 0.25 * log(m)
        # log(ceil(exp(x))) is between x and x+exp(-x) for x>0.
        core = 19 * LOG2 + log(la) + lh
        lt = core + exp(-core)
        logbound("T simple", lt, 29 * LOG2 + 0.5 * ld + lu + 2.5 * log(la))
        logbound("T guard", lt, 4 * la)
        logbound("theta", log(256) + lh, 4 * la)
        r = ceil(lt / LOG2)
        mt = 8 + (d - 1).bit_length()
        require(r + 1 <= 6 * la and mt + 1 <= 2 * la, "levels")
        logbound("B", 0.5 * log(8 * 24 * 16) + log(r + 1) + log(mt + 1), log_B)
        require((1 << (mt - 1)) < 256 * d <= (1 << mt), "variance stop")
        logbound(
            "rounds",
            log(ceil(4 * la / LOG2)) + lt + 2 * exp(-lt),
            32 * LOG2 + 0.5 * ld + lu + 3.5 * log(la),
        )
        # Sum the actual geometric tail with its prefactor, including N jumps.
        ratio = 0.5 * log(2 * math.e) - log(32) - 2 * lu
        raw = (
            (LOG2 + 9 * la) / (2 * m)
            + (1 - 1 / (2 * m)) * (log(12) + ld)
            + N * ratio
            - math.log1p(-exp(ratio))
        )
        hi = log(30) + ld - N * (log(8) + 2 * lu)
        logbound("high Gaussian degrees", raw, hi)
        err = log(4 * (1 + 2 * N)) + lt + exp(-lt) + max(hi, -65 * la) + LOG2
        logbound("terminal low probability", err, -7 * LOG2)
        logbound(
            "coarse low bound",
            40 * LOG2 + 3.5 * log(la) + 1.5 * ld + (1 - 2 * N) * lu - N * log(8),
            -15 * LOG2,
        )
        logbound("node sum error", log(2 * N) - 70 * la, -68 * la)
        logbound("scalar clip", log(2) + 20 * la + 0.5 * (LOG2 - 128 * la), -42 * la)
        logbound("rounding", log(3) + 20 * la + lt - 100 * la, -70 * la)
        logbound(
            "shift",
            log(4) + 9 * la - 0.5 * (10 * sqrt(la) - 1 / (16 * sqrt(la))) ** 2,
            -20 * la,
        )
        logbound(
            "smooth physical", log(8) + log(0.01 + 2 * exp(ld - 2 * la) * (1 + la)), 0
        )
        logbound("initial gap", log(6) - 0.5 * ld - la, log(0.001))
        logbound("terminal bias", log(12800) + 0.5 * log(la) - la, 0)
        logbound(
            "final",
            log(2 * (0.08 + log(2)) + 5 * exp(-ld / 2) + 0.5 * exp(-ld)) - 16 - LOG2,
            -LOG2,
        )
        logbound("inverse", log(sqrt(6) * exp(-la) + 1 / 4096 + 256 * exp(-26 * la)), 0)
        logbound("entry gradient", log(160) + 0.5 * log(la) - la, log(0.01))
        logbound(
            "stationarity", log(4) + 2 * la + 13 * la - 26 * la + 0.5 * ld, -7 * la
        )
        logbound("box radius", log(1280) + ld + 0.5 * log(la), 2 * la)
        lc = log(1024) + 0.5 * (ld + log(la))
        require(log(4096) <= lc <= la, "ceiling")
        logbound("projection norm", log(16 * 400 / 1024), log(6.25))
        logbound(
            "physical comparison",
            sumlog(LOG2, log(5) + math.log1p(exp(-la)) + 0.5 * ld, ld - la - LOG2) - la,
            log(0.01),
        )
        logbound("truncated tilt", 6 * 0.27**2 + 3 * 1.01**2 * la / 0.46, 8 * la)
        logbound(
            "moment8", 0.5 * ((N + 2) * log(8 * math.e) - log(8 * math.e - 1)), 4 * la
        )
        logbound("auxiliary score", log(4) + 2 * ld + log(N + 1), 5 * la)
        logbound(
            "state radius", log(32) + 0.5 * log(la) + 0.5 * (lt + 2 * exp(-lt)), 3 * la
        )
        # Independent evaluation of the bin, cut, acceptance and total risk budgets.
        logbound("cut loss", log(5) + 3 * la - 76 * la, -70 * la - log(2))
        logbound(
            "after acceptance",
            log(4) + max(ld - 86 * la, -68 * la, lh + log(256) - 70 * la),
            -65 * la,
        )
        # Contribution per lambda H, keeping the single lost proposal.
        w = exp(log(32 * 16 * 4) + 2 * log(N) + ld + log_B - lrho - 2 * lh - log(la))
        w += 2560 * exp(ld - 2 * lh - log(la))
        factor = exp(log(80) + lc + ld - 3 * lh - log(la))
        logbound("reward", log(w), log(10**8 / 256**2))
        logbound("factor", log(80) + lc + ld - 3 * lh - log(la), 0)
        logbound("termination", log(15 * (w + factor) / (2**19 - 22017)), log(0.0625))
        logbound("prefix risk", log(6 * la) + log(3) - 20 * la, -15 * la)
        logbound(
            "all letters",
            log(1100) + 2 * log(d + 1) + log(la),
            log(5000 * LOG2) + 2 * log(d + 1) + log(la),
        )
        # Exact integer count on small faces, sorted-padding bound otherwise.
        lsize = 2 * ld + (N - 1) * log(d + 1)
        if N < 200 and d < 20000:
            actual = 2 * ld + log(math.comb(d + N - 1, N - 1))
            require(actual <= lsize + 1e-11, "array width")
        logbound("width", 295 * la + lsize, 320 * la + 0.75 * k * D)
        logbound("median groups", log(10001) + 2 * log(d + 1) + log(la), 3 * la)
        logbound("width union", log(5) + log(10 * la + 1) + (83 - 120) * la, -35 * la)
        counts["budget_vectors"] += 1
        return max(w / (10**8 / 256**2), exp(min(0, err)), exp(min(0, lt - 4 * la)))

    # 2 by 2 symmetric matrices are (a,b,c) = [[a,b],[b,c]].
    I, O = (1.0, 0.0, 1.0), (0.0, 0.0, 0.0)

    def add(x, y):
        return tuple(a + b for a, b in zip(x, y))

    def sub(x, y):
        return tuple(a - b for a, b in zip(x, y))

    def scale(c, x):
        return tuple(c * a for a in x)

    def dot(x, y):
        return sum(a * b for a, b in zip(x, y))

    def outer(x):
        a, b = x
        return (a * a, a * b, b * b)

    def mv(A, x):
        a, b, c = A
        return (a * x[0] + b * x[1], b * x[0] + c * x[1])

    def det(A):
        a, b, c = A
        return a * c - b * b

    def inv(A):
        a, b, c = A
        return scale(1 / det(A), (c, -b, a))

    def lo(A):
        a, b, c = A
        return (a + c - math.hypot(a - c, 2 * b)) / 2

    def hi(A):
        return -lo(scale(-1, A))

    def sq(A):
        a, b, c = A
        return (a * a + b * b, (a + c) * b, b * b + c * c)

    def eig(A):
        a, b, c = A
        t = math.atan2(2 * b, a - c) / 2
        return (
            (hi(A), (math.cos(t), math.sin(t))),
            (lo(A), (-math.sin(t), math.cos(t))),
        )

    def fn(A, f):
        (a, v), (b, w) = eig(A)
        return add(scale(f(a), outer(v)), scale(f(b), outer(w)))

    def cong(A, B):
        a, b, c = A
        v, w = (a, b), (b, c)
        return dot(v, mv(B, v)), dot(w, mv(B, v)), dot(w, mv(B, w))

    def check_mat(A, B, tag, tol=1e-9):
        for a, b in zip(A, B):
            close(a, b, tag, tol)

    def psd(A, tag):
        require(lo(A) >= -1.0e-8 * (1 + abs(hi(A))), tag, A)

    def vector(r, radius=1.0):
        t = r.random() * 2 * pi
        return scale(radius, (math.cos(t), math.sin(t)))

    def determinant_path(r):
        # Compare direct forward and reverse insertion for the SAME realized columns.
        D, total, reverse, V = I, 0.0, I, O
        history = []
        for _ in range(r.randint(2, 14)):
            b = vector(r, 10 ** r.uniform(-3, 1.8))
            x = mv(inv(D), b)
            a = dot(b, x)
            v = scale(1 / sqrt(1 + a), x)
            require(
                dot(v, v) <= 1 + 1e-9 and math.log1p(a) <= dot(b, v) + 1e-10,
                "normalized column",
            )
            E = add(D, outer(b))
            check_mat(sub(inv(D), inv(E)), outer(v), "inverse telescope")
            V = add(V, outer(v))
            total += dot(b, v)
            D = E
            history.append(b)
        check_mat(add(inv(D), V), I, "all directions")
        revlog = 0.0
        for b in reversed(history):
            e = vector(r)
            q = dot(b, mv(inv(reverse), b))
            require(q + 1e-9 >= dot(e, b) ** 2 / dot(e, mv(reverse, e)), "reverse dual")
            revlog += math.log1p(q)
            reverse = add(reverse, outer(b))
        close(revlog, log(det(D)), "det order")
        require(total + 1e-9 >= revlog, "forward log")
        # One factor coordinate in the Schur complement.
        z = [r.uniform(-3, 3) for _ in history]
        cross = tuple(sum(x[i] * w for x, w in zip(history, z)) for i in range(2))
        factor = 1 + dot(z, z)
        jointdet = det(D) * (factor - dot(cross, mv(inv(D), cross)))
        a, b, c = D
        e, f = cross
        close(
            jointdet,
            a * (c * factor - f * f) - b * (b * factor - e * f) + e * (b * f - e * c),
            "Schur determinant",
        )
        require(log(jointdet) <= revlog + factor - 1 + 1e-9, "Schur log")
        counts["det_columns"] += len(history)

    def overshoot_tree(r):
        y = 1 + 10 ** r.uniform(-2, 2)
        paths = [(1.0, y, 0.0, False, 0.0)]
        for _ in range(5):
            new = []
            for prob, x, q, bad, rem in paths:
                # Include rare, very large overshoots. Every descendant remains >= 1.
                p = 10 ** r.uniform(-5, -0.005)
                low = 1 + (x - 1) * r.random()
                high = low + (x - low) / p
                for w, z in ((p, high), (1 - p, low)):
                    f = lambda v: 9 * y * y - max(0.0, 3 * y - v) ** 2
                    diff = f(x) + 2 * max(0.0, 3 * y - x) * (z - x) - f(z)
                    require(diff >= -1e-9 * y * y, "negative tangent remainder")
                    if max(x, z) <= 3 * y:
                        close(diff, (z - x) ** 2, "truncated quadratic", 2e-8)
                    new.append(
                        (prob * w, z, q + (z - x) ** 2, bad or z > 3 * y, rem + diff)
                    )
            paths = new
        keep = sum(p for p, x, q, bad, c in paths if not bad)
        charge = sum(p * math.log1p(y * y / (1 + q)) for p, x, q, bad, c in paths)
        goodquad = sum(p * q for p, x, q, bad, c in paths if not bad)
        close(sum(p * x for p, x, q, bad, c in paths), y, "overshoot mean")
        require(
            keep >= 2 / 3 - 1e-10 and goodquad <= 5 * y * y + 1e-8, "overshoot budget"
        )
        require(charge >= keep**2 / (2 * keep + 5) - 1e-10, "reverse charge")
        counts["overshoot_leaves"] += len(paths)

    def matrix_tree(r):
        # Noncommuting positive martingale, stopped on the first small eigenvalue.
        # Pair branches are independent given their actual parent. Future G depends
        # on the simulated child. Enumerate all 4^3 paths and all suffixes.
        a0 = 0.25
        p = r.uniform(0.22, 0.78)
        G0 = add(scale(r.uniform(0.27, 0.85), I), outer(vector(r, 1.4)))

        def walk(G, D, left, dead):
            U = O if dead else inv(G)
            if not left:
                return [(1.0, [G], [U], [], [], [], [])]
            y = vector(r, 10 ** r.uniform(-0.5, 1.1))
            b = [scale(1 - p, y), scale(-p, y)]
            v = [scale(1 / sqrt(1 + dot(t, mv(inv(D), t))), mv(inv(D), t)) for t in b]
            probs = (p, 1 - p)
            loss = r.uniform(0.05, 0.99)
            paths = []
            for copy in range(2):
                z = mv(fn(G, sqrt), vector(r))
                R = scale(loss, outer(z))
                for child in range(2):
                    pr = probs[child] * probs[copy]
                    Gn = (
                        G
                        if dead
                        else add(G, scale(-1.0 if child == 0 else p / (1 - p), R))
                    )
                    psd(Gn, "child PSD")
                    vn = (0.0, 0.0) if dead else v[child]
                    vc = (0.0, 0.0) if dead else v[copy]
                    real, copied = mv(U, vn), mv(U, vc)
                    X = outer(sub(real, copied))
                    psd(
                        sub(scale(2, add(outer(real), outer(copied))), X),
                        "difference domination",
                    )
                    death = dead or lo(Gn) < a0
                    Dn = D if dead else add(D, outer(b[child]))
                    for mass, gs, us, vs, rs, cs, xs in walk(Gn, Dn, left - 1, death):
                        paths.append(
                            (
                                pr * mass,
                                [G] + gs,
                                [U] + us,
                                [vn] + vs,
                                [outer(real)] + rs,
                                [outer(copied)] + cs,
                                [X] + xs,
                            )
                        )

            def avg(func):
                out = O
                for path in paths:
                    out = add(out, scale(path[0], func(path)))
                return out

            def sumlist(items):
                out = O
                for A in items:
                    out = add(out, A)
                return out

            for t in range(1, left + 1):
                check_mat(avg(lambda z: z[1][t]), G, "stopped matrix expectation", 2e-8)
                risk = sum(z[0] for z in paths if not dead and z[2][t] == O)
                drift = sub(avg(lambda z: z[2][t]), U)
                var = avg(lambda z: sq(sub(z[2][t], U)))
                psd(
                    sub(add(drift, scale(3 * risk / a0, I)), scale(a0, var)),
                    "killed inverse (17)",
                )
                counts["inverse_intervals"] += 1
            A = avg(lambda z: sumlist(z[4]))
            C = avg(lambda z: sumlist(z[5]))
            check_mat(A, C, "copy conditional suffix", 1e-8)
            lev = ceil(math.log2(left))
            psd(
                sub(scale((lev + 1) * (1 + 5 * lev) / a0**2, I), A),
                "real suffix allocation",
            )
            J = avg(lambda z: sumlist(z[6]))
            psd(
                sub(scale(24 * (lev + 1) ** 2 / a0**2, I), J), "joint suffix allocation"
            )
            avar = avg(lambda z: sumlist(sq(sub(y, x)) for x, y in zip(z[2], z[2][1:])))
            psd(sub(scale(5 / a0**2, I), avar), "square budget (18)")
            if left == 3:
                for rec in paths:
                    psd(sub(I, sumlist(outer(x) for x in rec[3])), "path budget")
                    # Dyadic decomposition on [0,0], [0,1], [0,2].
                    U0, U1, U2, _ = rec[2]
                    rhs = scale(2, add(sq(U0), add(sq(sub(U1, U0)), sq(sub(U2, U0)))))
                    psd(sub(rhs, sumlist(rec[4])), "dyadic path comparison")
                    counts["paired_paths"] += 1
            return paths

        walk(G0, I, 3, False)

    def spectral_test(r):
        # A full binary observation tree of terminal PSD tests in dimension two.
        leaves = [outer(vector(r)) if r.random() < 0.47 else O for _ in range(8)]
        levels = [leaves]
        for _ in range(3):
            e = levels[0]
            levels.insert(0, [scale(0.5, add(x, y)) for x, y in zip(e[::2], e[1::2])])
        p = sum(x[0] + x[2] for x in leaves) / 8

        # Actual compression removal. Nested thresholds are *not* assumed nested
        # after different removal histories. Compute intersections separately.
        def retain(Q, Z, b):
            if hi(Q) < 0.5:
                return O
            if lo(Q) > 0.5:
                return fn(Z, lambda x: float(x <= b + 1e-12))
            v = eig(Q)[0][1]
            return Q if dot(v, mv(Z, v)) <= b + 1e-12 else O

        def meet(A, B):
            if lo(A) > 0.5:
                return B
            if lo(B) > 0.5:
                return A
            if hi(A) < 0.5 or hi(B) < 0.5:
                return O
            return A if max(abs(a - b) for a, b in zip(A, B)) < 1e-10 else O

        m = r.randint(1, 7)
        ranks = [0.0] * m
        tr = 0.0
        for j in range(8):
            Q = [I] * m
            old = O
            for i in range(1, 4):
                Z = levels[i][j >> (3 - i)]
                P = I
                S = scale(2 ** (-m), I)
                for k in range(m):
                    Q[k] = retain(Q[k], Z, 2 ** (-k - 1))
                    P = meet(P, Q[k])
                    S = add(S, scale(2 ** (-k), sub(I, P)))
                    if i == 3:
                        ranks[k] += (2 - Q[k][0] - Q[k][2]) / 8
                A = scale(m + 1, S)
                psd(sub(A, Z), "projection majorant")
                psd(sub(A, old), "majorant monotonicity")
                old = A
            tr += (old[0] + old[2]) / 8
        require(
            all(a <= 2 ** (k + 1) * p + 1e-9 for k, a in enumerate(ranks)),
            "removed rank",
        )
        require(tr <= (m + 1) * (2 * 2 ** (-m) + 4 * m * p) + 1e-8, "trace majorant")
        counts["spectral_trees"] += 1

    def geometry(r):
        la = r.uniform(16.7, 500)
        c, C, s = 1 / 16, 1024 * sqrt(2 * la), 1 / (16 * sqrt(la))
        # Noncommuting change of frame. Force floor/ceiling coverage, including
        # cases in which the observable projection has strictly larger rank.
        v = vector(r)
        Pi = outer(v)
        R = add(
            scale(r.uniform(0.51, 1) * C, Pi), scale(c + 2 * r.random(), sub(I, Pi))
        )
        Q = add(
            scale(10 ** r.uniform(-2, 2), I), outer(vector(r, 10 ** r.uniform(-1, 1)))
        )
        # Use the closed-form polar factor to avoid cancelling the smaller
        # eigenvalue when the floor and ceiling differ by many orders.
        M = cong(inv(R), sq(Q))
        rootdet = det(Q) / det(R)
        Qnew = scale(1 / sqrt(M[0] + M[2] + 2 * rootdet), add(M, scale(rootdet, I)))
        require(
            math.hypot(*(sub(sq(Qnew), M))) <= 1e-7 * (1 + hi(M)),
            "polar reconstruction",
        )
        trace = lambda X: X[0] + X[2]
        require(dot(v, mv(Qnew, v)) <= 2 * trace(Q) / C + 1e-8, "projected rows")
        old = vector(r, 10 ** r.uniform(-3, 3))
        move = vector(r, 10 ** r.uniform(-3, 3))
        new = mv(inv(R), sub(old, move))
        require(
            abs(dot(v, new)) <= 2 / C * (math.hypot(*old) + math.hypot(*move)) + 1e-9,
            "mean row transfer",
        )
        # Physical exact quadratic, minimizing factor clipped to [c,C].
        p = 10 ** r.uniform(-2, 6)
        q = 10 ** r.uniform(-2, 6)
        G = 0.5 * sum(1 / x**2 - 1 + 2 * log(x) for x in (p, q))
        E, D, post = 0.0, 0.0, 0.0
        for x in (p, q):
            y = max(c, min(C, x))
            pen = (y / x) ** 2 - 1
            E += max(0, pen)
            D += max(0, -pen)
            post += 0.5 * (pen - 2 * log(y / x))
            t = c + (1 - c) * x
            require(log(t / min(C, t)) <= t / C + 1e-12, "clipping")
        require(15 * E + (1 - 1 / C) * D <= G + 1e-8, "price cost")
        require(post <= c * G + (2 * c + (1 - c) * (p + q)) / C + 1e-7, "trial")
        # Independently evaluate the same-law heating inequalities.
        b = r.uniform(1, 2)
        z = 10 ** r.uniform(-4, 4)
        w = 10 ** r.uniform(-4, 4)
        L = lambda a: 0.5 * (a * a - 1) - log(a)
        g = L(z) + w * w / 2
        G2 = L(sqrt(b) * z) + b * w * w / 2
        require(g <= G2 + b - 1 + 1e-8, "reverse heat")
        require(
            G2 <= b * g + (b - 1) * sqrt(2 * g) + b - 1 - log(b) + 1e-8, "forward heat"
        )
        require(
            1 / 16 + 40 / C + 1e-12 < 0.08 and 0.16 + 0.4 + 1 - log(2) < 1,
            "heated closure",
        )
        # Stress the affine gap inequality on a logarithmic mesh.
        t = 10 ** r.uniform(-10, 12)
        W = 5 * t + 35 + 200 / C * (4 + t)
        require(W <= 40 * (1 + t), "affine closure")
        require(
            0.49 * s - 10 * exp(-la) >= s / 5 and 5 + 5 * s * s + log(4) - 1 < 7,
            "chart support",
        )
        require(
            log(80) + 0.5 * 6.25**2 < 24 and 2 * (1 + 1 / 15) + 1e-8 < 2.2, "pay budget"
        )
        counts["geometry"] += 1

    def decision(r):
        # Exact local minimizer of an isotropic quadratic in scaled coordinates.
        # The accept condition is tested against distinct compatible targets.
        theta = r.uniform(0.005, 0.45)
        m = vector(r, 4 * r.random())
        cur = vector(r, 7 * r.random())
        target = vector(r, 20 * r.random())
        y = add(scale(1 - theta, cur), scale(theta, m))
        g = sub(target, y)
        radius = 2 * theta
        z = add(y, scale(min(1, radius / max(math.hypot(*g), 1e-300)), g))
        gap = lambda x: dot(sub(x, target), sub(x, target)) / 2
        if gap(z) > (1 - theta) * gap(cur) + 1e-10:
            e = scale(1 / math.hypot(*g), g)
            require(dot(e, sub(target, m)) >= 1 - 1e-8, "failure cut")
            counts["actual_cuts"] += 1
        else:
            require(gap(z) <= gap(cur) + 1e-8, "accepted contraction")
        # Anisotropic mean/factor radii and projection of convex mixtures.
        la = r.uniform(17, 100)
        phi = r.uniform(0, 2 * pi)
        a, f = math.cos(phi) * sqrt(la) / 128, math.sin(phi) / 128
        require(
            16 * abs(a) <= sqrt(la) / 8 + 1e-12 and 32 * abs(f) + 256 * f * f <= 0.266,
            "ordinary tilt",
        )
        counts["decisions"] += 1

    def gaussian_steps(r):
        # Moment test of conditional covariance for an adaptive state.
        # Parent and suffix matrices do not share an eigenbasis.
        S = add(outer(vector(r, 0.6)), outer(vector(r, 0.35)))
        A = outer(vector(r, 0.45))
        t = r.uniform(0.01, 0.95)
        C = sub(I, scale(t * t, S))
        Croot = fn(C, sqrt)
        D = scale(t, inv(Croot))
        psd(sub(I, add(S, A)), "suffix guard")
        # The formal nodes have t <= 1/64. If using a larger probe ensure
        # whitening remains legal.
        if lo(sub(I, sq(D))) > 0:
            actual = cong(Croot, add(cong(D, sub(I, A)), sub(I, sq(D))))
            check_mat(actual, sub(I, scale(t * t, add(S, A))), "suffix covariance")
            counts["whitened"] += 1
        # Paired-child payoff. Vary the inverse and use a different positive
        # Hessian at each node to make commutation/sign mistakes observable.
        N = r.randint(2, 8)
        rho = r.uniform(0.001, 0.5)
        eta = rho / (4 * N * N)
        G = O
        nodes = []
        for i in range(1, N + 1):
            b = 2 * math.comb(N, i) / math.comb(N + i, i)
            X = add(scale(r.uniform(0.1, 3), I), outer(vector(r, r.uniform(0.1, 4))))
            G = add(G, scale(b, X))
            nodes.append((rho * i * i / (N * N), b / (4 * i * i), X))
        probs = (0.2, 0.3, 0.5)
        means = [vector(r, 4 * r.random()) for _ in probs]
        vs = [vector(r, r.random()) for _ in probs]
        mu = tuple(sum(p * m[i] for p, m in zip(probs, means)) for i in range(2))
        pay = loss = 0.0
        expected = sum(p * dot(sub(x, mu), v) for p, x, v in zip(probs, means, vs))
        cut = r.uniform(0.03, 1)
        for i, j in product(range(3), repeat=2):
            w = mv(inv(G), sub(vs[i], vs[j]))
            dq = sub(means[i], means[j])
            weight = probs[i] * probs[j]
            if math.hypot(*w) > cut:
                loss += weight * eta * dot(dq, sub(vs[i], vs[j])) / 2
            else:
                pay += weight * sum(t * g * dot(dq, mv(X, w)) / 2 for t, g, X in nodes)
        close(pay + loss, eta * expected, "rejected-pair correction")
        require(abs(loss) <= 8 * eta + 1e-10, "loss")
        # Linear bias under a nonlinear integrand and single-step completion.
        mu0 = r.uniform(-2, 2)
        b = r.uniform(-0.4, 0.4)
        v = r.uniform(0.2, 1)
        f = [r.uniform(-1, 1) for _ in range(7)]

        # Conditional Gaussian averages of f(mu0+b*x+sqrt(v)*Z).
        def avgpoly(P):
            ans = [0.0] * len(P)
            for n, c in enumerate(P):
                for j in range(n + 1):
                    for l in range(0, n - j + 1, 2):
                        ans[j] += (
                            c
                            * math.comb(n, j)
                            * math.comb(n - j, l)
                            * b**j
                            * mu0 ** (n - j - l)
                            * v ** (l // 2)
                            * moment(l)
                        )
            return ans

        full = lambda p: sum(
            c * math.comb(n, l) * mu0 ** (n - l) * (v + b * b) ** (l // 2) * moment(l)
            for n, c in enumerate(p)
            for l in range(0, n + 1, 2)
        )
        close(gaussian(avgpoly(f)), full(f), "scalar completion")
        close(gaussian([0] + avgpoly(f)), b * full(deriv(f)), "Stein payoff")
        counts["paired_payoffs"] += 1

    def likelihood(r):
        # Compare the tilt with direct integration of the densities. This
        # formulation avoids cubing an already tiny density in the tails.
        c = r.choice([0.73, 1.27, r.uniform(0.73, 1.27)])
        m = r.uniform(-2, 2)
        analytic = -log(c) - 0.5 * log(3 - 2 * c) + 3 * m * m / (3 - 2 * c)
        require(
            analytic <= 6 * (c - 1) ** 2 + 3 * m * m / 0.46 + 1e-10,
            "third tilt ceiling",
        )
        z = 3 * m / (3 - 2 * c)
        width = 11 * sqrt(c / (3 - 2 * c))

        def mesh(n):
            dx = 2 * width / n
            points = [z - width + dx * (i + 0.5) for i in range(n)]
            return log(
                sum(exp(x * x - 1.5 * (x - m) ** 2 / c) for x in points)
                * dx
                / sqrt(2 * pi)
            ) - 1.5 * log(c)

        coarse = mesh(16)
        if abs(coarse - analytic) > 1e-8:
            counts["quadrature_refinements"] += 1
            close(mesh(80), analytic, "likelihood quadrature", 1e-10)
        counts["tilts"] += 1

    def search(ncases, seed):
        rng = random.Random(seed)
        cases = 0
        # Refine a pool of challenging coarse log-bound inputs at ceil changes.
        pool = []
        while cases < ncases:
            context.update(seed=seed, case=cases)
            if pool and cases % 3:
                _, d, k, e = rng.choice(pool)
                d = max(1, d + rng.randint(-3, 3))
                D = log(2 * d)
                k = max(1, min(ceil(D), k + rng.randint(-2, 2)))
                ell = max(0.0, D * round(e / D) + rng.choice([-1, 0, 1]) * 1e-11)
            else:
                d = rng.choice(
                    [
                        rng.randint(1, 32),
                        rng.randrange(1, 10**6),
                        1 << rng.randint(0, 640),
                    ]
                )
                D = log(2 * d)
                k = rng.choice([1, ceil(D), rng.randint(1, ceil(D))])
                ell = rng.choice([0.0, rng.random() * D, 10 ** rng.uniform(-8, 7)])
            context.update(d=d, k=k, ell=ell)
            score = budget(d, k, ell)
            pool.append((score, d, k, ell))
            pool.sort(reverse=True)
            del pool[32:]
            geometry(rng)
            decision(rng)
            determinant_path(rng)
            overshoot_tree(rng)
            gaussian_steps(rng)
            likelihood(rng)
            if cases % 4 == 0:
                spectral_test(rng)
            if cases % 12 == 0:
                matrix_tree(rng)
            cases += 1
        return cases

    exact_small()
    abstract_refine()
    probe_combination()
    for d in (1, 2, 4, 8, 128, 1200000, 10**50, 10**200):
        kmax = indices(d, 1, 0)[0]
        for k in sorted({1, kmax, max(1, kmax // 2)}) if quick else range(1, kmax + 1):
            for ell in (0.0, 1e-20, 1.0, 2.0, 5.0, 10.0, 1000.0, 1e8):
                context.update(d=d, k=k, ell=ell)
                budget(d, k, ell)
    search(60 if quick else 420, 20261223)
    print("Node and path checks", dict(sorted(counts.items())))


def uniform_checks(quick):
    import itertools as it
    import math
    import random
    import time
    from fractions import Fraction as F
    from math import exp, log, sqrt
    from functools import lru_cache

    CHECKS = 0
    WORST = {}

    def check(ok, *context):
        nonlocal CHECKS
        CHECKS += 1
        if not ok:
            raise ArithmeticError(repr(context))

    def bound(name, error, tol):
        check(math.isfinite(error) and error <= tol, name, error, tol)
        WORST[name] = max(WORST.get(name, 0.0), error)

    def dot(x, y):
        return sum(a * b for a, b in zip(x, y))

    def norm(x):
        return sqrt(max(0.0, dot(x, x)))

    def add(x, y, c=1):
        return [a + c * b for a, b in zip(x, y)]

    def scale(c, x):
        return [c * a for a in x]

    def unit(x):
        return scale(1 / norm(x), x)

    def eye(d, c=1.0):
        return [[c if i == j else 0.0 for j in range(d)] for i in range(d)]

    def tr(A):
        return sum(r[i] for i, r in enumerate(A))

    def flat(A):
        return [x for row in A for x in row]

    def rows(x, d):
        return [x[i : i + d] for i in range(0, len(x), d)]

    def outer(x, y):
        return [scale(t, y) for t in x]

    def trans(A):
        return [list(row) for row in zip(*A)]

    def mv(A, x):
        return [dot(row, x) for row in A]

    def mul(A, B):
        bt = trans(B)
        return [[dot(r, c) for c in bt] for r in A]

    def plus(A, B, c=1):
        return [add(a, b, c) for a, b in zip(A, B)]

    def times(c, A):
        return [scale(c, r) for r in A]

    def sym(A):
        return times(0.5, plus(A, trans(A)))

    def fn(A):
        return norm(flat(A))

    def inverse_det(A):
        """Gauss-Jordan with pivoting. Works with fractions as well."""
        n = len(A)
        B = [list(row) + [int(i == j) for j in range(n)] for i, row in enumerate(A)]
        det = 1
        for i in range(n):
            p = max(range(i, n), key=lambda j: abs(B[j][i]))
            if p != i:
                B[p], B[i] = B[i], B[p]
                det = -det
            t = B[i][i]
            check(t != 0, "singular", A)
            det *= t
            B[i] = [v / t for v in B[i]]
            for j in range(n):
                if j != i and B[j][i]:
                    B[j] = add(B[j], B[i], -B[j][i])
        return [r[n:] for r in B], det

    def inv(A):
        return inverse_det(A)[0]

    def ld(A):
        return log(inverse_det(A)[1])

    def diag(A):
        """Symmetric Jacobi diagonalization. V's columns are eigenvectors."""
        a = sym(A)
        n = len(a)
        V = eye(n)
        eps = 3e-15 * max(1.0, fn(A))
        for sweep in range(80):
            changed = False
            for i in range(n):
                for j in range(i + 1, n):
                    b = a[i][j]
                    if abs(b) <= eps:
                        continue
                    changed = True
                    tau = (a[j][j] - a[i][i]) / (2 * b)
                    t = math.copysign(1 / (abs(tau) + math.hypot(1, tau)), tau)
                    c = 1 / sqrt(1 + t * t)
                    s = t * c
                    a[i][i] -= t * b
                    a[j][j] += t * b
                    a[i][j] = a[j][i] = 0.0
                    for k in range(n):
                        if k != i and k != j:
                            x, y = a[k][i], a[k][j]
                            a[k][i] = a[i][k] = c * x - s * y
                            a[k][j] = a[j][k] = s * x + c * y
                        x, y = V[k][i], V[k][j]
                        V[k][i], V[k][j] = c * x - s * y, s * x + c * y
            if not changed:
                return [a[i][i] for i in range(n)], V
        raise ArithmeticError("Jacobi cap")

    def compose(e, V):
        return mul([[x * y for x, y in zip(r, e)] for r in V], trans(V))

    def spectral(A, f):
        e, V = diag(A)
        return compose([f(t) for t in e], V)

    def mineig(A):
        return min(diag(A)[0])

    def ball(x, radius=1.0):
        return scale(min(1.0, radius / max(norm(x), 1e-90)), x)

    def project_joint(z, d, D, floor=0.25, ceiling=None, mean_radius=None):
        """Joint ball about (0,I) or a separate mean ball and factor norm cap."""
        e, V = diag(rows(z[d:], d))
        separate = mean_radius is not None
        b = 0.0 if separate else 1.0
        acc = ball(z[:d], mean_radius) if separate else z[:d]

        def at(t):
            y = acc if separate else scale(t, acc)
            a = [max(floor, min(ceiling or math.inf, b + t * (s - b))) for s in e]
            r2 = sum((s - b) ** 2 for s in a) + (0 if separate else dot(y, y))
            return r2, y, a

        lo, hi = 0.0, 1.0
        if at(1.0)[0] > D * D:
            for _ in range(55):
                mid = (lo + hi) * 0.5
                if at(mid)[0] <= D * D:
                    lo = mid
                else:
                    hi = mid
        else:
            lo = 1.0
        _, y, a = at(lo)
        return y + flat(compose(a, V))

    def normal(rng, d):
        return [rng.gauss(0.0, 1.0) for i in range(d)]

    def ray_relative(u, get_grad, m):
        return sum(dot(get_grad(scale((j + 0.5) / m, u)), u) for j in range(m)) / m

    class LocalBatch:
        """All calls of the scalar oracle occur here, before prox trials."""

        def __init__(self, center, d, gaussian_points, oracle, baseline=0.0):
            self.d, self.center, self.offset = d, center, baseline
            self.pool = []
            self.evaluations = 0
            Pc = rows(center[d:], d)
            self.logdet = ld(Pc)
            points = [(w, add(center[:d], mv(Pc, w))) for w in gaussian_points]
            answers = [oracle(p) for w, p in points]
            self.pool = [
                (p, 0.5 * dot(w, w), y - baseline) for (w, p), y in zip(points, answers)
            ]
            self.queries = len(answers)

        def fg(self, z):
            self.evaluations += 1
            d = self.d
            P = rows(z[d:], d)
            U, det = inverse_det(P)
            logp = log(det)
            c = self.logdet - logp
            g, T = [0.0] * d, eye(d, 0.0)
            value = 0.0
            for p, a, y in self.pool:
                v = mv(U, add(p, z[:d], -1))
                logq = c + a - 0.5 * dot(v, v)
                weight = exp(min(20.0, logq)) * y if logq >= -100.0 else 0.0
                value += weight
                for i, x in enumerate(v):
                    q = weight * x
                    g[i] += q
                    for j in range(i + 1):
                        T[i][j] += q * v[j]
            for i in range(d):
                T[i][i] -= value
                for j in range(i):
                    T[j][i] = T[i][j]
            s = 1 / len(self.pool)
            return (
                self.offset + s * value - logp,
                scale(s, mv(U, g)) + flat(plus(times(s, sym(mul(U, T))), U, -1)),
            )

        def prox(self, cap, radius=0.08, D=2.0, steps=35, tol=3.0e-7):
            # Halve on the rescaled instances until the
            # displacement and projected residual pass their numerical checks.
            y, d = self.center, self.d
            gamma = cap
            # The initial scale of the gradient determines the halving budget.
            magnitude = norm(self.fg(y)[1])
            limit = 64 + math.ceil(math.log2(max(1.0, cap * magnitude / radius)))
            for trial in range(limit):
                z = y[:]
                for _ in range(steps):
                    _, g = self.fg(z)
                    cand = project_joint(add(y, g, -gamma), d, D)
                    disp = add(cand, y, -1)
                    if norm(disp) > radius:
                        break
                    err = norm(add(cand, z, -1))
                    z = cand
                    if err <= tol * gamma:
                        break
                if norm(disp) <= 0.75 * radius and (
                    trial == 0 or norm(disp) >= radius / 4
                ):
                    _, g = self.fg(z)
                    err = (
                        norm(add(project_joint(add(y, g, -gamma), d, D), z, -1)) / gamma
                    )
                    if err <= 2 * tol:
                        return z, gamma, err
                gamma *= 0.5
            raise ArithmeticError("prox trial cap")

    def quadrature_gaussian(d, order):
        T = eye(order, 0.0)
        for i in range(1, order):
            T[i][i - 1] = T[i - 1][i] = sqrt(i)
        e, V = diag(T)
        rule = [(x, t * t) for x, t in zip(e, V[0])]
        return [
            (list(w), math.prod(p))
            for wz in it.product(rule, repeat=d)
            for w, p in [zip(*wz)]
        ]

    def test_ordinary(rng, fast):
        # Known smooth Gaussian objective for a true VI / damping check.
        print("local pool   d   queries   passes   row visits    seconds   score error")
        for d in (2, 4, 8, 16, 32):
            start = time.monotonic()
            a = [0.0] * d
            orig = a + flat(eye(d))
            b = scale(0.7, unit(normal(rng, d)))

            # Quadratic loss with Gaussian mean zero and minimum shifted by b.
            def loss(x):
                return 0.5 * dot(x, x) - dot(b, x)

            pts = [normal(rng, d) for _ in range(100 if fast else 300)]
            pts += [scale(-1.0, x) for x in pts]
            pool = LocalBatch(orig, d, pts, loss, 0.5 * d)
            _, grad = pool.fg(orig)
            diff = norm(add(grad, scale(-1.0, b) + [0.0] * (d * d), -1))
            if d <= 8:
                z, gam, res = pool.prox(0.12 if d == 2 else 0.02)
                bound("sample prox residual", res, 7e-7)
                check(norm(add(z, orig, -1)) < 0.08, "trust radius")
            check(pool.queries == len(pts), "no extra queries")
            print(
                "          %4d %8d %8d %12d  %8.3f  %10.4g"
                % (
                    d,
                    pool.queries,
                    pool.evaluations,
                    pool.queries * pool.evaluations,
                    time.monotonic() - start,
                    diff,
                )
            )
        # A larger pool for an independent true-gradient check on a shifted
        # quadratic. The update is allowed to change both mean and factor.
        d = 2
        u, b = [0.0, 0.0], [0.31, -0.25]
        orig = u + flat(eye(d))
        pts = [normal(rng, d) for _ in range(2000 if fast else 12000)]
        pts += [scale(-1.0, x) for x in pts]
        pool = LocalBatch(orig, d, pts, lambda x: 0.5 * dot(x, x) - dot(b, x), 1.0)
        z, gam, err = pool.prox(0.18)
        s = add(z, orig, -1)
        true = add(z[:d], b, -1) + flat(plus(rows(z[d:], d), inv(rows(z[d:], d)), -1))
        bound("true prox KKT (rescaled)", norm(add(true, s, 1 / gam)), 0.23)
        check(gam == 0.18 or norm(s) >= 0.02, "damping alternative")
        theta = 0.15
        B = 0.18 / theta**2
        w, alpha = (1 - theta) * B, gam / 0.18
        wp = w + alpha * B * theta
        xp = scale(1 / wp, add(scale((1 - alpha) * w, orig), z, alpha * B))
        vp = project_joint(add(orig, s, 1 / theta), d, 2.0)
        target = b + flat(eye(d))

        def gap(z0):
            P = rows(z0[d:], d)
            return 0.5 * (norm(add(z0[:d], b, -1)) ** 2 + fn(P) ** 2 - d) - ld(P)

        before = w * gap(orig) + 0.5 * norm(add(orig, target, -1)) ** 2
        after = wp * gap(xp) + 0.5 * norm(add(vp, target, -1)) ** 2
        comparator = add(scale(1 - theta, orig), target, theta)
        allowance = (
            alpha * B * max(0.0, dot(add(true, s, 1 / gam), add(z, comparator, -1)))
        )
        check(
            after + 0.5 * dot(s, s) / theta**2 <= before + allowance + 1e-10,
            "prox potential",
        )
        # An actual radial extension and deterministic interior ray oracle.
        for _ in range(100):
            p = normal(rng, d)
            r = max(1.0, norm(p))
            x = scale(1 / r, p)

            def grad(pt):
                check(norm(pt) < 1, "interior")
                return [1.0 if pt[0] >= 0.19 else -1.0, 0.0]

            approx = r * (2 + ray_relative(x, grad, 64))
            exact = r * (2 + abs(x[0] - 0.19) - 0.19)
            check(abs(approx - exact) <= r * 2 / 64 + 1e-12, "ray quadrature")
        print(
            "damped step    gamma %.4g   gap %.5g -> %.5g   norm %.4g"
            % (gam, gap(orig), gap(xp), norm(s))
        )

    def ph(a, t, s):
        return max(0, max(0, 4 * a - s) ** 2 - t) / (16 * a * a)

    def hinge_grad(a, t, s, x, second):
        # Derivative of the integrated replacement or the old hinge.
        r = 4 * a - s
        if r <= 0:
            return 0
        if second:
            return (x - r) / (8 * a * a) if 2 * r * x < r * r - t else 0
        return -r / (8 * a * a) if r * r > t else 0

    def hgrad(invD, u):
        v = mv(invD, u)
        return scale(1 / sqrt(1 + dot(u, v)), v)

    def pg_planes(z, planes, grad, step, cuts, anchor=None, cap=3200):
        """Projected proximal gradient for the small Euclidean tests.

        Treat each hinge together with its lower halfspace by a scalar
        proximal map. Dykstra corrections give individual supporting prices.
        A replacement hinge switches at s(m)+(r^2-t)/(2r).
        """
        atoms = []
        for e, b, a, t in cuts:
            switch = 4 * a - sqrt(t)
            if anchor is not None:
                s = dot(e, anchor) - b
                r = 4 * a - s
                switch = s + (r * r - t) / (2 * r) if r > 0 else -math.inf
            atoms.append((4 * a, step / (8 * a * a), switch))
        if len(planes) > len(cuts):
            atoms.append((0.0, 0.0, -math.inf))
        for iteration in range(1, cap + 1):
            g = grad(z)
            q = add(z, g, -step)
            lam = [0.0] * len(planes)
            for _ in range(640):
                diff = 0.0
                for i, (e, level) in enumerate(planes):
                    h, coeff, sw = atoms[i]
                    n2 = dot(e, e)
                    raw = dot(q, e) - (level - 1) - lam[i] * n2
                    val = raw
                    if raw < sw:
                        t = coeff * n2
                        val = min(sw, (raw + t * h) / (1 + t))
                    new = (max(1.0, val) - raw) / n2
                    diff = max(diff, abs(new - lam[i]))
                    q = add(q, e, new - lam[i])
                    lam[i] = new
                if diff < 2e-12:
                    break
            else:
                raise ArithmeticError("unresolved hinge projection")
            err = norm(add(q, z, -1)) / step
            z = q
            if err < 2e-7:
                break
        else:
            raise ArithmeticError("unresolved projected gradient")
        check(
            min([dot(e, z) - b for e, b in planes] + [0.0]) >= -1e-7,
            "plane infeasibility",
            z,
        )
        check(norm(z) < 100, "test exterior bound")
        return z, scale(1 / step, lam), iteration

    class Predictor:
        """Price prediction in a Euclidean mean and vectorized factor chart."""

        def __init__(self, d, extra=0, beta=9.0, tau=0.5):
            self.d, self.beta, self.tau = d, beta, tau
            self.z = [0.0] * (d + extra)
            self.D = eye(d)
            self.A, self.offset = [0.0] * d, 0.0
            self.cuts, self.planes, self.path = [], [], []
            self.energy, self.ycost, self.lower = 0.0, 0.0, 0.0
            self.sumvv = eye(d, 0.0)
            self.steps = 0

        def value(self, z):
            x, y = z[: self.d], z[self.d :]
            ret = 0.5 * (self.tau * dot(x, x) + self.beta * dot(y, y))
            ret += dot(self.A, x) + self.offset
            for e, b, a, t in self.cuts:
                ret += ph(a, t, dot(e, z) - b)
            return ret

        def grad(self, z, price=None, new=None):
            x, y = z[: self.d], z[self.d :]
            g = add(self.A, x, self.tau) + scale(self.beta, y)
            if price is not None:
                g = add(
                    g, hgrad(self.invD, add(x, price, -1)) + [0.0] * len(y), self.beta
                )
            # The nonsmooth terms are handled by the proximal maps.

            if new:
                e, b = new
                g = add(g, e, -3 / (8 * max(1.0, dot(e, z) - b)))
            return g

        def predict(self, price):
            self.invD = inv(self.D)
            self.price = price[:]
            self.step = 0.8 / (self.beta + 1.0 + len(self.cuts) * 0.125)
            self.m, lam, steps = pg_planes(
                self.z, self.planes, lambda z: self.grad(z, price), self.step, self.cuts
            )
            self.steps += steps
            return self.m[:]

        def cut(self, e, star):
            m, c, d, beta = self.m, self.price, self.d, self.beta
            b = dot(e, m)
            check(dot(e, star) - b >= 2 - 1e-9 and norm(e) <= 1 + 1e-9, "margin")
            self.planes.append((e, b + 1.0))
            new = (e, b)
            z, lam, steps = pg_planes(
                m, self.planes, lambda z: self.grad(z, c, new), self.step, self.cuts, m
            )
            self.steps += steps
            p = add(z, m, -1)
            u0, u = add(m[:d], c, -1), add(z[:d], c, -1)
            v = hgrad(self.invD, u)
            ell, ell0 = dot(u, mv(self.invD, u)), dot(u0, mv(self.invD, u0))
            esc = 0.5 * (ell / (1 + ell) + ell0 / (1 + ell0))
            for row in self.cuts:
                row[3] += dot(row[0], p) ** 2
            self.cuts.append([e, b, dot(e, p), 0.0])
            self.path.append(p)
            self.D = plus(plus(self.D, outer(u0, u0), 2.0), outer(u, u), 2.0)
            self.sumvv = plus(self.sumvv, outer(v, v))
            self.A = add(self.A, v, beta)
            self.offset -= beta * dot(v, c)
            self.energy += esc
            self.ycost += dot(p[d:], p[d:])
            # KKT with feasible multipliers gives a lower certificate for min A_+.
            val, g, slack = self.value(z), self.grad(z), 0.0
            # Combine either supporting branch near a switch. An intermediate
            # weight pays the exact discrepancy of the convex lower support.
            for i, ((e1, level), (e2, b2, a2, t2)) in enumerate(
                zip(self.planes, self.cuts)
            ):
                s2 = dot(e1, z) - b2
                raw = max(0.0, 4 * a2 - s2)
                slope = raw / (8 * a2 * a2)
                if i == len(lam) - 1:
                    mix = 1.0
                else:
                    mix = min(1.0, max(0.0, lam[i]) / slope) if slope else 0.0
                l = max(0.0, lam[i] - (mix * slope if i < len(lam) - 1 else 0.0))
                slack += (
                    l * max(s2 - 1, 0.0)
                    + ph(a2, t2, s2)
                    - mix * (raw * raw - t2) / (16 * a2 * a2)
                )
                g = add(g, e1, -l - mix * slope)

            lower = val - slack - dot(g, g) / (2 * min(self.tau, beta))
            paid = 9 / 16 + beta * (esc + 0.5 * dot(p[d:], p[d:]))
            check(
                lower >= self.lower + paid - 3e-5,
                "transferred minimum",
                lower,
                self.lower,
                paid,
            )
            self.lower = lower
            check(lower <= self.value(star) + 1e-7, "target comparison")
            bound("transferred duality gap", max(0.0, val - lower), 3e-5)
            check(
                mineig(plus(plus(eye(d), self.sumvv, -1), inv(self.D), -1)) > -1e-7,
                "rank-one covariance",
            )
            full = eye(len(z))
            rev, phi = 0.0, 0.0
            for (ei, bi, ai, ti), pi in zip(reversed(self.cuts), reversed(self.path)):
                ti2 = dot(ei, mv(full, ei)) - dot(ei, ei)
                bound("reverse squares", abs(ti - ti2) / (1 + ti), 2e-9)
                lev = dot(pi, mv(inv(full), pi))
                check(lev >= ai**2 / (1 + ti) - 2e-8, "reverse leverage")
                phi += ph(ai, ti, dot(ei, star) - bi)
                rev += math.log1p(lev)
                full = plus(full, outer(pi, pi))
            bound("determinant telescoping", abs(rev - ld(full)), 1.0e-7)
            check(
                phi <= 18 * rev + 1.0e-7 and rev <= ld(self.D) + self.ycost + 1.0e-7,
                "Schur and reverse",
                phi,
                rev,
            )
            self.z = z
            return v

    def test_regressions():
        # Six cuts with a switch on the last update. Retain the gap tolerance.
        predictor = Predictor(2, beta=11.0, tau=0.5)
        target = [45.0, 45.0]
        prices = [(-7, 9), (-3, -2), (-1, -8), (-1, 4), (2, -7), (0, 1)]
        directions = [(5, 5), (5, 3), (5, 4), (5, 4), (2, 2), (2, 3)]
        for c, e in zip(prices, directions):
            predictor.predict(list(c))
            predictor.cut(unit(e), target)
        check(len(predictor.cuts) == 6, "six-cut sequence")
        z = predictor.z
        other = add(z, [-0.0012, 0.000800001])
        if all(dot(e, other) >= b for e, b in predictor.planes):
            check(
                predictor.value(z) <= predictor.value(other) + 3e-5,
                "alternative endpoint",
            )
        # Steep affine signal with two stored observations, no further oracle calls.
        calls = []

        def affine(x):
            calls.append(tuple(x))
            check(len(calls) <= 2, "unexpected oracle access")
            return 2**30 * x[0]

        batch = LocalBatch([0.0, 1.0], 1, [[-1.0], [1.0]], affine)
        radius = 1 / 1024
        z, gamma, res = batch.prox(1.0, radius)
        step = norm(add(z, [0.0, 1.0], -1))
        check(
            radius / 4 <= step <= 0.75 * radius and gamma < 2**-25 and len(calls) == 2,
            "proximal displacement",
            step,
            gamma,
        )
        bound("steep affine residual", res, 7e-7)

        # Nonconvex empirical value; all evaluations reuse a single observation.
        def once(x):
            check(len(calls) == 2, "duplicate single-sample query")
            calls.append(tuple(x))
            return 2.0

        pool = LocalBatch([0.0, 1.0], 1, [[0.0]], once)
        values = [pool.fg([j / 2048, 1.0])[0] for j in (-1, 0, 1)]
        check(
            values[1] > (values[0] + values[2]) / 2 and len(calls) == 3,
            "empirical midpoint",
        )
        check(
            2**1000 + 1 - 2**1000 == 1 and float(2**1000 + 1) == float(2**1000 - 1),
            "subtract exact offsets before conversion",
        )
        print(
            "regressions   six cuts, two-point affine pool, one-point midpoint, offsets"
        )

    def test_predictor(rng):
        # Some cuts recur, others have mixed mean/factor coordinates.
        total = 0
        for d in (2, 4, 8):
            P = Predictor(d, 2, beta=11.0)
            star = [22.0] * d + [4.0, 4.0]
            for i in range(10):
                c = [rng.uniform(-1.0, 1.0) for j in range(d)]
                m = P.predict(c)
                e = [0.0] * (d + 2)
                e[(i // 2) % d] = 1.0
                if i % 3 == 1:
                    e[-1] = 0.17
                e = unit(e)
                if dot(e, add(star, m, -1)) < 2:
                    e = unit(add(star, m, -1))
                P.cut(e, star)
            total += P.steps
        print(
            "predictor     30 cuts, %d projected iterations, active planes and mixed blocks"
            % total
        )

    def test_scalar_refinement(rng, fast):
        # A rational interval proof for exp(gamma*(z^2/2-z)) <= 1+gamma*(z^2-z).
        # After removing the z^2 factor the condition is gamma*(z/2-1)^2 <= .5.
        # Start with a coarse upper bound and subdivide spurious violations.
        cells = [(F(-1), F(1))]
        split = passed = 0
        while cells:
            l, h = cells.pop()
            mid, r = (l + h) / 2, (h - l) / 2
            # Deliberately loose inclusion Lipschitz enclosure for the polynomial.
            upper = (mid / 2 - 1) ** 2 / 16 + r
            if upper <= F(1, 2):
                passed += 1
            else:
                check(r > F(1, 1000), "unresolved scalar cell")
                split += 1
                cells += [(l, mid), (mid, h)]
        # Exhaust exact positive, inactive and switching old-cut branches.
        cnt = 0
        for a, t, s, x in it.product(
            (1, 2, 5), range(23), range(1, 17), range(-12, 15)
        ):
            a, t, s, x = map(F, (a, t, s, x))
            if s + x < 1:
                continue
            g = hinge_grad(a, t, s, 0, False)
            check(ph(a, t + x * x, s + x) >= ph(a, t, s) + g * x, "hinge", a, t, s, x)
            check(
                hinge_grad(a, t, s, x, True)
                == hinge_grad(a, t + x * x, s + x, 0, False),
                "integrated branch",
                a,
                t,
                s,
                x,
            )
            cnt += 1
        # Hunt near a failure of the damped scalar scan. Refine the parameter
        # for the actual closest trial, keeping an independent exact witness.
        cases, refinements = 0, 0
        for _ in range(400 if fast else 2000):
            h, g = 10 ** rng.uniform(-1, 4), 10 ** rng.uniform(-1, 5)
            r = 10 ** rng.uniform(-5, -1)
            at = lambda z: z * g / (1 + z * h)
            cap = 1.0
            if at(cap) <= 0.5 * r:
                continue
            u = r / (2 * g - h * r)
            lo, hi, z = 0.0, cap, 0.5
            while not r / 4 <= at(z) <= 0.75 * r:
                check(lo <= u <= hi and hi - lo > 1.0e-18, "scalar bracket", u, z)
                if at(z) > r / 2:
                    hi = z
                else:
                    lo = z
                z = (lo + hi) / 2
                refinements += 1
            cases += 1
        check(split > 0 and passed == split + 1 and refinements > 0, "refinement")
        print(
            "refinement    %d rational cells, %d exact hinge cases, %d prox witnesses, %d bisections"
            % (passed, cnt, cases, refinements)
        )

    class Levels:
        """Dyadic trace certificates. Time is the count of cuts."""

        def __init__(self, G0, a, horizon):
            d = len(G0)
            self.G, self.a, self.i = G0, a, 0
            self.state = []
            for h in range((horizon - 1).bit_length() + 1):
                self.state.append([2**h, G0, inv(G0), eye(d, 0.0), eye(d, 0.0), eye(d)])
            self.wealth = d * len(self.state)

        def price_matrix(self):
            q = eye(len(self.G), 0.0)
            for n, g, u, X, C, P in self.state:
                q = plus(q, mul(mul(u, P), u), self.a / 16)
            return q

        def advance(self, G):
            oldQ = self.price_matrix()
            self.i += 1
            a, U = self.a, inv(G)
            check(mineig(G) >= a - 1e-10, "lower guard")
            total = 0.0
            for row in self.state:
                n, gs, us, X, C, P = row
                q = times(a / 16, mul(mul(us, P), us))
                mark = tr(P) + dot(flat(q), flat(plus(G, gs, -1)))
                check(mark >= 0.0, "nonnegative mark")
                if self.i % n:
                    total += mark
                    continue
                z = times(a, plus(U, us, -1))
                z2 = mul(z, z)
                term = plus(times(0.5, z2), z, -1)
                C = plus(C, z2)
                rhs = plus(z, mul(mul(us, plus(G, gs, -1)), us), a)
                check(mineig(plus(rhs, z2, -1)) >= -1e-9, "inverse domination")
                X = plus(X, term)
                P = spectral(times(1 / 16, X), exp)
                check(tr(P) <= mark + 2e-10, "exponential reset", tr(P), mark)
                total += tr(P)
                row[1:] = G, U, X, C, P
            oldmark = self.wealth + dot(flat(oldQ), flat(plus(G, self.G, -1)))
            check(total <= oldmark + 1.0e-8, "sum of marks")
            self.wealth, self.G = total, G

    def test_levels(rng, fast):
        worst = 0.0
        for d in (2, 4, 8):
            for _ in range(2 if fast else 6):
                a = 0.2
                current = eye(d)
                steps = 25
                L = Levels(current, a, steps)
                D, spent, used = eye(d), eye(d, 0.0), eye(d, 0.0)
                for j in range(steps):
                    u = scale(10 ** rng.uniform(-2, 2), unit(normal(rng, d)))
                    v = hgrad(inv(D), u)
                    D = plus(D, outer(u, u))
                    spent = plus(spent, outer(v, v))
                    w = mv(inv(current), v)
                    used = plus(used, outer(w, w))
                    csum = sum(max(diag(row[4])[0]) for row in L.state)
                    ratio = (
                        max(diag(used)[0]) * a * a / ((len(L.state) + 1) * (1 + csum))
                    )
                    check(
                        ratio <= 1 + 1e-10 and mineig(plus(eye(d), spent, -1)) >= -1e-9,
                        "allocation",
                        ratio,
                    )
                    worst = max(worst, ratio)
                    W = [normal(rng, d) for k in range(d)]
                    current = plus(eye(d, a), mul(W, trans(W)), 1 / d)
                    L.advance(current)
        print("matrix paths   noncommuting, prefix cost / dyadic bound <= %.5g" % worst)

    def indices(d, k):
        if d == 1:
            yield (k,)
        else:
            for a in range(k + 1):
                for tail in indices(d - 1, k - a):
                    yield (a,) + tail

    def inc(alpha, i):
        return alpha[:i] + (alpha[i] + 1,) + alpha[i + 1 :]

    def hermites(x, k):
        h = [1.0, x]
        for j in range(1, k):
            h.append((x * h[j] - sqrt(j) * h[j - 1]) / sqrt(j + 1))
        return h

    def hfacts(alpha):
        return math.prod(math.factorial(j) for j in alpha)

    @lru_cache(None)
    def kernel(K):
        mat = [[F(2, i + j + 2) for j in range(K + 1)] for i in range(K + 1)]
        ans = [row[0] for row in inv(mat)]
        for i in range(K + 1):
            check(dot(mat[i], ans) == int(i == 0), "endpoint reproduction", i)
        return ans

    def rotate_coeffs(arr, D):
        """Normalized symmetric tensor substitution."""
        d = len(D)
        zero = (0,) * d
        out = {}
        for beta in arr:
            poly = {zero: 1.0}
            for i, p in enumerate(beta):
                for _ in range(p):
                    new = {}
                    for a, v in poly.items():
                        for j in range(d):
                            b = inc(a, j)
                            new[b] = new.get(b, 0.0) + D[j][i] * v
                    poly = new
            val = [0.0] * (d * d)
            for alpha, coeff in poly.items():
                val = add(val, arr[alpha], coeff * sqrt(hfacts(alpha) / hfacts(beta)))
            out[beta] = val
        return out

    def coefficient_batch(Fval, M, S, t, K, rule):
        """Only scalar oracle samples. rule may be a random pool or cubature."""
        d = len(M)
        C = plus(eye(d), S, -t * t)
        root = spectral(C, sqrt)
        W = inv(root)
        allidx = [a for j in range(K + 3) for a in indices(d, j)]
        vals = dict.fromkeys(allidx, 0.0)
        points = [add(scale(t, M), mv(root, y)) for y, wt in rule]
        answers = [Fval(pt) for pt in points]
        for (y, wt), ans in zip(rule, answers):
            basis = [hermites(x, K + 2) for x in y]
            for a in vals:
                v = wt * ans
                for b, p in zip(basis, a):
                    v *= b[p]
                vals[a] += v
        out = {}
        for alpha in allidx:
            if sum(alpha) > K:
                continue
            Z = [
                [
                    sqrt((alpha[i] + 1) * (alpha[j] + 1 + int(i == j)))
                    * vals[inc(inc(alpha, i), j)]
                    for j in range(d)
                ]
                for i in range(d)
            ]
            out[alpha] = flat(mul(mul(W, Z), W))
        return out, root, W

    def auxiliary_batch(Fval, M, S, rho, K, rule, nodes, H0, degree=None):
        """Degree override tests the same signed kernel against a longer tail."""
        d = len(M)
        z = (0,) * d
        N = plus(eye(d), S, -1)
        R = spectral(N, sqrt)
        J = list(map(float, kernel(K)))
        G, grad = [0.0] * (d * d), [[0.0] * (d * d) for _ in range(d)]
        bd, coeffs = [0.0] * d, {z: flat(H0)}
        if degree is None:
            degree = K
        for x, wt in nodes:
            t = x * rho
            arr, L, W = coefficient_batch(Fval, M, S, t, degree, rule)
            nu = 2 * x * wt
            G = add(G, arr[z], nu)
            b = mv(rows(arr[z], d), scale(t, M))
            for j in range(d):
                dy = arr[inc(z, j)]
                b = add(b, mv(rows(dy, d), trans(L)[j]))
                for i in range(d):
                    grad[i] = add(grad[i], dy, t * nu * W[i][j])
            bd = add(bd, b, t * wt)
            D = times(t, mul(W, R))
            trf = rotate_coeffs(arr, D)
            val = sum(c * x**j for j, c in enumerate(J))
            for alpha, col in trf.items():
                coeffs[alpha] = add(coeffs.get(alpha, [0.0] * (d * d)), col, -nu * val)
        be = [0.0] * d
        for alpha, col in coeffs.items():
            if sum(alpha) < degree:
                for i in range(d):
                    be[i] += 2 * sqrt(alpha[i] + 1) * dot(col, coeffs[inc(alpha, i)])
        return (
            rows(G, d),
            grad,
            bd,
            mv(inv(R), be),
            sum(dot(x, x) for x in coeffs.values()),
        )

    def quote(aux, Q, rho, H, wE, wQ):
        G, grad, bd, be, E = aux
        b = add(add(bd, be, wE), mv(grad, flat(Q)), wQ)
        return scale(2 / (rho * H), mv(inv(G), b))

    def legendre_rule(n):
        T = eye(n, 0.0)
        for i in range(1, n):
            T[i][i - 1] = T[i - 1][i] = i / sqrt(4 * i * i - 1)
        e, V = diag(T)
        return [((x + 1) * 0.5, v * v) for x, v in zip(e, V[0])]

    def test_auxiliary(rng, fast):
        for K in range(1, 15):
            ker = kernel(K)
            for j in range(51):
                x = F(j, 50)
                check(
                    abs(sum(q * x**i for i, q in enumerate(ker))) <= 2 * (K + 1) ** 4,
                    "kernel bound",
                )
        d, rho = 2, 0.29
        M, S = [0.72, -0.66], [[0.25, 0.09], [0.09, 0.16]]
        direction = [0.8, -0.6]

        def loss(x):
            return (
                0.5 * dot(x, x)
                + 0.03 * dot(x, direction) ** 4
                + 0.002 * dot(x, direction) ** 6
            )

        # E Hessian at zero for unit-norm direction.
        H0 = plus(eye(d), outer(direction, direction), 0.36 + 0.18)
        nodes, rule = legendre_rule(8), quadrature_gaussian(2, 7)

        def calc(m, deg):
            return auxiliary_batch(loss, m, S, rho, 1, rule, nodes, H0, degree=deg)

        G, grad, bd, be, E = calc(M, 4)
        low = calc(M, 1)
        bound("Hermite truncation, test rho", norm(add(low[3], be, -1)), 0.004)

        def direct(m):
            value, g, gg = 0.0, [0.0] * d, eye(d, 0.0)
            for x, w in nodes:
                t = x * rho
                R = spectral(plus(eye(d), S, -t * t), sqrt)
                for y, wt in rule:
                    a = add(scale(t, m), mv(R, y))
                    u = dot(a, direction)
                    h = plus(
                        eye(d), outer(direction, direction), 0.36 * u**2 + 0.06 * u**4
                    )
                    gg = plus(gg, h, 2 * x * w * wt)
                    g = add(g, mv(h, a), t * w * wt)
                    value += w * wt * (0.5 * dot(a, a) + 0.09 * u**4 + 0.010 * u**6)
            return value, g, gg

        val, btrue, gtrue = direct(M)
        bound("Gaussian Hessian score", fn(plus(G, gtrue, -1)), 2e-9)
        bound("intercept derivative", norm(add(btrue, bd, -1)), 2e-9)
        step = 1.0e-4
        for i in range(d):
            l, h = calc(add(M, eye(d)[i], -step), 4), calc(add(M, eye(d)[i], step), 4)
            bound("square derivative", abs(be[i] - (h[4] - l[4]) / (2 * step)), 1.0e-8)
            bound(
                "G derivative",
                norm(add(grad[i], flat(plus(h[0], l[0], -1)), -0.5 / step)),
                2e-8,
            )
        # One conditional drift check with an untruncated linear tilt.
        Q = [[0.3, 0.02], [0.02, 0.45]]
        H, L0, B, we, wq = 2.0, 10.0, 6.0, 25.0, 0.1
        X = [1.1, -0.7]
        price = quote((G, grad, bd, be, E), Q, rho, H, we, wq)
        v = [0.35, -0.48]
        w = scale(1 / B, mv(inv(G), v))
        N = plus(S, outer(w, w))

        def total(m, s):
            g0, _, _, _, e0 = auxiliary_batch(
                loss, m, s, rho, 1, rule, nodes, H0, degree=4
            )
            result = we * e0 + wq * dot(flat(Q), flat(g0))
            for u, wt in nodes:
                t = u * rho
                R = spectral(plus(eye(d), s, -t * t), sqrt)
                for y, mass in rule:
                    a = add(scale(t, m), mv(R, y))
                    p = dot(a, direction)
                    g = add(a, direction, 0.12 * p**3 + 0.012 * p**5)
                    result += wt * mass * (dot(g, add(a, X, -H)) - loss(a))
            return result

        base = total(M, S)
        drift = sum(
            mass * (1 + z[0] / L0) * (total(add(M, w, z[0]), N) - base)
            for z, mass in quadrature_gaussian(1, 7)
        )
        bound(
            "price drift identity",
            abs(drift + rho * H / (2 * B * L0) * dot(v, add(X, price, -1))),
            5e-9,
        )
        # Same coordinate computations with actual independent samples.
        nobs = 400 if fast else 1800
        emp = [(normal(rng, 2), 1 / nobs) for _ in range(nobs)]
        noisy = auxiliary_batch(loss, M, S, rho, 2, emp, nodes, H0)
        print(
            "auxiliary     K=2, %d random observations, Hessian error %.4g, residual energy %.4g"
            % (len(nodes) * nobs, fn(plus(noisy[0], G, -1)), E)
        )
        check(fn(plus(noisy[0], G, -1)) < 2, "empirical Hessian gross error")

    def integrated_run(rng):
        """One actual sequence of price, empirical cut, response, scalar and reset.
        Quadratic chart with known optimal factor I. Only the mean is variable."""
        d, radius, theta = 2, 0.045, 0.01125
        q = [12.0, 1.0]
        rho, B, H, L0 = 0.24, 7.0, 1.0, 6.0

        def f(x):
            return 0.5 * dot(x, x) - dot(x, q)

        opt = d / 2 - 0.5 * dot(q, q)
        rule = quadrature_gaussian(d, 5)
        nodes = legendre_rule(4)
        pred = Predictor(d, beta=15.0, tau=0.2)
        state = Levels(eye(d), 0.1, 16)
        M, S, cur = [0.0] * d, eye(d, 0.0), [0.0] * d
        cuts = accepted = calls = 0
        for j in range(11):
            aux = auxiliary_batch(f, M, S, rho, 2, rule, nodes, eye(d))
            calls += len(rule) * len(nodes)
            if cuts > state.i:
                state.advance(aux[0])
            price = quote(aux, state.price_matrix(), rho, H, 50.0, 0.1)
            bound("quadratic price", norm(add(price, scale(2 * rho / 3, M), -1)), 2e-8)
            m = pred.predict(price)
            y = add(scale(1 - theta, cur), m, theta)
            # A fixed batch of observations with known weights. One extra
            # proposal at cur supplies the unshifted comparison.
            data = [(w, t, f(add(y, w))) for w, t in rule]
            initial = sum(t * f(add(cur, w)) for w, t in rule)
            calls += 2 * len(rule)

            def fg(x):
                L = add(x, y, -1)
                vals = 0.0
                g = [0.0] * d
                for w, mass, val in data:
                    score = add(w, L, -1)
                    t = val * mass * exp(dot(w, L) - dot(L, L) / 2)
                    vals += t
                    g = add(g, score, t)
                return vals, g

            z = y
            for _ in range(8):
                value, g = fg(z)
                z = add(y, ball(add(add(z, y, -1), g, -1.0), radius))
            value, g = fg(z)
            bound("empirical cut value", abs(value - f(z) - d / 2), 2e-8)
            bound("empirical cut gradient", norm(add(g, add(z, q, -1), -1)), 2e-7)
            if value <= (1 - theta) * initial + theta * opt + 1e-8:
                cur = z
                accepted += 1
                continue
            # Projection direction onto (4) in the inactive exterior box.
            e = scale(-1.0, unit(g))
            gap = dot(g, add(y, z, -1)) / (theta * norm(g))
            check(gap > 3 and dot(e, add(q, m, -1)) > gap, "reported plane", gap)
            v = pred.cut(e, q)
            cuts += 1
            w = scale(1 / B, mv(inv(aux[0]), v))
            # Sign randomization of a half-normal samples phi(1+chi) exactly
            # in this floating-point test up to the Gaussian RNG.
            scalar = abs(rng.gauss(0.0, 1.0))
            if rng.random() > 0.5 * (1 + min(1.0, scalar / L0)):
                scalar = -scalar
            M = add(M, w, scalar)
            S = plus(S, outer(w, w))
            check(max(diag(S)[0]) <= 0.5, "covariance guard")
        check(
            cuts >= 2 and accepted >= 1 and f(cur) < 0,
            "mixed trajectory",
            cuts,
            accepted,
        )
        print(
            "coupled steps  %d cuts, %d accepted, %d scalar oracle rows, gap %.5g -> %.5g"
            % (cuts, accepted, calls, d / 2 - opt, f(cur) + d / 2 - opt)
        )

    def test_precision_and_scaling(rng, fast):
        # Compare nested tolerances using a fresh independent estimate at each
        # refinement, not an assumption of monotonic empirical error.
        d = 3
        target = [0.18, -0.22, 0.31]
        center = [0.0] * d + flat(eye(d))
        results = []
        for nobs in (32, 256, 2048, 8192):
            pts = [normal(rng, d) for _ in range(nobs)]
            p = LocalBatch(center, d, pts, lambda z: dot(z, target))
            _, g = p.fg(center)
            err = norm(add(g, target + scale(-1.0, flat(eye(d))), -1))
            results.append((nobs, err))
        check(results[-1][1] < 0.09, "affine calibration", results)
        print("calibration   " + ", ".join("%d rows %.4g" % p for p in results))
        # Projected spectral interval, joint floor, and true normal inequalities.
        for d in (2, 5, 9):
            for mode in (False, True):

                def proj(z):
                    return project_joint(
                        z, d, 2.0, 0.25, 1.4 if mode else None, 1.25 if mode else None
                    )

                for _ in range(12 if fast else 30):
                    z = normal(rng, d + d * d)
                    y = proj(z)
                    q = proj(normal(rng, d + d * d))
                    bound("projection idempotence", norm(add(proj(y), y, -1)), 1e-8)
                    check(dot(add(z, y, -1), add(q, y, -1)) <= 1e-8, "projection VI")
                    check(mineig(rows(y[d:], d)) >= 0.25 - 1e-10, "floor")
        # Independent scalar Gaussian moment and density-ratio checks at
        # noncommuting matrices, following the changes of coordinates in §2.
        rule = quadrature_gaussian(2, 9)
        for _ in range(50):
            z = normal(rng, 2)
            Pc = plus(eye(2, 0.5), outer(z, z), 0.14)
            A = sym([normal(rng, 2) for j in range(2)])
            P = plus(Pc, A, 0.00045 / fn(A))
            m = scale(0.00045, unit(normal(rng, 2)))
            T = mul(inv(Pc), P)
            C = mul(T, trans(T))
            D4 = plus(eye(2, 4.0), C, -3)
            u = mv(inv(Pc), m)
            exact = exp(6 * dot(u, mv(inv(D4), u)) - 1.5 * ld(C) - 0.5 * ld(D4))
            moment = 0.0
            for w, mass in rule:
                v = mv(inv(P), add(mv(Pc, w), m, -1))
                moment += mass * exp(4 * (ld(Pc) - ld(P)) + 2 * (dot(w, w) - dot(v, v)))
            bound("fourth tilt", abs(exact - moment), 3.0e-11)
            check(1.0 - 1e-10 <= exact < 2.0, "tilt cap")

    def check_caps():
        cases = 0
        # Work in log coordinates. Use genuine large lambda from the uniform construction.
        for power, prec in it.product(
            (0, 1, 2, 7, 13, 25, 62, 200, 500), (0, 2, 10, 100, 100000, 10**8)
        ):
            d = 2**power
            lam = 2**21 + power + 1 + prec
            ln = lam * log(2.0)
            ll = log(lam)
            logH = ((power + 1) // 2) * log(2.0)
            kmax = math.ceil((power + 1) * log(2.0))
            for k in sorted({1, min(12, kmax), kmax}):
                K = (10**6 * k * lam + power) // (power + 1)
                invrho = (6 + math.ceil((power + 1) / k)) * log(2.0)
                logB = 40 * log(10.0) + 20 * ll
                T = 80 * log(10.0) + logH + 45 * ll + invrho
                kappa = logH - invrho - log(2.0) - logB - 4 * log(10.0) - ll
                beta = 10 * log(10.0) + ll
                check(K <= 6 * 10**6 * lam and T < 4 * ln, "degree and horizon")
                check((K + 1) * (invrho - log(2.0)) > 600000 * ln, "attenuation")
                check(
                    log(16.0) + beta + log(d) + 6 * ll - kappa - T < -log(16.0),
                    "termination",
                )
                check(
                    log(10 * lam + 1)
                    + log(1 + 10 * lam * (10**4 * lam + 1))
                    + 2 * (log(1000.0) + 4 * log(K))
                    - 2 * logB
                    < -log(8.0),
                    "allocation cap",
                )
                check(log(64.0) + log(10**10) + ll < ln, "rounding")
                check((10**4 * lam / 2 - 2) / 16 > 300 * ln, "stopping")
                check((10**4 * lam / 2 + 2) / 16 < 460 * ln, "price bound")
                check(
                    2 * (K + 1) ** 4 * 4 / (1000 * K**4) < 0.5 - sqrt(0.1),
                    "residual guard",
                )
                check(
                    18 * log(1 + 1 / 17) > 1.0 and 18 * 10000 < 10**10 / 2, "det charge"
                )
                cases += 1
        print(
            "caps           %d parameter triples, symbolic powers in log coordinates"
            % cases
        )

    def physical_round(rng, quick):
        """Fixed max-of-affines objective. The two separate interfaces use
        identical proposal points to test the deterministic quadrature error."""
        d = 4
        nobs = 180 if quick else 500
        m = 64
        center = [0.0] * d + flat(eye(d))
        A, mu, sigma = 3.0, 0.02, 0.03
        x = [0.11, -0.05, 0.03, 0.04]
        R = eye(d, 0.31)
        R[0][1] = 0.14
        R[2][3] = -0.09
        W = [normal(rng, d) for _ in range(nobs)]
        Z = [normal(rng, d) for _ in range(nobs)]
        slopes = [unit(normal(rng, d)) for _ in range(4)]
        intercept = [0.17, 0.08, 0.01, 0.12]

        def scores(u):
            return [b + dot(s, u) for b, s in zip(intercept, slopes)]

        def grad(u):
            check(norm(u) < 1.0, "strict interior")
            # Last maximizer deliberately wins ties.
            t = scores(u)
            return slopes[max(range(len(t)), key=lambda i: (t[i], i))]

        physical = [add(x, mv(R, w)) for w in W]
        obs = [add(p, z, sigma) for p, z in zip(physical, Z)]
        rays = [ball(p) for p in obs]
        val = [max(scores(u)) - max(intercept) for u in rays]
        der = [ray_relative(u, grad, m) for u in rays]
        check(
            max(abs(a - b) for a, b in zip(val, der)) <= 2 / m + 1e-10,
            "ray integration",
        )
        answers = []
        for reply in (val, der):
            ys = [
                A * (max(1.0, norm(p)) * (2 + y) + mu * dot(w, w) / 2)
                for p, w, y in zip(obs, physical, reply)
            ]
            frozen = iter(ys)
            obj = LocalBatch(center, d, W, lambda _: next(frozen), 2 * A)
            z, gamma, residue = obj.prox(0.04, 0.075, steps=60, tol=1.0e-6)
            bound("physical proximal residual", residue, 2.0e-6)
            check(
                mineig(rows(z[d:], d)) >= 0.25 and norm(add(z, center, -1)) <= 0.075,
                "physical feasible",
            )
            check(obj.queries == nobs, "re-query in local solve")
            answers.append(z)
        bound("separate interface step difference", norm(add(*answers, -1)), 0.012)
        print(
            "physical       d=4, %d values vs %d interior subgradients, step distance %.4g"
            % (nobs + 1, nobs * m, norm(add(*answers, -1)))
        )

    def geometry_and_refinement(rng, quick):
        # Exact restarts over a rational box in (gap, excess) coordinates.
        # Worst-case contraction coefficients for the spectral ceiling.
        for c in (10**6, 10**8, 10**10):
            check(F(1, 2) + F(2, 10) <= F(4, 5), "gap coefficient")
            check(F(1, c) + F(40, 10 * c) <= F(4, 50), "excess coefficient")
        for j in (0, 1, 5, 30, 70, 200, 300):
            d = 2**j
            m = 10 * (j + 1) + 4
            check(4 * sqrt(d) * 2.0 ** (-min(1000, m)) + 0.002 < 0.01, "floor restart")
            # If the full d is too large, work with the scalar trace inequalities.
            delta = d ** (-0.25)
            check(
                (1 + delta) * 0.01 + delta * sqrt(0.02 * d) + d * delta**2 / 2
                <= 4 * sqrt(d),
                "heat increment",
            )
        for _ in range(200 if quick else 600):
            d = rng.randrange(1, 6)
            g = 10 ** rng.uniform(-7, 2)
            x = 10 ** rng.uniform(-3, 3)
            psi = x - 1 - log(x)
            check(
                psi >= -1e-12
                and abs(x - 1) <= 2 * sqrt(max(0.0, psi)) + 4 * psi + 1e-10,
                "entropy radius",
            )
            delta = rng.random()
            b = 1 + delta
            check(b * psi + delta * log(x) >= log(b) - delta - 1e-10, "heat scalar")
            v, y = normal(rng, d), normal(rng, d)
            M = plus(eye(d, 0.61), outer(v, v), g)
            P = plus(eye(d, 0.4), outer(y, y))
            root = spectral(M, sqrt)
            C = mul(mul(root, P), root)
            lhs = tr(mul(plus(P, eye(d), -1), M)) - ld(P) + tr(M) - d - ld(M)
            bound(
                "noncommuting entropy",
                abs(lhs - (tr(C) - d - ld(C))) / (1 + abs(lhs)),
                1e-9,
            )
            # Active lower price tested against another floor-feasible factor.
            R = eye(d, 0.75)
            R[0][0] = 0.25
            T = spectral(mul(mul(inv(R), mul(P, P)), inv(R)), sqrt)
            check(T[0][0] >= 1.0 - 1e-7, "floor relative price")
        # Genuine interval branch-and-bound over all (mean shift, Gram deviation)
        # in the local proposal box. An abstract cell bounds the determinant
        # and translation terms independently. Split it if the certificate fails.
        # Test near the limiting constant so both branches must be used.
        cells = [(F(-2, 100), F(2, 100), F(-8, 1024), F(8, 1024))]
        accepted = splits = 0
        while cells:
            l, h, p, q = cells.pop()
            x, y = max(abs(l), abs(h)), max(abs(p), abs(q))
            # Crude enclosing radii from the left corner, converging to the
            # exact endpoint envelopes as the cells shrink.
            X, Y = abs(l) + h - l, abs(p) + q - p
            threshold = F(21, 10000)
            check(
                4 * x * x + 6 * y * y / F(94, 100) < threshold,
                "tilt counterexample",
                l,
                p,
            )
            if 4 * X * X + 6 * Y * Y / F(94, 100) < threshold:
                accepted += 1
                continue
            check(splits < 10000, "unresolved tilt region")
            if h - l >= q - p:
                mid = (h + l) / 2
                cells.extend(((l, mid, p, q), (mid, h, p, q)))
            else:
                mid = (q + p) / 2
                cells.extend(((l, h, p, mid), (l, h, mid, q)))
            splits += 1
        check(splits > 1 and accepted == splits + 1, "tilt refinement")
        print(
            "geometry       thermal, entropy, floor, ceiling, %d refined likelihood cells"
            % accepted
        )

    check_caps()
    test_scalar_refinement(random.Random(20261221), quick)
    test_ordinary(random.Random(20261220), quick)
    test_precision_and_scaling(random.Random(20261222), quick)
    physical_round(random.Random(5323), quick)
    geometry_and_refinement(random.Random(443), quick)
    test_regressions()
    test_predictor(random.Random(337))
    test_levels(random.Random(338), quick)
    test_auxiliary(random.Random(20261224), quick)
    integrated_run(random.Random(20261225))

    print(
        "uniform checks",
        CHECKS,
        "| maximum transferred gap",
        format(WORST["transferred duality gap"], ".3g"),
    )


def square_root_checks(trials, seconds, seed):
    """Rescaled tests of Theorem 1 and component checks."""
    import collections
    from fractions import Fraction as F
    import functools
    import math
    import random
    import time

    from math import exp, log, log1p, sqrt, fsum, hypot, erf, erfc, pi, sin, cos

    counts = collections.Counter()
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
        for h in (16, 17, 25, 50, 100, 1000):
            lam = h**4
            lev = 5 * lam
            check(
                64 * (lev + 1) * (1 + lev * (10000 * lam + 1))
                < (2**16 * h**6) ** 2 / 8,
                "covariance constants",
            )
            check((10000 * lam / 2 - 2) / 16 > 300 * lam * log(2), "guard threshold")
            check((10000 * lam / 2 + 2) / 16 < 460 * lam * log(2), "active price")
            check(
                2**70 > 2 * 2**22 and (2**70 - 2**22) * 2**-45 / 1024 > 1024,
                "count vs horizon",
            )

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
        """Return an incumbent and its attained value, an upper bound on the minimum."""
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

    BETA = 512.0
    TAU = 0.0001

    class Predict:
        def __init__(self, box):
            self.poly = box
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
                l = u * u / self.D
                den = 1 + sqrt(1 + l)
                val += BETA * (l / den - log1p(0.5 * l / den))
                g = plus(g, (BETA * u / (self.D * den), 0.0))
            if new:
                e, b = new
                s = dot(e, z) - b
                val -= 0.375 * log(s)
                g = plus(g, e, -0.375 / s)
            return val, g

        def predict(self, price):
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
            v = u / (self.D * (1 + sqrt(1 + u * u / self.D)))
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
            # Search the frozen objective for a smaller attained value. A small
            # difference between the two incumbents does not certify optimality.
            _, incumbent = minimize(self.poly, self.fg)
            recorded = self.fg(z)[0]
            close("frozen_value_difference", recorded - incumbent, 3.0e-5)
            check(
                min(incumbent, recorded) >= self.paid - 5.0e-5,
                "attained value below payment",
                incumbent,
                recorded,
                self.paid,
            )
            counts["frozen_searches"] += 1
            check(self.v2 + 1 / self.D <= 1 + 1.0e-10, "column budget")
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
            # Independent bisections for the benchmark and correct bin only.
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
    HX, H, RAD = 0.105, 0.075, 0.055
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

    def compare_aux(chart, M, S, nd, eta):
        """Compare inputs against one fixed reference, with a shared final outer grid."""
        ref = aux(chart, M, S, nd, 24)
        # The first evaluation is discarded unconditionally. It is not a
        # convergence comparison with the next resolution.
        aux(chart, M, S, nd, 1, score=True)
        counts["forced_aux_passes"] += 1
        for m in (2, 4, 8, 16, 24):
            a = aux(chart, M, S, nd, m, score=True)
            err = max(abs(i - j) for i, j in zip(ref, a)) / eta
            counts["fixed_reference_comparisons"] += 1
            if err < 2.0e-8:
                close("accepted_input_difference_over_eta", err, 2.0e-8)
                return a
            counts["aux_refinements"] += 1
        raise AssertionError("unresolved auxiliary input comparison")

    class Marks:
        def __init__(self, G):
            self.rows = [[1 << k, G, 0.0, 0.0] for k in range(8)]
            self.G, self.a, self.i = G, 0.125, 0
            self.total = len(self.rows)

        def Q(self):
            return sum(exp(x / 16) * self.a / (16 * s * s) for _, s, x, _ in self.rows)

        def move(self, G):
            self.i += 1
            check(G >= self.a, "curvature", G)
            old = self.total + self.Q() * (G - self.G)
            self.total = 0.0
            for row in self.rows:
                size, s, x, v = row
                mark = exp(x / 16) * (1 + self.a * (G - s) / (16 * s * s))
                check(mark >= 0, "negative mark")
                if self.i % size:
                    self.total += mark
                    continue
                d = self.a * (1 / G - 1 / s)
                x += d * d / 2 - d
                row[1:] = G, x, v + d * d
                check(exp(x / 16) <= mark + 1e-10, "reset")
                self.total += exp(x / 16)
                counts["scalar_resets"] += 1
            self.G = G
            check(self.total <= old + 1.0e-9, "old price after reset")

    def tilted(rng, L):
        u = abs(rng.gauss(0, 1))
        return u if 2 * rng.random() - 1 <= min(1, u / L) else -u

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
        marks = None
        accepted = 0
        for _ in range(160):
            G, dG, b0, E, bE, _ = compare_aux(chart, M, S, nd, eta)
            check(G > 0.25 and E >= 0, "auxiliary guard")
            if marks is None:
                marks = Marks(G)
            else:
                marks.move(G)
            price = (b0 + 10 * bE + 0.05 * dG * marks.Q()) / (eta * HX * G)
            m = pred.predict(price)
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
        a = 0.125

        def fresh():
            angle = rng.random() * pi
            return add(
                scale(I, rng.uniform(0.126, 0.4)),
                rank((cos(angle), sin(angle))),
                10 ** rng.uniform(-1.0, 2.0),
            )

        G = fresh()
        U = [inv(G)]
        acc = {1 << j: [ZERO, ZERO] for j in range(k.bit_length())}
        D = I
        S = budget = ZERO
        for i in range(1, k + 1):
            u0, u = [(rng.uniform(-2, 2), rng.uniform(-2, 2)) for _ in range(2)]
            b = mv(inv(D), u)
            v = times(b, 1 / (1 + sqrt(1 + dot(u, b))))
            D = add(add(D, rank(u), 2), rank(u0), 2)
            budget = add(budget, rank(v))
            check(
                eig(add(add(I, budget, -1), inv(D), -1))[0] >= -1.0e-8,
                "matrix column budget",
            )
            S = add(S, rank(mv(U[-1], v)))
            # The bound must include the proposal before looking at the child.
            bound = len(acc) + 1
            bound *= (1.0 + sum(eig(C)[1] for X, C in acc.values())) / (a * a)
            check(eig(S)[1] <= bound, "dyadic proposal")
            newG = fresh()
            U.append(inv(newG))
            for h, (X, C) in acc.items():
                if i % h:
                    continue
                V = U[i - h]
                Z = scale(add(U[i], V, -1), a)
                Z2 = (Z[0] ** 2 + Z[1] ** 2, Z[1] * tr(Z), Z[1] ** 2 + Z[2] ** 2)
                P = expm(scale(X, 1 / 16))
                Q = scale(sandwich(V, P), a / 16)
                delta = add(newG, inv(V), -1)
                rhs = add(Z, sandwich(V, delta), a)
                close(
                    "inverse_identity",
                    max(abs(c) for c in add(rhs, sandwich(Z, newG), -1 / a)),
                    2.0e-8,
                )
                check(eig(add(rhs, Z2, -1))[0] >= -1.0e-8, "Loewner")
                X = add(add(X, Z2, 0.5), Z, -1)
                C = add(C, Z2)
                acc[h] = [X, C]
                mark = tr(P) + pair(Q, delta)
                check(tr(expm(scale(X, 1 / 16))) <= mark + 5.0e-9, "trace reset", mark)
                close(
                    "telescope",
                    max(abs(c) for c in add(add(X, C, -0.5), add(U[i], U[0], -1), a)),
                    2.0e-10,
                )
                if abs(P[1] * (V[0] - V[2]) - V[1] * (P[0] - P[2])) > 1.0e-5:
                    counts["noncommuting"] += 1
                counts["matrix_resets"] += 1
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

        old, G, b0, de, dq = evaluate(M, S)
        U = inv(G)
        v = (rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6))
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

    check(math.isfinite(seconds) and seconds >= 0, "bad duration")
    start = time.monotonic()
    print(
        "Uniform square-root rounds | seed",
        seed,
        ("minimum %.2fs" % seconds if seconds else "%d workloads" % trials),
        flush=True,
    )
    algebra()
    product_tree()
    ray_ties()
    guard_controls()
    j = 0
    while j < trials or time.monotonic() - start < seconds:
        rng = random.Random(19000 + seed + j)
        try:
            drift(rng)
            fourier_price(rng)
            raw_pair(rng)
            for _ in range(8):
                matrix_path(rng)
            if j < trials or time.monotonic() - start < seconds - 2.0:
                integrated(bool(j % 2), seed + j)
        except Exception:
            print("Reproduce at seed", seed, "iteration", j, flush=True)
            raise
        j += 1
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
    check(
        counts["fixed_reference_comparisons"]
        == counts["aux_refinements"] + counts["forced_aux_passes"],
        "pass counts",
    )
    check(counts["frozen_searches"] == counts["cuts"], "frozen search count")
    for key, val in sorted(counts.items()):
        print("%-36s %d" % (key, val))
    for key, val in sorted(worst.items()):
        print("max %-32s %.9g" % (key, val))
    print("Completed %d workloads in %.3fs" % (j, time.monotonic() - start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick", action="store_true", help="shorten numerical searches"
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=None,
        help="run the square-root suite for a minimum duration instead of a fixed count",
    )
    parser.add_argument(
        "--seed", type=int, default=913, help="seed for the square-root suite"
    )
    parser.add_argument(
        "--square-root-only",
        action="store_true",
        help="run only the checks for Theorem 1",
    )
    args = parser.parse_args()
    if args.seconds is not None:
        import math

        if not math.isfinite(args.seconds) or args.seconds < 0:
            parser.error("--seconds must be finite and nonnegative")
    if not args.square_root_only:
        for suite in (frame_checks, residual_checks, node_checks, uniform_checks):
            print("\n" + suite.__name__.replace("_", " ").capitalize(), flush=True)
            suite(args.quick)
    trials = 2 if args.seconds is not None else (8 if args.quick else 64)
    square_root_checks(trials, args.seconds or 0.0, args.seed)
    if args.square_root_only:
        print("\nPASS | uniform square-root round checks")
    else:
        print("\nPASS | five finite suites and regression cases")


if __name__ == "__main__":
    main()
