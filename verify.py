#!/usr/bin/env python3
"""Finite diagnostics for shrinking Gaussian frames, using only the standard library."""

import argparse
import math
import random
import time
from fractions import Fraction
from operator import mul


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def check_ge(left, right, context, scale=0.0):
    magnitude = max(abs(left), abs(right), abs(scale))
    require(math.isfinite(magnitude) and math.isfinite(left - right), f'{context}: nonfinite')
    slack = (left - right) / magnitude if magnitude else 0.0
    require(slack >= -3e-10, f'{context}: {left} < {right}, normalized slack {slack}')
    return slack


def dot(left, right):
    return math.fsum(map(mul, left, right))


def norm(vector):
    return math.sqrt(dot(vector, vector))


def scaled(vector, factor):
    return [factor * entry for entry in vector]


def add_scaled(vector, direction, factor):
    return [entry + factor * change for entry, change in zip(vector, direction)]


def gaussian(rng, dim):
    return [rng.gauss(0, 1) for _ in range(dim)]


def unit_vector(rng, dim):
    vector = gaussian(rng, dim)
    return scaled(vector, 1 / norm(vector))


def transpose(matrix):
    return list(zip(*matrix))


def matvec(matrix, vector):
    return [dot(row, vector) for row in matrix]


def product(left, right):
    columns = transpose(right)
    return [matvec(columns, row) for row in left]


def identity(dim):
    return [[float(row == col) for col in range(dim)] for row in range(dim)]


def orthonormal_basis(rng, dim):
    basis = []
    for _ in range(dim):
        vector = gaussian(rng, dim)
        for _ in range(2):
            for axis in basis:
                vector = add_scaled(vector, axis, -dot(axis, vector))
        basis.append(scaled(vector, 1 / norm(vector)))
    return basis


def outer_sum(vectors, weights):
    weighted = [scaled(vector, weight) for vector, weight in zip(vectors, weights)]
    return product(transpose(weighted), vectors)


def cholesky(matrix):
    lower = []
    for index, row in enumerate(matrix):
        factors = []
        for col, previous in enumerate(lower):
            factors.append((row[col] - dot(factors, previous)) / previous[col])
        pivot = row[index] - dot(factors, factors)
        require(pivot > 0, f'nonpositive Cholesky pivot: {pivot}')
        factors.append(math.sqrt(pivot))
        lower.append(factors)
    return lower


def inverse_from_cholesky(lower):
    columns = []
    for col in range(len(lower)):
        solution = []
        for index, row in enumerate(lower):
            solution.append(((index == col) - dot(row, solution)) / row[index])
        columns.append(solution)
    return product(columns, transpose(columns))


def eigensystem(matrix):
    """Cyclic Jacobi diagonalization; the eigenvectors are rows of axes."""
    dim = len(matrix)
    work = [list(row) for row in matrix]
    axes = identity(dim)
    for _ in range(50):
        changed = False
        for left in range(dim):
            for right in range(left + 1, dim):
                cross = work[left][right]
                if abs(cross) <= 1e-16:
                    continue
                changed = True
                ratio = (work[right][right] - work[left][left]) / (2 * cross)
                tangent = math.copysign(1, ratio) / (abs(ratio) + math.hypot(1, ratio))
                cosine = 1 / math.hypot(1, tangent)
                sine = tangent * cosine
                work[left][left] -= tangent * cross
                work[right][right] += tangent * cross
                work[left][right] = work[right][left] = 0.0
                for index, row in enumerate(work):
                    if index != left and index != right:
                        first, second = row[left], row[right]
                        row[left] = work[left][index] = cosine * first - sine * second
                        row[right] = work[right][index] = sine * first + cosine * second
                    first, second = axes[left][index], axes[right][index]
                    axes[left][index] = cosine * first - sine * second
                    axes[right][index] = sine * first + cosine * second
        if not changed:
            break
    else:
        raise AssertionError('Jacobi iteration did not converge')
    values = [row[index] for index, row in enumerate(work)]
    for axis, value in zip(axes, values):
        error = add_scaled(matvec(matrix, axis), axis, -value)
        require(norm(error) < 1e-12 and abs(norm(axis) - 1) < 1e-12, 'eigenpair residual')
    return values, axes


def exact_algebra():
    charge = Fraction(1024 * 18, 10**6)
    require(charge + Fraction(1, 64) < Fraction(1, 8), 'potential budget')
    require(Fraction(1024, 10**6) + Fraction(144, 128**2) < 1, 'round budget')
    require(5 - 4 * 36 < -113 and math.log(2 * 10**14) > 32, 'clipping exponent')
    require(300 - 2 * 110 - 2 * 8 == 64, 'Hoeffding exponent')
    require(8 - 100 + 2 * 4 + 2 * 12 <= -60, 'dual Hessian error exponent')
    require(Fraction(2, 3) + Fraction(3, 4) / 3 == 1 - Fraction(1, 12), 'regime switch')
    shift_power = 2 * Fraction(1, 12) + 1 + 2 * Fraction(1, 10) - 2 * Fraction(1, 3)
    require(shift_power == Fraction(7, 10) < Fraction(3, 4), 'Gaussian shift budget')
    require(Fraction(3, 16) > Fraction(1, 200) + Fraction(2, 100), 'cut margin')
    for index in range(1, 19):
        theta = Fraction(index, 41)
        weight = Fraction(17 + index, 7)
        step_weight = weight * theta
        displacement = Fraction(11 - index, 3)
        gradient = Fraction(index - 5, 13)
        increment = Fraction(3 * index - 12, 17)
        shift = theta * displacement - increment
        residual = increment + theta * step_weight * gradient
        new_disp = displacement + step_weight * gradient
        require(theta * new_disp == shift + residual, 'shift identity')
        drift = -weight * gradient * shift + (new_disp**2 - displacement**2) / 2
        require(2 * theta**2 * drift == residual**2 - increment**2, 'drift identity')
        for eig in [Fraction(0), Fraction(1, 8), Fraction(1), Fraction(23)]:
            update = min(1, eig)
            require(update * (shift + residual)**2 <= 2 * (eig * shift**2 + residual**2),
                    'metric increment inequality')


def ray_checks(rng):
    for cells in (1, 2, 8, 31):
        nodes = [(index + Fraction(rng.randrange(1, 10**6), 10**6)) / cells
                 for index in range(cells)]
        require(all(index < cells * node < index + 1 for index, node in enumerate(nodes)),
                'open ray cells')
        kinks = nodes + [Fraction(index, 2 * cells) for index in range(2 * cells + 1)]
        for kink in kinks:
            for tie in (-1, 1):
                slopes = [tie if node == kink else (1 if node > kink else -1) for node in nodes]
                error = Fraction(sum(slopes), cells) - (1 - 2 * kink)
                require(abs(error) <= Fraction(2, cells), 'ray quadrature at a kink')


def cap_counterexample():
    dim = 32
    known = 16
    alpha = 1 / math.sqrt(dim)
    point = [alpha] * known + [0.0] * (dim - known)
    walls = []
    for start in range(dim):
        query = point[start:]
        axis = [1 / math.sqrt(dim - start)] * (dim - start)
        limit = min(1.0, 2 / math.sqrt(dim - start))
        parallel = dot(query, axis)
        support = norm(query)
        if parallel > limit * support:
            orthogonal = add_scaled(query, axis, -parallel)
            factor = math.sqrt(1 - limit**2) / norm(orthogonal)
            maximizer = add_scaled(scaled(axis, limit), orthogonal, factor)
            support = dot(query, maximizer)
            if start == 0:
                require(abs(norm(maximizer) - 1) < 1e-13, 'dual ball')
                require(abs(sum(maximizer) - 2) < 1e-13, 'dual cap')
                target = (2 - math.sqrt(28)) / 32
                require(all(abs(entry - target) < 1e-13 for entry in maximizer[known:]),
                        'suffix reveal')
        walls.append(2 * support / alpha - 4)
    require(abs(walls[0] - (2 * math.sqrt(7) - 2)) < 1e-12, 'first wall')
    require(walls[0] > max([1] + walls[1:]), 'unique active wall')


def legendre_rule(order):
    for index in range(order):
        node = math.cos(math.pi * (index + 0.75) / (order + 0.5))
        for _ in range(20):
            previous, current = 1.0, node
            for degree in range(2, order + 1):
                following = ((2 * degree - 1) * node * current - (degree - 1) * previous) / degree
                previous, current = current, following
            derivative = order * (previous - node * current) / (1 - node**2)
            correction = current / derivative
            if abs(correction) < 2e-16:
                break
            node -= correction
        else:
            raise AssertionError('Legendre root did not converge')
        yield node, 2 / ((1 - node**2) * derivative**2)


def density(value):
    return math.exp(-0.5 * value**2) / math.sqrt(2 * math.pi)


def probability(value):
    return 0.5 * math.erfc(-value / math.sqrt(2))


def score_checks():
    rule = list(legendre_rule(96))
    require(abs(sum(weight for _, weight in rule) - 2) < 1e-13, 'quadrature weights')
    for shift in [-2.5, -0.1, 0.0, 0.7, 3.0]:
        for offset in [-2.0, -0.4, 1.1, 2.5]:
            slope = curvature = 0.0
            for low, high in [(-17, offset), (offset, 17)]:
                for node, weight in rule:
                    sample = (low + high + (high - low) * node) / 2
                    value = max(0, sample - offset) - max(0, -offset)
                    ratio = math.exp(shift * sample - shift**2 / 2)
                    factor = weight * density(sample) * ratio * value * (high - low) / 2
                    slope += factor * (sample - shift)
                    curvature += factor * ((sample - shift)**2 - 1)
            require(abs(slope - probability(shift - offset)) < 1e-11, 'shifted gradient score')
            require(abs(curvature - density(shift - offset)) < 1e-11, 'shifted Hessian score')


def frame_parameters(dim, bits):
    size = 10**14 * (dim + 1) * 2**bits
    precision_log = math.log(size)
    require(32 < precision_log <= dim, 'Gaussian regime')
    logscale = 10**6 * math.sqrt(precision_log)
    diameter = 10**6 * dim * logscale * precision_log
    tau = 1 / (8 * logscale * math.sqrt(dim))
    theta_limit = 1 / (128 * 10**6 * dim**(2/3) * precision_log**(1/3))
    ratio = 8 * theta_limit / tau
    require(0 < ratio <= 1, 'weight cap')
    require(math.isclose(ratio, (precision_log / dim)**(1/6) / 2, rel_tol=1e-12),
            'weight ratio identity')
    require(math.log(theta_limit) > -12 * precision_log, 'nonempty weight interval')
    require(diameter * theta_limit >= math.sqrt(precision_log) / 6, 'witness radius')
    require(2 * diameter**2 * 2**bits <= size**8, 'weight overshoot')
    threshold = math.sqrt(dim) * logscale
    tail_param = 10**4 * precision_log
    for rank in (0, 1, dim // 2, dim):
        check_ge(math.sqrt(rank + threshold) - math.sqrt(rank + threshold / 2),
                 0.1, 'cutoff width')
        check_ge(threshold / 2, 2 * math.sqrt(rank * tail_param) + 2 * tail_param,
                 'chi-square event')
        check_ge(-rank * math.log1p(-tau) / 2 - tau * (rank + threshold) / (2 * (1 - tau)),
                 -math.log(2), 'Gaussian density ratio')
    return size, logscale, diameter, theta_limit, tau


def covariance_checks(rng, dim, tau):
    stretches = [40**(index / (dim - 1)) for index in range(dim)]
    root = outer_sum(orthonormal_basis(rng, dim), stretches)
    inverse = inverse_from_cholesky(cholesky(root))
    basis = orthonormal_basis(rng, dim)
    forward = product(basis, root)
    backward = product(basis, inverse)
    for rank in range(dim + 1):
        eigenvalues = [1.0] * rank + [rng.random() for _ in range(dim - rank)]
        precision = outer_sum(forward, [1 + value for value in eigenvalues])
        lower = cholesky(precision)
        covariance = inverse_from_cholesky(lower)
        factors = [1 / (1 + value) for value in eigenvalues]
        require(all(factor <= 1 - tau * (index < rank) for index, factor in enumerate(factors)),
                'old-frame covariance order')
        expected = outer_sum(backward, factors)
        error = [add_scaled(row, other, -1) for row, other in zip(expected, covariance)]
        require(norm(list(map(norm, error))) <= 1e-10 * norm(list(map(norm, expected))),
                'noncommuting inverse residual')
        gain = 2 * sum(math.log(row[-1] / stretch) for row, stretch in zip(lower, stretches))
        require(abs(gain - sum(map(math.log1p, eigenvalues))) < 1e-8, 'logdet telescoping')


def box_facet_check(rng, dim):
    basis = orthonormal_basis(rng, dim)
    rotation = transpose(basis)
    budget = dim**(1/12)
    radius = dim**(1/3)
    floor = dim**(-0.1)
    probe = radius * floor / (10 * math.sqrt(dim))
    draws = [rng.gammavariate(0.1, 1.0) for _ in range(dim)]
    widths = [math.exp(-amount) for amount in scaled(draws, budget / sum(draws))]
    mean = [rng.uniform(-1, 1) * math.sqrt(3) * (1 - width) for width in widths]
    factors = [min(1, width / floor) for width in widths]
    translation = 0.5 * dot(mean, mean) / probe**2
    entropy = translation + 0.5 * sum(entry**2 - 1 - 2 * math.log(entry) for entry in factors)
    check_ge(budget + translation, entropy, 'Gaussian KL')
    facets = [scaled(axis, sign / math.sqrt(3)) for axis in identity(dim) for sign in (-1, 1)]
    perturbed = [add_scaled(axis, unit_vector(rng, dim), 1 / (4 * radius)) for axis in facets]
    hits = 0
    for _ in range(64):
        noise = list(map(mul, factors, gaussian(rng, dim)))
        point = matvec(rotation, add_scaled(mean, noise, probe))
        coordinates = matvec(basis, point)
        whitened = [(entry - center) / width for entry, center, width in zip(coordinates, mean, widths)]
        if norm(whitened) <= radius and max(matvec(perturbed, whitened)) <= 0.5:
            hits += 1
            check_ge(0.75, max(matvec(facets, whitened)), 'perturbed box-facet containment')
            check_ge(1.0, max(map(abs, coordinates)) / math.sqrt(3), 'parent inclusion')
    require(hits > 0, 'no box checks')


def admissible_updates():
    """Two active absolute values in the actual radial extension, with u = z = 0."""
    counts = [0, 0, 0]
    margins = {}
    coefficients = (0.5, 0.25)
    for dim, bits in ((256, 16), (1024, 16), (2**64, 160), (2**76, 160), (2**88, 160)):
        size, logscale, diameter, theta_limit, tau = frame_parameters(dim, bits)
        precision_log = math.log(size)
        require(precision_log <= dim**0.75, 'frame selected')
        radius = math.sqrt(precision_log) / 6
        inverse_theta = math.ceil(1.5 / theta_limit)
        theta = 1 / inverse_theta
        require(inverse_theta <= size**12 and theta < theta_limit, 'trial weight')
        require(radius / 4 <= 1 <= radius, 'nonmaximal step length')
        root = 8 * dim
        require(1 <= root <= size**9 and dim * math.log(2) / 2 <= root**2 / 32, 'radial tail')
        require(math.log(8 * dim**2) - root**2 / 64 < -150 * precision_log,
                'radial value and Hessian errors')
        curvature = [2 * density(0) * entry / root for entry in coefficients]
        increments = [8 * root * inverse_theta] if bits == 16 else [
            int(factor * 256 * logscale * diameter / curvature[0]) for factor in (0.5, 1.5, 3)]
        for increment in increments:
            weight = inverse_theta * increment
            old_weight = weight - increment
            require(1 <= old_weight < diameter**2 * 2**bits and weight <= size**8, 'primal weight')
            gradient = Fraction(-inverse_theta, increment)
            tilt = root * gradient
            require(abs(tilt) <= Fraction(1, 4), 'Lipschitz objective minimized at zero')
            residual = 1 + Fraction(increment, inverse_theta) * gradient
            require(residual == 0, 'exact step residual')
            beta = increment / (256 * logscale * diameter)
            clipped = [min(1, beta * entry) for entry in curvature]
            require(all(0 <= entry <= 1 for entry in clipped), 'PSD update')
            gain = math.fsum(map(math.log1p, clipped))
            new_value = math.fsum(entry / math.sqrt(1 + change)
                                  for entry, change in zip(curvature, clipped))
            saturated = sum(entry for entry, change in zip(curvature, clipped) if change == 1)
            check_ge(sum(curvature) - new_value, tau * saturated / 4, 'saturated trace payment')
            for shift in ((0, 0), (1, -1), (-2, 1)):
                displacement = [(shift[0] + 1) * inverse_theta, shift[1] * inverse_theta]
                updated = [displacement[0] + increment * gradient, displacement[1]]
                require(updated == scaled(shift, inverse_theta), 'old-frame displacement')
                old_mean = scaled(shift, inverse_theta / (inverse_theta - 1))
                require(norm(old_mean) <= root / 2 and norm(displacement) / root <= size**9,
                        'state guards and tail radius')
                old_value = (float(tilt) * old_mean[0] + math.fsum(
                    coef * (2 * density(entry) + entry * math.erf(entry / math.sqrt(2)))
                    for coef, entry in zip(coefficients, old_mean))) / root
                before = old_weight * old_value + dot(displacement, displacement) / 2
                require(1 <= before <= diameter**2 / 16, 'potential with room for radial tail')
                metric = dot(clipped, [entry**2 for entry in updated])
                after = weight * new_value + (dot(updated, updated) + metric) / 2
                budget = before + 1024 * logscale * diameter * gain
                slacks = {
                    'weight cap': 1 - 8 * theta / tau,
                    'step radius': min(1 - 1 / radius, 1 - radius / 4),
                    'residual': 1 - abs(residual) * size**60,
                    'potential cap': 1 - 16 * before / diameter**2,
                    'one-step bound': check_ge(budget, after + inverse_theta**2 / 2, 'potential'),
                }
                for name, slack in slacks.items():
                    margins[name] = min(margins.get(name, 1.0), float(slack))
                counts[clipped.count(1)] += 1
    require(all(counts) and min(margins.values()) >= 0, 'admissible update coverage')
    print(f'PASS: {sum(counts)} admissible updates, saturated active axes (0/1/2): {counts}')
    print('Minimum normalized slacks: ' + ', '.join(f'{key}={val:.3g}' for key, val in margins.items()))


def stress_trial(rng, dim, case, counts):
    rows = [1, dim // 2, dim, 2 * dim + 3][case % 4]
    normals = [unit_vector(rng, dim) for _ in range(rows)]
    weights = [math.exp(rng.uniform(-4, 0)) for _ in range(rows)]
    weights = scaled(weights, 1 / sum(weights))
    zero = [0.0] * dim
    optimum = scaled(gaussian(rng, dim), 10**rng.uniform(-2, 1))
    offsets = [dot(normal, optimum) + rng.expovariate(10) for normal in normals]
    logscale = rng.uniform(3.5, 10)
    theta = 10**rng.uniform(-5.0, -2.2) / math.sqrt(dim)
    step_weight = 10**rng.uniform(-1.5, 6.0)
    if case % 3 == 0:
        optimum = zero
        offsets = [0.0] * (2 * rows)
        step_weight = 256 * logscale * dim * 10**rng.uniform(-0.5, 3) / theta
        skew = 0.7 / (step_weight * theta * max(weights))
        signs = [0.0] * rows
        signs[weights.index(max(weights))] = skew
        normals += [scaled(normal, -1) for normal in normals]
        weights = [weight * (1 + sign * bias) / 2 for sign in (1, -1)
                   for weight, bias in zip(weights, signs)]

    def evaluate(mean, scales=None, derivatives=False):
        if scales is None:
            scales = [1.0] * len(normals)
        margins = add_scaled(matvec(normals, mean), offsets, -1)
        standardized = [entry / scale for entry, scale in zip(margins, scales)]
        slopes = list(map(mul, weights, map(probability, standardized)))
        densities = list(map(mul, weights, map(density, standardized)))
        value = dot(margins, slopes) + dot(scales, densities)
        if not derivatives:
            return value
        curvatures = [entry / scale for entry, scale in zip(densities, scales)]
        return value, matvec(transpose(normals), slopes), outer_sum(normals, curvatures)

    value, gradient, hessian = evaluate(zero, derivatives=True)
    eigenvalues, axes = eigensystem(hessian)
    trace = sum(eigenvalues)
    require(min(eigenvalues) >= -1e-12, 'non-PSD Hessian')
    weight = step_weight / theta
    residual = scaled(gaussian(rng, dim), rng.uniform(0, 1e-8))
    step = add_scaled(residual, gradient, -theta * step_weight)
    dual = add_scaled(optimum, gaussian(rng, dim), 10**rng.uniform(-1, 3))
    displacement = add_scaled(optimum, dual, -1)
    shift = add_scaled(scaled(displacement, theta), step, -1)
    old_mean = scaled(add_scaled(step, dual, theta), -1 / (1 - theta))
    old_value = evaluate(old_mean)
    diameter = max(2 * norm(displacement), norm(step) / theta, 0.25 / theta)
    mix = 1 / (32 * logscale * diameter * theta)
    center = scaled(shift, mix)
    shifted, _, shifted_hess = evaluate(center, derivatives=True)
    contracted = evaluate(center, [1 - mix * theta] * len(normals))
    curve = dot(shift, matvec(hessian, shift))
    shifted_trace = sum(row[index] for index, row in enumerate(shifted_hess))
    check_ge(shifted, value + mix * dot(gradient, shift) + mix**2 * curve / 4, 'Taylor')
    check_ge(contracted, shifted - mix * theta * shifted_trace, 'contraction')
    check_ge((1 - mix) * value + mix * (1 - theta) * old_value, contracted, 'joint convexity')
    linear = value + dot(gradient, shift)
    check_ge((1 - theta) * old_value, linear - theta * trace, 'coarse focus')
    check_ge((1 - theta) * old_value, linear + mix * curve / 4 - 2 * theta * trace,
             'accelerated focus')
    beta = step_weight / (256 * logscale * diameter)
    clipped = [min(1.0, beta * max(0, entry)) for entry in eigenvalues]
    large = [entry >= 1 for entry in clipped]
    counts[int(any(large)) + int(all(large))] += 1
    gain = sum(map(math.log1p, clipped))
    large_trace = dot(large, eigenvalues)
    tau = 1 / (8 * logscale * math.sqrt(dim))
    squares = [[entry**2 for entry in matvec(axes, normal)] for normal in normals]
    new_scales = matvec(squares, [1 / (1 + entry) for entry in clipped])
    shrunk_scales = matvec(squares, [1 - tau * flag for flag in large])
    new_value = evaluate(zero, list(map(math.sqrt, new_scales)))
    shrunk = evaluate(zero, list(map(math.sqrt, shrunk_scales)))
    check_ge(shrunk, new_value, 'covariance ordering')
    check_ge(value - shrunk, tau * large_trace / 4, 'saturated shrink', value)
    small_trace = math.fsum(entry for entry, flag in zip(eigenvalues, large) if not flag)
    check_ge(2 * gain, beta * small_trace, 'unsaturated logdet charge')
    check_ge(2 * gain / beta + 4 * (value - new_value) / tau, trace, 'combined charge')
    new_disp = add_scaled(displacement, gradient, step_weight)
    metric = dot(clipped, [entry**2 for entry in matvec(axes, new_disp)])
    check_ge(beta * curve + dot(residual, residual), 0.5 * theta**2 * metric,
             'dual metric payment', beta * dot(shift, shift))
    before = (weight - step_weight) * old_value + 0.5 * dot(displacement, displacement)
    after = weight * new_value + 0.5 * (dot(new_disp, new_disp) + metric)
    check_ge(before + 1024 * logscale * diameter * gain + 1.5 * dot(residual, residual) / theta**2,
             after + 0.5 * dot(step, step) / theta**2, 'one-step potential')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=0.0, help='minimum duration of the random loop')
    parser.add_argument('--seed', type=int, default=117)
    args = parser.parse_args()
    exact_algebra()
    ray_checks(random.Random(args.seed))
    cap_counterexample()
    score_checks()
    admissible_updates()
    frame_parameters(37, 0)
    tau = frame_parameters(256, 16)[-1]
    rng = random.Random(args.seed)
    dimensions = range(4, 33)
    for dim in dimensions:
        covariance_checks(rng, dim, tau)
        box_facet_check(rng, dim)
    counts = [0, 0, 0]
    start = time.monotonic()
    sweeps = 0
    while sweeps < 24 or time.monotonic() - start < args.seconds:
        for dim in dimensions:
            try:
                stress_trial(rng, dim, sweeps, counts)
            except AssertionError:
                print(f'Failure: seed={args.seed}, sweep={sweeps}, d={dim}')
                raise
        sweeps += 1
    require(all(counts), 'missing spectral branch')
    print('PASS: open-cell rays, cap example, drift, Gaussian scores, covariance and box facets')
    print(f'PASS: {sum(counts)} rescaled hinge stress trials, d=4..32, seed={args.seed}')
    print(f'Stress saturation (none/some/all): {counts}. Finite diagnostics only.')


if __name__ == '__main__':
    main()
