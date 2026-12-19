#!/usr/bin/env python3
"""Controlling contact impulse near grazing in adaptive Runge-Kutta integration.

Companion code for the numerical study. The program reproduces all five
tables and four figures from the equations and numerical test settings.

Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8.
Run from the directory containing this file:
    python -m pip install numpy==2.3.5 scipy==1.17.0 matplotlib==3.10.8
    python "Controlling contact impulse near grazing in adaptive Runge–Kutta integration.py" --quick --out smoke
    python "Controlling contact impulse near grazing in adaptive Runge–Kutta integration.py" --out results --workers 5

There are no input data files or network requests. The quick run uses fewer
phases and is not the paper dataset. Use the full run for comparisons.
All impulses are per unit mass. The reference solutions are never passed to
the step controller. Timings depend on hardware. See manifest.json for details.

Output map
    Table 1                   rational.csv
    Sections 4 and 6          centred.csv, sign.csv, references.csv
    Tables 2 and 3            fixed_summary.csv (select tol=1e-7)
    Table 4                   target_summary.csv (scale errors by 100)
    Table 5                   timing_summary.csv, timing.csv
    Figs. 1-4                 fig1.png through fig4.png
    Fixed-tolerance runs      ballistic.csv, driven.csv
    Combined pass histories   ballistic_refinement.csv, refinement.csv
    Final Global estimates    ablation.csv

B1 and B1.5 identify the constant-acceleration power laws. D256 and D1024
identify driven tests by the denominator of d. Indices i are zero-based.
The lowest negative step impulse is negative_min, or zero if none occurred.
In the fixed-tolerance files, curve is recorded for Local and, in the driven
test, for the RK45 diagnostic. For the other methods this field stays at its
initial zero. Bounds are populated only when the residual test is run.
The controller never replaces an applied impulse with an interpolated one.

Dependencies include the RK45 continuous extension coefficients exposed by
the tested SciPy release. The reference runs use a single thread for BLAS.
Use a fresh output directory to keep runs from different environments apart.

Background
    Dormand & Prince (1980), doi:10.1016/0771-050X(80)90013-3.
    de Weger, van de Water & Molenaar (2000), doi:10.1103/PhysRevE.62.2030.
    Shampine (1986), doi:10.1090/S0025-5718-1986-0815836-3.
    Ranocha & Giesselmann (2024), doi:10.1007/s44207-024-00001-0.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import sys
import time
from dataclasses import asdict, dataclass
from fractions import Fraction
from math import atan, cos, exp, hypot, pi, sin, sqrt
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import scipy
from scipy.integrate import RK45, DOP853, solve_ivp, quad
from scipy.linalg import expm
from scipy.optimize import brentq

EPS = np.finfo(float).eps
BETA = brentq(lambda z: z**6 - 25*z**4 + 225*z**2 - 200, 0, 1, xtol=1e-15)
GAUSS = {n: np.polynomial.legendre.leggauss(n) for n in (3, 8, 16, 32)}
TOLS = (1e-3, 1e-5, 1e-7, 1e-9)
METHODS = ("RK45", "DOP853", "Augmented", "Restart", "Local")


@dataclass(frozen=True)
class Model:
    """x'' = C cos(w t) + S sin(w t) + constant - nu v - W x - k[x]_+^p."""
    k: float
    p: float = 1.0
    W: float = 0.0
    nu: float = 0.0
    C: float = 0.0
    S: float = 0.0
    w: float = 0.0
    constant: float = -1.0

    def acc(self, t, x, v):
        if not self.W:
            return (self.constant-self.nu*v+self.C*cos(self.w*t)+self.S*sin(self.w*t))
        # The driven model uses constant = -W.
        return (self.C*cos(self.w*t) + self.S*sin(self.w*t)
                - self.nu*v - self.W*(x - self.constant/self.W))

    def reaction(self, x):
        return self.k*max(x, 0.)**self.p


def driven(d):
    nu, w = 2*1.78*0.0415, 2*pi
    W = w**2 + nu**2/4
    b = 1/cos(w*d)
    return Model(10*W, 1., W, nu, b*(W-w*w), -b*w*nu, w, -W)


def incoming(t, d):
    b, w = 1/cos(2*pi*d), 2*pi
    return np.array([b*cos(w*t)-1, -b*w*sin(w*t)])


def ballistic(r, theta):
    return np.array([(r*r-theta*theta)/2, theta])


def primitive_time(r, k, power):
    """Return contact duration and impulse from a conservative energy integral."""
    if power == 1:
        duration = 2*atan(sqrt(k)*r)/sqrt(k)
        return duration, 2*r-duration
    # Change variable x = X(1-u^2). Factor the radicand at the turning point X.
    c = 2*k/(power+1)
    X = brentq(lambda x: 2*x+c*x**(power+1)-r*r, 0., r*r/2,
               xtol=1e-30, rtol=4*EPS)

    def weight(u):
        q = -math.expm1((power+1)*math.log1p(-u*u))/(u*u)
        return 4*X/sqrt(2*X+c*X**(power+1)*q)

    def integrate(f):
        return quad(f, 0., 1., epsabs=1e-20, epsrel=2e-13)[0]

    duration = integrate(weight)
    J = integrate(lambda u: k*(X*(1-u*u))**power*weight(u))
    assert abs(duration+J-2*r) < 2e-13*r
    return duration, J


def poly(c, s):
    """Quartic in ascending powers of the fractional time."""
    return c[0]+s*(c[1]+s*(c[2]+s*(c[3]+s*c[4])))


def zeroes(c):
    """Split the polynomial at stationary points. A shared root belongs on the left."""
    if c[0]+sum(max(0., x) for x in c[1:]) < 0:
        return []
    if c[0]+sum(min(0., x) for x in c[1:]) > 0:
        return []
    slope = np.arange(1, 5)*c[1:]
    poles = np.roots(slope[::-1])
    nodes = [0.] + sorted(a.real for a in poles if a.imag == 0 and 0 < a.real < 1) + [1.]
    result = []
    for lo, hi in zip(nodes, nodes[1:]):
        if hi == lo:
            continue
        f0, f1 = poly(c, lo), poly(c, hi)
        if f1 == 0 or f0*f1 < 0:
            s = hi if f1 == 0 else brentq(lambda r: poly(c, r), lo, hi, xtol=4*EPS)
            result.append(s)
    return result


def area(c, roots, p=1., nodes=16):
    """Integral of [P]_+^p in fractional time, with a root at either end allowed."""
    if not roots and poly(c, .5) <= 0:
        return 0.
    boundaries = [0., *roots, 1.]
    val = 0.
    for l, u in zip(boundaries, boundaries[1:]):
        m, b = (l+u)/2, (u-l)/2
        if b <= 0 or poly(c, m) <= 0:
            continue
        if p == 1:
            # Three-point Gauss is exact for degree four.
            z = b*sqrt(.6)
            val += b*(5*(poly(c, m-z)+poly(c, m+z))+8*poly(c, m))/9
        else:
            x, w = GAUSS[nodes]
            t = (pi/2)*x
            val += b*(pi/2)*np.dot(w, np.cos(t)*np.maximum(
                poly(c, m+b*np.sin(t)), 0.)**p)
    return max(val, 0.)


def shifted_area(c, amount):
    d = c.copy()
    d[0] += amount
    return area(d, zeroes(d))


def audit_step(model, h, t, c, v, roots, y, radius):
    """Residual bound for a linear unilateral spring, evaluated in binary64.

    In real arithmetic the quadrature remainder for the harmonic load is
    included. Floating-point operations and root isolation are not interval
    arithmetic. Return an end radius and lower / upper integrals on this step.
    """
    assert model.p == 1
    W, k = model.W, model.k
    omega = sqrt(W) if W else sqrt(k/2)
    free = abs(omega**2-W)/(2*omega)
    active = max(free, abs(omega**2-W-k)/(2*omega))
    D = 0.
    gx, gw = GAUSS[8]
    breaks = [0., *roots, 1.]
    for l, u in zip(breaks, breaks[1:]):
        if l == u:
            continue
        b, mid = (u-l)/2, (l+u)/2
        r = mid+b*gx
        xval, vval = poly(c, r), poly(v, r)
        xc = c[1]+r*(2*c[2]+r*(3*c[3]+r*4*c[4]))
        vc = v[1]+r*(2*v[2]+r*(3*v[3]+r*4*v[4]))
        phase = model.w*(t+h*r)
        load = model.C*np.cos(phase)+model.S*np.sin(phase)+model.constant
        stiffness = W + (k if poly(c, mid) > 0 else 0.)
        dx = omega*(xc/h-vval)
        dv = vc/h+model.nu*vval+stiffness*xval-load
        rms = sqrt(np.dot(gw, dx*dx+dv*dv)/2)
        rem = hypot(model.C, model.S)*(model.w*h*b)**8/math.factorial(8)
        D += 2*b*h*(rms+2*rem)
    # A conservative upper bound on the entire polynomial in [0,1].
    pmax = c[0]+sum(max(0., a) for a in c[1:])
    R = (radius+D)*exp(free*h)
    if pmax+R/omega < 0:
        lower = upper = 0.
    else:
        R = (radius+D)*exp(active*h)
        lower = k*h*shifted_area(c, -R/omega)
        upper = k*h*shifted_area(c, R/omega)
    R += hypot(omega*(poly(c, 1.)-y[0]), poly(v, 1.)-y[1])
    return R, lower, upper


def positive_panels(c, roots, count):
    """Equal subdivisions of each positive subinterval of P."""
    b = [0., *roots, 1.]
    for l, r in zip(b, b[1:]):
        if r > l and poly(c, (l+r)/2) > 0.:
            yield from ((l+(r-l)*j/count, l+(r-l)*(j+1)/count) for j in range(count))


def hertz_moment(c, offset, lower, pieces):
    """Jensen and Cauchy bounds on the mean clipped 3/2 power."""
    a = c.copy()
    a[0] += offset
    x, w = GAUSS[8]
    total = 0.
    for l, r in positive_panels(a, zeroes(a), pieces):
        p = poly(a, (l+r)/2+(r-l)/2*x)
        m = max(0., w.dot(p)/2)
        m2 = max(m*m, w.dot(p*p)/2)
        total += (r-l)*(m**1.5 if lower else sqrt(m*m2))
    return total


def hertz_audit(model, h, c, v, roots, y, radius, ceiling, pieces=8):
    """Specialisation to x'' = -1 - k[x]_+^(3/2) on a unit time interval.
    The gap ceiling follows from x'' <= -1. No event times are used.
    """
    assert model.W == model.nu == model.C == model.S == 0.
    assert model.constant == -1. and model.p == 1.5
    k = model.k
    x, w = GAUSS[8]
    D = 0.
    divs = [0., *roots, 1.]
    for left, right in zip(divs, divs[1:]):
        if right <= left:
            continue
        positive = poly(c, (left+right)/2) > 0.
        n = pieces if positive else 1
        width = (right-left)/n
        s = left+(np.arange(n)[:, None]+(.5+.5*x))*width
        gap = poly(c, s)
        dx = (c[1]+s*(2*c[2]+s*(3*c[3]+s*4*c[4])))/h-poly(v, s)
        dv = (v[1]+s*(2*v[2]+s*(3*v[3]+s*4*v[4])))/h+1.
        if positive:
            mean = np.maximum(gap@w/2, 0.)
            moment2 = np.maximum((gap*gap)@w/2, mean*mean)
            dv += k*np.sqrt(mean[:, None])*(1.5*gap-.5*mean[:, None])
            D += h*width*k*sum(np.sqrt(mean*moment2)-mean**1.5)
        D += h*width*sum(np.sqrt((dx*dx+dv*dv)@w/2))
    upper_gap = c[0]+sum(max(0., a) for a in c[1:])
    R = (radius+D)*exp(.5*h)
    if upper_gap+R < 0:
        lower = upper = 0.
    else:
        lipschitz = 1.5*k*sqrt(max(upper_gap, ceiling, 0.))
        R = (radius+D)*exp(max(1., abs(1.-lipschitz))*h/2)
        lower = k*h*hertz_moment(c, -R, True, pieces)
        upper = k*h*hertz_moment(c, R, False, pieces)
    R += hypot(poly(c, 1.)-y[0], poly(v, 1.)-y[1])
    return R, lower, upper


@dataclass
class Result:
    impulse: float = 0.
    curve: float = 0.
    lower: float = 0.
    upper: float = 0.
    steps: int = 0
    calls: int = 0
    rejected: int = 0
    cuts: int = 0
    largest_h: float = 0.
    state_x: float = 0.
    state_v: float = 0.
    endpoint_flips: int = 0
    roots: int = 0
    stage_mask: int = 0
    sum_abs_defects: float = 0.
    negative_steps: int = 0
    negative_min: float = 0.


def simulate(model, t0, t1, y0, tol, method, *, first=None, cap=np.inf,
             budget=None, audit=False, diagnostics=False, nodes=16):
    """Advance without access to crossing times, widths or reference impulses.

    Local: veto a trial after the usual RK45 acceptance test, repeating
    from the saved state with half its last length. Reinitialisation calls
    are included. Audit is optional and cannot change this trajectory.
    """
    if method not in METHODS or (audit and method not in ("Local", "RK45")):
        raise ValueError("Unsupported integration method")
    augmented = method == "Augmented"
    cls = DOP853 if method == "DOP853" else RK45
    out = Result()
    radius, mode = 0., 0
    t, y = t0, np.array(y0, dtype=float)
    if augmented:
        y = np.append(y, 0.)
    forces = []
    budget = tol if budget is None else budget
    if budget <= 0:
        raise ValueError("The absolute impulse budget must be positive")

    def reaction(x):
        if method == "Restart":
            if not mode:
                return 0.
            return model.k*x if model.p == 1. else model.k*math.copysign(abs(x)**model.p, x)
        return model.reaction(x)

    def rhs(t, state):
        x, u = state[:2]
        q = reaction(x)
        forces.append(q)
        a = model.acc(t, x, u)-q
        return (u, a, q) if augmented else (u, a)

    while t < t1:
        forces.clear()
        solver = cls(rhs, t, y, t1, rtol=tol, atol=tol*1e-3, max_step=cap,
                     first_step=first)
        first = None
        while solver.status == "running":
            forces.clear()
            err = solver.step()
            if solver.status == "failed":
                raise ArithmeticError(err)
            h = solver.step_size
            n = cls.n_stages
            # The last n evaluations of an accepted FSAL step contain
            # stages 2,...,n and the endpoint derivative. Stage 1 is reused.
            if len(forces) < n:
                raise ArithmeticError("Unexpected stage count, check SciPy version")
            Q = np.array([reaction(y[0]), *forces[-n:]])
            step_j = h*np.dot(cls.B, Q[:n])
            curve = 0.
            cut = False
            if audit or method in ("Local", "Restart") or (diagnostics and method == "RK45"):
                z = solver.dense_output()
                c = np.append(y[0], h*z.Q[0])
                rt = zeroes(c)
                if method == "Local" or (diagnostics and method == "RK45"):
                    curve = model.k*h*area(c, rt, model.p, nodes)
                if method == "Local":
                    fail = (step_j < 0 or (step_j == 0 and curve > 0)
                            or abs(step_j-curve) > budget*h/(t1-t0))
                    if fail:
                        first = h/2
                        out.rejected += 1
                        if t+first <= t or out.rejected > 100000:
                            raise ArithmeticError("Impulse refinement exhausted precision")
                        break
                    out.sum_abs_defects += abs(step_j-curve)
                if audit:
                    v = np.append(y[1], h*z.Q[1])
                    if model.p == 1:
                        radius, lo, hi = audit_step(model, h, t, c, v, rt, solver.y, radius)
                    else:
                        ceiling = y0[0]+max(y0[1], 0.)**2/2
                        radius, lo, hi = hertz_audit(model, h, c, v, rt, solver.y,
                                                      radius, ceiling)
                    out.lower += lo
                    out.upper += hi
                if method == "Restart" and rt:
                    s = rt[0]
                    slope = c[1]+s*(2*c[2]+s*(3*c[3]+s*4*c[4]))
                    if slope*(1-2*mode) <= 0 or t+h*s <= t:
                        raise ArithmeticError("Non-transverse or inconsistent branch change")
                    step_j = h*Q.dot(RK45.P).dot(s**np.arange(1., 5.))
                    t += h*s
                    y = np.array([0., z(t)[1]])
                    mode = 1-mode
                    out.cuts += 1
                    cut = True
                if diagnostics:
                    out.roots += len(rt)
                    for j, q in enumerate(Q):
                        if q > 0:
                            out.stage_mask |= 1 << j
            out.steps += 1
            out.largest_h = max(h, out.largest_h)
            out.impulse += step_j
            if step_j < 0.:
                out.negative_steps += 1
                out.negative_min = min(step_j, out.negative_min)
            out.curve += curve
            if cut:
                break
            if y[0]*solver.y[0] < 0:
                out.endpoint_flips += 1
            t, y = solver.t, solver.y
        out.calls += solver.nfev
    if augmented and abs(y[2]-out.impulse) > 1e-12*(1+abs(y[2])):
        raise ArithmeticError("Unmatched passive stage sum")
    if method == "Local":
        assert out.sum_abs_defects <= budget*(1+1e-10)
        assert out.negative_steps == 0
    out.state_x, out.state_v = y[:2]
    return out


def refined(model, t0, t1, y, target=.01, tol=1e-3, max_passes=6, first=None, local=True):
    """Repeat full integrations until the relative-impulse test passes."""
    cap = np.inf
    work, history = 0, []
    for i in range(max_passes):
        sol = simulate(model, t0, t1, y, tol, "Local" if local else "RK45", cap=cap, audit=True,
                       first=first if i == 0 else None)
        work += sol.calls
        L, U = sol.lower, sol.upper

        ratio = max(abs(sol.impulse/L-1), abs(sol.impulse/U-1)) if L > 0 else np.inf
        history.append((tol, cap, sol, ratio))
        if ratio <= target:
            return sol, work, history
        cap = sol.largest_h/2
        tol *= .01
    return None, work, history


def matrix_reference(model, d):
    """Propagate [x, v, cos(wt), sin(wt), 1, integral of the reaction]."""
    m = model
    M = np.array([[0, 1, 0, 0, 0, 0], [-m.W, -m.nu, m.C, m.S, m.constant, 0],
                  [0, 0, 0, -m.w, 0, 0], [0, 0, m.w, 0, 0, 0],
                  [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]], dtype=float)
    active = M.copy()
    active[1, 0] -= m.k
    active[5, 0] = m.k
    data = np.array([0., incoming(-d, d)[1], cos(m.w*d), -sin(m.w*d), 1., 0.])

    def arc(t):
        return expm((t+d)*active) @ data

    end = brentq(lambda t: arc(t)[0], 0., 2*d, xtol=1e-17)
    return end, (expm((.25-end)*M) @ arc(end))[[0, 1, 5]]


def verify_reference(d):
    m = driven(d)
    end, final = matrix_reference(m, d)

    def rhs(t, state):
        x, u, _ = state
        q = m.reaction(x)
        return u, m.acc(t, x, u)-q, q

    rows = []
    for div in (8, 32):
        result = solve_ivp(rhs, (-.5, .25), np.r_[incoming(-.5, d), 0.],
                           method="DOP853", rtol=1e-13, atol=1e-15,
                           max_step=d/div, events=lambda t, y: y[0])
        assert result.success and len(result.t_events[0]) == 2
        diff = np.r_[result.t_events[0]-[-d, end], result.y[:, -1]-final]
        assert max(abs(diff)) < 1e-11
        rows.append(dict(d=d, max_step=d/div, entry=-d, release=end, x=final[0],
                         v=final[1], J=final[2], max_error=max(abs(diff))))
    return rows


def free_height(t0, d, tol):
    """Maximise the quartics of the entirely free integration."""
    m = driven(d)
    rk = RK45(lambda t,y: (y[1], m.acc(t, *y)), t0, incoming(t0, d),
              .25, rtol=tol, atol=tol*1e-3)
    best = rk.y[0]
    while rk.status == "running":
        rk.step()
        if rk.status == "failed":
            raise ArithmeticError("Free solution failed")
        z = rk.dense_output()
        c = np.r_[z.y_old[0], z.h*z.Q[0]]
        best = max(best, poly(c, 1.))
        for r in np.roots((np.arange(1,5)*c[1:])[::-1]):
            if r.imag == 0 and 0 < r.real < 1:
                best = max(best, poly(c, r.real))
    return best


def phases(i, n):
    return -.5+.25*(i+.5)/n


def driven_task(job):
    """One width and one starting time, all tolerances and all comparators."""
    d, i, n, target = job
    t = phases(i, n)
    m = driven(d)
    state = incoming(t, d)
    _, ref = matrix_reference(m, d)
    key = dict(d=d, i=i, t0=t, reference=ref[2])
    tests, passes = [], []
    for tol in TOLS:
        free = free_height(t, d, tol) if d == 1/1024 and tol in (1e-3, 1e-7) else None
        for name in METHODS:
            z = simulate(m, t, .25, state, tol, name, diagnostics=name=="RK45")
            tests.append(dict(**key, tol=tol, method=name, **asdict(z),
                              error=abs(z.impulse/ref[2]-1),
                              x_error=abs(z.state_x-ref[0]), v_error=abs(z.state_v-ref[1]),
                              free_max=free))
    z, calls, hist = refined(m, t, .25, state, target=target)
    for j, (tol, cap, val, ratio) in enumerate(hist):
        passes.append(dict(**key, sweep=j+1, tol=tol, cap=cap, **asdict(val),
                           error=abs(val.impulse/ref[2]-1), bound=ratio,
                           enclosed=int(val.lower <= ref[2] <= val.upper),
                           accepted=int(ratio <= target), total_calls=calls))
    return tests, passes


def ballistic_task(job):
    """Shift one linear or Hertzian pulse across an initially proposed unit step."""
    power, i, n = job
    k, r = 64., 1/32
    theta = r+(1-2*r)*(i+.5)/n
    y = ballistic(r, theta)
    m = Model(k, power)
    dt, ref = primitive_time(r, k, power)
    rows = []
    for tol in TOLS:
        for name in METHODS:
            v = simulate(m, 0., 1., y, tol, name, first=1.)
            alt = None
            if name == "Local" and power != 1:
                z = simulate(m, 0., 1., y, tol, name, first=1., nodes=32)
                alt = abs(z.impulse-v.impulse)/ref
            rows.append(dict(power=power, theta=theta, i=i, tol=tol, method=name,
                             duration=dt, reference=ref, **asdict(v),
                             error=abs(v.impulse/ref-1), doubled_difference=alt))
    return rows


def save_rows(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def ensemble(folder, n, b, workers, target=.01):
    from multiprocessing import get_context
    driven_rows, passes, ball_rows = [], [], []
    jobs = [(d, i, n, target) for d in (1/256, 1/1024) for i in range(n)]
    grid = [(p, i, b) for p in (1., 1.5) for i in range(b)]
    with get_context("spawn").Pool(workers) as pool:
        for a, z in pool.imap(driven_task, jobs, chunksize=4):
            driven_rows.extend(a)
            passes.extend(z)
        save_rows(folder/"driven.csv", driven_rows)
        save_rows(folder/"refinement.csv", passes)
        for res in pool.imap(ballistic_task, grid, chunksize=4):
            ball_rows.extend(res)
    save_rows(folder/"ballistic.csv", ball_rows)
    return driven_rows, passes, ball_rows


def ballistic_refinement(job):
    power, i, n = job
    k, r = 64., 1/32
    theta = r+(1-2*r)*(i+.5)/n
    ref = primitive_time(r, k, power)[1]
    res, calls, hist = refined(Model(k, power), 0., 1., ballistic(r, theta), first=1.)
    rows = []
    for j, (tol, cap, val, ratio) in enumerate(hist):
        rows.append(dict(power=power, i=i, theta=theta, reference=ref,
                         sweep=j+1, tol=tol, cap=cap, **asdict(val),
                         error=abs(val.impulse/ref-1), bound=ratio,
                         enclosed=int(val.lower <= ref <= val.upper),
                         accepted=int(ratio <= .01), total_calls=calls))
    return rows


def ballistic_bounds(folder, b, workers):
    from multiprocessing import get_context
    jobs = [(p, i, b) for p in (1., 1.5) for i in range(b)]
    data = []
    with get_context("spawn").Pool(workers) as pool:
        for group in pool.imap(ballistic_refinement, jobs, chunksize=4):
            data.extend(group)
    save_rows(folder/"ballistic_refinement.csv", data)
    return data


def ablation_task(job):
    family, i, n = job
    if family.startswith("B"):
        p = 1. if family == "B1" else 1.5
        r = 1/32
        theta = r+(1-2*r)*(i+.5)/n
        m, start, stop, y, proposal = Model(64., p), 0., 1., ballistic(r, theta), 1.
        ref = primitive_time(r, 64., p)[1]
    else:
        d = 1/int(family[1:])
        start, stop, m = phases(i, n), .25, driven(d)
        y, proposal = incoming(start, d), None
        ref = matrix_reference(m, d)[1][2]
    sol, work, history = refined(m, start, stop, y, first=proposal, local=False)
    candidate = history[-1][2]
    return dict(case=family, i=i, passes=len(history), total_calls=work,
                accepted=int(sol is not None), error=abs(candidate.impulse/ref-1),
                bound=history[-1][3], reference=ref, lower=candidate.lower,
                upper=candidate.upper, final_impulse=candidate.impulse,
                negative_steps=candidate.negative_steps, negative_min=candidate.negative_min,
                inside=sum(s.lower <= ref <= s.upper for _, _, s, _ in history))


def ablation(folder, n, b, workers):
    from multiprocessing import get_context
    jobs = [(label, i, count)
            for label, count in (("B1", b), ("B1.5", b), ("D256", n), ("D1024", n))
            for i in range(count)]
    with get_context("spawn").Pool(workers) as pool:
        rows = list(pool.imap(ablation_task, jobs, chunksize=4))
    save_rows(folder/"ablation.csv", rows)
    return rows


def rational_checks(folder, quick=False):
    """Verify the algebra of the pair and compare two exact classifications."""
    F = Fraction
    def row(s):
        return list(map(F, s.split()))

    def dot(w, u):
        return sum(a*b for a, b in zip(w, u))

    A = [[], row("1/5"), row("3/40 9/40"), row("44/45 -56/15 32/9"),
         row("19372/6561 -25360/2187 64448/6561 -212/729"),
         row("9017/3168 -355/33 46732/5247 49/176 -5103/18656"),
         row("35/384 0 500/1113 125/192 -2187/6784 11/84")]
    bhat = row("5179/57600 0 7571/16695 393/640 -92097/339200 187/2100 1/40")
    b = A[-1]+[F(0)]
    c = [sum(a) for a in A]
    nodes = c[2:5]
    cols = [[a[j] if j < len(a) else F(0) for a in A] for j in range(7)]
    A2e = [dot(a, cols[1]) for a in A]
    assert A2e == row("0 0 0 4/5 7208/2187 91/22 0")
    assert [s*s/2-dot(a, c) for a, s in zip(A, c)] == row("0 1/50 0 0 0 0 0")
    block = [b, bhat]+[[dot(w, col) for col in cols] for w in (b, bhat)]
    assert all(a[1] == 0 for a in block)

    def det(M):
        if len(M) == 1:
            return M[0][0]
        return sum((-1)**j*z*det([a[:j]+a[j+1:] for a in M[1:]])
                   for j, z in enumerate(M[0]))

    assert np.isclose(RK45.B @ (RK45.C**1.5), .400448775569595, atol=1e-14, rtol=0.)
    assert det([a[2:6] for a in block]) == F(4191, 303923200)
    assert np.allclose(RK45.B, list(map(float, b[:-1])), atol=1e-15, rtol=0.)
    for v, u in ((np.ones(7), [1, 0, 0, 0]), (c, [0, .5, 0, 0]),
                 (cols[1], [0]*4), (np.eye(7)[1], [0]*4)):
        assert np.allclose(RK45.P.T @ np.array(v, float), u, atol=1e-13, rtol=0.)

    def trial(t, r2, k, power):
        x, v, a, loads = (r2-t*t)/2, [], [], []
        for w in A:
            v.append(t+dot(w, a))
            loads.append(k*max(x+dot(w, v), 0)**power)
            a.append(-1-loads[-1])
        return x, v, a, loads

    count = 64 if quick else 4096
    grid = []
    gaps = row("3/10 1/2 4/45 1/9")
    for r in row("1/32 1/16 1/8 3/16 1/4"):
        both = second = 0
        for j in range(count):
            t = r+(1-2*r)*F(2*j+1, 2*count)
            _, v, a, _ = trial(t, r*r, 64, 1)
            free = all(dot(w, v) == t-F(1, 2) and dot(w, a) == -1 for w in (b, bhat))
            assert free == (min(abs(t-c0) for c0 in nodes) >= r)
            both += free
            second += free and a[1] < -1
        length = sum(max(g-2*r, 0) for g in gaps)/(1-2*r)
        grid.append(dict(r=r, fraction=float(length), trials=count, both=both,
                         all_zero=both-second, second_only=second))
    save_rows(folder/"rational.csv", grid)
    # Two positive reactions cancel in the principal velocity update alone.
    t = F(43, 50)
    r2 = sum(b[i]*(t-c[i])**2 for i in (3, 4))/(b[3]+b[4])
    _, v, a, _ = trial(t, r2, 1, 1)
    assert r2 == F(105561, 16722500)
    assert [-1-z for z in a] == row("0 0 0 1134/836125 1484/541809 0 0")
    assert dot(b, a) == -1 and dot(b, v)-t+F(1, 2) == -F(21, 267560)
    assert dot(bhat, a)+1 == -F(1491, 16722500)

    def negative(r, t, k, power):
        x, v, a, loads = trial(t, r*r, k, power)
        assert [i+1 for i, z in enumerate(loads) if z > 0] == [5]
        sx = 1e-6+1e-3*max(abs(x), abs(x+dot(b, v)))
        sv = 1e-6+1e-3*max(t, abs(t+dot(b, a)))
        E = hypot((dot(b, v)-dot(bhat, v))/sx, (dot(b, a)-dot(bhat, a))/sv)/sqrt(2.)
        J = dot(b, loads)
        assert E < 1 and J < 0
        return dict(r=r, theta=t, k=k, power=power, impulse=J, norm=E)

    trials = [negative(2.**-j, 8/9, BETA**2, 1.) for j in range(4, 11)]
    for u in trials:
        u["reference"] = primitive_time(u["r"], u["k"], 1.)[1]
        u["ratio"] = u["impulse"]/u["reference"]
    save_rows(folder/"centred.csv", trials)
    tests = [negative(r, 8/9+r*i/64, k, p) for p in (1., 1.5, 2.)
             for k in (BETA**2, 64.) for j in range(7, 13)
             for r in [2.**-j] for i in range(-63, 64)]
    save_rows(folder/"sign.csv", tests)


def timing(folder, quick):
    """Sequential wall times. The timed block excludes references and file I/O."""
    d = 1/1024
    model = driven(d)
    names = METHODS+("Global", "Combined")
    cases = [(phases(i, 256), incoming(phases(i, 256), d)) for i in range(8, 256, 16)]
    if quick:
        cases = cases[:2]

    def run(name, t, y):
        if name in METHODS:
            return simulate(model, t, .25, y, 1e-7, name).calls
        res, count, _ = refined(model, t, .25, y, local=name == "Combined")
        if res is None:
            raise ArithmeticError("Unresolved benchmark trajectory")
        return count

    for name in names:
        run(name, *cases[0])
    rows = []
    for i in range(1 if quick else 5):
        for name in names[i:]+names[:i]:
            start = time.perf_counter()
            work = sum(run(name, t, y) for t, y in cases)
            dt = time.perf_counter()-start
            rows.append(dict(method=name, repeat=i+1, cases=len(cases),
                             calls_per_case=work/len(cases), ms_per_case=1e3*dt/len(cases)))
    save_rows(folder/"timing.csv", rows)
    summary = []
    for name in names:
        data = [z for z in rows if z["method"] == name]
        elapsed = [z["ms_per_case"] for z in data]
        summary.append(dict(method=name, calls=data[0]["calls_per_case"],
                            minimum_ms=min(elapsed), median_ms=np.median(elapsed),
                            maximum_ms=max(elapsed)))
    save_rows(folder/"timing_summary.csv", summary)


def summarise(folder, driven_rows, passes, ball_rows, ballistic_passes, ablated):
    """Vector-free CSV summaries. 'error' and 'bound' are fractions, not percents."""
    basic, accepted = [], []
    for key, group, log in (("power", ball_rows, ballistic_passes),
                            ("d", driven_rows, passes)):
        for value in sorted({z[key] for z in group}, reverse=(key == "d")):
            label = "D"+str(round(1/value)) if key == "d" else "B"+format(value, "g")
            for tau in TOLS:
                for name in METHODS:
                    data = [z for z in group if z[key] == value and z["tol"] == tau
                            and z["method"] == name]
                    errors = [z["error"] for z in data]
                    basic.append(dict(case=label, method=name, tol=tau, n=len(data),
                                      zeros=sum(z["impulse"] == 0 for z in data),
                                      negative=sum(z["impulse"] < 0 for z in data),
                                      negative_steps=sum(z["negative_steps"] for z in data),
                                      median=np.median(errors), worst=max(errors),
                                      calls=np.mean([z["calls"] for z in data])))
            full = [z for z in log if z[key] == value and z["accepted"]]
            raw = [z for z in ablated if z["case"] == label and z["accepted"]]
            for name, rows, field in (("Combined", full, "sweep"), ("Global", raw, "passes")):
                accepted.append(dict(case=label, method=name, n=len(rows),
                                     runs=len(data), mean_passes=np.mean([z[field] for z in rows]),
                                     calls=np.mean([z["total_calls"] for z in rows]),
                                     bound=max((z["bound"] for z in rows), default=np.nan),
                                     worst=max((z["error"] for z in rows), default=np.nan),
                                     negative_steps=sum(z["negative_steps"] for z in rows)))
    save_rows(folder/"fixed_summary.csv", basic)
    save_rows(folder/"target_summary.csv", accepted)
    return basic, accepted


def figures(folder, summary, passes, ball):
    """Create all four manuscript figures from the equations and the run records."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9,
                         "mathtext.fontset": "dejavuserif", "axes.linewidth": .7,
                         "legend.frameon": False, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelpad": 3.,
                         "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                         "lines.linewidth": 1.35, "legend.fontsize": 8.4})
    blue, red, ink, green, violet = "#175e88", "#b34318", "#26333d", "#09775e", "#6b4c95"

    def panels(height):
        fig, axes = plt.subplots(1, 2, figsize=(6.22, height), layout="constrained")
        for ax in axes:
            ax.grid(axis="y", color="#dce3e7", linewidth=.55)
            ax.set_axisbelow(True)
        return fig, axes

    def save(fig, j):
        fig.savefig(folder/f"fig{j}.png", dpi=600, facecolor="white")
        plt.close(fig)

    fig, (a, b) = panels(2.66)
    for l, u in zip([0, .3, .8, 8/9], [.3, .8, 8/9, 1.]):
        th = np.linspace(l, u, 2001)
        top = np.minimum(th-l, u-th)
        a.fill_between(th, 0, top, fc="#c3dfec", ec=blue, lw=.85)
        start = np.sqrt(np.maximum((th-.2)**2-.04, 0))
        a.fill_between(th, start, top, where=top > start, fc="#f6c9ad",
                       ec=red, lw=.6, hatch="////")
    a.legend(handles=[Patch(fc="#c3dfec", ec=blue, label="All forces zero"),
                      Patch(fc="#f6c9ad", ec=red, hatch="////", label="Only stage 2 acts")],
             loc="upper left")
    a.set(xlim=(0, 1), ylim=(0, .38), xlabel=r"Apex location, $\theta$",
          ylabel=r"Half-width, $r$", xticks=[0, .15, .3, .55, .8, 1],
          xticklabels=["0", "0.15", "0.3", "0.55", "0.8", "1"],
          yticks=[0, .05, .1, .15, .2, .25, .30])
    a.axhline(1/8, ls="--", lw=.78, c=ink)
    a.scatter([.15, .55], [.125]*2, s=14, c=ink, zorder=6)
    r, theta, H = .125, .55, 8.
    entry = theta-r
    end = entry+2*atan(H*r)/H
    t = np.linspace(.35, .72, 901)
    u = t-entry
    free = (r*r-(t-theta)**2)/2
    active = r*np.sin(H*u)/H+(np.cos(H*u)-1)/H**2
    exact = np.where(t < entry, free, np.where(t < end, active, -r*(t-end)-(t-end)**2/2))
    b.axhline(0, c=ink, lw=.75)
    b.plot(t, 1000*exact, c=blue, label="Exact motion")
    b.plot(t, 1000*free, c=red, ls="--", label="Free flight")
    b.scatter([entry, end], [0, 0], ec=blue, fc="white", s=21, zorder=5)
    b.plot([theta+r], [0], color=red, ms=4, marker="s", zorder=5)
    b.legend(loc="upper right")
    b.set(xlim=(.343, .726), xticks=[.35, .45, .55, .65], ylim=(-19, 19),
          xlabel=r"Fraction of step, $s$", ylabel=r"Position, $10^3 x/(a h^2)$",
          yticks=[-15, -10, -5, 0, 5, 10, 15])
    save(fig, 1)

    fig, (a, b) = panels(2.56)
    r = 1/32
    theta = np.sort(np.r_[np.linspace(r, 1-r, 3001), 8/9, .3, .8])
    x0 = (r*r-theta**2)/2
    X = np.zeros((6, len(theta)))
    V, acc = X.copy(), X.copy()
    for i in range(6):
        row = RK45.A[i, :i]
        X[i] = x0+row@V[:i]
        V[i] = theta+row@acc[:i]
        acc[i] = -1.-BETA**2*np.maximum(X[i], 0)
    ref = primitive_time(r, BETA**2, 1)[1]
    ratio = (RK45.B @ (BETA**2*np.maximum(X, 0)))/ref
    a.plot(theta, ratio, c=blue)
    a.axhline(1, lw=.95, ls="--", c=ink)
    a.fill_between(theta, ratio, 0, where=ratio < 0, color="#fae1cf")
    a.plot(8/9, ratio[np.searchsorted(theta, 8/9)], "o", color=red, ms=4.1)
    a.text(.055, 2.45, "Exact ratio = 1", fontsize=8.2)
    a.set(xlim=(0, 1), xlabel=r"Apex location, $\theta$", ylabel=r"Impulse ratio, $J_h/J$",
          ylim=(-10, 18), yticks=[-8, -4, 0, 4, 8, 12, 16])
    inv = 2**np.arange(4., 11.)
    r = 1/inv
    q = -(RK45.B[4]*BETA**2*r**2/2)/(2*(r-np.arctan(BETA*r)/BETA))
    b.loglog(inv, q, c=red, marker="o", ms=4, label=r"$-J_h/J$")
    b.loglog(inv, -3*RK45.B[4]/(4*r), c=ink, lw=1.15, ls="--", label=r"$3|b_5|/(4r)$")
    b.legend(loc="upper left")
    b.set(xticks=[16, 64, 256, 1024], xticklabels=["16", "64", "256", "1024"],
          xlabel=r"Inverse half-width, $1/r$", ylabel="Magnitude of negative ratio")
    b.minorticks_off()
    save(fig, 2)

    fig, (a, b) = panels(2.95)
    cols = (blue, red, violet, green, ink)
    for name, col, symbol, ls in zip(METHODS, cols, "os^x+", ("-", "--", ":", "-", "--")):
        data = [z for z in summary if z["case"] == "D1024" and z["method"] == name]
        for ax, field in ((a, "zeros"), (b, "worst")):
            ax.plot(TOLS, [z[field] for z in data], c=col, marker=symbol, markersize=4.5,
                    label=name, ls=ls, mfc="white", lw=1.25)
    for ax in (a, b):
        ax.set(xscale="log", xlim=(2e-3, 5e-10), xticks=TOLS, xlabel=r"Relative tolerance, $\tau$")
    a.set_ylabel("Zero impulses")
    b.set(yscale="log", ylabel="Maximum relative error", ylim=(1.5e-5, 5e3))
    b.axhline(.01, ls=":", c="#63727d", lw=.9)
    fig.set_layout_engine("constrained", rect=(0, 0, 1, .87))
    fig.legend(*a.get_legend_handles_labels(), loc="upper center", ncol=5,
               columnspacing=.95, handlelength=1.6, handletextpad=.3)
    save(fig, 3)

    fig, (a, b) = panels(2.92)
    for axis, data, key, groups in (
            (a, ball, "power", [(1., "Linear", blue, "o"), (1.5, "Hertz", red, "^")]),
            (b, passes, "d", [(1/256, r"$d=1/256$", green, "s"),
                              (1/1024, r"$d=1/1024$", violet, "o")])):
        use = [z for z in data if z["accepted"] and z["error"] > 0.]
        if not use:
            continue
        lo = 10.**math.floor(math.log10(min(z["error"] for z in use)))
        edge = 10.**math.floor(math.log10(min(z["bound"] for z in use)))
        axis.plot([edge, .01], [edge, .01], c=ink, lw=1., ls="--")
        for value, name, col, mark in groups:
            g = [z for z in use if z[key] == value]
            axis.scatter([z["bound"] for z in g], [z["error"] for z in g], s=10,
                         facecolors="none", edgecolors=col, marker=mark, label=name, lw=.65)
        axis.set(xscale="log", yscale="log", xlim=(edge*.9, .013),
                 ylim=(lo*.9, .013), xlabel=r"Computed upper bound, $\mathcal{B}$")
        axis.legend(loc="lower right", handletextpad=.3, frameon=True, edgecolor="white")
    a.set_ylabel("Measured relative error")
    save(fig, 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=None, help="Directory for CSV, PNG and JSON")
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 4),
                        help="Parallel workers in the sweeps. Timings always run sequentially.")
    parser.add_argument("--quick", action="store_true", help="Small smoke test, not paper data")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be a positive integer")
    if not __debug__:
        parser.error("Run without -O so the consistency checks remain enabled")
    folder = args.out or Path("smoke" if args.quick else "results")
    folder.mkdir(parents=True, exist_ok=True)
    n, b = (8, 4) if args.quick else (256, 128)
    import matplotlib
    manifest = dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                    matplotlib=matplotlib.__version__, platform=platform.platform(),
                    quick=args.quick, workers=args.workers, driven_phases=n,
                    ballistic_phases=b, tolerances=TOLS, relative_target=.01,
                    absolute_to_relative=.001, maximum_passes=6, retry_factor=.01,
                    notes=["Timings vary by host. Error columns are fractional.",
                           "Calls count RHS evaluations only. Zero means exactly zero.",
                           "In histories total_calls is the final cost of the whole run.",
                           "Blank fields indicate inapplicable diagnostics.",
                           "Bounds are evaluated in binary64 without outward rounding."])
    print("Checking rational identities, sign tests and references...", flush=True)
    rational_checks(folder, args.quick)
    save_rows(folder/"references.csv", [row for d in (1/256, 1/1024) for row in verify_reference(d)])
    print("Integrating phase sweeps and checking the relative target...", flush=True)
    runs, hist, balls = ensemble(folder, n, b, args.workers)
    bhist = ballistic_bounds(folder, b, args.workers)
    print("Running the residual test without local vetoes...", flush=True)
    raw = ablation(folder, n, b, args.workers)
    summary, comparison = summarise(folder, runs, hist, balls, bhist, raw)
    print("Measuring sequential wall times...", flush=True)
    timing(folder, args.quick)
    figures(folder, summary, hist, bhist)
    all_passes = hist+bhist
    manifest.update(passes=len(all_passes), enclosed=sum(z["enclosed"] for z in all_passes),
                    accepted=sum(z["accepted"] for z in all_passes),
                    trajectories=2*(n+b), global_enclosed=sum(z["inside"] for z in raw),
                    global_passes=sum(z["passes"] for z in raw),
                    doubled_max=max(z["doubled_difference"] or 0. for z in balls))
    (folder/"manifest.json").write_text(
        json.dumps(manifest, indent=2, default=lambda v: v.item())+"\n", encoding="utf-8")
    print("Case   Test       Accepted    Max. rel. error   Mean RHS calls")
    for z in comparison:
        print(f"{z['case']:<7}{z['method']:<11}{z['n']:>3}/{z['runs']:<3}"
              f"     {z['worst']:>12.6%}   {z['calls']:>10.1f}")
    print(f"All files saved to {folder.resolve()}")


if __name__ == "__main__":
    main()
