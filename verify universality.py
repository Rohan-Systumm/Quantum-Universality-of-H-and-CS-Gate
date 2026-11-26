#!/usr/bin/env python3
"""
Numerical verification of the universality of the gate set {H, Lambda(S)}.

Companion to the report "Universality of the Gate Set {H, Lambda(S)}:
A Five-Step Density Proof in SU(4)" (Rohan Anand, CSE 499).

Every matrix is rebuilt from H and Lambda(S) alone, and each step of the
proof is checked numerically (and, where possible, exactly with SymPy):

  0. U1, U2 built from circuits match the matrices in the report
  1. U1, U2 fix |00> and |s>; V = span{|v1>, |v2>} is invariant
  2. A1 = U2^-1 U1 and A2 = U1 U2^-1 restricted to V are in SU(2),
     have trace 1/2, and rotate about the axes m_A, m_B
  3. e^{i theta/2} = (1 + i sqrt15)/4 is NOT a root of unity (exact proof)
  4. A3, A4 (conjugated by Lambda(S)) have the same matrices on W
  5. Lie closure: A1..A4 generate an 8-dim algebra (su(3) on |00>-perp);
     adding the H(x)H conjugates gives all 15 dims of su(4)
  6. Density demo: powers of A1 approximate any rotation about its axis

Usage:  python3 verify_universality.py
Requires: numpy, scipy, sympy
"""

import itertools

import numpy as np
import sympy as sp
from scipy.linalg import logm

TOL = 1e-12
results = []  # (description, max error, passed)


def check(desc, err, tol=TOL):
    ok = err < tol
    results.append((desc, err, ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {desc:<58s} err = {err:.2e}")
    return ok


def err(A, B):
    return float(np.max(np.abs(np.asarray(A) - np.asarray(B))))


def ket(bits):
    """Computational basis state |b1 b2> in ordering {00, 01, 10, 11}."""
    v = np.zeros(4, dtype=complex)
    v[int(bits, 2)] = 1
    return v


# ---------------------------------------------------------------------------
# Basic gates
# ---------------------------------------------------------------------------
I2 = np.eye(2, dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
S = np.diag([1, 1j])
LS = np.diag([1, 1, 1, 1j])  # controlled phase Lambda(S)
HH = np.kron(H, H)

paulis = [
    np.array([[0, 1], [1, 0]], dtype=complex),
    np.array([[0, -1j], [1j, 0]], dtype=complex),
    np.array([[1, 0], [0, -1]], dtype=complex),
]

print("=" * 78)
print("Step 0: Build U1 and U2 from H and Lambda(S)")
print("=" * 78)
# U1 mixes |01> and |11>  -> H acts on the first qubit
# U2 mixes |10> and |11>  -> H acts on the second qubit
U1 = np.kron(H, I2) @ LS @ np.kron(H, I2)
U2 = np.kron(I2, H) @ LS @ np.kron(I2, H)

p, m = (1 + 1j) / 2, (1 - 1j) / 2
U1_report = np.array([[1, 0, 0, 0], [0, p, 0, m], [0, 0, 1, 0], [0, m, 0, p]])
U2_report = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, p, m], [0, 0, m, p]])
check("U1 = (H x I) Lambda(S) (H x I) matches report", err(U1, U1_report))
check("U2 = (I x H) Lambda(S) (I x H) matches report", err(U2, U2_report))
check("U1 is unitary", err(U1.conj().T @ U1, np.eye(4)))
check("U2 is unitary", err(U2.conj().T @ U2, np.eye(4)))

print("\n" + "=" * 78)
print("Step 0b: Fixed states and the invariant subspace V")
print("=" * 78)
k00, k01, k10, k11 = (ket(b) for b in ("00", "01", "10", "11"))
s = (k01 + k10 + k11) / np.sqrt(3)
v1 = (k01 - k10) / np.sqrt(2)
v2 = (k01 + k10 - 2 * k11) / np.sqrt(6)

for name, U in (("U1", U1), ("U2", U2)):
    check(f"{name}|00> = |00>", err(U @ k00, k00))
    check(f"{name}|s>  = |s>", err(U @ s, s))

basis = np.column_stack([k00, s, v1, v2])
check("{|00>, |s>, |v1>, |v2>} is orthonormal", err(basis.conj().T @ basis, np.eye(4)))

PV = np.column_stack([v1, v2])  # 4x2 isometry onto V


def restrict(U, P):
    return P.conj().T @ U @ P


r3 = np.sqrt(3)
U1V_report = np.array([[3 + 1j, r3 * (-1 + 1j)], [r3 * (-1 + 1j), 1 + 3j]]) / 4
U2V_report = np.array([[3 + 1j, r3 * (1 - 1j)], [r3 * (1 - 1j), 1 + 3j]]) / 4
check("U1|V matches report", err(restrict(U1, PV), U1V_report))
check("U2|V matches report", err(restrict(U2, PV), U2V_report))
# Invariance: U maps V into V (no leakage outside)
for name, U in (("U1", U1), ("U2", U2)):
    leak = U @ PV - PV @ restrict(U, PV)
    check(f"V is invariant under {name}", float(np.max(np.abs(leak))))

print("\n" + "=" * 78)
print("Step 1: A1 = U2^-1 U1 and A2 = U1 U2^-1 on V")
print("=" * 78)
A1 = U2.conj().T @ U1
A2 = U1 @ U2.conj().T
A1V, A2V = restrict(A1, PV), restrict(A2, PV)

A1V_report = np.array([[1, r3 * (-1 + 2j)], [r3 * (1 + 2j), 1]]) / 4
A2V_report = np.array([[1, r3 * (1 + 2j)], [r3 * (-1 + 2j), 1]]) / 4
check("A1|V matches report", err(A1V, A1V_report))
check("A2|V matches report", err(A2V, A2V_report))
for name, A in (("A1|V", A1V), ("A2|V", A2V)):
    check(f"{name} is unitary", err(A.conj().T @ A, np.eye(2)))
    check(f"det({name}) = 1", abs(np.linalg.det(A) - 1))
    check(f"tr({name}) = 1/2", abs(np.trace(A) - 0.5))

cos_half = 0.25
sin_half = np.sqrt(15) / 4
theta = 2 * np.arccos(cos_half)
print(f"  rotation angle theta = {theta:.12f} rad = {np.degrees(theta):.8f} deg")
print(f"  theta / pi           = {theta / np.pi:.12f}")


def axis_of(A):
    """Extract unit axis m from A = cos(t/2) I - i sin(t/2) m.sigma."""
    return np.array([np.real(1j * np.trace(A @ P) / 2) for P in paulis]) / sin_half


mA, mB = axis_of(A1V), axis_of(A2V)
r5 = np.sqrt(5)
check("axis of A1 = (-2/sqrt5,  1/sqrt5, 0)", err(mA, [-2 / r5, 1 / r5, 0]))
check("axis of A2 = (-2/sqrt5, -1/sqrt5, 0)", err(mB, [-2 / r5, -1 / r5, 0]))
check("m_A x m_B = (0, 0, 4/5)  (axes not parallel)", err(np.cross(mA, mB), [0, 0, 0.8]))
for name, A, mvec in (("A1", A1V, mA), ("A2", A2V, mB)):
    rebuilt = cos_half * I2 - 1j * sin_half * sum(c * P for c, P in zip(mvec, paulis))
    check(f"{name}|V = cos(t/2) I - i sin(t/2) m.sigma", err(A, rebuilt))

print("\n" + "=" * 78)
print("Step 1b: e^{i theta/2} = (1 + i sqrt15)/4 is not a root of unity (exact)")
print("=" * 78)
x = sp.symbols("x")
z = (1 + sp.I * sp.sqrt(15)) / 4
minpoly = sp.minimal_polynomial(z, x)
print(f"  minimal polynomial over Q: {minpoly} = 0")
monic_integer = sp.Poly(minpoly, x).monic().all_coeffs()
is_alg_int = all(c.is_integer for c in monic_integer)
print(f"  monic form coefficients:   {monic_integer}")
print(f"  algebraic integer?         {is_alg_int}")
# Every root of unity is a root of x^n - 1, a monic integer polynomial, so it
# is an algebraic integer. z is not, hence z is not a root of unity and
# theta/pi is irrational.
ok = not is_alg_int and sp.simplify(sp.Abs(z) - 1) == 0
results.append(("e^{i theta/2} is not a root of unity (exact)", 0.0, ok))
print(f"  [{'PASS' if ok else 'FAIL'}] |z| = 1 and z is not an algebraic integer"
      " -> theta/pi is irrational")

print("\n" + "=" * 78)
print("Step 2: A3, A4 = Lambda(S)-conjugates, acting on W")
print("=" * 78)
LSi = LS.conj().T
A3 = LS @ A1 @ LSi
A4 = LS @ A2 @ LSi
w2 = (k01 + k10 - 2j * k11) / np.sqrt(6)
check("Lambda(S)|v1> = |v1>", err(LS @ v1, v1))
check("Lambda(S)|v2> = |w2>", err(LS @ v2, w2))
PW = np.column_stack([v1, w2])
check("A3|W has the same matrix as A1|V", err(restrict(A3, PW), A1V_report))
check("A4|W has the same matrix as A2|V", err(restrict(A4, PW), A2V_report))
span_V3 = np.linalg.matrix_rank(np.column_stack([v1, v2, w2]), tol=1e-10)
check("span{v1, v2, w2} = |00>-perp (rank 3)", abs(span_V3 - 3))

print("\n" + "=" * 78)
print("Steps 3-5: Lie closure dimensions")
print("=" * 78)


def to_vec(X):
    return np.concatenate([X.real.ravel(), X.imag.ravel()])


def lie_closure_dim(gens, max_rounds=10):
    """Dimension of the real Lie algebra generated by skew-Hermitian gens."""
    basis_mats, basis_vecs = [], np.zeros((0, 32))

    def try_add(X):
        nonlocal basis_vecs
        v = to_vec(X)
        trial = np.vstack([basis_vecs, v])
        if np.linalg.matrix_rank(trial, tol=1e-9) > basis_vecs.shape[0]:
            basis_vecs = trial
            basis_mats.append(X)
            return True
        return False

    for g in gens:
        try_add(g)
    for _ in range(max_rounds):
        grew = False
        for X, Y in itertools.combinations(list(basis_mats), 2):
            grew |= try_add(X @ Y - Y @ X)
        if not grew:
            break
    return len(basis_mats)


def generator(U):
    """Skew-Hermitian, traceless log of U. Valid as a Lie algebra element
    because theta/pi is irrational, so the closure of {U^n} contains exp(tX)."""
    X = logm(U)
    X = (X - X.conj().T) / 2
    return X - np.trace(X) / 4 * np.eye(4)


G1_gens = [generator(A) for A in (A1, A2, A3, A4)]
G2_gens = [HH @ X @ HH for X in G1_gens]

dim_V = lie_closure_dim(G1_gens[:2])
dim_G1 = lie_closure_dim(G1_gens)
dim_G2 = lie_closure_dim(G2_gens)
dim_all = lie_closure_dim(G1_gens + G2_gens)
print(f"  Lie<A1, A2>                    dim = {dim_V:2d}   (su(2) has dim 3)")
print(f"  Lie<A1, A2, A3, A4>            dim = {dim_G1:2d}   (su(3) has dim 8)")
print(f"  Lie<(H x H) A_k (H x H)>       dim = {dim_G2:2d}   (su(3) has dim 8)")
print(f"  Lie<all of the above>          dim = {dim_all:2d}   (su(4) has dim 15)")
check("Step 1: <A1, A2> closes on su(2)", abs(dim_V - 3))
check("Step 3: <A1..A4> closes on su(3)", abs(dim_G1 - 8))
check("Step 4: H x H conjugates close on su(3)", abs(dim_G2 - 8))
check("Step 5: both together generate all of su(4)", abs(dim_all - 15))
check("G1 fixes |00>", max(float(np.max(np.abs(X @ k00))) for X in G1_gens))
pp = HH @ k00
check("G2 fixes |++>", max(float(np.max(np.abs(X @ pp))) for X in G2_gens))
check("<00|++> = 1/2 (fixed vectors differ, not orthogonal)", abs(np.vdot(k00, pp) - 0.5))

print("\n" + "=" * 78)
print("Density demo: powers of A1 fill the circle of rotations about m_A")
print("=" * 78)
# A1^n rotates by n*theta. Because theta/pi is irrational, n*theta mod 4pi
# never repeats and gets arbitrarily close to every target angle.
rng = np.random.default_rng(0)
targets = rng.uniform(0, 4 * np.pi, size=200)
print(f"  {'max n':>8s}   {'worst-case angle error over 200 random targets':>48s}")
for N in (10, 100, 1_000, 10_000, 100_000):
    angles = np.mod(np.arange(1, N + 1) * theta, 4 * np.pi)
    srt = np.sort(angles)
    idx = np.searchsorted(srt, targets) % N
    d = np.abs(srt[idx] - targets)
    d = np.minimum(d, np.abs(srt[idx - 1] - targets))
    d = np.minimum(d, 4 * np.pi - d)
    print(f"  {N:>8d}   {d.max():>48.2e}")
# Spot-check that the matrix power really equals the rotation it should
n = 1234
target = np.cos(n * theta / 2) * I2 - 1j * np.sin(n * theta / 2) * sum(
    c * P for c, P in zip(mA, paulis))
check(f"A1|V^{n} = rotation by {n}*theta about m_A",
      err(np.linalg.matrix_power(A1V, n), target), tol=1e-9)

print("\n" + "=" * 78)
passed = sum(ok for _, _, ok in results)
worst = max(e for _, e, _ in results)
print(f"SUMMARY: {passed}/{len(results)} checks passed; largest numerical error = {worst:.2e}")
print("=" * 78)
raise SystemExit(0 if passed == len(results) else 1)