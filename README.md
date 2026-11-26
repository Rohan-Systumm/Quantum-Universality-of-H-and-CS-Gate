# Quantum Universality of the Gate Set {H, Λ(S)}

A proof, with numerical verification, that the Hadamard gate **H** and the controlled-phase gate **Λ(S)** together form a **universal gate set for two-qubit quantum computation**. Circuits built from only these two gates can approximate any two-qubit unitary in SU(4) to arbitrary accuracy.

Independent research study (CSE 499), University at Buffalo. Author: Rohan Anand.

## Contents

| File | Description |
|------|-------------|
| `RohanCSE499_universality_of_h_cs.pdf` | 14-page report with the full five-step density proof |
| `verify_universality.py` | Python script that checks every step of the proof numerically, and exactly where possible |

## The proof in brief

The argument builds progressively larger dense subgroups:

```
SU(2)  →  SU(3)  →  SU(4)
```

1. **A₁ = U₂⁻¹U₁** and **A₂ = U₁U₂⁻¹** act on a 2D subspace V as rotations by an angle θ with cos(θ/2) = ¼, about two non-parallel axes. Because θ/π is irrational, they generate a dense SU(2) on V.
2. Conjugating by Λ(S) gives **A₃, A₄**, which generate a dense SU(2) on a different subspace W.
3. The two overlapping SU(2) subgroups close on **SU(3)** acting on |00⟩⊥.
4. Conjugating by H⊗H gives a second **SU(3)** acting on |++⟩⊥.
5. Since |00⟩ and |++⟩ are neither parallel nor orthogonal, the two SU(3) subgroups generate all of **SU(4)**.

## Running the verification

**Requirements:** Python 3.9+, NumPy, SciPy, SymPy

```bash
pip install numpy scipy sympy
python3 verify_universality.py
```

The script exits with code `0` if every check passes and `1` otherwise.

## What the script checks

| Section | Check |
|---------|-------|
| Step 0 | U₁ = (H⊗I)Λ(S)(H⊗I) and U₂ = (I⊗H)Λ(S)(I⊗H) match the report's matrices and are unitary |
| Step 0b | U₁ and U₂ fix \|00⟩ and \|s⟩; V = span{\|v₁⟩, \|v₂⟩} is invariant under both |
| Step 1 | A₁\|V and A₂\|V are in SU(2), have trace ½, and rotate about axes (−2/√5, ±1/√5, 0), whose cross product is nonzero |
| Step 1b | **Exact (SymPy):** e^(iθ/2) = (1 + i√15)/4 has minimal polynomial 2x² − x + 2, so it is not an algebraic integer and hence not a root of unity. This makes θ/π irrational |
| Step 2 | Λ(S) maps V to W, and A₃\|W, A₄\|W have the same matrices as A₁\|V, A₂\|V |
| Steps 3–5 | Lie closure dimensions: ⟨A₁, A₂⟩ → 3 (su(2)), ⟨A₁…A₄⟩ → 8 (su(3)), H⊗H conjugates → 8, all generators together → **15 (su(4))** |
| Density demo | Powers A₁ⁿ approximate random target rotations with error falling from ~1.4 rad (n ≤ 10) to ~1.5 × 10⁻⁴ rad (n ≤ 100,000) |

A note on Steps 3–5: the Lie algebra dimension count is valid because θ/π is irrational (Step 1b). That guarantees the closure of {Aⁿ} contains the whole one-parameter subgroup exp(tX), so log(A) is an element of the generated Lie algebra.

## Results

```
Lie<A1, A2>                    dim =  3   (su(2) has dim 3)
Lie<A1, A2, A3, A4>            dim =  8   (su(3) has dim 8)
Lie<(H x H) A_k (H x H)>       dim =  8   (su(3) has dim 8)
Lie<all of the above>          dim = 15   (su(4) has dim 15)

SUMMARY: 40/40 checks passed; largest numerical error = 3.59e-13
```

The exact error values can differ slightly between machines because of floating-point differences across NumPy/BLAS builds. All errors stay near machine precision (~10⁻¹⁶), except the A₁¹²³⁴ power check, where rounding builds up over the repeated multiplications.

## References

1. J. Preskill, *Lecture Notes for Ph219/CS219: Quantum Information*, Chapter 5, "Classical and Quantum Circuits," Caltech, 2015.
2. Ph219A/CS219A Problem Set 3, "Universal Quantum Gates I–III," Caltech, Fall 2021.
3. M. A. Nielsen and I. L. Chuang, *Quantum Computation and Quantum Information*, Cambridge University Press, 2000.
4. A. Kitaev, A. Shen, and M. Vyalyi, *Classical and Quantum Computation*, AMS, 2002.
