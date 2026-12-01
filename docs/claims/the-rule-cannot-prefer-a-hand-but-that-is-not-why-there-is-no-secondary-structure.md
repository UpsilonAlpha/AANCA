---
type: observation
status: supported
evidence: ours
sources: [egnca.py, generation_metrics.py, seqgen, nullinput]
---

# The rule is equivariant to reflections and its loss is reflection-invariant, so a right-handed helix is unlearnable as right-handed -- but P-SEA has a distance-only branch, so that is not what the helix 0.0000 is measuring

Two findings from reading, 1 Dec, and the second corrects a mechanism this note
was opened to assert.

## 1. The rule commutes with reflection, and so does the loss

`EGNCARule.forward` (`src/aanca/egnca.py:375-399`) builds every network input
from `squared = |x_i - x_j|^2` and emits
`shift = sum_j (x_i - x_j) * phi_x(...) / degree`. Under **any** orthogonal `R`,
reflections included, `squared` is unchanged, so `m_ij`, `scale` and `h` are
unchanged and `shift -> R shift`. The file says it itself: the difference vector
is *"the only place a direction enters"* and *"everything the networks see is
built from its squared length."*

The rule is therefore equivariant to **O(3)**, not SO(3). And
`pairwise_distance_restraint` is a function of distances alone, so the mirror
image of any structure has **identical loss**.

**Consequence, and it is a representability statement of the kind this project
exists to make**: the mirror image of a solution is exactly as good as the
solution, so nothing in training can prefer one hand. An alpha-helix is
right-handed in every protein; this rule **cannot learn that** at any width, for
any number of updates, under this loss. Handedness can only be *inherited* from
the input, and an isotropic Gaussian start is reflection-symmetric in
distribution, so at large sigma there is no hand to inherit.

That is one line of code to one biological fact, with no training run required.

## 2. But it does NOT explain the measured zero, and asserting that it did would have been wrong

The obvious next step is to say helix 0.0000 follows. **It does not**, and
`scripts/generation_metrics.py`'s own P-SEA implementation is why. Its helix
criterion is

    strict helix = (d3 and d4 in range) or (r and a in range)

with `d3 = |CA(i) - CA(i+3)|` at 5.3 +/- 0.5 A, `d4 = |CA(i) - CA(i+4)|` at
6.4 +/- 0.6 A, `r` the CA(i-1,i,i+1) angle, and `a` the CA pseudo-**torsion** at
50 +/- 20 deg. Only `a` is chiral -- a mirrored helix has `a = -50` and fails
that window. But `d3`, `d4` and `r` are all reflection-invariant, so **the
first branch alone calls a left-handed helix a helix.** A 50/50 mixture of
hands, or a per-sample hand inherited from the noise, would still read nonzero.

So the 0.0000 says the geometry is **not helical in either hand**, and finding 1
is not what is being measured. The two are independent, and conflating them
would have put a wrong mechanism in the record with a correct-looking
derivation behind it.

## 3. What the zero is downstream of, which is a quantity already measured

The windows are the point: `d3` is +/- 0.5 A and `d4` is +/- 0.6 A. Our samples
have a **CA-CA standard deviation of 5.128 A** against a natural 0.043, with
96 % of virtual bonds outside 3.80 +/- 0.10
([[supplying-the-sequence-moves-the-bond-length-and-the-clash-rate-but-not-the-bond-distribution]]).
A chain whose consecutive spacing varies by 5 A cannot place `i, i+3` within
half an Angstrom of 5.3. **Secondary structure is downstream of bond
regularity, and bond regularity is the thing that has not moved.**

And the loss's weighting of it is arithmetic rather than conjecture: at
`crop_size = 128` there are 127 bonded pairs in a full pair set of
`128 * 127 / 2 = 8,128`, so **the peptide bond is 1.56 % of the objective**
([[the-live-objective-carries-no-bond-and-no-clash-term]]). An all-pairs
distance loss is dominated by the `O(N^2)` long-range pairs, and the `O(N)`
local ones that make a chain a chain are a rounding error in it.

## What follows for the next arm

  1. The gate is the bond **distribution**, not its mean and not RMSD. A loss
     whose terms are local by construction weights local geometry at 100 % of
     its own terms rather than 1.56 %.
  2. Handedness is a **separate** rung and finding 1 says it needs a chiral
     input or a chiral target, not more capacity. It should not be attempted
     until 1 holds, because there is nothing to orient yet.
  3. The registered binary gate -- any nonzero helix or strand -- stays valid,
     since P-SEA's distance branch does not require the correct hand. If it
     fires, finding 1 then predicts the hands will be mixed, and **that is a
     second, sharper prediction available for free.**

## supports

- [[the-architecture-turns-protein-structure-questions-into-ablations-with-controls]]
