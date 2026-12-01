---
type: claim
status: open
sources: [potts.py, backbone.py]
---

# A per-residue flexibility number from one structure with no trajectory is what a Gaussian network model has produced since 1997, so both top outcomes have to be staked on anharmonicity and sequence-dependence rather than on cost

Ulban, 1 Dec: *"why are explicit sparse couplings over discrete backbone states
actually useful?"* Answering it properly turned up a gap in the record that
matters more than the answer.

`grep -rniE "gaussian network|elastic network|GNM|ANM|normal mode|bahar"` over
`docs/`, `HANDOFF.md` and `src/` returns **nothing**. The project's
top-priority deliverable has an incumbent of nearly thirty years and this
record has never mentioned it.

## What the incumbent already does

A **Gaussian network model** builds a Kirchhoff matrix from the contact map
alone, inverts it, and reads per-residue mean-square fluctuations off the
diagonal. **One structure. No trajectory. No B-factor input. One parameter.**
Its fluctuation profile is conventionally validated against crystallographic
B-factors, which is *exactly* the test registered for outcome 1 in
[[three-outcomes-a-protein-scientist-could-use-and-the-test-each-has-to-pass]],
and ANM extends it to directional 3-D modes.

So outcome 1's framing -- *"from one structure, with no MD trajectory and no
crystallographic B-factor"* -- describes GNM. **The cost argument is not a
contribution; it was settled in the 1990s.** And half of outcome 2's pitch,
*"which neighbours constrain this residue and how strongly, sparsely, from one
structure"*, is a covariance block of the same inverse.

*(The correlations usually quoted for GNM against B-factors sit around 0.5-0.7
and vary a lot by structure; that range is from memory and should be checked
against the literature before it is quoted anywhere, because this record has
twice today supported a conclusion with a figure measured against the wrong
object.)*

## What survives, and it is narrow and real

Three properties of GNM are the openings, and only the third is ours by design:

  1. **It is harmonic.** It models fluctuation about a single minimum, so it
     cannot represent a residue that occupies one of several basins.
  2. **It is therefore single-basin.** It gives a *width*, never "state A or
     state B, and when i is in B, j must be in C". A switch, a rotameric flip
     or a loop with two conformations is outside its hypothesis class.
  3. **It is sequence-blind.** The springs are uniform and the matrix is pure
     contact topology: swap every residue identity and GNM returns the same
     numbers.

So the honest answer to Ulban's question. Explicit sparse couplings over
**discrete** basins are useful for exactly three things, none of which is cost
and none of which is entropy:

  * **Multi-basin attribution.** `J_ij(s_i, s_j)` is a statement about *which
    joint states are allowed*, not about variance around a mean. That is the
    one thing a harmonic model structurally cannot say.
  * **Counterfactuals on the interaction.** Set `J_ij = 0` and recompute the
    region's state distribution. That asks "if this contact did not constrain,
    would the loop still be ordered?" -- a perturbation of an *interaction*
    rather than of a sequence, which no experiment performs and which MD
    answers only by re-running.
  * **Comparison on one scale.** One rule over many proteins puts the
    couplings in common units, so "is this designed CDR as coupled as a natural
    one?" becomes a calibrated question.

## And the objection that has to be answered first, because it is the strongest

**The ensemble is primary and the Potts model is a lossy summary of it.** If a
regrowth ensemble exists, anything about pre-organisation can be computed from
it directly, and fitting `h_i`/`J_ij` can only discard information. So outcome
2 is not "the way to get pre-organisation" -- the spread is -- and the three
bullets above are the only grounds on which the extra fitting step earns its
place.

This supports Ulban's ranking rather than arguing with it: **if the deliverable
is pre-organisation as a number, outcome 1 is the better product and outcome 2
is a more elaborate route to the same thing.** Outcome 2's justification has to
be rewritten around attribution and counterfactuals, and the conformational-
entropy framing dropped, because entropy is available from MD, from ensemble
predictors, and from the spread.

## What this changes about outcome 1, which is the useful part

Outcome 1 now has a **baseline it badly needed**, and a sharp question in place
of a cost claim: **does a sequence-aware, anharmonic tolerance beat a
sequence-blind harmonic one?** GNM is the control, it is free to run, and it is
a far better comparator than "no trajectory" because it is the same shape of
object computed from the same input.

That also makes the measurement cheaper to interpret: per-residue basin radius
and GNM fluctuation on the same structures, both against B-factor, and the
question is whether ours adds anything. If a learned rule at 5,920 parameters
does not beat a one-parameter contact-matrix inversion, outcome 1 is not a
contribution -- and that is a result worth having either way, since nobody
appears to have asked it of a learned local rule.

## What would support this claim

  1. GNM implemented or taken from a standard package, run on the held-out
     fifteen, Spearman against backbone B-factor. **This is the control and it
     should exist before any basin radius is measured**, not after.
  2. A basin radius on the same structures, same correlation, and the
     difference.
  3. A case where the two disagree and the disagreement is traceable to
     multi-basin behaviour -- which is the only place our form can win by
     construction.

## 1 Dec, better test: matched contact topology with different sequence, and this catalogue cannot supply it

From the RFD4-Proteina session, replacing the rescue of theirs that collapsed
above. **GNM is structurally incapable of separating two structures with the
same contact topology and different sequence** -- permute the residue
identities and the Kirchhoff matrix is unchanged, so the number is identical by
construction. So the control this distinction needs is a **pair**: a point
mutant series, or a protein against a thermostabilised variant whose backbone
agrees to within experimental error.

**Why that is sharper than the test registered above, which was mine.** Beating
GNM on B-factor correlation across a *diverse* set can be won for reasons that
have nothing to do with sequence awareness -- more capacity, better behaviour
at chain termini, anything that correlates with flexibility. A matched pair
isolates the single variable, and the incumbent is *required* to return the
same answer. **So "run GNM on the held-out fifteen" is the weaker measurement
and should not be the first one.**

## And the data is not here

Scanned 600 of the 1,903 catalogue entries, comparing full residue sequences:

    exact sequence duplicates                        0 groups
    near-duplicates, equal length, 1-5 substitutions 3 pairs
      10GZ / 10HB   3 substitutions   12 residues
      1A7Z / 1VS2   2 substitutions    2 residues
      2ONV / 2ONW   4 substitutions    6 residues

**The catalogue is non-redundant, which is correct for training and wrong for
this test.** And all three near-duplicates are 2, 6 and 12 residues -- every
one of them already in the 52 entries too short to supply a `crop_size = 128`
crop ([[the-pool-audit-found-one-real-defect-and-one-false-alarm-of-mine]]), so
none is usable even as a toy.

So outcome 1's control is a **data-assembly task**, not a compute task: fetch
mutant or thermostabilised pairs with backbones within experimental error and
per-residue B-factors for both. Cheap, but a different kind of work from
running arms, and it should not be started before the gate.

## Which does not change the gate

A tolerance number needs the native to be an attractor. It is not one. So the
sequence is: **`[mvp_narrow]`'s gate, then assemble the pairs only if it
passes.** Running GNM now would measure the weaker comparison on structures
that cannot test the distinction.


## supports

- [[three-outcomes-a-protein-scientist-could-use-and-the-test-each-has-to-pass]]
