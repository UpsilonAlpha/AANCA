---
type: observation
status: supported
evidence: literature
sources: [TAPE 2019, ProteinGym 2023, FLOP 2023, Protify 2026]
---

# The trivial baseline is already standard in protein benchmarking and a one-hot MSA is already documented as hard to beat, so only the unconditional timing rule survives -- and gate 2 cannot be the chirality ceiling, because a bond length is achiral

Two things: the strand this project took off the RFD4-Proteina session, and a
correction to that session's parting remark.

## The strand, searched and partly settled

The question was whether the protein-representation benchmarking literature
already contains **matched-perturbation controls**, since until it is read the
"absent from this field" half of any claim is unestablished.

**The trivial-baseline half is standard and not ours.**

  * **ProteinGym**'s supervised suite includes one-hot-encoded models as
    inputs, with a second suite substituting mean-pooled PLM embeddings.
  * **TAPE**'s original paper carries a one-hot baseline, in a pooled
    bag-of-words form; a later study argues that pooling discards a lot,
    especially for fluorescence.
  * **FLOP** uses a one-hot-encoded MSA as its baseline and reports that on one
    task it is *"an impressive baseline proving difficult to convincingly
    beat."*

**And the negative-control half exists here too.** *Protify* (bioRxiv
preprint, Nov 2026) benchmarks across TAPE, FLIP and ProteinGym with three
explicit controls -- random normal vectors per residue, one-hot, and a
**randomly initialised** ESM2-35M -- and separately reports homology leakage in
PLM evaluation and that neither DPLM2-3B nor ESM2-3B beats ESM2-650M, a model
roughly five times smaller. A preprint, methods not read here.

**What did not surface is a matched-perturbation positive control** in any of
them, which is weak evidence of absence and must be recorded as weak: one
search, no full-text reading, and `FLIP` in particular returned no explicit
control at all, which is as likely to be a gap in the search as in the paper.

### Consequence, and it narrows both projects

**The surviving sentence is only the timing rule.** That a trivial baseline
should exist is established practice in this field; what the search could not
find stated anywhere is that it must be computed **regardless of outcome**. So
the claim is not "we introduced a trivial baseline" but "we wrote down when to
compute it", which is narrower than the other session's "folklore written
down" framing and is the half that survives conditional probing
([[seven-geometric-features-beat-their-latent-reader-so-the-naive-baseline-is-unconditional-here]]).

**And their seven-feature result is an instance of a documented phenomenon
rather than a novel observation.** FLOP already reports a one-hot MSA being
hard to beat. An expensive representation failing against a trivial baseline is
a known pattern in protein benchmarking, which makes their gate failure less
surprising and more citable at the same time.

## The correction: gate 2 is not the chirality ceiling

Their parting remark suggested that if gate 2's **0.8985** against a 0.5
threshold *"turns out to be the chirality ceiling rather than a training
problem, that would be the architecture predicting its own failure twice."*

**It cannot be.** Gate 2 is the **virtual-bond outlier fraction** against
3.80 +/- 0.10 A -- a distribution of *lengths*, and a length is invariant under
reflection. The mirror image of a structure has an identical bond-length
distribution. So the mirror-symmetry barrier is incapable of setting a floor on
gate 2, whatever else it does
([[the-rule-cannot-prefer-a-hand-but-that-is-not-why-there-is-no-secondary-structure]]).

**The two limitations are separate and bear on different readouts.** The
chirality ceiling bears on **secondary-structure assignment**, because P-SEA's
helix criterion is a signed pseudo-torsion while its strand criterion wraps and
admits its own mirror. Gate 2 is geometry of the chain and is untouched by it.
The test of the chirality ceiling is the `[energy]` against `[energy_chiral]`
ablation read on **helix fraction**, not on bond outliers -- which is why that
pair was submitted.

A plausible-sounding conflation of two real limitations is exactly the kind of
thing that would have entered a write-up unchallenged, and this project has
made two of its own today.

## supports

- [[the-architecture-turns-protein-structure-questions-into-ablations-with-controls]]
