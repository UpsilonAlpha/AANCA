---
type: observation
status: supported
evidence: literature
sources: [PROTEUS bioRxiv 10.64898/2026.04.27.721098, full text read]
---

# Outcome 1 has published near-prior-art, it does not supersede outcome 1 for four reasons, and the paper is itself a worked instance of the failure this project registered a protocol to catch

The RFD4-Proteina session relayed a paper it had not read. **PROTEUS**
(Piochi, Karami & Khakzad, Universite de Lorraine / Inria Nancy, bioRxiv,
27 April 2026) scores conformational plasticity from the internal
representations of a frozen generative structure model (SimpleFold). Full text
read here rather than waiting for their verification.

## What it actually does, and the relay was wrong in one load-bearing place

**Sequence-only, and it requires the generative trajectory.** The sequence-side
embedding is one forward pass with coordinates set to zero; the structural side
runs the sampler **K = 10** times from independent noise, 25 steps, 360M model.
No experimental structure enters the score -- crystal structures appear only for
SASA labelling of phosphosites. The score is `l2_delta_max`: the **maximum over
residues** of the L2 distance between the two, D = 1024, length-residualised.

    fold-switch (Morpheus, 197 vs 189)   AUROC 0.770 [0.719, 0.817]
    ATLAS per-residue vs mean RMSF       median within-protein rho 0.396
      ... controlling for pLDDT                                 0.211
    Tsuboyama de novo vs dG_unfold       partial rho 0.031 (p = 0.71)
    OC85 open/closed (n = 21)            AUROC 0.902
    buried phosphosites (n = 492)        AUROC 0.930, site-level NS
    ESM-2 3B / SaProt 1.3B, fold-switch  AUROC 0.50 each

Methods 7.4: ~70 candidate scoring functions screened by AUROC on the
fold-switch benchmark, which the paper calls *"the development set for score
selection"*. **The headline 0.770 is computed on that set.** Disclosed by the
authors; still the number that will be quoted.

## Why outcome 1 survives, and the reasons are structural rather than special pleading

  1. **Different input.** Sequence versus one structure. A score computable from
     a structure in hand is usable where a sequence-level prediction is not.
  2. **Different validated output level.** Protein-level, a max over residues.
     Per-residue is stated as future work, verbatim: *"Per-residue l2 delta
     profiles could identify specific flexible loops or domains."*
  3. **Cost.** Ten sampler runs at 25 steps against one forward pass.
  4. **No structural baseline anywhere in the paper.** No B-factors, no contact
     number, no GNM. ANM appears once, qualitatively, in an *E. coli* figure
     described as "positive but non-linear", not as a competing predictor.

So the measurement framing of outcome 1 -- *is per-residue conformational
tolerance predictable from local structure at all* -- **is not answered by this
paper, because it is not asked**
([[three-outcomes-a-protein-scientist-could-use-and-the-test-each-has-to-pass]]).

## The part that matters more than the supersession question

**PROTEUS is a published instance of the exact failure the other project
measured on itself.** An expensive latent-derived score at 0.387 against MD
RMSF, falling to **0.211** when one cheap confound is controlled -- and the
confound they picked was pLDDT, not contact count, which is the one a
structural biologist reaches for first. **Nobody controlled for coordination
number.**

So the protocol registered here -- contact count first, then GNM, in
conditional form rather than side-by-side Spearmans
([[seven-geometric-features-beat-their-latent-reader-so-the-naive-baseline-is-unconditional-here]])
-- is, applied to PROTEUS, the obvious referee attack on it. **That is evidence
the protocol is the transferable object and the number never was**, reached by
two routes: the other project by failing, this one by reading.

## And it settles outcome 1's label question by precedent

*"No trajectory and no B-factor"* was always a claim about the **input**. The
label has to come from somewhere, and the field's answer is **MD RMSF**: ATLAS,
public, 1,290 proteins, three 100 ns runs each. That was not written down here
before.

## supports

- [[three-outcomes-a-protein-scientist-could-use-and-the-test-each-has-to-pass]]
