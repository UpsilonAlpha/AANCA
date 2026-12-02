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

## The two criticisms land on different numbers, and a third clause stops the attack overreaching

The confound collapse and the development-set headline are not merely
independent failures -- **each of the paper's two most quotable numbers carries
exactly one of them, and a different one**:

    criticism              hits                      status on the other
    selected on dev set    fold-switch AUROC 0.770   confound control untested
    confound collapse      ATLAS per-residue 0.396   evaluated post-selection

The paper states that benchmarks after score selection were evaluated once
selection was complete, so the ATLAS per-residue number -- **the one bearing on
outcome 1** -- is clean of the selection criticism, and the fold-switch
headline is clean of the confound criticism. So the criticism that matters
depends on which number is being attacked and why: selection for a write-up
about evaluation practice, confound collapse for a write-up about per-residue
flexibility.

**And the third clause is required or the attack overreaches.** The
post-selection benchmarks are immune to both and are underpowered: OC85
AUROC 0.902 at **n = 21**, buried phosphosites 0.930 with site-level
discrimination **not significant**.

Honest summary, three clauses: *the headline was selected on its own test set,
the per-residue number is confound-fragile, and the numbers clean of both are
underpowered.*

## What in this read is least reliable

Recorded so that it is not cited beyond its evidence. **The scoring formula is
an image in the source HTML and was not read.** The description of
`l2_delta_max` above is prose-and-Methods derived: the aggregation over
residues (max), the comparison to the mean of the K runs, and the plain-L2
distance are all unconfirmed against the equation. The closing ~12,800
characters (references 26-32, navigation) were not read either, so a limitation
stated only there would be missed. Everything else is from text read verbatim.

## A fourth criticism, and it is about construct validity rather than statistics

The other session's `pdftotext` read settles the benchmark names, twice in the
primary text: **OC23 is TM-score < 0.85 between states, OC85 is TM-score >
0.85.** The numbers are thresholds, not member counts, so n = 21 for OC85 is
consistent -- and a flag raised here against our own figures, that OC85's n
looked like a transcription slip, is withdrawn.

**But the thresholds invert the reading of all four cells.**

    OC23   TM < 0.85, LARGER change    vs monostate 0.808   vs ATLAS rigid 0.776 (rho 0.071, p = 0.16)
    OC85   TM > 0.85, SMALLER change   vs monostate 0.902   vs ATLAS rigid 0.872 (rho 0.189)

**The score does better where the two conformational states are more alike, and
the ordering is monotone in that direction across all four cells, under both
comparators.** A plasticity detector should get easier as the conformational
change grows, not harder.

This is independent of the other two criticisms -- it does not care about
development-set selection or confound fragility -- and it lands on the one
benchmark that was clean of both.

**Stated so that it holds on either branch**, since n = 21 and n = 23 cannot
order a 0.09 AUROC gap: *either the inversion is real, and the score's relation
to conformational change runs the wrong way, or the benchmarks are too small to
order -- and either way the TM stratification cannot be cited as evidence that
the score tracks plasticity.*

### WITHDRAWN to a narrow form: the authors found the inversion first and named it

The section above is the sixth premise error of the day and it is ours. **The
paper already contains the inversion, calls it counter-intuitive in those
words, and offers a construct for it**, verbatim from the other session's
extraction:

> This counter-intuitive result suggests that PROTEUS detects the
> conformational plasticity of a sequence rather than the magnitude of its
> largest observed structural excursion.

They also attribute OC23's non-significance to *"the limited statistical power
with n = 23"* and concede *"larger open/closed benchmarks would be needed to
confirm these trends."* So the "either real or underpowered" framing above was
not a dilemma the authors had missed; it is their own disclosure.

**What survives**, and it is much weaker: the interpretation is **post-hoc and
not independently tested**, so the TM stratification neither supports nor
refutes the construct -- **uninformative rather than damning**. Under their
reading TM-monotonicity is not required, and nothing in the paper tests that
reading against an alternative.

Written in the earlier form it would have been a referee announcing something
the discussion already contains, which is the worst available way to be wrong.
No confidence intervals for the four AUROCs appear in the text (Fig 4B error
bars are image data), so the real-versus-underpowered branch is not settleable
from text either way.
