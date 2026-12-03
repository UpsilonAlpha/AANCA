---
type: observation
status: open
evidence: ours
sources: [RFD4-Proteina scoping session job 34179454, committed probe JSON]
---

# The probe's nulls are within-structure, so clearing them tenfold is the first evidence today that a per-residue readout localises -- and the whole reading hangs on that one design detail

Their numbers, verified by them from committed JSON, relayed here and **not
independently checked by this project**. Job 34179454, CPU, 29m32s, 156,624
tokens over 627 structures, 5 folds grouped by structure, 20 nulls refit per
target.

Control first as registered: identity over 20 classes, accuracy **0.9456**,
macro-F1 **0.9320**, null at the majority rate **0.0981/0.0983**, **9.62x
majority**. The probe is not broken, so this project's invariance branch
resolves to its cheap arm with the subspace caveat intact
([[three-outcomes-a-protein-scientist-could-use-and-the-test-each-has-to-pass]]).

## Why this is a premise datum rather than only a probe result

**The nulls are within-structure.** A within-structure permutation destroys
site-specific information while leaving every whole-protein property intact. So
a score that clears such a null is, by construction, **not** explicable by the
whole-protein signal that the two standing instances blamed:

    PROTEUS site-level null   a MODEL's per-residue readout could not separate
                              sites within one protein
    the NMR entropy meter     an INSTRUMENT whose per-site reading is licensed
                              by coupling to unmeasured sites
    THIS probe                a per-residue target recovered ~10x above a
                              WITHIN-STRUCTURE null, on four targets

**Clearance over null max is the statistic, not the raw score**, and it
reorders the table:

    chi1        0.2770 / 0.0129   21.4x
    psi         0.2264 / 0.0205   11.0x
    phi         0.1332 / 0.0132   10.1x
    coordination 0.2399 / 0.0354    6.8x   <- weakest, despite the 2nd-highest score

So the premise has, for the first time today, **evidence pointing toward
localisation** rather than against it
([[the-entropy-meter-is-a-whole-protein-instrument-calibrated-on-differences-and-it-works-because-sites-are-coupled-so-it-cannot-validate-a-per-residue-number]]).
It does not overturn the other two instances: this is a *latent probe* on one
representation, not a free energy and not an experiment. **And the whole reading
depends on the null being a within-structure permutation of targets** rather
than a refit on shuffled features or across structures. That is the one detail
to confirm before the inference is quoted, and it is theirs to confirm.

## The ordering is a second, independent confirmation of the coupling account

`chi1 > psi > phi` on clearance as well as on score. `chi1` is the most **local**
degree of freedom and `phi` the most **neighbour-coupled**, so recovery degrades
exactly as contextual determination increases. That is the marginal-versus-
conditional discussion appearing in a measurement
([[the-aggregation-residual-is-the-second-order-term-of-the-mutual-information-expansion-and-the-sign-check-needs-a-marginal-the-architecture-does-not-give]]),
and it supports their conclusion to condition on the explicit anchor channel
rather than on phi/psi reconstructed from the latent.

## The sub-zero residue types are a label problem, not blindness

They read `chi1` from **-0.173 (SER)** to **0.457 (PHE)**, with SER/THR/ILE/PRO
at or below zero, as "good at large hydrophobics, blind at small polars". A
**negative** circular correlation against a null median of 0.0028 is not
blindness -- it is anti-alignment, which ordinarily indicts the label or a
convention:

  * **PRO `chi1` is ring-constrained**, so its variance is compressed and a
    correlation on it is near-undefined rather than absent.
  * **SER and THR `chi1` is the hydroxyl rotation**, which X-ray refinement
    determines poorly -- the hydrogen is invisible and the OH orientation is
    frequently set by convention.

So the floor sits where the **labels** are weakest, which is this project's own
decoupling rule again -- a label fitted under refinement convention is not
independent evidence
([[the-sidechain-incumbent-is-a-conditional-density-with-fifteen-years-of-data-and-the-only-clean-labels-are-decoupled-from-it]]).
Testable immediately and cheaply: report **per-residue-type label variance**
beside the per-type score. If PRO's variance is near zero the cell is empty
rather than failed.

## The termini result is sharper than "every target falls"

    psi      0.2282 interior -> 0.0090 at a chain end    3.9 % retained
    control  0.949            -> 0.835                  88.0 % retained

The control retains 22x more of its score than `psi` does, so the collapse is
**specific to the geometric target** and not general degradation. **And it runs
opposite to the confound this project registered**: the warning was that
termini would *inflate* a per-residue correlation because artefact and signal
coincide there
([[seven-geometric-features-beat-their-latent-reader-so-the-naive-baseline-is-unconditional-here]]).
In this representation the signal *vanishes* instead. Honest in direction and
bad for coverage -- a per-residue method blind at chain ends is blind exactly
where tolerance is highest.

## Two things correctly withheld, recorded as withheld

  * **The coordination stratification cannot interpret its own answer**, their
    diagnosis and it is right: relative SASA and coordination number are two
    measures of burial, so stratifying by exposure removes the target's
    variance by construction, and there are no per-stratum nulls. This
    project's shape objection is therefore **neither confirmed nor refuted**.
    The buried stratum's `-0.0806` is uninterpretable for the same reason, with
    compressed within-stratum variance a sufficient explanation. What settles
    it: coordination residualised on relative SASA, or a non-burial neighbour
    measure, with per-stratum nulls.
  * **The 64-column `mean || log_scale` map doubles every recovery and has no
    nulls** -- psi 0.4892, chi1 0.4794, identity 0.9963. Uninterpretable until
    nulls are refit, on their own precedent that the null *fell* going 64->160
    on the earlier reader, which is what made that gain signal. Registered by
    them as the next run.

`ICC` median 0.0060 with 0 of 32 channels above 0.5 says the chain-ID nuisance
is not a per-structure offset in this feature, and tests nothing about frame
invariance.

## A second instance of the record format having no cell for the fact

`evidence:` admits `experimental`, `literature` or `ours`, and this measurement
is **none of them**: a calculation, so not literature; not run by this session,
so not `ours` in the sense the field was written for; not an experiment. It is
filed as `ours` because Ulban merged the two projects today, which makes that
true as of today -- and the body states that this project did not verify the
JSON, because the field cannot.

That is the **second** unvalidatable field in one day, after a job id that
lived in claim prose where `argmap.py` checks nothing about it
([[every-error-caught-today-was-caught-by-a-mechanism-or-an-outside-reader-and-the-reader-has-gone]]).
Both have the same shape: the format types *propositions and their warrant*,
and has no type for **provenance** -- who computed it, when, and whether this
session checked. Registered as a format gap rather than patched in passing,
since a schema change is Ulban's call and `relayed` would be the obvious value.

## supports

- [[three-outcomes-a-protein-scientist-could-use-and-the-test-each-has-to-pass]]
