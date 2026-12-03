---
type: observation
status: supported
evidence: literature
sources: [Hilser & Freire JMB 1996 262:756-772, COREX, POPPeT, HDX EX1/EX2 literature, Kasinath Sharp & Wand JACS 2013, RFD4-Proteina scoping session]
---

# HDX has the two properties the methyl meter lacks and fails on the third, so the coupling objection is a property of local thermodynamics in proteins rather than of the instrument -- and the aggregate is the one validation that survives

The other session noticed an inversion in its own referent ranking: methyl
`S2_axis` is whole-protein and a fitted change, while HDX protection factors
are **per amide** and **absolute**, which is the shape of the object. They
recorded it as open rather than switching, pending their survey of whether
COREX occupies the target. **The survey cannot decide the question that
matters**, and this is decidable now.

## What `ΔG_op` is a free energy of, which is not what the object needs

Under EX2, `ΔG = kT ln Pf` is the free energy **of the opening reaction** -- the
equilibrium between a closed state and an exchange-competent open one. The
object is `F_i = -kT ln Z_i`, a partition function over a local conformational
basin. A two-state transition free energy and a basin free energy are
**different quantities**, not the same quantity at different calibration. So
the per-amide absolute is an absolute of the wrong thing.

Three further properties, each independently load-bearing:

  * **The opening events are classed local, subglobal or global.** Protection
    factors below those predicted from global stability indicate partial
    unfolding or local fluctuation -- so for some amides the per-amide number
    reports a **cooperative unfolding of many residues**, and which regime a
    given site is in is not readable from the protection factor alone. Same
    disease as the methyl meter, and **not uniform across sites**, which is
    worse than a uniform global calibration.
  * **The locality premise is contested in the primary literature, by the
    incumbent's own authors.** That local transient distortions determine
    exchange for many hydrogens *"has become controversial"*, Hilser & Freire
    (1996) among the contesters. The referent's per-site interpretation is not
    settled ground to build a validation on.
  * **EX2 is a regime, not a given.** Outside it the measurement reports
    opening *rates*, not equilibria, so the free-energy reading is conditional
    on a regime check per dataset.

**And the target is occupied.** COREX is structure-based prediction of exchange
behaviour from 1996, built on Hilser & Freire's structure-based folding-pathway
calculation correlated with protection factors; POPPeT is a successor compared
against it on staphylococcal nuclease and cytochrome c. So the incumbent exists
whatever the survey adds.

**Plus the confound this project already registered, now in the label.** Proline
has no amide hydrogen, and fast-exchanging amides at termini and flexible loops
exchange too faster than measurement -- so HDX data is **missing precisely
where conformational tolerance is highest**. That is the termini confound of
[[seven-geometric-features-beat-their-latent-reader-so-the-naive-baseline-is-unconditional-here]]
relocated from the model into the referent, where stratification cannot fix it
because the values do not exist. (Technique structure, not verified in this
search.)

## The structural conclusion, which no referent switch changes

    methyl S2_axis    per-site content is cooperative -- the calibration is
                      LICENSED by methyls coupling to unmeasured sites
    HDX dG_op         per-site content is cooperative -- opening units are
                      local, subglobal or global and the site does not say

Both instruments are per-site in **measurement granularity** and cooperative in
**physical content**, for the same physical reason: proteins do not have
thermodynamically independent residues. So **the coupling objection is not a
property of the instrument choice.** It is the experimental face of
`sum_i F_i != F`
([[the-entropy-meter-is-a-whole-protein-instrument-calibrated-on-differences-and-it-works-because-sites-are-coupled-so-it-cannot-validate-a-per-residue-number]]),
and switching referents relocates it rather than escaping it. A survey that
returns "COREX does not occupy it" would license a corpus build and still leave
this untouched.

## The constructive half: the aggregate is validatable and respects the calibration

The claim that survives is not per-site validation. It is:

    predict           F_i per residue
    validate          sum_i F_i, or the CHANGE in it between two states,
                      against the whole-protein instrument on the terms it
                      was calibrated on

This is a weaker claim and a sound one. The entropy meter's slope was fitted on
**changes over 28 complexes**, so a predicted `Δ(sum_i S_i)` between apo and
bound states is a comparison the instrument supports exactly, and calorimetry
offers a second aggregate. It also turns the non-additivity from an objection
into a **measurement**: the residual between a predicted additive sum and a
measured total is an estimate of the inter-residue mutual information, which is
the packing cooperativity the object exists to describe. That is a result
either way it comes out, which is the property this project requires of a
registered readout.

## supports

- [[three-outcomes-a-protein-scientist-could-use-and-the-test-each-has-to-pass]]
