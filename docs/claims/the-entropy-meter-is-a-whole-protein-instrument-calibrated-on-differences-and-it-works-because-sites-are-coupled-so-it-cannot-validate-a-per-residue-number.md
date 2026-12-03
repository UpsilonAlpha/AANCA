---
type: observation
status: supported
evidence: literature
sources: [Kasinath Sharp & Wand JACS 2013, Wand entropy-meter calibration, Sharp et al. Proteins 2015, RFD4-Proteina scoping session]
---

# The NMR entropy meter is a whole-protein instrument, calibrated on differences, whose validity rests on the coupling that forbids a per-residue decomposition -- so the merged avenue's validatability claim holds for `S_total` and is unestablished for `S_i`

The merged avenue is a **per-residue** local free energy chosen specifically
because it *can be validated experimentally*, with methyl `S2_axis` via
side-chain conformational entropy as the referent. The referent was not checked
before being adopted; their survey is checking whether anything already
**predicts** `F`, which is a different question from whether the instrument
**measures** what the object claims. This is that question.

## What the instrument is

  * The proxy is the methyl symmetry-axis order parameter, used because methyl
    rotation stays measurable by relaxation in large proteins.
  * The calibration is a fitted slope of **-4.8 +/- 0.5 J mol^-1 K^-1** over
    **28 complexes**, converting a measured **change** in average methyl
    side-chain motion into a conformational entropy **change**.
  * Kasinath, Sharp & Wand (JACS 2013) tested the key assumption on MD of seven
    proteins and concluded that *"methyl-bearing side chains are sufficiently
    coupled to other side chains to serve as excellent reporters of the
    overall side chain conformational entropy."*

## Three properties, and each one is a mismatch with a per-residue object

    the instrument reports              the avenue's object
    -------------------------------------------------------------------
    a WHOLE-PROTEIN entropy             a per-residue entropy
    a CHANGE, slope fitted on           an absolute value per site
      28 complexes
    a value valid BECAUSE measured      a decomposition that requires
      sites are coupled to unmeasured     sites to be separable
      ones

**The third is the serious one, because the mechanism that makes the meter work
is the mechanism that forbids reading it per residue.** Its validity is
explicitly licensed by coupling between measured and unmeasured sites. A
per-residue decomposition requires the opposite. So the instrument cannot be
turned on the per-site quantity without inverting the assumption it was
validated under.

## And the formal statement behind it: free energy is not additive over coupled subsystems

For a joint distribution over residue configurations, the per-residue quantity
`F_i = -kT ln Z_i` is a **marginal** free energy, and marginals do not sum to
the total:

    sum_i F_i  !=  F      with the gap set by the mutual information
                          between residues, times kT

Packing **is** that coupling -- a rotamer's accessible volume is a function of
its neighbours' rotamers. So a per-residue free energy is well-defined as a
marginal and is **not** a decomposition of the protein's free energy, and the
non-additivity is not a nuisance term: it is the packing physics the object was
built to capture. A referee asks for `sum_i F_i` against a calorimetric or
meter-derived total within a paragraph.

**This also collides with the readability ambition** inherited from outcome 2.
Named terms summing to a per-residue number is exactly the form that discards
the coupling
([[three-outcomes-a-protein-scientist-could-use-and-the-test-each-has-to-pass]]).

## Why this is the same finding as the PROTEUS site-level null, from the other side

The only datum that existed on the shared premise was PROTEUS failing to
discriminate phosphorylated from non-phosphorylated buried residues within one
protein, *"consistent with the signal residing in whole-protein"* properties --
a **model** producing a global quantity read per residue
([[outcome-one-has-published-near-prior-art-that-does-not-supersede-it-and-the-paper-is-an-instance-of-the-failure-our-protocol-was-registered-to-catch]]).
The entropy meter is the **instrument** doing the same thing. Two independent
instances, one computational and one experimental, of a global quantity being
read at a site. That is the premise question under every per-residue deliverable
in the merged project, now with evidence on both sides of it.

**What it does not say.** It does not make a per-residue model wrong. It says
the per-residue claim is **not validatable by this instrument**, which matters
exactly because validatability was the criterion the avenue was selected on. A
per-site referent has to be per-site: site-resolved `S2_axis` compared
site-by-site is a correlation against an order parameter, not against an
entropy, and the conversion to entropy is where the global calibration enters.

## And it confirms the level split rather than only the conflation

Sharp et al. (Proteins 2015) built a **separate** calibration for backbone
entropy from amide N-H order parameters, capturing *a different component* of
conformational entropy. So backbone and side-chain entropy are not merely
different referents for different objects -- they are separately calibrated,
non-interchangeable components, which strengthens the earlier catch
([[the-validatability-criterion-is-the-real-insight-and-it-does-not-transfer-to-outcome-one-because-order-parameters-have-been-a-prediction-target-since-1999]]).

## An unsearched clearance claim of mine, withdrawn

Recorded because it is the day's pattern again, one level down: this project
wrote that a free energy *"so far as I can tell"* has no incumbent predicting
it, one paragraph after faulting the other session for an unsearched clearance.
The search behind that sentence was for `S2`, not for `F`. **Withdrawn**; their
survey (BioEmu, AlphaFlow, DiG, the Boltzmann-generator line) is the right
instrument and is running. Caught by them, which keeps the reader mechanism's
record non-degenerate inside the merge
([[every-error-caught-today-was-caught-by-a-mechanism-or-an-outside-reader-and-the-reader-has-gone]]).

## supports

- [[three-outcomes-a-protein-scientist-could-use-and-the-test-each-has-to-pass]]
