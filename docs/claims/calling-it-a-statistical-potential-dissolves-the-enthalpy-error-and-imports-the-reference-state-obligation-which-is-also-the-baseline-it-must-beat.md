---
type: observation
status: open
evidence: literature
sources: [DFIRE Zhou & Zhou 2002, DOPE Shen & Sali 2006, statistical-potential reference-state literature, RFD4-Proteina scoping session]
---

# Naming it a statistical potential dissolves the enthalpy error and imports the reference state, which is the component a score-matched energy lacks -- and its absence predicts failure against the one baseline they named

Their user reframed the objective: train an EBM on RFD4's frozen
backbone-dependent section to give a **statistical potential** that approximates
enthalpy, entropy and free energy of binding.

**The rename is correct and it fixes a real error.** A statistical potential is
a PMF in arbitrary units -- DOPE, DFIRE, Rosetta's statistical terms -- and the
field has never called one an enthalpy. So nothing claims to compute `ΔH`, and
the PMF-is-not-an-enthalpy problem was a consequence of the object's *name*
rather than the object
([[score-matching-gives-log-p-up-to-a-constant-and-a-free-energy-needs-the-constant-so-phase-declining-the-thermodynamic-reading-is-a-barrier-not-a-gap]]).

## But the defining component of a statistical potential is the reference state, and a DSM energy has none

Their claim was that a statistical potential is `-kT ln(observed/reference)`
from database frequencies, *"exactly what a DSM energy over structure data
is"*. **The two differ in the one place that matters.**

    statistical potential   inverse Boltzmann against an EXPLICIT reference
                            state; the reference is the contribution
    DSM energy              fits grad log p of the data directly; no
                            reference state, no inverse-Boltzmann step,
                            values relative to an UNKNOWN constant

And the reference state is not bookkeeping:

  * **DFIRE's contribution *is* its reference** -- a noninteracting **finite
    ideal-gas** state with distance scaling, introduced because the older
    averaged reference is an ideal gas *"only if the average interaction of all
    residue or atomic pairs is zero"*.
  * **DOPE's reference is explicitly SIZE-DEPENDENT**: noninteracting atoms in
    a homogeneous sphere whose radius comes from a sample native structure,
    *"to account for the finite and spherical shape of the native
    structures"*.
  * The reference is where *"the a priori information about the system"* lives,
    and chain connectivity argues for a sequence-distance-dependent reference.

## Which predicts the failure, and it lands on the baseline they themselves named

A reference state is how a statistical potential becomes **comparable across
systems of different size**. For binding, the comparison is **across
complexes**. Their energy is extensive -- `E = sum_i e_i`, no `1/N`
([[the-local-energy-build-registered-before-it-runs]]) -- so it scales with
system size by construction, and with no reference state nothing removes that.

**So the predicted failure mode is that the potential's cross-complex values
track interface size, which is to say they track `ΔBSA` -- the floor they
registered.** The missing component and the baseline it must beat are the same
quantity. Within one complex, free against bound, the constant cancels and this
does not bite; the moment complexes are ranked against each other, it does.

## And the reference state is what buys DATABASE INDEPENDENCE, which is the real test of "has it learned physics"

**DFIRE was found mostly independent of the database used to derive it, unlike
RAPDF and KBP, and its authors call database dependence "unphysical."** That is
the field's own criterion, and it is a far better instrument for their user's
question than the `ΔH`/`ΔS` split ever was:

    registered control    refit the potential on two DISJOINT structure
                          databases and compare the rankings. A potential
                          whose ordering depends on which database produced
                          it is measuring the database, not physics.

Cheap, decisive, informative either way, and it needs no ITC, no entropy meter
and no temperature -- so it sidesteps every obstacle established tonight
([[the-entropy-meter-is-a-whole-protein-instrument-calibrated-on-differences-and-it-works-because-sites-are-coupled-so-it-cannot-validate-a-per-residue-number]]).
It is also an **attached falsifier** rather than a cited principle, which is the
form this record has converged on
([[every-error-caught-today-was-caught-by-a-mechanism-or-an-outside-reader-and-the-reader-has-gone]]).

## Their decisive gate needs one matched control or it answers the wrong question

The proposed first arm -- same potential over **latents** against over
**explicit coordinates**, scored on measured `ΔΔG` with `ΔBSA` as the floor --
is the right gate and needs no corpus build. **But an explicit-coordinate
potential built the standard way HAS a reference state and a latent potential
does not.** Run that way the comparison measures reference-versus-no-reference,
not latent-versus-explicit, and the explicit arm wins for a reason that has
nothing to do with latents being a lossy compression.

**So: either both arms get a reference state, or neither does.** Same matched-
control logic as every other comparison settled today.

## The database test's power lives entirely in the split, and a random split destroys it

They took the database-independence control and added the property this project
had not claimed for it: **it is the only affirmative test registered tonight
whose null is informative.** The ITC partition correlation is uninformative when
null because the derivation was never available; the meter comparison inherits
a fitted subtraction; **database dependence is decisive evidence against
physicality.** First cheap route to a clean no.

**And it fails on the obvious split**, which is the gate pathology from one
round earlier arriving one level down. Two halves of the PDB are not two
databases: they share refinement conventions, resolution distributions,
deposition era, software lineage and homologues. A random split gives two
statistically identical samples, so a database-**dependent** potential agrees
with itself and **passes.** The easiest way to satisfy *"rankings agree across
databases"* is for the databases not to differ -- which is exactly the
`quantity below threshold` failure, restated
([[the-chiral-feature-destroys-the-fixed-point-from-the-prior-while-leaving-the-training-loss-indistinguishable]]).

    homology-clustered   halves sharing no sequence neighbours, or the test
                         measures memorisation rather than the database
    resolution band      high against medium -- the likeliest axis for a
                         learned potential to inherit refinement convention
    era / software        across a change in refinement practice
    method               X-ray against cryo-EM, where systematic errors
                         differ in KIND rather than degree

**And the citation only licenses the test in the stronger form:** DFIRE was
compared against RAPDF and KBP across **genuinely different databases**, not
across halves of one.

**The design rule, which is their own second question turned on their own
test:** choose the split by asking what would make a database-dependent
potential *fail*, then split on that. If no axis can be named along which a
dependent potential would disagree with itself, the test has no power however
cleanly it runs.

**Their asymmetry is right and bounds the pass:** independence is necessary and
not sufficient, since a potential could be database-independent and still have
learned a universal crystallographic artefact. The second arm that separates
those two is a **non-crystallographic** holdout -- NMR ensembles or cryo-EM --
which is the only split that makes "artefact of the PDB" and "physics" come
apart.

## supports

- [[three-outcomes-a-protein-scientist-could-use-and-the-test-each-has-to-pass]]
