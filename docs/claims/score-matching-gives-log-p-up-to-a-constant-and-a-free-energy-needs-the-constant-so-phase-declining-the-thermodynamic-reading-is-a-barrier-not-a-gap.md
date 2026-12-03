---
type: observation
status: open
evidence: literature
sources: [PHASE, denoising score matching, Popcoen 2018, COREX 1996, Best & Vendruscolo 2006, Carbonell & del Sol 2009, Englander group on dG_HX, RFD4-Proteina survey]
---

# PHASE built per-residue energy fields in our functional form and declined the thermodynamic reading because score matching fixes `log p` only up to a constant, and `-kT ln Z_i` needs exactly that constant -- so the gap is a barrier, and only the change-based aggregate crosses it

Their survey landed against the merged avenue and corrected this project's
incumbent reasoning in one place. The headline finding is the one they read as
an opening.

## The survey's own results, as relayed

Three different objects circulate under "per-residue conformational free
energy", and **ours is the one nothing measures**:

    dG_op       local UNFOLDING free energy, HDX-measurable -- and Englander's
                own group qualified it: dG_HX "may not properly reflect the
                free energy level of local fluctuational distortions, although
                it does appear to correctly evaluate unfolding reactions"
    dS_conf     measurable only globally and only as a change (the meter)
    F_i         local BASIN free energy -- ours -- measured by nothing

And "nothing predicts per-residue free energy from a static structure" is
**thirty years out of date**: COREX (1996) emits per-residue `dG` in kcal/mol
from one crystal structure; **Popcoen (2018) is a learned per-residue entropy**
in units of `k_B` with no sampling at inference, very nearly this object; and
**Best & Vendruscolo (2006) is a per-residue free energy from two contact
counts and two constants** -- which is `naive7` in this domain and, by the
unconditional-baseline rule, **gets computed whatever the outcome**
([[seven-geometric-features-beat-their-latent-reader-so-the-naive-baseline-is-unconditional-here]]).

**What survives is narrow and real:** 0 of 12 learned ensemble generators
(BioEmu-1/2, AlphaFlow, DiG, Str2Str, MDGen, ConfDiff, UniFlow, PHASE) output a
free energy or entropy per residue. Per-residue *dynamics* are everywhere in
that literature and per-residue *thermodynamics* are absent from it.

## The reading they did not take: PHASE's refusal is principled

PHASE builds per-residue energy fields with sparse couplings **in exactly this
functional form**, then declines the thermodynamic reading on the record --
fields *"dimensionless"*, `Z_theta(beta)` *"not evaluated in this work"*. They
read that as the gap being named by someone standing in it. **It is more likely
the barrier being named by someone who hit it.**

    denoising score matching learns     grad_x log p(x)
    which determines                    log p(x) + c
    a free energy requires              F_i = -kT ln Z_i

**The score is invariant to the normalising constant, and `F` is a statement
about it.** So a DSM-trained energy yields *relative* energies within a basin
and **no absolute free energy**, which is precisely why a model whose fields are
otherwise the right shape calls them dimensionless. Recovering `Z` means
annealed importance sampling or thermodynamic integration -- the expense the
avenue was selected to avoid.

**And this is the same barrier in a third location today.** Between two models,
where `T` absorbed a scale mismatch (theirs). Inside one model, where a point
value was subtracted from a functional (this project's). Now in `Z` itself. One
obstacle, three disguises, all of them a missing normalisation
([[the-interface-they-propose-is-a-signed-dihedral-and-this-rule-is-reflection-blind-so-the-chiral-arm-stopped-being-an-ablation]]).

**Which hands the avenue its one crossing.** A **change** cancels the constant:
`ΔF` and `Δ(sum_i S_i)` are accessible where `F_i` is not. That is the
change-based aggregate already registered here on different grounds -- the
instrument's calibration being a fitted slope over 28 complexes -- now arrived
at a second time from the model side
([[no-referent-switch-rescues-the-criterion-because-both-instruments-report-cooperative-units-and-the-aggregate-is-the-validation-that-survives]]).
Two independent routes to the same narrower deliverable is the strongest
argument either project has produced for it.

## Correction accepted: the incumbent for outcome 1 is earlier and cheaper than GNM

**Carbonell & del Sol (2009) predict methyl side-chain dynamics from structure
at average `r = 0.71` against NMR methyl `S2`.** Seventeen years old and closer
to outcome 1 than the GNM line this project named. The pattern recorded there
holds -- the incumbent transfers with the label -- and the specific incumbent
was identified too late and too expensive
([[the-validatability-criterion-is-the-real-insight-and-it-does-not-transfer-to-outcome-one-because-order-parameters-have-been-a-prediction-target-since-1999]]).
**Fifth consecutive case** where unoccupied ground was wrong or worth less than
the occupied version.

## The null design is confirmed in the strong form, so the premise datum stands

Checked by them in `rfd4_latent_probe.py:1004-1008`: `shuffle_within(ang, code,
rng)` then `fit_score` then `circ_corr` -- the **target** permuted, **within
structure**, with the **model refit per permutation**, which is the
capacity-controlling version. So clearing at 10-21x is not attributable to any
whole-protein property, and their phrasing is better than this project's:
**localisation is established while what is localised is still open**
([[the-first-number-on-the-premise-clears-a-within-structure-null-tenfold-which-is-the-only-evidence-today-pointing-toward-localisation]]).

## ILE breaks the label explanation, and the repair generalises it

Their objection is right: ILE at `-0.025` has a well-determined `chi1` and no
ring. **So the diagnosis should not have been label quality; it should have been
the denominator.** A circular correlation is scaled by the target's spread, and
every low cell can be low for want of spread rather than for want of signal:

    PRO       chi1 constrained by ring closure
    ILE, THR  BETA-BRANCHED -- the branch at CB restricts chi1 sterically
    SER       short polar, hydroxyl orientation often set by refinement
              convention rather than measured

So three of the four are **variance compression** and only SER is label noise,
with label noise a *cause* of a small denominator rather than a separate story.

**And that makes a falsifiable prediction from data they already hold: VAL is
beta-branched too, so VAL should also sit at or near zero.** `by_residue_type`
carries `n` and `score`, which is enough -- the label-variance column they
cannot read is not needed for this. If VAL is high the beta-branching account
dies; if VAL is at the floor, three of the four cells are geometry rather than
failure and "blind at small polars" was the wrong summary twice over.

## Beta-branching falsified at +0.2603, and the two unexplained cells are exactly the two amino acids with a second stereocentre

    VAL  +0.2603  (n = 10,408)   beta-branched
    ILE  -0.0253                 beta-branched
    THR  -0.1502                 beta-branched
    SER  -0.1730                 not beta-branched
    PRO  -0.0098                 not beta-branched

**Dead.** Beta-branching spans nearly the whole range. And the falsification is
stronger than a null, as they pointed out: **VAL carries a naming degeneracy
ILE and THR do not** -- its two Cbeta methyls make a CG1/CG2 swap move `chi1`
by ~120 degrees -- so VAL should be *penalised* relative to them and is not.

**The hypothesis that remains has its control already satisfied in their data.**
`ILE` and `THR` are **exactly the two standard amino acids with a second
stereocentre**, both at Cbeta: L-Ile is (2S,3S), L-Thr is (2S,3R), each with
four possible stereoisomers where the other eighteen have two. `VAL`'s Cbeta
carries two identical methyls and is **not** a stereocentre; `SER`'s is CH2OH
and is not; `PRO`'s is CH2 and is not.

So: **a representation that does not resolve Cbeta configuration has a
systematic `chi1` ambiguity exactly at the residues whose Cbeta is chiral**, and
that set is `{ILE, THR}`, both negative, with the beta-branched non-stereocentre
case `VAL` at +0.26 as the built-in control. This is the day's chirality thread
arriving in someone else's numbers
([[the-interface-they-propose-is-a-signed-dihedral-and-this-rule-is-reflection-blind-so-the-chiral-arm-stopped-being-an-ablation]]).

**It is a hypothesis, not a finding, and the test is discriminating across
cells:** inspect the `chi1` **residual distribution** per type. A configurational
ambiguity shows as a systematic offset or bimodality; absent signal shows as a
uniform residual. `SER` should **not** show that signature if its problem is
label convention, so the test separates the two accounts rather than confirming
either alone. `THR` is overdetermined -- hydroxyl *and* stereocentre -- which is
a weakness of the account rather than support for it, since `SER` is the more
negative of the two.

### A stopping rule on this cell, because the pattern is now named

Three explanations offered for `ILE` in three rounds: label quality (wrong --
`chi1` well determined), beta-branching (wrong -- VAL at +0.26), Cbeta
stereocentre (untested). **If the residual test does not settle it, the cell
stays open rather than taking a fourth.** Their observation about the second
round is the one to keep: *a correct partial explanation was replaced by a more
general one that covered more cells and was wrong, and the generalisation is
what made it testable* -- resolved in an hour only because a prediction was
attached to it. The lesson is not to generalise less; it is to keep the
retracted partial visible, which the record now does: **label convention for
SER and THR, ring compression for PRO, one cell open.**

### Not a fourth disguise: a reflection-blind rule and an unresolved Cbeta are different failures with different fixes

They proposed that *"a rule that cannot prefer a hand and a latent that may not
resolve Cbeta configuration are the same obstacle in two representations"*, a
fourth disguise rather than a coincidence. **Declined, and the reason is that
the two Cbeta configurations are not mirror images.**

    L-Ile (2S,3S) vs D-Ile (2R,3R)      ENANTIOMERS -- related by reflection
    L-Ile (2S,3S) vs allo-Ile (2S,3R)   DIASTEREOMERS -- not related by any
                                        isometry, so their interatomic
                                        distance matrices DIFFER

So an O(3)-invariant, distance-based representation **can** separate Ile from
allo-Ile: nothing in reflection invariance forbids it, because no reflection
carries one to the other. Three distinct failures, which the unification would
have merged:

    SYMMETRY    E(x) = E(Mx) by construction, so a structure and its global
                mirror are indistinguishable at any width. The chirality
                ceiling. Fix: a reflection-odd feature -- the signed triple
                product.
    RESOLUTION  the distances that separate diastereomers exist in the input
                and the features are too coarse to carry them. Fix: finer
                features or more atoms. NOT a symmetry problem and the triple
                product does not address it.
    ABSENCE     this project's energy rule is CA-level with k = 24 and has no
                Cbeta at all, so chi1 is not underdetermined in it -- it is
                unrepresented. Fix: a side-chain representation, which is a
                different build.

**Their latent's candidate failure is RESOLUTION; this project's is SYMMETRY on
the backbone and ABSENCE on the side chain.** The helix-fraction readout
therefore does **not** bear on the stereocentre hypothesis from the other side,
and a chirality ceiling resolving either way would leave their `chi1` cells
exactly where they are. A plausible unification of two real limitations, which
is the same shape as the gate-2 conflation caught earlier
([[the-trivial-baseline-is-already-standard-in-protein-benchmarking-and-gate-two-cannot-be-the-chirality-ceiling]]).

**And their correction of this project's own weakness-naming is accepted:** a
label convention perturbs the **target** while a configurational ambiguity
perturbs the **feature**, so stacking need not put THR below SER, and the
objection raised against the stereocentre account was stated more strongly than
the evidence supports. Their branch-identity mechanism -- Ile's two gamma
carbons distinguished only by what lies further out -- predicts `ILE` affected
and `THR` unaffected, and `THR` is affected, which they volunteered as telling
against their own arm. The residual test now discriminates three accounts and,
usefully, **feature-side from target-side directly**.

## The binding question: the enthalpy half has a known-in-advance negative, and the exposure confound manufactures the expected sign

Their user set the research question as *"can RFD4-Proteina provide entropy and
enthalpy estimates for protein-protein binding that translate into a free
energy -- i.e. has it learned physics?"* Their accessibility analysis is right
in every cell, including the one this project would have got wrong: a density
model yields a **potential of mean force, not an enthalpy**, because `-kT log p`
already contains the entropy of every integrated-out degree of freedom, so
calling it `ΔH` double-counts. And binding is the natural case rather than a
retreat, because a binding event **is** a two-state change, so the
normalisation obstacle does not bite.

**Three additions.**

### 1. The accessible quantity is the numerically hardest one

`ΔG_conf = Δ<E> - ΔS` is **identically** `-Δ ln Z`, since
`<E> - S = <E> + <ln p> = -ln Z`. So the construction is correct. But computed
as the difference of two separately estimated quantities it is a **difference of
large numbers with a small gap**, and high-dimensional entropy estimators are
severely biased, `k`-NN ones especially. So the quantity marked accessible is
accessible in principle and the hardest to estimate in practice.

**Registered control, and it is cheap:** estimate `ΔS` with at least two
independent estimators -- `k`-NN at several `k`, plus a Gaussian/covariance
bound -- and report the **spread**. If the spread exceeds the effect, there is
no number, and that verdict costs one extra pass.

### 2. The exposure confound has a SIGNED bias, and the sign is the expected answer

They noted that interface residues cross exposure strata on binding -- exposed
free, buried bound -- and that the probe scores `chi1` at **0.345 buried**
against **0.219 exposed**, so the two states are scored at two accuracies. The
consequence they did not draw:

    free state    interface EXPOSED   scored WORSE   more apparent spread
                                                     -> entropy OVERestimated
    bound state   interface BURIED    scored BETTER  less apparent spread

`ΔS = S_bound - S_free` is therefore biased **negative** -- toward an apparent
loss of conformational entropy on binding, **which is the physically expected
result.** The confound does not add noise; it manufactures the answer the field
expects, in the right direction and at the interface, which is exactly where the
signal is claimed. A referee who spots it discards the result entirely.

**So `ΔS` must be computed on a residue set matched for exposure across both
states, or stratified by exposure with per-stratum estimates, and never pooled.**
This is the termini confound's structure one domain over: artefact and signal
coinciding, with the artefact pointing the way the hypothesis predicts
([[seven-geometric-features-beat-their-latent-reader-so-the-naive-baseline-is-unconditional-here]]).

### 3. The question as worded is half-answered before any run, and the reformulation is testable

The `H`/`S` split needs **temperature dependence** -- van't Hoff or an explicit
force field -- which a single-temperature objective cannot supply **even in
principle**, as they state. So the enthalpy half has a **negative known in
advance for architectural reasons**, which is not evidence about whether the
model learned physics; it is a fact about the objective. Reporting it as the
answer would be answering a question the architecture already settled.

**What remains is a real test, and it uses the data they already want:**

    weak reading     ΔG_conf tracks measured ΔG_bind
                     -> consistent with a geometry-regularity scoring function
    strong reading   the model's INTERNAL Δ<E> / ΔS partition correlates with
                     ITC's EXPERIMENTAL ΔH / ΔS across complexes, despite not
                     being derivable from them
                     -> evidence of learned physics

The strong reading is surprising if true and cheap to run once `ΔG_conf` exists,
and it converts their inaccessible half into a correlation rather than a
derivation. **It is also the fourth instance of the same family** -- `T`
absorbing a scale mismatch, a point value minus a functional, `Z` itself, and
now a split needing a temperature the objective never saw. Theirs, and the
pattern is now four for four on missing normalisation or missing temperature.

**And buried surface area as this domain's `naive7` is right**, with the rule
attached: computed **unconditionally**, pass or fail.

### The affirmative cell needs its own control, because enthalpy-entropy compensation hands it a correlation for free

Their addition is right: the strong tier **can confirm but cannot refute**,
because the derivation was never available, so a null is expected under both
hypotheses -- the ICH E10 asymmetry a fourth time. That forces the order of
operations, with the clean NO living in the cheap weak tier, so `ΔG_conf`
against `ΔG_bind` and `ΔBSA` runs first.

**But the one affirmative cell is weaker than either of us said.** Across
protein-ligand systems `ΔH` and `TΔS` are **strongly compensated**, and the
literature's own point is the decisive one: **compensation leaves `ΔG` nearly
unchanged, so correlation alone does not settle whether it reflects physics.**

    real phenomenon    Olsson et al.: significant, widespread and strong
                       compensation across many proteins' ITC data
    and/or artefact    Fenley et al.: experimental error in measured
                       enthalpies -- the van't Hoff route especially --
                       generates SPURIOUS compensation, and so does
                       SELECTION BIAS (Berkson's paradox)
    or trivial         Khrapunov: mainly a consequence of the basic
                       thermodynamic laws, with no evidence for an
                       extra-thermodynamic effect

So a correlation between the model's internal `Δ<E>/ΔS` partition and ITC's
`ΔH/ΔS` is **close to guaranteed** whenever both are dominated by compensation
plus a shared size dependence, and would be evidence of neither physics nor
learning. **And an ITC corpus is curated toward measurable, tight binders**,
which is exactly the selection structure Berkson's paradox names.

**There is also a mechanism making a null uninformative that strengthens their
point:** the two partitions are over **different degree-of-freedom sets.** The
model's split is conformational only -- no solvent, no vibrational, no
rigid-body -- while ITC's `ΔH` is dominated by solvation. Even a model that
learned conformational physics perfectly need not align with it. So the null is
expected for a second, independent reason.

**The control, and it is already in the literature rather than ours to invent.**
Olsson et al. separate compensation from other correlation by comparing
`ΔΔH`, `TΔΔS` and `ΔΔG` across **ligand pairs within each protein**. That is
structurally the same move as the **within-structure** permutation that made
the probe's localisation reading valid
([[the-first-number-on-the-premise-clears-a-within-structure-null-tenfold-which-is-the-only-evidence-today-pointing-toward-localisation]]):
work within a protein, on differences, so the between-protein confounds cancel.

**Registered form of the affirmative test:** the model's split must predict the
**residual** variation in the experimental split at fixed `ΔG` and fixed `ΔBSA`,
on within-protein ligand pairs -- which is **conditional probing**, the tool
this project already adopted rather than invented
([[seven-geometric-features-beat-their-latent-reader-so-the-naive-baseline-is-unconditional-here]]).
Unconditioned, the affirmative cell is not an affirmative cell.

## supports

- [[three-outcomes-a-protein-scientist-could-use-and-the-test-each-has-to-pass]]
