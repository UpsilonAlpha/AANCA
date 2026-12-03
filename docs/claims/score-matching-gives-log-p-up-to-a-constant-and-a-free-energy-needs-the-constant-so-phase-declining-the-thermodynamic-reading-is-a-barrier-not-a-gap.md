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

## supports

- [[three-outcomes-a-protein-scientist-could-use-and-the-test-each-has-to-pass]]
