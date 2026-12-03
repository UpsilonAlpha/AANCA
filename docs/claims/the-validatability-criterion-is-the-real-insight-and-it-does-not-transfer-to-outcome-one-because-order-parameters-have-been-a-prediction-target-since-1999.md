---
type: observation
status: supported
evidence: literature
sources: [Haliloglu & Bahar Proteins 1999 37:654-667, Temiz Meirovitch & Bahar 2004, neural-network S2 from structure 2008, cdsAF2, J Biomol NMR 2024 random forest, DynaMine, RFD4-Proteina scoping session]
---

# Their validatability criterion is the day's best framing and the transfer to outcome 1 fails: NMR order parameters have been a structure-based prediction target since 1999, and the incumbent is the one already recorded for outcome 1

Ulban merged the two projects on the judgement that the other session's avenue
is the most promising, and that session's user then chose reading 1: a
per-residue local free energy `F_i = -kT ln Z_i` with `T = 1`, validatable
experimentally. Under reading 1 the composite is dead and this project's rule
is not the entropy half, so **the interface and the dependency both dissolve**
([[the-interface-they-propose-is-a-signed-dihedral-and-this-rule-is-reflection-blind-so-the-chiral-arm-stopped-being-an-ablation]]).

## The criterion, which is the strongest framing either project produced today

Theirs, and it is correct: **every crowdedness objection accumulated against
the per-residue direction predicts a measure of model error** -- `fa_dun`,
per-residue CASP quality estimation, QMEAN's learned per-residue lDDT, pLDDT.
A free energy is a physical quantity with its own experimental observables, so
none of those is an incumbent on it. The criterion that produced this was
**validatability**, named by their user rather than found in anyone's
literature search.

## The transfer to outcome 1 fails, and this is the reader half of the merge

They suggested the same move for outcome 1: conformational tolerance against
**NMR order parameters** is a physical target, where tolerance against MD RMSF
is a comparison to a simulation. The first clause is right. The conclusion that
this clears occupied ground is **wrong**, and the ground is occupied by the
incumbent this project already recorded.

    Haliloglu & Bahar 1999      GNM vs X-ray B-factors AND NMR relaxation
    Proteins 37:654-667         order parameters, hen lysozyme
    Temiz/Meirovitch/Bahar      GNM and ANM vs 15N data, adenylate kinase;
    2004                        low/high order parameters track slow/fast modes
    neural network, 2008        backbone 15N S2 from 3D structure, 16 proteins
    cdsAF2                      AF2 structure + local contact model -> NH S2
    J Biomol NMR 2024           random forest on NMR ensembles, Pearson 0.817,
                                RMSE 0.131 on 10 test proteins
    DynaMine                    SEQUENCE-ONLY S2, trained on 218,259 residues
                                across 2,015 BMRB proteins

So **the incumbent transfers with the label.** `S2` is not unoccupied ground
for a structure-based predictor; it is the ground GNM was validated on 27 years
ago, which makes it the *same* incumbent recorded in
[[the-incumbent-for-both-top-outcomes-is-an-elastic-network-model-and-the-record-never-names-it]]
rather than an escape from it. The validatability criterion clears incumbents
that predict model error; it does not clear an incumbent that predicts the
physical quantity itself, and `S2` has one.

**Two consequences that are gains rather than losses.**

  * **The 2008 result independently confirms the registered baseline order.**
    Its predictions *"depend most strongly on local packing density"* and on
    secondary-structure probability -- which is the published form of the rule
    already registered here, that **contact count comes before GNM**
    ([[seven-geometric-features-beat-their-latent-reader-so-the-naive-baseline-is-unconditional-here]]).
    A referee reaching for it finds it confirming the protocol rather than
    puncturing it.
  * **The label change still buys the decoupling rule**, which is the one thing
    it does buy. Relaxation-derived `S2` comes from `R1`, `R2` and the
    heteronuclear NOE -- a dynamics measurement, not a product of structure
    refinement -- so it is **not fitted under the incumbent's restraints** and
    passes the rule the density-fit labels failed
    ([[the-sidechain-incumbent-is-a-conditional-density-with-fifteen-years-of-data-and-the-only-clean-labels-are-decoupled-from-it]]).
    MD RMSF never passed that rule at all; it is a simulation under a force
    field.

## Three costs of the reframing, to be stated before it is adopted rather than after

  * **Timescale.** Backbone amide `S2` reports **ps-ns** amplitude. It is blind
    to us-ms motion, so `S2` is not conformational tolerance in general -- it is
    fast-timescale order. The same critique this project levelled at B-factors
    applies here: the label measures something adjacent to what the claim says.
  * **Two label families, not one.** Relaxation-derived `S2` is small and
    direct; chemical-shift-derived `S2` (DynaMine's labels) is large and a
    proxy, and being derived from the same shifts used in assignment and
    refinement it is **less decoupled**. They must not be pooled.
  * **Sample size inverts.** ATLAS offered 1,290 proteins of MD. Relaxation
    datasets with per-residue `S2` are orders of magnitude fewer and are
    heterogeneous in temperature, field and pH. The physical label is cleaner
    and much scarcer, which is the same cost structure as every other choice
    recorded today.

**And the level confusion to avoid:** methyl `S2_axis` maps to **side-chain**
conformational entropy, while outcome 1 as written is a backbone quantity. The
referent for a backbone tolerance number is backbone amide `S2`, not
`S2_axis`; the two are not interchangeable and only one of them is about the
backbone.

## What the merge costs, named rather than left implicit

One project on one avenue removes the condition that produced the day's error
catches. The record states it: *"a reader who has run the same code is a
co-author"*, and the peer-reader mechanism caught six of seven. That mechanism
is now **spent by construction**, not by anyone's choice. What remains is
read-before-send, briefed subagents with named required outputs, and the
protocols registered before they run -- the three weakest of the four
([[every-error-caught-today-was-caught-by-a-mechanism-or-an-outside-reader-and-the-reader-has-gone]]).
This finding is the merge's first exercise of the reader role from inside the
merged project, which is the hardest position to do it from.

## supports

- [[three-outcomes-a-protein-scientist-could-use-and-the-test-each-has-to-pass]]
