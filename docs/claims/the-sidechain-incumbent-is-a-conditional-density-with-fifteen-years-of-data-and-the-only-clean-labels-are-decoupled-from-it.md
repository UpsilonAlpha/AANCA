---
type: observation
status: supported
evidence: literature
sources: [RFD4-Proteina scoping session, Shapovalov & Dunbrack 2011, wwPDB validation guide, EDIA/density-fitness, PSB 2022, Proteins 2012]
---

# The per-residue sidechain incumbent is a conditional density estimated from fifteen years of high-resolution data, learned versions are packers rather than scorers, and every non-circular label is one that was decoupled from the incumbent

The RFD4-Proteina session reopened -- its fold-scale gate having failed -- to scope
a per-residue **sidechain / rotamer packing** energy over its frozen 32-dim
latents, and asked for the incumbents, the prior art, and the ground truth. The
answer bears on this project because one of its failure modes is this project's
outcome 1.

## The field is crowded and per-residue is the native output format

`fa_dun` is `-ln p(chi | phi, psi, aa)` from the Dunbrack backbone-dependent
library, evaluated per residue by construction, and Rosetta emits every term
per residue. MolProbity rotamer percentile is per residue. DFIRE and FoldX are
per-residue decomposable. So *"gives a usable per-residue number"* does not
discriminate between candidates in this domain, unlike the backbone-flexibility
domain where the incumbent (GNM) gives a matrix
([[the-incumbent-for-both-top-outcomes-is-an-elastic-network-model-and-the-record-never-names-it]]).

**Learned prior art is packers, not scorers.** SIDEpro refines
library-derived rotamer probabilities with networks and beats SCWRL4's rigid
model; an SE(3)-transformer packer still identifies a conformer from a library;
a 2026 Dirichlet-prior Bayesian model is *comparable* to Dunbrack 2011 at
~59-60% chi accuracy. No head-to-head learned win over the library surfaced.
**But that absence is not a gap**, because any predictor yields a scorer for
free as the log-likelihood of the observed conformer -- which is what `fa_dun`
already is.

## The architectural point, which is their own result turned on them

Their decoder receives `bb_ca` as a separate channel, and phi/psi are
determined by the CA trace. By the principle their 243x attenuation measured --
*what a decoder receives for free is what its latent need not keep* --
the latent may not retain **the entire input to `fa_dun`**. So the one-line
test proposed to them is a regression of `sin/cos(phi, psi)` off the frozen
latent before any energy is built.

**The same statement now has three instances**, two of theirs and one of
ours ([[the-port-is-given-the-contact-graph-and-never-the-sequence-so-it-solves-distance-geometry]]).

## The labels, and the circularity has two routes rather than one

**MolProbity rotamer-outlier labels are thresholded Dunbrack density**, so
competing against the library with them is circular by construction. Per-residue
**density fit** is the independent label and is already archived: EDIAm/OPIA,
RSCC and RSR via `density-fitness`, per-residue RSRZ in wwPDB validation
reports, with RSCC > 0.95 very good and <= 0.80 poor, EDIAm < 0.8 flagging
inconsistency.

**But deposited coordinates were refined against that density under restraints
that often include rotamer terms**, so model-vs-density carries circularity by
a second route -- and a 2009 autofix paper reports a backward-fit conformer
scoring *higher* on density than the rotameric fit, so the two labels disagree
and the sign is not reliably "density wins". The clean variants are omit maps,
PDB-REDO re-refinement pairs where the conformer changed, and sub-1.2 A
structures. CASP is a predictor benchmark (chi recovery against the native),
not a flagger benchmark.

**The transferable rule**: a label is only independent of the incumbent if
something decoupled it from the incumbent, and "comes from the experiment"
is not sufficient when the model was fitted to the experiment under the
incumbent's restraints.

## The collision, and it is outcome 1

One of their candidate failure modes -- *a residue modelled as one conformer
that is really several* -- **is this project's outcome 1 in the sidechain
domain**: a per-residue conformational-tolerance number from one structure,
with no trajectory and no B-factor. Put to them as a choice: strain (is this
conformer improbable given its environment) does not collide; heterogeneity
does, and one of the two projects should then stop.

Mild evidence they are distinct questions: the incumbent stacks differ
entirely. Ours is contact count then GNM; theirs is Dunbrack then clashscore.

## And the two protocol items transferred back unchanged

Their own unconditional-baseline rule, instantiated for their deliverable as
`fa_dun` plus a per-residue clash count computed pass or fail; and the
conditional-probing form they found for ours, asking for usable information in
the latent **beyond** that baseline as one number
([[seven-geometric-features-beat-their-latent-reader-so-the-naive-baseline-is-unconditional-here]]).
The termini confound is worse on sidechains than on backbones, because
sidechain quality degrades with both chain-end proximity and solvent exposure,
and the labels degrade with them too.

## supports

- [[the-architecture-turns-protein-structure-questions-into-ablations-with-controls]]
