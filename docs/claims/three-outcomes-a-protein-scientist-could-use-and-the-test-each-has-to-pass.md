---
type: claim
status: open
sources: [regrowth_dispersion.py, potts.py, generation_metrics.py, seqgen]
---

# Three outcomes of this work that a protein scientist could use, each stated as an artefact rather than a capability, and the test that decides whether it is about proteins or only about models

Ulban, 1 Dec: *"list 3 concrete outcomes from this AANCA work useful to the
field of protein science."*

**The discipline this note holds itself to.** Most of what this project has
produced is about *models*. A protein scientist already knows the peptide bond
is 3.80 A; that a model which cannot see it fails is a fact about the model.
So each outcome below has to survive one question: **does someone studying
proteins learn something about proteins?** Two of the project's better results
fail that test and are named at the end.

## 1. A per-residue conformational-tolerance number, from structure alone, with no trajectory and no crystallographic B-factor

**The artefact.** For each residue, the **basin radius**: the largest initial
displacement from which the rule returns that residue to its starting
conformation, in Angstroms. One number per residue, from one structure, by
iterating a map.

**Why it is protein science.** It is an estimate of local conformational
tolerance -- which parts of a fold absorb perturbation and which do not. The
existing routes to that quantity are an MD trajectory (expensive, force-field
dependent) or an experimental B-factor (available only where there is a
crystal, and conflating thermal motion with disorder, occupancy and refinement
choices). A basin radius is neither: it is cheap, it is defined per residue,
and it is computable on a predicted structure.

**The test.** Spearman of per-residue basin radius against per-residue backbone
B-factor, on held-out crystal structures. The project's own plan already names
this as the first `experimental` evidence available anywhere under the thesis,
and it has never been run
([[regrowth-dispersion-measures-conformational-freedom]]).

**What kills it.** A rule with no fixed point has no basin, and `conv 0/7` with
`last_move` 0.16-0.49 A/step says the generation arms do not have one yet. This
outcome is downstream of persistence and of nothing else.

## 2. An explicit local potential over backbone conformational basins, in a form that can be read term by term

**The artefact.** A fitted Potts model over discretised backbone states:
per-residue fields `h_i` and per-pair couplings `J_ij`. `src/aanca/potts.py`
already carries exactly this shape and is agnostic to what the states are --
built for 20 amino acids, it fits K Ramachandran basins unchanged, and
`backbone.measure_backbone_torsions` supplies the discretisation input.

**Why it is protein science.** `|J_ij|` answers *which neighbours constrain
this residue's conformation, and how strongly* -- a readable, ablatable
statement about a specific fold, not a hidden state to be probed. Summed over
a loop it gives **conformational entropy**, which is pre-organisation as a
computable quantity rather than a narrative. That turns the binder hypothesis
into a prediction: a pre-organised CDR is one whose residues are strongly
coupled.

**The test.** Fit it for the CDR loops of free-versus-bound antibody pairs
where the conformational change on binding is known, and ask whether coupling
strength separates the loops that reorganise from the loops that do not. That
is a prediction a designer can act on before synthesis.

**What kills it.** The couplings coming out flat, or the ensemble they are
fitted to being a delta function -- which the current objective actively
produces, since it is trained toward one native
([[destruction-and-regrowth-yields-a-local-statistical-potential]]).

## 3. A quantitative statement about distance-based objectives that applies beyond this project

**The artefact.** Two numbers and a consequence, and the first two are already
measured.

  * At `crop_size = 128`, the chain's 127 bonded pairs are **1.56 %** of the
    8,128-pair set. An all-pairs distance objective therefore weights the
    peptide bond at `O(1/N)` and the long-range pairs at `O(1)`.
  * Our samples read **CA-CA sd 5.128 A** against a natural 0.043, with 96 % of
    bonds outside 3.80 +/- 0.10, *while the loss falls*
    ([[supplying-the-sequence-moves-the-bond-length-and-the-clash-rate-but-not-the-bond-distribution]]).
  * P-SEA's helix windows are `d3` 5.3 +/- 0.5 A and `d4` 6.4 +/- 0.6 A, so a
    chain with that spread **cannot** register secondary structure, in either
    hand ([[the-rule-cannot-prefer-a-hand-but-that-is-not-why-there-is-no-secondary-structure]]).

**Why it is protein science rather than a note about our loss.** Pairwise
distance objectives are used widely in structure prediction and design, and the
`O(1/N)` dilution is a property of the objective, not of this architecture: any
method optimising all-pairs distances under-weights chain geometry by the same
factor, and gets worse as the protein gets longer. The chain is where
secondary structure comes from, so the dilution has a structural consequence
and we can state its size.

**The test.** That the ordering is causal rather than correlational: an
objective whose terms are local by construction should fix the bond
*distribution* -- not its mean, which cancellation already supplies -- and
secondary structure should become possible. If local supervision leaves the
bond distribution unchanged, the `O(1/N)` story is wrong.

## And two results that do NOT pass the test, named so they are not oversold

  * **"A local rule fails to generate because it cannot represent the peptide
    bond."** Our strongest clean experiment, and it is about models. A protein
    scientist learns nothing about proteins from it; it belongs in the methods
    argument ([[the-architecture-turns-protein-structure-questions-into-ablations-with-controls]]).
  * **"A distance-based objective cannot select a hand."** True, derived from
    one line, and not news: a distance matrix determines a structure only up to
    reflection, which is textbook. What is ours is noticing it applies here,
    not the fact.

## RANKED 1 Dec, by Ulban, and outcome 3 is demoted

Ulban restated the three as the standing objective, in this order:

  1. the per-residue conformational-tolerance number;
  2. the readable local potential, `h_i` and `J_ij` over backbone basins;
  3. the `O(1/N)` dilution -- **"least important"**.

So this note's ordering is now the project's, and two consequences follow that
the note did not state.

**Outcome 1 is blocked by a measured fact, not a missing protocol.** A
tolerance number is a basin radius, and a basin needs the native to be an
attractor. It is not: started 1.168 A from native the rule ends 1.934 A away
([[the-rule-damages-a-near-native-start-so-the-native-is-not-an-attractor-and-the-sigma-band-is-why]]).
**The top-priority outcome is therefore gated on the one thing no arm in this
project has ever been asked for**, which is why `[mvp_narrow]`'s first
registered gate is `rule < start` in the smallest sigma bin and not anything
about RMSD or secondary structure.

**Outcome 3 being least important removes the main reason to keep the
all-pairs objective.** The `O(1/N)` result is a *finding about* that loss
family; if it is not the deliverable, there is nothing to be gained by
continuing to train under the loss that produces it, and the local-energy
direction stops competing with outcome 3 for the same runs.

**And outcome 1 may be occupied.** PLACER is a local conformational-ensemble
model by construction and RFD4-Proteina reproduces its preorganisation readout
at 42x the throughput of the next-best binder method
([[what-an-aanca-can-learn-that-a-pairformer-cannot-and-the-reverse]]). Whether
that forecloses outcome 1 turns on a detail this record does not have: whether
their number is **per residue** and externally validated, or per design and
internal to a ranking task. Ulban has asked the RFD4-Proteina scoping session
directly, and the answer decides whether outcome 1 is ours to pursue or ours to
drop. **If it is per-residue and B-factor-validated, outcome 1 should be
dropped rather than reproduced worse**, and outcome 2 becomes the whole of the
protein-science case.


## CONCEDED 1 Dec: the discretisation is an engineered feature and outcome 2 is mis-specified

Ulban, pressing the question a third time: *"why are explicit sparse couplings
over discrete backbone states actually useful? ... it seems like you're
imposing constraints on something that should be learned again."*

**He is right and the three bullets above do not answer it.** They say what a
coupling matrix is good for; they do not justify **discrete**, which is the
part that is imposed.

**And the global form of the question is textbook.** That backbone dihedrals
are multi-modally distributed -- the alpha region, the beta region, the
left-handed alpha region -- is Ramachandran, 1963. Choosing K Ramachandran
basins imports that known structure as a modelling prior. So "has this not
already been tested" is fair: the global answer is yes, long ago, and not by us.

**The honest justification is conditional, and it is a measurement we have not
made.** Discrete sparse couplings are useful in exactly one circumstance: when
a residue's conformational distribution **conditioned on its fixed
environment** is multi-modal.

  * If that distribution is **unimodal**, a Gaussian or harmonic model is
    sufficient and strictly cheaper. A covariance block, or a GNM inverse, has
    the same content with one parameter
    ([[the-incumbent-for-both-top-outcomes-is-an-elastic-network-model-and-the-record-never-names-it]]),
    and a Potts model over imposed basins is more parameters for no more
    information.
  * If it is **multi-modal**, the harmonic model is not merely coarser, it is
    **wrong there** -- and saying which residues those are is a protein-science
    statement: *this region is switch-like rather than floppy.* That is the
    whole of the case, and it is unmeasured.

## So the deliverable is restated

**Not** "fit `potts.py` over K Ramachandran basins". That is the engineered
version, and it decides the answer in the setup.

**Instead**: measure, per residue, whether the local conformational
distribution conditioned on a fixed environment is multi-modal, and where --
with the number of modes falling out of the data rather than chosen. A discrete
coupling model earns its place only where multi-modality is found, and then K
is **measured**, not picked.

This is cheaper as well as more honest: a modality readout on an ensemble is a
far smaller object than a fitted Potts model, and it is the thing that decides
whether the Potts step is worth taking at all.

**And it retires an argument this record has been leaning on.** That
`src/aanca/potts.py` already exists, is alphabet-agnostic and would fit
backbone basins unchanged has been cited repeatedly as support for the
programme. It is not support. Having the code is why the discretisation looked
free; it is no evidence that the discretisation is right, and citing it that way
is how an available tool turns into a research design.

**The prerequisite is unchanged.** Modality needs an ensemble, an ensemble needs
the native to be an attractor, and it is not one
([[the-rule-damages-a-near-native-start-so-the-native-is-not-an-attractor-and-the-sigma-band-is-why]]).


## Both framings of outcome 1 are recorded, so no reading of the arms is wasted

The restatement proposed above is a **scope** decision and Ulban's to make. The
*recording* decision is mine, and it does not have to wait: **both framings are
kept, not one replacing the other**, because they cost nothing to hold together
and the arms are queued either way.

    as written    a per-residue conformational-tolerance number, from one
                  structure, with no MD trajectory and no crystallographic
                  B-factor
    as a measure  is per-residue conformational tolerance predictable from
                  local structure at all -- with contact count first, then
                  GNM, as the incumbents it must beat?

**Why holding both is strictly better than choosing now.** Under the second
framing every outcome of the energy arms is informative: ours beating the
incumbents answers it, ours losing to them answers it, and ours never existing
answers it. Under the first only the first case answers anything. So the second
framing dominates -- but the first is what the project has been pursuing and
what the three-outcome ranking was built on, and replacing it unilaterally
would quietly change what the project is for.

So: the measurement framing is the one the readouts will be reported against,
and the artefact framing stays on the record as the original. If Ulban prefers
the original to govern, nothing has been lost; if he prefers the restatement,
it is already the operative one.

**And the baseline order is settled regardless of which framing governs**:
**contact count before GNM.** Contact topology is what a learned flexibility
measure reproduces first, and any such measure correlates with coordination
number for free -- so if the tolerance number is approximately a function of
neighbour count, the sequence-awareness claim is unsupported however well it
correlates with B-factors. GNM is the second rung and is itself only the
harmonic, sequence-blind case.


## supports

- [[a-local-per-residue-rule-can-build-a-protein-backbone]]

## The prior art inverts the ranking, and the inversion is Ulban's call to make

Two near-prior-art instances now sit on **outcome 1** and none on outcome 2:

    outcome 1   per-residue conformational tolerance from one structure
                PROTEUS      plasticity from a generative model's latents
                ProteinEBM   per-residue ||r^(i)||^2, a denoising-difficulty
                             measure, which is tolerance rather than strain
                neither computed the per-residue number

    outcome 2   an explicit local potential over backbone conformational
                basins, readable term by term
                nothing found

**What survives both instances is the one word "readable".** A squared residual
norm is per-residue decomposable but has no terms in it, and 85M parameters is
unreadable at any level, where a 6,432-parameter rule with a two-layer `phi_e`
can carry named terms over named geometry
([[an-existing-energy-already-decomposes-per-residue-and-nobody-computed-it-so-the-first-move-is-an-inference-pass-not-a-build]]).

**That is the first argument for outcome 2 over outcome 1 on grounds other than
the ranking itself** -- and it points the opposite way to the ranking, which put
outcome 1 first and outcome 2 second.

**Recorded, not acted on.** The ranking was Ulban's, the evidence for inverting
it is put to him with the reasoning above, and the ProteinEBM weight-release
check gates outcome 1 either way: if the weights are out, one inference pass
over their checkpoint tests outcome 1's deliverable before this project builds
anything for it.

### A second argument for outcome 2, and it is the first thing the equivariance result buys

ProteinEBM is **non-equivariant by design** and applies a random rotation and
translation before every scoring pass, so its per-residue energy is not
frame-invariant: `e_i` depends on the molecule's lab-frame orientation, and
only its expectation over draws is well defined.

**The rule here is O(3)-equivariant by construction** -- every network input is
built from squared interatomic differences -- so its per-residue energy is
invariant to rotation *and* reflection exactly, with no augmentation variance to
average away.

So the second argument for outcome 2 is not readability or parameter count: **the
quantity is well-defined in the first place.** A per-residue energy that varies
with lab-frame orientation is not a physical quantity even where its
expectation is useful.

**And this is the first thing the equivariance result buys rather than costs.**
It has been filed all day as the limitation that makes a right-handed helix
unlearnable
([[the-rule-cannot-prefer-a-hand-but-that-is-not-why-there-is-no-secondary-structure]]).

#### And that argument has a cost, stated in the same breath

The favourable framing above must not stand uncosted. **Exact O(3) invariance
includes invariance to reflection, which is the same property that makes a
right-handed helix unlearnable here**
([[the-rule-cannot-prefer-a-hand-but-that-is-not-why-there-is-no-secondary-structure]]).
The invariance group that buys well-definedness is too big by exactly one
generator.

    what is wanted   exact SO(3): well-defined AND chirality-aware
    what is here     exact O(3):  well-defined, chirality-BLIND
    ProteinEBM       approximate SO(3): chirality-aware, estimator only

**All three positions are compromised, and this one is compromised in the
dimension that matters most for protein geometry.** The `[energy_chiral]` arm
queued on Bunya is exactly the attempt to break O(3) down to SO(3) with a
signed triple product -- to keep the well-definedness and lose the achirality.
Until it reads out, the well-definedness argument is an argument for a rule
that cannot prefer a hand.
