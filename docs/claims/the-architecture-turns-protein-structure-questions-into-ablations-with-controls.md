---
type: claim
status: open
sources: [seqgen, nullinput, generation_metrics.py, egnca.py]
---

# What is novel is not that a local rule folds proteins but that it makes "what does a residue need to know?" an experiment with a control, and yesterday's result is the proof of concept

Ulban, 1 Dec, having fixed the widths: *"what is novel or interesting about an
AANCA based model of proteins?"* Three answers, ranked, and the first is the
one to lead with.

## First, the answers that do not survive contact with this record

  * **"It is smaller and cheaper."** It is also worse. Nobody is short of
    backbone generators and this one produces coil.
  * **"It is interpretable."** True and empty as stated. Interpretable *how*,
    and what would anyone learn?
  * **"Local is physical."** A machine-learned interatomic potential is more
    local, more physical and vastly better validated
    ([[the-address-requirement-is-made-by-the-coordinate-loss-and-a-local-energy-removes-it]]).
  * **"Local conformational ensembles."** Published prior art twice over --
    PLACER by construction, and RFD4-Proteina reproducing its preorganisation
    readout at 42x the throughput
    ([[what-an-aanca-can-learn-that-a-pairformer-cannot-and-the-reverse]]).

## 1. The architecture makes the input to one residue a small enumerable object, so "which information is this geometric feature downstream of?" becomes an ablation with a control

This is the contribution, and it is not a promise -- it was executed yesterday.

One thing was removed: the ability to tell a peptide-bonded neighbour from a
spatial neighbour at the same distance. The consequence was specific and
measured -- mean virtual CA-CA 10.035 A in the control against 4.224 A with the
bond visible, native 3.803, with a matched one-variable control, a weight-free
floor and the natural distribution computed by the same code
([[supplying-the-sequence-moves-the-bond-length-and-the-clash-rate-but-not-the-bond-distribution]]).

**That experiment cannot be run on a pairformer, and not because it is
expensive.** The question is ill-posed there: every residue attends to every
other at every block, so there is no "what residue *i* knows" to vary. A local
rule makes that object explicit, small and finite -- a squared distance, a
hidden vector, an edge feature vector -- and therefore makes the information
content of each geometric feature an experimental variable.

So the deliverable is **an instrument**, not a generator. The questions it
answers are about proteins and about representability, in the form: *what is
the minimum local information from which feature X follows?* Bond geometry
needed chain topology. That is one rung, measured, with a control.

## 2. A fixed point is a different object from a trajectory, and it carries structural information a trajectory does not

Every published generator is a **schedule** with the timestep as an input --
RFdiffusion 50 steps, FrameDiff 500, Genie 2 1,000. The structure is wherever
the integrator lands at `t = 0`, and "run it longer" is not defined, because
the schedule ended. A rule with no schedule is applied to its own output, so
the protein is a **fixed point of a map**, and three questions become askable
that are not askable of a sampler:

  * **Is the native structure a fixed point?** Measured, for the conditional
    map with the context pinned: a damaged window returns to the same endpoint
    within 0.0105 A at 10,000 steps
    ([[the-task-is-to-realise-coordinates-for-a-given-contact-graph]]).
  * **How large is its basin?** That is a quantitative statement about how much
    damage a structure tolerates before the rule carries it elsewhere, and it
    is a claim about the structure rather than about the model.
  * **Are there other fixed points?** Several basins under one rule is what
    alternative conformations would *be* here, reached by iteration rather than
    by reseeding noise.

The project's own plan records that nothing in the packing literature reports
convergence, stability past the training horizon, or a basin of attraction.
**And this axis is measurable at any accuracy** -- it does not require the
structures to be good, which is what makes it survive the feasibility verdict
in
[[a-competitive-generator-is-out-of-reach-and-the-representability-characterisation-is-not]].

## 3. If the field is a gradient, the model *is* a decomposable potential, which is the one thing reading a diffusion model backwards cannot give you

ProteinEBM's move is that a score is an energy gradient. But a noise-conditioned
network with all-pairs attention yields an energy of `(structure, sigma)` that
can be *evaluated* and not *decomposed*: every term depends on everything. A
local rule's displacement at residue `i` depends on a bounded neighbourhood and
nothing else, so a gradient field integrates to a **sum of local terms, each
readable on its own** -- the form a force field has, and the form a pairformer
cannot produce.

This is conditional on the curl test and that is the point of running it: if
the learned field has curl, this claim is simply false, whatever the geometry
does.

## The serious objection to answer 1, which is the strongest of the three

**An ablation on a model that does not work tells you about the model, not
about proteins.** That is the real risk and it is not rhetorical.

The conditions under which it is still informative, and all three held
yesterday: the information removed is something proteins demonstrably have (the
peptide bond is not a modelling choice); the readout is a geometric quantity
compared against the natural distribution through the same code; and there is a
matched control differing in one thing.

**Where it currently fails, stated against our own result.** Both arms read
helix 0.0000 and strand 0.0000. Two arms that both fail isolate nothing, so
this instrument presently says **nothing** about what secondary structure is
downstream of. For it to speak about helices, one arm has to produce some. That
is the binary gate already registered, and it is why the gate matters beyond
the feasibility question: it decides whether the instrument has a second rung
or only a first.

## What would support this claim

  1. A second rung: one more geometric feature traced to one more piece of
     information, with a control and a natural reference. Secondary structure
     is the obvious candidate and is gated as above.
  2. A measured basin of attraction, as a radius in Angstroms of initial
     displacement, on a rule that has a fixed point at all.
  3. The curl test, which decides answer 3 outright.

## What would refute it

Every ablation returning the same answer -- that each removal degrades
everything diffusely and nothing is traceable to anything. Then the input being
small and explicit buys no inference about proteins, and the architecture is
only a smaller worse generator.

## supports

- [[a-local-per-residue-rule-can-build-a-protein-backbone]]
