---
type: claim
status: open
sources: [morphogen.py, rollout.py, train_denoise.py, egnca.py]
---

# A residue needs an address only because the loss regresses coordinates to one native structure; a local energy objective asks a transferable question instead and the address requirement dissolves

Ulban's framing, 30 Nov, and it reorganises the project: **one rule, several
fixed targets, each regrowing.** *"This is how physics and chemistry work to
produce a real protein, so in theory it should be learnable, just like a
machine learning potential from molecular dynamics."*

Taken seriously, the analogy is an argument about the **loss**, and it cuts
against every arm the project has run.

## Why an interatomic potential needs no address

A machine-learned potential covers all of chemistry with one function because
of three properties, and our setup inverts all three:

    MLIP from MD                          this project, every arm
    -----------------------------------   ----------------------------------
    receives atom types -- the            all-ones node features; no residue
    chemistry is the boundary condition   identity reaches the rule at all
    receives NO target; learns            handed the native contact graph,
    E(local environment), and the         which is a near-complete
    structure is an attractor             specification of the answer
    trained on forces and energies --     trained on all-pairs distance to
    local, transferable quantities        ONE native structure

The third row is the load-bearing one. Fitting a potential by regressing atom
coordinates onto a crystal structure would work per molecule and transfer to
nothing, and that is the shape of our objective
([[the-live-objective-carries-no-bond-and-no-clash-term]]).

## So H-address is a property of the supervision, not of the substrate

The diagnosis of 26 Nov was that option 2 failed on **address** rather than
ambiguity: a residue has a 1-D address, its sequence index, and a 3-D target.
That is exactly what a coordinate loss demands. *"Where do I belong in this
protein"* cannot be answered without an address. *"Which way do I move given my
neighbourhood and my residue type"* needs none, and is the same question in
every protein -- which is why a potential generalises.

**Supplying an address is the one thing physics never does.** Three arms have
now supplied one and the record reads accordingly:

  * a global fold-class label -- closed, and the fixed point came from the
    constant edge feature rather than the label
    ([[the-constant-edge-feature-and-not-the-fold-class-is-what-gave-the-map-a-fixed-point]]);
  * the native contact graph -- works, at 2.528 A, and excludes itself from
    every conclusion the thesis wants
    ([[the-port-is-given-the-contact-graph-and-never-the-sequence-so-it-solves-distance-geometry]]);
  * a morphogen gradient as a spatial body coordinate -- untested as an arm,
    and **demoted by this claim** from the answer to a mechanism that may help
    once the supervision is right
    ([[a-hanging-terminus-should-emit-a-morphogen-so-the-chain-grows-towards-it]]).

## The positive form, and it is a small change to a rule that already fits it

The rule emits a per-residue displacement. That is the shape of a score,
`grad log p`. The denoise arm already corrupts at a known `sigma`. The only
thing in the way is the regression target. Replace distance-to-native with the
score and four things move at once:

  1. **Supervision becomes local and transferable** -- the MLIP property, and
     the address requirement goes with it.
  2. **The rule *is* `grad E`**, so the statistical potential is the weights.
     [[destruction-and-regrowth-yields-a-local-statistical-potential]] has to
     fit a Potts model to a sampled ensemble to recover one; here it is the
     trained object.
  3. **The output is a distribution, not a point.** This answers that note's
     own strongest objection -- *"a statistical potential needs a distribution,
     and this rule is trained to produce a point... the better the arm gets at
     `rmsd_dmg`, the less of a distribution there is to take the log of."*
  4. It is **literally** the registered framing of
     [[a-local-rule-with-an-attractor-is-a-diffusion-model-without-a-schedule]]:
     a local score model whose trajectory is the global trajectory, decomposable
     per residue. That is the interpretability argument against a global
     cofolding diffusion model stated as a mechanism rather than an aspiration.

## ProteinEBM is the inspiration and not a dependency

Ulban, 30 Nov: *"It's proteinEBM inspired, we don't need to use it unless the
energy is helpful."* So the energy is **ours**, read off our own rule, and
ProteinEBM's role stays what [[proteinebm-should-be-reused-here]] already
settled: the scorer, for Boltzmann reweighting at a matched sigma. That note's
option (c) -- an auxiliary ProteinEBM energy gradient in the loss -- stays
refused, and this claim does not reopen it: training against another model's
landscape would make the rule a distillation of AF3-module diffusion weights
and would contaminate the B-factor correlation, which is the only external
anchor in the programme.

## The cost, registered before anything runs

`rmsd_dmg` against a single native stops being the training objective and
becomes a readout only. **Every comparator in the record is on that objective**
-- doing nothing 16.28 A, the geometric floor 10.05, the best growth arm 8.10,
the port 2.528 -- so an arm trained on a local energy starts a new baseline and
is not comparable to any of them. Writing that down now so the incomparability
is not discovered after a number appears.

**That paragraph overstates it and is corrected at the foot of this note.** RMSD
against native is the metric for cofolding whatever the loss is, so those
comparators stand; what disqualifies 2.528 A is the address it was given, not
the objective it was trained on.

## What would support this

  1. An arm with residue identity in the node features, `native_edges = false`,
     the regeneration task kept, and a local score target in place of
     distance-to-native. Report the regrowth **spread** as well as the mean,
     because the spread is the deliverable.
  2. Whether the trained rule's displacement field is a gradient -- test it for
     curl on a held-out structure. If it is not, the rule is not an energy and
     claim 2 above fails whatever the geometry does.
  3. Spearman of the regrowth spread against per-residue B-factors, which is
     the first `experimental` evidence available under this framing.

## What would refute it

A local-energy arm that trains stably and still produces coil -- helix 0.0000,
strand 0.0000, class `irregular` -- would say the address was never the binding
constraint and that the gap is capacity or perception.

## 30 Nov, same day: it is not an arm -- and it is not a second programme either

Ulban, on the spec above: *"it's not really an arm, it's the whole project
innit?"* Yes. The spec was written as a probe to queue behind the others, and a
probe is not what it is.

**Then, on the first version of this section: *"why are there families now? this
is one straightforward project -- a local per-residue rule trained to cofold
proteins."* Also right, and that version is retracted.** It sorted the record
into a "family one" under the coordinate loss and a "family two" under an
energy, and invented a schism out of a bookkeeping convenience. There is one
project, one thesis, and one metric. Two specific overstatements go with it:

  * **"The comparator table restarts at one entry" is withdrawn.** RMSD against
    native is how cofolding is judged, and that does not change when the
    training objective does. Doing nothing 16.28 A, the geometric floor 10.05,
    the best growth arm 8.10 all stay exactly where they are. An energy is the
    *loss*; RMSD remains the *readout*, with spread and curl **added** beside
    it, not substituted for it.
  * **"Maintenance on family one" is withdrawn.** Persistence, the second seed,
    the four blinded re-readouts and the `need` re-measure are outstanding work
    on this project, not upkeep on an abandoned branch of it. What is true is
    narrower and was already true: they defend numbers already quoted rather
    than testing the thesis, so they rank below the build.

**The one distinction that does real work is admissibility, and it is not about
the loss at all.** A run counts as evidence for the thesis if the rule was not
handed the answer. That test is the thesis's own exclusion clause, it predates
this note, and it is what disqualifies 2.528 A -- the contact graph, built from
native coordinates, is a near-complete specification of the geometry
([[the-port-is-given-the-contact-graph-and-never-the-sequence-so-it-solves-distance-geometry]]).
Changing the loss neither rescues that number nor invalidates the others.

**What the loss change actually is: the first implementation of the thing the
project has always claimed to be.** *A local per-residue rule* means a residue
moves on what it can see -- its neighbourhood and its own type. Regressing all
its pairwise distances onto one native structure was never that; it was a proxy
that works per target and transfers to nothing, and the address requirement was
the proxy's artefact rather than the rule's
([[the-live-objective-carries-no-bond-and-no-clash-term]]). So this is not a
new direction. It is the project stopping training on a proxy.

What that takes: residue identity in the node features, `native_edges = false`,
the regeneration task kept, a score target at a known sigma, and two readouts
the harness does not compute -- the regrowth **spread**, and the **curl** of the
displacement field. Curl is the gate. If the learned field is not a gradient the
rule is not an energy, whatever RMSD says.



## supports

- [[a-local-per-residue-rule-can-build-a-protein-backbone]]
