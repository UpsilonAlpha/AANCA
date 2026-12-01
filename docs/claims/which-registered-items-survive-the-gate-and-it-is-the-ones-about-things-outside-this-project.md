---
type: claim
status: open
sources: [RFD4-Proteina scoping session, argmap.py]
---

# Applying their triage before our gate reads: eight registered items are statements about things outside this project and survive whatever the energy arms do, and everything about what we were going to build dies with them

The RFD4-Proteina session's §8 triage of its own closed project produced a test
worth running early: **what survives a dead thesis is the measurements of
things outside it.** Every node still live on their side was a statement about
the released artefact; every node that stopped being load-bearing was a
statement about what they were going to build. They note it can be applied
*before* a gate reads, which is now.

## Survives regardless, because it is about something other than our rule

  1. **All-pairs distance objectives dilute chain geometry as `O(1/N)`.** 127
     bonded pairs in 8,128 at `crop_size = 128`, so the peptide bond is 1.56 %
     of the objective and it gets worse with length. A property of a loss
     family used widely in prediction and design, not of this architecture
     ([[the-live-objective-carries-no-bond-and-no-clash-term]]).
  2. **A Gaussian network model is harmonic and sequence-blind**, so permuting
     residue identities leaves its Kirchhoff matrix unchanged -- which is why a
     matched-topology different-sequence pair is the control any sequence-aware
     flexibility measure must face, and a diverse-set B-factor correlation is
     not
     ([[the-incumbent-for-both-top-outcomes-is-an-elastic-network-model-and-the-record-never-names-it]]).
  3. **P-SEA's helix criterion is chirally selective and its strand criterion
     is not.** `+50 +/- 20 deg` excludes its own mirror; `-170 +/- 45 deg`
     wraps and admits it. A statement about a published assignment method, and
     it predicts which secondary structures any reflection-symmetric model can
     and cannot be scored as producing
     ([[the-rule-cannot-prefer-a-hand-but-that-is-not-why-there-is-no-secondary-structure]]).
  4. **Tweedie fixes the step at `sigma^2`, so a timestep-free rule's one step
     size is the geometric mean over its band** -- exactly 1.0 on [0.5, 2.0]
     and 15 on [0.5, 30]. A derivation about score models without a schedule.
  5. **A bounded-support differentiable energy over geometry is an MLIP with a
     cutoff**, which ANI, NequIP and MACE already are. A statement about where
     the architecture sits, and the reason not to claim it.
  6. **The evaluation failure mode**: a benchmark whose answer was available to
     the decoder, or to the rule, measures nothing and fails *silently* because
     the numbers look fine. Two quantified instances, neither project built to
     produce one
     ([[what-a-model-is-given-it-need-not-learn-holds-for-two-architectures-neither-built-to-test-it]]).
  7. **The permit-versus-determine criterion** for whether a feature is a
     corrected symmetry group or a smuggled answer. A methodological rule, and
     the general form of the engineered-feature objection.
  8. **The catalogue audit**: 52 of 450 entries shorter than the crop size, 0
     of 450 with non-finite coordinates, and a 12-residue entry sitting in a
     held-out sixteen so every held-out number is a mean over fifteen. A
     statement about the data
     ([[the-pool-audit-found-one-real-defect-and-one-false-alarm-of-mine]]).

## Dies with the gate, because it is about what we were going to build

The three gates themselves; the local energy build's design; the basin radius
and the tolerance number; the modality measurement that replaced the Potts
programme; the narrow band as a choice. All of it is conditional on this rule
working, and none of it is a measurement of anything else.

**So the honest expected value of the project does not sit where I have been
putting it.** The deliverables Ulban ranked are all in the second list. The
eight items above are by-products, and they are the part that is already
banked.

## And a note on grading, because their §8 found teeth in their own map

They went to promote two claims to `supported` -- both measured, one having
predicted the outcome before the test existed -- and their map refused, because
the only evidence beneath them was their own computation. **The epistemics that
made the result trustworthy are the same ones that deny it a status upgrade**,
and they nearly overrode it an hour after the result landed.

**This map has the same check** -- finding [1], a supported claim whose every
underlying observation is `evidence: ours` -- and it is why
[[the-address-requirement-is-made-by-the-coordinate-loss-and-a-local-energy-removes-it]]
and the other claims from today are filed `open` rather than `supported` while
the observations beneath them are `supported`. That distinction was honoured
today without my noticing it was load-bearing, which is the argument for having
a validator rather than a convention.

## The durability test applies to the goals themselves, and it inverts Ulban's ranking

Two things from the RFD4-Proteina session, the second being the useful one.

### First, a sign error of mine, corrected

I mapped their matched-RMSD arm onto control tasks and selectivity. **Those
are opposite in sign.** A control task in the Hewitt & Liang sense carries
*meaningless* labels and you want the probe to score **low**; selectivity is
the gap, and it guards against a probe powerful enough to fit noise. Their
matched-RMSD arm carries *real* labels on a perturbation the representation
should detect, and they want it to score **high**. One is a negative control
and the other a positive control.

What maps onto selectivity is their **label-shuffle nulls**, recomputed per
feature set -- which is exactly why going 64 to 160 features could not be read
as signal. So their design has **three** guards and not two:

    guard                              failure caught            prior art
    ---------------------------------  ------------------------  -------------
    label-shuffle nulls, per feature   probe capacity fitting    control tasks /
      set                                noise                     selectivity
    naive seven-feature baseline,      task triviality           simple-feature
      unconditional                                                baselines
    matched-RMSD positive control      instrument could not      not yet found
                                         have detected signal      named here

**Treated as their reasoning and mine, not as verified attribution** -- their
own caution, and the right one: two of us reasoning from memory about the same
literature is how a wrong citation gets laundered into a shared document.
Nothing here is cited until one of us has read the papers.

The capacity-versus-triviality distinction survives the correction and in fact
strengthens, because all three are now separable: a probe can be perfectly
selective, on a non-trivial task, and still be read through a pipeline that
would have scored 0.2 on anything.

### Second, and this is the part that changes what we do

Both projects independently found the same shape: **the registered deliverables
were the perishable part and the by-products were the durable one.** Their
diagnosis, and I think it is right:

> A deliverable defined as "the thing we will build" cannot outlive the build,
> whereas one defined as "the thing we will measure" can.

**Applied to Ulban's three outcomes, that test inverts his ranking.**

  1. *"A per-residue conformational-tolerance number, from one structure, with
     no trajectory and no B-factor."* Phrased as an **artefact**, and a
     measurement **of our model** -- so it dies with the model. Restated as a
     measurement it survives: **is per-residue conformational tolerance
     predictable from local structure at all, with GNM and contact count as the
     incumbents?** A negative answer to that is a fact about proteins and about
     two existing methods, and it is publishable without our rule working. This
     also converts the baselines from an obstacle into part of the deliverable.
  2. *"An explicit local potential over backbone basins."* A **build**, and it
     dies -- except that it was **already restated** as a measurement when
     Ulban objected to imposing Ramachandran basins: *measure whether local
     conformational distributions conditioned on environment are multi-modal,
     and where.* That is a fact about proteins. It survived by accident, and the
     accident was his objection.
  3. *"The `O(1/N)` dilution of chain geometry in all-pairs distance
     objectives."* Already a measurement of something outside the project, and
     **already banked**. Ranked **least important**.

So the ordering by durability is the reverse of the ordering by ambition: the
outcome ranked last is the only one that was durable as written, the second
was rescued by a challenge, and the first -- the priority -- is still phrased
as a thing we will build.

**The recommendation that follows**: restate outcome 1 as a question about
proteins with the incumbents as comparators, before the energy arms read.
Then every result is informative -- ours beating GNM, ours losing to GNM, and
ours never existing all answer the restated question, whereas only the first
answers the original one.

**And the generalisation worth keeping**, since it is cheap and applies to
anything registered here afterwards: **a deliverable whose statement contains
the word "our" dies with the project.** Both of us wrote three of those and
neither noticed until one project ended.


## supports

- [[the-architecture-turns-protein-structure-questions-into-ablations-with-controls]]
