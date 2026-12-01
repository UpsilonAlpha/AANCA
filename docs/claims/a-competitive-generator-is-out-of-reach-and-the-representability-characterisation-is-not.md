---
type: claim
status: open
sources: [generation_metrics.py, casp13_v5_native_bench.log, seqgen, nullinput]
---

# Three independent readings put a designable generator out of this project's reach, and the same three make the characterisation of what a local rule can represent the deliverable that is in reach

Asked by Ulban, 1 Dec: *"consider the approach and overall objective and
reevaluate what's feasible."* Everything below is from this record, and the
numbers are this project's own.

## What is actually in hand

    track                      state                               against
    -------------------------  ----------------------------------  -------------
    inverse folding            38.0 % held-out, converged          ~9 % background;
                                                                   ProteinMPNN ~50 %
    side-chain packing         chi1 MAE 31.61, acc 42.6 %          DiffPack 15.35 /
                                                                   69.5 %; SCWRL
                                                                   27.64 / 56.2 %
    regeneration, native graph 2.528 A                              excluded by the
                                                                   thesis's own clause
    generation, seq-conditioned 6.63 A and still falling            oracle_scale 10.303
    generation, secondary structure  helix 0.0000, strand 0.0000    natural 0.254 / 0.219

## Three reasons the headline objective is not reachable here

**1. Secondary structure is at exactly zero, which is a category gap and not a
distance gap.** Fourteen samples across both arms, P-SEA helix 0.0000 and
strand 0.0000, every structure `irregular`
([[supplying-the-sequence-moves-the-bond-length-and-the-clash-rate-but-not-the-bond-distribution]]).
The field gates a generator on designability -- ProteinMPNN + ESMFold
self-consistency -- and that quantity is not merely bad on coil, it is
undefined. Closing 6.63 A to 2 A would not change this; nothing in the RMSD
axis reaches it.

**2. The benchmarked track loses to a 2009 method.** On 79 CASP13 targets the
packer is last on every audited column and behind SCWRL and FASPR. The
project's own verdict stands: a method that cannot beat a rotamer-library
packer is not yet a packer. So the half of cofolding that was described as "in
hand" is in hand as *identity*, not as geometry.

**3. The parameter gap is three to four orders of magnitude.** 5,920 against
RFdiffusion ~59.8 M, Genie 2 15.7 M, FrameDiff 17.4 M. No published backbone
generator operates near 10^3.5 parameters, and this project's own attempt
produces no secondary structure.

## What is NOT the blocker, recorded so effort is not spent there

**Receptive field is not the problem, and "one hop is too local" is wrong.** An
NCA's step count *is* depth: 25 rollout steps at one hop reach about 25
residues along the chain, which is ample for an `i, i+4` helix or a local
strand pairing. The rule's reach is not what is missing.

**The objective is a real blocker and it is fixable.** We have direct evidence:
the loss falls while 96 % of virtual bonds stay outside 3.80 +/- 0.10 A.
`pairwise_distance_restraint` is indifferent to bond length, bond angle,
chirality and torsion ([[the-live-objective-carries-no-bond-and-no-clash-term]]),
so nothing in the training signal rewards being a protein. That is what the
local-energy reframing addresses
([[the-address-requirement-is-made-by-the-coordinate-loss-and-a-local-energy-removes-it]]).

## The tension that is a decision rather than a fact, and it is Ulban's

Reason 3 is **a choice this project makes, not a constraint it is under.**
`hidden_dim = 16` and `message_dim = 32` are Gala's widths, kept to replicate.
Raising them to a few hundred thousand parameters is one config change.

But the payoff is that one small shared function can be ablated channel by
channel and read ([[a-local-per-residue-rule-can-build-a-protein-backbone]]),
and that payoff is a decreasing function of width. **Generative competence and
interpretability are in direct tension through the parameter count**, and the
project has never stated which it will spend. It cannot have the published
widths and a designable backbone, and choosing is not a measurement.

## What is in reach, and it is not a consolation prize

  1. **The representability characterisation**, which exists as of today: a
     paired ablation, one variable, with a weight-free floor, showing that a
     local rule's generative failure was partly a failure to *represent* the
     peptide bond rather than to learn it. No published work states this,
     because no published generator omits the sequence.
  2. **Fixed-point and basin behaviour.** The project's own plan records that
     nothing in the packing literature reports convergence, stability past the
     training horizon, or a basin of attraction. That is novel at any absolute
     accuracy, and it is the one axis where being a local rule is the
     advantage rather than the handicap.
  3. **Regeneration given surviving context**, which is well-posed because the
     context supplies the rigidity a growing terminus lacks
     ([[placing-a-node-from-local-distances-needs-a-globally-rigid-neighbourhood]]).
  4. **The curl test**: whether the learned displacement field is a gradient,
     i.e. whether the rule *is* a local energy. Cheap, and it is the
     interpretability claim as a measurement rather than an aspiration.

So the honest deliverable is **a characterisation of what a local per-residue
rule can and cannot represent about protein geometry, with fixed-point
behaviour as the novel axis and the energy reading as the payoff.** That is
thesis-sized. Parity with a cofolding diffusion model is not, and asserting it
would be refuted by the first designability column.

## What would move this verdict, and all three are days away

  1. **Any** nonzero helix or strand fraction from `seqgen` at 20,000 updates.
     Zero to nonzero is the binary gate, and seeds 0 and 1 are running.
  2. The bond outlier fraction falling below ~0.5, which would mean the
     constraint was learned rather than the mean matched by cancellation.
  3. The curl test returning a gradient field.

If 1 holds, reason 1 above weakens and the question becomes how far width has
to rise. If it does not, the characterisation is the result.

## DECIDED 1 Dec: keep the widths

Ulban, asked which of the two the project spends: *"keep the widths."*

So `hidden_dim = 16` and `message_dim = 32` stay, the parameter count stays
near 5,920, and **reason 3 above is now a standing condition rather than an open
question.** The consequences follow without further argument:

  * Parity with a cofolding diffusion model is **off the table**, not deferred.
    A designability column is not a goal of this project and should not appear
    in its claims.
  * The deliverable is the characterisation in "What is in reach" above, and
    the project's success criteria have to be restated in those terms rather
    than in RMSD against a generator's.
  * A later width rise is a different project, and reviving it would void
    every ablation taken at these widths, because ablatability at width 16 is
    the thing being bought.

What this does **not** settle is whether the characterisation is itself
interesting, which is the next question and is answered in
[[the-architecture-turns-protein-structure-questions-into-ablations-with-controls]].


## supports

- [[a-local-per-residue-rule-can-build-a-protein-backbone]]
