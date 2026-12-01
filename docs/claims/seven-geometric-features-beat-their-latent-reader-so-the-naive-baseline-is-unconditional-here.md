---
type: observation
status: supported
evidence: ours
sources: [RFD4-Proteina scoping session, sigma_breakdown.py, crop.py]
---

# A seven-feature clash-and-bond-deviation baseline beat their 32-dim latent reader, which is the failure condition they had sent me firing on them -- so three protocol changes here, registered before anything is measured

The RFD4-Proteina session's gate failed and its project has ended. It
volunteered the numbers as it said it would, and three of them change this
project's protocol.

## Their result, and the decisive number is not the threshold miss

    sparsity-sensitive reader, 160 features    fold arm rho 0.221 (stop 0.70)
    matched-RMSD local-damage control                   0.988
    SEVEN-feature CA-CA clash + virtual-bond
      deviation baseline                 median 0.206, pooled 0.284
    the latent reader, same statistics   median 0.221, pooled 0.246

**The naive baseline loses on one statistic and wins on the other.** Whatever
ordering their 32-dim latent recovers is recoverable from clashes and
bond-length deviations alone, so the representation added nothing over strain
detection. Their nulls did not inflate with feature count, so the small gain
was real signal rather than capacity, and it closed 4 % of the distance to the
gate.

**This is the fourth failure condition they sent me, firing on them.** They had
written that my tolerance number must beat a plain contact-count baseline,
because contact topology is what a learned flexibility measure reproduces
first. The same structure ended their project: an expensive representation
that did not beat seven geometric features. Their words, and this is the
transferable part: *"Compute your naive baseline unconditionally, not only when
you pass."*

## Change 1: a naive baseline on every readout, pass or fail

Already true for the sigma gate -- `start`, `centroid` and `oracle_scale` are
weight-free, printed every time, and the gate was tightened to beat
`oracle_scale`. **Not yet true for anything else**, so, registered:

  * **the per-residue energy** must be checked against a clash-plus-bond-
    deviation predictor of the same ordering. If `e_i`'s ordering is
    recoverable from strain alone the energy adds nothing, which is their
    result transplanted directly.
  * **the tolerance number** must beat **contact count** before GNM is run at
    all, since GNM is pure contact topology
    ([[the-incumbent-for-both-top-outcomes-is-an-elastic-network-model-and-the-record-never-names-it]]).

## Change 2: the termini confound, which would have inflated outcome 1 silently

On their fold arm a per-channel maximum landed within two residues of a chain
end **16.63 %** of the time against a **3.17 %** chance level -- 5.25x
enrichment -- while the control sat at 1.45x with its argmax at the chain
midpoint. Their generalisation: *"an order statistic over a chain will find the
chain's ends unless you check that it hasn't."*

**This project has the same exposure and worse.** `k = 24` perception is
**truncated** at chain ends, and `crop.contact_sets` forces bonded neighbours
in precisely because *"a residue whose bonded neighbour was cropped away has
incomplete perception"*. So every per-residue quantity here -- energy,
tolerance, basin radius -- carries a systematic artefact at termini.

**And the confound is nastier than theirs, because the artefact and the signal
coincide.** Termini genuinely are flexible and genuinely have high B-factors.
So a method that has learned nothing except *"perception is truncated here"*
will still correlate with B-factors. Registered consequence: **the B-factor
correlation must be reported with termini excluded, or stratified by distance
from the chain end, and never as a single pooled number.** Without that,
outcome 1 could pass on an artefact that looks exactly like the result.

## Change 3: the test design is the reusable thing, not the energy

Adopted here: a **matched-RMSD positive control** plus an **unconditional naive
baseline**. Together they separate *the channel is empty* from *the reader is
broken* from *the task is trivial*. Without the control they would have had one
small number and no way to read it; without the baseline, a wrong reason to
continue.

## And one architectural statement of theirs that explains something here

*"An autoencoder whose decoder is conditioned on global structure yields latents
that cannot rank global structure. Whatever a decoder receives for free is what
its latent need not keep."* Measured on their side as 243x attenuation and then
as 0.22 on decoy ranking.

**That is the same principle that excludes this project's own best number.** The
port reads 2.528 A because it is handed the native contact graph, and what the
rule receives for free is what it need not learn
([[the-port-is-given-the-contact-graph-and-never-the-sequence-so-it-solves-distance-geometry]]).
Two independent projects, two architectures, one statement. It does not touch
the local energy build, which works in coordinate space from raw geometry and
is handed nothing -- now a measured point in favour of that choice rather than
a preference.

## supports

- [[the-local-energy-build-registered-before-it-runs]]
