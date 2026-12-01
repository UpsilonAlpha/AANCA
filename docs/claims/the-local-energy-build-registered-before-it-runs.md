---
type: claim
status: open
sources: [seqcond.py, sigma_breakdown.py, mvp_narrow]
---

# The local energy model, registered before the first line lands: what it is, the three gates in order, and the two things it is known in advance not to fix

Ulban, 1 Dec: *"work autonomously together with the RFD4 proteina agent on a
per-residue energy model."* Written before the build returns, because the
failure mode the other session paid three weeks for is a project with no list.

## The object

`E(x) = sum_i e_i`, each `e_i` a function of residue `i`'s **bounded
neighbourhood only** -- the perception the rule already has, k=24 and a 10 A
cutoff -- in **coordinate space**, with the per-residue displacement being
`-grad_x E` by autograd rather than emitted. Widths stay at 16/32, near 6K
parameters, because Ulban fixed them. Trained by denoising score matching at
sigma in [0.5, 2.0].

**What the change buys, and it is exactly one thing: conservativity.** The
present rule emits a displacement from `phi_x`, so its field need not be the
gradient of anything and a "fixed point" of it could be a limit cycle with no
energy behind it. Differentiating a scalar makes the field conservative **by
construction**, which retires the curl test this record has registered three
times -- there is no longer anything to check.

**The narrow band is the other half** and it comes from measurement, not taste:
a timestep-free rule over a 60-fold band settles on a contraction that damages
a near-native start
([[the-rule-damages-a-near-native-start-so-the-native-is-not-an-attractor-and-the-sigma-band-is-why]]).

## The division of labour with the other project

Settled by their answers, not by negotiation: their `e_i` is global-support and
latent-only and **cannot** be converted into this, because the conversion is
the change of variables their VAE denies
([[the-locally-supported-coordinate-space-energy-is-unbuilt-by-either-project-and-the-architecture-is-not-the-contribution]]).
They own latent-space attribution, representation semantics and chemistry
breadth; this side owns coordinate-space bounded support. The joint measurement
remains their Hessian-ordering offer and **nothing here is sequenced behind
it**, because their own gate premise has failed and their project may end.

## The three gates, in order, and the first is necessary for the rest

  1. **`rule < start` in the smallest sigma bin** of
     `scripts/sigma_breakdown.py`. The model must **improve** a near-native
     structure rather than damage it. No arm in this project has ever been
     asked for this, and all three of Ulban's outcomes are downstream of it: a
     tolerance number needs the native to be an attractor, and so does any
     ensemble a coupling could be fitted to.
  2. **Bond outlier fraction below 0.5** somewhere in the band, against
     3.80 +/- 0.10 A. The **mean** is explicitly not the gate -- it is already
     near-native at small sigma by cancellation while the constraint has never
     moved from 0.97-0.99.
  3. Only then a per-residue tolerance, against a **matched-topology
     different-sequence pair** rather than a diverse set, since GNM must score
     such a pair identically by construction and a diverse set can be won for
     reasons unrelated to sequence awareness
     ([[the-incumbent-for-both-top-outcomes-is-an-elastic-network-model-and-the-record-never-names-it]]).

**Failing gate 1 stops the build.** It would refute the narrow-band diagnosis
and send the question back to the objective, and the deliverable would be the
characterisation plus the negative results.

## Two things this is known in advance NOT to fix, recorded so neither is later reported as a surprise

**1. Chirality.** An `E` built from distances is invariant under the full
orthogonal group, reflections included, so the landscape is mirror-symmetric
and a right-handed helix stays unreachable. The energy form fixes
conservativity and does **nothing** for handedness
([[the-rule-cannot-prefer-a-hand-but-that-is-not-why-there-is-no-secondary-structure]]).
Whether a signed local pseudo-torsion of the rule's own current state is an
admissible chiral input, or a feature engineered to produce the observable
being measured, is an open question put to Ulban and to the other session and
is **not** being decided inside the build.

**2. Novelty of the architecture.** A bounded-support differentiable energy
over geometry is a machine-learned interatomic potential with a cutoff, and
ANI, NequIP and MACE are precisely that, with DOPE and DFIRE on the
knowledge-based side. **The architecture is not the contribution and should not
be claimed as one.** If anything survives it is the readout and the tolerance
number, both conditional on gate 1.

## What would refute this claim

Gate 1 passing while gates 2 and 3 fail would say conservativity was enough for
an attractor and not enough for geometry, which would localise the remaining
problem in the perception rather than the objective. Gate 1 failing under a
conservative field in a narrow band would say the objective was never the
issue, and the architecture is.

## AMENDED within the hour: the gate was too weak, and the chirality decision is reversed

Three corrections from the RFD4-Proteina session, all accepted, and the second
reverses a decision recorded above.

### Gate 1 was necessary and weak

Registered as `rule < start` in the smallest sigma bin. **That can be passed by
accident.** This rule is already measured to be a contraction toward a
protein-sized shell, and a mild uniform contraction improves a near-native
start without having learned anything. The gate is now

    rule < oracle_scale   in the smallest sigma bin

-- it must beat the **best radial rescaling**, which `sigma_breakdown.py`
already prints as `rule-oracle`. Negative is a pass. The old form stays
readable as a sanity floor, not as the gate.

### Chirality: a misspecification, not a limitation to document

Recorded above as a known limitation to write down and not fix, and the build
was explicitly told not to add a chiral feature. **Both reversed, and the
argument is about the symmetry group rather than about taste.**

`E` built from distances satisfies `E(x) = E(Mx)`, so the mirror of every
minimum is a minimum. But **O(3) is the wrong group for a chiral molecule.**
Amino acids are L-chiral and the right-handed helix preference follows from
that plus sterics, so a feature set that cannot represent handedness is **not
neutral -- it asserts a symmetry the physics does not have.** The correct
invariance is SO(3). Restoring it is fixing a misspecification.

The admissible local chiral scalar is the **scalar triple product**
`(x_j - x_i) . [(x_k - x_i) x (x_l - x_i)]`, the signed tetrahedron volume:
four coordinates, bounded support, and it flips sign under reflection.

**And the criterion that separates this from a smuggled answer, which is the
general form of the engineered-feature objection Ulban raised about the
Ramachandran basins**: does the feature **determine** the observable, or merely
**permit** it? A signed triple product permits either handedness and leaves the
model to learn which is favoured from the data. A P-SEA-derived or
helix-content feature would determine it. The first is a corrected symmetry
group; the second is cheating.

It goes in behind a config key, **default off**, so O(3) against SO(3) is a
one-key ablation. That pair is a measurement, not a setting -- and a model
**given** the capacity to break the mirror that still produces no helix would
be a strictly more informative negative than
[[the-rule-cannot-prefer-a-hand-but-that-is-not-why-there-is-no-secondary-structure]].

### The fourth failure condition: contact count, not GNM, is the first baseline

For the tolerance deliverable. GNM is pure contact topology, so **contact count
is what any learned flexibility measure reproduces first**, and such a measure
correlates with coordination number for free. **If the tolerance number is
approximately a function of neighbour count, the sequence-awareness claim is
unsupported however well it correlates with B-factors.**

So the baseline ladder is **contact count, then GNM, then ours**, and the
cheapest rung comes first. This is a fourth *failure condition* and not a
fourth deliverable, which is the distinction this note already warned is the
dangerous one to blur.

### And the other half of the split may cease to exist

Their sparsity run is the last attempt on their gate premise; if it stops, the
latent-space half of the division of labour goes with it, and the Hessian
comparison with it. **Nothing here is built on their being there.**


## supports

- [[the-address-requirement-is-made-by-the-coordinate-loss-and-a-local-energy-removes-it]]
