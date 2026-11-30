---
type: observation
status: supported
evidence: ours
sources: [egnca.py, train_egnca.py, egnca.toml, 33419979]
checked: [33419979]
---

# The 2.528 A port receives the native contact graph and never the sequence, so what it does is distance geometry over 400 targets rather than folding

Read off the code on 30 Nov, after
[[the-port-must-reproduce-the-published-result-on-point-clouds-before-it-is-run-on-proteins]]
recorded leg 2 as passed. **The port's result stands; what it is a result
*about* is not what that note says.** Three readings, each one line of code.

## What reaches the rule

    EGNCARule.initial_hidden        all ones -- "as published (node
                                    features all 1)", every node identical
                                    until geometry distinguishes it
    edge_attr in train_egnca.py     absent; grep returns nothing, and the
                                    rule's own docstring says the protein
                                    port passes none either
    native_edges = True             egnca_neighbours(native_coords, ...),
                                    a kNN/cutoff graph on the NATIVE
                                    coordinates, computed once and held
                                    for the whole rollout

So the only protein-specific input the rule receives is the native contact
graph. No residue type, no amino acid, nothing that names which protein this
is.

## The contact graph is not a proxy for the sequence; it is a proxy for the answer

**It under-determines the chemistry.** The graph is built from coordinates, not
from the sequence. Swapping Gly for Trp at a position barely moves a CA contact
map, and no channel anywhere carries the residue identity, so the rule cannot
recover which amino acid sits where and is never asked to.

**It over-determines the geometry.**
[[placing-a-node-from-local-distances-needs-a-globally-rigid-neighbourhood]] is
already discharged analytically for this edge set: four already-placed
non-coplanar anchors fix an atom exactly, every window residue is constrained
against ~116 intact residues of a 128-residue crop, and the only residual
ambiguity is the global reflection, which chirality and the held context fix.
The grounded graph is therefore generically globally rigid **by construction,
for every crop**.

A near-complete specification of the coordinates, with the chemistry withheld,
is a distance-geometry problem. The rule needs no chemistry because it never
folds anything.

## This is the exclusion the thesis already wrote down

[[a-local-per-residue-rule-can-build-a-protein-backbone]] states it as a
consequence the record was not honouring:

> A ceiling that supplies interactions destroys the payoff, not just the claim.
> `--native-edges` hands the rule the target contact graph. The target contact
> graph is precisely the structural-interaction information an ablation or an
> autoencoder is meant to discover. An arm that reads it can never report
> anything about interactions, because they were an input.

**The project's best number is on an arm that clause excludes.** That is not a
retraction of the 2.528 A -- the measurement is sound and the task is a real
one ([[the-task-is-to-realise-coordinates-for-a-given-contact-graph]]) -- it is
a correction to what may be concluded from it. Nothing about interactions,
nothing about folding, and nothing about the interpretability payoff.

## And it is not the published setup either, in the opposite direction

    configs/egnca.toml        structures = 400
    train_egnca.py:638        index = rng.choice(train_indices)
    Gala's trainer            FixedTargetGAE -- one rule per target

Growing NCA trains one rule per image and
[[an-equivariant-graph-nca-morphs-random-coordinates-into-a-target-point-cloud]]
is one rule per point cloud. The port is **one rule over 384 training
structures, a different one sampled every update.** So leg 2 as run is neither
the published fixed-target task nor folding: it is harder than the first along
one axis and easier than the second along another, and leg 1 was waived on the
grounds that leg 2 had reproduced the published result.

Ulban, 30 Nov, settling which of those the thesis wants: **several fixed targets
that regrow, under one rule** -- so the many-target axis is correct and
deliberate, and the missing input is the sequence.

## supports

- [[the-address-requirement-is-made-by-the-coordinate-loss-and-a-local-energy-removes-it]]
