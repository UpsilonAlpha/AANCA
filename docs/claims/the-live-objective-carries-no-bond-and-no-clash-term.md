---
type: observation
status: supported
evidence: ours
sources: [train_denoise.py, train_conditioned.py, growth.py, egnca.py]
---

# The objective every denoise and conditioned arm trains on is two distance weights and nothing else, so bond length and clash are unconstrained readouts rather than failures

Read off the code on 30 Nov. The whole of it:

    total = pairwise_weight * anchor + pairwise_window_weight * window

`scripts/train_denoise.py:362`, and `train_conditioned.py` delegates to it
unchanged. Both weights default to 1.0 and there is no third term. The
trainer's own banner says so outright -- "fape, twist, **bond**, **clash** and
identity are not reported -- they are not" produced -- and `EGNCATerms` lists
every frame-shaped quantity `GrowthTerms` carries as *absent rather than zero*.

## The bond term exists in the project and is not wired into this arm

`growth.py:1257` defines `peptide_bond_restraint` and `bond_weight` is a real
setting -- at `growth.py:1814`, applied at `2218` and summed at `2314`. It
reaches the **growth** objective only. `pairwise_distance_restraint`'s own
docstring draws the line: it is "CA atoms only, so this measures the fold
rather than the backbone's internal geometry, which `peptide_bond_restraint`
already has a term for."

So the term is written, tested and used elsewhere, and the arms in use do not
call it.

## What that predicts, and what was measured

An all-pairs distance restraint gives each residue `R - 1` constraints, of
which exactly **two** are peptide bonds. At a 128-residue crop the bonded pair
carries under 2 % of a residue's gradient. Measured across the three arms,
against natural values:

    axis               MVP      cond     nolabel   natural
    bond outliers      1.0000   0.9951   1.0000    0.0087
    CA-CA mean         11.565   10.799   10.286    3.8027
    clash rate         0.0111   0.0183   0.0117    0.0001

**Bond outliers at 1.0000 is the predicted behaviour of this objective, not
evidence that the rule cannot hold a bond.** Gala's authors defend the
all-pairs loss precisely because the nodes "are not aware of their global
location", and nothing in it asks for a fixed local distance.

## RETRACTION of a reading taken on the same day

[[the-control-settles-twelve-of-fifteen-with-the-label-never-reaching-the-rule]]
read the clash column as "the one axis the label moved, and it moved it the
wrong way". That reading assumed clash was a quantity the objective held. It is
not held at all, so a difference between arms on it is drift in a free
coordinate and carries no direction. The geometry rows above are readouts of an
unconstrained quantity in every arm, and no cross-arm comparison on them is
licensed.

## What it does NOT license

It does not license adding a bond term. The port reaches **2.528 A** on CA
geometry with this same objective and no bond or clash term at all
([[the-port-is-given-the-contact-graph-and-never-the-sequence-so-it-solves-distance-geometry]]),
so good local geometry is reachable without a geometric restraint when the rest
of the setup is right. Ulban, 30 Nov: a bonded term "is a hack for AANCAs that
aren't learning". Recorded here so the proposal is not made a third time.

## supports

- [[the-address-requirement-is-made-by-the-coordinate-loss-and-a-local-energy-removes-it]]
