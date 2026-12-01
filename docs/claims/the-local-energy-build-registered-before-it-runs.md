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


## BUILT 1 Dec, with three corrections to this note, and the gate reading is void

`69e9d0b`: `src/aanca/localenergy.py`, `scripts/train_energy.py`,
`configs/energy.toml`, 29 tests, full suite green including the protected-file
pin. **6,432 parameters**, 6,496 with the chiral channels.

**Conservativity is now two numbers rather than an assertion.** The full
`(3R, 3R)` Jacobian of the displacement field on a fixed graph has asymmetry
below **1e-9** of scale for the energy rule and above **1e-3** for
`SeqCondEGNCARule`'s emitted field, same structure and same graph. And the
bounded-support claim is a bit-exact float64 test: a **50 A** kick to every
residue outside `N(i)` leaves `e_i` unchanged under `torch.equal`, with a
companion assertion that a 0.5 A kick *inside* `N(i)` does move it, so a rule
ignoring its coordinates cannot pass.

### Correction 1: "retires the curl test" was too strong

This note says differentiating a scalar makes the field conservative **by
construction** and that there is nothing left to check. **That is true only of
the coordinate field at fixed `h`.** `E` is a scalar function of `x` holding the
previous step's `h`, so within a step the coordinate field cannot circulate --
the specific failure mode that was registered. But the composite `(x, h)`
system is **not** a gradient flow, because `phi_h` plus PairNorm is an
independent state update. **A limit cycle through the `h`-`x` coupling is not
excluded by this change** and remains separately measurable. The curl test is
narrowed, not retired.

### Correction 2: the narrow band has a second derivation, independent of the measurement that chose it

The band was chosen because a timestep-free rule over [0.5, 30] settles on a
contraction. It turns out to be derivable as well. Tweedie makes `sigma^2` the
step size that turns an exact score into an exact denoiser; this rule takes no
timestep, so **one** step size must serve the whole band, and the
sigma-independent choice is the geometric mean of `sigma^2` over the
log-uniform draw. On [0.5, 2.0] that is `0.5 * 2.0 = 1.0` **exactly**, so a
unit step is correct by derivation rather than by convenience. On [0.5, 30] it
would be 15. The band earns its own second reason.

`lambda(sigma) = sigma^2` for the same family of reasons: the target's
magnitude is `O(1/sigma)`, so unweighted the bottom of the band contributes
`sigma^-2` as much as the top -- 16x across [0.5, 2.0] -- and the run would
measure the smallest sigma with the rest as noise. Weighted it collapses to
`||sigma*s + eps||^2`, which is O(1) at every sigma and **exactly 1.0 at
initialisation**.

### Correction 3: the two rules are no longer weight-compatible

`phi_x` is **deleted**, not left unused: with the energy head nothing reads it,
and 1,088 parameters that never receive a gradient would otherwise sit in every
`state_dict`, every strict probe load and every count quoted against the
published "~5K". Consequence to state plainly: **a displacement checkpoint
cannot be loaded into the energy rule or the reverse**, so the two arms are
compared through measurements and never through a warm start.

### The chirality implementation, and why the quadruple is not free

The normalised scalar triple product `u_j . (u_{i-1} x u_{i+1})`, with `k =
i-1` and `l = i+1` because **those are the only indices
`select_neighbours` forces into `N(i)`** -- peptide-linked sequence neighbours,
sorted first. `i+2` is not forced, so a feature reading it would silently widen
`e_i`'s support past the neighbourhood and break the bounded-support claim that
the design rests on. Normalised because a raw triple product is a volume and
`configs/egnca.toml` records what an unnormalised magnitude does inside
`phi_m`. **Two** channels rather than one, so a terminus or an in-crop chain
break -- which has no local chain plane -- is distinguishable from a genuinely
planar neighbourhood instead of both reading 0.0. Default off, and `[energy]`
against `[energy_chiral]` is asserted to differ in that one key and nothing
else.

### THE GATE READING IS VOID, and the reason is a probe bug

Reported from the 300-update smoke checkpoint: smallest sigma bin, `start`
1.043, `oracle_scale` 1.041, `rule` 2.674, so `rule - oracle` **+1.632** and
both the tightened and the weak form fail.

**That number does not measure this arm.** `scripts/sigma_breakdown.py` reads
its rollout objective off `base = getattr(trainer, "denoise", trainer)` and
never calls the wrapping trainer's `install()`, so **an energy checkpoint is
rolled out through the pairwise-distance objective it was never trained on.**
The arm is being priced by a quantity it does not optimise. The build agent
found this itself and flagged it at the `TRAINERS` tuple rather than letting
the number stand.

So the gate is **not yet measured**, and the fix has to separate two things the
probe conflates: the **rollout** must be each arm's own, while the **metric**
must stay identical across arms or `rule - oracle` stops being comparable --
which is the only reason the column exists. The control on the fix is that
non-energy arms must come out bit-identical, since for them installing the base
objective is a no-op.

Two further things the build settled, both recorded so they are not
rediscovered: `pool_probability` is **incompatible** with score matching,
because a pool entry carries no sigma by `EGNCAPoolEntry`'s contract, and the
trainer now exits before the first update on that combination; and
`sample_count = 0` in the energy sections on purpose, because running unit
steps from the Gaussian prior is meaningless when Tweedie's step is `sigma^2`
and the prior sits at no sigma in the band.


## RETRACTED, same day: the gate reading was never void, and +1.632 stands as measured

The section above says the gate reading does not measure this arm because the
probe rolls an energy checkpoint through the pairwise objective. **That is
wrong**, and commit `0551dc5`'s subject carries the error. Checked on the
loaded checkpoint rather than inferred:

  * `LocalEnergyEGNCARule` **deletes** `phi_x` -- `hasattr(rule, "phi_x")` is
    `False`, `local_energy` is `True`, `phi_e` present, 6,432 parameters. There
    is no emitted-displacement path left in the object to roll out through.
  * The rollout is `egnca_rollout(rule, ...)` on **both** paths, and the rule's
    `forward` **is** `-grad E` by autograd -- it enters `torch.enable_grad()`
    itself, so the probe's outer `no_grad` does not disable it.
  * What `install()` adds to the rollout path is a `rule.sequenced_on(topo)`
    wrapper the probe already entered, plus two keys that **only select a
    loss**.

So the *objective* was the denoiser's; the **field being integrated was the
energy rule's throughout**. The arm's score-matching loss never entering the
table is a property of the design, not a defect -- the probe's columns are its
own geometry by construction. After the fix the energy arm's numbers are
**bit-identical to before it**, +1.632 included, which is the proof that
nothing was being mismeasured.

**What the fix is worth, stated honestly:** before it, nothing *guaranteed* the
arm's rollout, and a future wrapper whose `install()` did change the dynamics
would have been silently ignored. It buys a guarantee, not a corrected number.
The no-op property is now asserted bit-exactly for `train_seqdenoise`,
`train_conditioned` and `train_energy` alike, and `rule` is read off
`score(rolled.ca)` -- the probe's own closure -- rather than off `terms.rmsd`,
with the divergence test moved from `terms.total` (which was *a different test
per arm*, since the energy arm's loss is a dimensionless residual) to
`torch.isfinite(rolled.ca)`.

**Two further premises of mine that were wrong**, both in the brief: `start
14.825 / centroid 11.183 / oracle_scale 10.303` are `denoise_floor.py`'s three
summary lines and **not** `sigma_breakdown.py` numbers -- that probe reports per
bin and no row of it is 14.825; and `train_conditioned` has **no** `install()`
at all, being a full trainer rather than a wrapper, so there was never an
analogous gap for it.

### So the gate reading, which is now a reading

    smallest sigma bin, mean sigma 0.606, n 6, diverged 0
    start           1.043
    oracle_scale    1.041
    rule            2.674
    rule - oracle  +1.632        FAILS, and the weak form fails too
    CA-CA mean      2.917 A
    bond outliers   1.0000

Across four bins `rule - oracle` is `+1.632 / +1.299 / +0.689 / -0.052` and the
outlier fraction `1.0000 / 1.0000 / 1.0000 / 0.9987`.

**This is not a verdict and must not be quoted as one**: 300 updates on 24
structures, and `best.pt` selected on the DSM loss rather than on rmsd. It is
the registered number at smoke scale, which is a different object from the
registered number. **The verdict needs the full 20,000-update run.**

### The naive baseline fired and is degenerate, which the agent said rather than hid

Per bin, Spearman against `rule - oracle`: bond mean **-1.000**,
`|bond mean - 3.803|` **+1.000**, outlier fraction +0.775. Perfect recovery --
**and worthless**, because the bins are ordered by sigma by construction and
`sigma` itself gives -1.000, so *any* quantity monotone in sigma reproduces the
ordering. Four bins, no power. **Not the registered baseline firing.**

Pooled per crop, n = 24, which has some power: bond mean **-0.312**, outlier
fraction +0.316, against sigma's **-0.958**. So most of the per-crop variation
in `rule - oracle` is sigma and bond deviation adds little beyond it.

**And the registered form is per-residue, not per-bin.** The requirement in
[[seven-geometric-features-beat-their-latent-reader-so-the-naive-baseline-is-unconditional-here]]
is that **`e_i`'s** ordering be checked against a clash-plus-bond-deviation
predictor -- a different probe, needing `per_residue_energy` over the held-out
crops, a per-residue clash count and `|CA-CA - 3.803|` term, both of their
statistics (median over structures **and** pooled, since the naive baseline won
on one and lost on the other), and **termini excluded or stratified**, because
`k = 24` perception is truncated at chain ends. That probe is not written and
is sequenced after a full-budget checkpoint exists to run it on.


## supports

- [[the-address-requirement-is-made-by-the-coordinate-loss-and-a-local-energy-removes-it]]
