---
type: claim
status: open
sources: [33876874, 33834699]
checked: [33876874, 33834699]
---

# The constant edge feature, not the fold class, is what gave the unconditional map a fixed point

**PRE-REGISTERED 27 Nov, BEFORE THE ARM WAS SUBMITTED, and the pre-registration
is binding.** The arm is `configs/conditioned.toml` `[nolabel]`, which differs
from the measured `[cond]` arm by **exactly one key**, `label_dropout = 1.0`.
Nothing else is written, no code changes, `tag = section` so it lands in
`runs/nolabel`.

## SUPPORTED, 30 Nov, job 33876874 -- and it landed EXACTLY on the registered threshold

`COMPLETED`, exit `0:0`, `01:57:33` on bun159, within 25 s of the conditioned
arm's `01:57:08` on the same node. 20,000 of 20,000. `sigma` **8.8985** and
`start_rmsd` **15.2051**, single-valued, so **three** arms are now paired
crop-for-crop and every comparison below is exact.

### Both pre-registered predictions came back exactly as written

**Prediction 1 holds.** Readout 0a: mean **0.0000 A**, min 0.0000, max 0.0000,
over 12 pairs -- and the alpha-vs-beta subset `nan` over **0** pairs, which is
the amendment's consequence. No leak in the dropout path. 0b reads `nan`, n
0/0, **ABSENT**. Readout 5 is a single row, `unconditional -> irregular 8`.

**Prediction 2 holds, at the boundary and not past it.** At the registered 0.1
A/step and 500-step cap, on the unconditional row:

    nolabel   n 15  diverged 0  converged 12      last_move median 0.0954
    cond      n 15  diverged 0  converged 14      last_move median 0.0969
    MVP       n 15  diverged 0  converged  2      last_move median 0.5379

**12 of 15 is the registered threshold itself (`>= 12` supports).** The three
failures are 3V69 at 0.1420, 2PT6 at 0.1636 and 1A0U at 0.4234; the twelve
settle between 249 and 500 steps. The median per-step displacement is
**0.0954 against cond's 0.0969** -- a 1.5 % difference, far inside what 15
crops at one seed can resolve, and **5.6x below the MVP's**.

So the fixed point is there **without the label**, and the title is supported:
whatever damped the map, it was not the fold class.

### The label did not help anywhere, and on one axis it HURT

    axis                 MVP       cond      nolabel    natural
    rmsd (10-block mean) 9.157     9.045     8.978      --
    margin over oracle   1.1       1.16      1.224      --
    fixed points         2/15      14/15     12/15      --
    CA-CA mean           11.565    10.799    10.286     3.8027
    bond outliers        1.0000    0.9951    1.0000     0.0087
    clash rate           0.0111    0.0183    0.0117     0.0001
    pairwise TM          --        0.4413    0.5101     --

`denoise_floor.py` returns start 15.300 / centroid 11.194 / `oracle_scale`
**10.202** for the third time running, which is correct and is the point: it
loads no weights and `sigma` is identical, so one floor serves all three arms.

**The ~1 % improvement over the MVP is present in the CONTROL, and is slightly
larger there** -- `rmsd` 8.978 against cond's 9.045, margin 1.224 A against
1.16 A. Six of the control's ten blocks fall below the MVP's own block minimum
of 8.961, against two of cond's. So the drift is the trainer, the 148
parameters or where `best.pt` landed (update **9750** here, 12250 for `cond`),
and **not** the class.

**And the clash rate says the label was mildly harmful.** The control sits at
0.0117, statistically on top of the MVP's 0.0111; `cond` sits at 0.0183, 57 %
worse than the control. The one geometry axis that moved when the label was
added moved the **wrong way**. That is a stronger statement than "inert" and it
is made from one seed, so it is offered as a direction and not a size.

### What this still does not separate, as registered before the run

`nolabel` against `runs/mvp` remains a different trainer, a different seed draw
and 148 extra parameters at once. **So the constant edge feature is not
separated from capacity or from the checkpoint's landing point**, and nothing
here chooses between them. That needs a width sweep and no such arm is
registered. The claim supported is the one in the title and no more: the fold
class is not what bought the fixed point.

## What is being attributed

Job 33834699 ([[a-global-fold-class-label-tells-us-whether-option-2-failed-on-ambiguity-or-on-address]])
produced a result nobody registered: rolled out from the prior with nothing
pinned, at
[[a-local-rule-with-an-attractor-is-a-diffusion-model-without-a-schedule]]'s own
registered 0.1 A/step and 500-step cap, the conditioned checkpoint settles **14
of 15** crops at median `last_move` 0.0969, against the refuted MVP's **2 of 15**
at median 0.5379.

That rollout read the **unconditional row**, which carries no class information,
so the class embedding was not in play while the map converged. Three candidate
causes were left unseparated, and they are named here before the measurement:

  * **A constant learned edge feature.** `EGNCARule`'s `edge_dim` slot now
    carries a non-zero 4-wide vector into `phi_m` beside `||x_i - x_j||^2` at
    every edge at every step. A uniform additive bias inside the message MLP can
    damp the coordinate update, which is exactly what a 5.5x smaller step is.
  * **148 extra parameters**, 2.8 % more capacity.
  * **Where `best.pt` happened to land** -- update 12250 for `cond`, and a
    different update for the MVP.

**`[nolabel]` separates the first two from the class and from nothing else.** It
carries the embedding, the widened `phi_m` input and all 148 parameters, and the
rule sees only the single unconditional row, in training and in evaluation. So:

    cond vs nolabel     ONE key. Isolates the CLASS.
    nolabel vs runs/mvp A different trainer, a different seed draw and 148
                        parameters. Does NOT isolate the edge feature.

The second line is the honest limit of this arm and it is written down first: a
`nolabel` fixed point attributes the convergence **away from the class**, which
is what the title claims, and it does **not** attribute it to the edge feature
rather than to capacity or to the checkpoint's landing point. Separating those
three needs a width sweep, and that arm is not registered.

## Registered predictions

**1. READOUT 0a MUST BE EXACTLY ZERO, and this is the one place in the project
where a zero is the correct answer.** `scripts/cond_readouts.py` computes the
paired per-residue displacement between samples that differ only in the label,
from the same crop and the same noise seed. With `label_dropout = 1.0` the label
never reaches the rule, so the four samples at a position are the **same forward
computation** and their coordinates must agree bit-for-bit: `0a == 0.0`, not
"small".

A non-zero 0a here is a **BUG in the dropout path** -- the class leaking into a
rule that was configured never to see it -- and it voids the arm. This is the
calibration the `[nolabel]` section was written for: the instrument check read
1.7988 A under `[cond]`, and it has never been read against a known null.

**2. The fixed-point count decides the title.**

    nolabel converged >= 12 of 15   ->  SUPPORTED. The class is not the cause.
    nolabel converged <= 4 of 15    ->  REFUTED, and the surprise is larger than
                                        the one it was built to explain: a class
                                        embedding the registered rollout does not
                                        read would be changing the unconditional
                                        row through training alone.
    5 to 11 of 15                   ->  WITHHELD, not split. 15 crops cannot
                                        resolve a partial effect, and no arm in
                                        this project has a second seed, so a
                                        middling count has no error bar to be
                                        read against.

The thresholds are set from the two measured ends -- 14/15 and 2/15 -- with a
gap left in the middle on purpose, because the alternative is reading a
3-crop difference as a mechanism.

## AMENDED at the first evaluation, 27 Nov, job 33876874, before any result

Prediction 1 stands exactly as written, and the first evaluation sharpened WHY.
`sample_batch` computes `row = effective_label(label, args.label_dropout, None)`,
so at `label_dropout = 1.0` **every draw collapses onto the unconditional row**
and `samples.npz` records `conditioned_class = "unconditional"` for all eight
samples. The log shows it: `helix a/b nan/nan (gap +nan, n 0/0)`.

So readout 0b is now known to have **three** readings, and the control is what
exposed the third:

    LIVE     a real gap           the label changes the structure
    FLAT     0.0000, n 2/2        received and inert        <- [cond]
    ABSENT   nan, n 0/0           no class was ever asked   <- [nolabel]

The readout-0 wording amended on 26 Nov enumerated two. **It would have called
`nan` an instrument failure, which is the same mistake in the other
direction**, and the amendment is recorded here rather than in the result
because it was seen at update 250.

For 0a this makes the prediction cleaner, not weaker: the four samples at a
position are now provably the **same forward computation**, so
`scripts/cond_readouts.py` must print mean **exactly 0.0000 over 12 pairs** with
the alpha-vs-beta subset `nan` over **0** pairs. Checked before trusting the
arm to be readable: the reader's `mean` returns `nan` on an empty list, so the
empty subset is not a refusal. A non-zero 0a is still a leak and still voids
the arm.

## Why this is filed `open` and not `supported`, recorded so it can be flipped

**Both pre-registered predictions held and the registered threshold was met**,
so on its own terms this claim is carried. It is filed `open` because
`docs/argmap/argmap.py` refuses a `supported` claim whose every observation is
`evidence: ours`, on the stated grounds that *a calculation performed on an
input is evidence about the calculation, not about the input* -- and the only
observation beneath this one is
[[the-control-settles-twelve-of-fifteen-with-the-label-never-reaching-the-rule]],
which is our own measurement.

**That rule's rationale does not obviously reach this claim**, which is about
the dynamics of *our own map* rather than about a protein: there is no
experimental or literature observation about our edge feature, so by that
standard this claim could never be `supported` at all. The validator cannot
tell the two cases apart and offers no exemption, and **moving a check's
baseline is not a call to make while writing up the result it would excuse**.
So the baseline stays at 4 findings and the tension is written down here
instead, the same way
[[a-global-fold-class-label-tells-us-whether-option-2-failed-on-ambiguity-or-on-address]]
records its own status disagreement. Nothing about the numbers is in doubt;
only which statuses this project's rule permits a claim about its own code.

## What this arm CANNOT do, stated before it runs

It cannot make option 2 true and it is not an attempt to. The thing `[cond]`
converges to is an all-coil, 0.9951-outlier `irregular` object with a clash rate
**worse** than the MVP's, and a `nolabel` fixed point would be the same kind of
object. **Convergence is a property of the map; being a protein is a property of
where it converges to.** This arm asks only which of two keys owns the first
property, and it is run because an unattributed 5.5x effect sitting in the
journal is how a later arm gets built on a guess.

## supports

- [[a-global-fold-class-label-tells-us-whether-option-2-failed-on-ambiguity-or-on-address]]

## requires

- [[a-probe-pointed-at-best-pt-silently-used-its-own-defaults]]
