---
type: observation
status: open
evidence: ours
sources: [jobs 34180520 and 34180521, scripts/prior_fixed_point.py, runs/energy, runs/energy_chiral]
---

# WITHDRAWN AS A BETWEEN-ARM CLAIM: the matched control shows the plain arm's own update-20000 checkpoint never leaves the prior either, so the attractor is a TRANSIENT OF TRAINING and the registered criterion scores a motionless rule as a pass

The first measurement this project has produced in a day of reading. Both arms
read at the registered numbers -- `--tolerance 0.1` A/step, `--max-steps 500`,
16 samples, CPU, `--trainer train_energy` -- against their own `best.pt`.

    [energy]         params 6432   update 6000   15/15 CONVERGED
                     last_move median 0.0965  min 0.0876  max 0.0999 A/step
                     BUCKET 1: YES -- a fixed point from the prior

    [energy_chiral]  params 6496   update 9500    1/15 converged
                     last_move median 3.0444  min 0.0956  max 4.1180 A/step
                     BUCKET 1: NO -- 14 of 15 never settle, median 30x outside

**One key apart** -- `chiral_edges` -- 64 parameters, and the arm that settles
from a Gaussian cloud on every sample stops settling on any. `native_edges
False` and `context_fraction 0.0` in both, so nothing was held and the graph was
rebuilt from current positions: this is the **unconditional** map, the one that
makes the rule a generator, and not the conditional basin the port's 2.528 A
came from.

## Three qualifications, two of which cut against the headline

**The chiral arm's single convergence is a non-start, so the honest count is
0/15.** `3GD5` converged in **9 steps** at `rg 13.87`, and the prior is a
Gaussian cloud at `2.2 N^0.38` = **13.90 A** for N=128. It never left the
cloud. A rule that does not move passes a max-displacement test trivially.

**"Converged" means below 0.1 A/step, and the plain arm's values hug the
threshold.** Every one of 15 lands in `0.0876-0.0999`, with none going to zero,
which is consistent with slow creep crossing a threshold rather than motion
stopping. The registered criterion is what it is and the arm passes it; **it is
not evidence of a true stationary point** and must not be written as though it
were.

**The two checkpoints are from different updates.** `best.pt` is selected on
**training loss**, which is not this property, and the arms' bests fall at
update 6000 and 9500 of 20,000. So this is best-vs-best, which is the right
comparison for *what each arm delivers* and confounds the chiral feature with
checkpoint timing. **Matched control submitted** -- `last.pt` for both arms,
each at update 20000, jobs **34182012** and **34182013** -- before the headline
is quoted anywhere.

## What makes it a finding rather than a number: the loss cannot see it

Both arms end at `total` ~0.68-0.76 at update 20000 and are **indistinguishable
on the training curve**. The one-key change that does not move the loss
**destroys the generative property.** So the score-matching objective at these
widths is not measuring whether the rule has an attractor, and an arm selected
on it would have been called the better one.

## And it is NOT the chirality ceiling, which stays unmeasured

The ceiling was registered on **helix fraction** via P-SEA
([[the-trivial-baseline-is-already-standard-in-protein-benchmarking-and-gate-two-cannot-be-the-chirality-ceiling]]),
and helix fraction needs a coordinate dump no shipped script writes. This
measures a different and prior question: whether the SO(3) correction costs the
rule its attractor. **Answered, provisionally yes.** The ceiling is untouched,
and conflating the two would be today's conflation a third time.

**If the matched control holds, the cost table for the equivariance argument
changes.** The argument for `chiral_edges` was that exact O(3) makes the
quantity well-defined but chirality-blind, so breaking to SO(3) buys a
hand-aware energy
([[three-outcomes-a-protein-scientist-could-use-and-the-test-each-has-to-pass]]).
The measured price is the attractor. A rule that prefers a hand and does not
settle is not obviously better than one that settles and cannot.

## THE MATCHED CONTROL OVERTURNS THE HEADLINE ABOVE

Job **34182012**, `runs/energy/last.pt`, update **20000**, same registered
numbers:

      pdb     res  steps  conv   last_move      rg
      6SHR     64     31  YES      0.0941   10.49
      13CZ    128      2  YES      0.0351   13.90
      3GD5    128      2  YES      0.0537   13.90
      3V69    128      1  YES      0.0939   13.90
      1JTV    128      1  YES      0.0744   13.90
      13TJ    128     89  YES      0.0919   13.63
      1CHH    107      1  YES      0.0817   12.99
      3N71    128      3  YES      0.0995   13.90
      ...     13 of 15 stop in 1-7 steps at rg 13.86-13.90

**The Gaussian prior is at `2.2 N^0.38` = 13.90 A.** So the plain arm at update
20000 **does not move**, and the script returns `BUCKET 1: YES -- a fixed point
from the prior`.

**Withdrawn: the between-arm claim.** The difference reported above tracks
**checkpoint update** -- plain best at 6000, chiral best at 9500, both lasts at
20000 -- and not the `chiral_edges` key. The confound this project named in the
same breath as the headline is the one that killed it. The chiral `last.pt`
(34182013) is still running and cannot rescue the claim either way, because the
plain arm's own last already fails.

## What survives is stronger, because it is a within-arm comparison

    plain, update  6000   75-295 steps, rg 8.85-12.05   MOVED, then settled
    plain, update 20000    1-7 steps,   rg 13.86-13.90  never left the prior

**The rule's ability to leave the prior and settle is a TRANSIENT OF TRAINING**,
present at update 6000 and gone by 20000, in the arm with no chiral feature at
all. No between-arm comparison is needed and the chiral confound is removed
entirely.

**And the loss is flat across the collapse.** `total` ~0.68-0.76 at update
20000, with `best.pt` selected by that same loss at update 6000. So the
objective cannot see the generative property appear or disappear. That
conclusion is unchanged from the withdrawn version and now rests on better
evidence.

## The registered criterion is broken, and this is the day's structural claim with an instance

`BUCKET 1` is *"max per-step displacement < 0.1 A within 500 steps"*. **A rule
that does not move passes it most easily of all.** The test returns YES for a
motionless rule sitting in the Gaussian cloud, and it is **correct to do so by
its own definition** -- the criterion simply does not measure what its name
claims.

This is an instance of the structural claim this record has been carrying all
day: *a registered gate tests an output against a criterion, so it is blind by
construction to an error that produces a correct output*
([[every-error-caught-today-was-caught-by-a-mechanism-or-an-outside-reader-and-the-reader-has-gone]]).
Pre-registration protected the threshold from being moved after the fact and
protected nothing about whether the threshold measures the property. **Only
reading the `rg` column caught it**, and `rg` was in the table for other
reasons.

**The repair, registered:** pair the tolerance with a **departure floor** -- the
sample must leave the prior, by `rg` moving off `2.2 N^0.38` or by total
displacement from the start exceeding a stated minimum -- so that *not moving*
fails. That is the matched-magnitude positive control applied to this script,
and `prior_fixed_point.py` should not report `BUCKET 1` again until it has one.

## Normalising rg by chain length separates three behaviours, and the registered verdict is ANTI-correlated with generating structure

The departure column added to `prior_fixed_point.py` divides `rg` by the
prior's own scale, `2.2 N^0.38`, which the trainer scales the start state to
**exactly**. Applied to all three readouts:

    plain  @ 6000   rg/rg0 0.772-0.875  median 0.828   steps median 146
                    MOVED, then SETTLED
    chiral @ 9500   rg/rg0 0.646-0.998  median 0.762   steps median 500
                    MOVED FURTHER, NEVER SETTLED
    plain  @20000   rg/rg0 0.980-1.000  median 1.000   steps median   2
                    NEVER MOVED

**Two corrections to this project's own record above.**

**It is 15 of 15 frozen, not 13 of 15.** Reading raw `rg` made `6SHR` (64
residues, `rg` 10.49) and `1CHH` (107, 12.99) look like movers; normalised they
are **0.980** and **0.999**. The whole of `last.pt` sits in 0.980-1.000. Raw
`rg` is not comparable across chain lengths and this project compared it
anyway.

**And the chiral arm is not dead -- it is non-convergent, which is a different
failure.** Its median `rg/rg0` is **0.762**, *more compact than plain at
update 6000*, so it finds compact states more aggressively and then will not
stop. Frozen and wandering are different failure modes, not degrees of one, and
the between-arm claim remains withdrawn only because **update count** separates
the checkpoints -- not because the two arms failed the same way. They did not.

### The criterion's verdict runs backwards

    plain  @20000   never moves            BUCKET 1: YES
    chiral @ 9500   moves, never settles   BUCKET 1: NO
    plain  @ 6000   moves, then settles    BUCKET 1: YES

Across the three readouts the registered verdict is **anti-correlated with
actually producing a structure**: the only readout that generates nothing scores
the same as the only readout that works, and the arm that at least leaves the
prior scores worst. The gate is not merely passable without the property -- on
this evidence it **prefers** its absence, because not moving is the cheapest way
to satisfy a displacement bound.

**The repair is still a registration decision and still not taken.** The column
and a NOTE now print beside the verdict; the verdict's definition is untouched,
because revising a criterion after seeing a result it mis-scored is
outcome-fitting however well-motivated
([[every-error-caught-today-was-caught-by-a-mechanism-or-an-outside-reader-and-the-reader-has-gone]]).
What the script now guarantees is that the next reader cannot miss it.

## The matched control landed: at update 20000 the arms fail in OPPOSITE directions, and the between-arm claim is remade rather than restored

Job **34182013**, `runs/energy_chiral/last.pt`, update 20000: **15 of 15 never
settle**, every sample at the 500-step cap, `last_move` median **1.8526** A/step
-- 19x outside tolerance -- and empty `.err`, exit 0. All four readouts,
normalised:

    readout         rg/rg0 min   median     max  move med  steps med
    plain  @ 6000        0.772    0.828   0.875    0.0965       146
    plain  @20000        0.980    1.000   1.000    0.0767         2
    chiral @ 9500        0.646    0.762   0.998    3.0444       500
    chiral @20000        0.585    0.636   0.708    1.8526       500

**The prediction attached to this control is confirmed:** wandering, not frozen.

### At MATCHED update count the two arms are broken in opposite directions

    plain  @20000   does not move; sits AT the prior (rg/rg0 = 1.000), 2 steps
    chiral @20000   over-collapses to 0.636 of natural radius and never stops

So the original claim -- *"the chiral feature destroys the fixed point"* -- was
wrong and the corrected claim is **not** its restoration. At 20000 the plain arm
has no usable attractor either; it has a **vanishing** one. **What the chiral
key does is prevent the freeze and substitute a collapse.** Both arms fail;
they fail in opposite directions; and the confound that forced the withdrawal is
gone, because the comparison is now at the same update.

### The two trajectories, and they are mechanistically opposite

    plain   6000 -> 20000   rg/rg0 0.828 -> 1.000, steps 146 -> 2
                            the displacement field is VANISHING: the rule
                            stops moving the coordinates at all
    chiral  9500 -> 20000   rg/rg0 0.762 -> 0.636, move 3.04 -> 1.85
                            progressively MORE collapsed and still moving:
                            an over-driven field heading for a collapsed
                            state it has not reached in 500 steps

**At indistinguishable training loss** (`total` ~0.68-0.76 for both). One
objective, one key apart, two opposite pathologies, neither visible in the
curve. That is the strongest form of the finding this readout produced.

### And the gate's anti-correlation now holds UNCONFOUNDED

    plain  @20000   generates nothing, frozen at the prior   BUCKET 1: YES
    chiral @20000   at least leaves the prior, collapses     BUCKET 1: NO

Same update, same data, same loss, one key apart -- and the registered verdict
**prefers the arm that does nothing.** The earlier statement of this rested on
checkpoints at different updates; this one does not
([[every-error-caught-today-was-caught-by-a-mechanism-or-an-outside-reader-and-the-reader-has-gone]]).
A criterion of the form *quantity below threshold* is maximally satisfied by the
quantity being zero, and zero is the dead case.

**The departure floor is still not applied**, for the reason recorded above: it
is a registration decision and revising a criterion after seeing a result it
mis-scored is outcome-fitting. The column prints beside the untouched verdict.

## supports

- [[the-local-energy-build-registered-before-it-runs]]
