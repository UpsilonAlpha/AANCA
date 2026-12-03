---
type: observation
status: open
evidence: ours
sources: [jobs 34180520 and 34180521, scripts/prior_fixed_point.py, runs/energy, runs/energy_chiral]
---

# Correcting the symmetry group to SO(3) destroys the rule's fixed point from the prior, and the training loss cannot see it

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

## supports

- [[the-local-energy-build-registered-before-it-runs]]
