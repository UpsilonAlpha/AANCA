---
type: observation
status: supported
evidence: ours
sources: [34018369, 34018375, sigma_breakdown.py, mvp_narrow]
---

# The narrow-band rule beats the best radial rescaling in all seven bins, by 3x to 16x the control's margin, so gate 1 passes for the first time in this project -- and gate 2 fails at 0.90 against a threshold of 0.5

`scripts/sigma_breakdown.py --trainer train_seqdenoise` on both finished
20,000-update checkpoints, 7 geometric bins over the trained band [0.5, 2.0],
n 7 per bin, **zero divergences**, and `start` agreeing with the objective's own
`start_rmsd` to 0.00e+00 in every cell.

## `mvp_narrow` -- identity on nodes, topology on edges

    bin  sigma   start  oracle   rule  rule-oracle  CA-CA  outlier
      0  0.558   0.942   0.941  0.744      -0.198   3.900   0.9678
      1  0.687   1.141   1.138  0.833      -0.305   3.884   0.9676
      2  0.807   1.368   1.360  0.958      -0.402   3.892   0.9584
      3  1.001   1.733   1.714  1.150      -0.564   3.887   0.9564
      4  1.199   2.029   2.016  1.359      -0.657   3.907   0.9266
      5  1.466   2.528   2.475  1.603      -0.871   3.929   0.9070
      6  1.820   3.163   3.069  2.108      -0.960   3.943   0.8985

## `mvp_narrow_null` -- the same band, both switches off

    bin  sigma   start  oracle   rule  rule-oracle  CA-CA  outlier
      0  0.558   0.942   0.941  0.875      -0.066   4.316   0.8793
      1  0.687   1.141   1.138  1.050      -0.087   4.354   0.8804
      2  0.807   1.368   1.360  1.249      -0.111   4.398   0.8878
      3  1.001   1.733   1.714  1.608      -0.106   4.576   0.9197
      4  1.199   2.029   2.016  1.915      -0.101   4.639   0.9325
      5  1.466   2.528   2.475  2.378      -0.097   5.145   0.9565
      6  1.820   3.163   3.069  3.010      -0.059   5.583   0.9655

`start`, `centroid` and `oracle` are bit-identical between the arms, which is
the floor being weight-free.

## Gate 1: PASSED, and the registered form is the one that passed

The gate is `rule < oracle_scale`, tightened from `rule < start` precisely
because a contraction can improve a near-native start by accident
([[seven-geometric-features-beat-their-latent-reader-so-the-naive-baseline-is-unconditional-here]]).
**Every bin of both arms is negative.** No arm in this project had ever beaten
the radial floor anywhere in the small-sigma regime; the wide-band arm was
**+0.771** in its smallest bin
([[the-rule-damages-a-near-native-start-so-the-native-is-not-an-attractor-and-the-sigma-band-is-why]]).

**Two things separate the arms, and the second is the more interesting.**

  1. **Margin.** At the smallest sigma the conditioned arm is 3x the control
     (-0.198 against -0.066); at the largest, **16x** (-0.960 against -0.059).
  2. **Shape.** The control's margin is **flat** across the band, between
     -0.059 and -0.111. The conditioned arm's **grows monotonically with
     sigma**, by a factor of five. So narrowing the band is what clears the
     floor at all, and the sequence buys progressively more where there is more
     to repair -- which is a different claim from a uniform offset and is what
     a uniform contraction cannot produce.

**And at small sigma the floor is not a real competitor**, which sharpens the
reading rather than softening it: `oracle` 0.941 against `start` 0.942 means
radial rescaling buys **nothing** there, so bin 0's gate is effectively "beat
doing nothing", and the conditioned arm takes 0.942 to 0.744 -- a 21 %
reduction on a structure already within 1 A.

## Gate 2: FAILED, but it moved for the first time

The threshold is a bond outlier fraction below **0.5** somewhere in the band.
The minimum is **0.8985**. So gate 2 fails, and not narrowly.

**It has nonetheless moved, and not by cancellation.** Every previous arm sat
at 0.97-0.99 at every noise level with no trend
([[supplying-the-sequence-moves-the-bond-length-and-the-clash-rate-but-not-the-bond-distribution]]);
this arm reaches 0.8985. More tellingly the **mean** CA-CA is 3.884-3.943
against a native 3.803 and is **flat across the band** -- 1.5 cells of spread
over a 3.3x range of sigma -- where the wide-band arm's mean ran 3.42 to 6.92
and the control here runs 4.32 to 5.58. A mean that holds while sigma triples is
not a cancellation artefact; a mean that tracks sigma is.

**The distribution is still wrong, though.** A +/- 0.10 A window around 3.80 is
3.70-3.90, so a 3.90 mean with 90 % outside it says the spread is still an
order of magnitude above the natural 0.043.

## The naive baseline, computed unconditionally, and it does not explain this

Registered after the other project's seven-feature result. **Bond deviation
does not recover this arm's ordering.** `|CA-CA - 3.803|` is essentially
constant across the bins -- 0.08 to 0.14 -- while `rule - oracle` moves
monotonically from -0.198 to -0.960. So whatever the margin is, it is not a
restatement of bond strain, which is the trap that ended the RFD4-Proteina
gate. (The control's bond mean *does* track sigma, 4.32 to 5.58, which is why
it is the arm with no margin.)

## What this does NOT establish

  * **One seed**, and n 7 per bin rather than the 15 of earlier readings.
  * **`conv 0/7` in both arms.** Beating the floor and having a fixed point are
    different claims and only the first has moved; the trainer's own tolerance
    is still unmet.
  * **No secondary-structure readout** on these checkpoints yet, and the
    mirror-symmetry barrier is untouched by the band
    ([[the-rule-cannot-prefer-a-hand-but-that-is-not-why-there-is-no-secondary-structure]]).
  * **Nothing here is the energy model.** These are the displacement rule at a
    narrow band. The energy arm and its chiral ablation are queued as 34036556
    and 34036574; its only reading so far is a 300-update smoke that fails
    gate 1 at +1.632.
  * The per-residue `e_i` baseline and the termini stratification remain
    unwritten, and outcome 1 is still downstream of them.

## A third cost of the narrow band, which I failed to register: it makes the generative readout meaningless

`scripts/generation_metrics.py` on both narrow-band arms' `samples.npz`, 7
structures each:

    quantity              mvp_narrow   mvp_narrow_null   natural
    CA-CA mean (A)            12.536           16.688      3.803
    CA-CA sd                   8.365            5.903      0.043
    bond outlier fraction     0.9378           0.9966     0.0076
    clash rate                0.0002           0.0030     0.0001
    Rg / expected              0.845            0.941      1.103
    helix / strand            0 / 0            0 / 0   0.254 / 0.219

**Read naively this says the narrow band changed nothing: still no secondary
structure, still 0.94 bond outliers. That reading is wrong, and the
contradiction inside this project's own numbers is what gives it away.** The
same checkpoint's rollout output in
[[gate-one-passes-the-narrow-band-rule-beats-the-radial-floor-in-every-bin-and-gate-two-fails]]
has a CA-CA mean of **3.884-3.943**. Here it is **12.536**. One checkpoint,
two readouts, a factor of three apart.

**The two measure different things and only one is in domain.** The sigma
probe rolls out from a *corrupted native* at sigma in [0.5, 2.0] -- a start
0.9 to 3.2 A from the answer, which is what the arm was trained on.
`samples.npz` is written by the trainer's **generative** sampler, 200 steps
from the **Gaussian prior**, which sits 15 A away and at no sigma in the
trained band at all. So the generative numbers are this rule evaluated an
order of magnitude outside its training distribution.

**This is the same argument the energy build used to set `sample_count = 0`**
-- that unit steps from the prior have no claimed meaning when Tweedie's step
is `sigma^2` and the prior sits at no sigma in the band -- and it applies
identically to the displacement arms at a narrow band. The build agent reached
it by derivation for its own arm; I did not notice it applied to the two arms
I had already launched.

### The cost, stated plainly

[[the-local-energy-build-registered-before-it-runs]] registers two things the
narrow band is known not to fix: chirality, and architectural novelty.
**There is a third and I missed it: narrowing the band buys gates 1 and 2 by
giving up the generative readout.** A model trained only to refine near-native
structures cannot be asked whether it *generates* secondary structure, because
generation from noise is outside its domain by construction. The registered
binary gate -- any nonzero helix or strand -- is therefore **ill-posed for a
narrow-band arm**, and the 0.0000 above is not evidence against the rule.

### What the well-posed version is in this regime

Not "does the rule produce secondary structure from noise" but **"does the rule
restore secondary structure that noise destroyed"**: P-SEA on the rollout
output from a corrupted native, against P-SEA on the **corrupted start** as the
baseline and on the **native** as the ceiling. Three readings, same crops, same
sigma. A rule that raises helix and strand content above its start is doing
something; one that merely preserves what sigma left intact is not, and the
start baseline is the only thing that separates them.

That probe does not exist. It is a small addition to the sigma breakdown --
P-SEA on `rolled.ca`, on the corrupted start, and on the native, three columns
per bin -- and it is the measurement that should have been registered instead
of the generative gate for any arm whose band excludes the prior.

### Two things in the table that are real

The **clash rate**, 0.0002 against a natural 0.0001, is in domain in the sense
that it is a property of whatever the rule output, and the conditioned arm is
15x lower than its control (0.0030). And the conditioned arm's samples are
**more** compact than the control's (Rg ratio 0.845 against 0.941) while being
*less* clashed, which is an unusual combination -- a diffuse non-clashing cloud
-- and not obviously explained. Neither bears on the gates.


## supports

- [[the-local-energy-build-registered-before-it-runs]]
