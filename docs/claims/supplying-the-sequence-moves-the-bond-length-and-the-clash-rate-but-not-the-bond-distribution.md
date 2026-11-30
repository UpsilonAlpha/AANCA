---
type: observation
status: supported
evidence: ours
sources: [generation_metrics.py, denoise_floor.py, seqgen, nullinput]
---

# The sequence moves the mean virtual bond from 10.03 to 4.22 A against a native 3.80, and the clash rate 18-fold, while leaving 96 % of bonds outliers and both arms with no secondary structure

The first measurement of the two inputs
([[the-generation-arm-received-no-information-that-differs-between-targets]]).
**Interim: update 3,000 of 20,000, 7 samples, one seed, nothing converged.**

## The arms

`scripts/train_seqdenoise.py` on `configs/seqdenoise.toml`, `context_fraction
= 0.0`, seed 0, 20,000 updates. `[nullinput]` flips **nothing** -- it is the
refuted arm's input, rebuilt on the new code path. `[seqgen]` flips exactly two
keys, `residue_identity` and `sequence_edges`. Same crops, same sigma 8.6365,
same `start` 14.815, both `samples.npz` written at update 3,000.

## What the metric suite reads

`scripts/generation_metrics.py`, CA coordinates only, no learned model
anywhere. `natural` is this project's own PDB entries through the same
functions, 40 structures.

    quantity                  nullinput    seqgen     natural
    ------------------------  -----------  ---------  ---------
    CA-CA mean (A)                 10.035      4.224      3.803
    CA-CA sd (A)                    3.208      5.128      0.043
    bond outlier fraction          0.9976     0.9617     0.0076
    clash rate                     0.0143     0.0008     0.0001
    Rg / expected                   0.821      1.007      1.103
    helix / strand                0 / 0      0 / 0    0.254 / 0.219
    class                     7 irregular  7 irregular  24 a/b, 11 b, 5 a

## Three readings, and the second is the one that stops this being a win

**1. The registered prediction is confirmed, in direction and in size.** The
claim was that with no edge feature marking the peptide bond, *"i and i+1 sit at
3.80 A"* is not representable as a function of the rule's input. The control
reproduces the refuted arm -- 10.035 A, against that job's 11.565 -- and the arm
that can see the bond puts its **mean** at 4.224 A against a native 3.803. The
quantity that could not be represented moved, and it moved most of the way.

**2. The bond *distribution* did not move.** `sd` is 5.128 A against a natural
0.043, and the outlier fraction is **0.9617** -- 96 % of bonds are still outside
3.80 +/- 0.10. The mean is right by **cancellation**, not because the bonds are
right: the rule has learned the correct average spacing and not the constraint.
Reporting the mean alone would be a straightforwardly misleading result, which
is why the outlier fraction was the pre-registered number and not the mean.

**3. Clash and size moved, and these are not cancellation artefacts.** The
clash rate falls 0.0143 -> 0.0008, an 18-fold reduction that lands within one
order of magnitude of crystal structures, and `Rg / expected` goes 0.821 ->
1.007 -- the control is 18 % too compact and the conditioned arm is at native
size. Both are fractions of residues or ratios, so neither can be bought by
errors of opposite sign.

**And neither arm has any secondary structure.** Helix 0.0000, strand 0.0000,
coil 1.0000, all 14 samples `irregular`, against 0.254 / 0.219 natural. Nothing
here is a protein, and the information change did not produce one.

## Against the weight-free floor, which is now computable for these runs

`scripts/denoise_floor.py --trainer train_seqdenoise`, same held-out crops,
**identical for both runs** because no weights are loaded: `start` 14.825,
`centroid` 11.183, `oracle_scale` **10.303** -- the best radial rescaling there
is. Mean held-out `rmsd` over the ten paired evaluations to update 2,500 is
**8.784** for `nullinput` and **7.603** for `seqgen`, so the angular content is
about **1.5 A** and **2.7 A** respectively. `seqgen` is lower at nine of the ten
paired evaluations.

That gap is **not** the radial statistic, which was the obvious confound:
`seqgen`'s `rg` is *further* from the expected value at the evaluations
(mean ~14.5 against ~13.3, expected ~13.6) while its RMSD is lower.

## What this does not say

  * **Neither arm is learning.** Both curves are flat after update 500; the
    refuted arm's signature was a fall inside 250 updates and nothing after,
    and both of these do that. The inputs moved the level the optimiser reaches
    immediately. They did not make the task learnable, and that is the result
    so far.
  * One seed, so the 1.18 A gap has no error bar
    ([[no-growth-arm-has-been-run-twice-so-no-difference-has-an-error-bar]]).
    The ten evaluations are one weight trajectory sampled ten times, not ten
    independent draws, so the nine-of-ten count is not a significance test.
  * Update 3,000 of 20,000, and `two-thousand-updates-is-enough-for-an-arm-to-converge`
    is an open question in this record for a reason.
  * `conv 0/7` in both, `last_move` 0.16-0.49 A/step against a 0.01 tolerance,
    so these are not fixed points and the persistence question is untouched.

## CORRECTED at update 4,750: "both curves are flat" was wrong

Written above, and withdrawn: *"Neither arm is learning. Both curves are flat
after update 500."* That was read at update 2,500 off ten evaluations and it
does not survive nine more.

Nineteen evaluations each, block means over three evaluations:

    nullinput   9.081  8.836  8.491  8.530  8.611  8.840
    seqgen      7.630  7.473  7.981  7.398  7.554  6.963

**The control is flat** -- no trend, and its last block is its second highest.
That part of the reading stands, and it is the refuted arm's own signature.

**The conditioned arm is not.** Its last five evaluations are 7.58, 7.02, 6.97,
6.90, 6.84, and **its four lowest values of nineteen are its last four.** Under
a no-trend null that arrangement has probability `1/C(19,4)` = 0.00026, so the
decline is not plausibly block-to-block noise -- with the caveat that these are
nineteen samples of one weight trajectory rather than nineteen independent
draws, which makes any exact figure optimistic.

So the honest statement at update 4,750 is the opposite of the one above for
one of the two arms: **supplying the sequence did not merely move the level the
optimiser reaches at once; the conditioned arm is still improving where the
control has stopped.** 6.84 A against the `oracle_scale` floor of 10.303 is
3.47 A of angular content, up from the 2.7 A recorded above.

This does not touch the two readings that matter most, which are unchanged:
96 % of bonds are still outliers, and both arms have zero helix and zero
strand. A rule that is slowly improving a distance metric while producing no
secondary structure is still not building proteins.

**And it is a warning about this note's own first version.** The flatness
claim was read at an eighth of the budget, which is the error
[[the-lever-table-was-read-at-a-fifth-of-the-budget-the-arm-needed]] already
records, committed anyway, and corrected within the hour. The 20,000-update
curve is the one to quote.


## supports

- [[the-generation-arm-received-no-information-that-differs-between-targets]]
