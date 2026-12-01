---
type: observation
status: supported
evidence: ours
sources: [34018369, 34018375, mvp_narrow, sigma_breakdown.py]
---

# At matched sigma the wide-band arm damaged a near-native start by 0.09 A and the narrow-band arm improves it by 0.60 A, so the sign reversed and the diagnosis that predicted it holds

Bunya jobs **34018369** (`mvp_narrow`) and **34018375** (`mvp_narrow_null`),
both 20,000 updates, `train exit 0`, **zero non-finite losses and zero
non-finite gradients** in either. Skipped updates 432 and 467, all `no_crop` --
the short entries from the pool audit, a third independent confirmation.

## The final evaluations

Both arms at `sigma = 1.153`, same held-out fifteen, same `start`:

    arm                 rmsd     start    move     rg
    mvp_narrow         1.375     1.972   1.465   11.25
    mvp_narrow_null    1.864     1.972   0.522   12.53

**Both improve a near-native start. No arm in this project had ever done
that.**

## The matched-sigma comparison, which is the result

The wide-band run's per-sigma table has a bin at `sigma 1.199` -- near-identical
noise, the same crops, the same split -- so the two are directly comparable
([[the-rule-damages-a-near-native-start-so-the-native-is-not-an-attractor-and-the-sigma-band-is-why]]):

    band                 sigma    start    rule    change
    wide  [0.5, 30]      1.199    2.057   2.143   +0.086  damage
    narrow [0.5, 2.0]    1.153    1.972   1.375   -0.597  improvement

**The sign reversed.** And the registered diagnosis is what predicted it: a
timestep-free rule forced to serve a 60-fold band settles on a contraction that
is right in the middle and wrong at both ends, so restricting the band to one
regime should let it preserve and refine instead of contract. It did.

**The sequence accounts for most of it.** The control improves by 0.108 A and
the conditioned arm by 0.597, so about **0.49 A of the 0.60 is the two
sequence inputs** -- identity on nodes and topology on edges -- at matched band
and matched sigma.

## The gate is NOT yet called, and the reason matters

The registered gate is **`rule < oracle_scale`**, not `rule < start`, precisely
because a mild uniform contraction can improve a near-native start by accident
and this rule is known to be a contraction
([[seven-geometric-features-beat-their-latent-reader-so-the-naive-baseline-is-unconditional-here]]).
`scripts/sigma_breakdown.py` is running against both checkpoints to supply the
**matched** floor.

The wide-band run's `oracle_scale` at `sigma 1.199` was **2.033**, which would
put both arms past it and the conditioned arm past it by 0.66 A -- but that
number is from a different run's bin and **borrowing it would be exactly the
error this record has made twice today.** The verdict waits for the matched
measurement.

## What this does not yet establish

  * **Gate 2 is untouched.** Bond outlier fraction has not been read on these
    samples. The mean spacing being near-native at small sigma was already true
    by cancellation, and the constraint has never moved from 0.97-0.99.
  * `conv 0/7` in both, so there is still no fixed point by the trainer's own
    tolerance -- improving a near-native start and converging are different
    claims, and only the first has moved.
  * One seed. The narrow pair is seed 0 only.
  * Nothing here bears on secondary structure, which is a separate readout and
    on which the mirror-symmetry barrier still stands untouched by the band.

## supports

- [[the-local-energy-build-registered-before-it-runs]]
