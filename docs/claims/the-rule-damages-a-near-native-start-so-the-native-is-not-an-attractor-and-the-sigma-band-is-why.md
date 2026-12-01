---
type: observation
status: supported
evidence: ours
sources: [sigma_breakdown.py, seqgen, nullinput, 43fc2c8]
---

# Started 1.17 A from native the rule ends 1.93 A away, so the native structure is not an attractor at all -- and a rule with no timestep trained over a 60-fold sigma band cannot be one

`scripts/sigma_breakdown.py`, which splits the trainer's single averaged `rmsd`
into the log-uniform sigma band it was hiding. Run on `runs/seqgen/last.pt`,
7 geometric bins, 15 of 16 held-out crops in every bin (2BFI fails to crop-load
in all bins of both arms), zero divergences, and the script's `start` agrees
with the objective's own `start_rmsd` to 0.00e+00 A.

    bin  sigma    start   oracle    rule   rule-oracle  out:CA-CA  out:outlier
      0  0.678    1.168    1.163   1.934       +0.771      3.422       0.9879
      1  1.199    2.057    2.033   2.143       +0.110      3.420       0.9906
      2  2.295    3.889    3.741   2.624       -1.118      3.445       0.9895
      3  4.164    7.183    6.248   3.843       -2.405      3.660       0.9806
      4  6.720   11.500    8.916   5.737       -3.179      4.107       0.9700
      5 12.049   20.524   11.512   9.030       -2.482      5.073       0.9737
      6 21.716   37.122   13.247  14.247       +1.000      6.916       0.9703

`out:` columns are computed on the rollout **output**, never the corrupted
start. The control's `start`, `centroid` and `oracle` columns come out
bit-identical, which is the floor being weight-free.

## 1. The rule makes a near-native structure worse, and that is the result

**Bin 0: `start` 1.168 A, `rule` 1.934 A.** Handed a structure already within
1.2 A of its native, the rule moves it *away*. Bin 1 is the same to within
noise. So:

**The native structure is not a fixed point, not even approximately.** This is
a far better persistence diagnostic than the `conv` column the project has been
quoting, which only asks whether the rollout stops moving; this asks whether it
moves **toward or away from the answer** when started beside it, and the answer
is away.

**That blocks outcome 1 of
[[three-outcomes-a-protein-scientist-could-use-and-the-test-each-has-to-pass]]
for a measured reason rather than a missing protocol.** A basin radius
presupposes the native is an attractor. It is not, so there is no basin to
size, and no amount of pool-and-jitter training protocol addresses that -- the
blocker was never persistence machinery.

## 2. The angular content is a mid-band hump, which refutes the prediction this probe was built to test

I predicted, from the reflection argument
([[the-rule-cannot-prefer-a-hand-but-that-is-not-why-there-is-no-secondary-structure]]),
that whatever local signal exists must sit in the **small**-sigma bins, since
handedness and local geometry can only be inherited from an input that still
has them. **That is wrong, and the data say the opposite**: the small-sigma
bins are where the rule is *worst* relative to the floor, and it beats the
floor only in bins 2-5, peaking at -3.18 A near sigma 6.7.

The honest reading is the agent's: the rule has learned **a contraction toward
a protein-sized, roughly-correct shell.** That helps exactly when the noise is
large enough to have destroyed the shell but small enough that a gradient still
points back to it, and it is a net harm when the input was already better than
the shell. The sign change at *both* ends is the signature.

The control is flat on the floor -- above the oracle in five of seven bins,
best bin only -0.5 A -- so "a size and no angles" is literally what it has, at
every noise level.

## 3. Why, and it is architectural rather than a tuning failure

**The rule has no timestep input. That absence is the project's scientific
claim** (`src/aanca/model.py`: *"No step index, no noise-level conditioning"*).
So **one** map must serve every sigma in `[0.5, 30]`, a 60-fold band, and
log-uniform sampling puts most of the training mass in the regime where the
correct behaviour is *contract toward a blob of the right size*.

A single sigma-independent map cannot both contract a diffuse cloud and
preserve a near-native structure: those are opposite operations on the same
input scale. The compromise it settles on is the contraction, because that is
where the mass is, and the two sign changes are where the compromise costs more
than it pays. **This is a consequence of the no-schedule claim meeting a wide
band, not of too few parameters or too few updates.**

## 4. And it caveats a number I reported

The 4.224 A mean virtual bond quoted in
[[supplying-the-sequence-moves-the-bond-length-and-the-clash-rate-but-not-the-bond-distribution]]
is a **band average** over a bond mean that runs 3.42 A at sigma 0.7 to 6.92 A
at sigma 21.7. "It moved most of the way to native" was averaging a
sigma-dependent quantity, exactly as the single `rmsd` column was. At small
sigma the mean is in fact slightly *tighter* than the native 3.803.

**What does not change, and is now much stronger.** The **outlier fraction is
0.97-0.99 in every bin of every run, with no sigma trend at all.** So the
average spacing is recovered where the input already had it, and the
constraint is recovered **nowhere, at any noise level, in either arm.** The
bond is never a bond.

## What this prescribes for the minimum viable model

  1. **Narrow the band.** `sigma_min` / `sigma_max` are already config keys.
     A rule serving one regime does not have to compromise, and the regime
     worth serving is small displacement -- which is where conformational
     tolerance lives and therefore where outcome 1 lives. **Narrowing the
     domain is not abandoning the no-schedule claim; it is stating the claim's
     domain,** which is the honest form of it.
  2. **A necessary gate before anything downstream**: the rule must not damage
     a near-native start. `rule < start` in bin 0. Every one of the three
     outcomes is downstream of that, and no arm has ever been asked for it.
  3. The bond **outlier fraction**, not its mean, remains the geometry gate.

## supports

- [[the-architecture-turns-protein-structure-questions-into-ablations-with-controls]]
