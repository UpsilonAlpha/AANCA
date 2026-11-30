---
type: observation
status: supported
evidence: ours
sources: [train_denoise.py, egnca.py, train_egnca.py, 33794584]
---

# The one arm that attempted unconditional generation was given nothing that differs between targets except chain length, so it could only learn the average protein -- and that is what it learned

Read on 30 Nov, from the code rather than from a new run. Three lines settle it.

## What reached the rule

`scripts/train_denoise.py` initialises the hidden state at **lines 340 and 463**
by calling `rule.initial_hidden(...)`, and `EGNCARule.initial_hidden`
(`src/aanca/egnca.py:312`) returns **all ones**: *"``h`` at step 0: all ones, as
published."* The trainer never constructs an `edge_attr`; `grep -niE
"identity|residue_type|aatype|one_hot|embedding|edge_attr"` over the whole file
returns the two `initial_hidden` calls and one docstring line saying identity is
not reported. `scripts/train_egnca.py` is the same: no `edge_attr`, no identity,
no sequence.

So for every one of the 400 targets, the rule's input was:

    node features      all ones -- identical for every residue of every protein
    edge features      NONE. phi_m sees one scalar per edge, the squared
                       distance, so a peptide-bonded neighbour and a spatial
                       neighbour at the same distance are indistinguishable
    graph              k-NN rebuilt from the CURRENT noisy coordinates
    per-target signal  chain length, and nothing else

**Two proteins of the same length presented the rule with the same problem.** A
shared rule asked to map one input distribution onto 400 different outputs is
not facing a hard learning problem; it is facing an ill-posed one, and the only
minimiser available to it is the conditional mean.

## And the conditional mean is what the measurement found

Job **33794584**, 20,000 updates, `COMPLETED`, is read in
[[a-local-rule-with-an-attractor-is-a-diffusion-model-without-a-schedule]]. Every
number there is what "learn the average protein" predicts:

  * **5.1 of the 6.1 A fall is a one-parameter radial rescale.**
    `scripts/denoise_floor.py` loads no weights and reaches 11.194 A by matching
    the native radius of gyration; the best radial rescaling reaches 10.202 A;
    the rule reads 9.1. Matching the typical size of a protein is exactly the
    statistic that survives averaging over targets.
  * **1.1 A of angular content in 20,000 updates**, and the held-out series is
    flat after the first 250 -- ten block means between 8.961 and 9.231 A.
  * **No secondary structure at all**: P-SEA helix 0.0000, strand 0.0000, coil
    1.0000, all 7 samples `irregular`; every virtual bond outside the 3.80 +/-
    0.10 A window, outlier fraction 1.0000, mean CA-CA 11.565 A. A rule that
    cannot tell a bonded neighbour from a spatial one has no way to learn that
    i and i+1 sit at 3.8 A, because **that fact is not a function of anything it
    can see.**

The last point is the sharpest. The bond-length failure has been read as a
missing restraint ([[the-live-objective-carries-no-bond-and-no-clash-term]]) and
that reading stands, but it is not the whole of it: with no edge feature
distinguishing the peptide bond, the constant 3.8 A is not even *representable*
as a learned function of the rule's input.

## What this does and does not establish

**It does not show the rule would succeed with that information.** No arm has
been run with it.

**It does show the registered refutation does not bear on the thesis as
stated.** That note's condition one -- no fixed point within 500 steps -- was met
by an arm whose input cannot distinguish the targets it was asked to produce,
and a rule with no per-target input cannot have a target-specific fixed point
even in principle. The refutation is of a particular null arm, not of a local
rule with an attractor.

## A correction to that note, because it blocks the obvious fix

It reads: *"the obvious patch of supplying identity as the extra address has
been tried and hurt"*, citing
[[identity-dominates-the-shared-trunk-by-2350x]] and
[[the-identity-term-perturbs-geometry-rather-than-helping-it]]. **Both of those
are about identity as a supervised OUTPUT, not as an input.** The first measures
the gradient of an identity *loss* on a shared trunk -- 2,350x FAPE's, a
multi-task balance pathology where parameters are shared. The second measures
arms at `identity_weight = 93.7`, an identity *term in the objective*, and finds
it breaks bond geometry by three orders of magnitude while `g6_noid` at
`identity_weight = 0` holds bond flat.

Neither is evidence about residue identity as a **node feature**, which has
never been supplied to any arm in this project. The equivocation is on
"supplying identity", and it has been standing in for a measurement that does
not exist.

## The arm that supplies it, built 30 Nov

The machinery now exists and is smoke-tested; **no result has been produced from
it** and nothing below is an expected value.

`src/aanca/seqcond.py` holds `SeqCondEGNCARule`, a subclass of the published
`EGNCARule`, with two switches that are **off by default**:

  * `residue_identity` -- `h` at step 0 is a learned `nn.Embedding` row for the
    amino-acid type instead of all ones. Sourced from
    `FeatureTopology.aa_onehot`, which `torch_graph.feature_topology` fills from
    `res.resname`, in a loop that reads no coordinate. +336 parameters.
  * `sequence_edges` -- the rule's inherited `edge_dim`/`edge_attr` slot is
    filled per edge `(i, j)` with a bonded flag (`|i - j| == 1` **and**
    peptide-linked per `torch_graph.sequence_links`), `sign(i - j)`, and a
    six-way log2 one-hot of `|i - j|`. Rebuilt from `neighbours` inside
    `forward`, so a graph rebuilt from the live coordinates every step gets its
    features rebuilt with it. +256 parameters, total 5,920.

Log2 buckets rather than a raw `|i - j|` because a raw separation runs 1 to 127
at `crop_size = 128` and would be a second unnormalised magnitude in `phi_m`'s
input beside the squared distance -- which is the mechanism
`configs/egnca.toml`'s own header blames for the port's divergence. Every channel
is bounded in `[-1, 1]` by construction.

Neither input is an address. A residue type is a local permutation-covariant
label; a sequence separation is relative and is exactly what a bonded pair
already is, since `select_neighbours` has always forced `i, i+1` into the
candidate set via `include_sequence_neighbours = True`. The rule simply could
not tell those edges from spatial ones, which is the sentence above that this
arm acts on.

`scripts/train_seqcond.py` + `configs/seqcond.toml` (`[seqcond]`, regeneration)
and `scripts/train_seqdenoise.py` + `configs/seqdenoise.toml` (`[seqgen]`,
generation) are **wrapping trainers**: they import `train_egnca.py` and
`train_denoise.py` by path and replace four and five module globals
respectively, so the training loop, the guards and every printed column are the
originals'. The four files
`tests/test_conditioned.py::test_the_four_protected_files_are_unchanged` pins
stay bit-for-bit, which is not only about quoted results --
`scripts/prior_fixed_point.py` and `scripts/denoise_floor.py` refuse a
checkpoint missing any key their named trainer's `build_schema()` defines, so a
key added to the denoiser's schema would break both probes against
`runs/mvp/best.pt`.

**The readout that says whether the input arrived** is the virtual-bond outlier
fraction, because the 1.0000 above is the number this note says was
unrepresentable. `tests/test_seqcond.py` pins the representability itself: a
bonded edge and a spatial edge at the same squared distance now produce
different `phi_m` output, and under the old input they produce the same tensor.

Smoke runs on the laptop, 300 updates each, which say only that the arms train:
regeneration `n` 15, `diverged` 0, zero non-finite losses or gradients, `start`
flat at 8.774, `rmsd_dmg` 8.635 -> 8.154; generation `n` 15, zero non-finite,
`start` 14.815, `rmsd` 8.458 -> 7.752. Three hundred updates is not a result and
the 20,000-update runs have not been queued.

## supports

- [[the-address-requirement-is-made-by-the-coordinate-loss-and-a-local-energy-removes-it]]
