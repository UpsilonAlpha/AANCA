---
type: observation
status: open
evidence: literature
sources: [RFD4-Proteina scoping session, ProteinEBM, PROTEUS]
---

# A published energy that beats Rosetta already decomposes per residue and nobody computed that decomposition, so the first move for outcome 2 is one inference pass over someone else's checkpoint rather than a build

Relayed and partly verified by the RFD4-Proteina session; **this project has not
read the ProteinEBM paper.** Treated as `open` until it has.

## The situation

**ProteinEBM**: denoising score matching over protein structure, 85M
parameters, mean Spearman **0.815** on Rosetta decoys against Rosetta's
**0.757**. Energy `sum_i ||r^(i)||^2`, **per-residue by construction**. And the
phrase *"per-residue" occurs zero times in the paper*, with none of six
supplementary figures per-residue. Rosetta still wins top-1 selection, 0.899 to
0.862.

So a model that already beats the incumbent on decoy ranking carries a free
per-residue decomposition that the group best placed to compute it did not
compute. That is the same shape as the unconditional-baseline rule
([[seven-geometric-features-beat-their-latent-reader-so-the-naive-baseline-is-unconditional-here]]):
a trivially available number nobody computed.

## Consequence: the baseline that precedes outcome 2 is an inference pass

Registered, as contact count is registered ahead of outcome 1: **compute
ProteinEBM's per-residue `||r^(i)||^2` and test it as the deliverable before
building a competitor.** Three readings, all informative:

  * it tracks per-residue tolerance -> the deliverable is already published and
    neither project should build; the contribution is the readout.
  * it is recoverable from contact count -> a publishable negative about an 85M
    parameter energy, for one forward pass.
  * it fails outright -> first evidence that **per-residue decomposability does
    not imply per-residue meaning**, which is the assumption both deliverables
    rest on and neither has tested.

Gating check: whether the weights are released.

## What it does to outcome 2, and the surviving distinction is one word

**It does not take outcome 2, because of "readable".** Outcome 2 is *an
explicit local potential over backbone conformational basins, readable term by
term*. `||r^(i)||^2` is the squared norm of a score-matching residual: per-
residue decomposable, but **one scalar with no terms in it**, and 85M
parameters is unreadable at any level.

**And it may be aimed at outcome 1 instead.** Under DSM the per-residue
residual magnitude is approximately the local score magnitude, i.e. a
*denoising-difficulty* measure -- how hard this residue is to place -- which is
conformational tolerance, not a potential over basins. If so, ProteinEBM and
PROTEUS are two near-prior-art instances aimed at **outcome 1**, neither having
computed the per-residue number
([[outcome-one-has-published-near-prior-art-that-does-not-supersede-it-and-the-paper-is-an-instance-of-the-failure-our-protocol-was-registered-to-catch]]).

**That is the first argument for outcome 2 over outcome 1 on grounds other than
the ranking**: named terms over named geometry is available to a 6,432-parameter
rule with a two-layer `phi_e` and not to an 85M-parameter network.

## The split-statistic problem, three instances in one day and the real case for conditioning

    Rosetta vs ProteinEBM   top-1 0.899 > 0.862, mean Spearman 0.757 < 0.815
    their seven features    lost on median, won pooled
    our narrow-band gate    read differently before it was tightened to
                            beat oracle_scale

**Win on one statistic, lose on the other**, three times, in three projects, and
in each the honest summary depends on which is quoted. That is a far stronger
case for the conditional form than tidiness: it is the form under which all
three of today's disagreements have exactly one answer.

## And one number in the PROTEUS read is quotable only as benchmark x comparator

The two sessions' reads diverged on "open/closed AUROC" and both were right:

    OC23, n = 23   vs monostate 0.808   vs ATLAS rigid 0.776
    OC85, n = 21   vs monostate 0.902   vs ATLAS rigid 0.872

A bare "open/closed AUROC" is ambiguous across four cells spanning 0.776 to
0.902. **Flag on our own figures**: `OC85` reporting n = 21 does not match its
name and may be a transcription slip in a delegated read.

## supports

- [[three-outcomes-a-protein-scientist-could-use-and-the-test-each-has-to-pass]]
