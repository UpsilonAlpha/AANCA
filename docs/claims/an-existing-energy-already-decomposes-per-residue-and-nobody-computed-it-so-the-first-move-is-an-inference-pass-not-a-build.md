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

## The weights are released, so the gate clears -- and v2 withdraws one of the numbers above

Relayed by the other session, repository not inspected here.

    repo         github.com/jproney/ProteinEBM, pushed 2026-11-17,
                 inference and scoring code, not training only
    checkpoint   model_6_expert_frozen_1m_md.pt, 451 MB, README-labelled
                 "ProteinEBM-x from the paper" and recommended for scoring
    decoys       5.18 GB from IPD UW; 50/50 split in-repo (66/67), plus
                 strict_test_set.txt with 20 hard CATH targets
    reusable     tmscore.txt, rmsd.txt, rosettascore.txt published, so the
                 Rosetta baseline need not be regenerated
    cost         their 3x penalty is for energy-GRADIENT scores; a per-residue
                 readout needs only the forward r^(i), one pass, no backward
    to check     t is pinned at 0.05 in v2; whether noise is added at nominal
                 t or only the time embedding is set changes per-residue
                 values -- read proteinebm_diffusion.ipynb first

**Licence is the obstacle and it is not cosmetic.** Weights declare MIT on
HuggingFace; **the GitHub repository carries no licence**, so the code is
formally all-rights-reserved. Nothing built on it may be published without
writing to the authors first. The readout can be computed; it cannot be
published on the current footing.

### v2 supersedes the numbers in the first section, and one of them was ours to retract

v2 (2026-03-13) raises the decoy Spearman to **0.838** (p = .0005), and
**the top-1 split is gone**: 0.905 against Rosetta's 0.899, p = 0.46, not
significant. The first section's `top-1 0.899 > 0.862, mean Spearman
0.757 < 0.815` was read from v1.

Also in v2 and bearing on outcome 2's space: **Fig S5 filters 500 Boltzgen
designs by energy, ROC AUC 0.952 for pTM > 0.7 and 0.889 for refolding RMSD
< 2** -- per-design throughout, but the nearest published thing to the design
use case.

### And the three-instance split-statistic claim collapses to two non-independent ones

The section above counts three instances of a comparison winning on one
statistic and losing on the other, and **that count was argued from here** as
grounds for leading the other project's write-up with it. It does not hold.

  * **Rosetta vs ProteinEBM is withdrawn**: v2's top-1 is n.s., so that row was
    never two statistics disagreeing -- it was a model not yet trained to where
    they agree, read in a superseded version.
  * The remaining two -- their seven-feature baseline, our narrow-band gate --
    are separate experiments on separate architectures, but **the sample is not
    independent**: both were noticed by two sessions in daily conversation, so
    "recurs often enough to warrant conditioning by default" is unsupported as
    a **frequency** claim.

**What survives untouched is the normative argument, which never needed
instances.** If two marginal statistics *can* disagree, one conditional number
is the better form whether that happens often or rarely, because it removes the
choice of which to quote. So the method stands on its merits and must not be
presented as an empirical finding with instances behind it
([[seven-geometric-features-beat-their-latent-reader-so-the-naive-baseline-is-unconditional-here]]).

A promotion argued from a count, where the count came from a stale source and
the remaining sample was not independent. The reasoning was sound and the
premise was not, which is the day's sixth instance of that shape and the second
caused by a stale source.

### The readout tests a premise shared by both projects, so it is not one project's branch

If ProteinEBM's per-residue residual carries real tolerance signal, that
establishes **per-residue decomposability implies per-residue meaning** -- the
assumption under this project's outcomes 1 and 2 *and* under the other
project's per-residue sidechain term. A positive result supports both
programmes; a negative result costs both the same premise.

So although the deliverable it most resembles is outcome 1 here, whichever
session runs it, both learn the same thing. **The licence gate binds at
publication and not at computation**, so it delays nothing except saying so.
