---
type: observation
status: supported
evidence: ours
sources: [33876874]
checked: [33876874]
---

# The control settles 12 of 15 crops with the label never reaching the rule, and its readout 0a is an exact zero

Job 33876874, `configs/conditioned.toml` `[nolabel]`, `label_dropout = 1.0`,
one key from job 33834699 and nothing else. `COMPLETED`, exit `0:0`,
`01:57:33` on **bun159** -- the same node as 33834699, within 25 s of its
`01:57:08`. 20,000 of 20,000 updates. `sigma` **8.8985** and `start_rmsd`
**15.2051**, each single-valued and identical to both the conditioned arm's and
the refuted MVP's, so three arms are paired crop-for-crop.

## The instrument, against a known null

    READOUT 0a   mean 0.0000 A   min 0.0000   max 0.0000   over 12 pairs
                 alpha-vs-beta: nan over 0 pairs
    READOUT 0b   alpha nan (n 0)  beta nan (n 0)   ABSENT
    READOUT 5    unconditional -> irregular   8

An **exact** zero, which is the correct answer here and the first time 0a has
been read against a null: `effective_label` collapses every draw onto the
learned unconditional row, so the four samples at a position are one forward
computation. A non-zero would have been a leak in the dropout path. The
alpha-vs-beta subset is empty and 0b does not exist rather than being flat,
which is 0b's third reading.

## Bucket 1, at the registered numbers, on the unconditional row

    nolabel   n 15  diverged 0  converged 12      last_move median 0.0954
    cond      n 15  diverged 0  converged 14      last_move median 0.0969
    MVP       n 15  diverged 0  converged  2      last_move median 0.5379

0.1 A/step, 500-step cap. `best.pt` at update **9750**, 5,476 parameters. The
three that miss are 3V69 at 0.1420, 2PT6 at 0.1636 and 1A0U at 0.4234; the
twelve settle between 249 and 500 steps. **The median per-step displacement is
within 1.5 % of the conditioned arm's and 5.6x below the MVP's.**

## Bucket 2 and the objective

    axis                 MVP       cond      nolabel    natural
    rmsd (10-block mean) 9.157     9.045     8.978      --
    margin over oracle   1.1       1.16      1.224      --
    CA-CA mean           11.565    10.799    10.286     3.8027
    bond outliers        1.0000    0.9951    1.0000     0.0087
    clash rate           0.0111    0.0183    0.0117     0.0001
    pairwise TM          --        0.4413    0.5101     --

All eight samples are helix 0.0000, strand 0.0000, coil 1.0000, class
`irregular`. `denoise_floor.py` reads start 15.300 / centroid 11.194 /
`oracle_scale` **10.202** for the third arm running, which is correct because it
loads no weights and `sigma` is the same.

Six of the control's ten `rmsd` blocks fall below the MVP's own block minimum of
8.961, against two of the conditioned arm's.

**The clash rate is the one axis the label moved, and it moved it the wrong
way**: the control sits at 0.0117, on top of the MVP's 0.0111, while the
conditioned arm sits at 0.0183. One seed, so that is a direction and not a
size.

## RETRACTED 30 Nov: the clash reading

The section above calls the clash rate "the one axis the label moved, and it
moved it the wrong way", at 0.0117 for the control against 0.0183 for the
conditioned arm. **Withdraw that.** The objective these arms train on is
`pairwise_weight * anchor + pairwise_window_weight * window` and nothing else,
so clash is not a held quantity in any of them
([[the-live-objective-carries-no-bond-and-no-clash-term]]). A difference between
arms on an unconstrained coordinate is drift, not a direction, and the same
applies to the bond-outlier and CA-CA rows of the Bucket 2 table.

Everything else in this note stands: the exact zero at readout 0a, 0b absent
rather than flat, and 12 of 15 at the registered threshold are all measurements
of quantities the arm was built to read.


## supports

- [[the-constant-edge-feature-and-not-the-fold-class-is-what-gave-the-map-a-fixed-point]]
