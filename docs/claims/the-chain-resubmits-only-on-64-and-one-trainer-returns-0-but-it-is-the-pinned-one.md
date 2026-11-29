---
type: observation
status: supported
evidence: ours
sources: [train_egnca.py, train_growth.py, train_conditioned.py]
---

# Four trainers honour the resubmission contract and one breaks it, and the one that breaks it is digest-pinned, so the fix is a submission rule rather than an edit

`scripts/bunya_train.slurm` resubmits a segment **if and only if the trainer
exits 64**. 0 means finished; anything else is a crash and stops the chain so a
human reads the log. So a trainer that stops on its time budget and returns 0
ends its own chain silently, with the run truncated and the `.out` saying
`train exit : 0`.

## Who honours it, read 30 Nov

    train_conditioned.py   64 on time, 0 on stop file     correct
    train_denoise.py       64 on time, 0 on stop file     correct
    train.py               64 on either                   correct, see below
    train_growth.py        64 on either                   correct, see below
    train_hole.py          64 on either                   correct, see below
    train_egnca.py         0 on BOTH                      BROKEN

**`64` on the stop file is not a second defect.** `train_growth.py`, `train.py`
and `train_hole.py` return `ckpt.UNFINISHED` (= 64) for a deliberate stop as
well, and `scripts/bunya_train.slurm:202` re-checks `runs/$TAG/STOP` *after*
seeing 64 and declines to resubmit when it exists. Two designs, both sound: the
denoiser decides in Python, the growth chain decides in the shell. The shell
path has already been bitten once and repaired -- `--section=g15_both` left
`TAG` at its fallback, so the stop file was looked for in the wrong directory
and a deliberately stopped run was resubmitted -- and the fix now reads both
`--tag`/`--section` spellings and refuses to resubmit with no tag at all,
failing *closed*.

## Why `train_egnca.py` is not being fixed

`tests/test_conditioned.py` pins SHA-256 digests of exactly four files --
`scripts/train_denoise.py`, `scripts/train_egnca.py`, `src/aanca/egnca.py`,
`configs/egnca.toml` -- over newline-normalised text. They are **quoted
results**: the digest is what makes "the port's numbers came from this file" a
checkable statement rather than a claim. Editing the file to fix the exit code
would trade that guarantee for a defect that can only fire on a *resubmission*
of a port arm.

**And the defect cannot fire on how this project actually submits.**
`scripts/bunya_submit.sh` defaults to `AANCA_WALL=24:00:00`, and every arm run
here has finished inside one segment with hours to spare -- the fold-class arm
took `01:57:08` of its 24 h. A segment that never runs out of time never
reaches the broken return. So the operational rule is enough:

**A port arm (`AANCA_ENTRY=scripts/train_egnca.py`) must be submitted with a
wall time that covers the whole run in one segment, because its chain will not
resubmit.** This matters for exactly one piece of pending work -- a second seed
for the port, which
[[no-growth-arm-has-been-run-twice-so-no-difference-has-an-error-bar]] says no
arm has yet had.

The alternative was to move the decision into `scripts/bunya_train.slurm`, which
is not pinned, and have it compare the last `update` in `runs/$TAG/history.json`
against the configured `updates`. **Rejected, and recorded so it is not
relitigated**: the shell would have to parse a config section to learn
`updates`, and a chain that second-guesses the exit code destroys the thing that
makes 64 mean anything. A contract with an override is not a contract.

## supports

- [[a-probe-pointed-at-best-pt-silently-used-its-own-defaults]]
