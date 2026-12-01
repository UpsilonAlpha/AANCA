"""WHERE IN THE NOISE BAND does the rule have signal? The floor, per sigma bin.

    .venv/Scripts/python.exe scripts/sigma_breakdown.py --trainer train_seqdenoise \
        --checkpoint runs/seqgen/best.pt

**`scripts/train_denoise.py` draws sigma log-uniformly from [0.5, 30] A and
reports ONE held-out `rmsd` averaged over the whole band, and
`scripts/denoise_floor.py` reports ONE `oracle_scale` at ONE sigma.** Neither
number can be read as a statement about the rule's competence, because the two
ends of that band are two different tasks:

  * **At sigma 30** the structure is gone. The corrupted cloud's radius is set
    by the noise and not by the protein, so the only recoverable property of
    the target is its size -- and a size is exactly what the radial floor
    already has. A rule whose whole advantage over `oracle_scale` sits here has
    learned a size correction.
  * **At sigma 0.5** the chain is nearly native: neighbours are still
    neighbours, the virtual bond is within a fraction of an Angstrom, and local
    geometry is intact and *informative*. A rule whose advantage sits here has
    learned local geometry.

**Those two imply opposite designs for the next arm**, and a single average
over the band cannot distinguish them, so this probe bins the band and reports
the floor and the rule inside each bin. The headline column is
**`rule - oracle`**: the rule's RMSD minus the best radial rescaling *at that
noise level*, which is the angular content the rule supplies there. Negative
means the rule beats every pure rescaling in that bin. Positive means it does
not, and the bin says where.

**And there is a second reason the split is the measurement rather than a
refinement of it.**
`docs/claims/the-rule-cannot-prefer-a-hand-but-that-is-not-why-there-is-no-
secondary-structure.md` records that the rule commutes with reflection and the
distance loss is reflection-invariant, so handedness can only be *inherited
from the input* and never created. At large sigma there is no hand and no local
geometry left in the input to inherit; at small sigma there is. So local signal,
if the rule has any, is constrained to show up in the small-sigma bins, and a
profile that is flat across sigma is the surprising outcome here rather than the
expected one.

**The bins partition the run's own band**, read out of the checkpoint rather
than assumed: the edges are geometric over `[sigma_min, sigma_max]`, the upper
edge of each bin is the lower edge of the next, and the sigma for a crop in a
bin is drawn by the trainer's own :func:`draw_sigma` restricted to that bin. So
the union of the bins is the trainer's own log-uniform draw, re-sorted, and not
a different corruption schedule.

**The same crops in every bin**, which is the design decision that makes the
columns comparable across sigma: a bin-to-bin difference is a difference in
noise level and never in which proteins happened to land where. With 16
held-out crops and 7 bins, the alternative would put a different handful of
proteins at each noise level and the sigma dependence would be unreadable.

**The virtual bond is reported per bin as well**, because it is the quantity
this project has registered as the one the old input could not represent
(`docs/claims/the-generation-arm-received-no-information-that-differs-between-
targets.md`): mean CA-CA over consecutive residues of the rule's *output*, and
the fraction outside 3.80 +/- 0.10 A, through
`scripts/generation_metrics.py`'s own `ca_bond_lengths` and its own window
constants. **Whether the bond is recovered at small sigma but not at large is
exactly the shape this probe is asking about** -- a bond learned only where the
corrupted chain already has one is a smoothing, and a bond learned at sigma 30
is a rule that knows which residue follows which.

HOW THE DRAWS ARE SEEDED. One `torch.Generator` per (bin, crop position),
seeded `--seed * 7_919 + bin_index * 1_000_003 + position`, used first for the
in-bin :func:`draw_sigma` and then for the corruption, in that order. The crop
itself comes from a `random.Random(--seed * 7_919 + position)` -- the same
expression `scripts/denoise_floor.py` uses, so the crops are that script's
crops at the same `--seed` and `--crops`, and the `start` column here is
comparable with the one there. The bin term is a distinct multiplier so that no
(bin, position) pair collides with another, and the whole table is a function
of `--seed`, `--bins` and `--crops` alone.

THE BASELINES ARE NOT REIMPLEMENTED. `centroid`, `oracle_scale` and the factor
grid are imported from `scripts/denoise_floor.py` (`centroid_factor`,
`oracle_rescaling`, `rescaled`, `ORACLE_FACTORS`), so the floor this probe
compares against *is* that script's floor and a change to one moves both. The
rule's rollout is the **named arm's own** objective -- `--trainer`'s `install()`
is called, so a wrapping trainer's dynamics reach the rollout -- entered through
the denoiser's documented `resume_from` path so that the rule starts from the
**same** corrupted coordinates the baselines were computed on; letting the
objective draw its own corruption would pair the rule's RMSD with a different
noise realisation than the oracle's, and at these bin populations that
difference is larger than the effect being measured.

**THE ROLLOUT IS THE ARM'S AND THE METRIC IS NOT.** These are two decisions and
conflating them breaks the probe in one direction or the other, so they are
separated explicitly in :func:`main` and the comment there is part of the fix.
An arm must be rolled out as itself, or the table measures a model nobody
trained. And every arm must be *scored* by one yardstick, or `rule - oracle`
stops being comparable between arms -- which is the entire reason the column
exists. So: `install()` the named trainer, then compute `start`, `centroid`,
`oracle_scale`, `rule` and the bond columns from the rolled-out coordinates with
this file's own `score()` and `scripts/generation_metrics.py`'s own
`ca_bond_lengths`. Nothing off the objective's `terms` is a column; the two
numbers read off it are printed at the bottom as cross-checks.

**`--trainer` IS DECLARED AND NEVER DETECTED**, and the schema mismatch
refuses in both directions, for the reason recorded in
`docs/claims/a-probe-pointed-at-best-pt-silently-used-its-own-defaults.md`:
a seqdenoise checkpoint declared as `train_denoise` records `residue_identity`
and `sequence_edges`, two settings that schema has no name for, and a
`train_denoise` checkpoint declared as `train_seqdenoise` is *missing* both,
which is where a silent default would enter. Sniffing the trainer out of the
recorded keys would make every checkpoint readable and the check vacuous.

Under `--trainer train_seqdenoise` the rollout runs inside
`rule.sequenced_on(topo)`, because `SeqCondEGNCARule` raises rather than
quietly supplying all-ones nodes and a rollout with the sequence unset would be
a measurement of a different model. Under `--trainer train_conditioned` it runs
on the learned **unconditional** row, which is `scripts/prior_fixed_point.py`'s
default and the registered comparison; this probe takes no `--label`, because
the question here is about sigma and a class would be a second axis.

`n` and `diverged` are printed per bin and before the other columns, this
project's standing rule: the rule is unbounded, and a mean over the crops that
stayed finite in the hardest bin would be the best-looking row in the table.

Nothing in this docstring is an expected value.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import statistics
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from aanca.egnca import EGNCAPoolEntry, ca_positions, with_ca_positions  # noqa: E402
from aanca.fape import backbone_rmsd_on  # noqa: E402

#: The trainers whose checkpoints this probe can honour. The same closed set
#: `scripts/denoise_floor.py` and `scripts/prior_fixed_point.py` carry, for the
#: same reason: the schema is a declaration and not a guess. Only *denoising*
#: trainers belong here -- a trainer wrapping `scripts/train_egnca.py` has no
#: `corrupt` and no sigma band, so there is no band of this shape to bin.
#: ``train_energy`` is here because the rollout it measures IS a rollout of this
#: shape -- see :data:`LOSS_ONLY_SWITCHES` and the ROLLOUT/METRIC split in
#: :func:`main` for which half of that trainer the probe enters and which half
#: it refuses to let anywhere near the columns.
TRAINERS = (
    "train_denoise",
    "train_conditioned",
    "train_seqdenoise",
    "train_energy",
)

#: **Keys an arm's `objective_kwargs` carries that choose a LOSS and define no
#: rollout**, forced off here so that the installed objective is entered on its
#: rollout path.
#:
#: `score_matching = True` is `scripts/train_energy.py`'s: it prices **one**
#: step against ``(x_clean - x_noisy) / sigma**2`` and *refuses* `resume_from`
#: outright, because a score target needs a sigma and a pool entry carries none.
#: There is therefore no multi-step trajectory on that path for this probe to
#: bin. That trainer's own `rmsd`, `start`, `anchor`, `window` and `move`
#: readouts are obtained by doing exactly what this constant does -- turning the
#: switch off and entering the denoiser's rollout from the same corrupted start
#: -- so forcing it off is not a workaround around the arm, it is *naming the
#: arm's own readout path*. Turning it off is what makes an energy checkpoint
#: measurable at all; what makes the number comparable is the METRIC half of the
#: split in :func:`main`, which is a separate statement.
LOSS_ONLY_SWITCHES = {"score_matching": False}

#: What the bond columns are read AGAINST: `scripts/generation_metrics.py
#: --natural` over 40 natural structures. Printed in the header rather than
#: compared to in code, because the comparison is the reader's -- 0.0076 is not
#: zero, so a rule at a few percent outliers is near natural and a rule at 1.00
#: has not represented the bond at all.
NATURAL_CA_CA = 3.803
NATURAL_CA_CA_SD = 0.043
NATURAL_OUTLIER_FRACTION = 0.0076


def _module(name: str):
    """A `scripts/` file as a module -- `scripts/` is not a package."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


def bin_edges(sigma_min: float, sigma_max: float, bins: int) -> list[float]:
    """``bins + 1`` geometric edges over ``[sigma_min, sigma_max]``.

    Geometric and not linear because the trainer's own draw is log-uniform, so
    these bins are equiprobable under it and the band is partitioned in the
    coordinate it was swept in. The first and last edges are the band's own
    bounds exactly, and every interior edge is shared by two bins, so the bins
    partition the band with no gap and no overlap -- which
    `tests/test_sigma_breakdown.py` asserts, because a probe whose bins left a
    gap would report a sigma dependence with a hole in it.
    """
    if bins < 1:
        raise ValueError(f"bins must be at least 1, got {bins}")
    if sigma_min <= 0 or sigma_max <= sigma_min:
        raise ValueError(
            f"a geometric partition needs 0 < sigma_min < sigma_max, got "
            f"[{sigma_min}, {sigma_max}]"
        )
    lo, hi = math.log(sigma_min), math.log(sigma_max)
    edges = [math.exp(lo + (hi - lo) * i / bins) for i in range(bins + 1)]
    edges[0], edges[-1] = float(sigma_min), float(sigma_max)
    return edges


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="runs/seqgen/best.pt")
    p.add_argument(
        "--bins",
        type=int,
        default=7,
        help="geometric bins over the run's own [sigma_min, sigma_max]",
    )
    p.add_argument(
        "--crops",
        type=int,
        default=8,
        help="crops PER BIN, the same crops in every bin",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", default=None)
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--trainer",
        default="train_denoise",
        choices=TRAINERS,
        help=(
            "which trainer's schema the checkpoint is checked against, and "
            "whose build_rule builds the rule. DECLARED, never detected"
        ),
    )
    return p


def main() -> int:
    options = build_parser().parse_args()
    probe = _module("persistence_readout")
    floor = _module("denoise_floor")
    metrics = _module("generation_metrics")
    trainer = _module(options.trainer)

    # ------------------------------------------------------------------
    # TWO THINGS ARE DECIDED HERE AND THEY ARE NOT THE SAME DECISION.
    # The next person will re-conflate them, so they are separated in code
    # and the separation is the comment.
    #
    # (1) THE ROLLOUT MUST BE THE ARM'S OWN. A wrapping trainer does not
    #     define its dynamics by being imported: it defines them in
    #     `install()`, which replaces `denoise_objective` (and the kwargs
    #     that reach it) on the denoiser module. A probe that reads
    #     `base.denoise_objective` without calling `install()` measures
    #     whatever the LAST import happened to leave there -- for
    #     `train_energy` that is the denoiser's own objective, entered with
    #     the denoiser's own kwargs, so the arm's `sequenced_on` wrapper and
    #     its two extra keys never reach the rollout. Install first, then
    #     read. An arm is rolled out as itself or it is not measured.
    #
    # (2) THE METRIC MUST NOT BE THE ARM'S OWN. `rule - oracle` exists to be
    #     compared BETWEEN arms, and a column computed by each arm's own
    #     objective is a column of different quantities with one heading.
    #     So `start`, `centroid`, `oracle_scale`, `rule` and the bond
    #     columns below are all computed from the rolled-out coordinates by
    #     THIS file's `score()` and by `scripts/generation_metrics.py`'s
    #     `ca_bond_lengths` -- one yardstick, applied to whatever each arm's
    #     rollout produced. Nothing off `terms` enters the table; the two
    #     numbers that are read off it (`start_rmsd`, `rmsd`) are printed at
    #     the bottom as a CROSS-CHECK against the probe's own and are not
    #     columns.
    #
    # (1) and (2) pull in opposite directions and both are load-bearing: (1)
    # alone would let each arm score itself, (2) alone would score every arm
    # as the MVP.
    # ------------------------------------------------------------------
    installed = hasattr(trainer, "install")
    if installed:
        trainer.install()
    #: The denoiser underneath whichever wrapper was named. Both wrappers hold
    #: it as `denoise`; after `install()` above, the objective and kwargs read
    #: off it are the WRAPPER's, which is the point of reading them here rather
    #: than opening a fourth code path.
    base = getattr(trainer, "denoise", trainer)
    device = torch.device(options.device)

    path = Path(options.checkpoint)
    if not path.exists():
        print(f"no checkpoint at {path}", file=sys.stderr)
        return 1
    state = torch.load(path, map_location="cpu", weights_only=False)

    try:
        args = probe.settings_from_checkpoint(
            state, trainer.build_schema(), f"scripts/{options.trainer}.py"
        )
        rule = probe.load_rule(state, args, trainer, device)
        dataset, catalogue, eval_indices = probe.held_out(state, args, trainer, device)
    except probe.ProbeRefusal as refusal:
        print(f"REFUSED: {refusal}", file=sys.stderr)
        return 1

    try:
        edges = bin_edges(args.sigma_min, args.sigma_max, options.bins)
    except ValueError as problem:
        print(f"REFUSED: {problem}", file=sys.stderr)
        return 1

    conditioned = options.trainer == "train_conditioned"
    row = None
    if conditioned:
        from aanca.conditioned import UNCONDITIONAL, class_name

        row = UNCONDITIONAL
        row_name = class_name(row)
    sequenced = hasattr(rule, "sequenced_on")

    # ROLLOUT, half (1): the installed arm's kwargs, with the loss-only
    # switches forced off so the installed objective is entered on its rollout
    # path. See :data:`LOSS_ONLY_SWITCHES`.
    kwargs = base.objective_kwargs(args)
    forced = {k: v for k, v in LOSS_ONLY_SWITCHES.items() if k in kwargs}
    kwargs = kwargs | forced
    rollout_note = (
        "the arm's own objective, after its install()"
        if installed
        else "the denoiser's own objective (this trainer installs nothing)"
    )
    if forced:
        forced_note = ", ".join(f"{k}={v}" for k, v in forced.items())
        rollout_note += f", entered with {forced_note} (loss-only switch)"
    params = sum(p.numel() for p in rule.parameters())
    lo_hi = " ".join(f"{e:.3f}" for e in edges)
    print(
        f"checkpoint  {path}  update {state.get('update')}  params {params}\n"
        f"trainer     scripts/{options.trainer}.py  (declared, not detected)\n"
        f"rollout     {rollout_note}\n"
        "metric      THIS probe's own geometry for every column, every arm: "
        "one yardstick\n"
        + (f"label       {row_name} (row {row}), the registered row\n" if conditioned else "")
        + (
            "sequence    rolled out inside rule.sequenced_on(topo)\n"
            if sequenced
            else ""
        )
        + f"recorded    sigma band [{args.sigma_min:g}, {args.sigma_max:g}] A  "
        f"steps {args.steps}  context_fraction {args.context_fraction}  "
        f"native_edges {args.native_edges}  k {args.k}  cutoff {args.cutoff}\n"
        f"bins        {options.bins} geometric, edges  {lo_hi}\n"
        f"crops       {options.crops} per bin, the SAME crops in every bin, "
        f"from the run's own held-out split of {len(eval_indices)}\n"
        f"bond window {metrics.CA_CA_IDEAL:.2f} +/- {metrics.CA_CA_TOLERANCE:.2f} A, "
        "counted on the RULE'S ROLLOUT OUTPUT and never on the corrupted start\n"
        f"natural     CA-CA {NATURAL_CA_CA:.3f} A sd {NATURAL_CA_CA_SD:.3f}, "
        f"outlier fraction {NATURAL_OUTLIER_FRACTION:.4f}  "
        "(40 structures, scripts/generation_metrics.py --natural)\n"
    )

    # The crops, loaded once and reused across the bins. A crop is a draw from
    # the dataset's own rng, so loading it per bin would also re-draw it.
    crops = []
    for position in range(options.crops):
        index = eval_indices[position % len(eval_indices)]
        rng = random.Random(options.seed * 7_919 + position)
        try:
            topo, native, _crop, _used = dataset.load_crop(index, rng=rng)
        except Exception:
            continue
        if topo.n_residues < 3:
            continue
        crops.append((position, index, topo, native))
    if not crops:
        print("no crops loaded", file=sys.stderr)
        return 1

    window_lo = metrics.CA_CA_IDEAL - metrics.CA_CA_TOLERANCE
    window_hi = metrics.CA_CA_IDEAL + metrics.CA_CA_TOLERANCE

    rows = []
    for b in range(options.bins):
        lo, hi = edges[b], edges[b + 1]
        per_crop = []
        diverged = 0
        for position, index, topo, native in crops:
            generator = torch.Generator().manual_seed(
                options.seed * 7_919 + b * 1_000_003 + position
            )
            sigma = base.draw_sigma(lo, hi, generator=generator)
            ca = ca_positions(native, topo).detach().to(rule.dtype)
            corrupted = base.context_mask(
                topo.n_residues,
                args.context_fraction,
                generator=generator,
                device=native.device,
            ).logical_not()
            with torch.no_grad():
                start = base.corrupt(ca, sigma, corrupted, generator=generator)

            everything = torch.ones_like(corrupted)

            def score(x):
                placed = with_ca_positions(native, x, topo)
                return float(
                    backbone_rmsd_on(placed, native, topo, everything, corrupted)
                )

            start_rmsd = score(start)
            centroid = score(floor.rescaled(start, floor.centroid_factor(start, ca)))
            oracle, oracle_factor = floor.oracle_rescaling(start, score)

            # The rule, from the SAME `start`: `resume_from` is the objective's
            # own documented path for a state it did not corrupt itself.
            sequence = rule.sequenced_on(topo) if sequenced else nullcontext()
            condition = rule.conditioned_on(row) if conditioned else nullcontext()
            with torch.no_grad(), sequence, condition:
                hidden = rule.initial_hidden(
                    topo.n_residues, device=native.device, dtype=rule.dtype
                )
                terms, rolled = base.denoise_objective(
                    rule,
                    native,
                    topo,
                    steps=args.steps,
                    resume_from=EGNCAPoolEntry(
                        ca=start, hidden=hidden, damaged=corrupted
                    ),
                    **kwargs,
                )
            # METRIC, half (2). Divergence is decided on the ROLLED
            # COORDINATES and not on `terms` -- `terms.total` is the arm's own
            # loss (the energy arm's is a dimensionless score residual), so a
            # finiteness test on it is a different test per arm, and
            # `terms.rmsd` is `None` by the denoiser's contract on a path this
            # probe does not take. `rolled.ca` is the same object in every arm.
            if not bool(torch.isfinite(rolled.ca).all()):
                diverged += 1
                continue

            # ...and so is `rule`: scored by THIS file's `score()`, the same
            # call that produced `start`, `centroid` and `oracle_scale` above,
            # rather than read off `terms.rmsd`. It was read off `terms.rmsd`
            # before; the objective's own number is kept below as a cross-check.
            rule_rmsd = score(rolled.ca)

            trace = rolled.ca.detach().cpu().numpy()
            bonds = metrics.ca_bond_lengths(trace)
            per_crop.append(
                {
                    "pdb_id": catalogue[index].pdb_id,
                    "n": int(topo.n_residues),
                    "sigma": sigma,
                    "start": start_rmsd,
                    "start_from_objective": terms.start_rmsd,
                    "centroid": centroid,
                    "oracle_scale": oracle,
                    "oracle_factor": oracle_factor,
                    "rule": rule_rmsd,
                    "rule_from_objective": terms.rmsd,
                    "angular": rule_rmsd - oracle,
                    "ca_ca_mean": float(bonds.mean()),
                    "ca_ca_outlier_fraction": float(
                        np.mean((bonds < window_lo) | (bonds > window_hi))
                    ),
                }
            )

        def mean(key):
            return statistics.mean(r[key] for r in per_crop) if per_crop else float("nan")

        rows.append(
            {
                "bin": b,
                "sigma_lo": lo,
                "sigma_hi": hi,
                "n": len(per_crop),
                "diverged": diverged,
                "sigma": mean("sigma"),
                "start": mean("start"),
                "centroid": mean("centroid"),
                "oracle_scale": mean("oracle_scale"),
                "rule": mean("rule"),
                "angular": mean("angular"),
                "ca_ca_mean": mean("ca_ca_mean"),
                "ca_ca_outlier_fraction": mean("ca_ca_outlier_fraction"),
                "crops": per_crop,
            }
        )

    print(
        "  bin  sigma band        n  div   sigma    start  centroid   oracle"
        "     rule  rule-oracle  out:CA-CA  out:outlier"
    )
    for r in rows:
        print(
            f"  {r['bin']:3d}  [{r['sigma_lo']:5.2f},{r['sigma_hi']:6.2f}] "
            f"{r['n']:4d} {r['diverged']:4d} {r['sigma']:7.3f} "
            f"{r['start']:8.3f} {r['centroid']:9.3f} {r['oracle_scale']:8.3f} "
            f"{r['rule']:8.3f} {r['angular']:12.3f} {r['ca_ca_mean']:10.3f} "
            f"{r['ca_ca_outlier_fraction']:12.4f}"
        )

    # The consistency check the floor script's `start` column exists for: the
    # objective's own `start_rmsd` is computed from the state handed to it, so a
    # disagreement here would mean the rule was not rolled out from the
    # coordinates the oracle was searched over.
    drift = max(
        (
            abs(c["start"] - c["start_from_objective"])
            for r in rows
            for c in r["crops"]
            if c["start_from_objective"] is not None
        ),
        default=float("nan"),
    )
    # The other half of the same check, and the one the METRIC split made
    # possible: `rule` is now the probe's own number, so the arm's objective's
    # `rmsd` is free to be compared against it. A non-zero difference means the
    # arm prices its rollout's output on geometry of its own, which is exactly
    # what must not reach a cross-arm column -- it is reported, not corrected.
    rule_drift = max(
        (
            abs(c["rule"] - c["rule_from_objective"])
            for r in rows
            for c in r["crops"]
            if c["rule_from_objective"] is not None
        ),
        default=float("nan"),
    )
    print(
        f"\n`start` here against the objective's own start_rmsd on the same "
        f"state: max |difference| {drift:.2e} A\n"
        f"`rule` here (THIS probe's geometry) against the installed objective's "
        f"own rmsd on the same rollout: max |difference| {rule_drift:.2e} A\n"
        "READ `rule-oracle` BIN BY BIN. It is the rule's RMSD minus the best "
        "radial rescaling at that noise level, so it is the angular content "
        "the rule supplies there; a rule at or above 0 in a bin has, in that "
        "bin, a size and no angles."
    )

    if options.json:
        Path(options.json).write_text(
            json.dumps(
                {
                    "checkpoint": str(path),
                    "update": state.get("update"),
                    "trainer": options.trainer,
                    "sigma_min": args.sigma_min,
                    "sigma_max": args.sigma_max,
                    "edges": edges,
                    "bins": options.bins,
                    "crops_per_bin": options.crops,
                    "seed": options.seed,
                    "steps": args.steps,
                    "ca_ca_window": [window_lo, window_hi],
                    "rows": rows,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
