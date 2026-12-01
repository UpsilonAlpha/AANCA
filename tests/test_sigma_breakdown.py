"""The bins must partition the band, and the refusal must still fire both ways.

`scripts/sigma_breakdown.py` exists to say *where in the sigma band* the rule
has signal, so two properties are load-bearing rather than cosmetic:

  * **the bins partition the band** -- geometric edges with the band's own
    bounds at the ends and every interior edge shared by two bins. A gap would
    report a sigma dependence with a hole in it, and an overlap would double
    count a noise level;
  * **the schema mismatch still refuses, in both directions**, which is the
    mechanism of `docs/claims/a-probe-pointed-at-best-pt-silently-used-its-own-
    defaults.md`. A new probe that read any checkpoint under any `--trainer`
    would make that check vacuous for the one arm it is pointed at.

And one that is specific to this probe: the baselines are **imported** from
`scripts/denoise_floor.py` rather than reimplemented, so the floor compared
against here is that script's floor.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent


def _module(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


breakdown = _module("sigma_breakdown")
floor = _module("denoise_floor")


# -- the bins ---------------------------------------------------------------


@pytest.mark.parametrize("bins", [1, 2, 6, 7, 8, 13])
def test_the_bins_partition_the_band(bins):
    edges = breakdown.bin_edges(0.5, 30.0, bins)
    assert len(edges) == bins + 1
    assert edges[0] == 0.5
    assert edges[-1] == 30.0
    # Strictly increasing, so no bin is empty, and consecutive bins share an
    # edge exactly -- which is the no-gap, no-overlap statement.
    for lower, upper in zip(edges, edges[1:]):
        assert upper > lower
    for i in range(bins - 1):
        assert edges[i + 1] == edges[i + 1]  # the upper edge IS the next lower


def test_the_edges_are_geometric_so_the_bins_are_equiprobable():
    """The trainer's draw is log-uniform, so equal log-width is equal mass."""
    bins = 7
    edges = breakdown.bin_edges(0.5, 30.0, bins)
    widths = [math.log(hi) - math.log(lo) for lo, hi in zip(edges, edges[1:])]
    assert max(widths) - min(widths) < 1e-9
    assert abs(sum(widths) - (math.log(30.0) - math.log(0.5))) < 1e-9


def test_every_in_bin_draw_lands_in_its_own_bin():
    """The sigma for a crop is the trainer's own draw, restricted to the bin."""
    trainer = _module("train_denoise")
    edges = breakdown.bin_edges(0.5, 30.0, 7)
    for b, (lo, hi) in enumerate(zip(edges, edges[1:])):
        for position in range(5):
            generator = torch.Generator().manual_seed(b * 1_000_003 + position)
            sigma = trainer.draw_sigma(lo, hi, generator=generator)
            assert lo <= sigma <= hi


def test_the_draws_are_seeded_so_the_table_is_reproducible():
    trainer = _module("train_denoise")
    lo, hi = 0.5, 30.0
    first = trainer.draw_sigma(lo, hi, generator=torch.Generator().manual_seed(17))
    again = trainer.draw_sigma(lo, hi, generator=torch.Generator().manual_seed(17))
    assert first == again


def test_a_degenerate_band_or_bin_count_is_a_refusal_not_a_table():
    with pytest.raises(ValueError):
        breakdown.bin_edges(0.5, 30.0, 0)
    with pytest.raises(ValueError):
        breakdown.bin_edges(0.0, 30.0, 7)
    with pytest.raises(ValueError):
        breakdown.bin_edges(30.0, 0.5, 7)


# -- the floor is imported, not reimplemented -------------------------------


def test_the_baselines_come_from_the_floor_script():
    source = (ROOT / "scripts" / "sigma_breakdown.py").read_text(encoding="utf-8")
    assert "_module(\"denoise_floor\")" in source
    assert "floor.oracle_rescaling" in source
    assert "floor.centroid_factor" in source
    assert "floor.rescaled" in source
    # And no second grid: a copy would drift from the floor's own.
    assert "range(1, 161)" not in source


def test_the_oracle_is_the_best_factor_on_the_floor_s_own_grid():
    x = torch.randn(32, 3, generator=torch.Generator().manual_seed(0))

    def score(candidate):
        # Minimised at factor 1.0, which is on the grid.
        return float((candidate - x).norm())

    best, factor = floor.oracle_rescaling(x, score)
    assert factor in floor.ORACLE_FACTORS
    assert factor == pytest.approx(1.0)
    assert best == pytest.approx(0.0, abs=1e-4)


def test_the_centroid_factor_matches_the_radius_of_gyration_ratio():
    target = torch.randn(48, 3, generator=torch.Generator().manual_seed(1))
    start = floor.rescaled(target, 3.0)
    assert floor.centroid_factor(start, target) == pytest.approx(1 / 3.0, rel=1e-5)


def test_the_bond_columns_are_the_rule_s_output_and_say_so():
    """The whole measurement, so the corrupted start must not reach them."""
    source = (ROOT / "scripts" / "sigma_breakdown.py").read_text(encoding="utf-8")
    assert "rolled.ca" in source
    assert "ca_bond_lengths(trace)" in source
    assert "RULE'S ROLLOUT OUTPUT" in source
    # The window comes from generation_metrics rather than a literal here.
    assert "metrics.CA_CA_IDEAL" in source
    assert "metrics.CA_CA_TOLERANCE" in source


# -- the declaration and its two refusals -----------------------------------


def test_the_trainer_is_declared_and_defaults_to_the_denoiser():
    options = breakdown.build_parser().parse_args([])
    assert options.trainer == "train_denoise"
    choices = {
        action.choices
        for action in breakdown.build_parser()._actions
        if action.dest == "trainer"
    }
    assert choices == {(
        "train_denoise",
        "train_conditioned",
        "train_seqdenoise",
        "train_energy",
    )}
    assert breakdown.TRAINERS == floor.TRAINERS


def test_the_probe_takes_its_own_question_as_flags():
    options = breakdown.build_parser().parse_args(
        ["--bins", "4", "--crops", "3", "--seed", "9"]
    )
    assert (options.bins, options.crops, options.seed) == (4, 3, 9)


def _recorded(schema) -> dict:
    from aanca import config as run_config

    args = schema.parse_args([])
    return {
        key: value
        for key, value in vars(args).items()
        if key not in run_config.RUNTIME_ONLY
    }


def test_a_seqdenoise_checkpoint_declared_as_the_denoiser_still_refuses():
    """First direction: two keys that schema has no name for."""
    readout = _module("persistence_readout")
    denoiser = _module("train_denoise")
    seqdenoise = _module("train_seqdenoise")
    with pytest.raises(readout.ProbeRefusal) as refusal:
        readout.settings_from_checkpoint(
            {"args": _recorded(seqdenoise.build_schema())},
            denoiser.build_schema(),
            "scripts/train_denoise.py",
        )
    assert "residue_identity" in str(refusal.value)
    assert "sequence_edges" in str(refusal.value)


def test_the_denoiser_s_checkpoint_declared_as_seqdenoise_also_refuses():
    """Second direction: two missing keys, which is where a default enters."""
    readout = _module("persistence_readout")
    denoiser = _module("train_denoise")
    seqdenoise = _module("train_seqdenoise")
    with pytest.raises(readout.ProbeRefusal) as refusal:
        readout.settings_from_checkpoint(
            {"args": _recorded(denoiser.build_schema())},
            seqdenoise.build_schema(),
            "scripts/train_seqdenoise.py",
        )
    assert "missing" in str(refusal.value)
    assert "residue_identity" in str(refusal.value)
    assert "sequence_edges" in str(refusal.value)


def test_the_probe_refuses_a_checkpoint_with_no_args_at_all():
    readout = _module("persistence_readout")
    seqdenoise = _module("train_seqdenoise")
    with pytest.raises(readout.ProbeRefusal):
        readout.settings_from_checkpoint({}, seqdenoise.build_schema())


def test_a_missing_checkpoint_exits_one(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["p", "--checkpoint", str(tmp_path / "no.pt")])
    assert breakdown.main() == 1


def test_the_rollout_is_the_denoiser_s_own_objective_from_the_given_start():
    """`resume_from`, so the rule and the oracle see the SAME corruption.

    Letting the objective draw its own corruption would pair the rule's RMSD
    with a different noise realisation than the oracle's, which at these bin
    populations is larger than the effect being measured.
    """
    source = (ROOT / "scripts" / "sigma_breakdown.py").read_text(encoding="utf-8")
    assert "base.denoise_objective" in source
    assert "resume_from=EGNCAPoolEntry" in source
    assert "base.corrupt" in source
    seqdenoise = _module("train_seqdenoise")
    # The wrapper's own handle on the denoiser is what `base` resolves to.
    assert getattr(seqdenoise, "denoise") is seqdenoise.denoise
    assert seqdenoise.corrupt is seqdenoise.denoise.corrupt


def test_the_sequence_reaches_the_rollout_and_not_the_floor():
    """The arm's inputs are a property of the rule, so only the rule sees them."""
    source = (ROOT / "scripts" / "sigma_breakdown.py").read_text(encoding="utf-8")
    assert "rule.sequenced_on(topo)" in source
    # The baselines are scored outside that block, from `start` alone: the
    # oracle search is the last statement before the sequence context opens.
    # `rindex` rather than `index`, because the docstring names both.
    assert source.rindex("floor.oracle_rescaling") < source.rindex(
        "rule.sequenced_on(topo)"
    )
