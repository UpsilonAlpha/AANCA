"""THE LOCAL ENERGY ARM: the displacement is -grad E, and the loss is score matching.

    .venv/Scripts/python.exe scripts/train_energy.py configs/energy.toml --section energy
    .venv/Scripts/python.exe scripts/train_energy.py configs/energy.toml --list-sections
    .venv/Scripts/python.exe scripts/train_energy.py configs/energy.toml --section energy --diff seqgen_pairwise

**TWO THINGS CHANGE AND THEY CHANGE TOGETHER**, which is why they are one arm
and not two.

  * **The field.** :class:`~aanca.localenergy.LocalEnergyEGNCARule` reads a
    scalar ``e_i`` off residue ``i``'s bounded neighbourhood, sums it to
    ``E(x)``, and obtains the displacement as ``-grad_x E`` by autograd.
    ``phi_x`` is deleted. Conservativity is then structural: the Jacobian of a
    gradient field is a Hessian. See that module's docstring, and
    ``docs/claims/the-locally-supported-coordinate-space-energy-is-unbuilt-by-either-project-and-the-architecture-is-not-the-contribution.md``.
  * **The loss.** ``scripts/train_denoise.py``'s objective prices a 25-step
    rollout with an all-pairs CA distance restraint. That is a fine loss for a
    rule that emits a displacement and the wrong one for a rule that *is* a
    score: the thing an energy model has a closed-form target for is the score
    of the perturbation kernel, ``(x_clean - x_noisy) / sigma**2``, and that
    target needs one step and no rollout. ``score_matching`` switches to it, with
    the ``sigma**2`` weighting :func:`~aanca.localenergy.score_loss` argues for.

**``total`` THEREFORE MEANS SOMETHING DIFFERENT IN THIS ARM'S LOG, AND IT IS NOT
COMPARABLE WITH ANY OTHER ARM'S ``total``.** It is the weighted score-matching
residual, dimensionless and ``1.0`` at initialisation by construction. The
``anchor``, ``window``, ``rmsd``, ``start``, ``move`` and ``sigma`` columns are
unchanged: they are computed by ``scripts/train_denoise.py``'s **own**
``denoise_objective``, entered through its documented ``resume_from`` path on the
same corrupted start the score was matched on, so every one of them is the
denoiser's number for the denoiser's rollout and stays comparable across arms.
``best.pt`` is selected on ``total``, which is the quantity actually optimised.

**THE REGISTERED GATE IS NOT IN THIS FILE.** It is
``scripts/sigma_breakdown.py``'s ``rule - oracle`` column in the smallest sigma
bin: the rollout must beat the best radial rescaling *at that noise level*, not
merely improve on the corrupted start. A near-native start can be improved by a
mild uniform contraction, and this rule is already known to contract toward a
protein-sized shell, so ``rule < start`` is necessary and too weak.

**A WRAPPING TRAINER, not a key on the denoiser.** ``scripts/train_denoise.py``
is pinned bit-for-bit by
``tests/test_conditioned.py::test_the_four_protected_files_are_unchanged``, and
``scripts/prior_fixed_point.py`` and ``scripts/denoise_floor.py`` **refuse** a
checkpoint missing any key their named trainer's ``build_schema()`` defines, so a
key added to the denoiser's schema would break both probes against
``runs/mvp/best.pt`` -- the refuted MVP's own checkpoint, which is what they
exist to measure. ``scripts/train_conditioned.py`` and
``scripts/train_seqdenoise.py`` set the precedent twice; this is the third and it
copies the second's structure exactly.

So this file imports the denoiser by path and replaces five module globals --
``build_schema``, ``build_rule``, ``objective_kwargs``, ``denoise_objective`` and
``run_to_fixed_point``, plus the snapshot's trainer name -- and then calls its
``main()``. The crop loader, the optimiser, the clip, the non-finite guards, the
skip accounting, the checkpointing, the resume and every printed column are the
denoiser's own code running unmodified.

**WITH EVERY NEW SWITCH OFF THIS TRAINER IS ``scripts/train_seqdenoise.py``**:
``score_matching = false`` restores the denoiser's objective by identity, not by
reimplementation, and ``local_energy = false`` builds a rule bit-identical to
``SeqCondEGNCARule`` at the same seed. ``[seqgen_pairwise]`` is that section and
it is the control.

Nothing in this docstring is an expected value.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from aanca.egnca import (  # noqa: E402
    EGNCAPoolEntry,
    EGNCAState,
    ca_positions,
    egnca_rollout,
)
from aanca.localenergy import (  # noqa: E402
    ENERGY_COUNT,
    SCORE_WEIGHTINGS,
    LocalEnergyEGNCARule,
    energy_cost,
    score_loss,
)
from aanca.seqcond import name_snapshots_after  # noqa: E402

TRAINER = "scripts/train_energy.py"


def _module(name: str):
    """A ``scripts/`` file as a module -- ``scripts/`` is not a package.

    ``scripts/train_seqdenoise.py``'s helper, verbatim, including the
    ``sys.modules`` registration before execution: ``train_denoise`` defines
    dataclasses and ``@dataclass`` looks its own class's module up by name.
    """
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


#: The refuted MVP's trainer, **imported rather than copied**. The probes reach
#: for this attribute by name (``base = getattr(trainer, "denoise", trainer)``),
#: so the rollout they measure is this module's rollout.
denoise = _module("train_denoise")

MANIFEST = denoise.MANIFEST
PDB = denoise.PDB
RUNS = denoise.RUNS

#: **The originals, bound at import, before :func:`install` replaces them.**
#: Reading them off the module afterwards would be infinite recursion --
#: ``scripts/train_seqdenoise.py`` records the ``RecursionError`` 994 frames deep
#: that the first version of that pair produced.
_DENOISE_SCHEMA = denoise.build_schema
_DENOISE_OBJECTIVE = denoise.denoise_objective
_DENOISE_FIXED_POINT = denoise.run_to_fixed_point
_DENOISE_KWARGS = denoise.objective_kwargs


def build_schema():
    """The denoiser's schema plus the sequence switches and the energy's four.

    Every one defaults **off** or to the denoiser's own value, so a section that
    sets none of them resolves to ``scripts/train_denoise.py``'s settings exactly
    and :func:`build_rule` returns a rule bit-identical to ``EGNCARule`` at the
    same seed.
    """
    p = _DENOISE_SCHEMA()
    # The sequence, on ``scripts/train_seqdenoise.py``'s two keys and under the
    # same names, so a section can be lifted between the two configs unchanged.
    p.add_argument("--residue-identity", action="store_true", default=False)
    p.add_argument("--sequence-edges", action="store_true", default=False)
    # The energy.
    p.add_argument("--local-energy", action="store_true", default=False)
    p.add_argument("--chiral-edges", action="store_true", default=False)
    p.add_argument("--score-matching", action="store_true", default=False)
    p.add_argument(
        "--score-weighting", default="sigma_squared", choices=tuple(SCORE_WEIGHTINGS)
    )
    return p


def build_rule(args) -> LocalEnergyEGNCARule:
    """The rule, from the section. One call, so no key can miss it.

    **The two refusals that live here** rather than inside the objective, because
    this is called before the first update and a run that cannot be what its
    config says should not get twenty thousand updates in before saying so:

      * ``score_matching`` with a replay pool. A pool entry carries the state the
        rule reached and the mask it was asked about and **no sigma** -- it is
        ``EGNCAPoolEntry``'s own documented contract -- and a score target
        without a sigma does not exist. ``pool_probability`` must be ``0.0``.
      * ``score_matching`` without ``local_energy``. The target is a score, so
        the field being trained has to be one; matching ``phi_x``'s emitted
        displacement to ``(x_clean - x_noisy) / sigma**2`` would train a
        non-conservative field to impersonate a gradient, which is the confusion
        this arm exists to remove rather than a cheaper version of it.
    """
    if args.score_matching and args.pool_probability != 0.0:
        raise SystemExit(
            f"score_matching needs pool_probability = 0.0, got "
            f"{args.pool_probability}: a pool entry carries no sigma, and the "
            "score target (x_clean - x_noisy)/sigma**2 is undefined without one"
        )
    if args.score_matching and not args.local_energy:
        raise SystemExit(
            "score_matching needs local_energy = true: the target is a score, "
            "so the field matched to it must be the gradient of a scalar and "
            "not phi_x's emitted displacement"
        )
    return LocalEnergyEGNCARule(
        hidden_dim=args.hidden_dim,
        message_dim=args.message_dim,
        has_coord_act=args.has_coord_act,
        is_residual=args.is_residual,
        activation=args.activation,
        norm_type=args.norm_type,
        residue_identity=args.residue_identity,
        sequence_edges=args.sequence_edges,
        local_energy=args.local_energy,
        chiral_edges=args.chiral_edges,
    )


def objective_kwargs(args) -> dict:
    """The denoiser's kwargs plus the two this arm's objective reads.

    One dict for the training step and the held-out evaluation both, which is
    ``train_denoise.objective_kwargs``' own reason: this project's record carries
    a retraction from weights that reached training and not evaluation
    (job 32405172), and there is no second place here for a key to go missing
    from.
    """
    return _DENOISE_KWARGS(args) | dict(
        score_matching=args.score_matching,
        score_weighting=args.score_weighting,
    )


def energy_objective(
    rule,
    native_coords,
    topo,
    steps: int,
    score_matching: bool = False,
    score_weighting: str = "sigma_squared",
    **kwargs,
):
    """One sample. Score matching if asked for; otherwise the denoiser's own.

    ``score_matching = false`` delegates to ``_DENOISE_OBJECTIVE`` **by
    identity**, with only this crop's sequence set on the rule, so
    ``[seqgen_pairwise]`` is ``scripts/train_seqdenoise.py``'s arm and not a
    reimplementation of it.

    With it on:

      1. draw the context mask and the noise level with the denoiser's own
         ``context_mask`` and ``draw_sigma``, and corrupt with its own
         ``corrupt`` -- so the corruption stream is the MVP's at the same seed
         and a difference in a result cannot be a difference in the noise;
      2. take **one** step through ``egnca_rollout``, which is also the
         denoiser's, so the neighbour selection (``native_edges``, ``k``,
         ``cutoff``) is the same perception the rollout uses rather than a second
         code path. The displacement that comes back *is* ``-grad E``;
      3. price it against ``(x_clean - x_noisy) / sigma**2`` through
         :func:`~aanca.localenergy.score_loss`;
      4. and then, **under ``no_grad``**, run the denoiser's objective from the
         same corrupted start through its ``resume_from`` path purely for the
         readouts. ``rmsd``, ``start``, ``anchor``, ``window`` and ``move`` are
         therefore the rollout's own numbers at this ``sigma`` and stay
         comparable with every other arm, while ``total`` -- what is optimised,
         and what ``best.pt`` is chosen on -- is the score residual.

    Step 4 costs a second rollout per update with no backward pass. It is paid on
    purpose: without it this arm's log would carry no quantity any other arm's log
    carries, and the first question asked of a new objective is always whether it
    moved the old numbers.
    """
    with rule.sequenced_on(topo):
        if not score_matching:
            return _DENOISE_OBJECTIVE(rule, native_coords, topo, steps, **kwargs)
        return _score_matching_sample(
            rule, native_coords, topo, steps, score_weighting, **kwargs
        )


def _score_matching_sample(
    rule,
    native_coords,
    topo,
    steps: int,
    score_weighting: str,
    context_fraction: float = 0.0,
    sigma_min: float = 0.5,
    sigma_max: float = 2.0,
    generator=None,
    pairwise_weight: float = 1.0,
    pairwise_window_weight: float = 1.0,
    k: int = 24,
    cutoff: float = 10.0,
    device_neighbours: bool = False,
    native_edges: bool = False,
    resume_from=None,
):
    """The body of :func:`energy_objective`'s score-matching path.

    Split out so the dispatch above reads as a dispatch and the keyword list that
    has to match the denoiser's sits in one place.
    """
    if resume_from is not None:
        raise ValueError(
            "a replay-pool entry carries no sigma, so the score target "
            "(x_clean - x_noisy)/sigma**2 does not exist for it -- set "
            "pool_probability = 0.0 for a score-matching section"
        )

    native_ca = ca_positions(native_coords, topo).detach().to(rule.dtype)
    held = denoise.context_mask(
        topo.n_residues,
        context_fraction,
        generator=generator,
        device=native_coords.device,
    )
    corrupted = ~held
    sigma = denoise.draw_sigma(sigma_min, sigma_max, generator=generator)
    with torch.no_grad():
        start_ca = denoise.corrupt(native_ca, sigma, corrupted, generator=generator)
    hidden = rule.initial_hidden(
        topo.n_residues, device=native_coords.device, dtype=rule.dtype
    )

    if not bool(corrupted.any()):
        # The denoiser's own "no_window" outcome: nothing corrupted means no
        # score to match, and the trainer skips the update on an empty mask.
        return (
            denoise.DenoiseTerms(
                total=torch.zeros((), dtype=rule.dtype),
                pair_anchor=torch.zeros((), dtype=rule.dtype),
                pair_window=torch.zeros((), dtype=rule.dtype),
                sigma=sigma,
                corrupted_mask=corrupted,
            ),
            EGNCAState(ca=start_ca, hidden=hidden),
        )

    # ONE step, through the denoiser's own rollout so that the perception is the
    # rollout's perception. What comes back minus what went in IS -grad E.
    stepped = egnca_rollout(
        rule,
        EGNCAState(ca=start_ca, hidden=hidden),
        topo,
        1,
        native_coords,
        moving=corrupted,
        k=k,
        cutoff=cutoff,
        device_neighbours=device_neighbours,
        native_edges=native_edges,
    )
    field = stepped.ca - start_ca
    total = score_loss(
        field, native_ca, start_ca, sigma, corrupted, weighting=score_weighting
    )

    # The readouts, and nothing but the readouts: the denoiser's objective on the
    # same corrupted start, through its documented resume path.
    with torch.no_grad():
        readout, state = _DENOISE_OBJECTIVE(
            rule,
            native_coords,
            topo,
            steps,
            pairwise_weight=pairwise_weight,
            pairwise_window_weight=pairwise_window_weight,
            k=k,
            cutoff=cutoff,
            device_neighbours=device_neighbours,
            native_edges=native_edges,
            resume_from=EGNCAPoolEntry(
                ca=start_ca, hidden=hidden, damaged=corrupted
            ),
        )
    terms = denoise.DenoiseTerms(
        total=total,
        pair_anchor=readout.pair_anchor,
        pair_window=readout.pair_window,
        # ``resume_from`` reports ``nan`` by contract because a pool entry does
        # not remember one. This sample does: it was drawn three lines up.
        sigma=sigma,
        rmsd=readout.rmsd,
        rmsd_fit_context=readout.rmsd_fit_context,
        start_rmsd=readout.start_rmsd,
        move=readout.move,
        corrupted_mask=corrupted,
    )
    return terms, state


def energy_fixed_point(rule, topo, *args, **kwargs):
    """The denoiser's sampler with the crop's sequence set, as the sequence arm's.

    ``scripts/train_seqdenoise.py``'s reason, unchanged: a sample drawn with the
    sequence unset is a sample from a different model than the one being trained,
    and ``SeqCondEGNCARule`` raises rather than quietly supplying all ones.
    """
    with rule.sequenced_on(topo):
        return _DENOISE_FIXED_POINT(rule, topo, *args, **kwargs)


#: **What the probes read off a trainer module**, re-exported rather than
#: redefined, on ``scripts/train_seqdenoise.py``'s pattern and for its reason:
#: ``scripts/denoise_floor.py``, ``scripts/prior_fixed_point.py`` and
#: ``scripts/sigma_breakdown.py`` reach for these on whatever module
#: ``--trainer`` names and none of them calls :func:`install`. Three are the
#: denoiser's own objects bound by identity, which is the statement that the
#: corruption and the held-out split here ARE the ones the MVP's floor was
#: computed with.
corrupt = denoise.corrupt
on_disk = denoise.on_disk
prior_coordinates = denoise.prior_coordinates

#: The exception, and it is the sequence-aware one on purpose: see
#: :func:`energy_fixed_point`.
run_to_fixed_point = energy_fixed_point


def install() -> None:
    """Replace the five globals. Separate from ``main`` so a test can assert it."""
    denoise.build_schema = build_schema
    denoise.build_rule = build_rule
    denoise.objective_kwargs = objective_kwargs
    denoise.denoise_objective = energy_objective
    denoise.run_to_fixed_point = energy_fixed_point
    name_snapshots_after(TRAINER)


def main() -> int:
    install()
    if {"--list-sections", "--diff"} & set(sys.argv):
        return denoise.main()
    print(
        "LOCAL ENERGY: e_i = phi_e(h_i, m_i) on residue i's bounded "
        "neighbourhood only, E(x) = sum_i e_i (extensive, no 1/N), and the "
        "displacement is -grad_x E by autograd. phi_x is deleted.\n  "
        f"The rule at the published widths: {ENERGY_COUNT} parameters "
        f"({energy_cost():+d} against the sequence-conditioned rule, which is "
        "phi_e in and phi_x out).\n  The field is conservative BY "
        "CONSTRUCTION, not by assertion: the Jacobian of a gradient is a "
        "Hessian. E is invariant to rotation and translation, so -grad E is "
        "equivariant.\n  total is the sigma**2-weighted score-matching "
        "residual and is NOT comparable with any other arm's total; anchor, "
        "window, rmsd, start and move are the denoiser's own rollout numbers "
        "and are.\n  The registered gate is scripts/sigma_breakdown.py's "
        "rule-oracle column in the smallest sigma bin, negative.\n  NOTE: the "
        "header printed below by scripts/train_denoise.py says 'phi_x output "
        "zero-initialised and unbiased'. That line is in a protected file and "
        "is WRONG for this arm -- there is no phi_x. What is zero-initialised "
        "and unbiased here is phi_e's output layer, for the same reason.",
        flush=True,
    )
    return denoise.main()


if __name__ == "__main__":
    raise SystemExit(main())
