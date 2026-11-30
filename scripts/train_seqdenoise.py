"""The generation arm WITH THE PRIMARY SEQUENCE: the denoiser, re-run with an input.

    .venv/Scripts/python.exe scripts/train_seqdenoise.py configs/seqdenoise.toml --section seqgen
    .venv/Scripts/python.exe scripts/train_seqdenoise.py configs/seqdenoise.toml --list-sections

**This is the arm the backbone problem actually lives in**, and it is the one
``docs/claims/the-generation-arm-received-no-information-that-differs-between-targets.md``
is about. ``scripts/train_egnca.py``'s regeneration task pins the surviving
context at its crystal pose, so the rule is given most of the answer as a
boundary condition. ``scripts/train_denoise.py`` at ``context_fraction = 0.0``
pins nothing: it corrupts every residue, rebuilds the graph from the noisy
coordinates every step, and asks the rule to produce a protein.

**And it was asked that with no input that differs between targets.** The
denoiser builds ``h`` from ``rule.initial_hidden(...)``, which is all ones, at
both of its two call sites, and never constructs an ``edge_attr``. Across 400
targets the rule's input was all-ones nodes, one squared distance per edge, and
a graph rebuilt from the current coordinates -- nothing differing between
targets except chain length. Job 33794584's numbers are then what the
conditional mean predicts rather than what the rule is capable of: every virtual
bond outside the 3.80 +/- 0.10 A window, outlier fraction 1.0000, mean CA-CA
11.565 A, and the series flat after update 250. **With no edge feature marking
the peptide bond, "i and i+1 sit at 3.80 A" is not representable as a function
of the rule's input at all** -- a bonded pair and a spatial pair at the same
distance are the same input to ``phi_m``.

:mod:`aanca.seqcond` supplies the two missing inputs, both derived from the
primary sequence and neither read from native coordinates: a learned embedding
of the residue type as ``h`` at step 0, and a bonded flag plus a log-bucketed
sequence separation per edge, rebuilt whenever the graph is.

**A WRAPPING TRAINER, not a key on the denoiser, and here the reason is
functional rather than stylistic.** ``scripts/train_denoise.py`` is pinned by
``tests/test_conditioned.py::test_the_four_protected_files_are_unchanged``, and
``scripts/prior_fixed_point.py`` and ``scripts/denoise_floor.py`` **refuse** a
checkpoint missing any key their named trainer's ``build_schema()`` defines --
so adding ``residue_identity`` to that schema would break both probes against
``runs/mvp/best.pt``, the refuted MVP's own checkpoint, which is the thing they
exist to measure. ``scripts/train_conditioned.py`` is the precedent and says so
in its own docstring.

**So this file is almost nothing, on purpose.** It imports
``scripts/train_denoise.py`` by path and replaces five module globals --
``build_schema``, ``build_rule``, ``denoise_objective``, ``run_to_fixed_point``
and the snapshot's trainer name -- then calls its ``main()``. The corruption,
the prior, the fixed-point sampler, the replay pool, the non-finite guards, the
skip accounting, the sample writer and every printed column are the denoiser's
own code running unmodified, so a difference in a result is the two new inputs
and not a sixth thing.

**``scripts/cond_readouts.py`` and the sample geometry still apply**, because
``write_samples`` is the denoiser's and the file it writes is unchanged in
shape. The virtual-bond outlier fraction is the first number to read here: it is
the one the registration says was unrepresentable, so it is the one that says
whether the input arrived.

Nothing in this docstring is an expected value.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from aanca.seqcond import (  # noqa: E402
    SEQ_EDGE_DIM,
    SeqCondEGNCARule,
    name_snapshots_after,
    sequence_cost,
)

TRAINER = "scripts/train_seqdenoise.py"


def _module(name: str):
    """A ``scripts/`` file as a module -- ``scripts/`` is not a package.

    ``scripts/train_conditioned.py``'s helper, verbatim, including the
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


#: The refuted MVP's trainer, **imported rather than copied**.
denoise = _module("train_denoise")

MANIFEST = denoise.MANIFEST
PDB = denoise.PDB
RUNS = denoise.RUNS

#: **The originals, bound at import, before :func:`install` replaces them.**
#: Reading them off the module instead would be infinite recursion the moment
#: ``install`` had run -- which is not a hypothetical: it is what the first
#: version of this pair of trainers did, and ``--list-sections`` hit a
#: ``RecursionError`` 994 frames deep. ``tests/test_seqcond.py`` calls these
#: *after* ``install()`` for exactly that reason.
_DENOISE_SCHEMA = denoise.build_schema
_DENOISE_OBJECTIVE = denoise.denoise_objective
_DENOISE_FIXED_POINT = denoise.run_to_fixed_point


def build_schema():
    """The denoiser's schema plus the two sequence switches, and nothing else.

    Both default **off**, so a section that sets neither resolves to the
    denoiser's own settings and :func:`build_rule` returns a rule bit-identical
    to ``EGNCARule`` at the same seed (``tests/test_seqcond.py``).
    """
    p = _DENOISE_SCHEMA()
    p.add_argument("--residue-identity", action="store_true", default=False)
    p.add_argument("--sequence-edges", action="store_true", default=False)
    return p


def build_rule(args) -> SeqCondEGNCARule:
    """The rule, built from the section. One call, so the keys cannot miss it."""
    return SeqCondEGNCARule(
        hidden_dim=args.hidden_dim,
        message_dim=args.message_dim,
        has_coord_act=args.has_coord_act,
        is_residual=args.is_residual,
        activation=args.activation,
        norm_type=args.norm_type,
        residue_identity=args.residue_identity,
        sequence_edges=args.sequence_edges,
    )


def seqcond_objective(rule, native_coords, topo, *args, **kwargs):
    """The denoiser's objective, with this crop's sequence set on the rule."""
    with rule.sequenced_on(topo):
        return _DENOISE_OBJECTIVE(rule, native_coords, topo, *args, **kwargs)


def seqcond_fixed_point(rule, topo, *args, **kwargs):
    """The denoiser's sampler, with the crop's sequence set on the rule.

    **The sampler needs it as much as the training step does, and for a reason
    worth stating.** ``sample_batch`` draws coordinates from the prior and takes
    the atom layout and the chain length from a held-out crop -- never its
    conformation. The sequence is the same kind of thing: a property of the
    target the rule is being asked for, supplied as an input, not a coordinate
    read from the answer. A sample drawn with the sequence unset would be a
    sample from a different model than the one being trained, and
    ``SeqCondEGNCARule`` raises rather than quietly supplying all ones.
    """
    with rule.sequenced_on(topo):
        return _DENOISE_FIXED_POINT(rule, topo, *args, **kwargs)


#: **What the probes read off a trainer module, re-exported rather than
#: redefined.** ``scripts/denoise_floor.py`` and
#: ``scripts/prior_fixed_point.py`` reach for ``corrupt``, ``on_disk``,
#: ``prior_coordinates`` and ``run_to_fixed_point`` on whatever module
#: ``--trainer`` names, and they never call :func:`install`, so a probe pointed
#: here would otherwise find four attributes missing. Three of them are the
#: denoiser's own objects, bound by identity, which is the statement that the
#: corruption and the held-out split are the SAME functions the MVP's floor was
#: computed with: the floor is weight-free, so the sequence cannot reach it any
#: more than the label could. ``scripts/train_conditioned.py`` does exactly
#: this, for exactly this reason.
corrupt = denoise.corrupt
on_disk = denoise.on_disk
prior_coordinates = denoise.prior_coordinates

#: **The exception, and it is the sequence-aware one on purpose.** A rollout is
#: a measurement OF the rule, and ``SeqCondEGNCARule`` raises rather than
#: quietly supplying all ones, so a probe sampling through the denoiser's bare
#: sampler would be sampling from a different model than the one trained. See
#: :func:`seqcond_fixed_point`.
run_to_fixed_point = seqcond_fixed_point


def install() -> None:
    """Replace the five globals. Separate from ``main`` so a test can assert it.

    The snapshot's trainer name is the fifth and it is patched on
    :mod:`aanca.config` rather than at the call site, because the call site is
    inside the pinned ``train_denoise.main()``. A snapshot that named
    ``train_denoise.py`` would send its reader to a trainer that refuses two of
    its keys -- which is exactly the refusal ``scripts/prior_fixed_point.py``
    relies on, pointed the wrong way.
    """
    denoise.build_schema = build_schema
    denoise.build_rule = build_rule
    denoise.denoise_objective = seqcond_objective
    denoise.run_to_fixed_point = seqcond_fixed_point
    name_snapshots_after(TRAINER)


def main() -> int:
    install()
    if {"--list-sections", "--diff"} & set(sys.argv):
        return denoise.main()
    print(
        "SEQUENCE-CONDITIONED GENERATION: the denoiser with residue identity "
        "on the nodes and the chain's topology on the edges, both derived from "
        "the PRIMARY SEQUENCE alone.\n  node h at step 0 is a learned "
        f"embedding of the amino-acid type; e_ij is {SEQ_EDGE_DIM} channels -- "
        "a bonded flag, sign(i - j), and six log2 buckets of |i - j|. Rebuilt "
        "with the graph every step, in training and in sampling.\n  The "
        f"sequence cost at the published widths: +{sequence_cost()} "
        "parameters. The first number to read is the virtual-bond outlier "
        "fraction from scripts/generation_metrics.py, because that is the one "
        "the old input could not represent.",
        flush=True,
    )
    return denoise.main()


if __name__ == "__main__":
    raise SystemExit(main())
