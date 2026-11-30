"""Regeneration under Gala's rule WITH THE PRIMARY SEQUENCE, and without the native graph.

    .venv/Scripts/python.exe scripts/train_seqcond.py configs/seqcond.toml --section seqcond
    .venv/Scripts/python.exe scripts/train_seqcond.py configs/seqcond.toml --list-sections

**What this fixes, and it is a statement about the input rather than the rule.**
``configs/egnca.toml``'s ``[port]`` trains at ``native_edges = true``: a kNN
graph built once from the NATIVE coordinates and held fixed, which is a
near-complete specification of the answer. Turn it off and the rule's
per-target input collapses to chain length, the forced ``i, i+1`` pairs, a
spatial kNN on the current coordinates, ``h`` all ones and ``edge_attr = None``
-- so nothing distinguishes one target from another, and one rule over 400
targets is ill-posed. ``docs/claims/the-generation-arm-received-no-information-that-differs-between-targets.md``
is the registration.

:mod:`aanca.seqcond` supplies the two missing inputs, **both derived from the
primary sequence and neither read from native coordinates**: a learned
embedding of the residue type as ``h`` at step 0, and a bonded flag plus a
log-bucketed sequence separation per edge. The second is what makes "``i`` and
``i+1`` sit at 3.80 A" representable at all: ``select_neighbours`` has always
forced bonded pairs into the candidate set, and ``phi_m`` has never been able
to tell them from spatial neighbours at the same distance.

**A WRAPPING TRAINER, not a flag and not a key on the port.**
``scripts/train_egnca.py``, ``src/aanca/egnca.py``, ``configs/egnca.toml`` and
``scripts/train_denoise.py`` are pinned bit-for-bit by
``tests/test_conditioned.py::test_the_four_protected_files_are_unchanged``, and
the pin is not decoration: ``scripts/prior_fixed_point.py`` and
``scripts/denoise_floor.py`` refuse a checkpoint missing any key the named
trainer's ``build_schema()`` defines, so a key added to a pinned schema breaks
both probes against ``runs/mvp/best.pt``. ``scripts/train_conditioned.py`` made
the same call for the same reason.

**So this file is almost nothing, on purpose.** It imports
``scripts/train_egnca.py`` by path and replaces exactly four module globals --
``build_schema``, ``build_rule``, ``egnca_objective`` and the snapshot's trainer
name -- then calls its ``main()``. The data loading, the replay pool, the
non-finite loss and gradient guards, the skip accounting by reason, the resume
drift check, the evaluation and every printed column are the port's own code,
running unmodified. A difference in a result is therefore the two new inputs and
not a sixth thing, and that is a checkable statement rather than a claim in a
docstring: ``tests/test_seqcond.py`` asserts this file holds no copy of the
training loop.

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

#: What a snapshot written by this trainer must name, so ``runs/<tag>/config.toml``
#: sends its reader to the script that can actually load it back. The port's own
#: ``main()`` hard-codes ``scripts/train_egnca.py`` there and it is pinned, so
#: the substitution happens on :mod:`aanca.config` below rather than in it.
TRAINER = "scripts/train_seqcond.py"


def _module(name: str):
    """A ``scripts/`` file as a module -- ``scripts/`` is not a package.

    ``scripts/train_conditioned.py``'s helper, verbatim, including the
    ``sys.modules`` registration before execution: the imported trainer defines
    dataclasses and ``@dataclass`` looks its own class's module up by name.
    """
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


#: The port's trainer, **imported rather than copied**.
port = _module("train_egnca")

MANIFEST = port.MANIFEST
PDB = port.PDB
RUNS = port.RUNS

#: **The originals, bound at import, before :func:`install` replaces them.**
#: Reading them off the module instead would be infinite recursion the moment
#: ``install`` had run -- which is not a hypothetical: it is what the first
#: version of this file did, and ``--list-sections`` hit a ``RecursionError``
#: 994 frames deep. ``tests/test_seqcond.py`` calls both of these *after*
#: ``install()`` for exactly that reason.
_PORT_SCHEMA = port.build_schema
_PORT_OBJECTIVE = port.egnca_objective


def build_schema():
    """The port's schema plus the two sequence switches, and nothing else.

    Both default **off**, so a section that sets neither resolves to the port's
    own settings and :func:`build_rule` returns a rule that is bit-identical to
    ``EGNCARule`` at the same seed (``tests/test_seqcond.py``).
    """
    p = _PORT_SCHEMA()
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
    """The port's objective, with this crop's sequence set on the rule.

    The one line of behaviour this file adds to the training step. Everything
    downstream -- ``egnca_rollout``, ``egnca_step``, the rule's own
    ``initial_hidden`` and ``forward`` -- reads the sequence off the module, so
    the rollout code is untouched. The context manager restores the previous
    crop's sequence on exit; see :meth:`SeqCondEGNCARule.sequenced_on` for why
    that restore is not optional.
    """
    with rule.sequenced_on(topo):
        return _PORT_OBJECTIVE(rule, native_coords, topo, *args, **kwargs)


def install() -> None:
    """Replace the four globals. Separate from ``main`` so a test can assert it.

    The snapshot's trainer name is the fourth and it is patched on
    :mod:`aanca.config` rather than at the call site, because the call site is
    inside the pinned ``train_egnca.main()``. A snapshot that named
    ``train_egnca.py`` would send its reader to a trainer that refuses every one
    of its keys.
    """
    port.build_schema = build_schema
    port.build_rule = build_rule
    port.egnca_objective = seqcond_objective
    name_snapshots_after(TRAINER)


def main() -> int:
    install()
    # Not printed for the two query modes, whose output is a plain list a
    # reader or a script parses.
    if {"--list-sections", "--diff"} & set(sys.argv):
        return port.main()
    print(
        "SEQUENCE-CONDITIONED PORT: the published rule with residue identity "
        "on the nodes and the chain's topology on the edges, both derived from "
        "the PRIMARY SEQUENCE alone.\n  node h at step 0 is a learned "
        f"embedding of the amino-acid type; e_ij is {SEQ_EDGE_DIM} channels -- "
        "a bonded flag, sign(i - j), and six log2 buckets of |i - j|. Rebuilt "
        "with the graph every step.\n  The sequence cost at the published "
        f"widths: +{sequence_cost()} parameters. Read `n` and `diverged` "
        "before any other column.",
        flush=True,
    )
    return port.main()


if __name__ == "__main__":
    raise SystemExit(main())
