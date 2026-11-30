"""``history.json`` stays valid JSON, in every trainer that is still editable.

A non-finite metric dumped straight through ``json.dumps`` becomes a bare
``NaN`` or ``Infinity`` token. Neither is JSON by the spec, so a strict reader
refuses the *whole* file and one absent number costs the entire held-out curve.
``scripts/train_conditioned.py`` had the only fix, as its own ``json_safe``;
it now lives in :mod:`aanca.history` and every editable trainer routes through
it.

**Why a new test file.** The subject is the shared module and the three
trainers together. Putting it in ``tests/test_conditioned.py`` would file a
property of ``train.py`` and ``train_growth.py`` under the conditioned arm, and
splitting it three ways is the copy-paste the shared module exists to end.
``tests/test_conditioned.py``'s own ``history.json`` test stays where it is:
it guards that arm's row shape, which is not what is checked here.

**Two things are checked per trainer, and the second is the point.** That the
helper is reachable under the trainer's own name is cheap; that the trainer's
*write* goes through it is the bug. So the write expression is lifted out of
the source by ``ast`` and evaluated against a row whose metrics are ``nan``,
``inf`` and ``-inf`` -- the trainer's own dump call, not a re-enactment of it.
A trainer that imported the helper and forgot to call it fails here.

``scripts/train_denoise.py`` and ``scripts/train_egnca.py`` are absent on
purpose: they are two of the four files pinned by SHA-256 in
``tests/test_conditioned.py``, so their bare ``NaN`` is a quoted result and
stays.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aanca.history import json_safe  # noqa: E402

#: A held-out row with every shape of non-finite metric a trainer has produced:
#: a top-level ``nan`` (``rmsd_fit_context`` at zero context), infinities from
#: an overflow, a nested count, and one inside a per-sample list. ``total`` is
#: finite so the test can tell replacement from blanket erasure.
ROW = {
    "update": 100,
    "total": 87.4,
    "rmsd_fit_context": float("nan"),
    "sigma": float("inf"),
    "move": -float("inf"),
    "skips": {"no_crop": 0, "nonfinite_loss": float("nan")},
    "sample_helix_fraction": [0.3, float("nan")],
}

#: The free names each trainer's history dump refers to, bound to something of
#: the right shape. ``train.py`` wraps the rows in a header and calls
#: ``vars(args)``, so its ``args`` has to be an object with a ``__dict__``.
TRAINERS = {
    "train": {
        "args": SimpleNamespace(**ROW),
        "init_record": None,
        "baseline_input_mae": dict(ROW),
        "history": [ROW],
    },
    "train_growth": {"history": [ROW]},
    "train_conditioned": {"history": [ROW]},
}


def load_trainer(name: str):
    """A ``scripts/`` file as a module -- ``scripts/`` is not a package.

    Registered in ``sys.modules`` before execution, for
    ``tests/test_denoise.py``'s reason: the trainers define dataclasses, and
    ``@dataclass`` looks its own class's module up by name.
    """
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def is_history_write(node) -> bool:
    """The ``write_text`` call whose argument subtree contains a ``dumps``.

    One predicate, shared by both tests below, so "the history write" means the
    same statement whether the question is what it encodes or whether it is
    guarded. The checkpoints go through ``torch.save`` and so cannot match.
    """
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "write_text"
        and bool(node.args)
        and any(
            isinstance(inner, ast.Call)
            and isinstance(inner.func, ast.Attribute)
            and inner.func.attr == "dumps"
            for inner in ast.walk(node.args[0])
        )
    )


def trainer_tree(name: str) -> ast.Module:
    return ast.parse((ROOT / "scripts" / f"{name}.py").read_text(encoding="utf-8"))


def history_dump_source(name: str) -> str:
    """The expression a trainer hands to ``write_text`` for its history."""
    found = [
        node.args[0] for node in ast.walk(trainer_tree(name)) if is_history_write(node)
    ]
    assert len(found) == 1, (
        f"scripts/{name}.py has {len(found)} history writes, not one; the test "
        "is pointed at the wrong statement"
    )
    return ast.unparse(found[0])


def nonfinite_and_nulls(value, nulls=None):
    """Every non-finite float and every ``None`` in a parsed structure."""
    nulls = [] if nulls is None else nulls
    bad = []
    if isinstance(value, dict):
        items = value.values()
    elif isinstance(value, list):
        items = value
    else:
        if value is None:
            nulls.append(value)
        elif isinstance(value, float) and not math.isfinite(value):
            bad.append(value)
        return bad, nulls
    for item in items:
        more, nulls = nonfinite_and_nulls(item, nulls)
        bad += more
    return bad, nulls


@pytest.mark.parametrize("name", sorted(TRAINERS))
def test_the_trainer_resolves_the_shared_helper(name):
    """``<trainer>.json_safe`` is the shared one, not a fourth copy.

    ``tests/test_conditioned.py`` calls ``trainer.json_safe`` directly, so the
    name has to stay resolvable on ``train_conditioned``; a re-export is the
    fix, and ``is`` is what says it is a re-export rather than a duplicate.
    """
    assert load_trainer(name).json_safe is json_safe


@pytest.mark.parametrize("name", sorted(TRAINERS))
def test_a_non_finite_metric_is_written_as_null(name, tmp_path):
    """The trainer's own dump, run against a row of ``nan`` and infinities.

    What is asserted is what a reader needs: no bare ``NaN`` or ``Infinity``
    token in the file, plain ``json.loads`` parses it, the absent quantities
    come back as ``None``, and the finite number beside them is untouched.
    """
    expression = history_dump_source(name)
    names = {"json": json, "json_safe": json_safe, **TRAINERS[name]}
    text = eval(compile(ast.Expression(ast.parse(expression, mode="eval").body),
                        f"<{name} history write>", "eval"), names)

    path = tmp_path / "history.json"
    path.write_text(text, encoding="utf-8")
    raw = path.read_text(encoding="utf-8")
    assert "NaN" not in raw and "Infinity" not in raw, (
        "a bare NaN or Infinity token is not valid JSON and a strict parser "
        f"refuses the whole file:\n{raw}"
    )

    parsed = json.loads(raw)
    bad, nulls = nonfinite_and_nulls(parsed)
    assert not bad, f"{len(bad)} non-finite values survived the dump: {bad}"
    assert len(nulls) >= 4, (
        f"expected the row's four non-finite metrics as null, saw {len(nulls)}"
    )
    assert "87.4" in raw, "the finite metric beside them was erased, not kept"


@pytest.mark.parametrize("name", sorted(TRAINERS))
def test_a_failed_history_write_does_not_kill_the_run(name):
    """The history write is inside a ``try`` that handles ``OSError``.

    `scripts/train_growth.py` has caught this since it was written, on the
    stated grounds that **a failed write must not kill a run that is otherwise
    fine**: the numbers are in the SLURM ``.out`` too, so the cost of a failed
    write is a lost curve, while the cost of raising is every update before it.
    `scripts/train.py` and `scripts/train_conditioned.py` did not, and
    `train_conditioned.py` is the trainer in use -- the fold-class arm wrote 80
    of these over `01:57:08`, and raising on the last would have discarded all
    20,000 updates.

    **This test is structural and that is a real limit, stated rather than
    hidden.** All three writes live in closures or deep inside `main`, so
    reaching them behaviourally would mean running a trainer; what is checked
    is that the call is lexically guarded, not that the handler was exercised.
    It still fails the regression it exists for -- someone unwrapping the
    ``try`` while tidying -- which is how both of these came to be unguarded.
    """
    guards = [
        node
        for node in ast.walk(trainer_tree(name))
        if isinstance(node, ast.Try)
        and any(
            is_history_write(inner)
            for statement in node.body
            for inner in ast.walk(statement)
        )
    ]
    assert len(guards) == 1, (
        f"scripts/{name}.py has {len(guards)} try blocks around its history "
        "write, not one: an unguarded write kills the run on a quota or a "
        "transient filesystem error, and the curve is recoverable from the "
        ".out while the run is not"
    )
    caught = {
        part.id
        for handler in guards[0].handlers
        for part in ast.walk(handler.type)
        if handler.type is not None and isinstance(part, ast.Name)
    }
    bare = any(handler.type is None for handler in guards[0].handlers)
    assert "OSError" in caught or bare, (
        f"scripts/{name}.py guards its history write but catches {caught or '{}'}"
        ", which does not include OSError -- the quota and filesystem errors "
        "this exists for"
    )
