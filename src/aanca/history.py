"""``history.json``: the held-out curve on disk, encoded so a reader can read it.

Every trainer writes its held-out rows to a ``history.json`` beside the
checkpoints, and several scripts -- ``plot_curves.py``, ``cond_readouts.py``,
``denoise_floor.py``, ``compare_growth_logs.py`` -- read them back. That makes
the file an interface between the runs and everything that reports on them, and
an interface is where an encoding detail stops being cosmetic.

The detail is non-finite metrics. A metric that does not exist for a row --
``rmsd_fit_context`` at ``context_fraction = 0.0``, a ``sigma`` that overflowed,
a mean over zero crops -- arrives as ``float('nan')`` or an infinity, and
``json.dumps`` emits a bare ``NaN`` or ``Infinity`` token for it. Neither is
valid JSON by the spec, so a strict parser refuses *the whole file*: one absent
number costs the entire curve. That is how a reader of the MVP's history broke.
:func:`json_safe` is the fix, and it is applied at the write and not at the
read, so what lands on disk is parseable by anything.

``null`` is the honest encoding of a quantity that does not exist, and unlike
``NaN`` it round-trips: it reads back as ``None``, which is distinguishable
from a real zero and from a real measurement. Dropping the key instead would
make a missing number indistinguishable from a column a run never had, and
substituting ``0.0`` would put a fabricated measurement into a curve.
"""

from __future__ import annotations

import math

__all__ = ["json_safe"]


def json_safe(value):
    """Every non-finite float replaced by ``None``, recursively.

    Walks dicts, lists and tuples, so a nested ``skips`` count or a per-sample
    list is covered as well as a top-level metric. See the module docstring for
    why ``null`` and not a bare ``NaN``: the bare token is not valid JSON and a
    strict parser refuses the whole file because of it.
    """
    if isinstance(value, float):
        return None if not math.isfinite(value) else value
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value
