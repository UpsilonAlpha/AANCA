"""THE PRIMARY SEQUENCE on Gala's rule: residue identity on nodes, chain topology on edges.

Registered against
``docs/claims/the-generation-arm-received-no-information-that-differs-between-targets.md``.
That note is the reason this module exists, and the statement it rests on is a
statement about the rule's **input**, not about its capacity:

    With ``native_edges = false`` the rule's per-target input is chain length,
    a spatial kNN on the current coordinates, ``h`` initialised to all ones and
    ``edge_attr = None``. Two proteins of the same length pose the same
    problem. ``i`` and ``i+1`` sitting at 3.80 A is not representable as a
    function of anything the rule can see, because a bonded pair and a spatial
    pair at the same distance are **literally the same input** -- ``phi_m``
    receives one squared distance and two all-ones hidden vectors either way.

Two things therefore reach the rule here, and **both are derived from the
primary sequence alone**:

  * **Residue identity on the nodes.** ``h`` at step 0 becomes a learned
    ``nn.Embedding`` row for the residue's amino-acid type, instead of all
    ones. Sourced from ``FeatureTopology.aa_onehot``, which
    ``torch_graph.feature_topology`` fills from ``res.resname`` -- a string, by
    name, with no coordinate read anywhere in that loop. See
    :func:`residue_types`, whose docstring records the provenance, and
    ``tests/test_seqcond.py``, which asserts the types are unchanged when the
    coordinates are rotated, translated and scrambled.
  * **Chain topology on the edges.** The inherited ``edge_dim``/``edge_attr``
    slot is filled, per edge ``(i, j)``, with a bonded flag and an encoding of
    the sequence separation ``i - j``. Sourced from ``topo.chain_ids`` and
    ``topo.res_id_list`` via ``torch_graph.sequence_links`` -- residue
    numbering, again with no coordinate read. Rebuilt from ``neighbours`` inside
    :meth:`SeqCondEGNCARule.forward`, so a graph rebuilt from the live
    coordinates every step gets its features rebuilt with it by construction
    rather than by a caller remembering to.

**NEITHER IS AN ADDRESS, AND NEITHER IS A COORDINATE.** This is the distinction
the project's standing position turns on
(``docs/claims/a-local-rule-with-an-attractor-is-a-diffusion-model-without-a-schedule.md``'s
H-address). A residue type is a local, permutation-covariant label: swapping two
alanines changes nothing. A sequence separation is a *relative* index on the
chain and is exactly what a bonded pair already is -- ``select_neighbours``
forces every ``i, i+1`` pair into the candidate set
(``include_sequence_neighbours=True``) and has done so all along; the rule
simply could not tell those edges from spatial ones. Nothing here supplies the
global ``decay ** index`` that ``morphogen.py`` is refused for.

**Identity as an INPUT has never been given to any arm here.** The sentence that
read "the obvious patch of supplying identity as the extra address has been tried
and hurt" cited two notes about identity as a supervised *output* -- a gradient
ratio on a shared trunk, and arms at ``identity_weight = 93.7`` whose loss term
broke bond geometry. That sentence was corrected on main in 6e5181e. This is the
input side and it is new.

**Why a subclass and a separate trainer, and not a key on the port.**
``src/aanca/egnca.py``, ``scripts/train_egnca.py``, ``configs/egnca.toml`` and
``scripts/train_denoise.py`` are pinned bit-for-bit by
``tests/test_conditioned.py::test_the_four_protected_files_are_unchanged``, and
the pin is not only about quoted results: ``scripts/prior_fixed_point.py`` and
``scripts/denoise_floor.py`` **refuse** a checkpoint missing any key the
trainer's ``build_schema()`` defines, so a key added to the denoiser's schema
would break both probes against ``runs/mvp/best.pt``, the very checkpoint they
exist to measure. ``src/aanca/conditioned.py`` made the same call for the same
reason and this follows it exactly: a subclass here, a wrapping trainer there.

**Both settings default OFF**, and with both off this class is the published
port: ``edge_dim`` stays 0, no embedding is constructed, so no extra parameter
and no extra RNG draw exists and a run under the same seed is bit-identical to
``EGNCARule``'s. ``tests/test_seqcond.py`` asserts that identity against a
freshly seeded ``EGNCARule`` rather than leaving it as a claim here.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch
from torch import Tensor, nn

from . import residue_constants as rc
from .egnca import PUBLISHED_COUNT, EGNCARule
from .torch_graph import FeatureTopology, sequence_links

#: Embedding rows for the node features: the twenty standard types in
#: ``residue_constants.AA3`` order, plus one for "not one of them". The extra
#: row is not defensive padding -- ``feature_topology`` would raise on an
#: unknown ``resname`` today, so it is unreachable through that path, but
#: :func:`residue_types` also accepts an all-zero one-hot row and a silent
#: fallback to ``ALA`` (index 0) would be indistinguishable in every column of
#: the log from a real alanine.
N_RESIDUE_TYPES = len(rc.AA3) + 1

#: The row meaning "not one of the twenty".
UNKNOWN_TYPE = len(rc.AA3)

#: Upper edges of the ``|i - j|`` buckets, log2-spaced: ``1``, ``2-3``,
#: ``4-7``, ``8-15``, ``16-31``, ``32+``. Six buckets, as a one-hot.
#:
#: **One-hot log buckets rather than a raw scalar, and the reason is this
#: config's own divergence story.** ``configs/egnca.toml``'s long comment
#: records what happens when an unnormalised magnitude enters ``phi_m``: the
#: squared distance arrives raw, ``phi_x``'s scalar comes out close to linear in
#: it, and a crop whose longest contact edge starts above ~23 A runs away to
#: 1e30 A in four steps. ``|i - j|`` runs 1 to 127 at ``crop_size = 128``, so a
#: raw separation would be a second unnormalised magnitude in the same input,
#: twelve times the scale of the typical squared distance it sits beside. Every
#: channel here is in ``[0, 1]`` (or ``[-1, 1]`` for the sign) by construction.
#:
#: Log2-spaced rather than uniform because the thing being distinguished is
#: not metric: ``1`` against ``2`` is the peptide bond against a turn, and
#: ``64`` against ``65`` is nothing at all. This is the relative-position
#: bucketing of the structure-prediction literature at a sixth of the usual
#: resolution, because the rule it feeds holds 5,328 parameters.
SEPARATION_BOUNDS = (2, 4, 8, 16, 32)

#: Width of :func:`sequence_edge_features`: a bonded flag, ``sign(i - j)``, and
#: the six one-hot buckets.
SEQ_EDGE_DIM = 2 + len(SEPARATION_BOUNDS) + 1


def residue_types(topo: FeatureTopology) -> Tensor:
    """``(R,)`` long: each residue's amino-acid type, from the SEQUENCE.

    **Provenance, because the whole point of this arm is where this number
    comes from.** ``topo.aa_onehot`` is filled in
    ``torch_graph.feature_topology`` by the single line
    ``aa_onehot[r, aa_index[res.resname]] = 1.0``. ``res.resname`` is a
    three-letter string on the parsed residue; ``aa_index`` is a lookup built
    from ``residue_constants.AA3``. No coordinate, no distance and no contact
    enters it, and the field is documented on ``FeatureTopology`` itself as
    "depends on sequence, not coordinates". ``tests/test_seqcond.py`` pins that
    the other way round as well, by rotating and rescaling the coordinates and
    asserting the types do not move.

    An all-zero row -- a residue whose type was never set -- maps to
    :data:`UNKNOWN_TYPE` rather than to index 0, which would be a silent
    alanine.
    """
    onehot = topo.aa_onehot
    if onehot.dim() != 2 or onehot.shape[-1] != len(rc.AA3):
        raise ValueError(
            f"aa_onehot must be (R, {len(rc.AA3)}), got {tuple(onehot.shape)}"
        )
    known = onehot.sum(dim=-1) > 0
    types = onehot.argmax(dim=-1)
    return torch.where(
        known, types, torch.full_like(types, UNKNOWN_TYPE)
    ).to(torch.long)


def sequence_edge_features(
    neighbours: Tensor, links: Tensor, dtype: torch.dtype = torch.float32
) -> Tensor:
    """``(R, K, SEQ_EDGE_DIM)``: what the chain says about each selected edge.

    ``neighbours`` is ``torch_graph``'s ``(R, K)`` index tensor, so row ``i``
    column ``c`` is the edge ``(i, j = neighbours[i, c])``. The channels, in
    order:

    ``0``
        **The bonded flag.** ``|i - j| == 1`` *and* the two are actually
        peptide-linked, which is ``links`` --
        ``torch_graph.sequence_links``, i.e. same chain id and consecutive
        residue numbers. Adjacency in the crop's row order is not a bond: a
        spatial crop can place two residues side by side that a chain break
        separates, and ``select_neighbours`` already uses exactly this tensor to
        decide which pairs to force into the candidate set.
    ``1``
        ``sign(i - j)`` in ``{-1, 0, +1}``. One channel, because direction along
        the chain is one bit of information and ``m_ij`` is already asymmetric
        in ``(h_i, h_j)``; without it the N-terminal and C-terminal neighbours
        of a residue are the same edge.
    ``2..7``
        A one-hot over :data:`SEPARATION_BOUNDS`' log2 buckets of ``|i - j|``.

    A padded slot carries neighbour index 0 and a false mask, so its features
    are whatever row 0 implies -- meaningless and never read, because
    ``EGNCARule.forward`` multiplies every message by the mask. Nothing here
    depends on the mask, which is why it is not a parameter.
    """
    if neighbours.dim() != 2:
        raise ValueError(f"neighbours must be (R, K), got {tuple(neighbours.shape)}")
    n_res = neighbours.shape[0]
    if links.shape != (max(n_res - 1, 0),):
        raise ValueError(
            f"links must be ({max(n_res - 1, 0)},) for {n_res} residues, got "
            f"{tuple(links.shape)}"
        )
    device = neighbours.device
    rows = torch.arange(n_res, device=device).unsqueeze(-1)  # i
    delta = rows - neighbours  # i - j
    separation = delta.abs()

    adjacent = separation == 1
    # ``links[min(i, j)]`` is "is this residue bonded to the next one", so the
    # lower index of the pair is the one to look up. Clamped because a
    # non-adjacent or padded slot still has to index something; ``adjacent``
    # then discards it.
    lower = torch.minimum(rows.expand_as(neighbours), neighbours)
    lower = lower.clamp(max=max(n_res - 2, 0))
    linked = (
        links.to(device)[lower]
        if n_res > 1
        else torch.zeros_like(adjacent)
    )
    bonded = (adjacent & linked).to(dtype)

    sign = torch.sign(delta).to(dtype)

    bounds = torch.tensor(SEPARATION_BOUNDS, device=device, dtype=separation.dtype)
    # ``right=True`` gives ``bounds[b - 1] <= v < bounds[b]``, so 1 -> 0,
    # 2-3 -> 1, 4-7 -> 2, 8-15 -> 3, 16-31 -> 4, 32+ -> 5.
    bucket = torch.bucketize(separation, bounds, right=True)
    onehot = torch.nn.functional.one_hot(
        bucket, num_classes=len(SEPARATION_BOUNDS) + 1
    ).to(dtype)

    return torch.cat([bonded.unsqueeze(-1), sign.unsqueeze(-1), onehot], dim=-1)


class SeqCondEGNCARule(EGNCARule):
    """Gala's rule with the primary sequence on its nodes and its edges.

    Everything about the rule -- the four equations, the five published
    settings, ``phi_x``'s zero-initialised unbiased output layer, PairNorm --
    is :class:`EGNCARule`'s, inherited and not restated. Two switches add to it,
    both **off by default**:

    ``residue_identity``
        ``h`` at step 0 is ``residue_embedding(type)`` instead of all ones.
        A learned embedding rather than a 20-wide one-hot because ``hidden_dim``
        is 16: a one-hot does not fit, and padding it to 20 would widen ``h``
        and with it every layer of all three MLPs. 21 x 16 = 336 parameters.
    ``sequence_edges``
        ``edge_dim`` becomes :data:`SEQ_EDGE_DIM` and the inherited
        ``edge_attr`` slot is filled by :func:`sequence_edge_features`.
        8 x 32 = 256 parameters in ``phi_m``'s widened first layer.

    **The sequence is current state on the module**, set through
    :meth:`sequenced_on`, exactly as ``ConditionedEGNCARule`` holds its label
    and for the same reason: it lets ``egnca_rollout``, ``egnca_step``,
    ``egnca_objective``, ``denoise_objective`` and ``run_to_fixed_point`` be
    *imported and called unchanged* rather than forked to thread one more
    argument through four layers. The context manager restores the previous
    sequence on exit, so a forgotten reset cannot leak one crop's identities
    into the next -- and an unset sequence **raises** rather than falling back
    to all ones, because a silently unconditioned run is the failure this whole
    arm exists to undo.

    **Equivariance is preserved by construction.** Both additions are
    E(n)-invariant scalars entering the invariant branch: the embedding enters
    through ``h``, the edge features through ``e_ij``, which is the same place
    the squared distance enters, and ``phi_x``'s output still only scales
    ``x_i - x_j``. It is tested anyway in ``tests/test_seqcond.py``, with the
    live kNN graph, to the 1e-4 the other arms are tested at.
    """

    def __init__(
        self,
        hidden_dim: int = 16,
        message_dim: int = 32,
        has_coord_act: bool = True,
        is_residual: bool = True,
        activation: str = "tanh",
        norm_type: str = "pn",
        residue_identity: bool = False,
        sequence_edges: bool = False,
    ) -> None:
        if not isinstance(residue_identity, bool) or not isinstance(
            sequence_edges, bool
        ):
            raise ValueError(
                "residue_identity and sequence_edges are switches and must be "
                f"bools, got {residue_identity!r} and {sequence_edges!r}"
            )
        super().__init__(
            hidden_dim=hidden_dim,
            message_dim=message_dim,
            edge_dim=SEQ_EDGE_DIM if sequence_edges else 0,
            has_coord_act=has_coord_act,
            is_residual=is_residual,
            activation=activation,
            norm_type=norm_type,
        )
        self.residue_identity = residue_identity
        self.sequence_edges = sequence_edges
        # **Constructed only when asked for, and only after ``super().__init__``
        # has drawn the three MLPs' weights.** Both halves matter for the
        # bit-identity claim in this module's docstring: an unused
        # ``nn.Embedding`` would still be a parameter in ``state_dict`` and in
        # ``parameter_count``, and one drawn *before* the MLPs would shift every
        # subsequent draw from the global generator and change the port's
        # weights at a fixed seed.
        self.residue_embedding = (
            nn.Embedding(N_RESIDUE_TYPES, hidden_dim) if residue_identity else None
        )
        self._residue_types: Tensor | None = None
        self._links: Tensor | None = None

    # -- the sequence this rule is currently reading -----------------------

    @contextmanager
    def sequenced_on(self, topo: FeatureTopology):
        """Run a block with this topology's sequence set, and restore it after.

        The restore is the point: a rollout left holding the previous crop's
        residue types would be a measurement of the wrong protein, and with
        matching chain lengths nothing in the printed table would say so.
        """
        previous = (self._residue_types, self._links)
        self._residue_types = residue_types(topo)
        self._links = sequence_links(topo, topo.atom_mask.device)
        try:
            yield self
        finally:
            self._residue_types, self._links = previous

    def _require(self, name: str, value: Tensor | None) -> Tensor:
        if value is None:
            raise ValueError(
                f"this rule was built to read the sequence and no {name} is "
                "set -- call it inside `with rule.sequenced_on(topo):`. "
                "Falling back to the unconditioned input would reproduce the "
                "arm this one exists to replace and nothing would say so."
            )
        return value

    # -- the two additions -------------------------------------------------

    def initial_hidden(self, n_residues: int, device=None, dtype=None) -> Tensor:
        """``h`` at step 0: the residue type's embedding row, or all ones.

        With ``residue_identity`` off this is ``EGNCARule.initial_hidden``
        verbatim, by delegation rather than by copy.

        **The embedding is differentiable here and that is deliberate.** The
        start state is part of what the rule learns, so the rows are trained by
        the same backward pass as the three MLPs rather than being a fixed
        random code.
        """
        if not self.residue_identity:
            return super().initial_hidden(n_residues, device=device, dtype=dtype)
        types = self._require("sequence", self._residue_types)
        if types.shape != (n_residues,):
            raise ValueError(
                f"the sequence set on this rule has {types.shape[0]} residues "
                f"and {n_residues} were asked for -- the topology the rollout "
                "runs on is not the one `sequenced_on` was given"
            )
        assert self.residue_embedding is not None
        weight = self.residue_embedding.weight
        rows = self.residue_embedding(types.to(weight.device))
        return rows.to(dtype=dtype or torch.get_default_dtype()).to(
            device if device is not None else rows.device
        )

    def edge_features(self, neighbours: Tensor, dtype: torch.dtype) -> Tensor:
        """``e_ij`` for this selection: :func:`sequence_edge_features`, bound.

        Called from :meth:`forward` with whatever ``neighbours`` that step was
        handed, which is what makes the features rebuild with the graph: under
        ``native_edges = false`` ``egnca_rollout`` reselects from the live
        coordinates every step and passes the new indices straight through.
        """
        links = self._require("sequence", self._links)
        return sequence_edge_features(neighbours, links, dtype=dtype)

    def forward(
        self,
        x: Tensor,
        h: Tensor,
        neighbours: Tensor,
        edge_mask: Tensor,
        edge_attr: Tensor | None = None,
        moving: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """One CA step, with the chain's own features in every edge's ``e_ij``.

        An explicitly passed ``edge_attr`` wins, so the inherited contract still
        holds and a test can feed a chosen vector straight in. When none is
        passed -- which is every call ``egnca_step`` makes -- the features are
        built from ``neighbours`` here, on this step's graph.
        """
        if self.sequence_edges and edge_attr is None:
            edge_attr = self.edge_features(neighbours, dtype=x.dtype)
        return super().forward(x, h, neighbours, edge_mask, edge_attr, moving)


def name_snapshots_after(trainer: str) -> None:
    """Make ``config.snapshot`` name ``trainer``, whatever its caller asks for.

    ``runs/<tag>/config.toml`` is written by the imported trainer's own
    ``main()``, which hard-codes its own path in that header -- and that file is
    pinned, so the substitution has to happen here. A snapshot naming the wrong
    trainer sends its reader to a script that refuses every one of its keys.

    **Idempotent and un-chained, and that is not a detail.** The first version
    of this captured ``config.snapshot`` at import time in each wrapping
    trainer, so importing both in one process -- which
    ``tests/test_seqcond.py`` does -- left the second wrapping the first and
    every snapshot it wrote named the first trainer. The pristine function is
    stashed once and every later call rebuilds from it.
    """
    from . import config

    original = getattr(config, "_unpatched_snapshot", None) or config.snapshot
    config._unpatched_snapshot = original
    wanted = trainer

    # ``train_egnca.main`` and ``train_denoise.main`` both pass the name as the
    # keyword ``trainer=``, so the parameter has to exist under that name -- and
    # be discarded.
    def snapshot(args, section, source, trainer=None):
        return original(args, section, source, trainer=wanted)

    config.snapshot = snapshot


def sequence_cost(
    hidden_dim: int = 16,
    message_dim: int = 32,
    residue_identity: bool = True,
    sequence_edges: bool = True,
) -> int:
    """What the sequence costs in parameters, derived rather than quoted.

    ``N_RESIDUE_TYPES * hidden_dim`` for the node embedding plus
    ``SEQ_EDGE_DIM * message_dim`` for ``phi_m``'s widened first layer. Added to
    :data:`egnca.PUBLISHED_COUNT` this is the whole count, and
    ``tests/test_seqcond.py`` checks that identity against the module's own
    ``parameter_count()`` so the two cannot drift.
    """
    total = 0
    if residue_identity:
        total += N_RESIDUE_TYPES * hidden_dim
    if sequence_edges:
        total += SEQ_EDGE_DIM * message_dim
    return total


#: Both switches on at the published widths: 5,328 + 336 + 256 = 5,920. Still
#: the paper's "5K" to one significant figure, which is load-bearing for the
#: framing: if this arm needed to grow the rule to work, the "one small local
#: rule" claim is what would be traded away, and that trade gets argued before
#: it is made.
SEQCOND_COUNT = PUBLISHED_COUNT + sequence_cost()
