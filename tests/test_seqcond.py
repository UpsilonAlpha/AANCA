"""The sequence-conditioned arm, and a crippling for every claim it makes.

``tests/test_egnca.py``'s discipline: each test names the thing it would catch
if the wiring were cut. The claims here are unusually easy to make falsely,
because every one of them is about *where a number came from* rather than about
what it is -- a residue type read out of the native coordinates looks exactly
like one read out of the sequence in every printed column.

====================================== ======================================
claim                                  cripple it by
====================================== ======================================
both switches are off by default        flipping a default
off is bit-identical to the port        constructing the embedding anyway
identity reaches ``h`` at step 0        leaving ``initial_hidden`` inherited
identity comes from the SEQUENCE        deriving it from a contact pattern
a bonded edge differs from a spatial    dropping the bonded channel
  one at the same distance
the bond flag means PEPTIDE-linked      using ``|i - j| == 1`` alone
the features follow the graph           building them once outside the loop
the separation encoding is bounded      passing a raw ``|i - j|``
an unset sequence is an error           falling back to all ones
the rule stays equivariant              letting a feature touch ``phi_x``
                                          outside the invariant branch
the wrapping trainers are wrappers      copying the training loop
the four protected files are untouched  editing the port instead
====================================== ======================================

**The one in the middle is the one the registration turns on.**
``docs/claims/the-generation-arm-received-no-information-that-differs-between-targets.md``
records that "``i`` and ``i+1`` sit at 3.80 A" was not representable as a
function of the rule's input, because ``phi_m`` saw one squared distance and
two all-ones hidden vectors for a bonded pair and for a spatial pair alike.
:func:`test_a_bonded_edge_and_a_spatial_edge_at_the_same_distance_differ` is
that statement as an assertion. It is the test that would have failed before
this arm existed, and it is the reason the arm exists.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch

from aanca import config as run_config
from aanca import residue_constants as rc
from aanca.egnca import (
    PUBLISHED_COUNT,
    EGNCARule,
    EGNCAState,
    ca_positions,
    egnca_neighbours,
    egnca_rollout,
)
from aanca.seqcond import (
    N_RESIDUE_TYPES,
    SEPARATION_BOUNDS,
    SEQ_EDGE_DIM,
    SEQCOND_COUNT,
    UNKNOWN_TYPE,
    SeqCondEGNCARule,
    residue_types,
    sequence_cost,
    sequence_edge_features,
)
from aanca.structure import load_protein
from aanca.torch_graph import feature_topology, sequence_links

ROOT = Path(__file__).resolve().parent.parent
NATIVE = ROOT / "data" / "raw" / "1UBQ.pdb"
SEQCOND_CONFIG = ROOT / "configs" / "seqcond.toml"
SEQDENOISE_CONFIG = ROOT / "configs" / "seqdenoise.toml"

RUNTIME = argparse.Namespace(
    device="auto", max_seconds=0.0, stop_file=None, resume=False
)


@pytest.fixture(scope="module")
def ubiquitin():
    topo, coords = feature_topology(load_protein(NATIVE))
    return topo, coords


def rotation(degrees: float, dtype) -> torch.Tensor:
    """``tests/test_egnca.py``'s rotation, so the files turn alike."""
    axis = torch.tensor([0.3, -0.7, 0.65])
    axis = axis / axis.norm()
    angle = torch.tensor(degrees * math.pi / 180.0)
    k = torch.tensor([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ])
    turn = torch.eye(3) + torch.sin(angle) * k + (1 - torch.cos(angle)) * (k @ k)
    return turn.to(dtype)


def _rule(seed: int = 0, gain: float = 0.3, double: bool = False, **kwargs):
    """``tests/test_egnca.py::_rule``, on this subclass.

    The perturbation of ``phi_x``'s output layer is that file's, for its reason:
    the authors zero it, so an untrained rule emits exactly nothing and every
    "does it move" assertion would be asking about the number 0.
    """
    torch.manual_seed(seed)
    rule = SeqCondEGNCARule(**kwargs)
    for parameter in rule.last_coord_layer.parameters():
        parameter.data.add_(torch.randn_like(parameter) * gain)
    if double:
        rule.double()
    rule.eval()
    return rule


def config_for(script: str) -> Path:
    """The config each wrapping trainer reads."""
    return {
        "train_seqcond": SEQCOND_CONFIG,
        "train_seqdenoise": SEQDENOISE_CONFIG,
    }[script]


def _script(name: str):
    """A ``scripts/`` file as a module, on ``train_conditioned``'s helper."""
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


# -- off by default, and off means the published port ----------------------


def test_both_switches_are_off_by_default():
    """The default is the port, so an existing run cannot be reinterpreted.

    Cripple it by flipping either default and this fails, which is the point:
    the two inputs are a claim about an arm and must never arrive by accident.
    """
    rule = SeqCondEGNCARule()
    assert rule.residue_identity is False
    assert rule.sequence_edges is False
    assert rule.edge_dim == 0
    assert rule.residue_embedding is None


def test_off_is_bit_identical_to_the_published_rule():
    """Same seed, same weights, same ``state_dict`` keys, same count.

    **Both halves of ``__init__``'s ordering are under test here.** An
    ``nn.Embedding`` constructed unconditionally would add 336 parameters and a
    ``state_dict`` key; one constructed *before* ``super().__init__`` would
    shift every subsequent draw from the global generator and silently change
    the port's weights at a fixed seed -- a difference no column would report.
    """
    torch.manual_seed(7)
    published = EGNCARule()
    torch.manual_seed(7)
    ours = SeqCondEGNCARule()

    assert ours.parameter_count() == PUBLISHED_COUNT
    assert set(ours.state_dict()) == set(published.state_dict())
    for key, value in published.state_dict().items():
        assert torch.equal(ours.state_dict()[key], value), key


def test_off_leaves_the_hidden_state_all_ones():
    """``initial_hidden`` delegates rather than overriding when identity is off."""
    rule = SeqCondEGNCARule()
    hidden = rule.initial_hidden(11)
    assert hidden.shape == (11, rule.hidden_dim)
    assert torch.equal(hidden, torch.ones_like(hidden))


def test_off_passes_no_edge_attributes(ubiquitin):
    """With ``sequence_edges`` off the rollout is the port's, down to ``e_ij``.

    Asserted through the inherited contract rather than by inspection: a rule
    built with ``edge_dim = 0`` raises if an ``edge_attr`` of any width arrives,
    so a rollout that completes is a rollout that passed none.
    """
    topo, coords = ubiquitin
    rule = _rule(sequence_edges=False)
    ca = ca_positions(coords, topo).to(rule.dtype)
    state = EGNCAState(ca=ca, hidden=rule.initial_hidden(topo.n_residues))
    out = egnca_rollout(rule, state, topo, 3, coords, k=12, native_edges=False)
    assert torch.isfinite(out.ca).all()


def test_the_parameter_cost_is_derived_and_small():
    """5,328 + 336 + 256 = 5,920, derived block by block rather than quoted.

    Cripple it by changing a width or the bucket count without this file and the
    published ~5K comparison goes stale in prose instead of failing here --
    ``tests/test_egnca.py``'s own reason for pinning 5,328.
    """
    rule = SeqCondEGNCARule(residue_identity=True, sequence_edges=True)
    assert sequence_cost() == N_RESIDUE_TYPES * 16 + SEQ_EDGE_DIM * 32
    assert SEQCOND_COUNT == PUBLISHED_COUNT + sequence_cost()
    assert rule.parameter_count() == SEQCOND_COUNT

    identity_only = SeqCondEGNCARule(residue_identity=True)
    edges_only = SeqCondEGNCARule(sequence_edges=True)
    assert identity_only.parameter_count() == PUBLISHED_COUNT + N_RESIDUE_TYPES * 16
    assert edges_only.parameter_count() == PUBLISHED_COUNT + SEQ_EDGE_DIM * 32


def test_the_switches_are_switches():
    """A non-bool is an error, not a truthy string.

    ``EGNCARule``'s own guard on ``has_coord_act``, extended: a section that set
    ``residue_identity = "false"`` would otherwise enable it.
    """
    with pytest.raises(ValueError, match="switches"):
        SeqCondEGNCARule(residue_identity="true")
    with pytest.raises(ValueError, match="switches"):
        SeqCondEGNCARule(sequence_edges=1)


# -- identity reaches h, and comes from the sequence -----------------------


def test_identity_reaches_the_hidden_state_at_step_zero(ubiquitin):
    """``h`` at step 0 is the embedding row for each residue's type.

    Cripple it by leaving ``initial_hidden`` inherited: the assertion that
    ``h`` is *not* all ones fails, and so does the row-by-row identity.
    """
    topo, _coords = ubiquitin
    rule = SeqCondEGNCARule(residue_identity=True)
    types = residue_types(topo)
    with rule.sequenced_on(topo):
        hidden = rule.initial_hidden(topo.n_residues)

    assert hidden.shape == (topo.n_residues, rule.hidden_dim)
    assert not torch.allclose(hidden, torch.ones_like(hidden))
    expected = rule.residue_embedding(types)
    assert torch.allclose(hidden, expected, atol=0.0)

    # Two residues of the same type share a row; two of different types do not.
    # This is the claim that the embedding is *keyed on the type* rather than on
    # the index, which is what makes it a label and not an address.
    first = {}
    checked_same = checked_different = 0
    for index in range(topo.n_residues):
        kind = int(types[index])
        if kind in first:
            assert torch.equal(hidden[index], hidden[first[kind]])
            checked_same += 1
        else:
            first[kind] = index
    for a in list(first.values())[:4]:
        for b in list(first.values())[:4]:
            if a != b:
                assert not torch.equal(hidden[a], hidden[b])
                checked_different += 1
    assert checked_same and checked_different


def test_identity_comes_from_the_sequence_and_not_from_the_coordinates(ubiquitin):
    """Rotate, translate and rescale the coordinates: the types do not move.

    **The claim this arm lives or dies on.** A residue type derived from a
    contact pattern would be a native-coordinate read dressed as a sequence
    feature, and nothing in the training log would distinguish the two. The
    topology is built once from the parsed residues, so this test asserts the
    positive form as well: the types agree with ``res.resname`` looked up in
    ``residue_constants.AA3`` for every residue.
    """
    topo, coords = ubiquitin
    types = residue_types(topo)

    protein = load_protein(NATIVE)
    expected = torch.tensor(
        [rc.AA3.index(res.resname) for res in protein.residues], dtype=torch.long
    )
    assert torch.equal(types, expected)

    # The featuriser takes coordinates from the same protein, so the only way to
    # ask "would a moved structure change the types" is to move them and
    # refeaturise. ``feature_topology`` reads ``res.resname``; nothing in its
    # loop reads a position.
    turn = rotation(37.0, torch.float64).numpy()
    protein.residues = [
        res.with_coords(res.coords @ turn.T * 3.0 + 100.0)
        for res in protein.residues
    ]
    moved, moved_coords = feature_topology(protein)
    assert not torch.allclose(
        moved_coords[moved.atom_mask], coords[topo.atom_mask].to(moved_coords.dtype)
    ), "the coordinates did not move; the test is vacuous"
    assert torch.equal(residue_types(moved), expected)


def test_an_all_zero_type_row_is_unknown_and_not_alanine(ubiquitin):
    """A residue whose type was never set maps to its own row.

    Cripple it with a bare ``argmax``: index 0 is ``ALA``, and a silently
    alanine residue is indistinguishable from a real one in every column.
    """
    topo, _coords = ubiquitin
    onehot = topo.aa_onehot.clone()
    onehot[3] = 0.0
    patched = type(topo)(**{**vars(topo), "aa_onehot": onehot})
    assert int(residue_types(patched)[3]) == UNKNOWN_TYPE
    assert UNKNOWN_TYPE == len(rc.AA3)


# -- the edge features -----------------------------------------------------


def test_a_bonded_edge_and_a_spatial_edge_at_the_same_distance_differ():
    """**The assertion the registration is about.** Same ``d^2``, different ``m_ij``.

    ``docs/claims/the-generation-arm-received-no-information-that-differs-between-targets.md``:
    with no edge feature marking the peptide bond, "``i`` and ``i+1`` sit at
    3.80 A" is not representable as a function of the rule's input, because a
    bonded pair and a spatial pair at the same distance are **literally the same
    input** to ``phi_m``. Both halves are checked here -- that the old input
    cannot tell them apart, and that this one can -- because the second claim is
    worth nothing without the first.

    Job 33794584 put every virtual bond outside the 3.80 +/- 0.10 A window,
    outlier fraction 1.0000. A rule that cannot represent a constant cannot
    learn it.
    """
    hidden_dim, message_dim = 16, 32
    squared = torch.tensor([[3.8**2]])
    h_i = torch.ones(1, hidden_dim)
    h_j = torch.ones(1, hidden_dim)

    # The port's input for both edges, and it is one tensor: this is the
    # degeneracy.
    torch.manual_seed(0)
    published = EGNCARule(hidden_dim=hidden_dim, message_dim=message_dim)
    plain = published.phi_m(torch.cat([squared, h_i, h_j], dim=-1))
    assert torch.equal(plain, published.phi_m(torch.cat([squared, h_i, h_j], -1)))

    # Three residues in a row, 1-2 peptide-linked, and a fourth that is not
    # bonded to anyone. Edge (1, 2) is bonded; edge (1, 3) is not. Both are
    # given the same squared distance below, so the ONLY difference reaching
    # phi_m is the sequence channel.
    links = torch.tensor([True, True, False])  # 0-1, 1-2 linked; 2-3 not
    # A (4, 2) selection, one row per residue. Row 1 is residue 1's, and its two
    # columns are the edges (1, 2) and (1, 3).
    selection = torch.tensor([[1, 2], [2, 3], [1, 3], [1, 2]])
    features = sequence_edge_features(selection, links)
    bonded_edge = features[1, 0]  # (1, 2): adjacent and linked
    spatial_edge = features[1, 1]  # (1, 3): separation 2, not bonded

    assert float(bonded_edge[0]) == 1.0
    assert float(spatial_edge[0]) == 0.0

    torch.manual_seed(0)
    rule = EGNCARule(
        hidden_dim=hidden_dim, message_dim=message_dim, edge_dim=SEQ_EDGE_DIM
    )
    bonded_message = rule.phi_m(
        torch.cat([squared, h_i, h_j, bonded_edge.unsqueeze(0)], dim=-1)
    )
    spatial_message = rule.phi_m(
        torch.cat([squared, h_i, h_j, spatial_edge.unsqueeze(0)], dim=-1)
    )
    assert not torch.allclose(bonded_message, spatial_message, atol=1e-6)
    separation = float((bonded_message - spatial_message).detach().abs().max())
    assert separation > 1e-3, (
        "the bonded channel reaches phi_m but moves its output by "
        f"{separation:.2e}, which is numerical noise rather than information"
    )


def test_the_bonded_flag_means_peptide_linked_and_not_merely_adjacent():
    """``|i - j| == 1`` is not a bond across a chain break.

    ``select_neighbours`` uses the same ``links`` tensor to decide which pairs
    to force into the candidate set, so a flag that ignored it would mark as
    bonded exactly the pairs the selector forces and no others -- which is the
    cripple: the feature would then be "was this edge forced", a property of the
    graph builder, not of the chain.
    """
    links = torch.tensor([True, False, True])  # 0-1 and 2-3 linked; 1-2 broken
    selection = torch.tensor([[1, 2], [0, 2], [1, 3], [2, 0]])
    features = sequence_edge_features(selection, links)
    assert float(features[0, 0][0]) == 1.0  # (0, 1): linked
    assert float(features[1, 0][0]) == 1.0  # (1, 0): linked, other direction
    assert float(features[1, 1][0]) == 0.0  # (1, 2): adjacent, NOT linked
    assert float(features[2, 1][0]) == 1.0  # (2, 3): linked
    assert float(features[0, 1][0]) == 0.0  # (0, 2): separation 2


def test_the_separation_encoding_is_signed_bucketed_and_bounded():
    """``sign(i - j)`` plus six log2 buckets, every channel in ``[-1, 1]``.

    Cripple it with a raw ``|i - j|``: at ``crop_size = 128`` that is a second
    unnormalised magnitude in ``phi_m``'s input, twelve times the scale of the
    squared distance beside it, and ``configs/egnca.toml``'s own comment records
    what the first one did to this rule.
    """
    n_res = 200
    links = torch.ones(n_res - 1, dtype=torch.bool)
    rows = torch.arange(n_res).unsqueeze(-1)
    offsets = torch.tensor([1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 99])
    selection = (rows + offsets).clamp(max=n_res - 1)
    features = sequence_edge_features(selection, links)

    assert features.shape[-1] == SEQ_EDGE_DIM
    assert float(features.abs().max()) <= 1.0

    # Row 0: j = the offsets themselves, so i - j is negative throughout.
    assert torch.all(features[0, :, 1] == -1.0)
    # Downstream of i, the sign flips.
    reverse = sequence_edge_features((rows - offsets).clamp(min=0), links)
    assert torch.all(reverse[n_res - 1, :, 1] == 1.0)

    buckets = features[0, :, 2:].argmax(dim=-1)
    assert buckets.tolist() == [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    assert len(SEPARATION_BOUNDS) + 1 == 6
    # Exactly one bucket is set per edge: an argmax over a non-one-hot block
    # would read as a bucket and be wrong without failing.
    assert torch.all(features[:, :, 2:].sum(-1) == 1.0)


def test_the_features_follow_the_graph(ubiquitin):
    """Rebuilt from ``neighbours``, so a live rebuild rebuilds them too.

    Cripple it by computing the features once outside the rollout loop: with
    ``native_edges = false`` the selection changes every step, and a stale
    ``e_ij`` would attach each edge's features to whichever edge now occupies
    that column -- a wrong answer that still trains.
    """
    topo, coords = ubiquitin
    rule = _rule(sequence_edges=True)
    links = sequence_links(topo, coords.device)

    first = egnca_neighbours(coords, topo, k=12).neighbours
    moved = coords + torch.randn(coords.shape, generator=torch.Generator().manual_seed(3))
    second = egnca_neighbours(moved, topo, k=12).neighbours
    assert not torch.equal(first, second), "the graph did not move; test is vacuous"

    with rule.sequenced_on(topo):
        a = rule.edge_features(first, dtype=torch.float32)
        b = rule.edge_features(second, dtype=torch.float32)
    assert not torch.equal(a, b)
    assert torch.equal(a, sequence_edge_features(first, links))
    assert torch.equal(b, sequence_edge_features(second, links))


def test_the_rollout_supplies_the_features_itself(ubiquitin):
    """``egnca_rollout`` is called unmodified and the features still arrive.

    The rule is built with ``edge_dim = SEQ_EDGE_DIM`` and the inherited
    ``forward`` **raises** when such a rule gets no ``edge_attr``, so a rollout
    that completes is a rollout in which ``forward`` built them. That is the
    assertion; the finiteness is incidental.
    """
    topo, coords = ubiquitin
    rule = _rule(sequence_edges=True, residue_identity=True)
    with rule.sequenced_on(topo):
        ca = ca_positions(coords, topo).to(rule.dtype)
        state = EGNCAState(ca=ca, hidden=rule.initial_hidden(topo.n_residues))
        out = egnca_rollout(rule, state, topo, 4, coords, k=12, native_edges=False)
    assert torch.isfinite(out.ca).all()
    assert not torch.allclose(out.ca, ca)


# -- an unset sequence is an error -----------------------------------------


def test_an_unset_sequence_raises_rather_than_falling_back(ubiquitin):
    """Both paths, because a silent all-ones fallback is the arm it replaces.

    Cripple it by returning ``super().initial_hidden(...)`` when the sequence is
    unset: the run would be the null arm, every column would look normal, and
    the only evidence would be a number that did not move.
    """
    topo, coords = ubiquitin
    rule = SeqCondEGNCARule(residue_identity=True, sequence_edges=True)
    with pytest.raises(ValueError, match="sequenced_on"):
        rule.initial_hidden(topo.n_residues)
    with pytest.raises(ValueError, match="sequenced_on"):
        rule.edge_features(torch.zeros(4, 3, dtype=torch.long), torch.float32)


def test_the_sequence_is_restored_on_exit(ubiquitin):
    """A nested block leaves the outer sequence exactly as it was."""
    topo, _coords = ubiquitin
    rule = SeqCondEGNCARule(residue_identity=True)
    assert rule._residue_types is None
    with rule.sequenced_on(topo):
        outer = rule._residue_types
        with rule.sequenced_on(topo):
            pass
        assert rule._residue_types is outer
    assert rule._residue_types is None


def test_a_sequence_of_the_wrong_length_raises(ubiquitin):
    """The topology the rollout runs on must be the one that was set.

    The failure this catches is specific and would otherwise be silent only
    sometimes: the trainer re-crops on every visit, so a rule still holding the
    previous crop's sequence would raise on a length mismatch and *not* raise
    when the two crops happened to match -- the second case being a measurement
    of the wrong protein. The restore in ``sequenced_on`` is what prevents it;
    this is the belt.
    """
    topo, _coords = ubiquitin
    rule = SeqCondEGNCARule(residue_identity=True)
    with rule.sequenced_on(topo):
        with pytest.raises(ValueError, match="not the one"):
            rule.initial_hidden(topo.n_residues - 1)


# -- equivariance ----------------------------------------------------------


def test_the_conditioned_rule_is_still_equivariant(ubiquitin):
    """Rotate and translate the start state: the output follows, to 1e-4.

    The tolerance and the method are ``tests/test_egnca.py``'s and
    ``tests/test_conditioned.py``'s, with the **live** kNN graph, which is the
    setting this arm runs in. Both additions are invariant scalars entering the
    invariant branch -- the embedding through ``h``, the features through
    ``e_ij`` -- so equivariance is preserved by construction; it is tested
    because "by construction" is how the project's frame arms were wrong.
    """
    topo, coords = ubiquitin
    rule = _rule(double=True, residue_identity=True, sequence_edges=True)
    turn = rotation(53.0, torch.float64)
    shift = torch.tensor([4.0, -9.0, 2.5], dtype=torch.float64)

    with rule.sequenced_on(topo):
        ca = ca_positions(coords, topo).to(torch.float64)
        hidden = rule.initial_hidden(topo.n_residues, dtype=torch.float64)
        plain = egnca_rollout(
            rule,
            EGNCAState(ca=ca, hidden=hidden.clone()),
            topo,
            5,
            coords,
            k=12,
            native_edges=False,
        )
        turned_coords = coords @ turn.T + shift
        turned = egnca_rollout(
            rule,
            EGNCAState(ca=ca @ turn.T + shift, hidden=hidden.clone()),
            topo,
            5,
            turned_coords,
            k=12,
            native_edges=False,
        )
    expected = plain.ca @ turn.T + shift
    assert torch.allclose(turned.ca, expected, atol=1e-4)
    assert torch.allclose(turned.hidden, plain.hidden, atol=1e-4)


def test_the_embedding_is_trained_by_the_same_backward_pass(ubiquitin):
    """A gradient reaches the embedding rows and ``phi_m``'s new columns.

    Cripple it by detaching ``initial_hidden``'s output or by building the edge
    features under ``no_grad``: the arm would carry 592 frozen random
    parameters and would read as "the input did not help".
    """
    topo, coords = ubiquitin
    rule = _rule(residue_identity=True, sequence_edges=True)
    rule.train()
    with rule.sequenced_on(topo):
        ca = ca_positions(coords, topo).to(rule.dtype)
        state = EGNCAState(ca=ca, hidden=rule.initial_hidden(topo.n_residues))
        out = egnca_rollout(rule, state, topo, 3, coords, k=12, native_edges=False)
    out.ca.pow(2).sum().backward()
    assert rule.residue_embedding.weight.grad is not None
    assert float(rule.residue_embedding.weight.grad.abs().sum()) > 0.0
    first = rule.phi_m[0].weight.grad
    assert first is not None
    assert float(first[:, -SEQ_EDGE_DIM:].abs().sum()) > 0.0


# -- the trainers are wrappers, and the port is untouched ------------------


@pytest.mark.parametrize(
    ("script", "wrapped"),
    [("train_seqcond", "train_egnca"), ("train_seqdenoise", "train_denoise")],
)
def test_the_trainer_wraps_rather_than_copies(script, wrapped):
    """The reuse is real: the loop is imported, not forked.

    ``tests/test_conditioned.py``'s pattern. A copy would let the two arms
    drift and an import cannot, which is what makes "the only difference is the
    sequence" a checkable statement rather than a claim in a docstring. The
    length bound is the blunt half: these files are wrappers and a training loop
    does not fit in them.
    """
    source = (ROOT / "scripts" / f"{script}.py").read_text(encoding="utf-8")
    assert f'_module("{wrapped}")' in source
    for absent in (
        "RepackingDataset(",
        "clip_grad_norm_",
        "optimiser.step()",
        "_SkipUpdate(",
        "ckpt.save(",
    ):
        assert absent not in source, (
            f"{script}.py carries {absent!r}, which belongs to {wrapped}.py -- "
            "a copied loop is a loop that can drift"
        )
    assert len(source.splitlines()) < 260


@pytest.mark.parametrize(
    ("script", "config", "section"),
    [
        ("train_seqcond", SEQCOND_CONFIG, "seqcond"),
        ("train_seqdenoise", SEQDENOISE_CONFIG, "seqgen"),
    ],
)
def test_the_schema_and_the_config_agree(script, config, section):
    """Base complete, the arm resolvable, and the two keys live in it.

    ``aanca.config.check_base_is_complete`` is what stops a recorded run being
    reinterpreted by a later default, and the two new keys are exactly the sort
    of key that would otherwise be missing from it.
    """
    module = _script(script)
    schema = module.build_schema()
    data = run_config.load(config)
    run_config.check_base_is_complete(data, schema)

    args = run_config.to_namespace(
        schema, run_config.resolve(data, section), section, RUNTIME
    )
    assert args.residue_identity is True
    assert args.sequence_edges is True
    assert args.native_edges is False, (
        "the arm must run on the LIVE graph: the native contact graph is close "
        "to a complete specification of the answer"
    )

    control = run_config.to_namespace(
        schema, run_config.resolve(data, "nullinput"), "nullinput", RUNTIME
    )
    assert control.residue_identity is False
    assert control.sequence_edges is False

    rule = module.build_rule(args)
    assert rule.residue_identity and rule.sequence_edges
    assert module.build_rule(control).parameter_count() == PUBLISHED_COUNT


@pytest.mark.parametrize(
    ("script", "wrapped", "names"),
    [
        ("train_seqcond", "train_egnca", ("build_schema", "build_rule", "egnca_objective")),
        (
            "train_seqdenoise",
            "train_denoise",
            ("build_schema", "build_rule", "denoise_objective", "run_to_fixed_point"),
        ),
    ],
)
def test_install_replaces_every_global_the_loop_reads(script, wrapped, names):
    """``install()`` actually rebinds the names the imported ``main()`` calls.

    This is the test for the one way a wrapper can fail silently: the trainer's
    ``main()`` resolves these as module globals, so a name left unpatched means
    the loop runs the *published* rule or the *published* objective under the
    new section's tag, and the log would say nothing.
    """
    module = _script(script)
    target = getattr(module, "port", None) or getattr(module, "denoise")
    before = {name: getattr(target, name) for name in names}
    module.install()
    for name in names:
        assert getattr(target, name) is not before[name], name

    # **Called AFTER install, and this is not ceremony.** The first version of
    # these wrappers read the originals off the module at call time, so the
    # first thing ``main()`` did after installing was call its own replacement:
    # ``--list-sections`` died with a ``RecursionError`` 994 frames deep. The
    # originals are now bound at import, and this is the assertion that keeps
    # them bound.
    assert module.build_schema() is not None
    assert module.build_rule(
        run_config.to_namespace(
            module.build_schema(),
            run_config.resolve(run_config.load(config_for(script)), "nullinput"),
            "nullinput",
            RUNTIME,
        )
    ).parameter_count() == PUBLISHED_COUNT
    assert run_config.snapshot(
        argparse.Namespace(seed=0), "x", "y"
    ).count(f"scripts/{script}.py")


def test_the_four_protected_files_are_still_unchanged():
    """``tests/test_conditioned.py``'s pin, asserted from this arm's own file.

    **Stated here because this arm is the one that wanted to break it.** The
    brief for the work was written as an edit to ``src/aanca/egnca.py``,
    ``scripts/train_egnca.py``, ``configs/egnca.toml`` and
    ``scripts/train_denoise.py`` -- which are exactly the four pinned files, and
    the pin is not stylistic: ``scripts/prior_fixed_point.py`` and
    ``scripts/denoise_floor.py`` refuse a checkpoint missing any key their named
    trainer's ``build_schema()`` defines, so a key added to the denoiser's
    schema breaks both probes against ``runs/mvp/best.pt``. Hence a subclass and
    two wrapping trainers.
    """
    pin = _pin_table()
    assert len(pin) == 4
    for relative, digest in pin.items():
        text = (ROOT / relative).read_text(encoding="utf-8").replace("\r\n", "\n")
        found = hashlib.sha256(text.encode("utf-8")).hexdigest()
        assert found == digest, f"{relative} has changed"


def _pin_table() -> dict[str, str]:
    """``tests/test_conditioned.py``'s ``PROTECTED`` table, imported not restated.

    Two copies of four digests would drift, and the drift would show up as this
    test passing against a stale pin.
    """
    spec = importlib.util.spec_from_file_location(
        "test_conditioned_pin", ROOT / "tests" / "test_conditioned.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("test_conditioned_pin", module)
    spec.loader.exec_module(module)
    return module.PROTECTED
