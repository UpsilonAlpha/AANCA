"""The local energy arm, and a crippling for every claim it makes.

``tests/test_egnca.py``'s discipline, and ``tests/test_seqcond.py``'s table: each
test names the thing it would catch if the wiring were cut.

========================================= ====================================
claim                                     cripple it by
========================================= ====================================
every new switch is off by default         flipping a default
off is bit-identical to the sequence rule  building ``phi_e`` anyway
the displacement is an autograd gradient   emitting it from a head again
  of a scalar
``E`` is invariant to rotation             letting a direction into ``phi_e``
  and translation
``-grad E`` is therefore equivariant       scaling something other than
                                             ``x_i - x_j``
``e_i``'s SUPPORT IS BOUNDED               pooling anything over the structure
``E`` is extensive, no ``1/N``             dividing by the residue count
distances alone are O(3)-invariant         pretending the mirror problem is
                                             gone
the chiral channel breaks O(3) to SO(3)    using an unsigned quantity
the chiral channel PERMITS handedness      deriving it from secondary
  rather than determining it                 structure
``phi_x`` is gone, not merely unused       leaving 1,088 dead parameters
the sigma weighting makes the band one     dropping ``lambda(sigma)``
  task
the trainer is a wrapper                   copying the training loop
the four protected files are untouched     editing the port instead
========================================= ====================================

**THE LOAD-BEARING ONE IS THE BOUNDED-SUPPORT TEST**, and it is
:func:`test_e_i_is_unchanged_by_a_residue_outside_its_neighbourhood`. The whole
design claim of this arm is that ``e_i`` reads residue ``i``'s neighbourhood and
nothing else, so that claim is asserted as **bit-equality** after a 50 A kick to
a residue outside ``N(i)`` -- not a tolerance -- with a companion assertion that
a kick *inside* ``N(i)`` does move ``e_i``. Without the companion, a rule that
ignored its coordinates entirely would pass.

**THE SECOND MOST LOAD-BEARING IS THE SYMMETRY OF THE JACOBIAN**, and it is
measured rather than asserted: a conservative field's Jacobian is a Hessian and
is symmetric. :func:`test_the_displacement_field_has_a_symmetric_jacobian`
measures it on this rule and
:func:`test_the_emitted_field_does_not_have_a_symmetric_jacobian` measures its
absence on ``SeqCondEGNCARule``'s emitted field, on the same structure and the
same graph. The pair is what makes "conservative by construction" a number.

Nothing in this file is an expected value.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch

from aanca import config as run_config
from aanca.egnca import (
    PUBLISHED_COUNT,
    EGNCAState,
    ca_positions,
    egnca_neighbours,
    egnca_rollout,
)
from aanca.localenergy import (
    CHIRAL_EDGE_DIM,
    ENERGY_CHIRAL_COUNT,
    ENERGY_COUNT,
    SCORE_WEIGHTINGS,
    TWEEDIE_UNIT_STEP_BAND,
    LocalEnergyEGNCARule,
    chiral_cost,
    chiral_edge_features,
    coord_head_cost,
    energy_cost,
    energy_head_cost,
    score_loss,
)
from aanca.seqcond import SEQ_EDGE_DIM, SEQCOND_COUNT, SeqCondEGNCARule, sequence_cost
from aanca.structure import load_protein
from aanca.torch_graph import feature_topology, sequence_links

ROOT = Path(__file__).resolve().parent.parent
NATIVE = ROOT / "data" / "raw" / "1UBQ.pdb"
ENERGY_CONFIG = ROOT / "configs" / "energy.toml"

RUNTIME = argparse.Namespace(
    device="auto", max_seconds=0.0, stop_file=None, resume=False
)

#: Settings that make the arm's rule the arm's rule, in one place.
ARM = dict(
    residue_identity=True, sequence_edges=True, local_energy=True
)


@pytest.fixture(scope="module")
def ubiquitin():
    topo, coords = feature_topology(load_protein(NATIVE))
    return topo, coords


def rotation(degrees: float, dtype) -> torch.Tensor:
    """A PROPER rotation, ``tests/test_seqcond.py``'s own, so the files turn alike.

    Rodrigues on a unit axis, so ``det == +1`` exactly to numerical precision.
    That matters more here than in that file: this arm's whole chirality argument
    is that ``det == -1`` must be a *different* input, so a test that accidentally
    used an improper matrix would be testing the opposite claim.
    """
    axis = torch.tensor([0.3, -0.7, 0.65], dtype=torch.float64)
    axis = axis / axis.norm()
    angle = torch.tensor(degrees * math.pi / 180.0, dtype=torch.float64)
    k = torch.tensor(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=torch.float64,
    )
    turn = torch.eye(3, dtype=torch.float64) + torch.sin(angle) * k + (
        1 - torch.cos(angle)
    ) * (k @ k)
    return turn.to(dtype)


def _rule(seed: int = 0, gain: float = 0.3, double: bool = True, **kwargs):
    """A rule whose energy head is not still at its zero initialisation.

    ``phi_e``'s output layer starts at exactly zero, on ``phi_x``'s own
    precedent, so an untrained rule has ``E == 0`` everywhere and every "does the
    landscape do X" assertion would be asking about the number 0.
    ``tests/test_egnca.py::_rule`` perturbs ``phi_x`` for the same reason; this
    perturbs whichever head the rule actually has.

    **Double precision by default**, which the other files make optional. The
    two headline tests here are an invariance and a Jacobian symmetry, both
    measured as "is this difference zero", and float32 leaves 1e-6 of slack that
    a real asymmetry could hide in.
    """
    torch.manual_seed(seed)
    rule = LocalEnergyEGNCARule(**kwargs)
    head = rule.phi_e if rule.local_energy else rule.phi_x
    for parameter in head.parameters():
        parameter.data.add_(torch.randn_like(parameter) * gain)
    if double:
        rule.double()
    rule.eval()
    return rule


def _graph(topo, coords, rule, k: int = 12):
    """The rule's own perception on the native coordinates, plus ``h`` at step 0."""
    ca = ca_positions(coords, topo).to(rule.dtype)
    selection = egnca_neighbours(coords, topo, k, 10.0)
    hidden = rule.initial_hidden(topo.n_residues, dtype=rule.dtype)
    return ca, selection.neighbours, selection.edge_mask, hidden


def _script(name: str):
    """A ``scripts/`` file as a module, on ``train_conditioned``'s helper."""
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


# -- off by default, and off means the arm before this one ------------------


def test_every_new_switch_is_off_by_default():
    """The default is the sequence-conditioned rule, so no run is reinterpreted."""
    rule = LocalEnergyEGNCARule()
    assert rule.local_energy is False
    assert rule.chiral_edges is False
    assert rule.phi_e is None
    assert rule.edge_dim == 0
    assert hasattr(rule, "phi_x")


def test_the_switches_are_switches():
    """A non-bool is an error, not a truthy string.

    ``EGNCARule``'s guard on ``has_coord_act`` and ``SeqCondEGNCARule``'s on its
    two, extended: a section that set ``local_energy = "false"`` would otherwise
    build the energy rule and the log would say nothing.
    """
    for bad in ("true", 1, None):
        with pytest.raises(ValueError, match="switches"):
            LocalEnergyEGNCARule(local_energy=bad)
        with pytest.raises(ValueError, match="switches"):
            LocalEnergyEGNCARule(chiral_edges=bad)


def test_off_is_bit_identical_to_the_sequence_conditioned_rule():
    """Same seed, same weights, same ``state_dict`` keys, same count.

    Both halves of ``__init__``'s ordering are under test. A ``phi_e`` built
    unconditionally would add parameters and ``state_dict`` keys; one built
    *before* ``super().__init__`` would shift every subsequent draw from the
    global generator and silently change the previous arm's weights at a fixed
    seed -- a difference no column would report.
    """
    for switches in ({}, dict(residue_identity=True, sequence_edges=True)):
        torch.manual_seed(11)
        previous = SeqCondEGNCARule(**switches)
        torch.manual_seed(11)
        ours = LocalEnergyEGNCARule(**switches)
        assert ours.parameter_count() == previous.parameter_count()
        assert set(ours.state_dict()) == set(previous.state_dict())
        for key, value in previous.state_dict().items():
            assert torch.equal(ours.state_dict()[key], value), key


def test_off_is_bit_identical_in_the_forward_pass_too(ubiquitin):
    """The ENERGY-OFF PATH IS THE PREVIOUS ARM, output by output.

    Equal weights are not enough: this class overrides ``forward`` to build
    coordinate-dependent edge features, so an off-path that took the new branch
    and happened to agree to 1e-7 would pass a weights test and change every
    number in a run. ``torch.equal`` here, on a five-step rollout, with the
    sequence on so the edge features are actually built.
    """
    topo, coords = ubiquitin
    switches = dict(residue_identity=True, sequence_edges=True)
    torch.manual_seed(3)
    previous = SeqCondEGNCARule(**switches).double().eval()
    torch.manual_seed(3)
    ours = LocalEnergyEGNCARule(**switches).double().eval()
    for parameter, mirror in zip(previous.parameters(), ours.parameters()):
        mirror.data.copy_(parameter.data)

    outputs = []
    for rule in (previous, ours):
        with rule.sequenced_on(topo):
            ca, neighbours, mask, hidden = _graph(topo, coords, rule)
            state = egnca_rollout(
                rule,
                EGNCAState(ca=ca, hidden=hidden),
                topo,
                5,
                coords,
                k=12,
                native_edges=False,
            )
            outputs.append((state.ca, state.hidden))
    assert torch.equal(outputs[0][0], outputs[1][0])
    assert torch.equal(outputs[0][1], outputs[1][1])


# -- the parameter count, derived block by block ----------------------------


def test_the_parameter_cost_is_derived_and_the_coordinate_head_is_GONE():
    """6,432 = 5,328 + 336 + 256 + 1,600 - 1,088, every term from a function.

    The subtraction is the one worth a test of its own. ``phi_x`` is **deleted**,
    not merely unread: 1,088 parameters that never receive a gradient would sit in
    every ``state_dict``, in every probe's strict load, and in every count this
    project quotes against the paper's "~5K".
    """
    rule = LocalEnergyEGNCARule(**ARM)
    assert energy_head_cost() == (16 + 32) * 32 + 32 + 32
    assert coord_head_cost() == 32 * 32 + 32 + 32
    assert energy_cost() == energy_head_cost() - coord_head_cost()
    assert ENERGY_COUNT == PUBLISHED_COUNT + sequence_cost() + energy_cost()
    assert rule.parameter_count() == ENERGY_COUNT
    assert ENERGY_COUNT == SEQCOND_COUNT + energy_cost()

    assert not hasattr(rule, "phi_x")
    assert not any(key.startswith("phi_x") for key in rule.state_dict())
    # A ValueError rather than an AttributeError, and the module docstring on
    # the property says why: nn.Module.__getattr__ swallows an AttributeError
    # raised inside a property and renames the missing thing.
    with pytest.raises(ValueError, match="no phi_x"):
        rule.last_coord_layer


def test_the_chiral_channels_cost_two_columns_of_phi_m():
    """+64 at the published widths, and the rest of the rule is unmoved.

    The second assertion is the one that makes ``[energy]`` versus
    ``[energy_chiral]`` a **one-key** ablation: at a fixed seed the chiral rule is
    the non-chiral rule plus two columns, because the widening copies the old
    weight and bias rather than redrawing the layer.
    """
    torch.manual_seed(5)
    plain = LocalEnergyEGNCARule(**ARM)
    torch.manual_seed(5)
    chiral = LocalEnergyEGNCARule(**ARM, chiral_edges=True)

    assert chiral_cost() == CHIRAL_EDGE_DIM * 32
    assert ENERGY_CHIRAL_COUNT == ENERGY_COUNT + chiral_cost()
    assert chiral.parameter_count() == ENERGY_CHIRAL_COUNT
    assert chiral.edge_dim == plain.edge_dim + CHIRAL_EDGE_DIM == SEQ_EDGE_DIM + 2

    width = plain.phi_m[0].in_features
    assert torch.equal(chiral.phi_m[0].weight[:, :width], plain.phi_m[0].weight)
    assert torch.equal(chiral.phi_m[0].bias, plain.phi_m[0].bias)
    for key in ("phi_e.0.weight", "phi_e.0.bias", "phi_e.2.weight"):
        assert torch.equal(chiral.state_dict()[key], plain.state_dict()[key]), key


def test_the_energy_starts_at_exactly_zero_and_can_still_learn(ubiquitin):
    """``phi_e``'s output layer is zeroed, on ``phi_x``'s own precedent.

    So an untrained rule emits no displacement at all -- and the gradient with
    respect to that zeroed weight is **not** zero, which is the half that makes
    the initialisation a start rather than a dead end.
    """
    topo, coords = ubiquitin
    torch.manual_seed(2)
    rule = LocalEnergyEGNCARule(**ARM).double()
    with rule.sequenced_on(topo):
        ca, neighbours, mask, hidden = _graph(topo, coords, rule)
        assert float(rule.phi_e[-1].weight.detach().abs().max()) == 0.0
        assert rule.phi_e[-1].bias is None
        energy = rule.energy(ca, hidden, neighbours, mask)
        assert float(energy.detach()) == 0.0
        moved, _h = rule(ca, hidden, neighbours, mask)
        assert torch.equal(moved, ca)

        energy = rule.energy(ca, hidden, neighbours, mask)
        energy.backward()
    grad = rule.phi_e[-1].weight.grad
    assert grad is not None and float(grad.abs().max()) > 0.0


# -- the invariance, and the equivariance that follows from it --------------


def test_the_energy_is_invariant_to_rotation_and_translation(ubiquitin):
    """``E`` is built from squared distances, so SE(3) cannot move it.

    Cripple it by letting any direction reach ``phi_e`` -- a component of
    ``x_i - x_j``, a dot product with an axis -- and this fails. It is the reason
    the energy is read off ``m_i`` rather than off anything geometric.
    """
    topo, coords = ubiquitin
    for chiral in (False, True):
        rule = _rule(seed=4, **ARM, chiral_edges=chiral)
        with rule.sequenced_on(topo):
            ca, neighbours, mask, hidden = _graph(topo, coords, rule)
            turn = rotation(37.0, rule.dtype)
            shift = torch.tensor([4.0, -9.0, 2.5], dtype=rule.dtype)
            assert abs(float(torch.det(turn)) - 1.0) < 1e-12

            here = rule.energy(ca, hidden, neighbours, mask)
            there = rule.energy(ca @ turn.T + shift, hidden, neighbours, mask)
            assert abs(float(there) - float(here)) < 1e-9 * max(
                1.0, abs(float(here))
            ), chiral


def test_the_field_is_equivariant_because_the_energy_is_invariant(ubiquitin):
    """``-grad E (Rx + t) == R (-grad E (x))``, which is the point of the shape.

    A gradient of an invariant scalar is equivariant for free; this measures that
    it actually came out that way rather than trusting the derivation.
    """
    topo, coords = ubiquitin
    for chiral in (False, True):
        rule = _rule(seed=4, **ARM, chiral_edges=chiral)
        with rule.sequenced_on(topo):
            ca, neighbours, mask, hidden = _graph(topo, coords, rule)
            turn = rotation(37.0, rule.dtype)
            shift = torch.tensor([4.0, -9.0, 2.5], dtype=rule.dtype)

            here, _h = rule(ca, hidden, neighbours, mask)
            there, _h2 = rule(ca @ turn.T + shift, hidden, neighbours, mask)
            expected = (here - ca) @ turn.T
            assert float((there - (ca @ turn.T + shift) - expected).abs().max()) < 1e-9


# -- conservativity, measured on both rules ---------------------------------


def _jacobian(rule, topo, coords, residues: int = 24):
    """The Jacobian of the displacement field, on a fixed graph, as ``(3R, 3R)``.

    The graph is held fixed on purpose. ``egnca_rollout`` reselects neighbours
    from detached coordinates, so the selection is piecewise constant in ``x``
    and the field whose conservativity is in question is the one *at* a
    selection. Letting the graph move would differentiate through a sort.
    """
    with rule.sequenced_on(topo):
        ca, neighbours, mask, hidden = _graph(topo, coords, rule)
        ca = ca[:residues].clone()
        keep = neighbours[:residues] < residues
        neighbours = (neighbours[:residues] * keep).clamp(max=residues - 1)
        mask = mask[:residues] & keep
        hidden = hidden[:residues]
        links = sequence_links(topo, ca.device)[: max(residues - 1, 0)]
        previous = rule._links
        rule._links = links
        try:

            def field(x):
                moved, _h = rule(x, hidden, neighbours, mask)
                return moved - x

            jacobian = torch.autograd.functional.jacobian(field, ca)
        finally:
            rule._links = previous
    n = 3 * residues
    return jacobian.reshape(n, n)


def test_the_displacement_field_has_a_symmetric_jacobian(ubiquitin):
    """CONSERVATIVE BY CONSTRUCTION, as a number.

    A vector field is the gradient of a scalar exactly when its Jacobian is
    symmetric; a gradient field's Jacobian **is** a Hessian. So this is the
    structural statement of the whole arm, and it is measured rather than
    asserted. Cripple it by emitting the displacement from a head again -- see
    the companion test, which measures that the previous arm fails this.
    """
    topo, coords = ubiquitin
    for chiral in (False, True):
        rule = _rule(seed=6, **ARM, chiral_edges=chiral)
        jacobian = _jacobian(rule, topo, coords)
        scale = float(jacobian.abs().max())
        assert scale > 0.0, "the field is identically zero, so nothing is tested"
        asymmetry = float((jacobian - jacobian.T).abs().max())
        assert asymmetry < 1e-9 * scale, (chiral, asymmetry, scale)


def test_the_emitted_field_does_not_have_a_symmetric_jacobian(ubiquitin):
    """And the previous arm's field is NOT a gradient, on the same structure.

    Without this the symmetry above could be a property of the test rather than
    of the rule. ``phi_x``'s field is asymmetric by a sizeable fraction of its own
    scale, which is the circulation the energy form removes -- and which no
    rollout column in this project has ever reported.
    """
    topo, coords = ubiquitin
    rule = _rule(
        seed=6, residue_identity=True, sequence_edges=True, local_energy=False
    )
    jacobian = _jacobian(rule, topo, coords)
    scale = float(jacobian.abs().max())
    asymmetry = float((jacobian - jacobian.T).abs().max())
    assert asymmetry > 1e-3 * scale, (asymmetry, scale)


# -- THE LOAD-BEARING TEST: support is bounded ------------------------------


def test_e_i_is_unchanged_by_a_residue_outside_its_neighbourhood(ubiquitin):
    """``e_i`` READS ``N(i)`` AND NOTHING ELSE. This is the design, as bit-equality.

    **How this is made convincing**, because a bounded-support test is easy to
    write so that everything passes it:

      * The perturbation is 50 A, not an epsilon. A rule that merely *attenuated*
        distant residues would fail.
      * The assertion is ``torch.equal`` -- bit-for-bit, in float64 -- and not a
        tolerance. Any global read at all, a centroid or a radius of gyration or a
        mean over residues, moves the last bits.
      * **The graph and ``h`` are held fixed across the two evaluations.** This is
        a statement about ``e_i``'s functional support, not about whether the kNN
        search notices a moved residue. Reselecting would change ``N(i)`` and the
        test would be measuring the selector.
      * A companion assertion kicks a residue **inside** ``N(i)`` and requires
        ``e_i`` to move. Without it, a rule that ignored its coordinates entirely
        would pass the first three.
      * It runs with ``chiral_edges`` on as well as off, because the chiral
        channel reads ``i - 1`` and ``i + 1`` and is the one addition that could
        have widened the support past the neighbourhood.
      * And it asserts that ``i - 1`` and ``i + 1`` really are inside ``N(i)``,
        which is *why* reading them is still bounded: ``select_neighbours`` forces
        peptide-linked sequence neighbours into the candidate set and sorts them
        first, so ``k`` cannot crowd them out.
    """
    topo, coords = ubiquitin
    for chiral in (False, True):
        rule = _rule(seed=8, **ARM, chiral_edges=chiral)
        with rule.sequenced_on(topo):
            ca, neighbours, mask, hidden = _graph(topo, coords, rule)

            target = int(topo.n_residues // 2)
            inside = set(int(j) for j in neighbours[target][mask[target]])
            inside.add(target)
            assert target - 1 in inside and target + 1 in inside, (
                "a peptide-linked sequence neighbour is outside N(i), so the "
                "chiral channel would read outside the neighbourhood"
            )
            outside = [
                r for r in range(topo.n_residues) if r not in inside
            ]
            assert outside, "every residue is a neighbour; raise the crop or lower k"

            def e_of(x):
                values, _m = rule.per_residue_energy(x, hidden, neighbours, mask)
                return values

            base = e_of(ca)

            far = ca.clone()
            far[outside[len(outside) // 2]] += 50.0
            assert torch.equal(e_of(far)[target], base[target]), chiral

            # Every residue outside N(i), one at a time, is too slow at 76
            # residues times two switch settings; all of them at once is the
            # stronger statement anyway.
            all_far = ca.clone()
            all_far[outside] += 50.0
            assert torch.equal(e_of(all_far)[target], base[target]), chiral

            near = ca.clone()
            near[sorted(inside - {target})[0]] += 0.5
            assert not torch.equal(e_of(near)[target], base[target]), chiral


def test_the_energy_is_extensive_and_is_the_sum_of_its_residues(ubiquitin):
    """``E = sum_i e_i``, a plain sum with no ``1/N``.

    Under ``E = (1/N) sum e_i`` every ``dE/dx_i`` would carry a ``1/N`` while the
    score target does not scale with ``N`` at all, so ``phi_e``'s output would
    have to grow with chain length to match it. The crops are a fixed 128
    residues so the factor would be constant here, which is exactly why a test is
    needed: nothing in a log would say.
    """
    topo, coords = ubiquitin
    rule = _rule(seed=9, **ARM)
    with rule.sequenced_on(topo):
        ca, neighbours, mask, hidden = _graph(topo, coords, rule)
        per_residue, _m = rule.per_residue_energy(ca, hidden, neighbours, mask)
        total = rule.energy(ca, hidden, neighbours, mask)
    assert per_residue.shape == (topo.n_residues,)
    assert torch.equal(total, per_residue.sum())
    assert abs(float(total) - float(per_residue.mean())) > 1e-9


def test_an_energy_is_refused_when_the_rule_has_no_energy_head():
    """``local_energy = false`` has no ``E``, and says so rather than inventing one."""
    rule = LocalEnergyEGNCARule(residue_identity=True, sequence_edges=True)
    with pytest.raises(ValueError, match="local_energy off"):
        rule.per_residue_energy(
            torch.zeros(4, 3), torch.ones(4, 16), torch.zeros(4, 2, dtype=torch.long),
            torch.ones(4, 2, dtype=torch.bool),
        )


# -- the mirror, and the group it is the wrong one for ----------------------


def test_distances_alone_leave_the_landscape_MIRROR_SYMMETRIC(ubiquitin):
    """With ``chiral_edges`` off, ``E(Mx) == E(x)``. The documented limitation.

    This is not a bug being tested for absence -- it is the barrier
    ``docs/claims/the-rule-cannot-prefer-a-hand-but-that-is-not-why-there-is-no-
    secondary-structure.md`` records, asserted so that the next arm cannot
    quietly lose it. The mirror of every minimum is a minimum, so a right-handed
    helix is not preferable to its left-handed image under this energy.
    """
    topo, coords = ubiquitin
    rule = _rule(seed=10, **ARM, chiral_edges=False)
    mirror = torch.diag(torch.tensor([1.0, 1.0, -1.0], dtype=rule.dtype))
    assert abs(float(torch.det(mirror)) + 1.0) < 1e-12
    with rule.sequenced_on(topo):
        ca, neighbours, mask, hidden = _graph(topo, coords, rule)
        here = rule.energy(ca, hidden, neighbours, mask)
        there = rule.energy(ca @ mirror, hidden, neighbours, mask)
    assert abs(float(there) - float(here)) < 1e-9 * max(1.0, abs(float(here)))


def test_the_chiral_channel_breaks_O3_down_to_SO3(ubiquitin):
    """With ``chiral_edges`` on, ``E(Mx) != E(x)`` while ``E(Rx + t) == E(x)``.

    Rotation and translation invariance is asserted elsewhere for both settings;
    what this adds is that the reflection is now a *different input*, which is
    the whole correction. Cripple it by taking the magnitude of the triple
    product instead of its sign and this fails while every other test here
    passes.
    """
    topo, coords = ubiquitin
    rule = _rule(seed=10, **ARM, chiral_edges=True)
    mirror = torch.diag(torch.tensor([1.0, 1.0, -1.0], dtype=rule.dtype))
    with rule.sequenced_on(topo):
        ca, neighbours, mask, hidden = _graph(topo, coords, rule)
        here = rule.energy(ca, hidden, neighbours, mask)
        there = rule.energy(ca @ mirror, hidden, neighbours, mask)
    assert abs(float(there) - float(here)) > 1e-6 * max(1.0, abs(float(here)))


def test_the_chiral_feature_is_signed_bounded_and_flag_gated(ubiquitin):
    """The channel itself: reflection-ODD, inside ``[-1, 1]``, and honest at a break.

    Three separate claims, each with its own cripple:

      * **reflection-odd** -- an unsigned or squared quantity would fail, and is
        the obvious way to accidentally write a feature that cannot represent
        handedness at all;
      * **bounded** -- a raw triple product is a volume of order 55 A**3 for the
        bonded triple and far larger for a distant ``j``, which is the
        unnormalised-magnitude failure ``configs/egnca.toml``'s header records;
      * **flag-gated** -- a residue with no local chain plane (a terminus, or a
        chain break inside the crop) reports zero *and* a false flag, so "no
        handedness information" is distinguishable from "planar".
    """
    topo, coords = ubiquitin
    ca = ca_positions(coords, topo).double()
    selection = egnca_neighbours(coords, topo, 12, 10.0)
    links = sequence_links(topo, ca.device)

    here = chiral_edge_features(
        ca, selection.neighbours, links, dtype=torch.float64
    )
    assert here.shape == tuple(selection.neighbours.shape) + (CHIRAL_EDGE_DIM,)
    assert float(here[..., 0].abs().max()) <= 1.0 + 1e-12

    mirror = torch.diag(torch.tensor([1.0, 1.0, -1.0], dtype=torch.float64))
    there = chiral_edge_features(
        ca @ mirror, selection.neighbours, links, dtype=torch.float64
    )
    assert float((there[..., 0] + here[..., 0]).abs().max()) < 1e-10
    assert torch.equal(there[..., 1], here[..., 1])
    assert float(here[..., 0].abs().max()) > 1e-3, "the channel is identically zero"

    # The two termini have no local chain plane; every interior residue of an
    # unbroken chain does.
    flag = here[..., 1][:, 0]
    assert float(flag[0]) == 0.0 and float(flag[-1]) == 0.0
    assert float(here[0, :, 0].abs().max()) == 0.0
    broken = links.clone()
    broken[len(broken) // 2] = False
    cut = chiral_edge_features(
        ca, selection.neighbours, broken, dtype=torch.float64
    )
    assert float(cut[..., 1][len(broken) // 2, 0]) == 0.0
    assert float(cut[..., 1][len(broken) // 2 + 1, 0]) == 0.0


# -- the score target and its weighting -------------------------------------


def test_the_score_target_is_matched_exactly_at_zero_loss():
    """``(x_clean - x_noisy) / sigma**2`` and nothing else is the zero of the loss.

    Cripple it by dropping the ``sigma**2`` -- the obvious bug, and the one the
    brief's own cross-check caught in a sibling spec -- and this fails at every
    sigma but 1.0.
    """
    torch.manual_seed(0)
    clean = torch.randn(9, 3, dtype=torch.float64)
    mask = torch.ones(9, dtype=torch.bool)
    for sigma in (0.5, 1.3, 2.0):
        noisy = clean + torch.randn_like(clean) * sigma
        exact = (clean - noisy) / sigma**2
        for weighting in SCORE_WEIGHTINGS:
            assert (
                float(score_loss(exact, clean, noisy, sigma, mask, weighting)) < 1e-20
            )


def test_the_sigma_squared_weighting_makes_THE_WHOLE_BAND_ONE_TASK():
    """At a zero field the weighted loss is 1.0 at every sigma; unweighted is not.

    The number 1.0 is not a tuning result, it is ``E||epsilon||**2`` per
    coordinate: with ``lambda(sigma) = sigma**2`` the residual at a zero field is
    exactly the standard normal the corruption was drawn from. So the weighted
    loss at initialisation is 1.0 whatever the band is -- which makes a first
    update far from 1.0 a statement that the corruption and the target disagree,
    rather than a statement that training is hard.

    Unweighted, the same quantity is ``1/sigma**2``, so across ``[0.5, 2.0]`` the
    bottom of the band contributes sixteen times the top and the run is a
    measurement of the smallest sigma. That ratio is asserted, not described.
    """
    torch.manual_seed(1)
    clean = torch.zeros(4096, 3, dtype=torch.float64)
    mask = torch.ones(4096, dtype=torch.bool)
    zero = torch.zeros_like(clean)
    lo, hi = TWEEDIE_UNIT_STEP_BAND
    seen = {}
    for sigma in (lo, 1.0, hi):
        noisy = clean + torch.randn_like(clean) * sigma
        weighted = float(score_loss(zero, clean, noisy, sigma, mask, "sigma_squared"))
        bare = float(score_loss(zero, clean, noisy, sigma, mask, "unweighted"))
        assert abs(weighted - 1.0) < 0.05, (sigma, weighted)
        assert abs(bare * sigma**2 - weighted) < 1e-9
        seen[sigma] = bare
    # 16 from the parameterisation, with the sampling slack of a 4,096-residue
    # draw around it. The statement is "a factor of sixteen, not a factor of
    # one", so the window is wide and the point is still unmissable.
    assert 12.0 < seen[lo] / seen[hi] < 21.0


def test_the_unit_step_is_the_tweedie_step_at_the_bands_geometric_centre():
    """``sqrt(sigma_min**2 * sigma_max**2) == 1`` on ``[0.5, 2.0]``, exactly.

    Tweedie makes ``sigma**2`` the step size that turns an exact score into an
    exact denoiser. This rule takes no timestep input, so one step size serves the
    band, and the sigma-independent choice is the geometric mean of ``sigma**2``
    over the log-uniform draw. That it is **1.0** on this band is why
    ``forward``'s unit step is a derivation rather than a convenience, and it is
    a second and independent reason the band is this one.
    """
    lo, hi = TWEEDIE_UNIT_STEP_BAND
    assert math.sqrt(lo**2 * hi**2) == 1.0


def test_a_score_target_refuses_a_sigma_it_cannot_have():
    """Sigma zero or negative, and an empty mask, are refusals and not nan."""
    field = torch.zeros(3, 3)
    mask = torch.ones(3, dtype=torch.bool)
    with pytest.raises(ValueError, match="sigma must be positive"):
        score_loss(field, field, field, 0.0, mask)
    with pytest.raises(ValueError, match="no residue is in the mask"):
        score_loss(field, field, field, 1.0, torch.zeros(3, dtype=torch.bool))
    with pytest.raises(ValueError, match="weighting must be one of"):
        score_loss(field, field, field, 1.0, mask, "l2")


# -- the trainer, the config, and the pin -----------------------------------


@pytest.fixture(scope="module")
def trainer():
    module = _script("train_energy")
    module.install()
    return module


def test_the_energy_trainer_imports_rather_than_copies(trainer):
    """The reuse is real: by-path imports, not a forked body.

    ``tests/test_seqcond.py``'s pattern. A copy would let the arms drift and an
    import cannot, which is what makes "the only difference is the field and the
    loss" a checkable statement rather than a claim in a docstring.
    """
    source = (ROOT / "scripts" / "train_energy.py").read_text(encoding="utf-8")
    assert "_module(\"train_denoise\")" in source
    for name in ("corrupt", "on_disk", "prior_coordinates"):
        assert f"{name} = denoise.{name}" in source
    assert trainer.corrupt is trainer.denoise.corrupt
    assert trainer.on_disk is trainer.denoise.on_disk
    assert trainer.prior_coordinates is trainer.denoise.prior_coordinates
    # The body of the denoiser's objective is never restated here.
    assert "pairwise_distance_restraint" not in source


def test_install_replaces_the_five_globals(trainer):
    """And the originals were bound at import, or this is infinite recursion.

    ``scripts/train_seqdenoise.py`` records the ``RecursionError`` 994 frames deep
    that reading them off the module after patching produced.
    """
    assert trainer.denoise.build_schema is trainer.build_schema
    assert trainer.denoise.build_rule is trainer.build_rule
    assert trainer.denoise.objective_kwargs is trainer.objective_kwargs
    assert trainer.denoise.denoise_objective is trainer.energy_objective
    assert trainer.denoise.run_to_fixed_point is trainer.energy_fixed_point
    assert trainer._DENOISE_OBJECTIVE is not trainer.energy_objective
    schema = trainer.build_schema()
    assert schema is not None


def test_the_schema_adds_six_keys_and_every_one_defaults_off(trainer):
    """A section that sets none of them is the denoiser's own settings exactly."""
    args = trainer.build_schema().parse_args([])
    assert args.residue_identity is False
    assert args.sequence_edges is False
    assert args.local_energy is False
    assert args.chiral_edges is False
    assert args.score_matching is False
    assert args.score_weighting == "sigma_squared"


def test_the_objective_kwargs_carry_the_two_new_keys(trainer):
    """One dict for training and evaluation both, with the new keys inside it.

    ``train_denoise.objective_kwargs``' own reason: this project's record carries
    a retraction from weights that reached training and not evaluation
    (job 32405172), and a key that reached only one of the two call sites is how
    that happened.
    """
    args = trainer.build_schema().parse_args(["--score-matching", "--local-energy"])
    kwargs = trainer.objective_kwargs(args)
    assert kwargs["score_matching"] is True
    assert kwargs["score_weighting"] == "sigma_squared"
    for key in trainer._DENOISE_KWARGS(args):
        assert key in kwargs


def test_score_matching_refuses_a_replay_pool_and_a_non_energy_rule(trainer):
    """Both refusals are at ``build_rule``, before the first update.

    A pool entry carries no sigma, so the score target does not exist for it; and
    matching ``phi_x``'s emitted displacement to a score would train a
    non-conservative field to impersonate a gradient, which is the confusion this
    arm removes rather than a cheaper version of it.
    """
    base = ["--score-matching", "--local-energy"]
    good = trainer.build_schema().parse_args(base)
    good.pool_probability = 0.0
    assert trainer.build_rule(good).local_energy is True

    pooled = trainer.build_schema().parse_args(base)
    pooled.pool_probability = 0.5
    with pytest.raises(SystemExit, match="pool_probability"):
        trainer.build_rule(pooled)

    emitted = trainer.build_schema().parse_args(["--score-matching"])
    emitted.pool_probability = 0.0
    with pytest.raises(SystemExit, match="local_energy"):
        trainer.build_rule(emitted)


def test_the_config_is_complete_and_the_arm_is_a_one_key_ablation(trainer):
    """Every schema key is in the base, and the sections differ where they claim.

    ``aanca.config.check_base_is_complete`` is the mechanism; what this adds is
    the *shape* of the sections: ``[energy_chiral]`` must differ from
    ``[energy]`` in ``chiral_edges`` and in nothing else, or the pair is not the
    measurement the config's header says it is.
    """
    schema = trainer.build_schema()
    data = run_config.load(ENERGY_CONFIG)
    run_config.check_base_is_complete(data, schema)

    def section(name):
        return run_config.to_namespace(
            schema, run_config.resolve(data, name), name, RUNTIME
        )

    control = section("seqgen_pairwise")
    assert control.local_energy is False and control.score_matching is False

    arm = section("energy")
    assert arm.local_energy and arm.score_matching and not arm.chiral_edges
    assert arm.pool_probability == 0.0
    assert (arm.sigma_min, arm.sigma_max) == TWEEDIE_UNIT_STEP_BAND
    assert arm.hidden_dim == 16 and arm.message_dim == 32

    chiral = section("energy_chiral")
    differ = {
        key
        for key in vars(arm)
        if key != "tag" and getattr(arm, key) != getattr(chiral, key)
    }
    assert differ == {"chiral_edges"}

    bare = section("energy_unweighted")
    differ = {
        key
        for key in vars(arm)
        if key != "tag" and getattr(arm, key) != getattr(bare, key)
    }
    assert differ == {"score_weighting"}


def test_the_smoke_section_is_labelled_as_one(trainer):
    """A few hundred updates is not a result, and the config must not pretend."""
    schema = trainer.build_schema()
    data = run_config.load(ENERGY_CONFIG)
    smoke = run_config.to_namespace(
        schema, run_config.resolve(data, "energy_smoke"), "energy_smoke", RUNTIME
    )
    assert smoke.updates <= 500
    assert smoke.local_energy and smoke.score_matching
    assert "NOT A RESULT" in ENERGY_CONFIG.read_text(encoding="utf-8")


def test_the_four_protected_files_are_still_unchanged():
    """The pin, re-entered from this file so this arm cannot pass without it.

    ``tests/test_conditioned.py`` owns the digests; importing the test rather
    than copying them means there is still exactly one place the four hashes
    live.
    """
    from test_conditioned import test_the_four_protected_files_are_unchanged

    test_the_four_protected_files_are_unchanged()
