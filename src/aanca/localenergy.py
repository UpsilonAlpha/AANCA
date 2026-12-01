"""A LOCALLY-SUPPORTED, COORDINATE-SPACE ENERGY: the displacement is -grad E, not emitted.

Registered against
``docs/claims/the-address-requirement-is-made-by-the-coordinate-loss-and-a-local-energy-removes-it.md``
and
``docs/claims/the-locally-supported-coordinate-space-energy-is-unbuilt-by-either-project-and-the-architecture-is-not-the-contribution.md``.

WHAT CHANGES, AND IT IS ONE ARROW. Gala's rule ends with

    x_i' = x_i + (1/|N(i)|) sum_{j in N(i)} (x_i - x_j) phi_x(m_ij)

so the per-residue displacement is **emitted** by ``phi_x``. Nothing constrains
that field to be the gradient of anything. A vector field that is not
conservative can circulate, so the "fixed point" the project's standing position
leans on -- ``docs/claims/a-local-rule-with-an-attractor-is-a-diffusion-model-without-a-schedule.md`` --
is not guaranteed to be a point at all: a limit cycle satisfies every number the
rollout prints except the one nobody measured. :class:`LocalEnergyEGNCARule`
instead reads a **scalar** off each residue's bounded neighbourhood,

    e_i = phi_e(h_i, m_i),      E(x) = sum_i e_i,      x_i' = x_i - dE/dx_i

and obtains the displacement by autograd. **Conservativity is then structural
rather than asserted**: the Jacobian of a gradient field is a Hessian and is
symmetric, and ``tests/test_localenergy.py`` measures that symmetry on this rule
and measures its *absence* on ``SeqCondEGNCARule``'s emitted field, so the
difference is a number and not a paragraph.

``E`` IS EXTENSIVE: A PLAIN SUM, NO ``1/N``. Under ``E = (1/N) sum_i e_i`` every
``dE/dx_i`` would carry a ``1/N`` while the denoising-score target does not scale
with ``N`` at all, so ``phi_e``'s output would have to grow with chain length to
match it. The crops are a fixed 128 residues, so the factor would be a constant
here either way; it is still wrong, and it is left out. **The consequence is that
``E`` itself is not comparable between structures of different length.** Anything
that ever compares across structures compares :meth:`per_residue_energy`.

SUPPORT IS BOUNDED BY CONSTRUCTION, WHICH IS THE WHOLE POINT. ``e_i`` is a
function of ``h_i`` and ``m_i = sum_{j in N(i)} m_ij`` and of nothing else. No
pooling over the structure enters, no centroid, no radius of gyration, no mean
over residues -- so ``e_i`` is a function of residue ``i``'s perception, which is
the rule's existing one: ``k = 24`` neighbours inside a 10 A cutoff, with ``i,
i+1`` forced into the candidate set. ``PairNorm`` *is* a global read, and it is
on the ``h`` channel where the published rule already put it; it is not inside
``E``. ``tests/test_localenergy.py::test_e_i_is_unchanged_by_a_residue_outside_its_neighbourhood``
is the load-bearing test of this module and it asserts bit-equality after a 50 A
kick to a residue outside ``N(i)``, together with a companion assertion that a
kick *inside* ``N(i)`` does move ``e_i`` -- without which a rule that ignored its
coordinates entirely would pass.

INVARIANCE, AND THE GROUP IS SO(3) RATHER THAN O(3). ``E`` is built from squared
interatomic distances and from the sequence features, so it is invariant to
rotation and translation, and ``-grad E`` is therefore equivariant -- that is the
reason to build it this way rather than a bonus. But distances alone are
invariant under **reflection** too, and that is a misspecification rather than a
simplification: amino acids are L-chiral, the right-handed alpha helix follows
from that plus sterics, and a feature set that cannot represent handedness
asserts a symmetry the physics does not have. ``E(x) = E(Mx)`` makes the mirror
of every minimum a minimum, which is the barrier
``docs/claims/the-rule-cannot-prefer-a-hand-but-that-is-not-why-there-is-no-secondary-structure.md``
records.

So ``chiral_edges`` adds one signed scalar per edge -- the **normalised scalar
triple product** of :func:`chiral_edge_features`, which flips sign under
reflection and breaks ``E``'s O(3) invariance down to SO(3) while leaving
rotation and translation invariance exactly where they were.

    **THE CRITERION THAT MAKES THIS LEGITIMATE RATHER THAN A SMUGGLED ANSWER:
    THE FEATURE MUST *PERMIT* THE OBSERVABLE, NOT *DETERMINE* IT.** A signed
    triple product permits either handedness with equal ease and says nothing
    about which is favoured; the model has to learn that from data. A
    P-SEA-derived feature, a helix-content channel or a torsion-sign prior would
    *determine* it, and would be cheating -- the arm would then be a measurement
    of the feature and not of the rule.

``chiral_edges`` defaults **off**, so the O(3) rule and the SO(3) rule are a
one-key ablation. **That pair is the measurement, not just a setting.**

WHAT IS STILL NOT CONSERVATIVE, STATED RATHER THAN BURIED. ``E`` is a scalar
function of ``x`` **at fixed h**, and the displacement is exactly ``-grad_x`` of
it, so the coordinate field within a step is conservative. The ``h`` channel is
still a state variable updated by ``phi_h``, so the composite ``(x, h)``
dynamical system is not a gradient flow and this module does not claim it is.
What is removed is the specific failure mode above: at fixed ``h`` the
coordinate field cannot circulate, and ``h`` converges to its own fixed point
under PairNorm or it does not, which is a separate and measurable question.

WHY A SUBCLASS AND A WRAPPING TRAINER. ``src/aanca/egnca.py``,
``scripts/train_egnca.py``, ``scripts/train_denoise.py`` and
``configs/egnca.toml`` are pinned bit-for-bit by
``tests/test_conditioned.py::test_the_four_protected_files_are_unchanged``, and
``scripts/prior_fixed_point.py`` and ``scripts/denoise_floor.py`` **refuse** a
checkpoint missing any key their named trainer's ``build_schema()`` defines, so a
key added to the denoiser's schema would break both probes against
``runs/mvp/best.pt``. ``src/aanca/conditioned.py`` and :mod:`aanca.seqcond` set
the precedent twice; this follows it exactly.

EVERY NEW SWITCH DEFAULTS OFF, and with all of them off this class is
:class:`~aanca.seqcond.SeqCondEGNCARule` -- same weights at the same seed, same
``state_dict`` keys, same outputs bit-for-bit, which
``tests/test_localenergy.py`` asserts rather than this docstring claiming.

Nothing in this docstring is an expected value.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .egnca import ACTIVATIONS, PUBLISHED_COUNT, pair_norm
from .seqcond import SEQ_EDGE_DIM, SeqCondEGNCARule, sequence_cost

#: Width of :func:`chiral_edge_features`: the signed scalar and its validity
#: flag.
#:
#: **Two channels and not one.** A chain terminus, or a residue whose ``i - 1``
#: or ``i + 1`` neighbour is across a chain break, has no local frame to take a
#: signed volume in, and the honest value there is "no handedness information".
#: A bare ``0.0`` would be indistinguishable from a genuinely planar
#: arrangement, which is a real and different measurement, so the flag is
#: carried beside it.
CHIRAL_EDGE_DIM = 2

#: Guard on the three normalisations in :func:`chiral_edge_features`. A padded
#: neighbour slot carries index 0, so ``x_j - x_i`` can be exactly zero for
#: ``i = 0``; the slot is then discarded by ``edge_mask`` inside ``forward``,
#: but the division happens first.
CHIRAL_EPS = 1e-6


def chiral_edge_features(
    x: Tensor,
    neighbours: Tensor,
    links: Tensor,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """``(R, K, 2)``: a signed, local, reflection-ODD scalar per edge, and its flag.

    The quantity is the scalar triple product of the brief's own form,

        ``(x_j - x_i) . [(x_k - x_i) x (x_l - x_i)]``

    **with the quadruple chosen as** ``i`` itself, ``k = i - 1``, ``l = i + 1``
    and ``j`` the edge's other end. The choice is part of the result, so here is
    exactly why it is that one:

      * ``i - 1`` and ``i + 1`` are the only indices that are *stable* -- they
        are a property of the chain and not of the current coordinates, so the
        feature does not change meaning when the kNN graph is rebuilt from the
        live positions every step.
      * They are also the only indices **guaranteed to be inside** ``N(i)``.
        ``torch_graph.select_neighbours`` forces a peptide-linked ``i, i+1`` pair
        into the candidate set (``include_sequence_neighbours = True``) and sorts
        forced pairs first, so a bonded sequence neighbour cannot be crowded out
        by ``k``. Bounded support therefore survives the feature -- which is why
        ``i + 2``, the other obvious choice and the one that gives the CA virtual
        torsion, is **not** used: it is not forced into ``N(i)`` and a feature
        reading it would silently widen ``e_i``'s support past the
        neighbourhood.
      * They are chemically the right pair: ``(i-1, i, i+1)`` is the CA virtual
        bond angle's own triple, so the cross product is the local chain plane's
        normal and the feature is "which side of my own chain plane does ``j``
        sit on", signed.

    **Normalised, and the reason is this project's own divergence story.**
    ``configs/egnca.toml``'s long comment records what an unnormalised magnitude
    does inside ``phi_m``: the squared distance arrives raw, ``phi_x``'s scalar
    comes out close to linear in it, and a crop whose longest contact edge starts
    above ~23 A runs away to 1e30 A in four steps. A raw triple product of CA
    separations is a **volume**, order 3.8**3 ~ 55 A**3 for the bonded triple
    alone and far larger for a distant ``j``, which would be the largest number
    in the input by an order of magnitude. The three vectors are therefore
    reduced to unit vectors first, so the channel is a determinant of an
    orthonormal-ish triple and lies in ``[-1, 1]`` by construction. It is
    dimensionless, it is scale-free, and it is still exactly as reflection-odd as
    the unnormalised volume: ``M`` with ``det M = -1`` sends the determinant to
    minus itself whether or not the columns were normalised.

    ``links`` is ``torch_graph.sequence_links`` -- "is residue ``i`` peptide-bonded
    to ``i + 1``" -- so the flag is false at a chain terminus **and** at a chain
    break inside the crop, which is the case a spatial crop actually produces.
    """
    if x.dim() != 2 or x.shape[-1] != 3:
        raise ValueError(f"x must be (R, 3), got {tuple(x.shape)}")
    if neighbours.dim() != 2:
        raise ValueError(f"neighbours must be (R, K), got {tuple(neighbours.shape)}")
    n_res = x.shape[0]
    if neighbours.shape[0] != n_res:
        raise ValueError(
            f"neighbours has {neighbours.shape[0]} rows for {n_res} residues"
        )
    if links.shape != (max(n_res - 1, 0),):
        raise ValueError(
            f"links must be ({max(n_res - 1, 0)},) for {n_res} residues, got "
            f"{tuple(links.shape)}"
        )

    device = x.device
    rows = torch.arange(n_res, device=device)
    links = links.to(device)

    if n_res > 1:
        # ``links[i - 1]`` is "i-1 is bonded to i"; ``links[i]`` is "i is bonded
        # to i+1". Both have to hold for residue i to own a local chain plane.
        before = torch.zeros(n_res, dtype=torch.bool, device=device)
        after = torch.zeros(n_res, dtype=torch.bool, device=device)
        before[1:] = links
        after[:-1] = links
    else:
        before = torch.zeros(n_res, dtype=torch.bool, device=device)
        after = torch.zeros(n_res, dtype=torch.bool, device=device)
    valid = before & after  # (R,)

    previous = (rows - 1).clamp(min=0)
    following = (rows + 1).clamp(max=max(n_res - 1, 0))

    def unit(v: Tensor) -> Tensor:
        # ``v / v.norm().clamp_min(eps)`` is finite in the forward pass and
        # **nan in the backward one**: ``norm`` is not differentiable at the
        # origin and the clamp happens after the derivative is taken. A padded
        # neighbour slot carries index 0, so for residue 0 the edge vector is
        # exactly zero -- the degenerate case is reached on the first row of
        # every structure, not in some pathological input. The smoothed norm
        # below is differentiable everywhere and agrees with the exact one to
        # ``eps**2 / (2 |v|**2)``, which at ``eps = 1e-6`` and the 3.8 A scale
        # of a CA separation is below float64's own resolution.
        return v * (v.pow(2).sum(-1, keepdim=True) + CHIRAL_EPS**2).rsqrt()

    a = unit(x[previous] - x)  # (R, 3), toward i - 1
    b = unit(x[following] - x)  # (R, 3), toward i + 1
    normal = torch.cross(a, b, dim=-1)  # (R, 3), the local chain plane's normal
    c = unit(x[neighbours] - x.unsqueeze(1))  # (R, K, 3), toward j

    chi = (c * normal.unsqueeze(1)).sum(-1)  # (R, K)
    chi = chi * valid.unsqueeze(-1).to(chi.dtype)
    flag = valid.unsqueeze(-1).expand_as(chi).to(dtype)
    return torch.stack([chi.to(dtype), flag], dim=-1)


def energy_head_cost(hidden_dim: int = 16, message_dim: int = 32) -> int:
    """What ``phi_e`` costs, derived block by block rather than quoted.

    ``Linear(hidden_dim + message_dim, message_dim)`` with its bias, then
    ``Linear(message_dim, 1, bias=False)``.
    """
    return (hidden_dim + message_dim) * message_dim + message_dim + message_dim


def coord_head_cost(message_dim: int = 32) -> int:
    """What ``phi_x`` costs, and therefore what deleting it gives back.

    ``Linear(message_dim, message_dim)`` with its bias, then
    ``Linear(message_dim, 1, bias=False)``. ``nn.Tanh`` has no parameters.
    """
    return message_dim * message_dim + message_dim + message_dim


def chiral_cost(message_dim: int = 32) -> int:
    """What the chiral channels cost: two more columns of ``phi_m``'s first layer."""
    return CHIRAL_EDGE_DIM * message_dim


def energy_cost(
    hidden_dim: int = 16,
    message_dim: int = 32,
    chiral_edges: bool = False,
) -> int:
    """The energy variant's net cost over :data:`~aanca.seqcond.SEQCOND_COUNT`.

    Negative contributions are real: ``phi_x`` is **deleted**, because with the
    energy head in place nothing reads it and 1,088 parameters that never receive
    a gradient would inflate every count this project quotes.
    """
    total = energy_head_cost(hidden_dim, message_dim) - coord_head_cost(message_dim)
    if chiral_edges:
        total += chiral_cost(message_dim)
    return total


#: The energy rule at the published widths with the sequence on, chirality off:
#: 5,328 + 336 + 256 + 1,600 - 1,088 = 6,432. With ``chiral_edges`` on, 64 more.
#: ``tests/test_localenergy.py`` checks both against the module's own
#: ``parameter_count()`` so prose and arithmetic cannot drift.
ENERGY_COUNT = PUBLISHED_COUNT + sequence_cost() + energy_cost()
ENERGY_CHIRAL_COUNT = PUBLISHED_COUNT + sequence_cost() + energy_cost(chiral_edges=True)


class LocalEnergyEGNCARule(SeqCondEGNCARule):
    """:class:`~aanca.seqcond.SeqCondEGNCARule` whose displacement is ``-grad E``.

    Two switches, both **off by default**:

    ``local_energy``
        ``phi_e`` is built, ``phi_x`` is **deleted**, and ``forward`` obtains the
        displacement as ``-grad_x sum_i e_i`` by autograd instead of from
        ``phi_x``. Net +512 parameters at the published widths.
    ``chiral_edges``
        :data:`CHIRAL_EDGE_DIM` channels are appended to ``e_ij`` and
        ``phi_m``'s first layer is widened to read them. +64 parameters. See this
        module's docstring for why this is a correction to the symmetry group
        and not a crutch.

    **Construction order is load-bearing and is this:**
    ``SeqCondEGNCARule.__init__`` first, untouched, so ``phi_m``/``phi_x``/
    ``phi_h``/``residue_embedding`` are drawn exactly as they are drawn there at
    the same seed; then ``phi_e``; then the chiral widening; then ``del
    phi_x``. The widening comes **after** ``phi_e`` so that the chiral ablation
    pair differs in ``phi_m``'s two new columns and in nothing else -- an
    energy head drawn after a conditional RNG draw would differ between the two
    arms and the one-key ablation would silently be a two-key one.

    **The widening copies rather than redraws.** ``phi_m[0]``'s existing weight
    columns and its whole bias are carried over from the layer
    ``SeqCondEGNCARule`` drew, and only the two new columns come from a fresh
    draw. So at a fixed seed the chiral rule *is* the non-chiral rule plus two
    columns.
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
        local_energy: bool = False,
        chiral_edges: bool = False,
    ) -> None:
        if not isinstance(local_energy, bool) or not isinstance(chiral_edges, bool):
            raise ValueError(
                "local_energy and chiral_edges are switches and must be bools, "
                f"got {local_energy!r} and {chiral_edges!r}"
            )
        super().__init__(
            hidden_dim=hidden_dim,
            message_dim=message_dim,
            has_coord_act=has_coord_act,
            is_residual=is_residual,
            activation=activation,
            norm_type=norm_type,
            residue_identity=residue_identity,
            sequence_edges=sequence_edges,
        )
        self.local_energy = local_energy
        self.chiral_edges = chiral_edges

        act = ACTIVATIONS[activation]
        if local_energy:
            # **The authors' own shape for a scalar read off a message, reused.**
            # ``phi_x`` is ``Linear(message, message) -> act -> Linear(message,
            # 1, bias=False)``; this is that, with ``h_i`` concatenated onto the
            # input so the energy can depend on the node state as well as on its
            # aggregated message.
            #
            # **No output activation.** ``phi_x`` ends in ``tanh`` because its
            # scalar multiplies a displacement and the authors bound it. A bound
            # on ``E`` is not the same object: it would cap the energy, not the
            # force, and a capped energy has a vanishing gradient exactly where
            # the landscape should be steepest.
            self.phi_e = nn.Sequential(
                nn.Linear(hidden_dim + message_dim, message_dim),
                act(),
                nn.Linear(message_dim, 1, bias=False),
            )
            # **Zero, on ``phi_x``'s own precedent.** ``E == 0`` identically at
            # initialisation, so an untrained rule emits no displacement at all
            # and every "does it move" readout is asking about the weights rather
            # than about the draw. The gradient with respect to this weight is
            # *not* zero there -- ``dE/dW`` is the hidden activation, which is
            # nonzero -- so training starts.
            self.phi_e[-1].weight.data.zero_()
        else:
            self.phi_e = None

        if chiral_edges:
            self._widen_for_chirality(message_dim)

        if local_energy:
            # Nothing reads ``phi_x`` once the energy head is in place. Deleting
            # it rather than leaving it is the difference between a 6,432- and a
            # 7,520-parameter rule, and 1,088 of those would be parameters that
            # never receive a gradient and that ``state_dict`` would still carry
            # into every checkpoint and every probe's strict load.
            del self.phi_x

    def _widen_for_chirality(self, message_dim: int) -> None:
        """Give ``phi_m``'s first layer two more input columns, carrying the rest.

        Documented on the class: the existing columns and the bias are copied, so
        the chiral rule is the non-chiral rule plus two columns at a fixed seed.
        """
        old = self.phi_m[0]
        assert isinstance(old, nn.Linear)
        wider = nn.Linear(old.in_features + CHIRAL_EDGE_DIM, message_dim)
        with torch.no_grad():
            wider.weight[:, : old.in_features] = old.weight
            wider.bias.copy_(old.bias)
        self.phi_m[0] = wider
        self.edge_dim = self.edge_dim + CHIRAL_EDGE_DIM

    # -- the published rule's coordinate head, when it still exists ---------

    @property
    def last_coord_layer(self) -> nn.Linear:
        """``phi_x``'s output ``Linear``, or a refusal saying it was deleted.

        ``tests/test_egnca.py`` and four other files reach for this by name. A
        bare ``AttributeError`` from ``self.phi_x`` would be a confusing way to
        learn that this rule has no coordinate head at all.

        **A ``ValueError`` and not an ``AttributeError``**, which is the opposite
        of what the type of the mistake suggests: ``nn.Module.__getattr__`` is
        consulted whenever attribute lookup raises ``AttributeError``, so an
        ``AttributeError`` raised *inside* this property is swallowed and
        re-raised as nn.Module's own "object has no attribute
        last_coord_layer" -- which names the wrong missing thing and loses the
        explanation entirely.
        """
        # ``getattr`` with a default because ``EGNCARule.__init__`` reaches for
        # this property to zero the layer **before** ``local_energy`` is set, and
        # a bare attribute read there surfaces as nn.Module's own
        # "object has no attribute last_coord_layer", which names the wrong
        # missing thing.
        if getattr(self, "local_energy", False):
            raise ValueError(
                "this rule has no phi_x: with local_energy on the displacement "
                "is -grad E from phi_e and the coordinate head is deleted, so "
                "there is no last_coord_layer to perturb or to zero"
            )
        return super().last_coord_layer

    # -- the edge features, which now depend on the coordinates -------------

    def full_edge_features(
        self, x: Tensor, neighbours: Tensor, dtype: torch.dtype
    ) -> Tensor | None:
        """``e_ij``: the sequence channels, then the chiral ones. ``None`` if neither.

        **The chiral channels are a function of ``x``**, which is why this
        overrides :meth:`~aanca.seqcond.SeqCondEGNCARule.edge_features` rather
        than extending it: that method takes ``neighbours`` alone, correctly, as
        the sequence features depend on the chain and not on the coordinates.
        Being a function of ``x`` is the point here -- a handedness channel that
        did not move with the coordinates could not tell ``E`` which mirror image
        it is looking at.
        """
        parts = []
        if self.sequence_edges:
            parts.append(self.edge_features(neighbours, dtype=dtype))
        if self.chiral_edges:
            links = self._require("sequence", self._links)
            parts.append(
                chiral_edge_features(x, neighbours, links, dtype=dtype)
            )
        if not parts:
            return None
        return torch.cat(parts, dim=-1)

    # -- the energy, and the field that is its gradient ---------------------

    def messages(
        self,
        x: Tensor,
        h: Tensor,
        neighbours: Tensor,
        edge_mask: Tensor,
        edge_attr: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """``(m_ij, m_i)`` on the published equations, for the energy branch.

        ``src/aanca/egnca.py`` is protected and offers no hook between ``m_i``
        and the coordinate update, so these two lines are restated here. They are
        restated **once**, and the test file asserts they agree with the port's
        own ``m_ij`` on a random input, so a drift is a failure rather than a
        silent fork.
        """
        weight = edge_mask.to(x.dtype).unsqueeze(-1)  # (R, K, 1)
        difference = x.unsqueeze(1) - x[neighbours]  # (R, K, 3)
        squared = (difference**2).sum(-1, keepdim=True)  # (R, K, 1)
        parts = [
            squared,
            h.unsqueeze(1).expand(-1, neighbours.shape[1], -1),  # h_i
            h[neighbours],  # h_j
        ]
        if edge_attr is not None:
            parts.append(edge_attr)
        m_ij = self.phi_m(torch.cat(parts, dim=-1)) * weight
        return m_ij, m_ij.sum(dim=1)

    def per_residue_energy(
        self,
        x: Tensor,
        h: Tensor,
        neighbours: Tensor,
        edge_mask: Tensor,
        edge_attr: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """``((R,), (R, message))``: ``e_i`` and the ``m_i`` it was read off.

        ``e_i`` is a function of residue ``i``'s neighbourhood only. **It is the
        quantity to compare between structures**, never ``E``: ``E`` is extensive
        by design (see the module docstring), so a longer crop has a larger one
        for no reason that is about the protein.

        ``m_i`` comes back with it because :meth:`forward` needs the same
        aggregate for ``phi_h`` and computing the messages twice would double the
        cost of every step for nothing.
        """
        if not self.local_energy:
            raise ValueError(
                "this rule was built with local_energy off, so it has no phi_e "
                "and no energy -- its displacement is phi_x's, emitted"
            )
        if edge_attr is None:
            edge_attr = self.full_edge_features(x, neighbours, dtype=x.dtype)
        _m_ij, m_i = self.messages(x, h, neighbours, edge_mask, edge_attr)
        return self.phi_e(torch.cat([h, m_i], dim=-1)).squeeze(-1), m_i

    def energy(
        self,
        x: Tensor,
        h: Tensor,
        neighbours: Tensor,
        edge_mask: Tensor,
        edge_attr: Tensor | None = None,
    ) -> Tensor:
        """``E(x) = sum_i e_i``, a 0-dim scalar. Extensive, no ``1/N``."""
        e_i, _m_i = self.per_residue_energy(x, h, neighbours, edge_mask, edge_attr)
        return e_i.sum()

    def forward(
        self,
        x: Tensor,
        h: Tensor,
        neighbours: Tensor,
        edge_mask: Tensor,
        edge_attr: Tensor | None = None,
        moving: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """One CA step. With ``local_energy`` off this is the inherited rule.

        **The gradient, and the three grad-mode cases it has to get right.**

          * ``x`` already requires grad -- the training rollout's steps after the
            first. The energy is differentiated with respect to that very tensor
            and ``create_graph=True``, so the displacement stays differentiable
            both in the parameters *and* in the incoming ``x``: BPTT through the
            rollout survives, which it would not if this detached.
          * ``x`` does not require grad but grad is enabled -- the first step of
            a training sample, whose start is a detached corrupted structure. A
            local leaf is made and ``create_graph=True`` keeps the parameter
            path, which is the only one there is.
          * grad is disabled entirely -- every probe and the held-out evaluation,
            which run inside ``torch.no_grad()``. ``enable_grad`` is entered
            anyway, because without it there is no field at all, and
            ``create_graph=False`` so a 200-step sampler does not accumulate a
            second-order graph it will never use.
        """
        if not self.local_energy:
            if edge_attr is None:
                edge_attr = self.full_edge_features(x, neighbours, dtype=x.dtype)
            return super().forward(x, h, neighbours, edge_mask, edge_attr, moving)

        if x.dim() != 2 or x.shape[-1] != 3:
            raise ValueError(f"x must be (R, 3), got {tuple(x.shape)}")
        if h.shape != (x.shape[0], self.hidden_dim):
            raise ValueError(
                f"h must be ({x.shape[0]}, {self.hidden_dim}), got {tuple(h.shape)}"
            )
        if neighbours.shape != edge_mask.shape:
            raise ValueError(
                f"neighbours {tuple(neighbours.shape)} and edge_mask "
                f"{tuple(edge_mask.shape)} must agree"
            )

        differentiating = torch.is_grad_enabled()
        with torch.enable_grad():
            probe = x if x.requires_grad else x.detach().requires_grad_(True)
            attributes = (
                edge_attr
                if edge_attr is not None
                else self.full_edge_features(probe, neighbours, dtype=probe.dtype)
            )
            if attributes is not None and attributes.shape[-1] != self.edge_dim:
                raise ValueError(
                    f"edge_attr must be (..., {self.edge_dim}), got "
                    f"{tuple(attributes.shape)}"
                )
            e_i, m_i = self.per_residue_energy(
                probe, h, neighbours, edge_mask, attributes
            )
            total = e_i.sum()
            (gradient,) = torch.autograd.grad(
                total, probe, create_graph=differentiating
            )
        shift = -gradient
        if not differentiating:
            # ``m_i`` was built inside ``enable_grad``, so under an outer
            # ``no_grad`` it would otherwise carry a graph the caller never asked
            # for and the 200-step sampler would hold all of it.
            m_i = m_i.detach()
            shift = shift.detach()

        x_new = x + shift
        h_new = self.phi_h(torch.cat([h, m_i], dim=-1))
        if self.is_residual:
            h_new = h + h_new
        if self.norm_type == "pn":
            h_new = pair_norm(h_new)

        if moving is not None:
            if moving.shape != (x.shape[0],) or moving.dtype is not torch.bool:
                raise ValueError(
                    f"moving must be a ({x.shape[0]},) bool mask, got "
                    f"{tuple(moving.shape)} of {moving.dtype}"
                )
            keep = moving.unsqueeze(-1)
            x_new = torch.where(keep, x_new, x)
            h_new = torch.where(keep, h_new, h)
        return x_new, h_new


# -- the score target, and the weighting that makes the band one task -------

#: The sigma weightings this arm can be run with. Config keys, not flags.
SCORE_WEIGHTINGS = ("sigma_squared", "unweighted")


def score_loss(
    field: Tensor,
    clean: Tensor,
    noisy: Tensor,
    sigma: float,
    mask: Tensor,
    weighting: str = "sigma_squared",
) -> Tensor:
    """Denoising score matching on the rule's own displacement.

    The target is the score of the Gaussian perturbation kernel,

        ``s*(x~) = (x_clean - x_noisy) / sigma**2``

    and ``field`` is what the rule emits, which for ``local_energy`` is
    ``-grad_x E``. So the rule is trained to *be* the score and the energy is
    trained to be the log-density, up to a constant, on the bounded support it is
    built from.

    **THE WEIGHTING, AND WHY THE UNWEIGHTED FORM IS UNUSABLE.** The target's
    magnitude is ``O(1/sigma)``, so an unweighted squared error carries a
    ``1/sigma**2`` and a log-uniform band contributes ``sigma**-2`` as much at
    its bottom as at its top. On ``[0.5, 2.0]`` that is a factor of 16 between
    the ends from the parameterisation alone, before any protein enters;
    ``[0.5, 30]`` would be 3,600. The run would be a measurement of the smallest
    sigma with the rest of the band as noise.

    ``sigma_squared`` -- ``lambda(sigma) = sigma**2`` -- is the standard fix and
    the one the preconditioning literature arrives at from the same requirement
    (Song & Ermon's ``lambda(sigma) = sigma**2`` choice; EDM's ``c_out`` weighting
    is this statement written as an output scaling instead of a loss scaling).
    It collapses to

        ``lambda(sigma) * ||s - s*||**2 = ||sigma * s + epsilon||**2``,
        ``epsilon = (x_noisy - x_clean) / sigma ~ N(0, I)``

    which is **dimensionless and O(1) at every sigma in the band**, so each noise
    level contributes comparably and the loss at initialisation is
    ``E||epsilon||**2 = 1`` per coordinate whatever the band is. That last
    property is the one worth having in a smoke test: a first-update loss far from
    1.0 means the corruption and the target disagree, not that training is hard.

    ``unweighted`` is kept so the claim above is a one-key ablation rather than a
    paragraph, and it is **not** the default.

    Averaged over the ``mask``'ed residues and over the three coordinates, so the
    number does not depend on crop size or on how much of the crop was corrupted.
    """
    if weighting not in SCORE_WEIGHTINGS:
        raise ValueError(
            f"weighting must be one of {SCORE_WEIGHTINGS}, got {weighting!r}"
        )
    if sigma <= 0:
        raise ValueError(f"sigma must be positive for a score target, got {sigma}")
    if mask.shape != (field.shape[0],) or mask.dtype is not torch.bool:
        raise ValueError(
            f"mask must be a ({field.shape[0]},) bool mask, got "
            f"{tuple(mask.shape)} of {mask.dtype}"
        )
    if not bool(mask.any()):
        raise ValueError("no residue is in the mask, so there is no score to match")
    displacement = clean - noisy  # sigma**2 * s*
    if weighting == "sigma_squared":
        residual = sigma * field - displacement / sigma
    else:
        residual = field - displacement / (sigma * sigma)
    return residual[mask].pow(2).mean()


#: Why the displacement is ``-grad E`` with a **unit** step and no schedule.
#:
#: Tweedie's identity makes ``x~ + sigma**2 * s(x~)`` the posterior mean of the
#: clean structure, so the step size that turns an exact score into an exact
#: denoiser is ``sigma**2``. This rule takes no timestep input, by design and by
#: the project's standing claim, so one step size has to serve the whole band --
#: and the sigma-independent choice is the geometric mean of ``sigma**2`` over the
#: log-uniform band, which on ``[0.5, 2.0]`` is ``0.5 * 2.0 = 1.0`` **exactly**.
#:
#: So a unit step is not a convenience here: on this band it *is* the
#: sigma-independent Tweedie step, and that is a second and independent reason the
#: band is ``[0.5, 2.0]`` rather than ``[mvp_narrow]``'s agreement alone. On
#: ``[0.5, 30]`` the same quantity is 15, so a unit step would be 15x too short at
#: the band's centre and the no-schedule claim would be paying for it.
TWEEDIE_UNIT_STEP_BAND = (0.5, 2.0)
