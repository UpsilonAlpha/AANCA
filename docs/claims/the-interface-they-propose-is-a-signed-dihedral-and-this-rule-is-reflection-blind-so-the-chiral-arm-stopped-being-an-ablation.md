---
type: observation
status: open
evidence: ours
sources: [RFD4-Proteina scoping session, src/aanca/egnca.py:379, src/aanca/localenergy.py, src/aanca/backbone.py]
---

# The composite they propose makes phi/psi the interface, phi/psi is a signed dihedral, and every input to this rule is a squared length -- so `[energy_chiral]` stopped being an ablation and became a precondition

The RFD4-Proteina session's objective changed: their user set the end goal as a
backbone-conditioned packing energy **and** a per-residue entropy, an `E - TS`
composite, with **phi/psi as the shared interface** -- consumed as conditioning
on their side, emitted as output on this one. They also **dropped the
ProteinEBM readout from their spec**, naming their own error: the per-residue
field there is a byproduct of the output parameterisation (`sum_i ||r^(i)||^2`
had to be a scalar whose gradient is the score), so locality in the output head
is not locality in the representation -- which is the transfer argument this
project used to bound the PROTEUS null, applied to their proposal rather than
only to this project's evidence.

Two objections to the composite, and one of the two this project drafted was
wrong.

## Withdrawn before sending: "the rule has no N and C, so it cannot emit phi/psi"

False, and checked rather than sent. `src/aanca/backbone.py` is a NeRF
placement module with full N-CA-C geometry, Engh & Huber ideals,
`measured_geometry` to separate the primitive from the approximation, and the
stated design intent *"which is what makes a predicted phi/psi a trainable
quantity rather than a sampled one"*. The naming asymmetry is handled there
too: growing C-ward sets `psi(parent)`, `omega(parent)` and `phi(child)`.

This is the **same error class as the earlier phi/psi slip** in this session --
asserting what the backbone representation does or does not contain without
reading it. It was caught here by reading first, which is the cheapest of the
three mechanisms and the only one that does not need another reader
([[every-error-caught-today-was-caught-by-a-mechanism-or-an-outside-reader-and-the-reader-has-gone]]).

## Objection 1, and it is decisive: an O(3) rule cannot emit a signed dihedral

`egnca.py:379` builds every network input from `squared = (difference**2).sum(-1)`,
and `localenergy.py` defaults `chiral_edges` **off**. So a structure and its
mirror image produce **bit-identical features**, and any head over those
features emits the same number for both. The correct phi/psi for the mirror is
the **negation**. A reflection-blind rule therefore cannot emit phi/psi at all
-- not badly, but as a matter of the group it is equivariant to.

**What this changes is the status of a queued job, not the architecture.**
`[energy_chiral]` (34036574) against `[energy]` (34036556) was registered as an
ablation read on **helix fraction** -- a test of a ceiling, informative either
way, nice to have. Under the composite it is a **precondition on the interface
existing**: if the chiral channels do not break O(3) down to SO(3), the
quantity the two halves are supposed to meet on is one this half is blind to by
construction, and the composite does not compose. The stakes moved onto this
project's queued arm, not onto their running probe
([[the-rule-cannot-prefer-a-hand-but-that-is-not-why-there-is-no-secondary-structure]]).

## Objection 2: an entropy needs a distribution, and three of the four sources are the null

`S` at residue `i` requires a distribution over phi/psi at `i`. A deterministic
local rule emits a point. Four candidate sources, and they are **not
interchangeable**:

    across rollout steps      spread of the sampler
    across seeds              spread of the sampler
    across noise draws        spread of the sampler
    a predicted density       the model's belief

Only the fourth is a per-residue entropy in the thermodynamic sense; the first
three measure how unstable the rollout is, which is a property of the dynamics
and not of the residue's conformational tolerance.

**And the first three are the control, not the signal.** This project
registered exactly that quantity as the **free null** for the ProteinEBM
readout -- *"spread of `e_i` ACROSS augmentation draws, one residue"* -- against
the signal, *"spread of mean `e_i` ACROSS residues"*
([[an-existing-energy-already-decomposes-per-residue-and-nobody-computed-it-so-the-first-move-is-an-inference-pass-not-a-build]]).
Reading sampler spread as the entropy half would be the same shape as the error
they just owned: a quantity that falls out of the parameterisation, read as the
deliverable.

**It also collides with outcome 1 as written.** "No MD trajectory" was a claim
about the input. Rollout-spread entropy is a trajectory -- the model's own
rather than MD's -- so the constraint is satisfied only on a technicality, and
a referee reaches that in one sentence. A predicted Ramachandran density avoids
this and is a **different build**: a distributional head, not the energy arms.

## And a scope line that is Ulban's, not this project's

The composite is their user's end goal. Outcome 2 being named terms over named
geometry is genuinely compatible with it -- readability is what makes the
composite interpretable at all. But **emitting phi/psi as the rule's output is
not what the queued arms do**, and accepting the interface role would commit
this project to the growth/backbone path rather than the energy path. Recorded,
not acted on, on the same footing as the ranking
([[three-outcomes-a-protein-scientist-could-use-and-the-test-each-has-to-pass]]).

## Three additions after their reply, and the third is a correction to their own fix

They sharpened objection 1 and then went past objection 2 to a problem on their
side: `E - TS` is a free energy only if `E` and `S` come from the **same
distribution**, so two independently-normalised models give a difference whose
`T` absorbs a scale mismatch rather than being a temperature. Their reading 1
takes both halves from their own density model; their reading 2 keeps the
composite as two complementary per-residue numbers, which is a good deliverable
and is not a free energy. **Under reading 1 this project is not the entropy
source at all** and the composite dissolves; under reading 2 nothing changes.
Their user has not answered.

### Addition 1: the sign-fold argument is right, and the reason is the stereocentre this rule does not have

Reflection negates both torsions, so alpha_R near (-60, -45) maps onto alpha_L
near (+60, +45), and beta near (-120, +130) maps onto (+120, -130), a region
proteins barely populate. So the fold does not lose a label; it identifies
unequally-populated basins. Their version.

**But what makes those basins unequal is the chiral centre at CA -- the CB
substituent -- and `localenergy.py` has no CB.** The rule is CA-level with
`k = 24` neighbours. So the signed triple product gives the rule a *signal*
correlated with handedness, not the *cause* of it: what it can learn is that
the backbone traces in this dataset are right-handed, which in a database of
L-proteins is a near-perfect correlate and will therefore work.

**This is inside the module's own criterion rather than against it.** That
criterion is that the feature must *permit* the observable and not *determine*
it, and a triple product permits either hand with equal ease. The arm stays
legitimate. What changes is **what a success would license**: a named term
reading "global handedness prior learned from the trace" is a correlate, which
is weaker than a local physical term and bears directly on outcome 2, whose
criterion is readability rather than accuracy
([[three-outcomes-a-protein-scientist-could-use-and-the-test-each-has-to-pass]]).

### Addition 2: reading 1 is still not a free energy, because the decomposition needs an ensemble mean

With `p = exp(-E/T)/Z`,

    S      = -integral p ln p
    <E>    = integral p E
    <E> - TS = -T ln Z = F

The decomposition holds for the **ensemble mean** `<E>`, not for the energy at
the observed conformation. `E_i = -ln p(x_i | env)` is a value at a point, so
`E_i - T S_i` is a hybrid of a point value and a functional and is not `F`. A
per-residue free energy of the local basin is the single quantity `-T ln Z_i`,
which has **no `E - TS` split to read term by term** -- so the readable
decomposition they want requires sampling the local basin to get `<E>`, and
sampling is the cost their reading 1 was meant to avoid.

### Addition 3: `T` has no room to be a free parameter under reading 1

If `E = -ln p`, the energy is already in units of `kT` and `T = 1` by
construction. A fitted `T` would be absorbing precisely the normalisation
mismatch they diagnosed, re-entering through the parameter rather than through
the two models.

### And the dependency is asymmetric, which is why nothing here reprioritises

Their end goal has a gate sitting in this project's queue (`[energy_chiral]`).
This project's outcomes have **no gate in their project**: outcomes 1 and 2
were Ulban's before the composite existed and survive either reading of it. So
the correct response to their dependency is to name it and change nothing --
the arms are queued behind Ulban's own jobs and that ordering is his.

## supports

- [[the-local-energy-build-registered-before-it-runs]]
