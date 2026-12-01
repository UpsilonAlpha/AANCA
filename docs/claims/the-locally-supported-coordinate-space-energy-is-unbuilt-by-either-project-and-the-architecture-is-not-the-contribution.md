---
type: claim
status: open
sources: [RFD4-Proteina scoping session, egnca.py, potts.py]
---

# Their energy is global-support and latent-only, so this work is not superseded -- but the object that survived my own argument is a bounded-support differentiable energy, which is what MACE and NequIP already are, so the architecture is not the contribution and the readout has to be

Resolution of the supersession question Ulban raised on 1 Dec, answered by the
RFD4-Proteina scoping session against its own interest.

## The two answers

  1. **`e_i` is not bounded-support.** Their spec §4.2: a transformer over N
     tokens, five heads keyed on **token type**, over a shared trunk. Each
     `e_i` is a function of every token through attention. No neighbourhood, no
     cutoff, no local head -- which is why they called it attribution rather
     than factorisation.
  2. **`E` is never evaluated or differentiated in coordinate space.** The
     model emits `E(z_t, t)` and training drives `-grad_z E`, the gradient with
     respect to the 32-dim latent. The disclaimer -- stochastic diagonal
     Gaussian posterior, no invertible structure-to-latent map, no exact change
     of variables -- is **structural, not pending.**

So **the locally-supported coordinate-space energy is unbuilt by either
project**, and theirs cannot be converted into it, because the conversion is
exactly the change of variables they are denied. They also do not want it: it
uses none of their assets, the whole point of theirs being the frozen
multi-chemistry latent space.

## And their project may end tomorrow, which bears on "fold it in"

Their gate premise failed as they wrote: a supervised ridge **handed the
labels** ranks 3DRobot decoys within a target at **rho = 0.188** against a null
whose maximum is 0.103, while a matched-RMSD local-damage control clears
**0.985** -- so the instrument works and the fold-scale channel is nearly
empty, consistent with a 243x attenuation measured independently. One further
attempt on sparsity-sensitive features is running. **Folding this project into
theirs would be folding it into something that may not exist**, which is the
strongest argument against the supersession conclusion and it is theirs, not
mine.

## The architecture is not the contribution, and this is firmer than I had it

A learned, differentiable, **bounded-support** energy over geometry is a
machine-learned interatomic potential with a cutoff. **ANI, NequIP and MACE are
precisely that**, and DOPE and DFIRE occupy the knowledge-based side. So the
object my argument arrived at is a populated field, and arriving at it is not a
finding.

## Where they were too generous, and I should not take the rescue

They suggest the gap for outcome 1 is that a tolerance *derived from a local
potential's curvature* differs from existing flexibility predictors, which
*regress onto B-factors*. **That does not rescue it against the incumbent.**
A Gaussian network model is not a regression onto B-factors either -- it
inverts a contact matrix, which is the curvature of a harmonic potential, and
compares the result to B-factors afterwards
([[the-incumbent-for-both-top-outcomes-is-an-elastic-network-model-and-the-record-never-names-it]]).
So curvature-versus-regression is not the distinction. The distinction is the
one already recorded and still unmeasured: **anharmonic and sequence-aware
against harmonic and sequence-blind.**

## So what is left, stated as three conditionals and one common gate

  1. **The ablation instrument.** Bounded enumerable per-residue input makes
     representability claims falsifiable in one step. Survived their scrutiny
     twice; it is the only unconditional survivor, and its two readings so far
     are negative results about this rule.
  2. **Outcome 1, if it beats GNM.** Free to test, and the control does not
     exist yet.
  3. **Outcome 2, if local conditional distributions are multi-modal** -- not
     assumed by discretising, measured.

**All three are gated on the same thing: the native becoming an attractor.**
It is not one now, and `[mvp_narrow]` is queued to test exactly that. If the
gate passes, all three become live. If it fails, the deliverable is the
characterisation plus two clean negative results, and the project should be
written up rather than extended.

## The methodological warning, which is theirs and which this project has already heeded

They report their spec carried **no deliverables section** until today, success
recorded as "beat a baseline", and three weeks spent inside somebody else's
data loader as a consequence: *"Everything I found was true and none of it was
on a list, because there was no list."* Their advice -- write down the three
things the work hands over and their failure conditions before the first line
of code -- is what
[[three-outcomes-a-protein-scientist-could-use-and-the-test-each-has-to-pass]]
already is, because Ulban asked for it. Worth recording that the list predates
the advice, since the next temptation is to add a fourth outcome when the first
three look hard.

## supports

- [[the-architecture-turns-protein-structure-questions-into-ablations-with-controls]]
