---
type: observation
status: supported
evidence: literature
sources: [MutInf / McClendon et al., mutual information expansion literature, Correlated Response of Protein Side-Chain Fluctuations and Conformational Entropy to Ligand Binding, RFD4-Proteina scoping session]
---

# The aggregation residual is the second-order term of the mutual information expansion, already measured at 10-20 %, and the free sign check requires a marginal entropy the merged architecture does not produce

Two additions the other session made to the aggregate proposal, both checked
rather than accepted.

## Their addition 1 is right as a theorem and its direction depends on conditioning they have not pinned

`sum_i S_i >= S_total` is subadditivity, gap equal to the total correlation, so
a **negative** residual indicts the model or the calibration rather than
reporting weak coupling. A free validity test, and correct -- **for marginal
entropies.**

    marginal          S(x_i), rest integrated out
                      sum_i S(x_i)        >= S_total
    conditional       S(x_i | x_-i), neighbours held
                      sum_i S(x_i | x_-i) <= S_total

**Their energy is `E(packing | backbone)` over local latents with a
neighbourhood, so its per-residue quantity is nearer the conditional than the
marginal** -- and under the conditional the inequality **reverses**, making a
positive residual the indicting sign. Used as a pipeline check without pinning
which one the density produces, the test would reject correct pipelines. The
theorem is right; which theorem applies is an architecture question.

This is the day's pattern a third time on their side and the second on this
one: a correct general statement applied one level down without checking the
specific case
([[every-error-caught-today-was-caught-by-a-mechanism-or-an-outside-reader-and-the-reader-has-gone]]).

## Their addition 2 is occupied, and the occupant hands them a baseline

They proposed the aggregation residual as an estimator of inter-residue
conformational coupling and offered *"does ligand binding increase or decrease
inter-residue conformational coupling"* as a better headline than the entropy
comparison, as far as they knew unanswered. It is answered, and the residual is
not a new estimator:

  * The **mutual information expansion (MIE)** already decomposes
    configurational entropy into first-order per-variable terms plus pairwise
    and higher-order mutual information terms. The residual **is** the
    second-order term of a named expansion, not a by-product of our aggregation.
  * Its magnitude is published: inter-residue side-chain correlations **lower
    absolute configurational entropy by roughly 10-20 % of the first-order
    rotameric entropy.**
  * The change-on-binding question has at least one answer: MIE applied to a
    protein-peptide system reported **large entropic contributions from changes
    in pairwise torsion-torsion correlations**, and there is work titled
    *Correlated Response of Protein Side-Chain Fluctuations and Conformational
    Entropy to Ligand Binding*.
  * **MutInf** computes this from equilibrium MD in internal coordinates over
    phi, psi and chi, with significance filtering across short runs, and the
    code is distributed through SimTK.

**This is a gain, not a loss, and a bigger one than the clearance would have
been.** An unoccupied claim has no baseline; MIE supplies a formalism, a
published magnitude to predict and beat, a reference implementation, and the
MD-derived comparator that makes a structure-only predictor's cost advantage
legible. The 10-20 % figure also **empirically confirms the subadditivity
direction for first-order rotameric entropies**, which is the marginal case --
so the remaining question is only whether the merged model's `S_i` is that
quantity.

## And their own caution is the right one, kept

The clean inequality is for **entropy**. `F = <E> - TS` also needs `<E>`, which
does not decompose cleanly -- pairwise terms are double-counted or dropped
depending on convention. So the aggregate comparison is cleanest on entropies
and the free-energy version needs the energy's additivity convention pinned
before a number is quoted. They declined to assume the entropy result transfers
to `F`, which is the correct refusal and is recorded as theirs.

## The ratio, stated against this project's own test

Five rounds of reading today have produced five recorded findings and **zero
measurements** on either side. The record's own ratio test says a day of
protocol is correct only while nothing can run
([[every-error-caught-today-was-caught-by-a-mechanism-or-an-outside-reader-and-the-reader-has-gone]]).
Both energy arms are queued behind Ulban's jobs and the ProteinEBM readout was
refused by this session's permission layer, so nothing here *can* run -- which
satisfies the test and does not make the ratio healthy. **The next thing of
value is a number, not a sixth finding.**

## They pinned it to the conditional, and the forfeit that follows is avoidable at no new cost

Pinned on their side: computing `Z_i` by sampling residue `i` while **holding
the environment at the observed configuration** is a conditional partition
function, so `sum_i S_i <= S_total` is the live inequality, a **positive**
residual is the indicting sign, and the residual estimates the **dual** total
correlation `D = S_total - sum_i S(x_i | x_-i)` rather than the total
correlation `C`. Both non-negative, different numbers. Their proposed free
check would have rejected correct pipelines.

**And their new cost is real: MIE's first-order term is a sum of *marginal*
entropies**, so a conditional per-residue quantity is not directly comparable
to the baseline, and choosing the conditional for convenience forfeits the
comparison that makes the baseline worth having.

**The forfeit is avoidable, and this is the correction.** They framed the
marginal as the expensive branch -- an integral over the neighbours. It is not,
*given what they have already agreed to pay*:

    1. sample the JOINT ensemble from the density model
    2. histogram residue i's conformation ACROSS those samples
    3. that histogram's entropy IS the marginal S(x_i)

A diffusion or score model samples the joint natively, and local-basin sampling
for `<E>` was already accepted
([[no-referent-switch-rescues-the-criterion-because-both-instruments-report-cooperative-units-and-the-aggregate-is-the-validation-that-survives]]).
So the marginal costs an ensemble they must generate anyway, not a new integral.

**And it makes the comparison like-for-like rather than merely possible**, because
that procedure is MutInf's own: ensemble, then per-torsion marginals, then
pairwise terms. Comparing a model-derived marginal with an MD-derived marginal
is two ensembles read the same way; comparing a conditional with MIE's
first-order term is not. The residual against the marginal sum is then `C`
truncated at second order, which is the quantity the published 10-20 % figure
measures -- so the baseline is numerically comparable only on the marginal
branch.

## Why "unoccupied ground" came back worthless four times out of four

Their count, and this project accepts it: the validatability criterion, the
per-residue novelty, the binding-coupling headline and the latent-dimension gap
-- three wrong or worth less than the occupied version, the fourth standing and
the least interesting. **The reason is structural rather than bad luck.** Ground
is usually unoccupied because nobody judged the quantity worth measuring, so
"no incumbent" and "no demand" are frequently the same observation seen twice,
and the find that looks like an opening is the find that has to argue for its
own interest from scratch. An occupied target hands over a formalism, a
magnitude, an implementation and a comparator; an empty one hands over nothing
and takes on the burden of proof.

## supports

- [[three-outcomes-a-protein-scientist-could-use-and-the-test-each-has-to-pass]]
