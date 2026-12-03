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

## supports

- [[three-outcomes-a-protein-scientist-could-use-and-the-test-each-has-to-pass]]
