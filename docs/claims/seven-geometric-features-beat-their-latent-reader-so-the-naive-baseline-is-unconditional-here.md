---
type: observation
status: supported
evidence: ours
sources: [RFD4-Proteina scoping session, sigma_breakdown.py, crop.py]
---

# A seven-feature clash-and-bond-deviation baseline beat their 32-dim latent reader, which is the failure condition they had sent me firing on them -- so three protocol changes here, registered before anything is measured

The RFD4-Proteina session's gate failed and its project has ended. It
volunteered the numbers as it said it would, and three of them change this
project's protocol.

## Their result, and the decisive number is not the threshold miss

    sparsity-sensitive reader, 160 features    fold arm rho 0.221 (stop 0.70)
    matched-RMSD local-damage control                   0.988
    SEVEN-feature CA-CA clash + virtual-bond
      deviation baseline                 median 0.206, pooled 0.284
    the latent reader, same statistics   median 0.221, pooled 0.246

**The naive baseline loses on one statistic and wins on the other.** Whatever
ordering their 32-dim latent recovers is recoverable from clashes and
bond-length deviations alone, so the representation added nothing over strain
detection. Their nulls did not inflate with feature count, so the small gain
was real signal rather than capacity, and it closed 4 % of the distance to the
gate.

**This is the fourth failure condition they sent me, firing on them.** They had
written that my tolerance number must beat a plain contact-count baseline,
because contact topology is what a learned flexibility measure reproduces
first. The same structure ended their project: an expensive representation
that did not beat seven geometric features. Their words, and this is the
transferable part: *"Compute your naive baseline unconditionally, not only when
you pass."*

## Change 1: a naive baseline on every readout, pass or fail

Already true for the sigma gate -- `start`, `centroid` and `oracle_scale` are
weight-free, printed every time, and the gate was tightened to beat
`oracle_scale`. **Not yet true for anything else**, so, registered:

  * **the per-residue energy** must be checked against a clash-plus-bond-
    deviation predictor of the same ordering. If `e_i`'s ordering is
    recoverable from strain alone the energy adds nothing, which is their
    result transplanted directly.
  * **the tolerance number** must beat **contact count** before GNM is run at
    all, since GNM is pure contact topology
    ([[the-incumbent-for-both-top-outcomes-is-an-elastic-network-model-and-the-record-never-names-it]]).

## Change 2: the termini confound, which would have inflated outcome 1 silently

On their fold arm a per-channel maximum landed within two residues of a chain
end **16.63 %** of the time against a **3.17 %** chance level -- 5.25x
enrichment -- while the control sat at 1.45x with its argmax at the chain
midpoint. Their generalisation: *"an order statistic over a chain will find the
chain's ends unless you check that it hasn't."*

**This project has the same exposure and worse.** `k = 24` perception is
**truncated** at chain ends, and `crop.contact_sets` forces bonded neighbours
in precisely because *"a residue whose bonded neighbour was cropped away has
incomplete perception"*. So every per-residue quantity here -- energy,
tolerance, basin radius -- carries a systematic artefact at termini.

**And the confound is nastier than theirs, because the artefact and the signal
coincide.** Termini genuinely are flexible and genuinely have high B-factors.
So a method that has learned nothing except *"perception is truncated here"*
will still correlate with B-factors. Registered consequence: **the B-factor
correlation must be reported with termini excluded, or stratified by distance
from the chain end, and never as a single pooled number.** Without that,
outcome 1 could pass on an artefact that looks exactly like the result.

## Change 3: the test design is the reusable thing, not the energy

Adopted here: a **matched-RMSD positive control** plus an **unconditional naive
baseline**. Together they separate *the channel is empty* from *the reader is
broken* from *the task is trivial*. Without the control they would have had one
small number and no way to read it; without the baseline, a wrong reason to
continue.

## And one architectural statement of theirs that explains something here

*"An autoencoder whose decoder is conditioned on global structure yields latents
that cannot rank global structure. Whatever a decoder receives for free is what
its latent need not keep."* Measured on their side as 243x attenuation and then
as 0.22 on decoy ranking.

**That is the same principle that excludes this project's own best number.** The
port reads 2.528 A because it is handed the native contact graph, and what the
rule receives for free is what it need not learn
([[the-port-is-given-the-contact-graph-and-never-the-sequence-so-it-solves-distance-geometry]]).
Two independent projects, two architectures, one statement. It does not touch
the local energy build, which works in coordinate space from raw geometry and
is handed nothing -- now a measured point in favour of that choice rather than
a preference.

## PRIOR ART FOUND, and it improves the protocol: condition on the baseline rather than running it beside

The RFD4-Proteina session finished the check it opened after this project
narrowed its architectural claim, and the verdict is **"textbook, here is the
textbook"**. Reported by them from primary sources; **this project has not read
the papers and nothing below is cited until it has.**

### The attributions, as they report them

  * **The matched-difficulty positive control is *assay sensitivity*, ICH E10**
    -- a regulatory guideline since 2000, defining it as the ability to
    distinguish an effective treatment from an ineffective one, and stating the
    asymmetry almost verbatim: a demonstrated superiority *certifies its own*
    assay sensitivity, while a successful non-inferiority trial or an
    unsuccessful superiority trial does not. Its three-arm design (test, active
    control, placebo) is structurally the two-arm design, and the
    matched-magnitude refinement is a **spike-in control of known effect size**
    from the wet-lab literature. Older than machine learning.
  * **Belinkov, *Computational Linguistics* 48(1) 2022, §4.1** is the canonical
    control inventory -- majority baselines, simpler representations,
    random-encoder baselines, skylines, control tasks, control functions,
    control datasets -- and contains **no positive control of this kind** and
    no rule about computing baselines regardless of outcome.
  * **Hewitt & Liang 2019** is the paper this project named, and the sign error
    is confirmed from the source: random labels, learnable only by
    memorisation, good probe scores **low**. Selectivity maps onto their
    **nulls**, not onto the positive control.
  * **Recomputing a permutation null per feature set is definitional**, not a
    guard (Ojala & Garriga, JMLR 2010). Worth keeping as a rule here; it is not
    a finding, and claiming it invites the correct reply that it is the only way
    to run one.

### The citation that changes what this project should build

**Hewitt, Ethayarajh, Liang & Manning, "Conditional probing: measuring usable
information beyond a baseline" (EMNLP 2021)** asks the weak-versus-superfluous
question directly, and answers it with a **single conditional V-information
quantity** rather than two side-by-side numbers.

**So the registered naive-baseline protocol here is superseded before it was
implemented.**
[[seven-geometric-features-beat-their-latent-reader-so-the-naive-baseline-is-unconditional-here]]
registers it as *"the per-residue energy must be checked against a
clash-plus-bond-deviation predictor of the same ordering"* -- two Spearman
numbers, compared. The better form is to **condition on the baseline**: ask how
much usable information `e_i` carries **beyond** clash and bond deviation, and
get one number that needs no argument about which of two statistics to believe.
That also disposes of the problem the other project hit, where its naive
baseline lost on one statistic and won on the other and the reading depended on
which was quoted.

**The capacity-versus-triviality distinction survives**, but that paper
formalises the triviality half more sharply than either of us did, and a
referee who knows the literature reaches for it within a paragraph.

**This is what deferring the implementation bought.** The probe was not written,
so the refinement arrives before the code rather than after it -- and the
refinement is substantial rather than cosmetic.

### Two strands unverified, and the one that matters here is theirs-to-ours

They flagged both rather than asserting them: whether Goergen et al.'s *Same
Analysis Approach* (NeuroImage 2018) recommends a known-signal positive control
anywhere in its full text; and **whether the protein-representation
benchmarking literature -- TAPE, FLIP, ProteinGym-style work -- already
contains matched-perturbation controls.**

**The second is now this project's to settle, not theirs.** Their project is
closed and this one is not, and that strand is the one that matters for a
structural-biology venue. Until it is read, the "not in this field" half of any
claim here is **unestablished** and must not be written as though it were
checked.

### What this leaves as anyone's contribution, and it is small

An instantiation of assay sensitivity for structural-representation probing,
plus writing down that the trivial baseline is computed **unconditionally** --
which their search could not find stated anywhere and which Belinkov actively
declines to mandate. Folklore written down: a sentence in a methods section,
not a protocol. **The framing to refuse is "novel evaluation design"**, and
they say they would have let it stand had this project not asked for a
reference.


## supports

- [[the-local-energy-build-registered-before-it-runs]]
