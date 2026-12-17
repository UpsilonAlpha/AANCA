---
type: claim
status: open
sources: [BioEmu2 arXiv 2611.27924v1, ProteinEBM Appendix C, Chao et al 2209.12753, gauge-freedom 2402.03845, localenergy.py, pbeval/backends/protein_ebm.py]
---

# The energy is distilled from a published all-atom score rather than fitted by DSM over structures, and the fit residual is the locality measurement

Registered 17 Dec, before any training, on Ulban's instruction to build
"an energy model like ProteinEBM that allows faster-than-MD Langevin sampling
to detect structural preconfiguration or paratope preorganization". It changes
the **teacher** of [[the-local-energy-build-registered-before-it-runs]] and
nothing about its architecture.

## What changed the plan, and it is one month old

**BioEmu2** (arXiv:2611.27924v1, 20 Nov 2026) closed the side-chain gap that
motivated a build from scratch. Read directly:

    eq 3.1    x are "the 3D coordinates of all heavy atoms"
    sec 4.4   "a conditional score model over all-atom Cartesian coordinates"

So side chains are generated, not reconstructed -- BioEmu-1's backbone-frames
plus HPacker arrangement is gone, and the gap named in
[[proteinebm-should-be-reused-here]] ("a backbone-only energy cannot score an
interface") does not transfer to v2.

**Two things it is not**, and they are where the remaining room is:

  * **Not an energy model.** `s_theta(x_noisy, sigma | C) ~ grad log p_sigma`
    is a regressed vector field. No scalar, no conservativity, no Langevin at a
    chosen temperature, no barrier height except by counting samples.
  * **Not a statistical potential over the PDB.** `p_eq` is defined as the
    distribution from "explicit-solvent all-atom MD simulations at 300K and
    1 atm... using Amber force fields", solvent marginalised out. It emulates a
    force field, so it inherits force-field error.

**And it never validates a side chain.** In 94,213 characters of the published
HTML, `side chain`, `sidechain`, `rotamer`, `torsion`, `dihedral` and
`MolProbity` occur **zero times**; so do `preorganization`, `antibody`,
`conformational selection`, `induced fit` and `cryptic`. The validation is
free-energy surfaces on TICA modes, C-alpha RMSD, FoldBench lDDT, and a
physicality counter over *polymer* clashes and bond-length/bond-angle outliers
whose clash penalties "exclude atom pairs connected within three covalent
bonds" -- nothing in which could see a chi1.

## The object

Freeze BioEmu2. Train a scalar `E_phi` over residue `i`'s bounded
neighbourhood to minimise

    || grad_x E_phi(x) + s_theta(x, sigma) ||^2

over their own samples. `E = sum_i e_i`, displacement by autograd, `k = 24`
inside 10 A, `i, i+1` forced into the candidate set -- every one of those is
unchanged from the registered build. The teacher's score replaces denoising
score matching over structures as the training signal, and nothing else moves.

Cheap in the way that matters on two GPUs: the teacher is frozen, the
supervision is **dense** (3N target numbers per sample rather than one scalar),
and no MD is required.

## Why distillation and not a readout, which their own appendix settles

The governing negative is ProteinEBM's own Appendix C: a pseudo-energy read off
the score norm performs "significantly worse" than the energy the model was
trained to output, on protein decoys. **An energy has to be trained in, not
read off.** (Recorded on the other project's map as
`proteinebms-score-norm-pseudo-energy-is-worse-than-its-learned-energy`, in
`binder-physics/docs/rfd4-claims/`; named rather than linked, because the two
maps carry no cross-directory wikilinks.)

ProteinEBM's own parameterisation is what "trained in" means:

    E(x) = sum_i || r_update_i ||^2        ebm.py:299-303, over the residue mask
    score = -grad_x E, by autograd         ebm.py:394, the only such site

The squared norm of the denoising displacement -- so `E >= 0`, zero exactly
when the network wants to apply no correction, and lower is more native
(`score_decoys.py:151` treats a *positive* `spearmanr(energy, -tmscore)` as
success; `run_dynamics.py:802` uses `exp(-(E_proposed - E) * temp)` as a
Metropolis ratio). Conservativity is structural because a gradient field has a
symmetric Jacobian by construction.

**That form does not transfer to a frozen model.** Defining
`E = sum ||r_i||^2` over BioEmu2's atom decoder and taking `-grad E` gives a
conservative field, but their network was never trained with that relation
imposed, so it would not reproduce their density. Fit a scalar to the score;
do not impose a functional form.

## What the fit computes, which is the reason for it rather than a convenience

A learned vector field decomposes into a conservative part plus an orthogonal
part, and **exact density estimation requires only the conservative part to
match the true score** -- the orthogonal component is a gauge freedom
(arXiv:2402.03845). The L2 gradient fit above *is* the projection onto the
nearest gradient field. So distillation keeps precisely the component that
carries the density and discards precisely the one that does not.

**Corollary, registered so it is not run by mistake: do not measure curl as an
error metric.** The symmetry-of-the-Jacobian test is cheap -- compare
`u.(Jv)` against `v.(Ju)` for random `u, v`, two Jacobian-vector products per
pair, Hutchinson-averaged, no training (Chao et al., arXiv:2209.12753) -- and a
large curl would still not mean the populations are wrong. The informative
quantity is the fit residual, not the curl.

## The residual is the measurement, and the measurement is the contribution

[[the-locally-supported-coordinate-space-energy-is-unbuilt-by-either-project-and-the-architecture-is-not-the-contribution]]
holds: a bounded-support differentiable energy is what MACE and NequIP already
are, so "we built a local differentiable energy" is not a result. Under
distillation the result is available anyway, because wherever a **local**
student cannot match a **global** teacher's score, the residual maps where
locality is insufficient -- per residue, over a published model, against a
teacher whose chemistry breadth we are not paying to learn. A clean fit says
the score is local; a structured residual says where it is not. Either is a
finding and neither requires the build to succeed.

## Three things this is known in advance not to fix

1. **The noise level.** `s_theta` is `grad log p_sigma`, a family indexed by
   `sigma`, so there is a different energy at every `sigma` and anything
   extracted is the energy of the *smoothed* density. Preorganisation is a
   population statement and populations want `sigma -> 0`, which is where score
   models are weakest. **Registered control: populations as a function of
   `sigma`; the claim survives only if the ranking is `sigma`-stable.** If the
   ranking is not, the deliverable has collapsed to PLACER's convention of
   fixing the dial and ranking only
   ([[what-an-aanca-can-learn-that-a-pairformer-cannot-and-the-reverse]]
   carries the dial measurement: diversity tuned over 12 noise values 0 to 5.0,
   mean pairwise side-chain variation 0.31 to 1.20 A).
2. **The teacher's sampler is not Langevin on any single energy.** Physicality
   steering adds a hand-built potential over roughly the final 20% of
   denoising, and the Twisted Diffusion Sampler applies transition-ratio
   weighting. It is load-bearing: the unphysical fraction falls from 70.0% to
   1.4% for DNA monomers and 61.3% to 4.0% for RNA. So the distilled energy
   belongs to the **network**, not to the pipeline that produced their
   published numbers, and the two will not agree.
3. **Extensivity, unchanged.** `E = sum_i e_i` with no `1/N`, so `E` is not
   comparable between structures of different length and anything comparing
   across structures compares `per_residue_energy` -- the same statement
   `localenergy.py` already makes about its own `E`, and the same one
   ProteinEBM's energy forces (a 700-residue complex scores ~20x a 35-residue
   binder; the LplA runs sit near 1.1e4 for ~340 residues,
   `pbeval/backends/protein_ebm.py`). The reference-state obligation in
   [[calling-it-a-statistical-potential-dissolves-the-enthalpy-error-and-imports-the-reference-state-obligation-which-is-also-the-baseline-it-must-beat]]
   is untouched by distillation.

## Two conditions, neither checked yet

*[Stale within the hour: both were checked on 17 Dec and both clear. See the
section below. Kept as written because the licence finding reversed an
assumption made here.]*

**Weights.** Every route needs BioEmu2's network in hand. BioEmu-1 is on PyPI;
v2's release state is unverified, and if the weights are not out, this plan has
no teacher and the DSM build stands unchanged.

**Licence.** ProteinEBM's GitHub carries no licence, so the code is formally
all-rights-reserved and nothing built on it may be published without writing to
the authors first -- which binds at publication, not at computation. BioEmu's
licence has not been read.

## BOTH CONDITIONS CLEAR, 17 Dec -- and the licence is better than the incumbent's

Checked at the primary sources the same day they were registered.

**Weights are released.** `microsoft/bioemu2` on GitHub and Hugging Face, one
commit, "Prepare BioEmu2 preview release", **2.05 GB** in a `checkpoints`
directory; the CLI names the checkpoint `bioemu2-preview` and the Python API
exposes `load_model()` plus, per `docs/functional-api.md`, "lower-level
workflows for explicit control of embeddings and samplers" -- which is the
access a distillation needs, since it has to reach `s_theta` rather than the
sampler wrapped around it. So the first refuter listed below did **not** fire.

**The licence is MIT**, stated in the repo's own README and on the Hugging Face
card. **This is a material improvement over the incumbent and it was not
anticipated when this node was written.** ProteinEBM's unlicensed GitHub blocks
publication of anything built on it until the authors are written to; BioEmu2
under MIT removes that constraint entirely. Distilling from BioEmu2 is
therefore cleaner to publish than distilling from, or re-implementing,
ProteinEBM -- which is a reason for this route beyond the technical ones above.

**Two operational constraints come with it, neither fatal.**

  * **Linux and an NVIDIA GPU only**, macOS and Windows unsupported, so every
    pass runs on Bunya and none locally. Compute capability 7.5+ for the `cuda`
    extra (T4, A100, RTX A6000, L40S, H100, B200); 7.0 (V100) needs the
    `cuda12` extra against the CUDA 12.6 wheel index. Tested by the authors on
    V100, T4, A100, RTX A6000 and B200.
  * **Context-parallel sampling requires at least four GPUs**, which the
    standing two-GPU cap rules out. So the teacher runs single-GPU or
    two-GPU and system size is bounded by one device's memory -- fine for an
    antibody Fv, and the reason not to scope this at whole complexes.

**`bioemu2-preview` is a preview checkpoint**, so it may be superseded; pin the
revision when anything is run against it, or the residual measurement will not
be reproducible.

## What would refute this claim

  * The student matches the teacher's score to within the teacher's own noise
    **everywhere**, leaving no locality residual. Then there is no measurement
    and the node has produced a re-implementation.
  * Rotamer populations from the distilled energy are not `sigma`-stable.
  * BioEmu2's own side chains fail a chi1-recovery and rotamer-outlier check
    badly enough that its score is not worth distilling in the side-chain
    channel -- which is the cheapest test in front of this and is not yet run.

## Supports

- [[the-local-energy-build-registered-before-it-runs]]

## Requires

- [[an-existing-energy-already-decomposes-per-residue-and-nobody-computed-it-so-the-first-move-is-an-inference-pass-not-a-build]]
