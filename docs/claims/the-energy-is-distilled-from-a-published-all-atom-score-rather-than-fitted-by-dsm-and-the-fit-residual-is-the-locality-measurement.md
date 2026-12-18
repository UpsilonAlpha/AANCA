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

*[Amended 18 Dec on the install findings: the representation and the `sigma`
handling below are superseded. See "Three amendments to the object". Kept as
written because the amendments are only legible against what they replace.]*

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

## INSTALLED 17 Dec, the score is reachable, and the object to fit is NOT the field called `score`

Installed on Bunya at `/scratch/user/uquadhik/bioemu2/` (repo, venv
`.venv_be2` on `python/3.12.3-gcccore-13.3.0`, weights under `hf_cache`).
`pip install ".[cuda]"` returned RC=0; `bioemu2-0.1.0rc0`, `torch-2.13.0`,
`cuequivariance-ops-cu13-0.11.1`. Checkpoint `checkpoint.ckpt` is
2,047,661,181 bytes at commit `dd4b0c1b69984b68edcb6200a544213be4d75242`, and
`SUPPORTED_CHECKPOINTS` accepts that one name only. `import bioemu2` works on a
CPU node, with four non-fatal messages from cuEquivariance falling back to
hard-coded RTX A6000 figures.

**The access the plan needed exists, one rung below the documented API.**
`docs/functional-api.md` bottoms out at `sample_with_embeddings`, which is a
whole reverse diffusion. The single network evaluation is
`InferenceModel.denoise(context, trunk_embeddings, coords, sigmas)` in
`src/bioemu2/model.py`, implemented by `BioMoaCModel.denoise` in
`src/bioemu2/biomoa/models/score_model.py`, with conditioning built once by
`compute_static_context`. Neither `InferenceModel`, `DenoiseOutput`,
`BioMoaCModel` nor `EDMSchedule` is in `__init__.__all__`, so this is stable in
shape but unadvertised: **pin the commit.**

**The one that would have broken the fit silently.** `DenoiseOutput.score` is
**not** the Stein score -- it is the raw unitless network output `r_update`,
taken before `c_out` scaling. The quantity to distil is Karras',

    s(x, sigma) = (denoised_coords - coords) / sigma**2

and since `denoised = c_skip*x + c_out*r_update`, fitting `r_update` instead
drops **two** things: the `c_out/sigma**2` scale, and an additive
`(c_skip - 1)*x / sigma**2` term that is linear in the coordinates, i.e. a
`sigma`-dependent harmonic restraint toward the origin. A student fitted to the
wrong field would train cleanly and be wrong in a way no loss curve shows.

**The noise regime is quantified now, and it makes the `sigma` control
load-bearing rather than precautionary.** `EDMSchedule` carries
`sigma_data = 16.0` A, `sigma_min = 0.0004`, `sigma_max = 160.0`, with
`edm_sample_schedule()` multiplying dimensionless sigmas by `sigma_data`, so
schedule sigmas are in angstroms. Side-chain rotamer detail lives at roughly
0.5 to 2 A, which is `sigma/sigma_data` of 0.03 to 0.12 -- deep in the
low-noise regime where score models are least accurate, and the regime the
registered populations-versus-`sigma` control exists to probe.

**THE FRAME PROBLEM IS HERE TOO, AND THIS IS ITS THIRD INSTANCE.**
`edm_sampler` in `src/bioemu2/denoising/edm.py` calls `augment_coordinates` --
a random rotation and translation -- at **every** step, then
`weighted_rigid_align`s noisy onto denoised before the Heun update. So the
network is not evaluated in a fixed frame, exactly as ProteinEBM centres and
randomly rotates and averages the energy over 16 augmentations, and exactly as
this project measured RFD4's latent moving 4.7197 under rigid rotation against
a dynamic range of 4.4134.

Two consequences, and the first is in this build's favour:

  * **The student fixes the teacher's defect rather than inheriting it.**
    `localenergy.py` builds `E` from squared interatomic distances, so it is
    invariant by construction. Distillation therefore *projects out* the
    teacher's pose dependence, which is a second thing the fit does for free
    alongside projecting out the non-conservative component.
  * **Registered control, and without it the headline measurement is
    unreadable.** Evaluate the teacher's score on the *same* structure under
    several random poses and take that spread as the **noise floor for the fit
    residual**. Pose noise and genuine non-locality both appear as residual; if
    the floor is not measured first, the teacher's frame dependence will be
    read as evidence that its score is non-local, which is the conclusion this
    node is designed to test. Measure the floor before the residual.

Also: `denoise` is called inside `torch.no_grad()` in `edm_sampler`, so the
wrapper has to be dropped to get gradients, and `edm_sampler` raises
`NotImplementedError` for `B > 1` while `denoise` itself documents batch
support.

**And the composition path back into their sampler already exists.**
`Potential` *is* publicly exported (`src/bioemu2/denoising/steering/potentials.py`),
`GuidedFKSampler` takes gradient steps on the denoised coordinates, and
`FKCSampler` with `weight_update="guidance"` differentiates a potential
**through the denoiser** -- `docs/steering.md` states it "requires a
differentiable potential and denoiser". So a distilled `E_phi` can be put back
in as a steering potential without writing the plumbing, and the backward pass
through the denoiser is implemented.

**Two operational facts to size anything by.** The AMD `gpu_rocm` nodes
(mi210, mi300x, mi355x) **cannot run BioEmu2 at all** -- the `cuda` extra is
CUDA-13 cuEquivariance and `pyproject.toml` ships no ROCm extra -- so this work
goes to `gpu_cuda`, `gpu_sxm` or `ext_intersect`, which are far scarcer than
the ROCm nodes most of this project's GPU work has used. And scratch stands at
**277 of 300 GB** after the install, leaving 23 GB: enough to run, not enough
for a careless second toolchain plus sampling output.

## GATES NARROWED, 18 Dec -- scoring and locality are the gates, sampling is downstream

Ulban's decision, taken on the `Potential` finding above. The node's two
ambitions are no longer equal.

  * **Gate 1, scoring.** Does `E_phi` rank structures it did not generate --
    decoys, designs, crystal against relaxed? This is the categorical thing a
    sampler cannot do, it is cheap, and the incumbents are sharp: PLACER on
    preorganisation, and `fa_dun` plus a per-residue clash count as the
    unconditional baseline
    ([[the-sidechain-incumbent-is-a-conditional-density-with-fifteen-years-of-data-and-the-only-clean-labels-are-decoupled-from-it]]).
  * **Gate 2, locality.** The per-residue fit residual, read against the pose
    noise floor and only after that floor is measured.
  * **Downstream, and explicitly not a gate: faster-than-MD Langevin
    sampling.** It stays the motivating application. What makes this a
    narrowing of the gates rather than a retreat from the ambition is
    `FKCSampler` with `weight_update="guidance"`, which already differentiates
    a potential through the denoiser -- so reaching the sampling claim later
    costs a wrapper around a published sampler, not a sampler.

**What the narrowing forecloses, stated so it is not forgotten.** With sampling
off the gate list, no result of this node demonstrates a barrier height or a
transition rate, and nothing produced here may be written up as evidence of
conformational selection over induced fit. The preorganisation claim available
at these two gates is a **ranking** claim, and it is the dial problem in
[[what-an-aanca-can-learn-that-a-pairformer-cannot-and-the-reverse]] that it
has to beat, not PLACER's AUROCs alone.

## Three amendments to the object, 18 Dec

Raised against the install findings. `## The object` above is stale on the
first two.

1. **The student reads side-chain atoms, not C-alpha.** BioEmu2's score is a
   vector per heavy atom (eq 3.1), so a C-alpha-only neighbourhood cannot
   receive the supervision the teacher emits -- and side chains are the entire
   reason for changing teacher. `k = 24` within 10 A is a *residue* graph while
   the fit target is a 3N atom field; the two have to be reconciled before any
   training runs, and the plain reading is that `e_i` must see residue `i`'s
   side-chain atoms. Nothing in `localenergy.py` forbids it, but nothing in it
   does it either.
2. **Distil a `sigma`-conditioned energy `E_phi(x, sigma)`, not a fit at one
   `sigma`.** `s_theta` is a family indexed by `sigma`, and the control this
   node already registered is a ranking-versus-`sigma` sweep. Fitting at a
   single `sigma` makes that control impossible without retraining once per
   noise level, which the two-GPU cap will not pay for. One network taking
   `sigma` as an input costs an embedding and turns the control into a sweep
   over an argument.
3. **The naming is settled: "PMF under Amber".** Ulban, 18 Dec. `p_eq` is
   defined as explicit-solvent Amber MD with solvent marginalised out, so the
   distilled scalar is a potential of mean force of that ensemble -- not a
   statistical potential over the PDB. The honest name also moves the
   comparator: the reference-state obligation in
   [[calling-it-a-statistical-potential-dissolves-the-enthalpy-error-and-imports-the-reference-state-obligation-which-is-also-the-baseline-it-must-beat]]
   is an obligation of *database* potentials, so "what reference state" is
   replaced by "how faithful to Amber", and DFIRE and DOPE stop being the right
   things to beat. Two parts of that obligation survive the rename: extensivity
   (point 3 of "Three things this is known in advance not to fix" is untouched,
   and anything comparing across lengths still compares `per_residue_energy`),
   and the fact that a PMF under Amber inherits Amber's error, which a database
   potential does not.

**Open, and not decided here.** Whether the confirmatory side-chain check
measures chi1 recovery -- Ulban's stated assumption, approved -- or rotamer
*populations* against Dunbrack. Recovery can be correct while populations are
wrong, and preorganisation is entirely a minor-population claim, so the
substitution was proposed and has not been answered. The refuter below is
written as chi1 recovery until it is.

## The ProteinEBM readout does not gate this node, 18 Dec

Ulban: *"proteinebm doesn't model sidechains so why is that useful?"* It is
not, for this node, and the `## Requires` edge was carried over from the plan
in which ProteinEBM was the teacher. Four reasons, and the first is his:

1. **ProteinEBM is backbone-only in implementation** -- `data_dimension = 3`,
   `diffuse_sidechain: False`, C-alpha only. The readout's own node describes
   what it measures as *"denoising difficulty, how hard this residue is to
   place"*, i.e. backbone conformational tolerance, and aims it at the old
   outcome 1. Nothing in it can see a chi1. This is the **second** time a
   backbone-only instrument has been pointed at a side-chain deliverable in
   this project; the first was corrected on 13 Nov in
   [[proteinebm-should-be-reused-here]], and the correction did not stick.
2. **It tests a premise this build does not rest on.** The readout probes
   whether decomposing a *globally trained* energy yields meaningful parts.
   `localenergy.py` does not decompose after training -- it imposes bounded
   support **before**, and the test suite asserts bit-equality of `e_i` after a
   50 A kick outside `N(i)`. The failure mode the readout exists to find is
   architecturally unavailable here, so a negative from it would not transfer.
3. **Gate 2 measures the locality question directly and better.** The fit
   residual is a measurement of whether a local student can match a global
   teacher. The readout is a correlation between a decomposed term and a
   tolerance label. The first dominates the second as an instrument.
4. **It is publication-blocked and this route is not.** ProteinEBM's GitHub
   carries no licence; BioEmu2 is MIT. Putting an unlicensed dependency in
   front of an MIT one reintroduces the exact constraint the teacher change
   removed.

**The edge is cut, and the node is not.** This claim now requires nothing, so
it carries no `## Requires` section. The readout node keeps its own place on
the map under its own supports edge and is not retracted or voided.

**What survives.** The readout is still a cheap result *on its own terms* --
`per_residue_energy` is computed on every forward pass and consumed by none of
eight shipped scripts, and the strand-swap failures in v2's Figs S2 and S3 are
author-diagnosed local failures of a global energy to test it against. That is
a separate small result about backbone tolerance, not a prerequisite here.

## OPEN CONFLICT: the student's capacity against the fixed widths, 18 Dec

Found while answering the question above, and **not resolved**. It is a
contradiction between two things this map already asserts.

    registered build   6,432 parameters, hidden_dim 16, message_dim 32,
                       "because Ulban fixed them" (1 Dec)
    this node          "every one of those is unchanged from the registered
                       build"
    amendment 1        the student must additionally read side-chain atoms

So as registered, a ~6.4K-parameter student is to fit BioEmu2's all-atom score
field over a larger input than it was sized for. That was never confronted, and
[[a-competitive-generator-is-out-of-reach-and-the-representability-characterisation-is-not]]
states the cost of touching it: a width rise *"is a different project, and
reviving it would void every ablation taken at these widths, because
ablatability at width 16 is the thing being bought."*

**Why this is fatal to gate 2 if left alone, which is the part that matters.**
A failed fit at 6.4K parameters is **uninterpretable**: "locality is
insufficient" and "capacity is insufficient" produce the same residual. Gate 2
reads the residual as a statement about locality, so the residual means nothing
unless capacity is not the binding constraint.

**Proposed resolution, registered as a proposal and awaiting Ulban.** Separate
the two objects. The *rule* keeps 16/32 and every ablation taken at those
widths stands, because the ablation programme is what those widths buy. The
*distilled student* is a different instrument with a free width, and gate 2
carries a mandatory **capacity control: fit at two or more widths and read the
residual only if it is width-stable.** A residual that falls with width was
capacity; a residual that does not was locality. Without this control gate 2
cannot be reported either way.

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
