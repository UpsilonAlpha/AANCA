# AANCA — handoff brief

AANCA = amino-acid neural cellular automaton. Read this file first. The dated
journal is `docs/JOURNAL.md`; the claims and their evidence are one note each in
`docs/claims/`, validated by `docs/argmap/argmap.py`.

---

## 0-backbone. 2026-11-30: the generation arm was a null arm, because nothing in its input differs between targets

Ulban: *"diffusion also morphs residues into a protein structure... AANCAs and
diffusion are fundamentally related in that way. All we need is the information
that needs to be provided to the AANCA via message passing or
morphogens/forcefields, and how information is structured."* That is the right
question, and reading the code answered it unexpectedly: **the information is
not thin, it is absent.**

### What reached the rule in job 33794584

`scripts/train_denoise.py` builds `h` at lines 340 and 463 from
`rule.initial_hidden(...)`, which returns **all ones** (`egnca.py:312`), and
never constructs an `edge_attr`. Per target, over 400 targets:

    node features      all ones -- identical for every residue of every protein
    edge features      NONE. phi_m sees one scalar per edge, the squared
                       distance. A peptide-bonded pair and a spatial pair at
                       the same distance are the SAME INPUT.
    per-target signal  chain length, and nothing else

Two proteins of the same length posed that rule the same problem. A shared rule
with one input and 400 required outputs can only reach the conditional mean.

### Which is exactly what the 20,000 updates produced

**5.1 of the 6.1 A fall is a one-parameter radial rescale** that
`denoise_floor.py` reaches with no weights at all; 1.1 A is the angular content
of the whole run; the held-out series is flat after update 250 (block means
8.961-9.231); P-SEA reads helix 0.0000 / strand 0.0000 / coil 1.0000. And the
bond failure -- every virtual bond outside 3.80 +/- 0.10 A, outlier fraction
1.0000 -- is not only a missing restraint: with no edge feature marking the
bond, *"i and i+1 sit at 3.8 A"* is **not representable** as a function of
anything the rule can see.

**So registered condition one of option 2 was met by a null arm.** It does not
show the rule would succeed with the information; it shows the refutation is of
that arm rather than of a local rule with an attractor
([[the-generation-arm-received-no-information-that-differs-between-targets]]).

### And the sentence that was blocking the fix is wrong

`a-local-rule-with-an-attractor...` said *"the obvious patch of supplying
identity as the extra address has been tried and hurt."* Both notes it cites are
about identity as a supervised **output**: a gradient ratio on a shared trunk
(2,350x), and arms at `identity_weight = 93.7` whose identity *loss term* breaks
bond geometry while `g6_noid` holds bond flat. **Residue identity as a node
feature has never been given to any arm in this project.** Corrected in both
notes.

### The two pieces of information, and why these two

Both are functions of the **primary sequence**, so neither is a native-structure
ceiling -- which is the test that disqualified 2.528 A:

  1. **Residue identity on nodes**, as a learned embedding into `h`'s init
     rather than the all-ones constant. This is what makes target A a different
     problem from target B, and it is RFD4's conditioning minus global
     attention.
  2. **Sequence separation on edges**, via the `edge_attr` the rule already
     accepts and no trainer populates: a bonded flag plus an encoding of
     |i-j|. `torch_graph.select_neighbours` already FORCES i,i+1 into the
     candidate set (`include_sequence_neighbours = True`, torch_graph.py:502),
     so the bonded pairs are present as edges -- the rule simply cannot tell
     them apart.

**Morphogens stay third and are not in this change.** The measurements say why:
the terminus field degenerates to 0.87-1.00 correlation with the spatial axis on
torsion-walk starts, and at lambda 0.30 the diffused field decays to a one-hop
indicator the message passing already supplies.

### Built the same day, and it is machinery rather than a result

`src/aanca/seqcond.py` holds `SeqCondEGNCARule`, a subclass of the published
`EGNCARule` with two switches, **both off by default** so nothing existing moves:

  * `residue_identity` -- `h` at step 0 is a learned `nn.Embedding` row for the
    amino-acid type. From `FeatureTopology.aa_onehot`, filled by
    `feature_topology` from `res.resname` in a loop that reads no coordinate.
    An embedding and not a one-hot because `hidden_dim` is 16. +336 parameters.
  * `sequence_edges` -- the `edge_attr` nothing populated now carries, per edge
    `(i, j)`: a bonded flag that means `|i - j| == 1` **and** peptide-linked per
    `sequence_links`, so a chain break is not a bond; `sign(i - j)`; and a
    six-way log2 one-hot of `|i - j|`. Built from `neighbours` inside `forward`,
    so the live rebuild rebuilds them. +256 parameters, 5,920 total.

Log2 buckets and not a raw `|i - j|`: it runs 1 to 127 at crop 128 and would be
a second unnormalised magnitude in `phi_m` beside the squared distance, which is
the mechanism `configs/egnca.toml`'s header blames for the port's divergence.

**The four pinned files are untouched**, and that was not optional:
`prior_fixed_point.py` and `denoise_floor.py` refuse a checkpoint missing any key
their named trainer's `build_schema()` defines, so a key added to the denoiser's
schema would break both probes against `runs/mvp/best.pt`. So
`scripts/train_seqcond.py` (`configs/seqcond.toml`, `[seqcond]`, regeneration) and
`scripts/train_seqdenoise.py` (`configs/seqdenoise.toml`, `[seqgen]`, generation)
import the two trainers by path and replace four and five module globals -- the
loop, the pool, the guards and every column are the originals'. Each config
carries a `[nullinput]` control with both switches off.

Smoke runs, 300 updates each on the laptop, which say only that the arms train:
regeneration `n` 15, `diverged` 0, zero non-finite losses or gradients, `start`
flat at 8.774, `rmsd_dmg` 8.635 -> 8.154; generation `n` 15, zero non-finite,
`start` 14.815, `rmsd` 8.458 -> 7.752. **Three hundred updates is not a result**
and the 20,000-update runs are not queued. The readout that will say whether the
input arrived is the virtual-bond outlier fraction, because 1.0000 is the number
this section says was unrepresentable; `tests/test_seqcond.py` pins the
representability itself -- a bonded and a spatial edge at the same squared
distance now give different `phi_m` output and under the old input give one
tensor.

---

## 0-refactor. 2026-11-30: the argmap now says the thesis is a local ENERGY, and reading the code moved three load-bearing facts

Ulban restated the thesis and the map was refactored to it. **No code changed
and no arm ran**; everything below came out of reading files, and all of it is
in `docs/claims/`.

### The thesis, in his words

SOTA cofolding diffusion models (RFD4-Proteina) build the whole protein at once
and are hard to interpret. Replace that global algorithm with a **local rule**
that yields the same global trajectory, and the model becomes interpretable.
Read the rule as a statistical potential, after ProteinEBM's move of treating a
learned generative solution as an energy -- which supplies a **local energy to
use as the loss**. The target is **several fixed targets that regrow, under one
rule**, because one physics folds every protein, as an MLIP fit to MD does.

**ProteinEBM is inspiration, not dependency** -- "we don't need to use it unless
the energy is helpful." The energy is ours, read off our own rule.

### Three facts found by reading, each one line of code

**1. The 2.528 A port never sees the sequence.** `initial_hidden` is all ones,
`grep edge_attr scripts/train_egnca.py` returns nothing, and `native_edges`
builds a kNN graph on the **native coordinates**. Its only protein-specific
input is the contact graph, which under-determines the chemistry and
over-determines the geometry -- the grounded graph is generically globally
rigid by construction. **So it is distance geometry, not folding, and it falls
under the thesis's own exclusion clause**: an arm that reads the contact graph
"can never report anything about interactions, because they were an input."
The project's best number is on an arm the thesis excludes.

**2. It is not the published setup either, in the opposite direction.**
`configs/egnca.toml` sets `structures = 400` and the trainer samples a different
protein every update, against Gala's `FixedTargetGAE` -- one rule per target. So
leg 2 was harder than published on one axis and easier than the thesis on
another, and the first bucket's conclusion about "departures from the published
method" is no longer licensed.

**3. The live objective is two distance weights and nothing else.**
`total = pairwise_weight * anchor + pairwise_window_weight * window`. No bond
term, no clash term -- `peptide_bond_restraint` exists but reaches the growth
objective only. Each residue gets `R - 1` constraints of which two are peptide
bonds, so the bond carries under 2 % of its gradient. **Bond outliers at 1.0000
is the predicted behaviour of this loss, not a failure of the rule** -- and the
port reaches 2.528 A on CA geometry with the same loss and no bond term, so a
bonded term "is a hack for AANCAs that aren't learning" and is not being added.

### One retraction and one demotion

**Retracted**: §0-nolabelfin read the clash rate as "the one axis the label
moved, and it moved it the wrong way." Clash is not held by the objective, so
that is drift in a free coordinate. The bond-outlier and CA-CA rows of Bucket 2
go the same way. The readout-0a zero, 0b absent, and 12 of 15 all stand.

**Demoted**: the emitted-chemical morphogen is no longer the candidate answer to
H-address. The address requirement is created by regressing coordinates onto one
native structure -- supplying a residue with a coordinate is the one thing
physics never does -- so the morphogen is a mechanism to try *after* the
supervision is fixed. It also carries two integration costs found by reading:
the terminus coordinate degenerates into `decay ** index` on an unfolded start
(control 0.87-1.00), and `field_gradient` needs an N-CA-C frame the CA-only rule
does not have.

### The new claim, and why it is not an arm

`the-address-requirement-is-made-by-the-coordinate-loss-and-a-local-energy-removes-it`,
filed `open`. The rule already emits a per-residue displacement, which is the
shape of a score; the denoise arm already corrupts at a known `sigma`; the only
thing in the way is the regression target. Replacing distance-to-native with a
local score makes the supervision transferable, makes the rule `grad E` so the
potential is the weights, and produces a distribution rather than a point --
which answers the standing objection that the current objective suppresses the
ensemble the Potts programme needs.

**It is not an arm, and it is not a second programme.** Ulban, on the spec:
*"it's not really an arm, it's the whole project innit?"* -- then, on a first
version of this section that sorted the record into two "families" under two
losses: *"why are there families now? this is one straightforward project -- a
local per-residue rule trained to cofold proteins."* Both right. **Two things
written here earlier today are withdrawn:**

  * **"Every comparator is off this arm's scale; it starts a new baseline."**
    No. RMSD against native is how cofolding is judged whatever the loss is, so
    16.28 / 10.05 / 8.10 stand. The energy is the *loss*; RMSD stays the
    *readout*, with spread and curl added beside it rather than replacing it.
  * **"Maintenance on family one."** No. Persistence, the second seed, the four
    blinded re-readouts and the `need` re-measure are outstanding work on this
    project. What is true is only that they defend quoted numbers rather than
    testing the thesis, so they rank below the build.

**The distinction that does work is admissibility, and it has nothing to do
with the loss.** A run is evidence for the thesis if the rule was not handed
the answer -- the thesis's own exclusion clause, which predates all of this and
is what disqualifies 2.528 A. Changing the loss neither rescues that number nor
unseats the others.

**So the loss change is the first implementation of what the project has always
claimed to be.** A local per-residue rule means a residue moves on its
neighbourhood and its own type. Regressing all its pairwise distances onto one
native was a proxy that works per target and transfers to nothing, and the
address requirement was the proxy's artefact. This is not a new direction; it is
the project stopping training on a proxy.

**The build**: residue identity in the node features, `native_edges = false`,
regeneration task kept, a local score target at a known sigma, plus the two
readouts the harness does not compute -- regrowth **spread** and the **curl** of
the displacement field. Curl is the gate: if the field is not a gradient the
rule is not an energy, whatever RMSD says.

Argmap: 106 nodes, **4 findings / 18 notes**, unchanged; no broken wikilinks, no
orphans.

---

## 0-nolabelfin. 2026-11-30: the fixed point is there WITHOUT the label, so the fold class did not buy it -- and the one axis the label moved, it moved the wrong way

**Job 33876874 finished clean**: `COMPLETED`, exit `0:0`, `01:57:33` on
**bun159** -- the same node as 33834699, within 25 s of its `01:57:08`. 20,000
of 20,000. `sigma` **8.8985** and `start_rmsd` **15.2051**, single-valued, so
**three** arms are now paired crop-for-crop and every number below is an exact
comparison rather than an approximate one.

### Both pre-registered predictions came back exactly as written

    READOUT 0a   mean 0.0000 A   min 0.0000   max 0.0000   over 12 pairs
                 alpha-vs-beta: nan over 0 pairs
    READOUT 0b   alpha nan (n 0)  beta nan (n 0)   ABSENT
    READOUT 5    unconditional -> irregular   8
    sampler      converged 0/8   steps median 200.0   last_move median 0.2488

An **exact** zero -- the first time 0a has been read against a known null, and
no leak in the dropout path. 0b does not exist rather than being flat.

### Bucket 1: 12 of 15, which IS the registered threshold and not past it

    nolabel   n 15  diverged 0  converged 12      last_move median 0.0954
    cond      n 15  diverged 0  converged 14      last_move median 0.0969
    MVP       n 15  diverged 0  converged  2      last_move median 0.5379

0.1 A/step, 500-step cap, unconditional row, `best.pt` at update **9750**
(12250 for `cond`). The three misses are 3V69 at 0.1420, 2PT6 at 0.1636 and
1A0U at 0.4234; the twelve settle between 249 and 500 steps. **The median
per-step displacement is within 1.5 % of `cond`'s and 5.6x below the MVP's.**

Registered as `>= 12` supports, `<= 4` refutes, 5-11 withheld. It read 12. **On
the threshold, and said so rather than rounded up.**

### So the fold class did not buy the fixed point, and it did not buy the loss either

    axis                 MVP       cond      nolabel    natural
    rmsd (10-block mean) 9.157     9.045     8.978      --
    margin over oracle   1.1       1.16      1.224      --
    fixed points         2/15      14/15     12/15      --
    CA-CA mean           11.565    10.799    10.286     3.8027
    bond outliers        1.0000    0.9951    1.0000     0.0087
    clash rate           0.0111    0.0183    0.0117     0.0001
    pairwise TM          --        0.4413    0.5101     --

`denoise_floor.py` reads start 15.300 / centroid 11.194 / `oracle_scale`
**10.202** for the third arm running -- correct, because it loads no weights and
`sigma` is identical, so one floor serves all three.

**The ~1 % improvement over the MVP is present in the CONTROL and is slightly
larger there**: `rmsd` 8.978 against `cond`'s 9.045, margin 1.224 A against
1.16 A, and six of ten blocks below the MVP's own block minimum of 8.961
against two of `cond`'s. The drift is the trainer, the 148 parameters or where
`best.pt` landed. **Not the class.**

### THE LABEL WAS MILDLY HARMFUL, which is stronger than inert

The clash rate is the one axis that moved when the label was added: the control
sits at **0.0117**, statistically on top of the MVP's 0.0111, and `cond` sits at
**0.0183** -- 57 % worse than the control. One seed, so that is a **direction
and not a size**, but it is the opposite of the direction a useful conditioning
signal would produce.

### What is still NOT separated, as registered before the run

`nolabel` against `runs/mvp` is still a different trainer, a different seed draw
and 148 extra parameters at once, so **the constant edge feature is not
separated from capacity or from the checkpoint's landing point.** That needs a
width sweep and no such arm is registered. The claim carried is the narrow one.

### The reader called the control's correct zero a BUG, which is the FOURTH time

`scripts/cond_readouts.py` printed `mean 0.0000` -- exactly what was
pre-registered -- then `INERT -- this is a BUG and no readout below may be
read` and exited 1, suppressing 0b, readout 5 and the sampler line for the one
arm whose purpose was to calibrate them against a null. The two-state
readout-0 wording again, after the trainer banner, the 26 Nov amendment and the
`helix a/b` reading.

Fixed by asking whether a class was ever requested, **from `conditioned_class`
in the npz being read rather than from a config**, because a signal derived
from the same bytes as the measurement cannot disagree with it. 0b gained its
third reading at the same time: `ABSENT`, not flat. Two tests, same
coordinates, opposite verdicts -- all-unconditional exits 0 and reaches the
readouts below, four-classes-requested still exits 1 at `INERT`.

### The claim node is filed `open`, and that is a disagreement worth seeing

`docs/argmap/argmap.py` refuses a `supported` claim whose every observation is
`evidence: ours`. The only observation here is our own measurement, and there
is no experimental or literature observation about our own edge feature, so by
that rule this claim can never be `supported`. **Moving a check's baseline
while writing up the result it would excuse is not a call to make**, so the
baseline stays at 4 findings and the tension is recorded on the node. The
numbers are not in doubt; only which statuses the rule permits for a claim
about our own code.

---

## 0-defects. 2026-11-30: two deferred defects, and reading the code moved both of them -- one is smaller than recorded and the other is behind the digest pin

Both had been deferred twice on the strength of a note rather than the file.
**Reading the file changed what each one is**, which is recorded here because
the notes that sent me looking were mine and were wrong in load-bearing ways.

### The exit-code contract: ONE trainer breaks it, not two, and it is a pinned one

`scripts/bunya_train.slurm` resubmits a segment **if and only if the trainer
exits 64**. 0 means finished. So a trainer that stops on its time budget and
returns 0 ends its own chain silently, truncated, with the `.out` reading
`train exit : 0`.

    train_conditioned.py   64 on time, 0 on stop file     correct
    train_denoise.py       64 on time, 0 on stop file     correct
    train.py               64 on either                   correct, see below
    train_growth.py        64 on either                   correct, see below
    train_hole.py          64 on either                   correct, see below
    train_egnca.py         0 on BOTH                      BROKEN

**`train_growth.py` was recorded as broken and is not.** It returns
`ckpt.UNFINISHED`, which is 64. So did `train_denoise.py`, also recorded as
needing a fix. The defect is `train_egnca.py` alone.

**And `64` on the stop file is not a second defect**, which was my next guess
and also wrong. `scripts/bunya_train.slurm:202` re-checks `runs/$TAG/STOP`
*after* seeing 64 and declines to resubmit when it exists. Two designs, both
sound: the denoiser decides in Python, the growth chain decides in the shell.
The shell path has been bitten once and repaired -- `--section=g15_both` left
`TAG` at its fallback, the stop file was sought in the wrong directory, and a
deliberately stopped run was resubmitted -- and it now reads both `--tag` and
`--section` in both spellings and refuses to resubmit with no tag at all,
failing **closed**.

### Why `train_egnca.py` is NOT being fixed, and what replaces the fix

`tests/test_conditioned.py::test_the_four_protected_files_are_unchanged` pins
SHA-256 digests over newline-normalised text for exactly four files:
`scripts/train_denoise.py`, `scripts/train_egnca.py`, `src/aanca/egnca.py`,
`configs/egnca.toml`. They are **quoted results**, and the digest is what makes
"the port's numbers came from this file" checkable rather than asserted.

Editing it would trade that for a defect **that cannot fire on how this project
submits**. `scripts/bunya_submit.sh` defaults to `AANCA_WALL=24:00:00` and every
arm has finished inside one segment with hours spare -- the fold-class arm took
`01:57:08` of its 24 h. A segment that never runs out of time never reaches the
broken return.

So the fix is an operational rule, registered at
`docs/claims/the-chain-resubmits-only-on-64-and-one-trainer-returns-0-but-it-is-the-pinned-one.md`:

**A port arm (`AANCA_ENTRY=scripts/train_egnca.py`) must be submitted with a
wall time covering the whole run in ONE segment, because its chain will not
resubmit.** That bears on exactly one piece of pending work -- a second seed for
the port, which no arm in this project has yet had.

The alternative was to move the decision into `scripts/bunya_train.slurm`, which
is **not** pinned, comparing the last `update` in `history.json` against the
configured `updates`. Rejected and recorded so it is not relitigated: the shell
would have to parse a config section to learn `updates`, and a chain that
second-guesses the exit code destroys the thing that makes 64 mean anything.

### The bare `NaN`: real, and it fires on exactly the arms that matter

`json.dumps` emits a bare `NaN` token for a non-finite float. That is not valid
JSON, so a strict reader refuses the **whole file**. Only
`scripts/train_conditioned.py` gets it right, via a recursive `json_safe` that
writes `null` -- the honest encoding of a quantity that does not exist, and one
that round-trips.

Over the 30 local `runs/*/history.json`, **one** carries bare `NaN`:
`runs/mvp/history.json`, 2 tokens, both `rmsd_fit_context`. That key is `nan`
precisely when `context_fraction = 0.0` -- **option 2's setting and the
conditioned arm's** -- so the defect is rare in the file count and lands on the
arms the project is actually arguing about. That is the case for fixing it
structurally instead of leaving it to whether a metric happens to be finite.

Affected writers: `train.py:672` and `train_growth.py:1654`, both fixable, plus
`train_denoise.py:1264` and `train_egnca.py:755`, both **behind the pin and left
alone**. Existing files under `runs/` are **not** rewritten: readers cope --
`scripts/cond_readouts.py` repairs bare `NaN` and counts the repair as a
reportable regression -- and silently editing a recorded run is worse than the
defect it hides.

### The fix: one shared encoder, and a test that evaluates the trainers' own write

`json_safe` moved out of `scripts/train_conditioned.py` into a new stdlib-only
`src/aanca/history.py`. Not into `checkpoint.py`, which was the near miss and is
rejected for a reason worth keeping: `history.json` is **not** a checkpoint --
rewritten whole, never restored, no part of resume -- and `checkpoint.py`
imports torch, which would put a stdlib JSON concern behind a torch import
against the data layer's documented torch-free intent.

`train.py`, `train_growth.py` and `train_conditioned.py` all route through it;
`train_conditioned.json_safe` stays resolvable as a re-export, because
`tests/test_conditioned.py` calls it by that name.

**`tests/test_history.py` is the part that would catch a regression.** Checking
the helper is cheap and checks nothing: the bug was always a trainer that could
have called it and did not. So the test lifts each trainer's history-write
expression out of its source with `ast` -- the single `write_text` whose
argument subtree contains a `dumps` -- and **evaluates that expression** against
a row carrying `nan`, `+inf`, `-inf`, a nested count and a `nan` inside a
per-sample list. It then asserts no `NaN`/`Infinity` token survives, plain
`json.loads` parses it, nothing non-finite is left, and **`87.4` beside them is
still there** -- so blanket erasure fails the test as surely as no fix at all.
A trainer that imports the helper and forgets to call it fails. The two pinned
trainers are excluded by name, with the reason in the file.

### A THIRD defect, found in passing, and it was in TWO trainers rather than one

`train_growth.py` wraps its history write in `try/except OSError` and prints a
warning, on the stated grounds that *a failed write must not kill a run that is
otherwise fine*. **`train.py` had no such guard at any of `write_history()`'s
six call sites -- and neither did `train_conditioned.py`**, which is the
trainer actually in use. Reported first as `train.py` alone; the second was
found when the fix was being written.

Ulban said to guard it, so both are guarded, and the asymmetry is why: the
fold-class arm wrote **80** history files over `01:57:08`, and an `OSError` on
the last of them would have discarded all 20,000 updates for a curve that is
also in the `.out`. Not hypothetical on Bunya -- the user scratch quota is the
reason samples go to one compact `.npz`, ~313k inodes free when measured. The
cost of a failed write is a lost curve; the cost of raising is the run.

`tests/test_history.py` pins it for all three editable trainers, and **the
test's limit is stated in the test**: all three writes sit in closures or deep
inside `main`, so it checks that the call is lexically inside a `try` handling
`OSError`, not that the handler ran. It was verified to FAIL on the unguarded
version -- `scripts/train.py has 0 try blocks around its history write` -- for
`train` alone, because a test that cannot fail is worth nothing. The regression
it exists for is someone unwrapping the `try` while tidying, which is how both
of these came to be unguarded.

---

## 0-nolabel. 2026-11-27: the control that attributes the new fixed point is running as job 33876874, and it already shows readout 0b has a THIRD state

**Ulban chose the `nolabel` control over going straight to the emitted-chemical
morphogen**, so the unattributed 5.5x damping from section 0-condfin gets a
cause before anything is built on it. Pre-registered BEFORE submission at
`docs/claims/the-constant-edge-feature-and-not-the-fold-class-is-what-gave-the-map-a-fixed-point.md`.

### What is running, and it is one key

    AANCA_ENTRY=scripts/train_conditioned.py       bash scripts/bunya_submit.sh gpu configs/conditioned.toml --section nolabel

**No code was written for this arm.** `configs/conditioned.toml` already
carried `[nolabel]` with `label_dropout = 1.0` and the reason it exists, written
before `[cond]` ran; `tag = section`, so it lands in `runs/nolabel`. Job
**33876874**, `RUNNING` on **bun159** -- the SAME node as 33834699 -- submitted
10:38 AEST at 0.36 s/update, so 20,000 updates is roughly 12:45 AEST. Resources
are byte-identical to the measured arm's (`gpu_rocm`, `gpu` QOS,
`gpu:mi355x:1`, 8 cpus, 48G, `--constraint=epyc5`). One of my two GPU QOS slots;
Ulban's own `bar00/01/11/15` are on `normal` and are untouched.

### What it can and cannot attribute, written before the number arrives

    cond vs nolabel      ONE key. Isolates the CLASS.
    nolabel vs runs/mvp  A different trainer, a different seed draw and 148
                         parameters. Does NOT isolate the edge feature.

The second line is the arm's honest ceiling. A `nolabel` fixed point attributes
the damping **away from the fold class**, and it does **not** choose between the
constant edge feature, 2.8 % more capacity, and where `best.pt` lands.
Separating those needs a width sweep and **no such arm is registered**.

Registered thresholds, with a deliberate gap: **>= 12 of 15 converged supports**
the attribution, **<= 4 refutes** it, and **5 to 11 is withheld rather than
split**, because 15 crops at one seed cannot resolve a partial effect.

### The first evaluation: three arms are now paired crop-for-crop

    update  250  n 15  diverged 0  total  82.130  window  82.130
                 sigma  8.899  rmsd   9.133  (start  15.205)  move 10.594
                 steps 200.0  conv 0/8  rg  9.93
                 helix a/b nan/nan (gap +nan, n 0/0)
                 skip 4/250 (no_crop 4)  dropped 246/250  0.36s/update

**`sigma` 8.899 and `start` 15.205 AGAIN**, to the digit, so `nolabel`, `cond`
and the refuted MVP are all drawing the same crops at the same noise levels and
every `window`/`rmsd` comparison between the three is exact. 5,476 parameters,
so the control carries all 148. Class counts identical to `cond`'s
(147/40/139/55 over 381 of 400), which is the same pool confirming itself.

`dropped 246/250` is **100 % of the passes that ran** -- the other 4 are the
`no_crop` skips, which never reach the rule. The label is off, as configured.

**`total` 82.130 against `cond`'s 93.985 at the same update is ONE evaluation and
is not a result.** The MVP's block-mean band is 79.9-98.5 and both sit inside it.

### READOUT 0b HAS A THIRD STATE, and the control is what exposed it

`helix a/b` reads **`nan/nan`, `n 0/0`** -- not `0.0000/0.0000`. `sample_batch`
computes `row = effective_label(label, args.label_dropout, None)`, so at dropout
1.0 **every draw collapses onto the unconditional row** and `samples.npz`
records `conditioned_class = "unconditional"` for all eight. There is no sample
conditioned on `mainly-alpha` for the contrast to be taken over.

So 0b is now known to have three readings, and only the first is a bug:

    LIVE     a real gap            the label changes the structure
    FLAT     0.0000, n 2/2         received and inert   <- [cond], 26 Nov
    ABSENT   nan, n 0/0           no class was ever asked for  <- [nolabel]

**The original readout-0 wording would have called all three the same failure**,
which is the amendment of 26 Nov arriving a second time from the other
direction. Recorded as a refinement of the pre-registration, not as a result.

The consequence for readout 0a is that the prediction still holds as written,
and more cleanly: the four samples in a position are the same forward
computation, so `scripts/cond_readouts.py` must print **mean exactly 0.0000 over
12 pairs** with the alpha-vs-beta subset `nan` over **0** pairs. The reader
survives that without a refusal -- its `mean` returns `nan` on an empty list --
which was checked before the arm was trusted to be readable. **A non-zero 0a
here is a leak in the dropout path and voids the arm.**

---

## 0-condfin. 2026-11-26: the fold-class label reaches the coordinates and buys no ADDRESS, so option 2 failed on address and not on ambiguity -- and the unconditional map acquired a fixed point without becoming a protein

**Job 33834699 finished clean**: `COMPLETED`, exit `0:0`, `01:57:08` on bun159,
last update **20000 of 20000**, `train exit : 0`. Not a `--max-seconds`
truncation. 490 of 20,000 updates (2.45 %) contributed no gradient, all
`no_crop`. **Zero bare `NaN` in `runs/cond/history.json`** -- this trainer emits
`null` as designed, so the MVP's parse defect did not recur.

`sigma` **8.8985** and `start_rmsd` **15.2051**, each single-valued over all 80
rows and identical to the refuted MVP's. **The two arms are paired crop-for-crop
and the comparison below is exact rather than approximate.**

### The readouts, in the order the node binds

**READOUT 0a, the instrument check -- THE LABEL IS LIVE.** Paired per-residue
displacement between samples differing in nothing but the label, same crop and
same noise seed: **mean 1.7988 A** over 12 pairs (min 0.5841, max 3.6609), and
**2.8516 A** on the `mainly-alpha`-against-`mainly-beta` pairs specifically.
The CPU smoke run read 1.83 A, so the GPU run reproduces it. **This is not a
bug and every readout below is a measurement.**

**READOUT 0b, the helix gap -- FLAT, and flat is a RESULT here.** alpha 0.0000
(n 2), beta 0.0000 (n 2), gap `+0.000`. Pooled helix + strand is exactly 0 over
all 8 samples, so 0b has **no dynamic range**: there is no secondary structure
for a label to shift. This is the third state the original readout 0 did not
enumerate, and it is why the amendment was necessary -- under the original
wording this run would have been declared an instrument failure and discarded.
**A live 0a with a flat 0b is H-address's prediction stated precisely.**

**READOUT 5, the confusion table -- NO DISCRIMINATION, AT ANY POINT IN THE RUN.**

    alpha/beta -> irregular 2   irregular -> irregular 2
    mainly-alpha -> irregular 2   mainly-beta -> irregular 2

Identical at **every one of the 80 evaluations**, from update 250 to 20000. The
rule produces `irregular` whatever it is asked for.

### The loss, against the MVP's own measured bands

    rmsd  by 2000   9.221 9.107 8.956 9.323 9.006 8.898 9.018 9.167 8.938 8.820
    MVP             9.159 9.212 9.227 9.135 9.231 9.162 9.101 9.163 8.961 9.221

    total by 2000  86.08 81.36 80.83 92.30 81.23 80.54 89.26 86.38 83.17 84.24
    MVP            the measured spread 79.9 -> 98.5

**The objective is inside the MVP's spread on every block**, which is the
registered refutation condition and it FIRES.

**The one number that moved, reported rather than buried.** Mean `rmsd` over the
run is **9.045** against the MVP's **9.157**, and the final two blocks (8.938,
8.820) sit below the MVP's own minimum of 8.961. That is a **0.11 A, ~1.2 %**
shift on a 15.2 A start, in the same direction the label would predict if it
helped at all. It is reported because it is real, and it is not a result for
four reasons: `window`, the quantity actually optimised, is squarely inside the
MVP's band; 148 parameters on top of 5,328 is 2.8 % more capacity, which alone
buys a fraction of a percent; no arm in this project has been run at a second
seed, so a 1 % block-mean difference has no error bar; and **nothing downstream
of it changed at all** -- not one sample acquired a single residue of secondary
structure, and the confusion table is a constant.

### Bucket 2, the geometry, against the natural reference

    axis                  natural    MVP      fold-class
    CA-CA mean (A)         3.8027   11.565      10.799
    outlier fraction       0.0087    1.0000      0.9951
    clash rate             0.0001    0.0111      0.0183

**All three axes still FAIL.** CA-CA came in by 0.77 A, the outlier fraction is
unchanged at essentially 1.0, and **the clash rate got 65 % worse**. All 8
samples: helix 0.0000, strand 0.0000, coil 1.0000, class `irregular`. Mean
pairwise TM 0.4413, so the samples are not collapsed -- they are 8 different
non-proteins. Sampler: **converged 0 of 8** at the trainer's stricter 0.01 A /
200 steps, `last_move` median 0.0608.

### The probes refused the checkpoint first, which is this project's own refusal working in reverse

`scripts/prior_fixed_point.py` and `scripts/denoise_floor.py` both **REFUSED**
`runs/cond/best.pt` on the first attempt:

    REFUSED: this checkpoint records settings scripts/train_egnca.py's schema
    does not define: label_dim, label_dropout.

**That is
`docs/claims/a-probe-pointed-at-best-pt-silently-used-its-own-defaults.md`'s
refusal firing correctly, in the direction this arm's design did not
anticipate.** The arm was built as a separate trainer precisely so a new schema
key could not make the MVP's checkpoint unreadable -- and the key made the *new*
checkpoint unreadable instead, because both probes hardcoded `train_denoise`'s
schema.

Fixed by making the trainer a **declared choice** rather than a guess:
`--trainer train_denoise|train_conditioned`, defaulting to the denoiser, with
the wrong declaration still refusing in both directions (an MVP checkpoint
declared conditioned refuses on *missing* keys). Nothing is sniffed from the
checkpoint, because sniffing is what the refusal exists to prevent.

**The quoted message also named the wrong file** -- `train_denoise`'s schema was
the one passed, not `train_egnca`'s -- so `settings_from_checkpoint` now takes
its schema's name from the caller. A refusal whose only job is to say which two
things disagree must not misname one of them.

### THE RESULT I DID NOT REGISTER, AND IT IS THE LARGEST NUMBER ON THE PAGE: THE UNCONDITIONAL MAP NOW HAS A FIXED POINT

At the registered numbers -- 0.1 A/step, 500-step cap -- on `runs/cond/best.pt`
(update 12250, 5,476 params), rolled out on the **unconditional row**, which is
the registered comparison against the MVP:

    cond   n 15   diverged 0   converged 14      last_move median 0.0969
    MVP    n 15   diverged 0   converged  2      last_move median 0.5379

**14 of 15 against 2 of 15, and the median per-step displacement fell 5.5x.**
Twelve of the fourteen settle between 214 and 489 steps; the one failure (2BM2)
hits the cap at 0.1531. The registered condition was "fixed points below 3 of
15" and it is not close to firing. **Reported first and not buried: this is the
one thing in the arm that moved a lot.**

**Per class, it settles slightly MORE reliably, and the class identity does not
matter.** The same probe under a declared label, same checkpoint, same crops:

    label row        converged   last_move median
    unconditional       14/15          0.0969
    mainly-alpha        15/15          0.0930
    mainly-beta         15/15          0.0958

**Both classes 15 of 15, and the gap between them is smaller than the per-crop
spread.** So the damping comes from *having* a non-zero edge feature at all, not
from which row it is -- which is the same conclusion the unconditional rollout
forces, reached from the other side. It is a convergence effect of the
mechanism, not an effect of the fold class.

**And it is NOT the fold class, by construction.** That rollout used the
unconditional row -- row 4, the one label dropout trains, carrying no class
information at all. So whatever damped the map, the class embedding was not in
play while it happened. What remains: a *constant* learned edge feature now
enters `phi_m` alongside `||x_i - x_j||^2` at every edge at every step, which
can act as a uniform bias on the coordinate update and shrink the step; 148
extra parameters, 2.8 % more capacity; and `best.pt` landing at update 12250
rather than wherever the MVP's did. **No measurement here separates those
three**, and the `nolabel` control section in `configs/conditioned.toml`
(`label_dropout = 1.0`) is the arm that would.

### WHY THAT STRENGTHENS THE REFUTATION OF OPTION 2 INSTEAD OF SOFTENING IT

Option 2's claim was that *a local rule with an attractor is a diffusion model
without a schedule*. The attractor was bucket 1 and the MVP failed it. **It is
now exhibited -- and the fixed point is still an all-coil, 0.995-outlier,
`irregular` non-protein whose clash rate is 65 % WORSE than the MVP's.**

So the two halves of that claim are now separated by measurement rather than by
argument: **a fixed point of the unconditional map exists, and arriving at it is
not generation.** This is the third time this project has caught the same
conflation -- first the port's *conditional* attractor read as the
unconditional one, then the trainer's stricter 0.01/200 sampling read as the
registered 0.1/500, and now convergence read as a result. Converging is a
property of the map. Being a protein is a property of where it converges to.

### The oracle margin: the OTHER registered condition that did not fire

`denoise_floor.py` on the conditioned checkpoint reads, over the same 14 crops:

    start 15.300 A    centroid 11.194 A    oracle_scale 10.202 A

**Identical to the MVP's, to every digit** -- which is correct and is the point:
the floor loads no weights at all, and `sigma` is the same 8.8985, so both arms
are measured against one floor. The margin is therefore a direct comparison:

    MVP   oracle 10.202 - rmsd ~9.1   = 1.1 A
    cond  oracle 10.202 - rmsd 9.045  = 1.16 A   (1.38 A at its best block)

The registered condition was "the margin over `oracle_scale` not improving on
the MVP's 1.1 A". **It improved, by 0.06 A on the run mean.** That is the same
~1 % drift as the `rmsd` blocks, seen a second way, and it does not fire.

### SO ONLY ONE OF FOUR REGISTERED CONDITIONS FIRED, AND I AM NOT GOING TO PRETEND OTHERWISE

    0a inert (a bug, not a result)                      did not apply -- 0a is LIVE
    `window` inside the MVP's block-mean spread         FIRED, all ten blocks
    margin over oracle_scale not improving on 1.1 A     DID NOT FIRE (1.16 A)
    fixed points < 3/15 AND bond outliers > 0.5         DID NOT FIRE (14/15)

I pre-registered four conditions and wrote them as alternatives, so one firing
is formally enough. But three of four not firing is not what I expected to be
writing, and the honest statement is narrower than "the label changed nothing":

**The label changed nothing about ADDRESS, which is what it was built to test.**
0b is flat with no dynamic range, readout 5 is a constant at all 80 evaluations,
bucket 2 fails all three axes and the clash rate got worse. Narrowing the target
from "any protein" to "any mainly-alpha protein" was received -- 1.8 A of
coordinate displacement proves receipt -- and bought no secondary structure, no
class discrimination and no geometry. **That is H-address.**

**The arm also changed two things it was not built to test**, both traceable to
the constant edge feature rather than to the class: the map acquired a fixed
point, and the loss drifted ~1 % in two independent readings. Neither is
evidence about ambiguity-versus-address, and the second has no error bar,
because no arm in this project has been run at a second seed.

### THE VERDICT: H-address, and it is the pre-registered expectation

**The label arrives, moves the coordinates by 1.8 A, and buys nothing about
address.** The registered condition "the `window` pair loss inside the MVP's own
block-mean spread" fired on all ten blocks. Readout 5 is a constant. Bucket 2
fails on all three axes and one of them got worse. **It is not a clean sweep:
two of the four registered conditions did not fire, and the section above says
so and says why neither bears on address.**

**So option 2 did not fail because the target was ambiguous. It failed because a
residue has no address.** Narrowing the target from "any protein" to "any
mainly-alpha protein" was received and was useless, which is what it should be
if the binding constraint is that a residue knows only its sequence index --
a 1-D address for a 3-D target. The arm was registered as a diagnostic and not a
rescue, and it diagnosed.

### What this does NOT say

It does not say conditioning is useless for this rule class -- Proteina's CATH
conditioning works on a model with >400M parameters and a flow-matching
objective. It says that **at 5,476 parameters, with no timestep and no schedule,
a global scalar is not the missing information.** And it does not say the fold
class is the wrong conditioning signal; it says the deficit it was tested
against is not the one the rule has.

### The recorded successor, PROPOSED and not started

`docs/claims/the-emitted-chemical-diffuses-over-the-perception-graph.md`: an
emergent spatial morphogen, already built in `src/aanca/morphogen.py`, with
`morphogen = false` in **every arm ever run**. The rule chooses what to secrete,
it spreads over the edges the rule already computes, and neighbours read it --
so unlike a fold class it is a function of the structure as it currently is and
**can carry address information where a global scalar provably cannot**. It is
ahead of the frame head because it is already written and because it attacks
the deficit this arm just isolated.

---

## 0-cond. 2026-11-26: the fold-class arm is running as job 33834699, and its first evaluation vindicates the amendment

**Ulban chose the fold-class label over the `context_fraction` sweep and over a
frame head.** Pre-registered BEFORE the code existed at
`docs/claims/a-global-fold-class-label-tells-us-whether-option-2-failed-on-ambiguity-or-on-address.md`,
amended once before the run and never after it.

### Why the sweep was dropped, recorded so it is not relitigated

  * **It is confounded.** The port differs from the MVP on TWO axes -- the
    frozen native context and the native contact graph -- and the sweep varies
    only the first with `native_edges = false` throughout. `ctx75` is therefore
    not three-quarters of the way to the port, cannot reach 2.53 A by
    construction, and so cannot localise anything along the line it was
    registered to localise.
  * **It re-measures a result already held.** Rigidity explains why high context
    works; at `ctx75` with runs of 12 every noised residue sits a few positions
    from a pinned anchor.
  * **It does not touch the diagnosed failure.** Section 0-fin: the rule misses
    every pair distance by ~9 A at every separation.

### What is running

`scripts/train_conditioned.py`, `configs/conditioned.toml` [`cond`],
`src/aanca/conditioned.py`, `tests/test_conditioned.py` -- four NEW files;
`train_denoise.py`, `train_egnca.py`, `src/aanca/egnca.py` and
`configs/egnca.toml` are bit-for-bit unchanged and a test pins a digest of each,
so `runs/mvp/best.pt` stays readable by both existing probes. **A new trainer
rather than a key on `train_denoise.py` precisely because a new schema key would
make the refuted MVP's checkpoint unreadable** -- `settings_from_checkpoint`
refuses a checkpoint missing a key the schema defines, which is the behaviour we
want and the reason the arm is separate.

**The label enters through the PAPER'S OWN `e_ij` slot.** `EGNCARule` already
accepts an `edge_dim`-wide edge feature and concatenates it into `phi_m`'s input
beside `||x_i - x_j||^2`, `h_i` and `h_j`; the subclass sets
`edge_dim = label_dim` and fills it with a 4-wide embedding of the class,
broadcast to every residue, at every step. So `egnca_step`, `egnca_rollout` and
`denoise_objective` are called **unchanged**, and the mechanism is the published
one rather than a new branch. **5,476 parameters = 5,328 + 148** (4x32 for the
widened input, 5x4 for four classes plus a learned unconditional row).
Equivariance is re-asserted per class with the LIVE k-NN in float64, with a
"nothing moved" guard so it cannot pass trivially.

### Job 33834699, bun159, started 16:56 AEST, first evaluation

    class counts over 381 of 400: mainly-alpha 147  alpha/beta 139
                                  irregular 55  mainly-beta 40   [19 uncroppable]

    update 250  n 15  diverged 0  total 93.985  anchor 0.000  window 93.985
                sigma 8.899  rmsd 9.340  (start 15.205)  conv 0/8  rg 11.16
                helix a/b 0.000/0.000 (gap +0.000)  0.32 s/update

**`sigma` 8.899 and `start` 15.205 are IDENTICAL to the MVP's**, so this arm and
the refuted one are paired crop-for-crop and the `window`/`rmsd` comparison is
exact rather than approximate. `rmsd` 9.340 and `total` 93.985 sit inside the
MVP's own block-mean band (8.96-9.25 and 79.9-98.5) at update 250, which is what
the MVP also read at 250. 0.32 s/update, so 20,000 is ~1 h 50 m.

### The amendment, and this first evaluation is why it was needed

**Readout 0 as first registered could not function, and it would have disabled
the arm by this project's own rule.** It was the P-SEA helix gap between
`mainly-alpha` and `mainly-beta` samples, with "flat means the label is inert, a
bug, and nothing else may be read". But there is a third state: **the output has
no secondary structure at all**, so the gap is `0.000 - 0.000` whether the label
is live or dead -- and that is the EXPECTED state, since the MVP produced helix
0.0000 / strand 0.0000 / coil 1.0000. It is also the observed state here:
`gap +0.000` with every one of the 8 samples produced as `irregular`.

**The label is demonstrably live.** On the CPU smoke run the paired
`mainly-alpha` and `mainly-beta` samples -- same crop, same noise seed --
differed by **1.83 A mean per residue**, and a unit test proves all four classes
plus the unconditional row give different coordinates on identical input.

So readout 0 is now two things: **0a**, the paired coordinate displacement, which
is the instrument check and cannot be vacuous; and **0b**, the helix gap, which
is a *result* readable only once the samples carry any secondary structure. **A
live 0a with a flat 0b is H-address's prediction stated precisely** -- the
conditioning is received, it moves the coordinates, and it buys nothing. The
original form would have discarded that outcome as an instrument failure. **No
refutation threshold moved**; only which observation counts as "instrument
broken", and it moved before the Bunya run on the strength of a CPU smoke run
that measured no result.

### Two registered expectations already wrong, recorded rather than dropped

  * **`irregular` is not rare on crops.** The node registered the worry that it
    would be too thin to train, from 1 of 60 whole chains. On 128-residue crops
    it is **55 of 381 (14.4 %)** here and 55 of 394 on the laptop. A crop can sit
    in a loop-rich region of a well-folded protein, so this is a property of
    cropping. No class is too thin.
  * **The class counts differ between pools**, 147/139/55/40 on Bunya against
    129/156/55/54 on the laptop, which is the standing pool rule showing up in a
    new quantity: the same index names a different protein, so no count from one
    pool may be read against the other.

### One known discrepancy, left alone on purpose

**The trainer's startup banner in this job's log states readout 0 in its
PRE-amendment form** -- "if that gap is flat the conditioning is inert ... and
NO other number may be read". The node is authoritative and the banner is stale.
It is not being edited while the job runs: the chain resubmits the script from
disk on exit 64, and a run whose code changed mid-chain is exactly what this
project refuses, cosmetic or not. **Correct the banner after the run finishes.**

---

## 0-fin. 2026-11-26: the MVP finished all 20,000 updates and option 2 IS REFUTED

**Job 33794584, `COMPLETED`, exit `0:0`, elapsed 01:55:11, `train exit 0`, last
`update` 20000.** So it is a finish and not a walltime truncation, which matters
because `train_denoise.py` returns 64 on `--max-seconds` and would have been
distinguishable either way. The last 60 % of the budget confirmed the first 40 %.

### The instrument checks, first, because nothing else counts without them

`sigma` is **8.89854161041603** and `start_rmsd` is **15.205079412644467** --
ONE distinct value each across all 80 evaluations, so the per-index seeded eval
corruption is exactly reproducible and every row is comparable with every other.
`anchor` is 0.000 on every line (`context_fraction = 0` holds nothing, so
`window` is the entire loss). `n` 15, `diverged` 0, `nonfinite_loss` 0,
`nonfinite_gradient` 0 over the whole run; 428 of 20,000 updates contributed no
gradient, all `no_crop`.

### Block means over the WHOLE run, ten blocks of eight evaluations

    updates          rmsd      sd     min    total
        0- 2000     9.159   0.077   9.029     79.9
     2000- 4000     9.212   0.399   8.877     87.0
     4000- 6000     9.227   0.269   8.999     90.3
     6000- 8000     9.135   0.274   8.782     86.1
     8000-10000     9.231   0.484   8.792     92.2
    10000-12000     9.162   0.142   8.876     87.9
    12000-14000     9.101   0.160   8.860     85.2
    14000-16000     9.163   0.195   8.871     87.3
    16000-18000     8.961   0.220   8.661     87.0
    18000-20000     9.221   0.393   8.791     98.5

**Flat.** Against `start_rmsd` 15.205 the rule falls to ~9.1 A inside the first
250 updates and then moves nowhere for 19,750 more; the spread between the best
and worst block mean is 0.27 A against a within-block sd of up to 0.48. `total`
drifts UP, 79.9 to 98.5. Best single evaluation 8.661 A, best checkpoint update
16500. Ten blocks of eight is far past the point where this could be the
block-mean error this project has made three times.

### THE NUMBER THAT WAS MISSING: what 15.2 -> 9.1 is worth

`scripts/denoise_floor.py`, new, **loads no weights at all** and scores the run's
own held-out crops at the run's own sigma through the trainer's own `corrupt`,
`ca_positions`, `with_ca_positions` and `backbone_rmsd_on`:

    start          15.300 A    reproduces the trainer's own column to 0.095 A
    centroid       11.194 A    rescale to match the native Rg -- ONE number, no model
    oracle_scale   10.202 A    the best radial rescaling that exists
    ---
    the rule        9.1  A     block means 8.96-9.25, best single 8.661

**So the 40 % fall from `start` is mostly not learning.** Isotropic noise
inflates the radius of gyration, and simply shrinking it back -- a one-parameter
correction using a single number about the target -- recovers 4.1 of the 6.1 A.
The best radial rescaling that exists recovers 5.1 of 6.1. **The rule beats it by
1.1 A, and that 1.1 A is the entire angular content of 20,000 updates.** The
trainer printed `rmsd` against `start` and no baseline, which made a one-
parameter geometric effect read as a model result.

### Buckets 1-4, answered

**1. A fixed point from the prior? NO, at the registered numbers.** This needed
a new probe, `scripts/prior_fixed_point.py`, because **the trainer's `conv 0/7`
was not the registered measurement**: the claim registers *max per-step
displacement < 0.1 A within 500 steps* and the trainer samples at
`--sample-tolerance 0.01` and `--sample-max-steps 200`, **stricter on both
axes**. On the laptop's 683-update smoke checkpoint three of seven samples were
already under 0.1 A/step at step 200, so the difference was not academic. Run at
the registered numbers on `best.pt`:

    n 15   diverged 0   converged 2 (6SHR at 212 steps, 3V69 at 287)
    last_move   median 0.5379   min 0.0964   max 0.9217 A/step
    13 of 15 hit the 500-step cap, the median 5x outside the tolerance

**So the refutation is not an artefact of a too-strict threshold.** The two that
converge are the 64-residue crop and one 128.

**2. Protein-shaped? NO -- it fails 2 of 3, and the third cannot fail.**
`scripts/generation_metrics.py` on the 7 samples at update 20000, against the
60-entry natural reference through the same code path:

    quantity                   generated    natural    bar        verdict
    CA-CA mean                   11.565 A    3.8027    3.80+-0.10  FAIL
    CA-CA outlier fraction        1.0000     0.0087    < 0.05      FAIL
    clash rate                    0.0111     0.0001    < 0.01      FAIL
    Rg / 2.2 N^0.38               0.858      1.101     within 2x   pass

**Every single virtual bond in every sample is outside the window**, at a mean
three times the peptide spacing. These are not chains. **And the Rg "pass" is
vacuous**: `prior_coordinates` constructs the start state at exactly
`2.2 N^0.38`, so a rule that did nothing at all would pass this axis too. The
registered condition "fails all three of bucket 2" was therefore badly drawn --
one of its three axes is uninformative by construction, and that is a defect in
the pre-registration rather than a reprieve for the rule.

**3. Diverse, or one attractor? Diverse, and it means nothing.** Mean pairwise
TM 0.1379 (max 0.1520), 7 of 7 clusters at both TM 0.5 and 0.6, against the
natural reference's 0.2068. **Below the registered `< 0.30` and below natural**,
which the pre-registration already warned is a warning sign rather than a win:
this is diversity among structureless clouds, and `> 0.90` -- the registered
collapse -- is the opposite failure to the one that happened.

**4. Helix-biased? No, and the actual answer is worse.** P-SEA reads **helix
0.0000, strand 0.0000, coil 1.0000** on all 7 samples, 7 of 7 classed
`irregular`, against natural helix 0.2804 / strand 0.1978 / coil 0.5218. There
is no secondary structure to be biased about. A helix-collapsed generator would
at least have found one motif.

### The verdict, plainly

**Refuted, on the first registered condition, measured at its registered
numbers: no fixed point within 500 steps, 13 of 15.** The geometry independently
fails two of three validity axes with every bond wrong and zero secondary
structure. A cheap refutation was the stated best property of this experiment
and it was cheap: one 1h55m GPU job and three probes.

**What is NOT refuted, and the distinction is the result.** The port's attractor
is real -- damage a 12-residue window, hold ~116 residues at their crystal pose,
and the rule returns to the same endpoint within 0.0105 A at 10,000 steps. That
is a fixed point of a CONDITIONAL map with the answer pinned at its boundary.
Remove the pin and the native graph and there is no fixed point and no protein.
**Those were conflated in the pre-registration and they are now separated by
measurement.** What the port demonstrates is the realisability result it was
always framed as -- coordinates for a given contact graph -- not generation.

### WHY it failed, from the loss arithmetic -- and it is NOT the bonds

**The tempting diagnosis is wrong and worth recording as wrong.** At
`context_fraction = 0` the objective is `to_window` alone: the mean of
`(d_now - d_want)^2` over the strict upper triangle of all CA-CA pairs. For a
128-residue crop that is 8,128 pairs, of which 127 -- **1.56 %** -- are bonded.
So the obvious reading is that an unweighted all-pairs loss drowns the peptide
bond, and the fix is a CA-CA virtual-bond term. **The arithmetic refutes it:**

    block mean `window`  87 A^2   ->  RMS distance error  9.33 A per pair
    observed bond error  11.565 - 3.8027  =  7.76 A

**The bonds are BETTER than the average pair.** The rule is not neglecting the
chain in favour of the fold; it is missing essentially every pairwise distance by
about 9 A, at every separation. Natural CA-CA distances in a crop this size span
3.8 to ~45 A, so a 9.3 A RMS error is *no usable pair information beyond the
overall scale* -- which is exactly what `denoise_floor.py` says independently,
with the oracle radial rescaling at 10.202 A against the rule's 9.1.

**So the failure is capacity-and-address, not loss weighting.** 5,328 parameters
are asked to satisfy 8,128 simultaneous distance constraints per structure, and
the only positional information a residue has is its sequence index --
[[growing-nca-grid-is-the-missing-information]] under a new name and now with a
number on it. Gala's own justification for the all-pairs loss is that nodes "are
not aware of their global location" and each has `|V| - 1` constraints; on a
point cloud that works because the target IS the constraint set. A protein adds
a 3-D target behind a 1-D address.

**A bond term is therefore a trap, and should be recognised as one before
someone runs it.** It would pull the CA-CA mean to 3.80 and clear bucket 2's
bond and outlier axes, turning the headline table from three FAILs to one, while
changing nothing about whether a fixed point exists or whether the thing is a
fold. It would make the refutation look milder without touching it. If it is run,
it is run as a cosmetic control and labelled as one.

---

### Three defects found on the way, one of which would have faked a result

  * **`scripts/generation_metrics.py` read the ragged sample file as ONE
    protein.** `train_denoise.write_samples` writes a flat `(total, 3)` array
    plus an `offsets` index, which is `ndim == 2`, so `load_generated` passed it
    straight through as a single 896-residue structure. Every junction between
    two samples would have entered the CA-CA distribution as a bond, P-SEA would
    have read two unrelated chain ends as consecutive, and diversity would have
    been computed over a set of one. **Fixed, with tests, before any number
    above was taken.** Had it not been caught the bond and clash figures would
    have been wrong in the direction that flatters nothing and explains nothing.
  * **`runs/*/history.json` is not valid JSON.** `rmsd_fit_context` is `nan` at
    `context_fraction = 0` and the trainer writes a bare `NaN`, which Python's
    `json` emits and accepts and the spec does not. Still unfixed in both
    trainers; should be `null`.
  * **`train_egnca.py` and `scripts/train_growth.py` return 0, not 64, on
    `--max-seconds`**, so a walltime-truncated segment ends
    `bunya_train.slurm`'s chain silently and reads as a clean finish.
    `train_denoise.py` returns 64 correctly, which is why this run's exit code
    could be trusted above. Still unfixed.

### What this costs the project, and what the sweep would and would not buy

The registered next move is the `context_fraction` sweep -- ctx25/ctx50/ctx75 --
as the localiser for WHERE between the port (everything pinned, native graph)
and pure generation (nothing pinned, live graph) the rule stops working. **It is
five arms and it is not started**; [[replicate-before-ablating]] and the
standing "fewer arms" rule both bear on it, and it should be weighed against the
fact that the two endpoints are now both measured and the answer is already
known at both ends. What it would buy is the shape of the curve between them,
which is a question about this project's rule rather than about proteins.

---

## 0-chk. 2026-11-26, 40 % through the MVP: it runs clean and the held-out series is FLAT

**Job 33794584 on bun159, an early check for a crash rather than for a result.
No crash, and the result is more informative than the check intended.**
`torch 2.10.0+rocm7.0`, `gpu True`, device cuda. **0.34 s/update against the
laptop's 1.45**, so the live k-NN does cost ~1.7x the port's 0.20 but the GPU
does help: 20,000 updates is ~1 h 55 m, not the 8 h the CPU figure implied.

### The instrument checks pass

  * **`sigma` is 8.899 and `start_rmsd` is 15.205 at every one of 33
    evaluations** -- one distinct value each, so the per-index seeded eval
    corruption is reproducible and the rows are comparable.
  * **`anchor` is exactly 0.000** on every printed line, so the
    `context_fraction = 0` masking holds and `window` is the entire loss --
    literally Gala's all-pairs objective with no context term.
  * **`n` 15, `diverged` 0, `nonfinite_loss` 0, `nonfinite_gradient` 0** across
    the run. All skips are `no_crop`, 0.8-2.8 % per interval.

### Block means to update 8,250, and they do not move

    updates        rmsd mean     sd     min    evals      total mean
        0- 2000        9.142   0.066   9.029      7           80.211
     2000- 4000        9.254   0.386   8.877      8           86.418
     4000- 6000        9.216   0.278   8.943      8           91.017
     6000- 8100        9.123   0.261   8.782      9           85.055

**Against `start_rmsd` 15.205.** So the rule falls 15.2 -> ~9.1 A inside the
first 250 updates and then **does not move for 8,000 more**. Best single
evaluation 8.782 A.

**This is a different shape from the port, and the comparison is the point.**
The port's block means fell in *every* block on both pools (3.524 -> 2.420 on
Bunya, 2.702 -> 2.009 on the laptop). These four are flat to within their own
spread, and `total` if anything rises. Four blocks of 7-9 evaluations is enough
for the block-mean test this project now requires, so this is **not** the
"handful of noisy evaluations" error a third time -- but it IS only 41 % of the
budget, and the honest statement is that the first 8,250 updates show no
learning after update 250.

### And from the prior, nothing converges: `sample_converged` 0 of 7, at all 33

Sampling draws 8 from a Gaussian at `rg = 2.2 N^0.38`, runs to a max per-step
move below 0.01 A or 200 steps, and **hits the 200-step cap every time**. `rg`
wanders 11.2-15.2 with no trend.

**The distinction this forces, and it matters for the pre-registration.**
Bucket 1 is answered YES for the *conditional* setting -- damage a window, pin
the context, and the rule has a fixed point it returns to within 0.0105 A
([[a-local-rule-with-an-attractor-is-a-diffusion-model-without-a-schedule]]).
**From the pure Gaussian prior with nothing pinned, it currently has none.**
Those are two different claims about two different basins and the second is the
one option 2 needs. Nothing is refuted at 41 % of budget, but the registered
refutation condition "no fixed point within 500 steps" is being measured at 200
steps and currently reads NO.

### A defect found on the way: `runs/*/history.json` is not valid JSON

`rmsd_fit_context` is `nan` by construction at `context_fraction = 0`, and the
trainer writes it as a bare `NaN`. Python's `json` emits and accepts that;
**the JSON spec does not**, so every other reader fails on it -- which is how
it was found. The port's histories are unaffected only because nothing in them
is nan. Worth fixing as `null` in both trainers, and worth knowing before
anything outside Python is pointed at these files.

---

## 0. Current state — 2026-11-26: the port HAS an attractor, which is bucket 1 of option 2 and the record predicted NO

**The newest thing in this file.** Option 2 is pre-registered in
`docs/claims/a-local-rule-with-an-attractor-is-a-diffusion-model-without-a-schedule.md`
and its first bucket -- *is there a fixed point at all?* -- is now **YES**,
measured on the existing port checkpoint, before any generative training.
`scripts/persistence_readout.py`, `runs/port/persistence.json`.

### 10,000 steps against a 15-25 step training horizon

    steps    n  diverged   rmsd_dmg     sd   fit_intact  max_step
       15   15         0      2.000  0.543        2.103    0.3140
       25   15         0      1.878  0.423        1.967    0.1533
       50   15         0      1.927  0.429        2.039    0.0737
      100   15         0      2.007  0.457        2.135    0.0562
      250   15         0      2.105  0.594        2.237    0.0545
     1000   15         0      2.154  0.642        2.295    0.0703
    10000   15         0      2.154  0.642        2.295    0.0703

**`n` 15 and `diverged` 0 at every step count, in both protocols.** Not one
crop goes non-finite at **400x the training horizon**, and mean `start` is
8.774 so no row is a survivor mean.

**It is a fixed point and not a slow drift.** The 1,000 and 10,000 step rows
agree to 6-7 significant figures on *every individual crop* (2IJL 1.4566222 ->
1.4566211). Nine of fifteen reach an exact numerical fixed point
(`max_step` 0.0000 at step 10,000); the other six sit in bounded residual
motion of 0.07-0.25 A per step whose RMSD does not move.

### Steps to the fixed point: median 25, which IS the training horizon

    converge (max step < 0.1 A)   12 of 15
    median                        25 steps
    min / max                     18 / 104
    never                         3 (2WFP, 3LD7, 7O0L)

**The rule is not trained to a horizon and then left drifting: it arrives at
its fixed point at essentially the horizon it was trained on**, and the 15-25
step sampling range the paper specifies straddles the median exactly. The three
that never converge are the same three carrying the bounded residual motion.

**And `converged_at` must be read with the drift column beside it, never
alone.** Drift from the convergence step to step 10,000 is mean **+0.355 A**,
sd 0.549, largest **1.533 A** -- so the 0.1 A-per-step threshold fires early on
some crops. A crop can be "converged" by the displacement test and still move
a further angstrom of RMSD. That is why the 1,000-vs-10,000 agreement to 6-7
significant figures, not the convergence step, is what carries the fixed-point
claim.

### The strong form: the same basin from two different states

Re-damaged **mid-rollout at step 24** and continued, the rule returns to the
*same endpoint* as the undamaged rollout -- mean difference **0.0105 A**, max
0.103 A, **12 of 15 crops within 0.01 A**. That is the published Growing-NCA
persistence property, measured here for the first time.

**Price of persistence: 0.28 A.** The step count the run was selected on (25)
reads 1.878/1.967; the attractor reads 2.154/2.295. Inside the pre-registered
`<= 4.0 A` bucket at every step count out to 10,000.

### This does NOT overturn [[the-rule-has-no-attractor-past-its-training-horizon]]

That node is `g20_orient` -- an `AANCARule` **with frames, with the 0.3 A step
cap, over a 120-step rollout** -- and it read 16.4-16.9 A at 600 steps against
a 12.23 A untrained baseline, with 0 of 48 converging. **Both findings stand,
about different rules**, and the contrast is the result: the property our rule
lacked is one the published rule has. It is evidence about this project's
departures, not about neural cellular automata.

### Caveats that bind

  * **`native_edges = true`, so the contact graph is held fixed for all 10,000
    steps.** This is persistence under the task statement, not under a live
    k-NN graph. A live graph is the next thing to vary and it is exactly what
    `train_denoise.py` does.
  * **`best.pt` is update 11,500**, the last held-out best, not 20,000. The
    probe reproduces that checkpoint's own recorded scores to five decimals
    (1.87789 / 1.96690 / 8.77367), which is how the load was verified rather
    than asserted.
  * The re-damage re-applies the same baseline displacement and keeps the
    hidden state; fresh Gaussian noise would be a second, different
    measurement.
  * Single seed, single checkpoint, laptop pool. ~15 min on CPU for both
    protocols, so the long tail does not need Bunya.

### What it means for option 2

**Bucket 1 was the bucket the existing record predicted we would fail**, and it
is the cheapest refutation the MVP had. It did not fail, so buckets 2 to 4 --
protein-shaped geometry, diversity, and helix bias -- are now worth the
training run. Those are measured by `scripts/generation_metrics.py` against the
natural reference in the section below.

---

## 0-mvp. 2026-11-26: the denoiser exists, trains, and is the MVP of option 2

`scripts/train_denoise.py`, `configs/denoise.toml`, `tests/test_denoise.py`.
A SECOND trainer, not a flag on the port: `src/aanca/egnca.py`,
`scripts/train_egnca.py` and `configs/egnca.toml` are untouched and a test
asserts it, because the port is a published result that must keep running
bit-for-bit.

**It removes the two things that made the port read 2.53 A**: the frozen native
context, and the native contact graph. Corruption is isotropic Gaussian on ALL
coordinates with sigma log-uniform in [0.5, 30] A, there is **no timestep
input** -- the same rule at every noise level, which is the scientific content
-- and the k-NN is rebuilt from where residues CURRENTLY are at every one of
the 15-25 steps. `context_fraction` is the one axis; `mvp` sets it to 0.0.

### Smoke run, `--section mvp`, CPU, 683 updates

    update   total    anchor   window   sigma   rmsd   start    rg     n  conv
       250  103.830    0.000  103.830   8.636   9.863  14.815  14.87  15   0/7
       500   68.689    0.000   68.689   8.636   8.373  14.815  11.40  15   0/7

`anchor` is exactly 0.000 because at `context_fraction = 0` no context exists,
so `window` is the whole loss -- literally Gala's all-pairs objective.
**`rmsd` 9.863 -> 8.373 A against `start` pinned at 14.815 and `sigma` pinned
at 8.636 at both evaluations**, so the fall is the weights and not the draw;
the eval corruption is per-index seeded and those two identical columns are
that check passing. `diverged` 0, `nonfinite_loss` 0 and `nonfinite_gradient`
0 over the whole run; all 8 skips of 683 were `no_crop`.

**683 updates is 3 % of the budget and says nothing about whether it learns the
task.** Sampling hits the 200-step cap with 0 of 7 converged, which is what a
683-update rule does; `rg` falling 14.87 -> 11.40 from the prior's own
2.2 N^0.38 says it contracts the cloud rather than sitting still.

**Cost: 1.43-1.49 s/update against the port's 0.20.** The ~7x is the live k-NN
being rebuilt every step where the port computes it once. 20,000 updates is
therefore ~8 h of CPU, which is a GPU job.

### A repo-wide bug found on the way, and it is not only the port's

`train_denoise.py` returns **64** on `--max-seconds`, which is what
`scripts/bunya_train.slurm`'s chain needs to resubmit. **`train_egnca.py` and
`scripts/train_growth.py` both return 0**, so a walltime-truncated segment of
either ends the chain silently and reads as a clean finish. It did not bite the
port because 20,000 updates fit in 40 minutes of one 24 h allocation. It would
bite a longer run, and `train_growth.py` is the one with chained segments in
its history. Not fixed here: the port is no-touch while its result is being
quoted, and the growth trainer's fix is a separate change.

### Three design decisions worth overruling if you disagree

  * **`CONTEXT_RUN_WIDTH = 12` is a module constant, not a config key**, so
    that every point of the `context_fraction` sweep stays one-dimensional. 12
    is the port's own damage width, so the corrupted stretches between held
    runs are the scale of the hole the port fills.
  * **Convergence is the MAX per-residue per-step displacement**, not the mean,
    because a mean over 128 residues hides one residue still flying.
  * **`ctx100` is deliberately degenerate** -- everything held, nothing
    corrupted, every update skipped as `no_window` -- and exists as the end of
    the sweep and as the check that the end is recognisable.

Samples go to one `runs/<tag>/samples.npz` as a flat `(total, 3)` array with an
`offsets` index, rewritten in place: one inode per run directory however many
samples, which is the Bunya inode constraint respected by construction.

---

## 0a. 2026-11-26: generated-backbone metrics exist, and the in-house natural reference is measured

`scripts/generation_metrics.py` scores CA-only backbones with no learned model
and no internet, because the diffusion comparison measures designability with
ProteinMPNN + ESMFold and we cannot assume either. Four blocks: geometry
(CA-CA bond, clash rate, Rg and its ratio to `2.2 N^0.38`), P-SEA secondary
structure, TM-score diversity, and novelty against a local reference set.

**The point is the reference column, not the metrics.** `--generated foo.npy`
and `--natural` reach the same `score_traces`, so an in-house natural number
exists for every axis, computed by the same functions.
`test_generated_and_natural_modes_share_one_code_path` asserts that the same
trace scored both ways gives byte-identical rows.

### Natural reference, 60 entries from the train split, 50-400 residues

    n_residues               mean 192     min 50     max 393
    CA-CA mean               3.8027 A     sd across entries 0.0101
    CA-CA within-entry sd    0.0442 A     min 0.0079   max 0.1207
    CA-CA outlier fraction   0.0087       (window 3.80 +/- 0.10 A)
    clash rate (|i-j|>=3, CA-CA < 4.0 A)
                             0.0001       max 0.0005
    Rg                       17.20 A      Rg / 2.2 N^0.38 = 1.101, sd 0.131
    P-SEA pooled per-residue helix 0.2804   strand 0.1978   coil 0.5218
    class counts             alpha/beta 35, mainly-beta 14, mainly-alpha 10,
                             irregular 1
    diversity (TM)           mean pairwise 0.2068, max 0.5142
                             59/60 clusters at 0.5, 60/60 at 0.6
    novelty vs 50 disjoint   mean max TM 0.3293, median 0.3217,
    train entries            3.3% above 0.5, 0% above 0.6

So a generated set has to beat **0.9% bond outliers and a clash rate of 1 in
10,000** to be geometrically indistinguishable from a crystal structure, and its
helix/strand split has to sit near 0.28/0.20 to look like this pool rather than
like the all-alpha designs diffusion models are known to over-produce. The
natural pool itself clusters at 59/60 and scores mean max TM 0.33 against a
disjoint 50, which is the ceiling any diversity or novelty claim is read against
— a generated set that beat it would be more diverse than real proteins.

### P-SEA is validated, not asserted

Implemented from Labesse et al. 1997 (Bioinformatics 13:291-295); the exact
thresholds are module constants and are reprinted in the JSON output. Checked
against biotite's independent implementation of the same paper on four crystal
structures in `data/raw/`: **1.000 per-residue agreement on all four**
(1UBQ 76, 4HHB chain B 146, 193L 129, 3NIR 46). And the assignment is right
about the biology: 1UBQ reads
`cbbbbbccccbbbbbbbcccccaaaaaaaaaaaccccccc bbbbccc...bbbbbbbbbbccc` — the
five-strand beta-grasp sheet plus the one helix, which P-SEA puts at residues
23-33 against DSSP's 23-34, one residue short at the C-terminal end. That is the
known cost of assigning from the CA trace alone. 4HHB chain B reads 0.692 helix,
0.0 strand; crambin 0.391 helix, 0.0 strand.

One number in that table is a caution, not a defect: 4HHB chain B has a CA-CA
sd of 0.133 A and **34.5% of bonds outside 3.80 +/- 0.10**, against 0.008-0.035
for the modern bcif entries. It is a 1974 1.74 A structure with genuinely loose
CA geometry. The bond-outlier axis therefore reads the reference set's
resolution as much as the model's geometry, and the 60-entry pool above is the
comparison to use, not a single old entry.

### TM-score here is a lower bound, and that is stated in the docstring

`d0 = 1.24 (L-15)^(1/3) - 1.8`, with TM-score's own iterative seed-fragment
superposition. The correspondence search is restricted to gap-free threadings,
where TM-align runs dynamic programming with gaps, so every value is a lower
bound on TM-align's. That is the safe direction for both uses: it can only make
a sample set look more diverse and more novel, never less.

### Tests

`tests/test_generation_metrics.py`, 35 tests; suite 1102 passed (1067 before).
Anchored on ideal helix and strand geometry built from textbook parameters, the
algebraic identities TM-score must satisfy (self = 1.0, rotation and translation
invariance, mirror image rejected), biotite's P-SEA, and 1UBQ's clash rate of
0.00037. The numpy Kabsch is checked against the project's own
`aanca.fape.ca_rmsd_on` so there are not two superpositions that disagree.

---

## 0b. Current state — 2026-11-25: the port passes the bar ON BUNYA, 2.53 against the best arm's 8.10

**The newest thing in this file, and the first comparable number the port has.**
Bunya job 33419979 ran the published rule to completion on the pool every arm
in the record was trained on. `COMPLETED`, exit `0:0`, 39:52 elapsed against a
24 h budget, 80 evaluations, last `update` 20,000 -- so a real finish and not
the silent `--max-seconds` exit described in §0a.

### The run

    update  total  pair_anchor  pair_window  rmsd_dmg  fit_intact   n  diverged
       250 11.750        5.946        5.804     3.427       3.674  15         0
     20000  5.854        2.543        3.311     2.392       2.528  15         0

**`n` is 15 and `diverged` is 0 at all 80 evaluations**, and `start_rmsd_dmg`
is **10.679728087770185 at every single one** -- identical to the last digit,
which is the survivorship check passing exactly rather than approximately. No
row is a mean over survivors.

### Block means, because this series is read no other way

    updates        rmsd_dmg mean    sd     min     evals
        0- 2000         3.524      0.418  3.020      7
     2000- 5000         2.805      0.140  2.620     12
     5000- 8000         2.757      0.184  2.556     12
     8000-11000         2.671      0.271  2.506     12
    11000-14000         2.548      0.110  2.349     12
    14000-17000         2.516      0.111  2.388     12
    17000-20000         2.420      0.059  2.340     13

Monotone in every block, spread narrowing 0.418 -> 0.059 -- the same shape as
the laptop run, on harder crops. Best single `fit_intact` **2.477 A**.

### The bucket, and this time the comparison is licensed

The pre-registered buckets in
`docs/claims/the-port-must-reproduce-the-published-result-on-point-clouds-before-it-is-run-on-proteins.md`,
all `fit_intact`: doing nothing **16.28 A**, the geometric floor **10.05 A**,
the best arm `g25_equivariant` **8.10 A**, the absolute bar **4.0 A**.

**The port reads 2.528 A.** That is the `<= 4.0 A -- the mapping works` bucket,
**3.2x better than the best of twenty-eight arms and 4.0x better than plain
geometry**, with 5,328 parameters against `AANCARule`'s 229,588.

**The standing objection that killed every previous cross-arm claim is gone.**
`[[no-growth-arm-has-been-run-twice-so-no-difference-has-an-error-bar]]`'s rule
is that the laptop's 954 structures make `available[:416]` a different 416
proteins. This run used Bunya's 23,760, so it is the same pool, the same
`available[:416]`, the same crop index meaning the same protein. **That is what
job 33419979 was for.**

### What still differs, named so the claim is not overstated

  * **The start is 10.68 A, where `g25`'s was 13.13 A.** A closer start by
    2.45 A, because the crop and damage geometry differ. As
    improvement-against-own-start, which is the licensed form: the port moves
    **8.15 A** and `g25` moved **5.03 A**, so the port wins on that reading
    too. And a 2.45 A easier start does not explain a 5.6 A better finish, nor
    finishing 7.5 A inside the geometric floor.
  * **The contact graph is given** (`native_edges = true`) where `g25` had the
    live k-NN graph. Under
    [[the-task-is-to-realise-coordinates-for-a-given-contact-graph]] that is
    the task statement rather than a leak, but it is a different task from
    `g25`'s and the port is not a better rule at `g25`'s task.
  * **474 of 20,000 updates contributed no gradient** -- `no_crop` 452,
    `no_window` 22, and **`nonfinite_loss` 0**. So it trained on 19,526
    effective updates, and not one of the skips was the rule exploding. The
    2.4 % rate is a property of the crop sampler, as on the laptop.

### `pair_window` falls here too

5.804 -> 3.311 A^2, best 2.472 -- a 43 % fall, matching the laptop's 3.28 ->
1.95. This is the quantity the record had as never improving (22.2 -> 23.38
over 10,000 updates in `g25`), because it was the deliberately unweighted half
of the restraint. **Two pools now agree that weighting the full pair set is
what moved it.** The A^2 values are not comparable across the two runs --
different proteins, different denominator -- but the direction is.

### What this does and does not settle

**It answers the project's central question in the affirmative**: the negative
results of twenty-eight arms were about this project's departures from the
published method, not about neural cellular automata on proteins. The
departures are enumerated in §0a and in
[[the-divergence-is-a-missing-published-tanh-not-a-property-of-the-rule]].

**It does not measure persistence past the training horizon**, which is the
published rule's *headline* claim and which their code evaluates to
10,000-100,000 steps against a 15-25 step training horizon. Nothing here tests
it. **That is now the most important gap in the project**, and with a working
baseline it is finally a measurement on something rather than on nothing.

**No arm, including this one, has been run at a second seed.**

---

## 0c. Current state — 2026-11-25: the port PASSES the pre-registered bar, and the comparable run is on Bunya

**The newest thing in this file.** The laptop run finished all 20,000 updates.
It clears the bar that twenty-eight arms never approached, and the Bunya re-run
that makes the number comparable is in the queue.

### The completed run, and it is a pass

    update  total  pair_anchor  pair_window  rmsd_dmg  fit_intact   n  diverged
     19750  4.215        2.287        1.928     2.281       2.447  15         0
     20000  3.512        1.731        1.781     2.040       2.167  15         0

**`n` 15 and `diverged` 0 at every one of 80 evaluations**, `start` pinned at
8.774 so no row is a survivor mean, and **zero non-finite training rollouts in
the whole run** -- against 145 in 1,000 with the four switchable settings off.
The tanh fix holds at full length, not just for the first thousand updates.

**Against the pre-registered buckets** in
`docs/claims/the-port-must-reproduce-the-published-result-on-point-clouds-before-it-is-run-on-proteins.md`:
`rmsd_dmg` fit on the intact context reads **2.17 A**, inside the
**`<= 4.0 A` -- the mapping works** bucket. The comparators in that note are
doing nothing 16.28 A, the geometric floor 10.05 A and the best arm
`g25_equivariant` 8.10 A.

**And the bucket's own words are the claim to be careful with**: "the project's
negative results were about its departures from the published method, not about
neural cellular automata on proteins." That reading is licensed by the bar
being passed and is NOT yet licensed as a comparison, because the pool differs
(see below).

### Read it in block means or not at all

    updates        rmsd_dmg mean    sd     min
        0- 2000         2.702      0.244  2.313
     2000- 5000         2.461      0.175  2.186
     5000- 8000         2.422      0.416  1.964
     8000-11000         2.119      0.167  1.962
    11000-14000         2.079      0.130  1.878
    14000-17000         2.075      0.109  1.935
    17000-20000         2.009      0.118  1.882

Monotone in every block: 8.774 -> 2.70 A inside the first 2,000 updates, then a
further 0.7 A over the remaining 18,000, with the spread narrowing 0.244 ->
0.118. **Two readings of this series were wrong before this one** -- first a
degradation, then a plateau -- both by reading a handful of evaluations of a
noisy quantity as a direction. **This series is block-mean only.**

### What the number may NOT be set beside

Unchanged and still binding: the laptop's 954-structure pool rather than
Bunya's 23,760, so `available[:416]` is a different 416 proteins and the same
crop index is a different protein; the start distance shows it directly at
**8.77 A here against 12 to 16 A on Bunya**; and the contact graph is given
(`native_edges = true`) where `g25` had the live k-NN graph. **A pass against
the absolute bar and against its own start, not a win over any arm.**

### Bunya job 33419979, submitted 25 Nov 10:05 AEST

The re-run on the pool every comparator lives on. `AANCA_ENTRY` selects the
trainer, so it is one line:

    AANCA_ENTRY=scripts/train_egnca.py \
      bash scripts/bunya_submit.sh gpu configs/egnca.toml --section port

One `gpu:mi355x:1` on `gpu_rocm`, 24 h wall, which is ample -- the laptop did
20,000 updates in about 70 minutes of CPU. Logs at
`logs/aanca-gpu-33419979.out` / `.err`. The checkout was fast-forwarded
`0106251..be304e8` first; working tree clean.

**One wrinkle recorded before it bites.** `train_egnca.py` returns **0**, not
64, when it stops on `--max-seconds`, so the chain in `bunya_train.slurm` will
**not** resubmit a truncated segment and a timed-out run would look like a
clean finish. Harmless at 24 h for a 20,000-update run; it would not be
harmless at a longer budget or a bigger pool. Check the last `update` in
`runs/port/history.json` against `updates` before reading any Bunya row.

---

## 0d. Current state — 2026-11-24: the port diverges because we left out a published tanh

**The newest thing in this file, and it supersedes the stabilisation plan in
"§ 24 Nov: THE PORT RUNS".** The port was faithful to Gala's four printed
equations and those equations are not the method. Read from the authors' public
repo `gengala/egnca`, at `trainers/geometric_graph.py` — the trainer for *our*
task, the fixed point-cloud target, whose defaults differ from `gae.py`'s and
`dsystem.py`'s:

    setting                  theirs (geometric_graph)   ours        bounds?
    ---------------------------------------------------------------------------
    tanh on phi_x output     has_coord_act=True         ABSENT      yes
    phi_x output layer       weight.data.zero_(),       xavier      yes
                             bias=False                 gain 1e-3
    h update                 is_residual=True           ABSENT      no
    hidden activation        -act tanh                  SiLU        yes
    node-feature norm        -nt pn (PairNorm)          ABSENT      yes

**Four of the five bound something, and we removed all four while keeping the
one unbounded channel that drives the blow-up.** `||x_i - x_j||^2` enters
`phi_m` unnormalised, so `phi_x` is near-linear in the squared distance
(measured: −0.27 at 10 Å, −1.42 at 20 Å, −4.07 at 33 Å). One step maps an edge
of length d to `|1 + phi_x| d`, which **expands once `phi_x < −2`, at about
23 Å** — and expanding raises d², which raises `|phi_x|`, which raises d. 33 Å
to 1e7 Å in four steps. **With the published tanh, `phi_x` ∈ (−1, 1), so
`|1 + phi_x| ∈ (0, 2)` and the runaway branch does not exist.**

**The optimiser settings we had were already the published ones** — `lr` 1e-3,
`wd` 1e-5, `clip` 1.0, 15–25 steps, pool 256, std 0.5. So there was never a
knob to find, which is why a 1,000-update sweep over all three left one to four
crops gone at every setting: **~10 % of training rollouts overflow to a
non-finite loss and are skipped**, so the far crops contribute no gradient at
any learning rate. The rule is never charged for exploding.

**Two corrections to the record.** The port note's `phi_x` gain-1e-3
initialisation is described there as the reference E(n)-GNN practice; the
authors' GNCA code zero-initialises that layer outright, so ours was a
workaround for the missing bound rather than a faithful choice. And the
recorded open question about whether `h' = phi_h(h, m)` should be residual is
**closed: `is_residual` defaults True.**

**Not taken: the norm division.** `coord_diff / (sqrt(radial).detach() + 1)`
exists in both repos and would make the step scale-free, but it is off by
default in every model class and no trainer enables it. It is registered as the
next thing to try if the five published settings do not hold the far crops, and
it is a change to the rule rather than a removal of a departure.

**Also learned, and it widens a known gap:** their code evaluates persistence
to **10,000–100,000 steps** against a 15–25 step training horizon. Nothing here
measures persistence past the horizon at all.

Full sourcing, the per-step divergence trace and the sweep table:
`docs/claims/the-divergence-is-a-missing-published-tanh-not-a-property-of-the-rule.md`.

### The five are in, they fix the divergence completely, and the rule still does not learn

Measured the same day, 1,000 updates, laptop pool, one scratch config, same
seed and crops for both arms. Commit `867f02c`, suite 1039 passed.

    five on (the port)                        four off (the paper's equations)
    u     rmsd_dmg  start   n  div  inf       u     rmsd_dmg  start   n  div  inf
     250     2.921  8.774  15    0    0        250     2.913  8.774  15    0   12
     500     2.952  8.774  15    0    0        500     2.301  8.529  14    1   35
     750     3.264  8.774  15    0    0        750     2.291  7.203  11    4   37
    1000     3.377  8.774  15    0    0       1000     2.006  6.748  10    5   61

**The prediction held exactly: `n` holds at 15, `diverged` is 0 throughout,
`start` stays flat at 8.774, and 0 of 1,000 training rollouts went non-finite
against 145 of 1,000 with the four off.** The ten skips in the whole run are
all `no_crop`/`no_window` — properties of the crop, not the rule. Skip
counting by reason is now permanent and prints on every evaluation line.

**The right-hand table is the trap.** It looks better at every row — 2.006
against 3.377 — and it is a mean over the ten crops that survived, which
`start` walking 8.774 → 6.748 proves, since the start state cannot depend on
the weights. **An unstable arm wins by discarding its hard cases.**

**WITHDRAWN the same day: the 2.92 → 3.38 Å "degradation" does not replicate,
and it was never a trend.** The full-length run of the *same section at the
same seed* gives, over the same interval, `rmsd_dmg` **3.047 → 2.641 →
2.775** — noise of the same size, in the other direction. Four evaluations of
a series with a ±0.3 Å spread cannot carry a direction, and I read one as if it
could. **The lesson is the instrument, not the rule: the seed does not fix the
realisation here** — the agent predicted its 1,000-update arm would reproduce
`--section port` line for line and it does not (2.921/2.952/3.377 against
3.047/2.641/2.775), so changing `updates` alone changes the stream. Any future
two-arm comparison in this trainer must be checked for that before a difference
is attributed to the thing under test.

### THE RUN IS ESSENTIALLY COMPLETE, and "plateaus" was also wrong

**77 evaluations to update 19,250. `n` is 15 and `diverged` is 0 at every
single one, and `start` is pinned at 8.774 throughout.** Block means, because
reading individual evaluations off this series produced two wrong calls in a
row and the per-evaluation spread is ~0.15-0.4 A:

    updates        rmsd_dmg mean    sd     min
        0- 2000         2.702      0.244  2.313
     2000- 5000         2.461      0.175  2.186
     5000- 8000         2.422      0.416  1.964
     8000-11000         2.119      0.167  1.962
    11000-14000         2.079      0.130  1.878
    14000-17000         2.075      0.109  1.935
    17000-20000         2.009      0.118  1.882

**Monotone in the block mean, every block.** So it is not a plateau: 8.774 ->
2.70 A inside the first 2,000 updates, then a further 0.7 A over the remaining
18,000. Diminishing but real, and the spread narrows as it goes (0.244 ->
0.118), which is a settling rule rather than a stalled one. **Best single
evaluation 1.878 A** at update 11,500; `fit_intact` tracks it at ~1.98.

**I was wrong twice on this one series and the reason is the same both times:**
four or nine evaluations of a noisy quantity were read as a direction. First as
a degradation, then as a plateau. Neither survived more data. **The series is
only to be read in block means, and that is now the rule for it.**

### `pair_window` moves for the first time in the project

    pair_anchor  4.42 -> 1.45
    pair_window  3.28 -> 1.95

**`pair_window` is the quantity that never improved.** In `g25` it went
22.2 -> 23.38 over 10,000 updates and was recorded as *"the only quantity here
with no progress"*, because it was the deliberately unweighted half of the
restraint. Weighting the full pair set put a gradient on it, and **it falls by
40 %.** That is the 23 Nov full-pair-set decision paying off in the one place
it was predicted to.

(The A^2 values are not comparable with `g25`'s: different pool, and the
restraint's mean is over a different denominator.)

### The earlier reading, kept for the record, 27 evaluations to update 6,750

    update   250    500   1000   2000   3000   4000   5000   6000   6750
    rmsd_dmg 3.047  2.641 2.775  2.500  2.573  2.734  2.571  2.457  2.887
    n          15     15    15     15     15     15     15     15     15
    diverged    0      0     0      0      0      0      0      0      0

**The stability holds completely** — `n` 15 and `diverged` 0 at every one of 27
evaluations, `start` pinned at 8.774 throughout, so no row is a survivor mean.
**And the rule plateaus.** It reaches ~2.6-3.0 Å within 250 updates and then
does not improve for the next 6,500: the band is 2.46-3.05 with no trend.

**SUPERSEDED: see the block means above -- it does not plateau either.** It is not "why does it degrade" but
**"why does it stop improving after 250 updates"** — a rule that gets most of
the way in 1 % of its budget and then sits there. That is a different question
from any this project has asked, and the full-length run plus a Bunya run
(reachable again, `bun149:43652`) are the instruments for it.

**One number worth stating carefully.** 2.457 Å at update 6,000 is **below the
4.0 Å absolute bar**, against its own 8.774 Å start, on fifteen crops with
nothing diverged. **It is not comparable to any arm**: laptop pool, easier
crops, and the contact graph is given. But within its own run the port does
what no arm has done.

**The port's honest headline is now 8.774 → 2.92 Å at update 250**, on fifteen
crops with nothing diverged and nothing skipped. It replaces 8.77 → 2.63 Å,
which was measured before the bound and had four crops overflowing by 500.

---

## 0e. Current state — 2026-11-23

### READ THIS FIRST: §0's framing below is superseded in one important way

**The claim further down this section that "nothing ever tells it which way"
and that no arm aims is REFUTED by measurement on 23 Nov.** `align` had only
ever been read on two arms. It has now been read on **thirteen**, and nine of
them emit a bearing clear of the null band:

    g17 0.384  g14 0.367  g20 0.329  g13 0.312  g19 0.293  g24 0.232
    g23 0.207  g25 0.122  g28 0.036            (g21, g22, g26 pending)

So the architecture does aim, about **a third of the way** to the 0.96 it
reaches on a handed gradient. It is *not* true that nothing starts aiming, and
the `g10_equiv_ceil` -0.096 that §0 rests on is one arm, read off a checkpoint
whose twist had blown to 50 degrees, and is now the outlier rather than the
rule.

**Today's sections, in the order they should be read** (they were written as
the day went and some supersede others, so this index is the map):

    1  THE DAY'S RESULT, as it stands after the out-of-sample test failed
       -- the current position on aiming, and two corrections against me
    2  The earlier reading, kept as the record
       -- SUPERSEDED by (1); kept because the trail is how the error was caught
    3  THE BEARING EXISTS, WITH THE NATIVE EDGE SET
       -- its ATTRIBUTION is RETRACTED in (1); its numbers stand
    4  The objective, measured from g25's own curve
       -- FAPE is 1-2 % of the loss; pair_window never improves. Unaffected.
    5  The native-edge readout: a clean null
       -- stands; the no-retraining comparison, and the `need` defect it found
    6  THE TASK, decided 23 Nov: realise coordinates for a given contact graph
       -- Ulban's decision. Stands, and is the frame for everything above.
    7  DIRECTION: replicate the published rule, do not add arms
       -- Ulban's instruction. Stands.
    8  The native edge set: readout only, training stays retired
       -- SUPERSEDED by (6): the setting is restored as the task statement.
    9  Why the objective is not an all-pairs distance loss
       -- stands; answers it from the code.

**The open question the day ends on** is why `g28_ceil_local` reads 0.036 when
every comparable arm reads 0.16 to 0.38. It is the only arm with
`pairwise 0` and `orientation 0` and teacher forcing and the local rotation.
Unexplained, and the leading candidate is the absence of any geometric term.

---

## 0f. The framing as it stood — 2026-11-22

### The question, rescoped 14 Nov

**Can a very simple shared local rule — one function, 229,588 parameters,
applied per residue in parallel with no global coordinator, no pooling and no
attention — regrow a damaged region of a protein from the context that
survived?**

That is the whole central argument. Not a design method, not a competitor to
diffusion: a study of whether a local update rule can learn enough real physics
from structure data to put destroyed atoms back where they belong.

### IS THE FAILURE INHERENT TO THE ARCHITECTURE, OR IS IT THIS APPROACH? (23 Nov)

The central question a reader will ask, and the record answers it more clearly
than any single arm does. **On present evidence it is the approach, and the
reason is that the objective supplies a magnitude and never a bearing.**

  * **The architecture can aim.** Handed a diffused concentration gradient that
    says which way to go, the same rule reaches **cosine 0.96 in a hundred
    updates** ([[a-residue-can-follow-the-morphogen-gradient]]). Directed motion
    is representable and learnable by this architecture, measured.
  * **Nothing ever tells it which way.** `g10_equiv_ceil` **teacher-forced the
    exact ideal move at every step for 2,000 updates**, with **both halves of
    the move local**, and the emitted bearing was **-0.096 against a +0.206
    null** -- below an untrained head
    ([[the-equivariance-fix-did-not-release-a-bearing]]). The fix made aiming
    representable and nothing started aiming. Clamped FAPE is *"a magnitude and
    not a bearing"* ([[fape-can-teach-the-frame-head-which-way-to-move]]).
    **Read the caveat in experiment 1 below before citing this**: that align was
    read off a checkpoint whose twist had already blown up to 50 degrees, so it
    is not yet a clean capacity measurement.
  * **Today's mode collapse is what that predicts.** An objective that supplies
    a magnitude, with no term rewarding a torsion
    ([[the-clash-term-does-not-see-the-ramachandran-plot]]), gets a rule that
    converges on one average local conformation and sprays it regardless of
    context. Which is exactly what the cross-tabulation measured.

**What is NOT settled, and the two experiments that would settle it.** Neither
has been run, both are cheap, both are one variable from an existing arm:

  1. **A ceiling arm with a working actuator AND identity off** -- `g28_ceil_local`.
    **CORRECTED 23 Nov: an earlier version of this section said no ceiling arm
    had ever run with both actuator fixes. That was wrong.**
    [[the-twist-jump-at-update-1000-is-the-identity-head-leaving-its-floor]]
    tabulates `g10_equiv_ceil` as *"local translation, local rotation"* -- both
    halves local, a sound actuator, teacher-forced for 2,000 updates.

    What confounds `g10` is not its actuator but **when its bearing was read**.
    Its twist runs 9.9 (update 250) -> 52.3 (1000) -> 50.2 (2000), and the
    align -0.096 was taken off the **final** checkpoint, i.e. off a rule whose
    geometry had already broken by a factor of five. The break belongs to the
    **identity head leaving its floor at update 1000** -- `g8_ceiling` has
    neither equivariance fix and breaks in the same row, while `g9_ceil_noid` at
    `identity_weight = 0` holds twist 9.1-9.2 for the full 2,000.

    So the untested cell is **both halves local AND identity off AND teacher
    forced**. `g10` had the first without the second; `g9_ceil_noid` had the
    second without the first. Nothing has had both. The current `base` already
    carries `move_weight = 1.0` and `identity_weight = 0.0`, so this arm is
    **one variable from base: `lab_rotation = false`.** ~70 min of GPU.

    If the rule can be taught to aim when handed the exact answer with a working
    actuator and nothing breaking it, every rung-1 failure in the record is about
    the objective. If it still cannot, the limitation is architectural --
    invariant perception plus a local move head cannot be taught to aim even when
    given the answer -- and that is a negative result about this class of model
    rather than about this loss.
  2. **The morphogen field trained on regeneration.** The gradient is a
    candidate bearing -- a vector, in the right frame, non-local in a way one
    hop is not. Nothing has trained it on this task, and the chemotaxis task
    that measured cosine 0.96 handed the rule a source whose position *was* the
    answer, which regeneration does not. Explicitly flagged in that node as a
    hypothesis.

**The one question that IS about the class rather than this instance.** An NCA's
power in its original setting comes from a grid that supplies position for free.
A backbone has no grid; the surviving context is the grid
([[in-regeneration-the-surviving-context-is-the-grid]]), and a destroyed
residue's correct position is a *global* geometric constraint that no single hop
reads. So the bearing cannot be perceived, it has to be **constructed** --
by diffusion, by more hops, or by iterative registration. **Whether a local rule
can construct it is the real question about AANCAs**, and it is unanswered.
"Can it regrow a helix" was never the hard part.

### What this is explicitly not

Read against the RFD4-Proteina preprint on 14 Nov
([[what-an-aanca-can-learn-that-a-pairformer-cannot-and-the-reverse]] carries
the head-to-head). They are ~435M parameters across a flow model and an
autoencoder, a 147-class chemical vocabulary, seven benchmark tasks, and
wet-lab-validated binders at a 10.6 % clustered pass rate and 42-fold the
throughput of BindCraft. This is ~1/1900 the size and does a fraction of one of
their tasks, worse.

So "which designs better" is settled and was never the question. The question
is **what is the least information a rule needs**, and the useful framing is
that this rule is roughly RFD4's own inner recycling loop — they recycle at
every diffusion timestep, with a variable pass count — **with everything around
it deleted**. Theirs reads the pair track and the global time while it iterates;
ours reads one hop of a 10 A heavy-atom graph and nothing else. That is the
ablation, and that is the project.

Two things therefore stop being contributions and are recorded as such:

  * **Design performance.** Not attempted, and should not be claimed.
  * **Local-ensemble spread as a readout.** Published twice — PLACER
    (Anishchenko *et al.*, *PNAS* 2025) and RFD4's reproduction of it. The
    downstream programmes (a fitted Potts potential, CDR pre-organisation, the
    binder hypothesis) stay in `docs/claims/` as what regeneration would *buy*,
    and they are strictly downstream of the central claim. Nothing there is
    worth running while the central claim is unsettled.

### BOTH KNOWN DEFECTS ARE NOW FIXED AND THE BAR STILL FAILS BY 2x (22 Nov)

Every number below is on **the same 12 held-out crops and the same damage
windows**, confirmed rather than assumed: `train_growth.score` seeds its window
generator `manual_seed(seed + index)` at `seed = 0` and `geometric_floor.py`
does the same, and the floor read its crop indices straight out of each
checkpoint's `eval_indices`.

    settled, matched crops            fit_all  fit_intact   twist   margin vs floor
    untrained start                     14.76       16.28      --        --
    GEOMETRIC FLOOR (no network)         9.21       10.05      --        --
    g22_random   context free            8.41        9.02   12.8d      1.03
    g24_frozen   context pinned          7.98        8.49   10.3d      1.56
    g25_equivariant  + rotation fix      7.50        8.10    9.2d      1.95
    g26_fullbptt     + truncate 120      9.46       10.17   12.0d     -0.12
    bucket 0 PASS                          --        4.00      --        --

**The rotation fix helped a little.** `lab_rotation = false` removes the 45 % of
the emitted rotation an invariant encoder could not represent. Placement 8.49 ->
8.10 A and **twist 9.2 deg, the lowest in the record** -- the two moving together
is the mechanism, since the defect was in the rotational actuator. But 0.39 A
lands in this arm's own pre-registered 6.5-8.49 bucket: *"report direction only,
and SAY SO rather than quoting the margin."* Honoured.

**The gradient-reach fix made it worse, and refuted its own prediction.**
`truncate = 12 -> 120` fits on the MI355X (3.01 s/update against 2.27) and cost
**1.68 A**: 8.49 -> 10.17 A, which is *above* the 10.05 A floor, so that arm has
**no signal at all**. The note that named truncation *the binding constraint*
called itself *"pre-positioning... it says which rollout hyperparameter to test
first"*; it was tested first and it hurt. Its arithmetic stands, its inference
does not -- a constraint that binds is not necessarily one whose removal helps.
Narrowed in its own body; no `refutes` edge, because the refutation bites an
inference and not the titled measurement.

**`g27_both` IS REGISTERED AND WILL NOT BE RUN.** g26's `>= 8.49` bucket reads
*"the defects were not what was holding it back... should end the arm chain
rather than extend it"*, and bucket 0's clause is *"if it fails, we do not add
terms and re-run."* g27 is the rotation fix plus the truncation change, and the
truncation change is now measured as harmful.

**So: four measured faults have been fixed** -- the translation half of the move
(7 Nov), the context drift (g24), the rotation half (g25), and the crop-selection
and superposition faults in the instruments -- **and the best configuration
places a damaged 12-residue window at 8.10 A where correct is 1-2 A, doing
nothing is 16.28 A and pure geometry is 10.05 A. A local per-residue rule with
this objective does not place a backbone, and the remaining gap is not explained
by any known defect.**
(`docs/claims/fixing-the-actuator-helped-a-little-and-fixing-the-gradient-reach-made-it-worse-than-geometry.md`.)

### Bucket 2, made 23 Nov: helix learned, sheet lost to plain geometry

`scripts/ramachandran_basins.py` on the three readable arms (33291294 g25,
33291295 g24, 33291297 g22), exit 0 each, on the twelve held-out crops each
checkpoint records in its own `eval_indices`, `eval_pdb_ids` verified. Four rows
over the same residues and the same boxes; **read `model` against `floor`**, the
network-free bond-closure-and-sterics optimiser, never against `start`.

    HELIX basin, natively-helical residues    -10d      +0d     +10d
    native                                   1.000    1.000    1.000
    start                                    0.036    0.034    0.065
    GEOMETRIC FLOOR                          0.055    0.068    0.065
    g22_random                               0.073    0.102    0.194
    g24_frozen                               0.018    0.034    0.097   <- CROSSES
    g25_equivariant                          0.218    0.237    0.306

    SHEET basin, natively-sheet residues      -10d      +0d     +10d
    GEOMETRIC FLOOR                          0.085    0.143    0.186
    g22_random                               0.021    0.125    0.136
    g24_frozen                               0.021    0.036    0.051
    g25_equivariant                          0.000    0.089    0.085

Denominators 55-62 helical, 47-59 sheet. The boxes are rectangles where the real
basins are contours, so **no absolute fraction here is "the share of residues in
the helical basin"** -- it belongs to these rectangles. What licenses the reading
is that all four rows share the same boxes, so box error largely cancels in the
difference.

**Helix: a real learned signal, in the best arm only.** `g25_equivariant` sits
3.4-4.7x above the geometric floor at all three widenings. That is the first
direct evidence the rule learned *local conformation* rather than only pushing
atoms toward a centroid -- a placement RMSD cannot show it, since 8.10 A is
compatible with either. `g22` is above the floor but weakly; `g24` crosses it and
nothing is quoted from it, so **the three-arm ordering does not track placement**.

**Sheet: at or below the floor in every arm, at every widening.** Plain geometry
puts *more* residues in the sheet basin than any trained rule does. The rule is
not merely failing to learn sheet -- it displaces residues out of a basin bond
closure and sterics alone would have found.

**The split is measured. The first mechanism offered for it was WRONG and is
withdrawn** -- it said a sheet is non-local because its partner strand is far
away *in sequence*. Sequence distance is not what a residue perceives:
`graph.py:327` selects neighbours by distance over all heavy atoms, and
`rollout.py:497` rebuilds the graph live every step from current coordinates.
Strands sit ~4.8 A apart, so a native sheet partner is already inside the k = 32
neighbourhood. **One hop reaches it, and "more hops" does not follow from this
measurement.**

Three candidates survive, and the first two are separated by one cheap
cross-tabulation of native basin against achieved basin (the torsions are
already computed):

  1. **One mode, over-applied** -- do natively-sheet residues land in the
     *helix* box? Then the rule learned a single local conformation and applies
     it everywhere.
  2. **The floor is trivially good at beta** -- does the floor also dump
     natively-*helical* residues into the sheet box? The beta region is the
     open, extended part of the plot, so a bond-closure-and-sterics optimiser
     tends there by default, and "below the floor on sheet" would say more
     about the floor than the rule.
  3. **Registration, not reach** -- a helix is built from residues inside the
     window, a sheet must be in register with a partner at a specific offset,
     which an 8.10 A placement error destroys even with the partner in view.
     Untouched by the correction, but untestable apart from the placement
     failure itself.

**The cross-tabulation settled 1 and 2** (33303677, 33303679, 33303681, exit 0).
Where natively-SHEET residues went when they missed the sheet box:

    natively-SHEET -> HELIX box       -10d     +0d    +10d
    start                            0.021   0.036   0.068
    GEOMETRIC FLOOR                  0.021   0.054   0.085
    g24_frozen                       0.043   0.036   0.068
    g22_random                       0.106   0.107   0.119
    g25_equivariant                  0.149   0.125   0.169

**Candidate 1 SUPPORTED.** The rule sends natively-sheet residues to the helix
box at 2-7x the floor's rate. Conditional on landing in any favoured region,
g25's helix share is 88/47/52 % against the floor's 17/25/30 %. And the
over-application ordering (g24 none < g22 < g25) is the SAME ordering as
helical success (g24 crosses < g22 0.102 < g25 0.237) -- two quantities, same
order, the same form of corroboration the rotation-fix arm rested on, and the
same weight: three points, one seed each.

**So the rule learned ONE local conformation and applies it regardless of what
the native conformation is.** That is the answer to "why does it not place a
backbone correctly" that no placement number could give.

**Candidate 2 weakened, not dead.** The refusal did not fire, so the floor
converged. It does discriminate (natively-sheet to sheet box 0.085/0.143/0.186
vs natively-helical 0.036/0.119/0.129, sign stable), so its sheet number is not
purely extended-default -- **but the margin narrows to 1.2-1.4x as the boxes
widen, and at both wider settings the floor puts natively-HELICAL residues in
the SHEET box more often than in the helix box.** Quote "every arm is below the
floor on sheet" with that attached.

**DISALLOWED dominates every row** -- model 0.68-0.83, floor 0.71-0.87, the
model better by almost nothing. **Most window residues in every row end at a
phi/psi in no favoured region at all**, and the helix signal lives inside the
minority that lands anywhere real.
(`docs/claims/the-rule-learned-helical-torsions-and-learned-nothing-about-sheet.md`.)

### How the bar came to be set, and the first failure (20 Nov)

The first arm in this project measured against **an absolute threshold fixed
before the run** and against **a measured floor**, from a neutral start with no
secondary structure handed to it. `g22_random` (33249861), 10,000 updates:

    on the same 12 held-out crops            fit_all   fit_intact
    g22_random start (untrained, update 250)   12.38        13.44
    GEOMETRIC FLOOR, random, mean               8.60         9.48
    g22_random SETTLED                          8.41         9.02
    geometric floor, best of 10 restarts        5.68         6.00
    bucket 0 PASS line                             --         4.00

**NO FLOOR-VERSUS-ARM MARGIN IN THIS RECORD IS CURRENTLY QUOTABLE** -- not the
0.46 A below, not `g24_frozen`'s apparent 0.99, not the 1.56 that 8.49 against
the corrected 10.05 would suggest. The floors were re-measured on 21 Nov after
a crop-selection fix (confirmed: the helix start now reads **12.23 A**, the
recorded baseline, to the digit):

    corrected floors              start fit_all/int    floor fit_all/int   best_int
    helix                             12.23 / 13.26       6.20 /  6.73       6.73
    random                            14.76 / 16.28       9.21 / 10.05       5.91

But the floor still picks its own crops, so the random floor's start is
**16.28 fit_intact against the arm's 13.44** -- harder windows, which inflates
the floor and flatters the rule. Before the crop fix the two agreed by accident
(13.09 vs 13.44), which hid it. `geometric_floor.py` is being given the
checkpoint-driven crop selection `context_drift.py` already has.

**And the number that makes this urgent**: the helix floor is **6.20 A fit_all**
while `g20_orient` -- the arm behind this project's headline, on a helix start --
settled at **7.78 A fit_all**. If that holds on matched crops, a network-free
optimiser beats the headline and the 7.78 was at or below the floor: no signal
rather than a small one. Different crops, so a hint, not a finding -- and a CPU
job to settle. The floor (`scripts/geometric_floor.py`) optimises the
window's frames against those two terms only -- no distance to native, no
torsion prior, no fragment library -- using the rule's own degrees of freedom,
so the two search the same structures and differ only in that one of them is
told where native is. It is a valid comparator and that was checked three ways:
same Bunya pool and held-out ids, same start state (11.92/13.09 against the
arm's own 12.38/13.44), and the chain closed to `bond` 0.0204 against the
trained rule's 0.629.

**And the rule is not selecting among valid completions.** The best of ten
random restarts of that same optimiser reaches **6.00 A**, so completions 3 A
better than the rule's output exist, satisfy the same constraints, and are
findable by chance in ten draws. That statement does not depend on where the bar
was put, which makes it the sharper one.

Bucket 0 survived the twist guard because the clause was narrowed *before* this
run to void only the g20 comparisons: a regime marker cannot invalidate a
measurement that is not a comparison. Without that narrowing this arm would have
joined `g19_nomove`, `g21_pool` and `g23_localrot` -- **four consecutive arms
with a placement number voided on twist** -- and the question would still be
open after a fifth 400-minute run.

The registration's own clause applies: *if it fails, we do not add terms and
re-run.* A local rule with this information, this objective and this much
training does not place a backbone.
(`docs/claims/the-rule-beats-bond-closure-and-sterics-by-half-an-angstrom-and-fails-the-absolute-bar.md`.)

### WHY it fails: three mechanisms, confirmed 21 Nov without spending a GPU hour

**1. The trained rule displaces the surviving context by 2.34 A.** Measured
directly on `runs/g22_random/best.pt`, 12 held-out crops, 120 steps
(`scripts/context_drift.py`, jobs 33277250 free / 33277251 frozen, both exit 0):

    g22_random best.pt      context N/CA/C drift   worst atom   O (reconstructed)
    context FREE (as run)               2.3402 A      16.020 A            2.6545
    context FROZEN                      0.0000 A       0.000 A            0.0392

**So the surviving context does not survive**, and the rule is scored against a
frame it is itself destroying -- which is the sharpest possible problem for a
claim about regeneration FROM SURVIVING CONTEXT. It happens because
`growth_objective` called `rollout` with no `frozen` argument; that was
deliberate (whole-structure FAPE was meant to teach "leave the context alone"),
and the measurement says the enforcement fails. `freeze_context` now exists and
drives the drift to exactly 0.0000, so **`[g24_frozen]`'s gate is open and its
second bucket is already satisfied**.

**This claim was inferred badly, retracted, and then confirmed, in one day.**
The morning's 1.20/2.83 A came from decomposing `rmsd` against `rmsd_dmg`, which
is an invalid instrument -- it reads 0.96 A on the frozen run where the true
drift is exactly zero. It was voided at midday on an **untrained** control that
read 0.0000, and that retraction was the second error: an untrained rule's move
heads emit ~0, so it cannot drift and free-versus-frozen is vacuously identical.
**A null that cannot exhibit the effect is not a null.** The direct measurement
on the trained checkpoint is what settled it.
(`docs/claims/the-rule-displaces-the-surviving-context-it-is-supposed-to-read.md`.)

**2. The gradient reaches about a quarter of the journey.** `truncate = 12`
against `steps = 120` in `[base.inputs]`, **unoverridden anywhere in g22's
lineage**. At the 0.3 A cap that is 3.6 A of visible travel against a 13.3 A
start displacement -- 27 %, and
[[the-gradient-window-is-a-third-of-the-journey-the-window-must-travel]]
measured this model-free and named it the binding constraint while the per-step
cap has 3.6x headroom.

**3. Half the move operator is a direction the rule cannot choose.** g22 ran
*"TRANSLATION ONLY: the rotation is left in the lab frame"*, and a lab-frame
rotation is unrepresentable by an invariant encoder: 0.68 A of error on a 1.50 A
move, **45 %**, larger than the translation half that was already fixed.

**Synthesis.** The rule learned the terms with dense local in-window gradients
and not placement: `bond` 4.278 -> 0.629, `clash` 0.0148, while placement landed
0.46 A past what bond closure and sterics alone force. Those two terms are
local, in-window and scored every step; placement has to be measured against a
frame the rule is moving (1), survive truncation (2), and be actuated through a
half-broken rotation (3). **So "this architecture cannot place a backbone" is
NOT established** -- what is established is that this *training setup* cannot,
and all three reasons now have measured magnitudes.
(`docs/claims/the-gradient-reaches-a-quarter-of-the-journey-and-half-the-move-operator-is-unsteerable.md`.)

**ORDER OF WORK.** The drift is measured and the gate is open, so
`[g24_frozen]` is the next arm: one variable against `g22_random`, same neutral
start, same absolute bar, and it changes a real 2.34 A. Then `truncate`, then
`lab_rotation = false` on a non-void arm. **The 4.0 A bar stays where it is and
the failed 9.02 A stands.** Note what g24 cannot settle: freezing could make
placement WORSE, since the rule currently relieves window strain by moving
anchors and would lose that -- which would mean the 9.02 A depended on being
allowed to corrupt the frame, and is a finding either way.

**And the methodological lesson, which cost two wrong claims in one day.** Both
errors were the same error: a superposition fitted on residues whose placement
was the question. It produced `rmsd_dmg` under-reporting placement by 1-2 A, and
then 1.7 A of context drift out of zero. Any number in this project that comes
from a fit over all residues should be assumed to be measuring the fit until
checked against a direct one.

### Where the central claim actually stands

Two tracks, and only one is finished.

    track                        state
    ---------------------------  -------------------------------------------
    inverse folding              DONE, 38.0 % held-out, converged, against a
                                 ~9 % composition background. The architecture
                                 works and can learn from local context.
    regeneration                 PARTIAL AND UNREPLICATED. See below.
    joint sequence + structure   NEVER RUN since the equivariance fix.

**13 Nov was the first capability rather than a bound.** `g20_orient` placed a
damaged 12-residue window at **7.78 A** from its 12.23 A baseline on 12 held-out
crops, with no teacher forcing and no target graph
([[with-no-ceiling-at-all-the-rule-places-a-damaged-window-to-7-8-angstrom]]).
Nine earlier arms without teacher forcing had sat at their own baselines to two
decimal places, so this is a real signal and not a readout artefact.

**That rule did not persist, and 20 Nov found the protocol that does.**
`g20_orient` read at 600 steps is at 16.4–16.9 A, worse than the 12.23 A
untrained baseline ([[the-rule-has-no-attractor-past-its-training-horizon]]).
The same measurement on `g21_pool` — same six crops, same members, same
amplitudes, same `start bond` to two decimals — reads **8.5–9.1 A**, and the
step-120-to-600 change is **0.10 A** against g20's 9.15
([[the-pool-and-length-jitter-stop-the-divergence-past-the-training-horizon]]).
**So the divergence was a training-protocol fault, not an architectural one.**
Still 0 of 48 converged, so this is a bounded basin and not a fixed point, which
is the property this record wanted. Read it as **confounded**: g21's twist is
void, and the horizon-accuracy gate that was pre-registered to license this
comparison is void with it. Length jitter is the likelier of the two causes.

### The three things that decide the central claim

In this order, and nothing downstream matters until they are answered.

  1. **Is 7.78 A real?** No arm in this project has been replicated at a second
     seed, because `seed` also chooses the held-out set, so the one replicate
     attempted measured different proteins
     ([[no-growth-arm-has-been-run-twice-so-no-difference-has-an-error-bar]]). This needs
     `eval_ids` as a config key pinning PDB ids rather than integer indices, and
     one run. It is the cheapest thing in the queue and it gates everything.
  2. **Does the rule hold what it builds? ANSWERED YES on 20 Nov, by an arm
     whose own placement number is void.** `g21_pool`'s primary bucket came back
     at **8.5 A at 600 steps** against g20's 16.9 and a 12.23 baseline, so
     divergence is a protocol problem and not the rule having no way to
     represent "I have arrived"
     ([[the-pool-and-length-jitter-stop-the-divergence-past-the-training-horizon]]).
     What is now needed is an arm that holds its structure *and* can report what
     it built: the pool and the jitter with twist inside the band, which is
     question 1's replicate as well if it also pins `eval_ids`.
  3. **Is 7.78 A better than the prior it starts from?** The damage operator is
     **not noise**: `baseline_coords(..., initial="helix", ...)` discards the
     window's native pose and regrows it in torsion space off the intact flanks
     at ideal (phi, psi, omega). So the start state is an informative prior, and
     the honest question is how much of the 4.45 A of progress is the rule and
     how much is reachable by relaxing an ideal helix against fixed flanks. That
     control has not been run and it should be.

The interpretability payoff — one small shared function that can be ablated
channel by channel, where a pairformer conditioned on a noise level cannot — is
why the answer is worth having. It is not evidence for the claim, and it does
not substitute for the three runs above.

Locality is not a small receptive field. At the measured mean degree of 28–33, a
120-step rollout crosses the molecule many times, so the fixed point depends on
everything. What is local is the **function**, not its reach.
### How it differs from diffusion

    diffusion (RFD4, Chroma, RFdiffusion)   this rule
    ------------------------------------    ---------------------------------
    timestep is an INPUT to every cell      time exists; no cell can read it
    noise is the corruption                 damage is a PRIOR, not noise:
                                            an ideal helix regrown off
                                            the intact flanks
    all-pairs attention each step           one hop per step, every step
    one-step denoising at sampled noise     BPTT through a truncated rollout
    stops because the schedule ends         has no schedule; with a pool and
                                            length jitter it holds 8.5 A to
                                            600 steps without converging --
                                            a bounded basin, 0/48 fixed points.
                                            Without them it diverges to 16.9

Not "no timestep": global time exists and the trajectory has a direction, but no
cell can read it, which is what stops the rule learning the index instead of the
structure. And **not** "must converge to a fixed point" — an exact fixed point is
the property the degenerate identity map has, so an objective that rewards
stopping rewards what four arms did. A bounded basin is physical and
distinguishable from never having moved.

### The arm details behind those numbers

Removing both rollout ceilings costs 1.09 A against `g17_long` at matched budget,
so 7.78 A with no ceiling sits against 6.69 A under two. `twist` settled at
11.24 against g19's 14.26, so the orientation term built on 5 Nov controls the
quantity it was built for. `g19_nomove`'s placement number is void by its own
pre-registration — twist left the 9-12 band — and stands as that control. The
12 held-out crops are the same ones every comparator used, verified from the
checkpoints.

`identity_weight = 0.0` is the config base, so every arm from g9 to g18 had the
sequence half switched off. The last joint arm is `g7_regen`, which predates the
equivariance fix and froze 1.5 A the wrong way. **The joint arm is the test of
the rescoped question that has not been run**: regrowing a window means
regrowing its sequence too, and nothing since the equivariance fix has asked for
both at once.

### What was removed, and why it matters

`native_edges` held the perception graph's neighbour selection at the native
edge set. **Removed 9 Nov**, and five arms went with it (g13, g15, g16, g17,
g18 — deleted from `configs/regeneration.toml`, reproducible at commit
`bd0c7f8`). The reason is not that it was a ceiling: who contacts whom *is* the
structural-interaction topology an ablation would be trying to recover, so
handing it over means the rule never learns it and there is nothing in the
weights to read back. `g14_pairwise` is the only historical arm the config can
still express.

### Next

Reordered 14 Nov by the rescope. The ordering rule is now: **anything that
decides whether the rule can regrow damage comes before anything that uses the
fact that it can.** `rmsd_dmg` is how we know the rule works — not the
deliverable, and not a number to chase on its own.

1. **The replicate arm, with `eval_ids` pinned.** The one run that turns the
   central claim from `open` to supported, and it is the cheapest thing in the
   queue. Note the rename from `eval_indices`: pinning integer **indices** only
   half fixes it, because the pool is `available[:412]` over whatever is on
   disk, so the same index is a different protein on a 954-structure laptop and
   a 23,760-structure Bunya — which is what voided the 10.77 A baseline. **Pin
   PDB ids.** Then move `seed` with the held-out set held fixed.
2. **`g21_pool` (32904055) is READ, its placement number is VOID, and the
   primary bucket still needs a job (20 Nov).** Completed, exit 0, 10,000
   updates, 444.6 min on bun144. Its void clause was *"if `twist` leaves the
   9-12 band"* and settled twist is **13.25** (14.2 then 12.3 on the last two
   held-out evaluations, out of band at 10 of 39, all from update 5500 on). So
   `settled` rmsd_dmg 8.41 A is void -- by exact precedent, since `g19_nomove`
   carried the same clause, settled at 14.26 and had its 8.39 voided while its
   twist reading stood.

   **The reason the void fired is the result.** g21 inherits
   `orientation_weight = 2.5` and adds only `pool_probability = 0.5` and
   `steps_min = 40`, and twist goes most of the way back to the no-term value:

       baseline    --                                 9.6      12.23
       g17_long    no orientation, 10k               14.3       6.69
       g19_nomove  no orientation, 10k              14.26  8.39 (void)
       g20_orient  orientation 2.5, 10k             11.24       7.78
       g21_pool    orientation 2.5 + pool + jitter  13.25  8.41 (void)

   g20's headline was that the term holds twist in the band, with g19 as the
   causal control. **The persistence protocol gives that back.** Guess at the
   mechanism, not more: the pool's guard keeps an end-state only if it beats
   that crop's fresh baseline and ranks by *accuracy*, so twist is not in the
   ranking and an entry can be better on placement and worse on orientation and
   still be kept. Two variables at once, so which of pool or jitter did it is
   unknown -- a recorded departure, not an accident.

   **And the primary bucket is now READ (job 33245103, exit 0, 20 Nov), and it
   is the first bucket -- the best of the four.** The 600-step
   `scripts/regrowth_dispersion.py` reading on `best.pt`, against g20's figures
   from the identical measurement:

       amp deg       g20 RMSF  g20 rmsd_dmg    g21 RMSF  g21 rmsd_dmg
             0          5.098         16.93       3.384          8.51
            15          5.139         16.35       4.085          8.72
            45          6.253         16.41       5.400          9.10

       untrained baseline                                       12.23
       g21 at step 120, the trained horizon (void)               8.41

   Pre-registered first bucket was `<= 9.0` at 600 steps: *"the rule holds its
   structure, the statistical-potential programme is unblocked."* It reads 8.51
   at the noise floor, and **the step-120-to-600 drift is 0.10 A against g20's
   9.15**. Like-for-like was checked and not assumed: same six crops, 8 members,
   same amplitudes, and `start bond` identical to two decimals in both runs.
   **0 of 48 converged in both**, so g21 is still moving at 600 steps -- it is
   moving *without going anywhere*, which is the bounded basin this record
   named as the physical property and distinguished from the identity map.

   **Third bucket does not fire**: settled spread ratios 0.66 / 0.79 / 0.86,
   nothing halved, so the pool did not buy persistence by collapsing the
   distribution. Two qualifications: the bucket asked for spread at step 120 and
   the script prints it at the cap, and g20's denominator *was divergence* by
   its own record, so this is a diverging spread against a bounded one and
   cannot be read as "multiplicity preserved".

   **Confounded, three ways, and the second is a knot rather than a caveat.**
   (i) The checkpoint's twist is void, as pre-registered, which makes this
   confounded and not void. (ii) **The second bucket was the gate on reading
   the first** -- *"more than an Angstrom and the price is too high to read the
   first bucket against g20 at all"* -- and g21's 8.41 is 0.63 A, inside
   tolerance, but void on the twist guard, so the gate cannot be read either
   way. The 8.5 A figure rests on the crops, members, amplitudes and start bond
   matching, not on a horizon-accuracy check, which does not exist. (iii) Of
   the two variables, **`steps_min = 40` is the likelier cause than the pool**:
   drawing the rollout length from [40, 120] removes the privileged step the
   loss is applied at, which is what horizon-dependence *is*. Stop writing this
   as "the pool".
   (`docs/claims/the-pool-and-length-jitter-stop-the-divergence-past-the-training-horizon.md`,
   `docs/claims/the-pool-and-length-jitter-undo-the-orientation-terms-hold-on-twist.md`.)
3. **`g22_random` -- take the helix away.** Pre-registered 14 Nov on Ulban's
   objection that the model should learn to form helices and sheets rather than
   be handed one. Every arm from g1 to g21 ran `initial = "helix"`, so the
   damaged window has always *started* as an ideal helix and the rule has only
   ever been asked to move one -- which makes "it learns secondary structure"
   untestable. Measured cost of `random`: 3.35 A further out, FAPE 87.1 % live,
   bond 5.49 against 4.50, well inside the 36 A reach ceiling
   (`docs/claims/the-start-state-hands-the-rule-its-secondary-structure.md`).
   One variable against `g20_orient`. Two buckets, and the second -- what
   fraction of natively-helical window residues land in the helical
   Ramachandran basin from a uniform start -- is the result to lead with, not
   `rmsd_dmg`. **This replaces the helix-relaxation control**: from a random
   start there is no secondary structure to inherit, so the null needs no
   separate defence.
4. **The joint arm, `identity_weight` on.** Regrowing a window means regrowing
   its sequence, and no arm since the equivariance fix has asked for both at
   once, so the rescoped question has never actually been put to the rule in
   full. Also the only route to side chains in the growth track, which is where
   everything downstream needs them.
5. **The eval-gating fix, two parts**, once 32904055 is done: ungate the
   held-out score from the training step at `scripts/train_growth.py:1327`, and
   make the pool's two new failure paths fall back to a fresh baseline draw
   rather than `continue`
   (`docs/claims/a-skipped-update-silently-skips-its-evaluation.md`).
6. **Nothing in the objective forbids an impossible backbone, and nothing
   cheap will.** `clash` dropped the bonded residue pair whole, so the 15 atom
   pairs at or beyond `CLASH_MIN_SEPARATION` -- the ones phi and psi control --
   were unscored, and a single-residue (phi, psi) scan read flat across the
   whole plane. Narrowing the exemption is now available as `clash_bonded`,
   default off, and **it changes nothing measurable**: those pairs are four or
   more bonds apart precisely because they are far apart, and at Bondi
   heavy-atom radii they never reach contact -- a bonded pair on crystal
   ubiquitin reads exactly 0.0 under the switch at tolerance zero. The
   Ramachandran exclusions are carried largely by hydrogens this representation
   does not have. So a heavy-atom clash term cannot produce the plot at this
   resolution either way
   (`docs/claims/the-clash-term-does-not-see-the-ramachandran-plot.md`), and the
   phi/psi preference has to be **learned** -- which is `g22_random`'s second
   bucket, not a new term. No tabulated Ramachandran potential and no
   electrostatic term: both would supply the preference that bucket exists to
   detect.
7. **The `[environment]` block** in `snapshot()`. A fourth undiagnosed
   per-update rate: 3.2 s/update on mi300x against 0.85 on mi355x.

**Replaced 14-15 Nov, on Ulban's instruction:** the morphogen is now one
secreted chemical **diffusing** over the perception graph, with `diffuse`
taking `graph.neighbours` and `edge_mask` instead of `links`:

    field <- (1 - lambda) * (field + D * (neighbourhood mean - field))  soft-or  secretion
    DIFFUSION_RATE D = 0.5    DEGRADATION lambda = 0.10

Both chain-transported groups are gone; they converged to `decay ** index` and
were a positional encoding. `FIELD_NODE_EXTRA` 20 -> 4, one mechanism rather
than three, no sources and no alive mask required, 12,482 parameters. Verified
end to end on 1UBQ: 33 alive, 33 carrying, 0 outside alive, finite.

**The open choice is closed** -- Ulban chose real diffusion over the relay on 15
Nov, so the field has memory and a pulse travels: twelve hops out on a chain it
reads 3.6e-05 at step 40 with nothing secreting since step 0, where the relay
read exactly zero. Degradation is what keeps the steady state a gradient rather
than a saturated constant, and the chain reach is analytic --
`1/(1-lambda) = (1-D) + D(1/r + r)/2` gives `r = 0.519494` against 0.51949
measured.

**And `lambda` is set by the graph's diameter, not by taste**, which is the new
finding. A kNN graph over a compact protein is small-world: 1UBQ at `k=16` has
mean degree 15.5 and a **diameter of three hops**, so a reach longer than that
leaves a near-constant field. Hop-shell contrast `hop1/hop3`: **1.52x at
lambda=0.02**, **4.32x at 0.10**, **20.5x at 0.30** -- the first says nothing,
the third duplicates one message-passing hop, so 0.10. Unmeasured on anything
but ubiquitin, and a larger protein has a larger diameter.
(`docs/claims/the-emitted-chemical-diffuses-over-the-perception-graph.md`.)
`morphogen = false` in every arm, so nothing is waiting on it.

**And a residue can now see the gradient, not only the concentration (15
Nov).** Ulban asked whether nodes can see the morphogen gradient and follow it.
The circuit already existed -- a message carries the neighbour's concentration
(`model.py:480`) together with `local_direction`, the unit vector to it in the
residue's own frame, and `equivariant_move = true` reads the translation in
that same frame. Measured on a synthetic chemotaxis task on 1UBQ, where the
structure is identical in every example so the field is the only input that
says where the source is, held-out cosine on three unseen sources, two seeds:

    update   concentration only   + the gradient block
       100         +0.652              +0.947
       600         +0.709              +0.960
    parameters     241,814              245,270

So the message function can infer a gradient (0.71 against the 0.00 of a rule
that cannot read direction) and inferring it is much worse than being told.
`morphogen.field_gradient` now supplies `sum_j w_ij (c_j - c_i) u_ij` in each
residue's own frame -- Growing NCA's Sobel pair, on a graph -- for 3,456
parameters. `FIELD_NODE_EXTRA` 4 -> 10. Invariance checked on real geometry at
3.6e-08.

**The field now has four channels, not two (15 Nov).** Two was a *signed pair*
and so declared the field to be electrostatics; four declares nothing, which is
the Growing NCA position -- a signed pair still fits inside four, and so does a
hydrophobic signal, which has no sign and cannot share a pair. `EMIT_CHANNELS`
2 -> 4, `FIELD_NODE_EXTRA` 10 -> 20, parameters 245,270 -> 251,160, node_dim 76,
all 951 tests pass with the dimension guard unchanged because the tests assert
the relation rather than the number.

**And the field now has a job to do: a hanging terminus should be a source
(15 Nov, Ulban).** `growth.py` already listed loop closure as deferred -- *"two
segments that meet are not covalently closed ... left to the bond restraint"* --
and a bond restraint cannot say which way to walk to make a bond that does not
yet exist. A gradient can, which makes this **chemotactic closure** rather than
analytic (CCD/KIC). The chemotaxis probe was almost this experiment already: an
arbitrary source, 0.96 held-out cosine with the gradient block; make the source
a hanging end and it is the premise. It also fixes the initialisation problem
that gates the whole field, because a topologically placed source is
differential from step 0 while a learned one has to bootstrap out of a
saturated flat field. Recommendation is a **given** source, on the Growing NCA
precedent that a seed cell is handed its state. Four objections are written up,
of which two matter: a scalar source says "towards a terminus" and not
"towards *your* terminus" (two ends per run, ten to sixteen runs per crop), and
a source attracts every residue rather than only its partner, so the rule has
to learn to read the field only at a frontier.
(`docs/claims/a-hanging-terminus-should-emit-a-morphogen-so-the-chain-grows-towards-it.md`.)

**Argmap convention, corrected by Ulban 15 Nov: entries are premises, stated as
assertions.** Done. `the-backbone-should-be-grown-sequentially` was restated,
and the nine `question-*.md` nodes were renamed to premise form -- 34 files
rewritten, no broken wikilinks, finding count unchanged at 4. `type: question`
stays in the frontmatter, because that is what gates dependent claims at check
3; only the title and the slug changed.

**BUILT 15 Nov: the polarity source.** Ulban's correction is the design --
*"frame angles place themselves influenced by an N-C gradient"* -- so this is a
**local coordinate system a frame reads its angles against**, not an attractor
pulling residues at a cut end. `morphogen.terminus_emission` secretes 1.0 into
channel 0 at every residue whose N side has no covalent neighbour and channel 1
where the C side has none; `compose_emission` fixes the order, structural
first; `RolloutConfig.terminus_source` gates it, default **off** so arms stay
comparable, and the source is **re-injected every step** because it is a
boundary condition, not an initial one. `TERMINUS_CHANNELS = 2` is an addition
to `LEARNED_EMIT_CHANNELS = 4` rather than a tax on it, so `EMIT_CHANNELS = 6`,
`FIELD_NODE_EXTRA` 20 -> 30, node_dim 86, parameters 251,160 -> 256,920. On
1UBQ at 20 steps the polarity channels span 0.0003-1.0000 with the flag on and
are exactly zero with it off, while the learned channels sit at 0.907 --
saturated and flat, the initialisation problem visible in the same tensor.

**The field is a spatial coordinate, not a positional encoding, and the
earlier reading of this was wrong.** Ulban, 15 Nov: *"two gradients should be
anti-aligned, they're coming from different termini - exactly french flag
style."* Right, and it reframes everything. An opposing pair is not two
independent directions and was never going to fix an orientation; its **ratio**
is the readout, `r = log(c_nward) - log(c_cward)`, a signed position along the
axis joining the sources. So the test is whether `r` tracks the **body axis**
or the **residue index**, with `x` = CA projected on the first-to-last-CA unit
vector and `rho(x, index)` as the control:

    start state         rho(r, index)   rho(r, x)   rho(x, index)   end-to-end
    native                    -0.189      -0.972          +0.241       37.1 A
    12-residue window         -0.319      -0.925          +0.404       37.1 A
    24-residue window         +0.109      -0.970          -0.066       37.1 A
    helix baseline            -1.000      -1.000          +1.000      113.9 A
    random baseline           -0.934      -0.953          +0.871       49.4 A
    extended baseline         -1.000      -1.000          +1.000      273.2 A

**`rho(r, x)` is -0.92 to -1.00 in every row**, so the field faithfully
reports position along the body axis whatever the geometry -- which the retired
module did not, because it reported the index regardless of geometry. What
varies is the control: on a folded structure body axis and sequence axis are
different (0.241), on any torsion walk they are the same (1.000), and there the
field reads as an index because position *is* the index.

**So "don't use a helix baseline" is right as a direction and does not fix
it.** Random only moves the control 1.000 -> 0.871, because any walk with ideal
covalent geometry is extended (49 A against the native 37 A) and every extended
chain is degenerate. **The task is what fixes it**: regeneration keeps the
remainder at its crystal pose, so the control is 0.40 and -0.07 for a 12- and a
24-residue window. The problem is confined to whole-structure growth, already
held to be harder than and different from the goal.

**It also cannot turn yet, and the rotation half is now MEASURED (15 Nov).**
Ulban asked for local rotation. It is one config key -- `lab_rotation = false`
-- and the code already implements both sides, so the work was to measure what
turning it on buys and to re-register the arm. Translation set to exactly zero
so only the emitted rotation moves an atom, then the structure turned 40 deg:

    form                               move     error    ratio
    lab frame (local=False)           1.5014   0.680 A    0.453
    translation local, rotation lab   1.5014   0.680 A    0.453
    both local                        1.5355   6.2e-08    0.000

**0.68 A of error on a 1.50 A move, 45 %, against the translation half's
27 %** -- so the half still switched on is the *bigger* one, which the record
did not know. The middle row is the current base and is identical to the
unfixed form: `equivariant_move` touches only the translation, and the two
halves are independent. Pinned as
`test_a_lab_frame_rotation_is_not_equivariant_either`.

## 24 Nov: THE PORT RUNS, and it moves the window further and faster than any arm

Full account, with every caveat:
`docs/claims/the-published-rule-ported-verbatim-moves-the-window-six-angstrom-in-250-updates.md`.
`src/aanca/egnca.py`, `scripts/train_egnca.py`, `configs/egnca.toml`,
`tests/test_egnca.py` (26 tests, each with its crippling demonstrated).
**5,328 parameters** (5,329 before 24 Nov, when `phi_x`'s output bias went to
match the authors' `bias=False`) -- Gala's own widths, 6.6 % above the rounded 5K,
against `AANCARule`'s 229,588. Suite **1028 passed, 0 failed**.

    update  total  anchor  window  rmsd_dmg  (fit_intact, start)   n  diverged
       250  6.075   2.960   3.115     2.501   (2.629,     8.774)   15         0
       500  4.240   1.769   2.471     2.194   (2.302,     7.203)   11         4
       750  3.769   1.676   2.093     2.140   (2.223,     5.402)    7         8

**What is real: 8.77 -> 2.63 A `fit_intact` in 250 updates, 15 crops, zero
divergences** -- a 6.1 A improvement against its own start, where `g25` managed
5.03 A over **10,000** updates with 43x the parameters. The metric is the
project's own `fape.backbone_rmsd_on` ("CA RMSD read off `read`, superposed on
`superpose`"), called with the same two superpositions every arm uses, so this
is the same quantity and not a new one. The carrier keeps each residue's native
orientation, which cannot flatter a CA-only metric.

**Why NO absolute number here may sit beside an arm's.** It ran on the
**laptop** pool -- 954 structures against Bunya's 23,760, so a different 416
proteins and the same crop index is a different protein. The start distance
proves it: **8.77 A here against 12-16 A on Bunya.** Easier crops, and the
standing project rule forbids the comparison. Separately, `native_edges = true`
means the contact graph is **given**, which is the task statement since 23 Nov
but is not what `g25` was doing.

**And rows 500 and 750 are survivorship, not progress.** `start` falls
8.77 -> 7.20 -> 5.40 and the start state cannot depend on the weights, so what
moved is which crops were averaged -- the hard ones went non-finite and left the
mean. **Eight of fifteen gone by 750.** The `diverged` column was added before
the table was read, which is why this was caught rather than published.

**Next, in order:** stabilise (lower `lr` from 1e-3 or tighten `clip` from 1.0;
the published stabilisers are weight decay and gradient clipping, and this rule
has no step cap by design -- **this is making the recipe run, not adding an
arm**); then re-run on **Bunya**, where every comparator lives; then build the
readout nothing has: **persistence past the training horizon**, which is the
published rule's headline claim (damage at t=24, 1,000 further steps, *"can
maintain the target state after any number of time steps t > 15"*). The pool
trains toward it and no readout measures it.

**Departures from the published method, all recorded in the node:** we have
anchors and the published task has none; the loss omits context x context; their
Gaussian-noise batch half is not ported; `phi_x` starts at gain 1e-3, which the
paper does not state and which is *necessary* at protein scale (a neighbour
difference is ~10 A, not unit scale, and default init overflows a 20-step
rollout before training); `h' = phi_h(h, m)` is non-residual as the claim node
records it, which the paper does not settle; and there are no edge attributes.

**Two inconsistencies created and named:** `pairwise_window_weight` now
defaults to 0.0 in `train_growth.py` and 1.0 in `train_egnca.py` -- deliberate
in both and confusing together; and `FixedNeighbours`' docstring guarantee
about recomputing distances is **vacuous** for a rule with no edge features.

**Metrics absent rather than zeroed**, with a test asserting the absence:
`twist`, `fape`, `bond`, `clash`, chi, `identity`, `recovery`, `alive`,
`completion`, `reach`. Each would be handed the carrier's native orientation and
read near-perfect.

---

## 24 Nov: our rule is NOT E(n)-GNCA, which is why yesterday was hard

Ulban: *"this should be a simple task, just replicate e(n) graph nca on
proteins."* He is right, and the reason is sharper than overcomplication.
**Yesterday I was trying to turn our rule into the published one by setting
config keys. It cannot be done, and not because of sizes.**

    what it emits   Gala: ONE SCALAR per neighbour    ours: axis-angle + translation
    how it moves    x_i += sum (x_i - x_j) phi(m_ij)  ours: rigid_relax, in the
                                                      residue's N-CA-C basis
    frames          NONE                              frame_head, every step
    parameters      ~5,000                            229,588

`rollout.step_once` moves coordinates **only** through `growth.rigid_relax`
(line ~614), which is frame-based, and the rule has a `frame_head`. Gala's rule
has no frames anywhere: `phi_x` emits a scalar and the coordinate update is a
mean of neighbour-difference vectors.

**Every problem that consumed 23 Nov is downstream of having frames** -- the
lab-versus-local rotation convention, frame drift, blinding inside the
neighbour selection, and whether `align` measures anything at all. A frameless
rule has nothing to express a bearing *in*, so none of those questions arise.

**So two decisions I put to Ulban dissolve rather than needing answers:** there
is no rotation head to choose a convention for, and the 17,552-parameter floor
was a fact about **our** four heads at `Linear(node_dim + hidden_dim, 64)` over
a 56-channel featuriser, not about the published rule.

**The simple task is simpler than what I was doing.** Not a config section on
`AANCARule` -- a new frameless module implementing the four published lines, in
roughly a hundred of them, reusing the project's graph builder, damage operator,
crops and the metrics that do not assume frames. In flight now.

**One limit, recorded once rather than papered over: the published rule places
points and produces no residue orientation.** So it answers *"can a local rule
realise coordinates for a given contact graph"* -- the task Ulban chose on
23 Nov -- and not yet *"can it rebuild a backbone"*. `twist` cannot exist for
it, being a bonded pair's relative rotation, so it is left out rather than fed
something meaningless.

---

## STOPPED: the code-server session expired at ~17:50 AEST, 23 Nov

Ulban asked me to work autonomously until it expired, and it has. The tab's
URL was unchanged (`bun148/16624`) but every `vscode-remote-resource` fetch
returned "Failed to fetch", and a reload redirected to
`iam.rcc.uq.edu.au/auth/realms/bunya/protocol/openid-connect/auth`. That path
is the **start** of the OIDC flow, which is ordinary expiry rather than the AAF
broker fault that lands on `/broker/<alias>/endpoint?code=...`. **Not signed in
on his behalf.** The interactive job 33303464 had been up 7:50 when last seen.
Reconnect from `https://onbunya.rcc.uq.edu.au/pun/sys/dashboard`; "Limited
Login" is the button that routes around an AAF outage if the normal one fails.

### READ FRESH 24 Nov, all three complete, and the prediction they "confirm" was vacuous

Bunya reconnected (`bun149:43652`) and all three logs read in full at exit 0 --
so the 19-byte reads *were* the dying session, as suspected, and the jobs ran
through. The `mean` row's `align`:

    g21_pool      0.212    need 16.36   start exceeds window 12/12
    g22_random    0.220    need 16.86   start exceeds window 12/12
    g26_fullbptt  0.286    need 12.45   start exceeds window  0/12

**All three land inside the registered 0.15-0.40 band, and that settles
nothing, because the band contains the null.** The convention-matched null is
**+0.206**. `g21` at 0.212 and `g22` at 0.220 are *at* it, and both sit inside
the pre-registered −0.10 to +0.25 null band, which is the architectural-NO
bucket. Only `g26` at 0.286 clears it, barely.

**So the fault is mine and it is in the prediction, not the measurement.** A
band of 0.15-0.40 whose lower half straddles a +0.206 null cannot be confirmed
by a reading of 0.212: the refutation clause (anything under 0.15) was the only
part of it that could ever have fired. **A prediction interval that includes
the null is not a test**, and three arms landing in it is three arms' worth of
GPU time that distinguishes nothing. Any future band on `align` must exclude
+0.206 before it is registered.

**And `g26` is not comparable to the other two anyway.** Its crops are easier
by the readout's own diagnostic -- `need` 12.45 against 16.36/16.86, and
**0/12** crops whose start distance exceeds the window against **12/12** for
both others. Whatever its 0.286 means, it is not "the same measurement, higher
number", so the one arm that clears the null is the one measured on a different
set. Not chased further; recorded so it is not later quoted as the clear case.

These three were never touched by the `carries_identity` blinding, which hit
the native-edge arms (`g13`/`g15`/`g17`/`g18`), so unlike those they need no
re-run.

### Three readouts were in flight and their results should be there

`g21_pool` 33322914, `g22_random` 33322915, `g26_fullbptt` 33322919 -- `align`
on the three remaining `lab_rotation = True` arms, submitted ~17:12. They are
slow for structural reasons (a sample pool, length jitter, and `truncate 120`
respectively). **SLURM jobs are independent of the code-server job, so they
will have continued**; their logs are `logs/aanca-cpu-<id>.out` and the number
is the `align` column of the `mean` row. Shortly before the session died those
logs read 19 bytes where they had previously held full headers -- that is
almost certainly the dying session returning junk rather than the jobs
restarting, so **read them fresh before concluding anything about them**.

Each is a further test of the weakened rotation trend: all three are
`lab_rotation = True`, so the trend predicts 0.15-0.40 for each, and any of
them under 0.15 is the refutation clause I registered.

### Four readouts need re-running, because they were blinded

`g13_natedge`, `g15_both`, `g17_long`, `g18_seed1` with `--native-edges`, now
that the `carries_identity` fix is in. Their withdrawn values were 0.312,
0.159, 0.384 and -0.106.

### Also re-measure `need` with the corrected readout

Every earlier log's start distance is the pose entering the **last gradient
window**, not the start, so the "median 10.95 A" and the "10 of 12 crops beyond
the window" line are both wrong as printed. `g25_equivariant` and
`g28_ceil_local`, both perceptions, is the cheap way to get the true figures
and a properly paired `align`.

### The local tree is committed and the suite is green

Everything from the three agents is in: `native_edges` restored as a config
key, `pairwise_window_weight` added as a **separate** weight with the resolved
namespace of all seven arms diffed to prove no existing objective moved,
`hidden_dim`/`message_dim` surfaced, and the `carries_identity` fix with a test
that a falsy argument does not silently blind.

---

## THE DAY'S RESULT, as it stands after the out-of-sample test failed

**Two corrections to what I wrote an hour earlier, both against me.**

**1. The rotation-convention hypothesis made a prediction on five unread arms
and the discriminating one failed.** `g23_localrot` inherits `g20_orient` and
flips `lab_rotation` alone; `g20` reads 0.329 and I predicted `g23` under 0.15.
It reads **0.207**. `g24_frozen` confirmed its HIGH prediction at 0.232. So the
direction is right and the level is not, and the table is a **gradient, not a
dichotomy**:

    lab TRUE    g17 0.384  g14 0.367  g20 0.329  g13 0.312  g19 0.293
                g24 0.232  g15 0.159
    lab FALSE   g23 0.207  g25 0.122  g28 0.036

The `False` arms hold the bottom but overlap the `True` ones -- `g15` 0.159 is
below `g23` 0.207. **The conjugated rotation lowers `align` by about 0.12 on
one variable and does not account for `g28`'s 0.036.** My refutation clause was
"`g23` above 0.25", which 0.207 does not cross, so by the letter the hypothesis
survives; by the prediction I actually made it is wrong, and the letter is not
the part that matters.

**`g28`'s 0.036 is therefore still unexplained** and is the outlier rather than
the representative of a class. It is the only arm with `pairwise 0` **and**
`orientation 0` **and** teacher forcing **and** the local rotation -- no
geometric term shaped its window beyond bond and clash. Leading candidate,
checkable, not a conclusion.

**2. Closing the capacity question YES broke my own pre-registered bucket, and
it is reverted to `open`.** The 0.25-0.50 bucket says in its own words
*"partial, direction only ... does not close the question either way"*, and
**every arm that aims at all lands in it** -- 0.159 to 0.384 across nine arms,
none reaching the registered 0.50. What is established is that under teacher
forcing the architecture emits a bearing **a third of the way** to the 0.96 it
reaches on a handed gradient. That is a real and new result; it is not a YES.

`g21_pool`, `g22_random` and `g26_fullbptt` are still running and are all
`lab_rotation = True`, so each is a further test of the weakened trend.

## The earlier reading, kept as the record: the rotation convention as a binding constraint

**Supersedes both the capacity NO recorded this morning and the native-edge
attribution recorded this afternoon.** Read
`docs/claims/teacher-forcing-a-sound-actuator-leaves-the-bearing-at-zero.md`
first; the gating question
`the-architecture-can-place-residues-under-some-supervision` is now
**supported**.

`align` read on eight arms, all on the same twelve crop indices:

    lab_rotation = TRUE    g17 0.384  g14 0.367  g20 0.329  g13 0.312
                           g19 0.293  g15 0.159
    lab_rotation = FALSE   g25 0.122  g28 0.036

**Nothing else sorts the table** -- not the edge set (varies within the upper
group), not teacher forcing (varies within it), not the orientation term, not
training length. `g14_pairwise` is `g28` with the convention flipped and
little else -- same teacher, same live edges, same 2,000 updates, same crops --
and reads **+0.367 against 0.036**, a prediction committed (`e3aceca`) before
the number was read.

**The instrument was re-derived from the code and CLEARED.** `rigid_relax`
maps the translation with `shift = frame @ shift` and adds it in lab
coordinates in **both** cases; `lab_rotation` touches only `rot`, through
`rot = frame @ rot @ frame.T`. The readout does the same single mapping, and
both take `frame` from the same coordinates -- `rollout.py:613` records the
pre-move state and `rigid_relax` is called on the next line with that object.
So no mismatch, either setting, and the split belongs to the rules.

**The mechanism.** Conjugation makes *both* heads' outputs frame-relative, and
the frame is the accumulated product of every rotation the residue has already
emitted, so the same axis-angle means something different each step and a
bearing in that basis must be re-derived against a moving target.
`rigid_relax`'s docstring already recorded the corollary: the identity break's
amplitude **trebles** when the rotation is local (16.6/17.6 against 50.2/53.9).
Twist does not refute this -- twist is a *relative* quantity for bonded pairs,
so `g25` can hold 8.8 degrees while every absolute frame drifts. I said twist
refuted it; it does not.

**So a mathematically correct fix was a practical regression.** The
representability argument in
`the-emitted-move-was-applied-in-the-lab-frame-and-perception-is-invariant`
stands and is pinned by tests; the *inference* that the lab-frame application
held these arms back is undercut. That node is qualified accordingly.

**The port keeps the rotation head at `lab_rotation = true`, and my first
recommendation here was too simple.** I wrote that it should drop the head
entirely, as Gala's rule has none. That is right about their task and
under-specifies ours: **a point cloud has no orientation and a backbone does**
-- `twist`, the project's primary geometry metric, is a bonded pair's relative
rotation, a quantity their task does not contain. A rule with no rotation head
can place CAs and cannot orient residues. So the port uses the convention six
arms demonstrably aim under, which is an existing setting rather than new
machinery.

The alternative is a different shape of project: predict inter-residue geometry
locally and recover coordinates with a separate global solve, i.e. Chroma's
predict-then-solve, already in the map. That would let the rotation head go at
the cost of no longer being one local rule with no global coordinator -- which
is the thesis. **Worth deciding before the port is built on either
assumption.** Two
further port facts from the schema work: `native_edges` is now a config key
again (recorded in checkpoints, warm-start guarded, the retirement banner
rewritten and the test inverted to assert expressibility *and*
`move_weight == 1.0`, so the restoration is never read as vindicating 6.69);
and **"small network" has no setting behind it** -- `AANCARule` is built from
its own defaults at 229,588 parameters and `build_schema` has no width or depth
key, so the port as specified cannot be launched today without adding one. That
gap was not in my spec.

**Also outstanding:** `native_edge_selection` in `src/aanca/growth.py` and
`native_selection` in `scripts/ceiling_readout.py` are now two copies of one
function whose entire point is "nothing differs but the coordinates" -- exactly
where a silent divergence hides. Consolidation is routed to the agent that owns
the readout, along with three readout tests that now fail *by design*: the
refusal machinery was correct only while `native_edges` was absent from the
schema.

---

## THE BEARING EXISTS, WITH THE NATIVE EDGE SET (23 Nov, jobs 33320676/77/78)

Full account:
`docs/claims/training-on-the-native-edge-set-is-what-produces-a-bearing.md`.

    arm            edge set  teacher  upd      align   95% CI            neg
    g17_long       NATIVE     yes    10000   +0.384  [+0.300, +0.468]    0/11
    g13_natedge    NATIVE     yes      750   +0.312  [+0.149, +0.475]    2/11
    g15_both       NATIVE     yes     1750   +0.159  [-0.026, +0.344]    4/11
    g25_equivariant  live     no     10000   +0.122  [-0.002, +0.246]    1/11
    g28_ceil_local   live     yes     2000   +0.036  [-0.043, +0.114]    6/12

**`g17_long`'s entire CI sits above the pre-registered null band and every one
of its crops is positive**, where `g28` has six of twelve negative. Bucket:
0.25-0.50, **direction only** -- its own wording is adopted, so the direction
is the result and **the magnitude is not**. 0.384 is a third of the 0.96 the
same architecture reaches on a handed gradient.

**This is the unambiguous branch.** Holding native edges at *measurement* time
changed nothing, which was registered as uninterpretable because those weights
never trained on edges they did not see. These four arms **did** train on them.

**`g28` is the control that nearly reduces it to one variable**: teacher-forced,
identity off, fixed actuator, live edges -> 0.036. So teacher forcing alone
produces no bearing, and the edge set is what differs. Not literally one
variable -- `g13`/`g15`/`g17` carry `--lab-rotation`, the **broken** actuator,
plus more updates and `pairwise 0.01`. **The broken-actuator arms with native
edges aim 5-10x better than the fixed-actuator arm with live edges**, so the
actuator was not the binding constraint it was taken for.

**Length alone is not it.** `g15` -> `g17` is the same settings at 1,750 vs
10,000 updates: +0.159 -> +0.384. `g25` ran the same 10,000 updates on live
edges and reads +0.122 with its CI crossing zero.

**This does not reopen the capacity question -- it confirms its scoping.** The
NO was written for *invariant perception over an error-derived neighbourhood*,
and that scope was fixed before this was measured. Change the neighbourhood and
the architecture aims.

**Every number here is a ceiling twice over** (teacher-forced, graph given), so
no `rmsd_dmg` from them is a regeneration result.

**The five arms share the same twelve crop indices**, verified from the
checkpoints, which is what makes a cross-arm `align` comparison legitimate.

**`g18_seed1` read -0.106 and it is NOT a replicate -- I recorded it as one and
that was wrong.** `seed` does two jobs: it seeds initialisation *and chooses the
split*, so `g18`'s held-out set is **disjoint** from `g15`'s. Its -0.106 is a
measurement of different proteins and bounds nothing about `g15` either way.
**So there is still no error bar on anything**, `g17` included; the only CIs
available are within-arm across correlated crops and say nothing about seed
variation. `g13` +0.312 vs `g15` +0.159, intervals overlapping, is the standing
warning that differences at this scale may not survive a replicate.

**`g17`'s twist is 14.3 degrees**, outside the band, so its *placement* number
carries a regime marker -- but the pre-registered clause says a regime marker
does not void `align`, which is not a cross-regime placement comparison.

**A gap in the record worth closing, and now running (33321241/42/43):**
`g20_orient` places a damaged window at **7.78 A with NO ceilings at all** --
no teacher forcing, no native edges -- and `g19_nomove` at 8.39, both over
10,000 updates, and **neither has ever had `align` read**. Those, plus
`g14_pairwise` (teacher-forced, live edges, 2k), complete the picture. Note
also that `g20`'s 7.78 is `rmsd_dmg` while `g25`'s 8.10 is
`rmsd_dmg_fit_intact`, and the two differ by ~0.6 A on the same checkpoint, so
**"g25 is the best arm" may be an artefact of comparing two conventions** --
worth settling before either is quoted again.

---

## The objective, measured from g25's own curve (23 Nov) -- read this before building the port

`runs/g25_equivariant/history.json`, 40 evaluations over **10,000 updates**,
weights resolved through `config.resolve`. Full account:
`docs/claims/the-clamp-the-project-tuned-governs-two-percent-of-the-objective.md`.

    weighted contribution       u=250     u=10000    of total
    pairwise (anchor)           0.695      0.241      44 % -> 38 %
    orientation                 0.298      0.238      19 % -> 37 %
    bond                        0.518      0.125      32 % -> 20 %
    clash                       0.068      0.020       4 % ->  3 %
    FAPE                        0.0153     0.0136      1 % ->  2 %
    TOTAL                       1.5938     0.6375

**Three things this changes.**

1. **The FAPE clamp governs 1-2 % of the objective and does not move** across
   ten thousand updates. The clamp argument is about where the *gradient* sits,
   not the loss, so this does not refute it -- but any account of these arms
   that treats FAPE as the placement signal is describing 2 % of the loss.
2. **Difference 1 was mis-stated in the rigidity node.** The all-pairs loss is
   not missing: the unclamped pairwise term is the **largest single term** at
   both ends of training, at weight 0.01, because its raw magnitude is 24-70
   A^2. What is missing is its **pair set** -- window-to-anchor only.
3. **`pair_window` never improves**: 22.2 -> 23.38 A^2, no trend over the whole
   run. The window's internal shape is the one quantity with no progress, and
   it is exactly the half left unweighted. The full-pair-set decision makes the
   port the first arm to put a gradient on it.

**And the result that should steer the port.** `rmsd_dmg_fit_intact` fell
**13.13 -> 8.10 A** (16.28 A is doing nothing) while `align` reads 0.141,
inside the null band. **Placement improved five angstrom with no bearing.**
That is not a contradiction: Gala's update is
`x_i += mean_j (x_i - x_j) * phi_x(m_ij)`, a **distance-driven relaxation** in
which nothing aims. `align` asks a Growing-NCA question -- does the move point
at where the residue belongs -- which presupposes the cell knows its address.
So `align` may be the wrong instrument for a realise-coordinates task. The
capacity NO stands exactly as measured and scoped (the architecture cannot be
*taught to aim*); what is now in question is whether aiming is the capacity
this task needs, and the 5 A gain at `align` 0.141 says it is not the only
route.

**Two things not to overclaim**, both registered in the node: `pair_anchor`
falling is close to a *restatement* of placement improving rather than
independent evidence that the term caused it; and loss share is not gradient
share, which is the entire content of the clamp argument -- nothing has
measured per-term gradient norms.

---

## The native-edge readout: a clean null, and the free-lunch version is dead

Jobs 33319941/42/43/62, exit 0, both perceptions on each of two checkpoints.
`align` means over the twelve held-out crops:

    checkpoint            live k-NN edges    NATIVE edges
    g28_ceil_local             0.036            0.038
    g25_equivariant            0.141            0.208

`g28`'s live run **reproduces the recorded +0.036 exactly, per crop as well as
in the mean**, which is what makes the rest readable. Neither arm leaves the
-0.10 to +0.25 null band, and `g25`'s 0.208 sits on the +0.206
convention-matched null almost exactly.

**So the bearing is not sitting in the native neighbourhood waiting to be
read.** That kills the free-lunch form of the edge-set hypothesis. It was
pre-registered as the ambiguous branch and **closes nothing**: neither set of
weights ever trained on edges it did not see, so "cannot use them" and "never
learned to use them" are indistinguishable from here. The unambiguous version
is training on the native edge set, which is now the task statement.

**A new number, and not a small one: `g25_equivariant`, the best arm at
8.10 A, has `align` 0.141** -- inside the null band, never read before. The
best free-running arm has no more of a bearing than the teacher-forced one.
Independent corroboration of the capacity NO, not a separate finding.

**One instrument defect, found by reading `need` instead of `align`.** The two
runs of the same checkpoint are nearly paired, not exactly paired: the window's
start distance moves, 15.90 -> 16.14 A on `g25` and 12.34 -> 12.28 A on `g28`,
though only the edge set was meant to change -- most likely because building
the native selection draws on the same generator and shifts the RNG stream,
and `load_crop` re-crops on every visit by design. `g28`'s null survives it;
**`g25`'s 0.141 -> 0.208 must NOT be reported as a rise**, being the same order
as that noise. Fix the pairing before the flag is used again.

Two guards were found silently broken on the way here, and both now fire,
proven by probe rather than by argument: the readout was **ignoring recorded
settings the schema no longer has** (a doctored checkpoint carrying
`native_edges = True` printed a full table at exit 0 under live perception --
precisely the g13 failure mode), and the argmap's **"Broken wikilinks" check
read only edge links**, so a prose link pointing at nothing was invisible to a
section of that name. An audit found **one rotten prose link across 94 notes**
(a memory-file slug, a separate namespace, written into a claim node), so the
map was not rotten; the hole was that nothing would have said if it were.
Suite: 974 passed, confirmed independently of the agent that wrote the tests.

---

## THE TASK, decided 23 Nov: realise coordinates for a given contact graph

**Ulban chose realise-coordinates over discover-topology.** Read
`docs/claims/the-task-is-to-realise-coordinates-for-a-given-contact-graph.md`
before anything else; it is the most consequential decision in the record and
it changes the meaning of several existing nodes without changing any fact in
them.

The short form: in Gala's task the target graph is an **input**, so the native
edge set is the **task statement and not a leak**. Consequences, in order of
how much they change:

  * **The 9 Nov `native_edges` retirement protected the discarded payoff** and
    `tests/test_config.py::test_the_retired_arms_can_no_longer_be_expressed`
    now enforces a constraint from a task we are not mapping. The setting
    should come back as the task statement. **Not yet done** -- it is a schema
    change plus that test, and an agent is mid-flight in `scripts/` and
    `tests/`, so it waits rather than racing.
  * **`the-perception-graph-is-rebuilt-from-where-the-residue-wrongly-is`
    changes meaning without changing a fact.** The k-NN-of-live-coordinates
    finding stands exactly as measured; it stops being a defect and becomes a
    departure from the task statement. The project was solving a harder problem
    than it meant to.
  * **The grid node's "two of the three, not three" is reversed**: under this
    task the context supplies the determinate neighbourhood too, by definition.

**The one arm this specifies, which has never been run**, because every
native-edge arm was teacher-forced:

    native edge set            task statement, not a ceiling
    move_weight = 0            no teacher
    all-pairs distance loss    unclamped, FULL pair set (decided 23 Nov)
    ~15-25 steps, FULL BPTT    shorter and fully differentiated
    replay pool                the persistence trick, as published
    no 0.3 A step cap
    small network              5K succeeded; ours is 229,588

**LEG 1 RUNS FIRST, AND IT NEVER HAS.** Pre-registered in
`docs/claims/the-port-must-reproduce-the-published-result-on-point-clouds-before-it-is-run-on-proteins.md`.
A "straightforward mapping" is two claims -- that our implementation
reproduces the published result on the PUBLISHED substrate, and that it
transfers to proteins -- and **every arm here has tested the second while
assuming the first.** Nothing in the record shows this codebase morphing a
Gaussian cloud into a torus. So no protein failure has ever been able to
separate "proteins are harder" from "our rollout, loss or graph does not do
what theirs does", and with several settings moving at once it would separate
them even less. Leg 1 needs no protein data, no GPU and no new science: 5K
parameters, 256 nodes, CPU, pass/fail taken from the authors' own claim
(8 targets, attractor held 1000 steps past a 15-25 step horizon, regenerating
after damage). The sharp part to reproduce is **stability past the horizon**,
which is what the replay pool is for.

Two inversions in there, both from the published method rather than from a
result here: the rollout gets **shorter**, not longer (`g26_fullbptt` raised
truncation to 120 over 120 steps with the cap still on, so it tested neither
the short rollout nor the cap), and the network gets **smaller**. It changes
several settings at once deliberately -- a replication target, not an ablation.

---

## DIRECTION, 23 Nov: replicate the published rule, do not add arms

**Ulban: "the less arms the better tbh -- this should be a fairly
straightforward mapping of e(n) graph nca and growing nca to proteins."** This
supersedes the habit the arm chain was built on and should be read before
proposing any further experiment.

The arm count is the symptom. `Gala 2024` succeeds at our pattern-formation
task with **5K parameters**, 8 targets, 256 to 2503 nodes, no anchors at all.
Ours has **229,588** and fails. Twenty-eight arms have varied
`orientation_weight`, `identity_weight`, lab versus local rotation,
`freeze_context`, `truncate`, `move_weight`, the pool and the seed -- and
**none of those is one of the three measurable differences from the rule that
works**, which `placing-a-node-from-local-distances-needs-a-globally-rigid-neighbourhood`
has tabulated all along:

    1  loss          all-pairs distance MSE, which its authors call NECESSARY
                     to identify the target uniquely
                     -- ours: FAPE clamped at 10 A, plus 0.01 on window-anchor
                        pairs only, with the window starting ~13.3 A out
    2  graph         taken from the TARGET
                     -- ours: rebuilt from the live (wrong) coordinates
    3  dynamics      no step cap, no truncated window; stability from weight
                     decay and gradient clipping; BPTT over 15-25 steps with a
                     replay pool
                     -- ours: 0.3 A cap and truncate 12

Difference 2 was closed once, in `g13`/`g15`/`g17`, and moved the number
12.23 -> 11.42 -> 10.24 within its own era. **It did NOT produce a comparable
best: every native-edge arm ran `--move-weight 1.0`**, so those are
teacher-forced ceilings with the graph given as well, and `g17_long`'s 6.69 A
must never be set beside `g25`'s free-running 8.10 A. I made exactly that
comparison twice today before reading the recorded command lines; it is
corrected in both nodes. Difference 1 is closed to about half. Difference 3 has never
been closed at all, and `g26_fullbptt` only raised `truncate` while leaving the
cap in place.

**The methodological point, stated so it is not relitigated per arm: you
cannot ablate toward success.** One-variable discipline is correct when
ablating *from* something that works, and that is exactly what the project does
not have. A faithful port changes several settings at once and is justified for
that reason -- it is a replication target, not an ablation. Replicate first,
then ablate from a working baseline.

**And "is it a leak?" depends on which task is being mapped.** In Gala's
pattern formation the target graph is an **input**: the task is "realise
coordinates for this graph", not "discover the graph". Mapped to proteins that
is contact-map-to-coordinates, which is legitimate, is what `g13`/`g15`/`g17`
were, and has a protein-scale precedent in Chroma's predict-then-solve. The
9 Nov retirement is sound only for the *other* payoff, where the rule is meant
to discover the topology -- a strictly harder task than the published one, and
not one its result licenses any expectation about. **Which of the two the
project is for is the open decision, and it is worth more than any arm.**

---

## The native edge set: readout only, training stays retired (decided 23 Nov)

**Ulban's call, 23 Nov: measure the edge set at readout time; do not put a
native-edge arm back in the schema.** The 9 Nov retirement stands exactly as
written -- training on the native edge set hands over the structural
interaction topology, so those weights can carry the claim and never the
payoff, and `tests/test_config.py::test_the_retired_arms_can_no_longer_be_expressed`
keeps the setting unexpressible.

What is being measured instead is a **readout-only diagnostic**: a
`--native-edges` flag on `scripts/ceiling_readout.py` that holds the rollout's
neighbour *selection* at the edge set computed from the native coordinates,
leaving weights, steps, damage and crops identical, so running a checkpoint
with and without it is a one-variable comparison. This is the project's own
convention -- run settings are config keys, probe scripts keep their flags --
and the machinery already exists and is validated: `fixed_neighbours`, threaded
through `rollout.py` (428, 787) into `torch_graph.py` (789, consumed at 806 via
`FixedNeighbours.checked`, which validates shape, dtype, device and index
range).

**What it can and cannot settle, registered before the number exists.** A
*jump* in `align` under native edges is conclusive: it would mean the bearing
was recoverable from the neighbourhood all along and the k-NN selection was
what withheld it. A *null* is ambiguous and must not be read as closing
anything, because these weights never trained on edges they did not see -- so
the unambiguous version needs training with native edges, which is the thing
that stays retired. The asymmetry is the price of not re-introducing the leak,
and it is accepted knowingly.

Order: `g25_equivariant` and `g28_ceil_local` first, both ways, because they
are current-generation and `g28` is the arm the capacity NO was read off.
Then `g13_natedge`, `g15_both`, `g17_long` on the cluster, where the question is
the one never asked of them -- **`align` was never read on any native-edge
arm**, only placement. Those three carry `args` with a key the schema no longer
has, so before any number from them is believed, confirm the loader does not
silently drop it; a probe that appeared to use a setting and did not has
already cost this project one retraction.

---

## Why the objective is not an all-pairs distance loss (asked 23 Nov)

It partly is, and the part that is missing is missing on purpose.
`pairwise_distance_restraint` in the losses module is an **unclamped CA-CA
distance error**, written precisely because FAPE clamps at 10 A and `clamp_max`
is exactly flat above it, while the damaged window starts ~13.3 A out -- so
before a single update the placement signal is a constant. It is the published
automaton's all-pairs MSE *restricted to the pairs that carry placement
information*, and that restriction has three parts:

  * **Window-to-ANCHOR pairs are weighted.** One end sits at its crystal pose,
    so the distance to it constrains where the window goes.
  * **Window-to-window pairs are computed, printed every evaluation, and
    deliberately NOT weighted.** The reason is measured, not assumed: walk the
    window linearly from the baseline to its native pose on 1UBQ and the
    internal half **rises from 8.7 to 44.7 A^2 over the first four tenths**
    before falling, because a straight line between two poses passes through a
    contracted intermediate. Weighting it would charge the rule for taking the
    route to the answer. Reporting the two halves separately is also what makes
    "the window's internal shape tidied up while its placement never moved"
    visible at all -- the failure seven arms could not see.
  * **The default is `pairwise_weight = 0.0`**, so it is off unless an arm asks
    for it. `g14_pairwise` sets 0.01 and `g19` through `g27` inherit it;
    `g28_ceil_local` is base-rooted and therefore ran with it at **zero**.

So the answer is not "we are not using it". It is: the placement half is on at
0.01 in every recent arm, the internal half is off for a measured reason, and
the one arm that had it fully off is the teacher-forced capacity test, where
the ideal move was supplied directly instead.

**The live tension, recorded rather than resolved.** Gala's authors call the
all-pairs loss *necessary* to identify the target uniquely, because nodes "are
not aware of their global location". Our weighted half covers window-to-anchor
only. Raising the weight or widening the pair set cuts against
`docs/claims/the-objective-should-restrain-the-output-not-teach-the-placement.md`,
and the rigidity node is explicit that this tension is real rather than
settleable by preference: an under-determined target is not weaker supervision,
it is a different target.

---

**NOTHING IN FLIGHT as of 23 Nov 15:30. THE CAPACITY QUESTION IS ANSWERED NO,
AND THE ARM CHAIN ENDS HERE.**

`g28_ceil_local` (33308293, `train exit : 0`, 72.2 min) was the one unconfounded
cell: teacher forcing, local rotation, identity off, 2,000 updates. Read against
buckets pushed before the number existed, `align` = **+0.036, 95% CI
[-0.043, +0.114]** -- the whole interval inside the pre-registered null band of
-0.10 to +0.25. Readouts 33313562 (trained) and 33313576 (untrained, frame head
perturbed 0.05, same crops and convention, -0.141) on the update-2000 checkpoint.

**That is the architectural bucket.** Invariant perception plus a local move
head cannot be taught to aim even when handed the exact answer at every one of
2,000 steps. `docs/claims/the-architecture-can-place-residues-under-some-supervision.md`
is now `unsupported`, and the clause written into the pre-registration applies:
**do not add terms and re-run.** Full reading, guard, control, corroboration and
scope: `docs/claims/teacher-forcing-a-sound-actuator-leaves-the-bearing-at-zero.md`.

Three things to carry, because each could be misread:

  * **The guard's band condition was NOT met.** Twist never reached 9-12 at any
    evaluation (13.9, 22.1, 13.2, 15.3, 12.3, 17.2, 13.3, 18.9; minimum 12.3).
    No evaluation jumped 2x -- the largest ratio is 1.59 -- so the final
    checkpoint was readable under the pre-registered rule, and both readouts
    confirm they read `update: 2000`. But the band requirement was unsatisfied
    and is recorded as unsatisfied, not reinterpreted. It never ran away: it
    returns to 12.3-13.3 after every excursion, unlike `g10` which went 9.9 to
    52.3 and stayed at 50.2.
  * **Identity off is NOT sufficient for a quiet ceiling arm.** `g9_ceil_noid`
    held 9.1-9.2 with identity off; this arm oscillated 12.3-22.1 with identity
    equally off, and the difference between them is the local rotation. That
    does not refute the identity-jump node, whose claim is about a >2x jump,
    but the pre-registration's "identity off is what keeps a ceiling arm alive
    long enough to be read" is too strong. Alive, yes. Quiet, no.
  * **The readout's arrival warning does not reach `align`.** It flags that the
    gradient window is `truncate 12 x 0.3 A = 3.6 A` while the damaged window
    starts a median 10.95 A away, 10 of 12 crops beyond it, so those crops
    cannot be taught to *arrive*. That is why no `rmsd_dmg` here means anything.
    `align` is a per-step bearing and needs no arrival, which is exactly why the
    pre-registration made it the primary readout. **Raising `truncate` is not
    the escape hatch** -- pre-registered against two nodes at once.

Corroboration not needed for the bucket but worth knowing: `gained` is -0.02 A
(the window ends marginally FURTHER from native than it started), `net/path` is
0.996 (straight-line motion, not wandering), the per-step bearing is noise from
the first step rather than a decaying signal, and training moved the *variance*
(sd 0.266 to 0.138) while leaving the mean at zero -- a consistent small move
that points nowhere, asking for 0.04 A per step at 12.8 % of the cap with the
tanh unsaturated.

---

**SUPERSEDED, 23 Nov: 33308293 `g28_ceil_local`** on `gpu_rocm`/bun159, started
13:57:43 AEST. The resubmission of the arm 33304426 lost. Commit `408e813` confirmed on the cluster
by `git pull` before submitting, and the queue held nothing but the code-server
session, so one GPU slot and none of Ulban's own work crowded.

**Four confirmations in the header this time, not three.** `config :
configs/regeneration.toml [g28_ceil_local]`; the `CEILING CHECK: --move-weight 1`
banner; **no `TRANSLATION ONLY` line** and an `EQUIVARIANT MOVE` line in its
place, which is the positive confirmation that the rotation is local; and --
better than inferring it from the config -- the weights line reads `identity 0`
directly, so the one thing that kept `g9_ceil_noid` alive to 2,000 updates is
confirmed on this arm from its own output.

**Read it against the pre-registered buckets in
`docs/claims/the-capacity-test-has-never-been-run-with-a-working-actuator-and-no-identity-break.md`,
and check the twist guard FIRST to decide which checkpoint is readable.**

A lead this header hands over, worth one cheap check: it prints `covalent runs
per crop: mean 9.5 (range 1-19) over 8 crops` at startup, while the evaluation
block prints `segments 15.7`. The record has carried those two as a
disagreement between `growth.py`'s "about nine covalent runs" and the placement
node's "15.7 anchors". They are in the SAME log, which makes it likely they are
two different quantities measured at two different times rather than one
quantity measured inconsistently. Check the definitions before quoting either.

**DEAD, 23 Nov: 33304426 `g28_ceil_local` crashed at update ~250, `train exit : 1`.**
NOT on the science. `scripts/train_growth.py` had two variables named `pool` in
one function scope -- the structure list, and the Growing-NCA sample pool keyed
by `(structure index, crop seed)` assigned 220 lines later, which shadows it --
and the best-checkpoint writer's `[pool[i].pdb_id for i in eval_indices]`
therefore indexed a tuple-keyed dict with an integer. `KeyError: 180`. **That
line could never have succeeded on any machine**, so every run since it landed
on 21 Nov would have died at its first checkpoint, and **no checkpoint in this
project has ever carried `eval_pdb_ids`** -- the guard added to stop silent pool
mismatches has never fired once. All six probe jobs that consumed it
(33291294/95/97, 33303677/79/81) printed the "records no eval_pdb_ids" warning
and measured anyway, and the basin note wrongly said the check had passed.
Corrected there. Full account:
`docs/claims/the-held-out-id-guard-never-recorded-anything-and-killed-the-arm-it-was-meant-to-protect.md`.
The fix renames the list `catalogue` and resolves the ids **once before the
first update**, returning 1 if they will not resolve, so a run that cannot name
its held-out proteins refuses in a second rather than after a GPU hour; the
resume checkpoint records them too. **Not resubmitted until the fix is proven
end to end against a real checkpoint's contents** -- a green suite passed over
the broken line for two days because nothing asserted what a checkpoint
contains, and resubmitting on a compile check would be the same mistake twice.
The arm is unchanged and its pre-registration is **unread**: no `align` exists.
The 250-update row it did produce (`rmsd_dmg 11.87 A`, `fit_intact 12.88 A`,
twist 13.9d) is a 250-update row and is read against nothing.

Its confirmations held and carry over to the resubmission. 2,000 updates,
~75-100 min. Confirmed running the arm and not
the base: the header reads `[g28_ceil_local]`, carries the `CEILING CHECK:
--move-weight 1` banner, and **does NOT carry the "TRANSLATION ONLY: the
rotation is still applied in the lab frame" line** that every
`lab_rotation = true` arm prints -- its absence is the positive confirmation
that the rotation is local, the same check that confirmed `g23`.
`AANCA_ENTRY=scripts/train_growth.py` was exported and echoed to the log before
submission, because that is exactly how 33245088 died.
**Read it against the pre-registered buckets in
`docs/claims/the-capacity-test-has-never-been-run-with-a-working-actuator-and-no-identity-break.md`,
and check the twist guard FIRST to decide which checkpoint is readable.**

**NOTHING IN FLIGHT as of 21 Nov. All four jobs finished, exit 0.** The 4.0 A
test was read and **it FAILED**, which is the answer to the question and is
recorded directly below rather than in the arm list.

    33249861  gpu_rocm  g22_random                DONE  397.1 min  FAILS bucket 0
    33245111  gpu_rocm  g23_localrot              DONE  376.8 min  VOID on twist
    33249842  general   geometric floor, random   DONE  the comparator
    33249843  general   geometric floor, helix    DONE  BROKEN, see scope
    33245103  general   dispersion on g21         DONE, read above

`AANCA_ENTRY=scripts/train_growth.py` was set explicitly before submitting
33249861 and the echoed sbatch line ends `bunya_train.slurm
configs/regeneration.toml --section g22_random`, so it is the growth trainer
and not the packing default that killed 33245088. Checked rather than assumed,
because that is exactly how 33245088 died.

### The two corrections that came out of building the floor (20 Nov)

**1. `rmsd_dmg` is fitted on a superposition that INCLUDES the displaced
window.** `geometric = final.alive` (`growth.py:1912`) and a regeneration run is
100 % alive, so the twelve residues whose placement is the question are part of
what the measuring frame is fitted to, and the fit absorbs some of the error.
`backbone_rmsd_on`'s own docstring prescribes fitting on the surviving context;
`baseline_probe.py` has reported that all along as `fit_intact` while saying
*"fit_intact is the one that means what it says, and fit_all is the one every
arm has been scored by."* On start states, laptop pool, 12 crops:

    baseline     fit_all  fit_intact   diff
    helix          10.77       11.83   1.06
    random         14.12       15.84   1.73
    extended       21.30       23.74   2.44

Always in the direction that flatters the rule, and growing with displacement.
**The gap on a trained rollout had never been measured**, so g20's 7.78 and
g21's 8.41 are under-reports by an unknown amount of order 1-2 A. The trainer
now logs both columns (`GrowthOutcome.rmsd_damaged_intact`), and `g22_random`'s
bucket 0 is a line on **fit_intact**.

**2. `scripts/geometric_floor.py` -- the denominator every number here has been
missing.** It optimises the window against peptide-bond closure and steric
overlap ONLY, with no native information in the objective at all, using **the
rule's own degrees of freedom** (a free rigid move per window residue through
`rigid_relax`, not torsions) so that the optimiser and the rule search the same
set of structures and differ only in that one of them is told where native is.
Laptop pool, 3 crops, 1500 iters, chain closed (bond 0.0046 / 0.0328 / 0.0006):

    start              helix  fit_all 10.34     random  fit_all 11.03
    GEOMETRIC FLOOR    helix  fit_all  9.35     random  fit_all  9.62
    best of 3 random restarts                           fit_all  6.86

Two readings pointing opposite ways. **Against the floor the rule wins**: ~9.4 A
comes from closure and sterics alone against g20's 7.78. **Against the lower
bound it does not**: valid completions at 6.86 A are findable in three random
draws, so the rule sits well inside what the constraints permit and is not
selecting among completions well. Read the MEAN as the floor -- a native-blind
method cannot know which valid completion to emit -- and the best as the bound.

**NEITHER IS QUOTABLE YET, and the reason is the standing trap.** These are
laptop numbers on a 954-structure pool; g20's 7.78 is a Bunya number on 24,709,
where the same crop index is a different protein. That is what had the helix
baseline quoted as 10.77 for months when Bunya reads 12.23. Three crops, and
1P6F's floor came out *worse* than its own start. **33249842 and 33249843 are
the runs that settle it.**

`g23_localrot` at update 2480: twist oscillating **10.2-12.8** with the held-out
row at 2250 reading **11.5 deg**, so it is inside its 9-12 band and its void
condition has not fired. rmsd 2.83-3.38 A, alive 100 %, `rmsd_dmg` **10.78 A**
at update 2250 against the 12.23 baseline. 2.27 s/update, so ~4.7 h left. The
12.2d seen at update 806 was oscillation and not a trend, which is what the
early flag was uncertain about.

`g23_localrot` 33245111 is confirmed to be running the arm rather than the
base: g21's log header carried *"TRANSLATION ONLY: the rotation is left in the
lab frame"* and 33245111's does not, which is the flag taking effect observed
rather than assumed. One earlier submission, **33245088, died at 6 seconds with
exit 2** -- `AANCA_ENTRY` was unset so it ran the packing trainer and argparse
rejected the config arguments. No GPU time spent; the fix is
`export AANCA_ENTRY=scripts/train_growth.py` before `bunya_submit.sh`, which
the wrapper's own usage line states and a split command line dropped.

The dispersion job reproduces g20's measurement exactly -- 6 crops, 8 members,
amplitudes 0/15/45, 600-step cap, `--device cpu` -- and its header prints the
crop ids as `['3B82','4CQE','1JNP','2FAZ','8QTF','6HJ6']`, identical to g20's,
so the comparison is like for like and that was checked rather than assumed.
It reads `best.pt at update 9000`, the same selection rule g20's used.

**`g23_localrot` is registered and now running.** `g20_orient` with
`lab_rotation = false`, one setting, against g20_orient's 7.78 A at its
120-step horizon. The old `g16_localrot` registration is void: its comparator
was `g15_both`, which ran `native_edges`, a setting deleted from the schema on
9 Nov, so no section can express it. **No +- window is stated** -- the first
draft's +-0.34 A came from the g14-to-g15 gap and both arms are retired, no arm
has ever been replicated, so a reading near 7.78 is reported as "no difference
resolvable" and nothing stronger.

**Why it is safe to drop the flag now, which was not true at g10-g12.** The
reason it was kept is a four-arm table where the local conjugation trebled the
twist break's amplitude (16.6 and 17.6 against 50.2 and 53.9). That break
belongs to the identity term, and `identity_weight = 0.0` in this base, so
there is nothing left to amplify. If that attribution is wrong, the arm's
fourth bucket fires and the rotation-half claim is wrong whatever rmsd_dmg
does.

Two earlier objections are withdrawn by the polarity framing: partner identity
is unnecessary because N-ward and C-ward are globally meaningful, and "a source
attracts everything" was backwards -- every residue reading one gradient is the
French flag model, which is the mechanism rather than a side effect.
(`docs/claims/a-hanging-terminus-should-emit-a-morphogen-so-the-chain-grows-towards-it.md`.)

**Why this matters beyond the morphogen.** `g10_equiv_ceil` ran regeneration
*with* the equivariance fix and its move was still not aimed: align **-0.096**
against a +0.206 null. The chemotaxis number says that was never an
expressivity limit -- given something that carries a bearing, this rule aims in
a hundred updates. A diffused morphogen gradient is such a quantity, which
makes the field a candidate answer to the standing "FAPE gives a magnitude and
not a bearing" problem rather than a side feature. **Hypothesis, not a
result:** no arm has trained with the field on.

**The gap that is now the clearest thing in the record.** `lab_rotation = true`
in `[base.inputs]` and in every arm ever run, so the **rotation is still
applied in the lab frame** while perception is invariant. The rule can express
"move up the gradient" and **cannot express "turn toward it"** -- position is
half of a frame and secondary structure is mostly the other half. `g16_localrot`
is the arm that fixes it and has never run; it was demoted by the rescope and
this promotes it.
(`docs/claims/a-residue-can-follow-the-morphogen-gradient.md`.)

**Demoted by the rescope**, and recorded as such rather than dropped:
ensemble-dispersion spread and the B-factor Spearman. A positive result there
is a **replication** of PLACER and RFD4's reproduction of it, not a finding, so
its value is as a validation check on the regrowth distribution — not as a
result. The fitted-Potts programme, CDR pre-organisation and the binder
hypothesis stay downstream of items 1–4 and are not worth a slot until those
answer. Also still demoted: driving `rmsd_dmg` lower on its own, and
`g16_localrot`.

### Environment

Bunya checkout `/scratch/user/uquadhik/AANCA` (a git clone; `git pull` to
update). `.venv_bunya`, torch **2.10.0+rocm7.0** over
`python/3.12.3-gcccore-13.3.0`. Job logs
`/scratch/user/uquadhik/AANCA/logs/<name>-<jobid>.{out,err}`; browser-bridge
diagnostics `/scratch/user/uquadhik/AANCA/.cc/`. Read
`binder-physics/docs/BUNYA_BROWSER_SHELL.md` before any cluster work.

---

## Historical framing — §1-§11 below were written 2026-10-27

They are kept for the prior-art search and the pitfalls, both still useful.
**Two things in them are now wrong**, and §0 above supersedes them: the project
is backbone-and-sequence cofolding, not side-chain repacking, and the objective
is a realistic basin rather than a fixed point.

---

## 1. What is being built, and why it is novel

A per-residue rule, applied repeatedly to a protein structure, that moves side chains into their
correct packing. Each residue sees only its local neighbourhood, outputs a change to its own
side-chain torsions, and the same rule runs again on the result. No global information pathway, no
step index as input, no noise-level conditioning.

**The novelty is not the architecture, it is the training objective.** Existing side-chain packers
(AttnPacker, DiffPack, FlowPacker) predict torsions in a fixed number of passes or a fixed diffusion
schedule. This trains for a **fixed point**: the rule must converge to the native packing and stay
there, from many different starting conditions, over a step count it was never told. That is the
Growing-NCA objective (regeneration from damage, stability past the trained horizon) applied to
protein geometry, and a prior-art search on 2026-10-27 found nobody has published it.

Nearest neighbours in the literature, and what they are missing:

- **Graph NCA** (arXiv 2110.14237) and **E(n)-equivariant Graph NCA** (arXiv 2301.10497, TMLR 2024) —
  the NCA machinery on arbitrary graphs, but not applied to proteins. Note some of their rules
  oscillate rather than converge; that failure mode is expected here too and is one of the things
  worth measuring.
- **GNNRefine, ATOMRefine** — all-atom protein refinement with graph networks, but trained as a
  one-shot or few-shot refinement, not for regeneration under damage.
- **AttnPacker / DiffPack / FlowPacker** — chi prediction from a residue graph. DiffPack receives
  the noise level as conditioning; this rule deliberately does not, which makes its denoising blind.
- **PottsMPNN** — the head-swap trick being borrowed: keep a ProteinMPNN-style encoder, replace the
  output head. Here the head emits torsion deltas instead of sequence logits.
- **ProteinEBM** — the "learned forcefield" goal met a different way, as an energy whose gradient is
  a diffusion score. Deliberately *not* equivariant; uses augmentation instead.

Full cited write-up with everything that was searched and ruled out:
**https://claude.ai/artifact/SBXsPoHiExPDNNYMki2Rka**

---

## 2. The model

- **Fixed native backbone.** Only side chains move. Backbone remodelling is a later escalation (§8).
- **Per-residue output: delta-chi for chi1..chi4.** Applied to the residue's current torsions, not
  predicted absolutely. Residues with fewer chis mask the unused outputs.
- **Encoder:** ProteinMPNN-style message passing. Invariant edge features, k-NN graph built from a
  10 Å heavy-atom cutoff plus sequence neighbours. Weights shared across steps.
- **Residue identity is an input, not an output.** One-hot node feature. This is a repacker; the
  sequence is known.
- **No pretrained weights — train from scratch.** Decided 2026-10-27, against the earlier plan.
  Reasoning: ProteinMPNN's encoder is sequence-blind and sees only backbone geometry (N, CA, C, O
  and a virtual CB), so it has never seen a side-chain atom — and side-chain coordinates are the
  entire mutable input to a repacker. Adding side-chain edge features puts the pretrained weights
  in front of an input distribution they were never trained on, so most of it retrains anyway.
  PottsMPNN's head swap worked because its new head read the *same* backbone-only input as the
  original decoder; ours does not. And unlike sequence design, repacking has effectively unlimited
  supervision — every PDB structure is its own label and the perturbations are synthetic — so
  pretraining buys less. AttnPacker and DiffPack both train from scratch. Keep the architecture,
  drop the weights. A loadable-encoder flag was offered as an option and is not yet decided.
- **Strict locality is a design goal, not a compromise.** Ulban's stated reason: that is how atoms
  see each other. Do not "fix" convergence problems by adding global attention.

### Training recipe (from the agreed plan)

- Rollouts of 20–50 steps, with the step count randomised per sample.
- Stochastic update mask (only a random subset of residues update each step) — the NCA asynchrony trick.
- Sample pool, as in Growing NCA: persist intermediate states back into the pool so the rule has to
  stay stable rather than just arrive once.
- Loss taken at a **random late step**, not the last one. This is what forces a fixed point rather
  than a schedule.
- Plus a **no-op term**: a native, undamaged input must produce zero update.

---

## 3. The two damage operators — keep them separate

**Geometric damage.** Perturb side-chain positions: randomise rotamers, or add noise to torsions.
Ground truth is the native packing, exactly known. The task is blind denoising. This is the operator
that produces the headline figure.

**Chemical damage.** Mutate a residue and repack its neighbourhood. There is no ground-truth
structure, so it cannot be trained with a reconstruction loss in the same way, and it is evaluated
against **measured ddG** instead.

They are different objectives with different supervision. Do not merge them into one loss term
without a deliberate decision.

---

## 4. Evaluation — three tiers

**Tier 1, repacking accuracy.** Chi MAE and side-chain RMSD on CASP13 and CASP14 targets.
Baselines: DiffPack, AttnPacker, FlowPacker, Rosetta. This is the table that shows the method is
not worse than existing packers.

**Tier 2, fixed-point behaviour — unpublished for proteins, and the actual contribution.**
- **Convergence:** does mean |delta-chi| decay with step count?
- **Stability:** run 500 steps on a rule trained to 50. Does it hold, drift, or oscillate?
- **Basin of attraction:** recovery accuracy as a function of perturbation magnitude.
  **This is the headline figure.** Nothing in the packing literature reports it.

**Tier 3, mutation response.** SKEMPI 2.0, ~7k measured ddG values. Candidate readouts:
- *Strain* — how far and how long the neighbourhood keeps moving after a mutation.
- *Conformational entropy*, if the head is made stochastic. This is RDE's signal.
- *ProteinEBM energy difference* on the converged structure.
Report per-complex Pearson and Spearman.
Baselines: RDE / RDE-Network (Luo et al. ICLR 2023, github.com/luost26/RDE-PPI), DiffAffinity
(NeurIPS 2023), EBM-DDG (KDD 2025, arXiv 2508.10629). Floors: FoldX, Flex ddG.

### The SKEMPI leakage trap — do not skip this

Bushuiev et al. 2024 (arXiv 2404.10457) measured **~56% test-interface leakage** in the PDB-code
split that the RDE paper used, and ~30% even at 30% sequence identity. Splitting by PDB code or by
sequence identity **does not work** on SKEMPI, because the same interface recurs across entries.

Split by **interface similarity** (iDist, threshold 0.04) or by **SKEMPI's own expert categories**
(0% measured leakage). Report both the clean number and the leaky one, so the comparison to published
baselines is honest in both directions.

---

## 5. Repository and code state

**Remote:** `https://github.com/UpsilonAlpha/AANCA.git`, owner UpsilonAlpha. Default branch `main`.
**As of 2026-10-27 13:33 UTC the remote is empty — zero commits, no branches.**

**Local clone on Ulban's laptop:** `C:\Users\uquadhik\Library\University\Year1\Structures\AANCA`
(next to `binder-physics`). Cloned with the laptop's own git credentials, which work. Git identity
there is `Ulban Adhikary <46319463+UpsilonAlpha@users.noreply.github.com>`, git 2.56.0.windows.1.

Two things to know about that laptop:
- ~~**There is no working Python on it.**~~ **Corrected 2026-10-28: it is a working run environment.**
  `python` does hit the Microsoft Store stub and `py` does not exist, but **`uv` is installed** at
  `C:\Users\uquadhik\.local\bin\uv.exe` and already had CPython 3.11.16 and 3.12.14 toolchains.
  `uv venv --python 3.11 .venv` then `uv pip install numpy biotite pytest` takes under a minute, and
  the whole Milestone 1 geometry layer was written and verified locally on it. Do not plan around
  the laptop being git-only.
- The clone sits **inside the `Library` git repo**, so `Library` will list `Structures/AANCA/` as
  untracked. Gitignore it there or make it a submodule.

**Superseded 2026-10-28.** The repo is no longer greenfield: commit `3c156eb` on `main` carries the
Milestone 1 geometry and data layer, passing its exactness bar (round trip accurate to 3.6e-14 A
against a 0.01 A target, on 193L / 3NIR / 1UBQ). See `README.md` for the result table, the float32
measurement trap, and what is still a stub. The earlier skeleton at `/mnt/project-files/aanca/` is
obsolete.

**Why nothing is pushed:** this Claude account has no GitHub account linked, so a cloud session
cannot clone or push. Either Ulban links it at https://claude.ai/connect-github (and installs the
Claude GitHub App on the AANCA repo specifically), or pushes go through the laptop's credentials.
**If you can get the GitHub link done, do — it removes a lot of friction.**

### Agreed stack

Python 3.11+, PyTorch, **biotite** for structure parsing. biotite 2.0.0 and numpy 2.5.3 install
cleanly in a cloud container (`pip install biotite numpy`, ~1–2 minutes; it exceeds a 60-second
timeout, so give it longer). `gemmi` is **not** available on Bunya — see §6.

---

## 6. Compute: Bunya

**Read `binder-physics/docs/BUNYA_BROWSER_SHELL.md` before touching the cluster.** 386 lines,
on Ulban's laptop at
`C:\Users\uquadhik\Library\University\Year1\Structures\binder-physics\docs\BUNYA_BROWSER_SHELL.md`.
It is authoritative and supersedes Part E of `docs/TOOL_USAGE.md`. Every rule in it was learned from
a failure, most of them twice. The essentials, so you know what you are walking into:

- **Access is a code-server pane** inside an interactive SLURM job, behind UQ's Open OnDemand proxy
  at `https://onbunya.rcc.uq.edu.au/rnode/<node>/<port>/`. **This is why a browser-capable session is
  needed at all.** Node and port change every session and the session can move mid-task — read them
  from the live tab every time, never from notes. Never sign in on Ulban's behalf.
- **Work lives in `/scratch/user/uquadhik/`**, not `~`. The home directory has a near-empty
  lookalike that wastes time. `~/Scratch/uquadhik` is a symlink, so `find` without `-L` silently
  finds nothing; prefer the real path.
- **Never scrape the terminal canvas.** Write output to a file, fetch it through
  `vscode-remote-resource` with `credentials:'include'`. Diagnostics go to
  `/scratch/user/uquadhik/<project>/.cc/`, never `/tmp` (node-local, dies with the session).
- **Typing is fragile:** keep each command under ~100 characters, send Return as its own key action,
  never a heredoc, and `cat` a generated file back before running it. A line that fails to submit
  silently swallows the next one.
- **GPU:** `-p gpu_rocm --qos=gpu --gres=gpu:mi355x:1 --account=a_imb_ccbcd`. **Max 4 concurrent GPU
  jobs**; a 5th sitting at `QOSMaxJobsPerUserLimit` is not an error. Ulban's preference is the
  mi355x. CPU stages belong on `-p general`, which is outside the GPU QOS and so runs concurrently.
- **Quota binds on inodes, not bytes** (`rquota`; `rcc-user-quota` does not exist). Count with
  `find <dir> | wc -l`, never `du`. **Check before any run that writes many small files** — an NCA
  checkpoint or rollout sweep is exactly that. Quota failure looks identical to mangled typing: the
  redirect fails and the log is never created. The tell is that a quota-failed redirect leaves an
  existing file *untouched* rather than truncating it.
- **A job's SLURM state is not a health signal.** Quota-killed jobs reported `COMPLETED 0:0`.
  Always read the `.err`, and make scripts end `RC=$?; echo RC=$RC; exit $RC`.
- **mmCIF:** three incompatible layouts in this project's own tooling (BindCraft, Boltz/BoltzGen,
  biotite). Parse the `_atom_site` header dynamically with an `auth_`→`label_` fallback, never index
  columns by position. Identify chains by length or sequence, never by letter.
- **git auth dies with the terminal, not the session.** `Repository not found` mid-session means the
  per-terminal credential socket went stale. **Open a new terminal.** Do not rewrite the remote to
  SSH or embed a token.
- **Exactly one agent drives the browser pane at a time.** `document.activeElement` is global to the
  page, so separate terminals do *not* isolate concurrent agents — a measured collision on 16 Oct
  merged two agents' commands into one file. Agents that only write code and push need no pane and
  can run in parallel; prefer that split.
- **A safety classifier intermittently refuses typed commands**, `browser_batch` more than single
  calls, and `sbatch`/`squeue` more than plain reads. Retry once; **do not rephrase to get around a
  refusal** — tell Ulban and hand over the exact command.

---

## 7. Data — none of it is local yet

Ulban has no local copies and asked for it to be pulled.

- **Training structures:** a PDB subset from RCSB. Needs a resolution and redundancy filter; the
  packing papers' usual protocol is a reasonable starting point.
- **Test sets:** CASP13 and CASP14 targets, to compare against published packer numbers.
- **SKEMPI 2.0** (~7k ddG), from its own site. Read §4's leakage warning before building any split.
- Known-good packer output for the geometry validation in §9 — Rosetta or an existing packer's
  repacked structures, to check the chi extraction and rebuild against.

---

## 8. Milestone plan

**Milestone 1 (agreed, in progress, nothing finished): the geometry and data layer, verified.**
Parse PDB, extract chi1–4 for all 20 residue types, rebuild side-chain coordinates from torsions on
the fixed backbone, and **prove the round-trip is exact** (< 0.01 Å) against a known-good packer.
Then the two damage operators, then the local graph builder. No model training until this passes.

The reason for the order: the prior-art write-up flags the **torsion-space lever arm** as the main
risk — dihedral errors compound along the chain, which is why RGN2 lost to frame-based methods and
why AF2 uses FAPE in local frames. An NCA makes it worse by applying the rule many times. A quiet
sign error or atom-ordering bug in the chi code would show up later as a model that will not
converge, and would be very expensive to find there.

Implementation note already settled: implement `set_chi` as a **rotation of the downstream atom set
about the chi bond axis**, applied to the residue's existing coordinates — not a rebuild from ideal
internal coordinates. That makes the round-trip exact by construction and preserves the crystal
bond lengths and angles. Two things to handle explicitly:
- **Proline is a ring.** Rotating chi1 breaks the CD–N closure. Treat PRO side chains as fixed, or
  use discrete ring-pucker states; do not let it into the free-torsion path silently.
- **Two-fold symmetric terminal chis** — ASP chi2, GLU chi3, PHE chi2, TYR chi2 — are equivalent
  under a 180° flip. Encode this and respect it in both the loss and the reported MAE, or the
  numbers will be wrong and not obviously so.

**Later escalations, in order:** loop remodelling (unfix 8–12 residues, let phi/psi move), then the
whole backbone with frame outputs rather than torsions.

**ProteinEBM add-on, three tiers if it is wanted:** (a) score the converged structure with
ProteinEBM-x, the low-noise variant; (b) use an energy difference as a ddG readout — but its
published protocol measures folding stability against a Ramachandran-random unfolded ensemble, so
take the bound/unbound decomposition from EBM-DDG instead; (c) an auxiliary energy gradient on the
last few rollout steps with a small lambda, checking it does not degrade repacking.

---

## 9. Read these next

1. **The prior-art write-up:** https://claude.ai/artifact/SBXsPoHiExPDNNYMki2Rka — the full cited
   search, including what was ruled out and the five pitfalls.
2. **`binder-physics/docs/BUNYA_BROWSER_SHELL.md`** on Ulban's laptop — before any cluster work.

Project memory in this project also holds `protein-nca-prior-art` and
`residue-nca-packing-experiment`, which are the condensed versions of §1–§4.

---

## 10. Open questions for Ulban

1. **GitHub link** — will he connect the Claude GitHub App to AANCA, or do all pushes go through the
   laptop's credentials?
2. **Loadable-encoder flag** — keep the option to load pretrained ProteinMPNN weights, or commit to
   from-scratch and drop the code path?
3. **Training-set protocol** — follow DiffPack's PDB filtering so the numbers are directly
   comparable, or pick our own?
4. **Tier-3 readout** — strain, stochastic-head entropy, or ProteinEBM energy? Affects whether the
   delta-chi head needs to be stochastic, which is a model decision, not an evaluation one.
5. **`/scratch/project_mnt/S0253`** — the group fileset has far more inode headroom than the personal
   scratch quota. It is shared, so using it needs his say-so.

---

## 11. Pitfalls from the prior-art search — worth re-reading before each stage

- **Torsion-space lever arm.** See §8. The main technical risk in the whole project.
- **The contact graph changes as coordinates move.** Freeze it and the rule reads the answer through
  the topology; rebuild it every step and the computation cost rises and training may destabilise.
  This is an open design decision, not a solved one.
- **Equivariance must be chosen deliberately.** ProteinEBM chose *against* it and used augmentation.
  Invariant edge features sidestep much of it. Do not inherit the choice by accident.
- **"Damage" in a covalent chain means perturbation, not ablation.** You cannot delete a residue the
  way a Growing-NCA deletes a voxel.
- **Local-only rules cannot fix global topology.** If the backbone is wrong, no amount of local
  repacking rescues it. This is fine for a fixed-backbone repacker and becomes a real constraint at
  the backbone-remodelling escalation.
- **Some Graph NCA rules oscillate instead of converging.** Expect it, measure it (§4 tier 2), and
  resist the urge to fix it with a global pathway.

---

## 12. Live on Bunya — added 2026-10-29

Checkout: `/scratch/user/uquadhik/AANCA` (a git clone; `git pull` to update).
Environment: `.venv_bunya`, torch **2.10.0+rocm7.0** over `python/3.12.3-gcccore-13.3.0`.
Diagnostics written for the browser bridge: `/scratch/user/uquadhik/.cc_aanca/`.
Job logs: `/scratch/user/uquadhik/AANCA/logs/<name>-<jobid>.{out,err}`.


## 2026-12-03 -- the two energy arms, recorded here because the ids belonged here

Registered consequence of an id that lived only in claim prose and was never
checked against the scheduler. Read from `sacct` on 2026-12-03:

    34036556  [energy]         aanca-gpu  COMPLETED  01:58:50  exit 0:0
                                 finished 2026-12-01T18:13:00+10:00
    34036574  [energy_chiral]  aanca-gpu  COMPLETED  02:04:32  exit 0:0
                                 finished 2026-12-01T18:34:03+10:00

Logs are `logs/aanca-gpu-<jobid>.{out,err}` -- NOT `aanca-energy-<jobid>`.
Both reached update 20000 with final `total` ~0.68-0.76 and are
indistinguishable on training loss; `start 1.972`, `sigma 1.153` and 984
no-gradient (`no_crop`) updates are identical across the pair, so the one-key
ablation is clean on seed and data order. `fit_ctx nan` appears in both.

**The chirality readout has NOT been run.** It was registered on helix
fraction via P-SEA on rollout and appears in neither log, so the pair yields
checkpoints and the test of the chirality ceiling is still outstanding.

No status line should assert a job state not read from the scheduler in the
same turn.

## 2026-12-03 -- the chirality readout is NOT one job, and what was submitted instead

Claimed repeatedly today that helix fraction was "one readout away". **It is
not.** `[energy]` sets `sample_count = 0` deliberately, both run dirs hold only
`best.pt`, `config.toml`, `history.json`, `last.pt`, and `generation_metrics.py`
needs `--generated samples.npy`. Only `train_conditioned.py` and
`train_denoise.py` write samples, so **no shipped script dumps coordinates from
an energy checkpoint**: P-SEA helix fraction needs a sampler-dump script
written first, which is a build and not a readout.

What the config DOES register for this arm is `scripts/prior_fixed_point.py`
against the finished checkpoint, and `train_energy` is one of its `--trainer`
choices. Submitted 2026-12-03, CPU `general` partition, no GPU, nothing to
crowd (the queue held only `sys/dashboard`):

    34180520  prior_fixed_point on runs/energy/best.pt         R on bun153
    34180521  prior_fixed_point on runs/energy_chiral/best.pt  R on bun153

Both at the registered numbers, which are the defaults: `--tolerance 0.1`,
`--max-steps 500`, 16 samples. `--constraint=epyc5` from `.venv_bunya/arch.txt`,
without which an epyc3 node kills the job in two seconds with SIGILL and an
empty log.

And an independent check on the ablation from the checkpoints alone:
87,156 - 86,388 = **768 bytes**, which is 64 parameters plus two Adam moments
at 4 bytes each. The one-key change added exactly the 64 chiral parameters and
nothing else.

## 2026-12-03 -- all four fixed-point readouts, and what they establish

Jobs 34180520/34180521 (`best.pt`) and 34182012/34182013 (`last.pt`), CPU,
at the registered numbers. `rg0` is the prior scale `2.2 N^0.38`, which the
trainer scales the start state to EXACTLY, so `rg/rg0 = 1.000` means the
sample never left the Gaussian cloud.

    readout         rg/rg0 min   median     max  move med  steps med
    plain  @ 6000        0.772    0.828   0.875    0.0965       146
    plain  @20000        0.980    1.000   1.000    0.0767         2
    chiral @ 9500        0.646    0.762   0.998    3.0444       500
    chiral @20000        0.585    0.636   0.708    1.8526       500

**Neither arm has a usable attractor at the end of training, and they fail in
opposite directions.** At matched update 20000 the plain arm does not move and
sits at the prior while the chiral arm over-collapses to 0.636 of natural
radius and never stops -- a vanishing displacement field against an over-driven
one, at indistinguishable training loss (`total` ~0.68-0.76 for both).

The only readout that both moves and settles is plain at update 6000, which is
the checkpoint `best.pt` selected on a loss that provably cannot see the
property.

**And BUCKET 1 rates the frozen arm above the moving one at matched update,
same data, same loss, one key apart.** A criterion of the form *quantity below
threshold* is maximally satisfied by the quantity being zero, and zero is the
dead case. `prior_fixed_point.py` now prints `rg0`, `rg/rg0` and a NOTE beside
the verdict; the registered verdict is DELIBERATELY unchanged, because revising
a criterion after seeing a result it mis-scored is outcome-fitting. A departure
floor is a registration decision and is outstanding.
