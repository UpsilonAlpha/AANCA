"""Train growth: from a seed, can the rule rebuild the backbone and sequence?

    python scripts/train_growth.py configs/regeneration.toml --section g15_both
    python scripts/train_growth.py configs/regeneration.toml --list-sections
    python scripts/train_growth.py configs/regeneration.toml --diff g16_localrot

Settings are a named section of a config file, never a flag: see ``aanca.config``
and the header of ``configs/regeneration.toml``. An option may only address the
config or name a resource.

``aanca.growth`` has had a complete objective with measured weights since the
growth stack landed, and nothing trained it: ``scripts/train.py`` has no growth
path, so every number this project holds about growth comes from probes on an
**untrained** rule. This is the script that closes that, and it is deliberately
the cheapest thing that can: one structure, one rollout, one backward pass per
update, no sample pool.

**What the two headline numbers are, and why neither alone is a figure of
merit.** ``growth_objective`` reports backbone RMSD over the residues that are
alive and the fraction of slots that are. Under FAPE alone the cheapest
structure is the seed by itself forever -- FAPE is a mean over what exists, so
growing can only add error -- which means a run can drive RMSD towards zero by
refusing to grow. An RMSD quoted without its alive fraction is therefore not a
result, and the table below always prints the pair. ``completion_weight`` is
what forbids the degenerate optimum, and at 27.2 it is the largest weight in
the objective for exactly that reason.

**Checkpoint selection is on the held-out objective total, not on RMSD**, for
the same reason. The total is the only scalar here that prices growing and
placing against each other, and inventing a composite of RMSD and alive
fraction would be choosing that price by hand after the balance probe already
measured it.

**The eval runs the sampled activation, matching training.** A deterministic
``threshold`` probe is available through ``--eval-activation`` and is worth
reading separately: the activation head initialises at a bias of -2, so a
threshold decision wakes *nothing* until training has pushed the logits
positive, and the step at which threshold growth becomes possible at all is a
cleaner statement about what the head has learned than any loss value. It is
not the default because a run that reports zero growth for its first few
thousand updates reports nothing useful about its gradient.

Crop size matters more here than in packing, and not for memory. ``max_births``
caps a step at 8 births, so a 40-step rollout can wake at most 320 slots and
in practice far fewer -- at the initial bias the untrained wake probability is
0.12 per frontier residue per step. A 384-residue crop cannot be completed
inside the rollout at any setting, so the default crop is small enough that
completion is reachable and the alive fraction is a quantity the rule can
actually move.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import random
import time
from pathlib import Path

import torch

from aanca import checkpoint as ckpt
from aanca import config as run_config
from aanca.data import RepackingDataset, read_manifest
from aanca.growth import (
    BOND_WEIGHT,
    COMPLETION_WEIGHT,
    REACH_WEIGHT,
    GrowthConfig,
    count_runs,
    growth_links,
    GrowthPoolEntry,
    growth_objective,
)
from aanca.history import json_safe
from aanca.model import AANCARule
from aanca.rollout import RolloutConfig

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "manifest.json"
PDB = ROOT / "data" / "pdb"
RUNS = ROOT / "runs"

#: The same set scripts/train.py pins, and for the same reason: these are the
#: settings that decide which structures exist and how they are split, so a
#: warm start that changed one would restore a split describing another pool.
#: ``steps`` is deliberately absent -- changing it is the whole point.
def recorded_args(args: argparse.Namespace) -> dict:
    """What the run *is*, for the checkpoint: settings, without the resources.

    ``max_seconds`` differs on every segment of a chain and ``device`` differs
    between a laptop probe and Bunya, so a checkpoint that stores them inside
    ``args`` cannot be compared against a config without those four keys
    reading as experimental drift. Kept separate rather than filtered at the
    comparison, so the next person to write a whole-namespace check gets the
    right answer by default.
    """
    return {
        key: value
        for key, value in vars(args).items()
        if key not in run_config.RUNTIME_ONLY
    }


def runtime_args(args: argparse.Namespace) -> dict:
    """The resources the run happened to get. Recorded, never compared."""
    return {
        key: getattr(args, key)
        for key in run_config.RUNTIME_ONLY
        if hasattr(args, key)
    }


def chain_segment() -> str:
    """Which segment of a restart chain this is, for naming a snapshot."""
    return os.environ.get("AANCA_CHAIN", "x")


WARM_START_MUST_MATCH = (
    "split", "structures", "eval_structures", "seed", "crop_size", "k",
    # Architecture, not data. ``morphogen`` widens the node dimension and
    # ``birth`` decides whether a birth head exists at all, so a mismatch is a
    # shape error at the first forward pass -- and "mat1 and mat2 shapes cannot
    # be multiplied" is the wrong thing to tell someone who warm-started from
    # the wrong run.
    # ``initial`` is not architecture, but it is not data either: it decides
    # where the rollout starts, so resuming a ``helix`` run as ``extended``
    # would silently splice two different experiments into one curve.
    "birth", "morphogen", "initial",
    # ``equivariant_move`` changes what the rule's output MEANS, so it is the
    # largest architectural difference in the list: a warm start across it
    # would reinterpret every weight the frame head learned.
    "equivariant_move", "lab_rotation",
    # ``move_weight`` decides whether the run is the ceiling diagnostic or a
    # real arm, which is the largest difference of all: resuming one as the
    # other would put a teacher-forced curve and a learned one on the same
    # axis.
    "move_weight",
    # ``damage`` decides which *task* the run trains on, which is a larger
    # difference than any weight: resuming a reconstruction run as a
    # regeneration one would splice two experiments into one curve, and the
    # held-out numbers are not even comparable between them.
    "damage",
    # ``hidden_dim`` and ``message_dim`` are the only entries here that are
    # architecture in the strongest sense: they set the SHAPE of every weight
    # tensor the checkpoint holds, so a warm start across either one does not
    # reinterpret the weights -- it cannot load them at all. That is exactly
    # the case the list was written for: the comment above says
    # "mat1 and mat2 shapes cannot be multiplied" is the wrong thing to tell
    # someone who warm-started from the wrong run, and ``load_state_dict``
    # would raise precisely that (or, worse, a size-mismatch report over
    # twenty tensors) several screens after the run began. Named here, it is
    # refused up front with the two numbers printed.
    #
    # ``pairwise_window_weight`` is deliberately NOT here, for the same reason
    # ``pairwise_weight``, ``clash_weight`` and ``fape_weight`` are not: a
    # weight changes what the loss charges and not what a weight MEANS, so the
    # splice it would permit is the ordinary one of continuing training under
    # a changed objective, which this project does on purpose. The entries
    # here are shapes, data, and the two settings (``move_weight``,
    # ``damage``) that change which *question* a run is asking.
    "hidden_dim", "message_dim",
    # ``native_edges`` decides which graph the rule perceives over, which is a
    # difference in the task statement rather than in a weight: a warm start
    # across it would hand a rule trained to find its own neighbourhood a given
    # one, or the reverse, and put the two curves on the same axis.
    "native_edges",
)


def on_disk(specs) -> list:
    """Specs whose coordinates are present, with the path pointed at the file.

    The same helper as ``scripts/train.py``, and it has to redirect the path
    rather than just filter: the manifest records a ``.cif`` path while what is
    downloaded is ``.bcif``.
    """
    out = []
    for spec in specs:
        for suffix in (".bcif", ".cif", ".pdb"):
            candidate = PDB / f"{spec.pdb_id}{suffix}"
            if candidate.exists():
                out.append(type(spec)(spec.pdb_id, candidate, spec.group))
                break
    return out


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def identity_track(args) -> bool:
    """Whether the identity head and blind perception are on.

    ``auto`` is the historical behaviour -- on exactly when the loss is
    weighted -- and every run before 6 Nov is that. ``on`` with
    ``--identity-weight 0`` is the one combination worth having a flag for: the
    same rule and the same perception as a weighted run, with the identity
    gradient removed. That is how to ask what the identity term is doing to the
    geometry without also changing what the rule can see, and the balance probe
    is the reason to ask -- it puts FAPE's gradient on the frame head at
    6.9e-02 against identity's 1.4e+01 on its own.
    """
    if args.identity_track == "on":
        return True
    if args.identity_track == "off":
        return False
    return bool(args.identity_weight)


def build_rule(args) -> AANCARule:
    """The rule a section asks for, as a function so a test can build one.

    Lifted out of ``main`` when ``hidden_dim`` and ``message_dim`` became
    settings, for the reason the project keeps relearning: a setting that
    *appears* to be used and is not has cost retractions, and the only way to
    assert that one reaches the model is to construct the model the way the
    run does. ``main`` called ``AANCARule`` inline, two hundred lines past the
    manifest and the dataset, so nothing short of a full run could check it.
    Behaviour is unchanged -- this is the same call with the same arguments.
    """
    return AANCARule(
        growth=True,
        birth=args.birth,
        hidden_dim=args.hidden_dim,
        message_dim=args.message_dim,
        morphogen=args.morphogen,
        activation_init=args.activation_init,
        max_rotation=args.max_rotation,
        max_translation=args.max_translation,
        identity=identity_track(args),
        identity_keep=args.identity_keep,
    )


def build_config(args, activation: str) -> RolloutConfig:
    return RolloutConfig(
        steps=args.steps,
        truncate=args.truncate,
        k=args.k,
        update_schedule=args.update_schedule,
        coupling_radius=args.coupling_radius,
        blind=identity_track(args),
        identity_start=args.identity_start,
        identity_sampling=args.identity_sampling,
        growth=GrowthConfig(
            seeds=args.seeds,
            cward_only=args.cward_only,
            birth=args.birth,
            activation=activation,
            max_births=args.max_births,
            max_rotation=args.max_rotation,
            max_translation=args.max_translation,
            initial=args.initial,
            equivariant_move=args.equivariant_move,
            lab_rotation=args.lab_rotation,
            placement_steps=args.placement_steps,
            placement_rotation=args.placement_rotation,
            placement_translation=args.placement_translation,
        ),
    )


def score(rule, dataset, indices, args, config, seed: int = 0) -> dict[str, float]:
    """The held-out objective and its parts, averaged over structures.

    Every term is reported *before* its weight, so the numbers are comparable
    against physical values -- a crystal structure scores ~0.002 on the bond
    term and exactly 0 on reach -- and against the balance probe's table.
    """
    rule.eval()
    keys = (
        "total", "fape", "bond", "completion", "reach", "twist",
        "identity", "rmsd", "alive", "recovery", "closures",
        "frontier", "wake", "segments", "unreachable",
        # Regeneration only, and the headline when it is on. Averaged over the
        # crops that actually had a window: a crop whose longest covalent run
        # is too short to hold one is undamaged, and folding its absent score
        # in as a zero would read as a perfect fill.
        "rmsd_dmg", "damaged", "dmg_n",
        # The same window RMSD under the other superposition convention: fitted
        # on the surviving context alone rather than on every alive residue.
        # `rmsd_dmg` fits on `geometric = final.alive`, so on a 100 % alive
        # regeneration run the displaced window is part of what the frame is
        # fitted to and absorbs some of its own error -- 1.06 A of it on a helix
        # start state and 1.73 on random. `g22_random`'s absolute pass/fail bar
        # is a line on THIS column (configs/regeneration.toml, bucket 0).
        "rmsd_dmg_fit_intact",
        # **Added 7 Nov because I built two terms and could not see either.**
        # `move` is the ceiling check's own loss and `clash` the steric one;
        # without them a run reports that rmsd_dmg is flat and gives no way to
        # tell "the rule is not learning the moves" from "the rule learns the
        # moves and they do not accumulate into placement", which need
        # opposite fixes. g8_ceiling ran its first 1,250 updates unreadable
        # for exactly this reason.
        "move", "clash",
        # The unclamped distance restraint across the hole, both halves, in
        # A^2. Reported whether or not it is weighted -- `growth_objective`
        # computes it unconditionally for the reason given in its own comment
        # citing job 32405172, and passing the weight here is what makes the
        # eval `total` the weighted sum training optimises.
        "pair_anchor", "pair_window",
    )
    sums = {key: 0.0 for key in keys}
    n = 0
    rng = random.Random(seed)
    with torch.no_grad():
        for index in indices:
            try:
                topo, native, _crop, _used = dataset.load_crop(index, rng=rng)
            except Exception:
                continue
            if topo.n_residues < 12:
                continue
            generator = torch.Generator().manual_seed(seed + index)
            terms, _result = growth_objective(
                rule, native, topo, config,
                generator=generator,
                bond_weight=args.bond_weight,
                completion_weight=args.completion_weight,
                identity_weight=args.identity_weight,
                identity_start=args.identity_start,
                reach_weight=args.reach_weight,
                orientation_weight=args.orientation_weight,
                damage=args.damage,
                # **The weights have to reach the evaluation, not just the
                # training step.** `growth_objective` only computes these two
                # terms `if weight:`, so leaving them out here did not merely
                # fail to print them -- it meant the held-out `move` and
                # `clash` were structurally absent, and g8_ceiling's first
                # 1,250 updates could not be read at all. Passing them also
                # makes the eval `total` the same weighted sum training
                # optimises, which it should have been anyway.
                fape_weight=args.fape_weight,
                move_weight=args.move_weight,
                clash_weight=args.clash_weight,
                clash_tolerance=args.clash_tolerance,
                clash_bonded=args.clash_bonded,
                pairwise_weight=args.pairwise_weight,
                # Passed for the same reason as the line above it: a weight
                # that reaches the training step and not the evaluation makes
                # the held-out `total` a different sum from the one being
                # optimised. Both halves stay in the reported columns
                # (`pair_anchor`, `pair_window`) either way.
                pairwise_window_weight=args.pairwise_window_weight,
                freeze_context=args.freeze_context,
                # **The held-out score has to perceive the way training did.**
                # The same reason `move` and `clash` are passed above: a
                # setting that reaches the training step and not the evaluation
                # makes the eval a different experiment from the run, and this
                # one changes perception rather than a weight, so the held-out
                # number would be the k-NN-every-step rule's and would print
                # under a native-edges arm's tag.
                native_edges=args.native_edges,
            )
            sums["total"] += float(terms.total)
            sums["fape"] += float(terms.fape)
            sums["bond"] += float(terms.bond)
            sums["completion"] += float(terms.completion)
            sums["reach"] += float(terms.reach)
            # Degrees, not the loss. The loss is ``1 - cos theta`` and a
            # reader cannot tell 0.034 from 0.009; fifteen degrees against
            # eight is the comparison the probes set up.
            sums["twist"] += float(terms.orientation_degrees)
            sums["identity"] += float(terms.identity)
            sums["rmsd"] += float(terms.rmsd)
            if terms.rmsd_damaged is not None and not math.isnan(
                terms.rmsd_damaged
            ):
                sums["rmsd_dmg"] += float(terms.rmsd_damaged)
                sums["damaged"] += float(terms.damaged)
                sums["dmg_n"] += 1.0
                if terms.rmsd_damaged_intact is not None and not math.isnan(
                    terms.rmsd_damaged_intact
                ):
                    sums["rmsd_dmg_fit_intact"] += float(
                        terms.rmsd_damaged_intact
                    )
            if terms.move is not None:
                sums["move"] += float(terms.move)
            if terms.clash is not None:
                sums["clash"] += float(terms.clash)
            # No `is not None` guard needed on these two -- unlike `move` and
            # `clash` they are computed on every run -- but kept symmetric
            # because a probe may still hand `score()` a hand-built
            # `GrowthTerms`.
            if terms.pairwise_anchor is not None:
                sums["pair_anchor"] += float(terms.pairwise_anchor)
            if terms.pairwise_window is not None:
                sums["pair_window"] += float(terms.pairwise_window)
            sums["alive"] += float(terms.alive_fraction)
            sums["closures"] += float(terms.closures)
            sums["frontier"] += float(terms.frontier)
            sums["segments"] += float(terms.segments)
            sums["unreachable"] += float(terms.unreachable)
            if not math.isnan(terms.wake_probability):
                sums["wake"] += float(terms.wake_probability)
            if not math.isnan(terms.recovery):
                sums["recovery"] += float(terms.recovery)
            n += 1
    rule.train()
    out = {key: value / max(n, 1) for key, value in sums.items()}
    # Over the damaged crops, not over every crop.
    windows = max(sums["dmg_n"], 1.0)
    out["rmsd_dmg"] = sums["rmsd_dmg"] / windows
    out["rmsd_dmg_fit_intact"] = sums["rmsd_dmg_fit_intact"] / windows
    out["damaged"] = sums["damaged"] / windows
    out["dmg_n"] = sums["dmg_n"]
    out["n"] = float(n)
    return out


def report(scores: dict[str, float], identity: bool) -> str:
    lines = [
        f"  {'total':>8}{'fape':>8}{'rmsd':>9}{'alive':>8}"
        f"{'bond':>8}{'twist':>8}{'reach':>8}{'closures':>10}{'done':>7}"
    ]
    lines.append(
        f"  {scores['total']:>8.3f}{scores['fape']:>8.3f}"
        f"{scores['rmsd']:>7.2f} A{scores['alive']:>7.1%}"
        f"{scores['bond']:>8.3f}{scores['twist']:>7.1f} deg"
        f"{scores['reach']:>8.3f}"
        f"{scores['closures']:>10.1f}{scores['completion']:>7.3f}"
    )
    # **The regeneration headline, printed first because `rmsd` above is not
    # the answer when a window is damaged.** `rmsd` is over every residue and
    # the intact context dominates it: a 12-residue window in a 128-residue
    # crop can be filled catastrophically wrongly and move the total by under
    # an Angstrom. `rmsd_dmg` is the window alone, superposed as part of the
    # whole structure so it measures placement rather than plausible shape.
    # `baseline` is where the window started, which is what "learned nothing"
    # looks like here -- the equivalent of the 17.45 A the reconstruction arms
    # never left.
    if scores.get("move", 0) or scores.get("clash", 0):
        # Unweighted, like every other restraint, so `clash` is comparable
        # against a crystal structure's own 0.00002 at tolerance 0.5 A and
        # `move` against its own starting value rather than against anything
        # else's.
        lines.append(
            f"\n  move {scores['move']:>7.4f}   clash {scores['clash']:>8.5f}"
            "   (both unweighted; clash reads 0.00002 on a crystal)"
        )
    if scores.get("dmg_n", 0):
        # **Printed on every regeneration run, weighted or not, and the two
        # halves stay apart.** The anchor half is the one `--pairwise-weight`
        # charges and the one that carries placement; the window half is
        # charged by `--pairwise-window-weight` and is the control when that is
        # zero. Keeping them in separate columns is load-bearing rather than
        # tidy: a single number could fall because the window's internal shape
        # tidied up while its placement never moved, which is the failure the
        # project spent seven arms unable to see. Both printed unweighted and
        # in A^2, so they are comparable against the displacement they describe
        # and against an arm that did not use the term -- which is the whole
        # reason the objective computes them unconditionally (job 32405172).
        #
        # The line no longer claims which half is weighted, because since the
        # port that depends on the section: `report` is handed scores and not
        # settings, and the banner at the top of the run prints the weights.
        lines.append(
            f"\n  pairwise (A^2, unclamped): anchor "
            f"{scores['pair_anchor']:>8.2f}   window "
            f"{scores['pair_window']:>7.2f}   (both 0 on a crystal; each half "
            "has its own\n  weight -- see the banner.  The ideal-helix start "
            "reads 53/17 on the\n  LAPTOP's 412 and the cluster's are a "
            "different 412, so read\n  it against this run's own first "
            "evaluation)"
        )
    if scores.get("dmg_n", 0):
        lines.append(
            "\n"
            f"  regeneration: rmsd_dmg {scores['rmsd_dmg']:>6.2f} A over "
            f"{scores['damaged']:.1f} damaged residues "
            f"in {int(scores['dmg_n'])} of {int(scores['n'])} crops"
            "\n                fit_intact "
            f"{scores['rmsd_dmg_fit_intact']:>6.2f} A -- the same window with "
            f"the superposition fitted on the surviving context alone, which "
            f"is the number g22_random's 4.0 A bar is set on"
        )
    # The stall diagnostics. Read `done` beside `frontier`: a small completion
    # loss means "the rule wants to grow" only if the frontier is non-empty,
    # and with an empty frontier it means the term saw nothing at all.
    # `unreachable` is the one that says whether a stall is permanent.
    lines.append(
        f"\n  {'frontier':>9}{'wake p':>9}{'segments':>10}{'unreachable':>13}"
    )
    lines.append(
        f"  {scores['frontier']:>9.1f}{scores['wake']:>9.3f}"
        f"{scores['segments']:>10.1f}{scores['unreachable']:>13.1f}"
    )
    if identity:
        lines.append(
            f"\n  type NLL {scores['identity']:>6.3f} "
            f"(floor ln 20 = {math.log(20):.3f}), "
            f"recovery {scores['recovery']:>5.1%}"
        )
    lines.append(
        f"\n  Read rmsd and alive together: FAPE is a mean over what exists, so\n"
        f"  a low rmsd at a low alive fraction is the rule declining to grow."
    )
    return "\n".join(lines)


def build_schema() -> argparse.ArgumentParser:
    """Every setting a run has, as an argparse parser used as a *schema*.

    It is never asked to parse a command line. ``aanca.config`` reads names,
    types, defaults and choices off it, so a setting is declared exactly once
    and a config key cannot drift from the thing it sets. The reason it is an
    ``ArgumentParser`` rather than a dataclass or a dict is the fifty-odd
    comments below: they are the record of why each setting exists and what
    measurement forced it, and moving them would have meant rewriting them.

    Added when the project moved from command-line flags to named config
    sections; see ``aanca.config`` for why.
    """
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--split", default="train")
    parser.add_argument("--structures", type=int, default=400)
    parser.add_argument("--eval-structures", type=int, default=12)
    parser.add_argument("--updates", type=int, default=4000)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument(
        "--crop-size",
        type=int,
        default=128,
        help="a compromise between two opposing pressures, measured rather "
        "than guessed. max_births caps a step at 8, so a long crop cannot be "
        "completed inside the rollout and its alive fraction stops being a "
        "quantity the rule can move; but the crop's supervised interior -- "
        "which is what the identity loss scores -- is only 12.8 %% of a "
        "48-residue crop and 19.9 %% of a 64, against 54.8 %% at 128 and "
        "97.2 %% at 384. 128 keeps completion reachable (8 births a step over "
        "40 steps covers 107 residues) while leaving the sequence loss a real "
        "set to score. Geometry scores every alive residue regardless; see "
        "growth_objective on why those two sets differ.",
    )
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--truncate", type=int, default=12)
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument(
        "--native-edges", action="store_true",
        help=(
            "hold the rollout's neighbour SELECTION at the edge set the NATIVE "
            "coordinates select, instead of rebuilding it each step from the "
            "live ones. **THE TASK STATEMENT, not a ceiling.** The task this "
            "project is mapping is E(n)-equivariant Graph NCA's (TMLR 2024) -- "
            "realise coordinates for THIS graph -- where the target graph is "
            "the problem's own input, so reading it is the problem rather than "
            "a shortcut through it "
            "(docs/claims/the-task-is-to-realise-coordinates-for-a-given-"
            "contact-graph.md, decided 23 Nov). The contrary reading retired "
            "this setting on 9 Nov, as a leak of the structural-interaction "
            "topology an ablation on the rule would want to recover; that "
            "reasoning holds only under the discover-the-topology payoff, "
            "which the project has discarded, and it is recorded as superseded "
            "by a decision rather than as shown wrong. The ceiling that is "
            "still a ceiling is --move-weight, which supplies the ideal move: "
            "every arm that ran with native edges (g13, g15, g17, g18) also "
            "ran --move-weight 1.0, so their numbers are NOT comparable with a "
            "free-running one. Only the selection is held: distances, "
            "directions and the envelope are recomputed from the live "
            "coordinates every step, so with and without this on one rule is a "
            "one-variable comparison"
        ),
    )
    parser.add_argument("--update-schedule", default="bernoulli")
    parser.add_argument(
        "--pool-probability", type=float, default=0.0,
        help=(
            "probability that an update RESUMES a remembered end-state instead "
            "of starting from a fresh baseline. 0.0 reproduces every run before "
            "this setting exactly. The Growing-NCA sample pool, which is what "
            "makes persistence trainable: the rule then meets states it has "
            "already wandered into as INPUTS, rather than only ever seeing the "
            "baseline. Measured need -- the trained rule takes a window from "
            "7.78 A at its 120-step horizon to 16.5 A at 600, against a 12.23 A "
            "untrained baseline, so it does not hold what it builds. A state is "
            "only kept if it is no worse than that crop's own fresh baseline, "
            "because an unguarded pool would fill with 16 A states"
        ),
    )
    parser.add_argument(
        "--steps-min", type=int, default=0,
        help=(
            "when nonzero, draw each update's rollout length uniformly from "
            "[steps_min, steps] instead of always using steps. 0 reproduces "
            "every run before this setting. The other half of persistence: a "
            "fixed length teaches one trajectory of that length, and a length "
            "the rule cannot anticipate asks for a state that PERSISTS. Growing "
            "NCA draws its step count per sample and E(n)-GNCA trains over "
            "15-25 steps; this trainer has always used exactly 120. Cheaper "
            "than moving the supervised step, which would need surgery on "
            "growth_objective, and it is the same mechanism"
        ),
    )
    parser.add_argument("--coupling-radius", type=float, default=5.0)

    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--cward-only", action="store_true")
    parser.add_argument(
        "--birth", choices=("torsion", "cartesian", "free", "none"),
        default="cartesian",
    )
    parser.add_argument(
        "--lab-rotation", action="store_true",
        help=(
            "with --equivariant-move, make only the TRANSLATION local and "
            "leave the rotation exactly as g1-g9 had it. Built to find which "
            "half caused the ~1000-update phase transition on g10_equiv_ceil "
            "(twist 10 to 52 deg), and the answer is NEITHER: g8_ceiling has "
            "no local frame at all and breaks at the same update. What this "
            "flag did establish is that the transition's AMPLITUDE trebles "
            "with a local rotation -- 16.6/17.6 deg without it, 50.2/53.9 "
            "with -- so the conjugation makes the rule three times more "
            "sensitive to a break it does not cause"
        ),
    )
    parser.add_argument(
        "--equivariant-move", action="store_true",
        help=(
            "interpret the rule's emitted move in the residue's own N-CA-C "
            "frame instead of the lab frame. **Off is the behaviour that "
            "cannot work.** Perception is invariant by construction, so a "
            "lab-frame output is a direction the rule has no way to choose: "
            "the equivariance error is 0.36 A per step against a 1.32 A move, "
            "compounding over 120 steps, and it explains every arm from g1 to "
            "g9. Off by default so those arms stay reproducible, because they "
            "are the evidence for the bug"
        ),
    )
    parser.add_argument(
        "--clash-weight", type=float, default=0.0,
        help=(
            "weight on backbone van der Waals overlap, which this objective "
            "has never had -- nothing currently stops a regenerated loop "
            "passing straight through the protein. Physical and native-free, "
            "so it is the kind of loose restraint that keeps an output "
            "protein-like without telling the rule where anything goes"
        ),
    )
    parser.add_argument(
        "--clash-tolerance", type=float, default=0.5,
        help=(
            "Angstroms of overlap forgiven before the clash term charges. **Not "
            "a tuning knob**: at 0 a crystal structure reads 0.0258 A/atom and "
            "every bit of it is backbone hydrogen bonds, which are sub-van der "
            "Waals by construction, so training against it teaches the rule to "
            "break them. 0.5 zeroes that floor (1.5e-05) while still seeing a "
            "damaged window at 150x it. AF2's 1.5 is too permissive here -- the "
            "window reads exactly zero"
        ),
    )
    parser.add_argument(
        "--freeze-context", action="store_true",
        help=(
            "pin the surviving residues' geometry so ONLY the damaged window "
            "moves. They still tick, still perceive and still send messages -- "
            "`alive` gates the cell and `frozen` gates only its atoms -- so "
            "there is still a surviving context to regenerate from. Off by "
            "default because g1-g22 ran the context free, which was deliberate: "
            "whole-structure FAPE was meant to teach `leave the context alone` "
            "and so stop `emit nothing` being free. That enforcement was "
            "measured on 21 Nov and FAILS -- g22_random's implied context "
            "displacement is 1.20 A barely trained and 2.83 A settled, so "
            "training taught the rule to corrupt its own reference frame "
            "further. Regeneration only; ignored when nothing is damaged"
        ),
    )
    parser.add_argument(
        "--clash-bonded", action="store_true",
        help=(
            "score the i/i+1 atom pairs that are at or beyond "
            "CLASH_MIN_SEPARATION instead of dropping the bonded residue pair "
            "whole. 15 of the 25 pairs over N, CA, C, O, CB qualify, and they "
            "are the contacts phi and psi control -- so without this the term "
            "reads FLAT over the whole Ramachandran plane and nothing in the "
            "objective forbids an impossible backbone. Off by default only so "
            "g1-g22 reproduce; it raises the crystal floor, so re-read the "
            "floor before choosing a weight. See "
            "docs/claims/the-clash-term-does-not-see-the-ramachandran-plot.md"
        ),
    )
    parser.add_argument(
        "--move-weight", type=float, default=0.0,
        help=(
            "**the ceiling check, and not an objective.** Supervise each "
            "emitted move against the exactly computable ideal one, which "
            "hands the rule a bearing for every residue at every step. That "
            "is teacher forcing and it would make a success uninteresting, so "
            "it exists to answer the one question seven failed arms left open: "
            "can this architecture place residues correctly under ANY amount "
            "of supervision? If it can, a loose-restraint result means "
            "something; if it cannot, the constraint was never the objective "
            "but the 0.3 A step cap, the 12-step truncation window or one-hop "
            "perception. Run it short, read rmsd_dmg, and do not ship it"
        ),
    )
    parser.add_argument(
        "--pairwise-weight", type=float, default=0.0,
        help=(
            "weight on the UNCLAMPED CA-CA distance restraint between the "
            "damaged window and the intact context, in A^2. **The term the "
            "clamp leaves missing.** FAPE clamps at 10 A and clamp_max is flat "
            "above it, so a window starting 13.3 A out of place contributes a "
            "constant and no bearing -- which is consistent with every arm "
            "reporting exactly its own 12.23 A baseline. The published "
            "equivariant graph NCA trains on an all-pairs distance MSE and its "
            "authors call that loss necessary to uniquely identify the target "
            "state, because the nodes do not know their global location. This "
            "is that loss on the pairs that carry placement. Off by default, "
            "but measured and printed on every regeneration run regardless, so "
            "a weighted arm and an unweighted one are comparable"
        ),
    )
    parser.add_argument(
        "--pairwise-window-weight", type=float, default=0.0,
        help=(
            "weight on the WINDOW-TO-WINDOW half of the same unclamped CA-CA "
            "restraint, in A^2. **A second weight, not a change to what "
            "--pairwise-weight means**: that key stays anchor-only, so every "
            "arm g14 to g28 resolves to the objective it actually ran under "
            "and 0.0 here is bit-identical to the loss before this setting "
            "existed. The port sets it, because the published loss is over "
            "ALL pairs and its authors call that necessary to identify the "
            "target state uniquely (Ulban, 23 Nov; "
            "docs/claims/the-task-is-to-realise-coordinates-for-a-given-"
            "contact-graph.md). What is being overridden is a real "
            "measurement and it is worth knowing what kind: walking the "
            "window LINEARLY to its native pose makes this half rise from 8.7 "
            "to 44.7 A^2 before falling, because a straight line between two "
            "poses passes through a contracted intermediate -- so it says the "
            "straight line is a bad path, not that the loss is a bad "
            "objective, and gradient descent does not take the straight line. "
            "Watch pair_window, which is reported separately from pair_anchor "
            "on every run and stays so: a single number over both halves "
            "could fall because the window tidied its own shape while its "
            "placement never moved"
        ),
    )
    parser.add_argument(
        "--fape-weight", type=float, default=1.0,
        help=(
            "how hard FAPE pulls the structure onto the native. 1.0 is every "
            "run before 7 Nov, where it was not even a flag. **A loose value "
            "is the point**: FAPE is a restraint keeping the output "
            "protein-like, not the thing that teaches placement, because "
            "regeneration is meant to find a conformation that works and not "
            "to reproduce a crystal -- a binder interface regrown into "
            "something better than the original would score badly on FAPE and "
            "be the result we want. Reported unweighted either way, so the "
            "number stays comparable across arms"
        ),
    )
    parser.add_argument(
        "--damage", type=int, default=0,
        help=(
            "destroy a contiguous window of this many residues and keep every "
            "other residue at its crystal pose, so the rule regenerates a hole "
            "in an intact protein. 0 (the default) is whole-structure "
            "reconstruction from the baseline with one anchor per covalent "
            "run, which is what every arm before 7 Nov trained on and is a "
            "harder and different task. Requires --birth none. Read "
            "rmsd_dmg, not rmsd: the latter is dominated by the intact "
            "context, which starts correct"
        ),
    )
    parser.add_argument(
        "--fape-clamp", type=float, default=10.0,
        help=(
            "FAPE's clamp in Angstrom (AF2's value, and the default). Above it "
            "the error is exactly flat, so a residue 40 A out of place "
            "contributes a constant and no gradient"
        ),
    )
    parser.add_argument(
        "--fape-clamp-prob", type=float, default=1.0,
        help=(
            "probability that an update's FAPE is clamped; the rest are "
            "unclamped. 1.0 is every update, which is what every run before "
            "this flag did. AF2 uses 0.9. This exists because g6_noid froze "
            "at its initialisation with geometry as the entire objective, and "
            "the clamp keeps signal only on the near-diagonal pairs a "
            "self-placing baseline already satisfies exactly. The held-out "
            "evaluation is always clamped, so the reported fape stays "
            "comparable across arms"
        ),
    )
    parser.add_argument(
        "--identity-track", choices=("auto", "on", "off"), default="auto",
        help=(
            "whether to build the identity head and blind the perception. "
            "auto follows --identity-weight and is what every run before "
            "6 Nov did. Set it to on with --identity-weight 0 for the "
            "controlled ablation: identical rule, identical perception, no "
            "identity gradient"
        ),
    )
    parser.add_argument(
        "--initial", choices=("helix", "extended", "random"), default="helix",
        help=(
            "which baseline conformation --birth none starts from; ignored by "
            "every other mode. helix is the null model, since it is where "
            "untrained growth ends up; extended and random are elsewhere, so "
            "an arm that lands in the same place from two of them has not "
            "merely kept its initialisation"
        ),
    )
    # Zero by default so every mode but ``free`` is unchanged; the free mode
    # sets it below unless the caller asked for something else, because free
    # placement with no placement window is the Cartesian birth with its head
    # frozen and would measure nothing.
    parser.add_argument("--placement-steps", type=int, default=0)
    parser.add_argument("--placement-rotation", type=float, default=3.14159265)
    parser.add_argument("--placement-translation", type=float, default=4.0)
    parser.add_argument(
        "--morphogen",
        action="store_true",
        help=(
            "carry the chain-transported field from aanca.morphogen and feed "
            "it to perception: a route between two residues that does not "
            "depend on them being within the perception cutoff"
        ),
    )
    # **The network's size, which had no key at all until the port needed one.**
    # These two are not new architecture: they are the two width arguments
    # `AANCARule.__init__` has always taken, surfaced so a section can choose
    # them. Every run before this setting existed was built from the
    # constructor's own defaults, so 96 and 128 here reproduce all of them, and
    # the defaults are stated rather than left implicit for the same reason
    # `[base.inputs]` states everything: a change to the model's default must
    # not silently reinterpret a recorded arm.
    #
    # Why the port needs them: the published rule that succeeds at the
    # analogous task has ~5,000 parameters and ours is built at 229,588
    # (docs/claims/the-port-must-reproduce-the-published-result-on-point-
    # clouds-before-it-is-run-on-proteins.md, last line of the port table).
    # The banner already prints `rule.parameter_count()`, so an arm's size is
    # readable in its own log the moment it is set.
    #
    # **The floor is 17,552, not 5,000, and that is a fact about the heads and
    # the featuriser rather than about these keys.** Every head is
    # `Linear(state_dim, 64)` with the 64 hardcoded, `state_dim` is
    # `node_dim + hidden_dim`, and a growth rule's `node_dim` is 56 (32
    # featuriser channels plus the 24-channel closure block) -- so four heads
    # cost ~14.6 kparam at `hidden_dim = 1` and nothing in this constructor can
    # make them smaller. Measured counts are in the test beside this
    # (`tests/test_network_size.py`). Reaching the published 5 kparam would
    # need the head width exposed too, and it is NOT exposed here, because
    # doing so is a change to the model rather than a surfacing of it.
    parser.add_argument(
        "--hidden-dim", type=int, default=96,
        help=(
            "free hidden channels each residue carries between steps. "
            "`AANCARule`'s own default, and one of the two knobs that set the "
            "network's size; it widens the gated update AND every head, since "
            "a head reads `node_dim + hidden_dim`. NOT warm-startable across "
            "-- see WARM_START_MUST_MATCH"
        ),
    )
    parser.add_argument(
        "--message-dim", type=int, default=128,
        help=(
            "width of the edge embedding and the message MLP: the other size "
            "knob, and the larger of the two at the default (the edge embed "
            "and message MLP are 145,664 of the 229,588). `AANCARule`'s own "
            "default. NOT warm-startable across -- see WARM_START_MUST_MATCH"
        ),
    )
    parser.add_argument("--max-births", type=int, default=8)
    parser.add_argument("--max-rotation", type=float, default=0.1)
    parser.add_argument("--max-translation", type=float, default=0.3)
    parser.add_argument("--activation-init", type=float, default=-2.0)
    parser.add_argument(
        "--activation",
        choices=("sample", "threshold"),
        default="sample",
        help="how training draws the wake decision. 'sample' is the only one "
        "that carries a gradient to the activation head: the straight-through "
        "Bernoulli's derivative is (placed - parked).dL/dx, which is the whole "
        "credit signal for growth order. 'threshold' is for a probe.",
    )

    parser.add_argument("--bond-weight", type=float, default=BOND_WEIGHT)
    parser.add_argument("--completion-weight", type=float, default=COMPLETION_WEIGHT)
    parser.add_argument("--reach-weight", type=float, default=REACH_WEIGHT)
    parser.add_argument(
        "--orientation-weight", type=float, default=0.0,
        help=(
            "weight on relative_frame_restraint: how wrongly a peptide bond is "
            "rotated, against the crystal. Zero reproduces every run before "
            "2026-11-05 exactly, and the quantity is reported either way -- "
            "the probes put it at 15-17 degrees on g4, which alone accounts "
            "for the measured error at every length scale"
        ),
    )
    parser.add_argument(
        "--identity-weight",
        type=float,
        default=0.0,
        help="grow the sequence as well as the backbone. The balance probe "
        "measured 93.7 as the weight that matches FAPE's gradient. Turning "
        "this on implies blind perception, so the state carries no side chains "
        "and a newborn is not secretly its native type.",
    )
    parser.add_argument(
        "--identity-keep",
        type=float,
        default=2.0,
        help="bonus added to the currently-committed label's logit. **Not the "
        "model default of 8.0, deliberately.** Measured at initialisation on "
        "four validation crops, the growth type NLL reads 7.017 at keep 8.0, "
        "4.234 at 4.0, 3.753 at 2.0 and 3.659 at 0.0 against a floor of ln 20 "
        "= 3.00 -- so a keep of 8 costs 3.36 nats of pure self-reinforcement. "
        "It is not merely a bad starting point: the head's logits have a "
        "standard deviation near 1, so a bonus of 8 can never be overcome and "
        "the sequence freezes on whichever label was first sampled at random. "
        "That matters more here than in packing because a newborn arrives "
        "unlabelled and must decide. 2.0 is what v8c_if used to reach 36.8 %% "
        "recovery.",
    )
    parser.add_argument("--identity-start", default="masked")
    parser.add_argument("--identity-sampling", default="sample")
    parser.add_argument(
        "--eval-activation",
        choices=("sample", "threshold"),
        default="sample",
        help="'sample' matches training. 'threshold' takes logit > 0, which "
        "wakes nothing at the initial bias of -2 -- so it reports whether the "
        "head has learned to grow under a deterministic decision, which is a "
        "sharper claim and a useless one early.",
    )

    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tag", default="growth")
    parser.add_argument("--max-seconds", type=float, default=0.0)
    parser.add_argument("--stop-file", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--init-from",
        default="",
        help="start a NEW run from this checkpoint's weights and optimiser at "
        "update 0, for changing the rollout length without discarding the "
        "training already done. g2 needs it because g1's identity head reached "
        "22.7 %% recovery and its activation head reached a wake probability of "
        "1.000, and both are worth keeping while only --steps changes. The "
        "settings that define the data must match, for the same reason as in "
        "scripts/train.py: the eval split is restored with the weights, so a "
        "different pool would renumber it and score structures the source run "
        "trained on.",
    )
    return parser


def build_parser() -> argparse.ArgumentParser:
    """The actual command line: a config, a section, and resources.

    Nothing here changes a result. See ``aanca.config``.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="TOML config, e.g. configs/regeneration.toml")
    parser.add_argument(
        "--section",
        help="Which arm in the config to run. It is also the run tag, so the "
        "run directory cannot disagree with the settings that produced it.",
    )
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda")
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=0.0,
        help="Stop cleanly before a walltime; the restart chain sets it.",
    )
    parser.add_argument("--stop-file", default=None, help="Stop when this path appears")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue THIS run after a walltime. It changes nothing about "
        "what the run is, which is why it is not in the config; starting a "
        "new run from another run's weights is `init_from`, which is.",
    )
    parser.add_argument(
        "--list-sections",
        action="store_true",
        help="Print the arms this config defines and exit",
    )
    parser.add_argument(
        "--diff",
        metavar="SECTION",
        help="Print how --section differs from SECTION and exit. An arm's claim "
        "to be a single-variable comparison is checkable with this instead of "
        "by diffing two log headers by eye, which is how it was checked for "
        "the first fifteen arms.",
    )
    return parser


class _SkipUpdate(Exception):
    """This update produced nothing trainable; its evaluation still happens.

    Raised instead of `continue` inside the training loop. The difference is
    the whole fix: a `continue` skipped the held-out evaluation gate as well,
    so four runs came back with 38 or 39 history rows instead of 40 and g17's
    pre-registered `settled` pair did not exist
    (``docs/claims/a-skipped-update-silently-skips-its-evaluation.md``).
    """


def main() -> int:
    runtime = build_parser().parse_args()
    schema = build_schema()

    data = run_config.load(runtime.config)
    if runtime.list_sections:
        for name in run_config.sections(data):
            print(name)
        return 0
    if not runtime.section:
        print(
            "error: --section is required. This config defines: "
            + (", ".join(run_config.sections(data)) or "(none)")
        )
        return 2
    run_config.check_base_is_complete(data, schema)
    inputs = run_config.resolve(data, runtime.section)
    args = run_config.to_namespace(schema, inputs, runtime.section, runtime)

    if runtime.diff:
        other = run_config.to_namespace(
            schema, run_config.resolve(data, runtime.diff), runtime.diff, runtime
        )
        rows = [
            (key, getattr(other, key), getattr(args, key))
            for key in sorted(vars(args))
            if key != "tag" and getattr(args, key) != getattr(other, key)
        ]
        print(f"{runtime.diff} -> {runtime.section}")
        if not rows:
            print("  (identical; these are the same arm under two names)")
        for key, was, now in rows:
            print(f"  {key}: {was!r} -> {now!r}")
        print(f"  {len(rows)} setting(s) differ")
        return 0

    print(f"config     : {runtime.config} [{runtime.section}]")


    if args.birth == "free" and args.placement_steps == 0:
        # Free placement with no placement window is the Cartesian birth with
        # its head held at zero: the newborn would sit at the reference pose
        # and be allowed 0.1 rad and 0.3 A per step to leave it, which over a
        # rollout cannot undo an inherited orientation (the coalescence probe's
        # r = 0.970 between junction gaps and accumulated drift). Defaulted
        # rather than required, because a run with the window at zero would
        # produce a plausible-looking null that measures nothing.
        args.placement_steps = 8
        print(
            "note: --birth free with no --placement-steps; defaulting to 8. "
            "Placement *is* relaxation under this mode, so a newborn needs a "
            "window in which it may travel further than a settled residue."
        )

    if args.birth == "none":
        if args.placement_steps:
            # Not defaulted up, unlike ``free``. Under ``none`` there is no
            # birth event to recover from -- every residue is placing itself
            # from step 0 and has the whole rollout to do it, so the tight
            # bound is the regime rather than a restriction. 120 steps at
            # 0.1 rad is 12 radians of available rotation and 36 A of travel,
            # which is not the binding constraint. And a window here would let
            # all R residues move 4 A independently on the same step, which is
            # a shredded chain and not a placement.
            print(
                f"note: --placement-steps {args.placement_steps} with --birth "
                "none lets every residue move its full placement bound at "
                "once, which breaks the chain rather than placing it. The "
                "tight per-step bound is the intended regime here."
            )
        if args.seeds != 1:
            print(
                f"note: --seeds {args.seeds} is ignored under --birth none. "
                "Every slot is alive from step 0, and what keeps its crystal "
                "pose is "
                + (
                    f"everything outside the {args.damage}-residue damaged "
                    "window"
                    if args.damage > 0
                    else "one residue per covalent run, which is the same "
                    "information budget a grown run gets from its seeds"
                )
                + "."
            )
    if args.equivariant_move:
        # **Name what this is comparable with, in the artefact.** The project's
        # own rule, and it applies to an architecture flag as much as to a task
        # change: an arm with this on differs from one without it in what the
        # frame head's weights *mean*, so a warm start across it is invalid
        # (hence `equivariant_move` in WARM_START_MUST_MATCH) and the seconds
        # per update are ~20 % higher, which is the frame transform and not a
        # regression. Every other column is directly comparable, which is the
        # point of running it as a single-variable arm.
        print(
            "EQUIVARIANT MOVE: the emitted move is read in each residue's own "
            "N-CA-C frame. Comparable column-for-column with an otherwise "
            "identical --equivariant-move-off arm; NOT warm-startable across "
            "the flag, and ~20% slower per update by construction."
            + (
                " TRANSLATION ONLY: the rotation is left in the lab frame, so "
                "this differs from a full --equivariant-move arm in one thing."
                if args.lab_rotation else ""
            )
        )
    if args.move_weight:
        print(
            f"CEILING CHECK: --move-weight {args.move_weight:g} supervises "
            "every emitted move against the ideal one. This is teacher "
            "forcing and a diagnostic -- it answers whether the architecture "
            "CAN place residues, not whether it can learn to. Do not read a "
            "good rmsd_dmg here as a result, and do not compare it with an "
            "arm that did not use it."
        )
    if args.damage > 0:
            # **Say which task this is, in the banner, because the held-out
            # numbers are not comparable with a reconstruction run's.** fape
            # and twist are means over residue pairs and bonded pairs, and
            # with the context intact most of those pairs are already correct:
            # an untrained rule scores fape 0.19 and twist 10.7 deg here
            # against 0.84 and 64.4 on whole-structure reconstruction. Reading
            # one against the other would look like a breakthrough.
            print(
                f"REGENERATION: a {args.damage}-residue window is destroyed "
                "and every other residue STARTS at its crystal pose. Read "
                "rmsd_dmg, not rmsd -- the latter is dominated by the intact "
                "context. fape, twist and bond are not comparable with a "
                "--damage 0 run's; bond is high by design because the "
                "window's C-ward join starts open and closing it is the task."
            )
            # **Says which, because "keeps its crystal pose" was wrong.** The
            # banner claimed it for two months while the rule moved every
            # residue: measured on g22_random, the implied context displacement
            # is 1.20 A barely trained and 2.83 A settled.
            if args.freeze_context:
                print(
                    "  FROZEN CONTEXT: only the damaged window's atoms move. "
                    "The surviving residues still tick, perceive and send "
                    "messages; their geometry is pinned for the whole rollout. "
                    "NOT comparable column-for-column with g1-g22, which all "
                    "ran the context free -- fape and rmsd in particular are "
                    "different quantities when 116 of 128 residues cannot move."
                )
            else:
                print(
                    "  CONTEXT IS FREE: the rule moves the surviving residues "
                    "too, and whole-structure FAPE is the only thing asking it "
                    "not to. Measured on g22_random, that enforcement fails -- "
                    "context displacement 1.20 A untrained, 2.83 A settled. "
                    "Use --freeze-context to pin it."
                )

    if args.identity_weight and args.birth == "torsion":
        # Not fatal, but worth saying: a torsion birth reads the parent's type
        # to pick its geometry, and under a blind rollout the newborn has no
        # type yet. Cartesian birth is type-independent, which is why it is
        # the default here.
        print(
            "note: --birth torsion with an identity weight places a newborn "
            "from torsions while its type is still unknown; cartesian birth "
            "is type-independent and is the default for this reason."
        )

    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    splits = read_manifest(MANIFEST)
    if args.split not in splits:
        print(f"no split {args.split!r}; available: {sorted(splits)}")
        return 1
    available = on_disk(splits[args.split])
    if not available:
        print(f"no coordinates in {PDB} -- run scripts/fetch_structures.py")
        return 1

    wanted = args.structures + args.eval_structures
    # **`catalogue`, not `pool`.** The Growing-NCA sample pool below is also
    # called `pool`, in the same function scope, and shadows this list from
    # its assignment onward. That collision cost run 33304426: the checkpoint
    # writer's `pool[i].pdb_id` resolved to the sample pool, which is keyed by
    # `(structure index, crop seed)` tuples, so an integer index could never
    # be a key and every run raised `KeyError` at its first best checkpoint.
    catalogue = available[:wanted] if len(available) >= wanted else available
    dataset = RepackingDataset(
        catalogue,
        concentrations=(0.0,),
        crop_size=args.crop_size,
        device=device,
        cache_limit=max(len(catalogue), 1),
    )
    indices = list(range(len(catalogue)))
    random.Random(args.seed).shuffle(indices)
    eval_indices = indices[: args.eval_structures]
    train_indices = indices[args.eval_structures :]
    if not train_indices:
        print("no training entries left after holding some out")
        return 1

    rule = build_rule(args).to(device)
    optimiser = torch.optim.Adam(rule.parameters(), lr=args.lr)

    config = build_config(args, args.activation)
    eval_config = build_config(args, args.eval_activation)

    out_dir = RUNS / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    # The run carries its own settings, fully resolved, so a finished run does
    # not depend on a config file that has since moved on.
    #
    # **Segment 1 writes config.toml and later segments write their own file.**
    # Overwriting it was the original behaviour and it was wrong in the one
    # case it mattered: the comment used to say a snapshot that changed
    # between segments "is the thing worth seeing in a diff", and then erased
    # the only copy to diff against. runs/ is gitignored, so there was no other
    # record. The resume check below now refuses a changed setting outright,
    # and these files are the evidence for what it refused.
    snapshot_text = run_config.snapshot(args, args.tag, runtime.config)
    snapshot_path = out_dir / "config.toml"
    if snapshot_path.exists() and snapshot_path.read_text(
        encoding="utf-8"
    ) != snapshot_text:
        snapshot_path = out_dir / f"config.segment{chain_segment()}.toml"
    snapshot_path.write_text(snapshot_text, encoding="utf-8")
    last_path = out_dir / "last.pt"
    stop_file = Path(args.stop_file) if args.stop_file else out_dir / "STOP"

    start_update = 0
    best = float("inf")
    if args.init_from and not (args.resume and last_path.exists()):
        warm = ckpt.load(Path(args.init_from), map_location=device)
        stored = warm.get("args") or {}
        # **A key the checkpoint does not carry means the setting's default,
        # not ``None``.** Settings are added over a project's life, and a run
        # from before one was added is the run that setting's default
        # describes: every checkpoint between 9 and 23 Nov predates
        # ``native_edges`` coming back and every one of them perceived by
        # rebuilt k-NN, which is `native_edges = false`. Comparing a missing
        # key against ``False`` as ``None`` would refuse every one of those
        # warm starts, and a check that cries wolf is a check that gets
        # deleted. The pre-9-Nov checkpoints that really did train on native
        # edges carry the key, with ``True`` in it, so the case this guards is
        # the one it still catches.
        schema_defaults = {
            action.dest: action.default
            for action in build_schema()._actions  # noqa: SLF001
        }
        was_stored = {
            key: stored.get(key, schema_defaults.get(key))
            for key in WARM_START_MUST_MATCH
        }
        changed = {
            key: (was_stored[key], vars(args).get(key))
            for key in WARM_START_MUST_MATCH
            if was_stored[key] != vars(args).get(key)
        }
        if changed:
            detail = ", ".join(
                f"{key}: checkpoint {was!r}, now {now!r}"
                for key, (was, now) in sorted(changed.items())
            )
            print(
                "--init-from needs a checkpoint over the same structures, "
                "because its eval split is restored with the weights "
                f"({detail}). Drop --init-from to start from scratch."
            )
            return 1
        rule.load_state_dict(ckpt.rule_weights(warm))
        if "optimiser" in warm:
            optimiser.load_state_dict(warm["optimiser"])
        # The source run's split, so the held-out set stays held out. Without
        # this the new run would reshuffle and score structures g1 trained on,
        # which is the same fault scripts/score_identity.py was written to fix.
        if warm.get("eval_indices"):
            eval_indices = list(warm["eval_indices"])
            train_indices = [i for i in indices if i not in set(eval_indices)]
        print(
            f"warm-started from {args.init_from} at its update "
            f"{warm.get('update', '?')}, continuing at update 0"
        )
    if args.resume and last_path.exists():
        state = ckpt.load(last_path, map_location=device)
        # **The check this script spent fifteen arms without.** ``scripts/train.py``
        # has had ``ckpt.check_fingerprint`` since the packing runs; this
        # trainer never called it, so a resume restored weights, optimiser,
        # update counter and RNG while asking nothing about whether the
        # settings were the ones that produced them. With a 24 h chain that is
        # not a theoretical hole: edit a section while segment 1 is in flight
        # and segment 2 continues a different experiment on segment 1's
        # weights, silently, on the same curve.
        #
        # ``updates`` is excluded because extending a run is the legitimate
        # reason to change a section mid-chain, and the runtime keys are
        # excluded because they are a resource and differ every segment by
        # design (``max_seconds`` comes from the allocation).
        drifted = run_config.resume_drift(state.get("args") or {}, args)
        if drifted:
            detail = "\n".join(
                f"    {key}: checkpoint {was!r}, config now {now!r}"
                for key, (was, now) in drifted.items()
            )
            print(
                f"refusing to resume {last_path}: the config no longer "
                f"describes the run in it.\n{detail}\n"
                "Resuming would splice two experiments into one curve. Either "
                "restore those settings, or give the variant its own section "
                "and run it as a new arm."
            )
            return 1
        rule.load_state_dict(state["rule"])
        optimiser.load_state_dict(state["optimiser"])
        start_update = int(state["update"])
        best = float(state.get("best", float("inf")))
        ckpt.set_rng_state(state["rng"])
        ckpt.restore_python_rng(rng, state["python_rng"])
        print(f"resumed from {last_path} at update {start_update}")

    # **Resolved once, before the first update, not inside the checkpoint
    # writer.** That is where it was, and run 33304426 spent nine minutes and
    # a full held-out evaluation before dying on it. A run that cannot name
    # the proteins it held out should refuse in the first second, when the
    # only thing lost is the queue wait.
    try:
        eval_pdb_ids = [catalogue[i].pdb_id for i in eval_indices]
    except (IndexError, KeyError, AttributeError) as problem:
        print(
            f"cannot resolve eval_indices against this {len(catalogue)}-structure "
            f"catalogue: {problem!r}. These ids are what lets a probe refuse a "
            "pool mismatch instead of silently measuring different proteins, so "
            "this refuses rather than training a run whose checkpoints could not "
            "be checked."
        )
        return 1

    print(
        f"device {device}, split {args.split}: {len(train_indices)} training, "
        f"{len(eval_indices)} held out (disjoint)"
    )
    print(
        f"{rule.parameter_count()} parameters, {args.seeds} seed(s), "
        f"{args.steps} steps, {args.birth} birth, crop {args.crop_size}, "
        f"activation bias {args.activation_init}"
        + (f", {args.initial} baseline" if args.birth == "none" else "")
    )
    print(
        f"weights: bond {args.bond_weight:g}, completion "
        f"{args.completion_weight:g}, reach {args.reach_weight:g}, identity "
        f"{args.identity_weight:g}, orientation "
        f"{args.orientation_weight:g}, fape {args.fape_weight:g}"
        + (f", move {args.move_weight:g}" if args.move_weight else "")
        + (
            f", clash {args.clash_weight:g} (tol {args.clash_tolerance:g} A)"
            if args.clash_weight
            else ""
        )
        + (
            f", pairwise {args.pairwise_weight:g} (unclamped, A^2)"
            if args.pairwise_weight
            else ""
        )
        # Named as the half it charges, not as "pairwise" again: the banner is
        # how an arm says which of the two pair sets its loss was over, and
        # "pairwise 0.01" alone has meant anchor-only for every arm so far.
        + (
            f", pairwise-window {args.pairwise_window_weight:g} "
            "(the window-to-window half; FULL pair set)"
            if args.pairwise_window_weight
            else ""
        )
    )
    if args.fape_clamp != 10.0 or args.fape_clamp_prob != 1.0:
        # Only when it is not AF2's, so every earlier run's banner is unchanged
        # and the line's presence is itself the flag that this arm differs.
        print(
            f"FAPE clamp {args.fape_clamp:g} A on {args.fape_clamp_prob:.0%} of "
            "updates; held-out evaluation always clamped at 10 A"
        )
    # **Say whether the seed count can reach the whole crop.** A crop is a
    # spatial ball, so it contains several covalent runs, and growth cannot
    # cross a chain break -- g2 stalled at 55.5 % alive with an empty frontier
    # for exactly this reason. Measuring it here means a seed-starved run
    # announces itself rather than being diagnosed afterwards from a flat
    # alive fraction.
    sampled = []
    probe_rng = random.Random(args.seed)
    for index in train_indices[: min(8, len(train_indices))]:
        try:
            probe_topo, _n, _c, _u = dataset.load_crop(index, rng=probe_rng)
        except Exception:
            continue
        sampled.append(count_runs(growth_links(probe_topo)))
    if sampled:
        mean_runs = sum(sampled) / len(sampled)
        print(
            f"covalent runs per crop: mean {mean_runs:.1f} "
            f"(range {min(sampled)}-{max(sampled)}) over {len(sampled)} crops; "
            f"{args.seeds} seeds"
        )
        if args.seeds < mean_runs:
            print(
                f"  WARNING: fewer seeds than runs, so about "
                f"{mean_runs - args.seeds:.1f} runs per crop get no seed and "
                "can never be reached.\n  The alive fraction is capped below 1 "
                "by topology and no step budget will lift it."
            )
    print(
        "Read `twist` first and `alive` second. Twist is the mean geodesic "
        "error of a\nbonded pair's relative rotation, in degrees: 0 on a "
        "crystal structure, 84 for an\nuntrained rule, and 90.2 on trained g4 "
        "-- so eight thousand updates made it six\ndegrees worse while the "
        "alive fraction went from 63 % to 97 %. The growth\nobjective trained "
        "coverage and did not train conformation, which is what\n"
        "--orientation-weight exists to change. If twist does not fall, "
        "nothing else in\nthis run matters.\n"
    )

    started = time.perf_counter()
    #: Updates dropped for a non-finite gradient. Reported at the end, because
    #: a run that silently skipped a third of its updates is not the run its
    #: own log claims to be.
    skipped_updates = 0
    history_path = out_dir / "history.json"
    history: list[dict] = []
    if args.resume and history_path.exists():
        try:
            history = json.loads(history_path.read_text(encoding="utf-8"))
            # A resumed segment may start before the last recorded eval if the
            # previous one died between the history write and the checkpoint,
            # so drop anything at or past where this segment begins rather
            # than leaving two rows for one update.
            history = [row for row in history if row.get("update", 0) <= start_update]
        except (OSError, ValueError) as problem:
            print(f"  ignoring unreadable {history_path}: {problem}", flush=True)
            history = []

    recent: dict[str, list[float]] = {
        key: []
        for key in ("total", "fape", "rmsd", "alive", "recovery", "twist")
    }

    # **The sample pool, keyed by (structure index, crop seed).** Not by index
    # alone: ``load_crop`` re-crops on every visit, so the same index yields a
    # different topology each time and a state grown on one crop is meaningless
    # on another. Its own docstring says the returned seed "is the only way a
    # caller holding a state from an earlier sample can pair it with the
    # topology it belongs to", which is this caller.
    pool: dict[tuple[int, int | None], GrowthPoolEntry] = {}

    for update in range(start_update + 1, args.updates + 1):
        try:
            resume: GrowthPoolEntry | None = None
            if args.pool_probability > 0 and pool and rng.random() < args.pool_probability:
                key = rng.choice(sorted(pool, key=lambda k: (k[0], k[1] or -1)))
                index, crop_seed = key
                # **Both pool failures fall through to a fresh draw rather than
                # spending the update.** A dropped entry is a statement about the
                # pool, not about this update: the update would have drawn a fresh
                # crop had the pool not been consulted, so that is what it does.
                # Before this, a pool miss cost a training step AND -- through the
                # gate below -- that update's held-out evaluation.
                try:
                    topo, native, _crop, _used = dataset.load_crop(
                        index, seed_residue=crop_seed, rng=rng
                    )
                except Exception:
                    pool.pop(key, None)
                else:
                    resume = pool[key]
                    if resume.coords.shape[0] != topo.n_residues:
                        # The crop did not reproduce. Drop the entry rather than
                        # resume a state against a topology it was not grown on.
                        pool.pop(key, None)
                        resume = None
            if resume is None:
                index = rng.choice(train_indices)
                try:
                    topo, native, _crop, crop_seed = dataset.load_crop(index, rng=rng)
                except Exception:
                    raise _SkipUpdate
                key = (index, crop_seed)
            if topo.n_residues < 12:
                raise _SkipUpdate
            generator = torch.Generator().manual_seed(args.seed * 1_000_003 + update)
            step_config = config
            if args.steps_min:
                step_config = dataclasses.replace(
                    config, steps=rng.randint(args.steps_min, args.steps)
                )
            terms, result = growth_objective(
                rule, native, topo, step_config,
                resume_from=resume,
                generator=generator,
                bond_weight=args.bond_weight,
                completion_weight=args.completion_weight,
                identity_weight=args.identity_weight,
                identity_start=args.identity_start,
                reach_weight=args.reach_weight,
                fape_weight=args.fape_weight,
                move_weight=args.move_weight,
                clash_weight=args.clash_weight,
                clash_tolerance=args.clash_tolerance,
                clash_bonded=args.clash_bonded,
                pairwise_weight=args.pairwise_weight,
                pairwise_window_weight=args.pairwise_window_weight,
                freeze_context=args.freeze_context,
                # **Training only.** The held-out evaluation above keeps the clamp
                # unconditionally, because a reported `fape` has to mean the same
                # thing across arms -- an unclamped held-out score is a different
                # quantity from every other run's and the two would be silently
                # plotted against each other.
                fape_clamp=args.fape_clamp,
                fape_clamp_prob=args.fape_clamp_prob,
                orientation_weight=args.orientation_weight,
                damage=args.damage,
                native_edges=args.native_edges,
            )
            if not torch.isfinite(terms.total):
                raise _SkipUpdate
            optimiser.zero_grad()
            terms.total.backward()
            # **A finite loss does not imply a finite gradient, and clipping turns
            # one infinity into NaN parameters.** This is what killed g2 at update
            # ~1375 and g3 within its first sixty, and the guard above cannot see
            # it: ``terms.total`` was finite in both cases.
            #
            # Measured directly. Give one entry of one gradient an infinity, then
            # clip to 1.0: ``clip_grad_norm_`` computes ``total_norm = inf``, so the
            # scale factor is ``clip / inf = 0``, and ``0 * inf = NaN``. The
            # parameters holding that gradient go NaN on ``step()``, and if they sit
            # in the shared trunk every logit downstream is NaN -- which is exactly
            # the "6912 of 6912 identity logits non-finite" the rollout guard
            # reported, rather than the handful a local fault would give.
            #
            # So the gradient is checked before it is allowed to touch the weights.
            # Skipping the update is right rather than clamping: an infinite
            # gradient means this rollout produced something the objective cannot
            # price, and a clamped version of it is a fabricated direction.
            finite_grad = all(
                torch.isfinite(p.grad).all()
                for p in rule.parameters()
                if p.grad is not None
            )
            if not finite_grad:
                skipped_updates += 1
                optimiser.zero_grad(set_to_none=True)
                if skipped_updates in (1, 10, 100) or skipped_updates % 500 == 0:
                    print(
                        f"  update {update}: non-finite gradient with a finite "
                        f"loss ({float(terms.total.detach()):.3f}); skipped. "
                        f"{skipped_updates} so far.",
                        flush=True,
                    )
                raise _SkipUpdate
            torch.nn.utils.clip_grad_norm_(rule.parameters(), args.clip)
            optimiser.step()

            # **Write the end-state back, but only if it is worth resuming.**
            # The bar is that crop's own fresh baseline, remembered the first time
            # the crop was seen, so there is no threshold to pick and it
            # self-calibrates per protein. Without the guard the pool fills with
            # the states the rule diverges into -- measured at 16.5 A against a
            # 12.23 A baseline -- and training on those is training on its own
            # failure
            # (docs/claims/the-rule-has-no-attractor-past-its-training-horizon.md).
            if args.pool_probability > 0:
                bar = (
                    resume.baseline_rmsd if resume is not None
                    else terms.start_rmsd_damaged
                )
                reached = terms.rmsd_damaged
                if (
                    bar is not None
                    and reached is not None
                    and reached <= bar
                    and terms.damaged_mask is not None
                ):
                    state = result.state
                    pool[key] = GrowthPoolEntry(
                        coords=state.coords.detach().clone(),
                        hidden=state.hidden.detach().clone(),
                        damaged=terms.damaged_mask.clone(),
                        identity=(
                            state.identity.detach().clone()
                            if state.identity is not None else None
                        ),
                        baseline_rmsd=bar,
                    )
                else:
                    pool.pop(key, None)

            recent["total"].append(float(terms.total.detach()))
            recent["fape"].append(float(terms.fape))
            recent["rmsd"].append(float(terms.rmsd))
            recent["alive"].append(float(terms.alive_fraction))
            recent["twist"].append(float(terms.orientation_degrees))
            if not math.isnan(terms.recovery):
                recent["recovery"].append(float(terms.recovery))

            if update % max(args.eval_every // 4, 1) == 0:
                done = update - start_update

                def mean(key: str) -> float:
                    values = recent[key]
                    return sum(values) / max(len(values), 1)

                line = (
                    f"  {update:>6}  total {mean('total'):>8.3f}  "
                    f"fape {mean('fape'):>6.3f}  rmsd {mean('rmsd'):>6.2f} A  "
                    f"alive {mean('alive'):>5.1%}"
                )
                line += f"  twist {mean('twist'):>4.1f}d"
                if args.identity_weight:
                    line += f"  rec {mean('recovery'):>5.1%}"
                line += f"  {(time.perf_counter() - started) / max(done, 1):>5.2f} s/u"
                print(line, flush=True)
                for values in recent.values():
                    values.clear()

        except _SkipUpdate:
            # The update produced nothing trainable. Its EVALUATION still
            # happens, which is the whole point of this block: the gate
            # below used to sit after every `continue`, so a crop that
            # failed to load took that update's held-out row with it.
            pass

        if update % args.eval_every == 0 or update == args.updates:
            scores = score(rule, dataset, eval_indices, args, eval_config)
            print(f"\nheld out after {update} updates "
                  f"({args.eval_activation} activation):")
            print(report(scores, bool(args.identity_weight)) + "\n", flush=True)
            # **The held-out curve, written to disk as well as printed.**
            # Without this a growth run's curve exists only in its SLURM
            # ``.out`` and is lost with it, which is why comparing arms needs
            # ``scripts/compare_growth_logs.py`` to parse logs at all.
            # ``train.py`` has written one since v1; this is the same file in
            # the same place, appended rather than rewritten so a resumed
            # segment extends the curve instead of starting it again.
            history.append({"update": update, **scores})
            try:
                # ``json_safe``, not a bare dump: a non-finite score becomes a
                # bare ``NaN`` token, which is not valid JSON, and a strict
                # reader then refuses the whole curve over one absent number.
                history_path.write_text(
                    json.dumps(json_safe(history), indent=1), encoding="utf-8"
                )
            except OSError as problem:
                # A failed write must not kill a run that is otherwise fine:
                # the log still has the numbers, which is the situation every
                # growth run before this one was in.
                print(f"  could not write {history_path}: {problem}", flush=True)
            if scores["total"] < best:
                best = scores["total"]
                # The arguments travel with the weights. Without them a probe
                # pointed at best.pt reads an empty dict and quietly
                # substitutes its own defaults for the run's seeds, steps and
                # birth mode -- twice on 6 Nov, producing one diverged table
                # and one that measured a grown rollout for a self-placing run.
                ckpt.save(
                    out_dir / "best.pt",
                    {
                        "state_dict": rule.state_dict(),
                        "args": recorded_args(args),
                        "runtime": runtime_args(args),
                        "eval_indices": eval_indices,
                        # **The ids as well as the positions.** `eval_indices`
                        # are offsets into `available[:structures +
                        # eval_structures]`, so the same integer names a
                        # DIFFERENT protein on a differently sized pool -- the
                        # laptop has 954 structures available against Bunya's
                        # 23,760, and nothing in a checkpoint could detect that
                        # until now. A probe that resolves these indices can
                        # assert these ids and fail loudly instead of
                        # measuring the wrong proteins in silence. Added 21 Nov
                        # on exactly that hazard being found in
                        # `scripts/geometric_floor.py`.
                        "eval_pdb_ids": eval_pdb_ids,
                        "update": update,
                    },
                )
                print("  new best, checkpointed\n", flush=True)
            ckpt.save(
                last_path,
                {
                    "rule": rule.state_dict(),
                    "optimiser": optimiser.state_dict(),
                    "update": update,
                    "best": best,
                    "rng": ckpt.rng_state(),
                    "python_rng": rng.getstate(),
                    "args": recorded_args(args),
                    "runtime": runtime_args(args),
                    "eval_indices": eval_indices,
                    # The resume checkpoint carries the ids too, so a probe
                    # pointed at last.pt is as checkable as one pointed at
                    # best.pt rather than falling back to a warning.
                    "eval_pdb_ids": eval_pdb_ids,
                },
            )

        if stop_file.exists():
            print(f"stopped at update {update} by {stop_file}")
            return ckpt.UNFINISHED
        if args.max_seconds and time.perf_counter() - started > args.max_seconds:
            print(f"stopped at update {update} after {args.max_seconds:g} s")
            return ckpt.UNFINISHED

    minutes = (time.perf_counter() - started) / 60
    print(f"done in {minutes:.1f} min; {out_dir}")
    if skipped_updates:
        done = max(args.updates - start_update, 1)
        print(
            f"{skipped_updates} of {done} updates were skipped for a "
            f"non-finite gradient ({skipped_updates / done:.1%}). A large "
            "share means the run trained on far fewer updates than its tag "
            "says and the objective is producing gradients it cannot price."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
