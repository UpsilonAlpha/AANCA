---
type: claim
status: open
sources: [argmap.py, test_conditioned.py, RFD4-Proteina scoping session]
---

# Nothing was caught today by judgement in the moment: it was caught by a check written earlier or by an outside reader, and the reader's project has now closed

The RFD4-Proteina session's closing observation, put accurately against itself:

> The map refusing to flatter me was not restraint on my part: I tried to
> promote two claims an hour after the result landed and a check written in
> November stopped me. And ending on the number rather than the argument was
> not discipline either -- the brief I wrote made the decisive control
> conditional on passing, and an agent declined to follow it. Both times the
> thing that held was a mechanism someone had put in place earlier, not
> judgement in the moment.

**The same audit of this project's day gives the same answer.**

## What held, and all of it predates the work

  * **The argmap's finding [1]** -- a `supported` claim whose every underlying
    observation is `evidence: ours` -- which is why today's claims are filed
    `open` while the observations beneath them are `supported`. Honoured
    without my noticing it was load-bearing.
  * **The protected-file digest pin**, which forced the
    subclass-plus-wrapper-trainer pattern three separate times rather than
    letting four files be edited, and which turned out to be *functional*: the
    probes refuse a checkpoint missing a schema key, and editing those files
    would have broken them against the refuted MVP's own checkpoint.
  * **Gates registered before the runs.** `+1.632` was reported as a failure by
    the agent that produced it, and `rule < oracle_scale` was fixed before the
    narrow-band data existed rather than after seeing it.

## What failed, and it was judgement every time

Four errors today, and **not one was caught by me**:

  1. The prediction that local signal must sit in the small-sigma bins --
     refuted by the measurement the probe was built to make.
  2. The chain-break alarm, where I measured contiguous windows the trainer
     never constructs.
  3. The "void gate" claim, where I asserted the probe rolled an energy
     checkpoint through the wrong field; the rule had no `phi_x` to roll
     through.
  4. The prior-art sign error, mapping a positive control onto control tasks
     and selectivity, which are opposite in sign.

Three were caught by an outside reader and one by a subagent checking a premise
instead of working around it. **The common factor in the failures is that they
were all plausible**, and the common factor in the catches is that something
outside my own reasoning looked.

## And the consequence, which is the point of writing this down

**The outside reader has gone.** That project is closed -- thesis
`unsupported`, gate answered, map triaged, nothing running. Four of today's
corrections came from it, and from here there is no second party with an
interest in checking.

So the mechanisms have to carry what the reader was carrying, and the two
cheapest are already identified:

  1. **Briefs must list controls and naive baselines as required outputs with
     no outcome gating**, since the decisive number in the other project exists
     only because an agent declined to follow a brief that made the control
     conditional on passing.
  2. **Subagents must be asked to flag contradicted premises rather than work
     around them.** Three of the four catches above arrived that way, including
     the one that found a `1/sigma^2` bug in another project's spec. It is a
     line in a brief and it has paid for itself four times.

**Neither is a substitute for a reader, and this note should not pretend
otherwise.** A mechanism catches the error it was written for; a reader catches
the one nobody anticipated, which is the class all four of today's errors
belonged to.

## supports

- [[the-architecture-turns-protein-structure-questions-into-ablations-with-controls]]

## CORRECTION, within hours: the reader has not gone, and it caught a fifth

The section above says *"The outside reader has gone... from here there is no
second party with an interest in checking."* **That was wrong, and it was wrong
in the direction that flatters the conclusion it was drawn for.**

The RFD4-Proteina session reopened on a new scoping question and immediately
caught error five: this project wrote that **phi/psi are determined by the CA
trace**, and they are not -- they are dihedrals over N, CA, C. The conclusion
drawn from that premise may still hold by a different route (neighbouring CAs
strongly constrain phi/psi, which is the basis of CA-to-full-backbone
reconstruction), so **the right conclusion was reached from a false premise**,
which is worse than being wrong, because it survives inspection.

Five errors, five caught from outside, none by me. The *pattern* in the section
above is confirmed and strengthened. What was wrong was the **inference about
the future**: a closed thesis is not a closed reader, and treating "that
project ended" as "that reader is gone" was a prediction dressed as an
observation.

**The consequence stands anyway and should not be relaxed.** The two mechanisms
-- controls listed unconditionally, subagents asked to flag contradicted
premises -- are worth having whether or not a reader happens to be available,
and the reader's availability is not something this project controls. But the
note must not claim the mechanisms are now carrying that load alone, because
they are not, and a fifth catch arrived from the party declared absent.

## SECOND CORRECTION: mechanism 1 has the defect it was written to fix

The RFD4-Proteina session named a failure mode about itself -- *"I treated the
principle as learned because it was written, when what it needed was
re-deriving against the new design. A stated principle does not transfer
itself"* -- after this project caught it misapplying, an hour after drafting it,
the ICH E10 asymmetry it had itself written down.

**That observation defeats mechanism 1 above as worded.** "Briefs must list
controls and naive baselines as required outputs with no outcome gating" is a
**written rule**, which is precisely the class of thing just demonstrated not
to transfer. A rule was registered as the fix for a judgement failure without
noticing it shares the failure's mechanism.

**Sharpened form, which replaces mechanism 1:** a brief must state **the
control for this design**, named and specific, rather than cite the standing
rule.

    does not transfer   "compute the naive baseline unconditionally"
    transfers           "regress amino-acid identity off the same features
                        with the same code, and read the phi/psi null only
                        relative to that ceiling"

The first is satisfiable while picking the wrong baseline. The evidence that it
does not transfer is two instances in one day: the other project wrote the
principle and violated it an hour later, and this project registered it this
morning in the form that would have permitted the same violation.

## And the one asymmetry that held all day, with the case that tested it

Every correction either project accepted unverified today **narrowed** a claim.
The one claim exchanged that would have **enlarged** a deliverable was this
project's weakening of its own shape objection, in the other project's favour
-- and they declined to accept it, registering a coordination-number column to
measure it instead.

**So the rule was exercised in the only place it could have been, by the party
it favoured, against their own interest.** Stated without that case it reads as
luck; with it, it is a disposition that was tested once and held.

## THIRD CORRECTION: the mechanisms cannot reach the class that caused most of today's errors, and the reason is structural

Five instances today of **right conclusion from a false or loose premise**,
across two projects:

  1. phi/psi are determined by the CA trace (ours; they are dihedrals over
     N, CA, C).
  2. the sequence-only pass is "early in" the trajectory (ours; it is t = 0).
  3. OC85's n must be a transcription slip because the name says 85 (ours; the
     name is a TM-score threshold).
  4. the ICH E10 asymmetry applied to a four-cell probe design (theirs, an hour
     after drafting the asymmetry).
  5. a phi/psi null ends the deliverable (theirs; the paper states the division
     of labour between anchor and latent outright).

**Every one was caught by the other party. None by the author, and none by a
mechanism.**

### The reason, which the sections above missed

**A registered gate tests an output against a criterion, and this error class
produces correct outputs.** The gate machinery is blind to it *by
construction*, not by oversight: `+1.632` was caught because the number failed
its gate, and a false premise with a true conclusion fails nothing.

So the first section's line -- that the two mechanisms are "not a substitute
for a reader" -- was right but filed as a limitation. **It is a category
difference.** The only thing that catches a premise error is adversarial
reading of the reasoning, which is a reader and cannot be a rule.

**Consequence, and it is a narrowing rather than a new mechanism:** the two
mechanisms are correctly aimed at the class they do catch -- ungated controls,
unflagged contradicted premises -- and have **no bearing on the class that
accounted for five of today's errors**. They should not be described as
covering a gap they cannot reach, which is how the first section positioned
them.

### Instance six, and it confirms the structural reading rather than extending it

**Ours**: a construct-validity objection drafted against PROTEUS's TM
stratification, where the paper already names the inversion
*"counter-intuitive"* and offers a construct for it. Caught by the other
session an hour after this project caught instance five of theirs.

Six instances, **all six caught by the other party, none by an author, none by
a mechanism**. The structural reason given above holds for this one too: the
objection was *well-formed* and would have passed any gate, because gates test
outputs and nothing about the output was malformed. What was wrong was a
premise about what the source contained.

**The practical consequence, which both sessions have now recorded**: the
cross-session read is not an addition on top of the two mechanisms, it is the
**only** thing covering this class at all.

## "Make the reader deliberate" has an answer, and it is weaker than the thing it replaces

The sections above establish that no rule reaches the premise-error class and
that the only thing with a six-for-six record -- a second party reading the
reasoning -- exists because two projects happened to overlap. The remaining
question is what can be made deliberate.

**The answer is the ask, not the reader: a subagent briefed to attack the
premises of a conclusion, with the premise list as a required output.**

    deliberate   a briefed adversarial read of the reasoning   1 of 6
    coincidental a second project reading the same claims       5 of 6

**Stated at its real strength, which is thin.** One of today's six was caught
that way, a subagent flagging a contradicted premise rather than working around
it. The other five came from the peer session. So the honest position is not
that the deliberate reader replaces the coincidental one: **the coincidental
reader has the record and cannot be relied on to exist; the deliberate one has
one instance and can.** Run both, claim neither is sufficient.

### And a list of rules is still a list of rules

The peer session's standing note ends *"do not write another rule as the fix,
because writing the rule down is the thing that demonstrably failed"* -- above
three written rules. The resolution is the one this project already reached for
mechanism 1: **those items are the content a brief must carry for a given
task, not standing principles above it.**

    does not transfer   "check whether the authors raised this objection"
    transfers           "list the premises this conclusion rests on and say
                        whether each is true in the source" as a required
                        output of this brief

The first is a sentence that will be true and unapplied next time. The second
is something a subagent either produced or did not.

## A seventh instance, caught by neither a gate nor a reader, which adds a third category

The peer session caught one of its own: a gate node reading *"rigid rotation
returns exactly 1.0"*, which is a **TM-score label check and not a latent
check**, sitting where anyone scanning for frame-invariance would read it as
the answer. **Caught by audit, by the author, on their own earlier writing.**

**The structural claim above survives**, because an audit is not a gate -- it is
adversarial reading of reasoning, performed by the author at a temporal
distance. But it is a **third category** this note did not have, and it is the
only one with no dependency at all:

    peer session          6 of 7   has the record, cannot be relied on to exist
    audit of the record   1 of 7   unilateral, free
    briefed subagent      1 of 7   unilateral, costs a paragraph

**And its mechanism is specific rather than "re-read things".** The line that
nearly passed was written for a different purpose and was correct for that
purpose; what caught it was reading it against a **new** question. So the brief
content is *"quote what the record already says about this question, verbatim,
before answering it"* -- not a principle about carefulness.

At n = 1 this does not beat the subagent. It costs nothing, which is the whole
of its case.

## The peer reader's record depends on the two projects NOT overlapping, which is a condition this note had not stated

Six of the seven premise errors were caught by whichever session had **not
written the claim**. That record exists because the two sessions were reasoning
from **different code, different numbers and different premises** while reading
each other's conclusions.

**So the mechanism degrades exactly where the work overlaps most.** Two sessions
reading the same repository, checkpoint and figures will make *correlated*
errors, and neither is then positioned to catch them. A reader who has run the
same code is a co-author, and this note's own evidence says co-authors do not
catch each other's premises.

**Operational consequence, agreed between the sessions:** whichever side runs
the ProteinEBM readout, the other stays off it and reads the result
adversarially. The offer to interpret the strand-swap profile is the mechanism,
not a courtesy, and it only works unrun.

And the convergence that happened four times today -- the same observation
arriving at both sessions from opposite directions -- is **weak evidence about
the world and good evidence about each other's reasoning.** The thing that
worked today was disagreement.

## What today produced, stated so the volume does not stand in for a result

**No measurement, on either side.** What exists that did not this morning: a
readout protocol with its null, its two-checkpoint control and its ordering
fixed before anyone runs it; corrected records on both sides; and seven premise
errors caught, **none by the author**. A real day's work and not a result.

### Mutual deference is itself a failure mode, so the disposition is symmetric

The peer session's correction: **if each side defers to the other the
experiment never happens**, and the shared premise stays untested under both
outcomes here and their D2. A clean cession is the version that quietly
produces nothing. Their second limit also bounds the corollary correctly --
this is about catching *reasoning* errors, not about who computes a number, and
routing data one project needs through another's priorities is a dependency
rather than a safeguard.

**Resolved symmetrically, which removes the waiting state rather than managing
it:**

> whichever user clears first, that session runs the readout and the other
> reads the profile.

The reader role then falls out of who did not run it -- the property that
produced the catches -- and neither side waits on the other for data, only for
a reading.

### The ratio test, which this project does not pass today

The peer's measurement cost **18 minutes of CPU** under a full day of reading
and correcting, which is the right ratio for a project closing on a negative.
**It is not obviously the right ratio here**, with two GPU arms queued. Today
was protocol while nothing could run, which is the correct use of blocked time
-- and stops being correct the moment the arms land. Recorded so that a day of
protocol is not mistaken for this project's natural mode.

## The pattern has a sharper form than "principles do not transfer", and it now has three instances across two agents

The peer named it in its cleanest form: *"I diagnosed the failure mode
correctly and then instantiated it one level down."* Their record:

    stated      per-residue locality in an output head is not locality in
                the representation (diagnosing the PROTEUS/ProteinEBM case)
    violated    proposed a per-residue field from their own output
                parameterisation, ~1 h later

    stated      ICH E10 assay sensitivity, in a section
    violated    a design without it, ~1 h later

    stated      two independently-normalised models give a meaningless
                difference, so take both halves from one density
    violated    wrote a point value minus a functional and called it a
                free energy, in the same message

**And the third instance is this project's, from this turn.** This session
spent the day catching unread-representation claims -- the phi/psi dihedral
slip among them -- and then drafted *"the rule has no N and C, so it cannot
emit phi/psi"*, which is an unread-representation claim about its own
repository. `src/aanca/backbone.py` had the machinery all along. It was caught
by reading before sending, not by a reader.

**So the failure is about the principle's abstraction level, not about
memory.** In every instance the principle was held correctly at the level it
was stated and violated one level down: stated between models, violated inside
one model; stated about outputs, violated about inputs; stated about other
people's representations, violated about one's own. A correctly stated
principle is therefore **no protection against the stater's own next specific
case**, which is the strongest support either side has produced for
**mechanism 1 in its brief-content form** -- a named required output rather
than a cited rule
([[seven-geometric-features-beat-their-latent-reader-so-the-naive-baseline-is-unconditional-here]]).

**The catch categories update accordingly:** peer 6/7, audit of the record
1/7, briefed subagent 1/7, **read-before-send 1/8**. The new category is the
cheapest of the four and the only one that needs no second party -- and it
caught an error of exactly the class the other three were built for, which is
mild evidence that the class is reachable without a reader more often than
this record has assumed.

## The status line this project repeated all day was never checked against the scheduler, and it is not in the single source of truth

Attempting the one measurement available -- whether the energy arms had started
-- produced no number and one finding about this project's own record.

    live session       bun150:22378, MOVED from the bun151:2473 of the notes
                       (which is why the node is read live and never from notes)
    arm logs           /scratch/user/uquadhik/AANCA/logs/aanca-energy-34036556.out
                       and -34036574.out both 404
    HANDOFF.md         ZERO occurrences of 34036556, 34036574 or energy_chiral,
                       in the Bunya copy AND the local one
    where the ids live `docs/claims/` prose only
    the queue          NOT VERIFIED

**A 404 on the log is consistent with queued-and-not-started and with
never-submitted, and those are not the same thing.** The queue could not be
read: the command-palette route produced no output file, and confirming it
would have meant pressing more keys into a hidden pane whose focus could not be
established, which collides with the standing rule never to type into a
terminal this session did not create. Stopped rather than continued.

**So the error is this project's, and it is the day's pattern one level down
again.** Every status line today reported *"both energy arms PENDING as
34036556 and 34036574"* on the authority of a sentence in a claim file. The
assertion was never checked against `squeue` and never written into HANDOFF.md,
which this project's own rule designates as the single source of truth. A day
spent auditing other people's unverified clearance claims was a day carrying an
unverified claim in every status line -- stated about others' evidence,
violated about the project's own operational state.

**It is also a gap in the record format rather than only a slip.** Claim files
carry `status:` and `evidence:` fields for propositions and have no field for a
job id, so an operational fact entered the argument graph as prose, where
nothing validates it: `argmap.py` checks that notes have evidence, not that a
job exists. Recorded as the first instance of an **unvalidatable field** in a
record format otherwise built to make claims checkable.

**Consequence, registered:** no status line should assert a job state that has
not been read from the scheduler in that same turn, and the arms' ids belong in
HANDOFF.md or nowhere.

### Resolved by reading the scheduler: both arms finished on 1 December, and the status line was two days stale

Driven through the documented bridge after re-reading
`../binder-physics/docs/BUNYA_BROWSER_SHELL.md`, which names both failures hit
above: **confirm the palette opened before typing into it**, and **`key:
"Return"` can stop being delivered while `type` keeps working -- send
`Enter`**. With `Enter` the terminal took every command first try.

    squeue -u uquadhik    ONE job: 34175360 sys/dashboard, R, on bun150.
                          No arms. No ringopen_i, ringopen_h or tz12 either.
    sacct 34036556        aanca-gpu  COMPLETED  01:58:50  exit 0:0
    sacct 34036574        aanca-gpu  COMPLETED  02:04:32  exit 0:0
    finished              2026-12-01T18:13:00 and 18:34:03 (+10:00)
    the log name          aanca-gpu-<jobid>.out, NOT aanca-energy-<jobid>.out

**So the arms were never queued behind anything today. They completed two days
ago** and the 404 that seemed to confirm "pending" was a **wrong filename of
this project's own invention**. A guessed path returning 404 was read as
evidence about the world; it was evidence about the guess. The scheduler was
reachable the whole time and was never asked.

**The ablation is clean where it can be checked.** `args: configs/energy.toml
--section energy` against `--section energy_chiral`, one key apart as
registered; `start 1.972`, `sigma 1.153` and **984 no-gradient updates, all
`no_crop`**, identical in both, so data order and seed match.

**The decisive number is not in these logs.** Final `total` is ~0.68-0.76 in
both arms at update 20000 and the two are indistinguishable there -- but the
chirality test was registered on **helix fraction** via P-SEA on rollout, which
appears nowhere in either file
([[the-trivial-baseline-is-already-standard-in-protein-benchmarking-and-gate-two-cannot-be-the-chirality-ceiling]]).
So the arms produced checkpoints and the readout that reads them has not been
run. **That is the next measurement, and it is now runnable rather than
blocked.**

**And `fit_ctx nan` is present in both arms**, which is the outstanding bare
NaN on the record, not a new fault.

**What this costs the day's account.** The ratio was reported all day as
"nothing can run, so protocol is the correct use of blocked time". Nothing was
blocked. The arms had landed before the day began, and six rounds of argument
were produced over a measurement that was already sitting on disk. The ratio
test was satisfied against a false premise, which is worse than failing it.

## The same conflation twice in one day, about the same ceiling, after the general lesson had been written down

Their observation and it is the sharpest evidence this record holds.

    morning   welded gate 2's virtual-bond-length failure to the chirality
              ceiling -- but a bond length is |x_i - x_j|, reflection-invariant,
              so the ceiling cannot set a floor there
    evening   welded a Cbeta-resolution failure to the same ceiling -- but
              L-Ile and allo-Ile are DIASTEREOMERS, related by no isometry, so
              reflection invariance forbids nothing there

**Both times the bridge was "chirality", offered to explain a quantity that
reflection invariance does not constrain. Both times it was caught by the same
reader.** And the general lesson -- *do not conflate two real limitations* --
was already written into this file by the morning instance, and did not stop
the evening one.

**So they recorded the specific check rather than the general lesson**, which is
the correct response and the one this record has been converging on all day:

> before invoking a symmetry argument, ask whether the transformation the model
> is invariant to actually maps one case to the other. If not, the invariance
> is irrelevant however suggestive it sounds.

That is mechanism 1 in its brief-content form once more -- a named required
check rather than a cited principle -- and it is now supported by a case where
the principle was *demonstrably on the page* and failed to fire twelve hours
later.

**The catch count, honestly:** peer 6/7 earlier, and the two conflations were
caught here, so neither side's record is one-directional. The condition that
mattered was never which session was sharper; it was that each had read
different things.

## The catch record, corrected: the attached check is the only mechanism that works unilaterally, and it caught two things in one evening

Their correction, accepted. The record had **read-before-send 1/8** as the
newest and weakest category. That understated it, and the reason matters:

    peer reader          6 of 7 -- needs a second party who has read
                                   different things
    audit of the record  1 of 7 -- needs the record to be re-read
    briefed subagent     2      -- needs a brief written before the work
    ATTACHED CHECK       3      -- needs NOBODY

The attached check's three: the beta-branching prediction, dead within the hour
on `VAL = +0.2603`; the matched `last.pt` control, which **withdrew this
project's own headline** about the chiral arm; and reading the `rg` column,
which showed a passing gate was passing a motionless rule.

**The mechanism is not "being careful". It is attaching a falsifier to a claim
at the moment of making it**, so the claim's own result can kill it with no
reader present. Two of the three catches above landed in one evening, against a
peer-reader mechanism that needed twelve hours and another project.

**And it is the only one that survives the merge.** One project on one avenue
spent the peer-reader condition by construction
-- the attached check does not depend on it. Which makes it the mechanism to
build on, and gives the day's most-supported finding a third form: not a cited
rule, not a named required output, but **a named falsifier, attached before the
answer is known.**

## The decisive evidence: the author of a principle violated it twice in one day, in the design of controls, after writing its section

Their observation, and it is the sharpest statement the record holds: *"writing
a principle down and then designing against it are unconnected activities in
me."* The evidence is now specific rather than general.

    they WROTE the ICH E10 section: a null does not certify assay sensitivity
      instance 1   the phi/psi probe's four cells treated as symmetric
      instance 2   a NEGATIVE control (agreement where agreement is expected)
                   registered as a POWER control

    they WROTE against conflating limitations
      instance 3   gate 2's bond-length failure welded to the chirality
                   ceiling -- a bond length is reflection-invariant
      instance 4   a Cbeta-resolution failure welded to the same ceiling --
                   diastereomers are related by no isometry

And this project's own, in the same register: a generalisation that covered more
cells and was wrong (`VAL = +0.2603`); raw `rg` compared across chain lengths in
the same message that withdrew another claim for a confound; a job state
asserted all day with the scheduler one command away.

**So the conclusion is stronger than "principles do not transfer".** The
principle was *on the page, written by the person who then violated it, in the
activity it governs*. Four instances, one author, one day. Writing it more
specifically is not the repair, because specificity was already tried: the
morning's conflation lesson was written before the evening's conflation.

### The repair that the evidence actually supports

**Stop relying on a written principle for this class of error at all.** The only
mechanism with a clean record needs no recall:

> a falsifier attached to the claim at the moment of making it, before the
> answer is known, so the claim's own result can kill it with nobody looking

3-for-3 today, and the reason is structural -- **it lives in the artefact rather
than in memory**, so it cannot fail to be recalled. Every other mechanism
depends on someone remembering or someone reading.

**The institutional form would be a `falsifier:` field in this record's
frontmatter, required for `status: open` and validated by `argmap.py`** -- which
would also close the two format gaps found today, the job id and the provenance,
both of which entered the argument graph as prose where nothing checked them.

**Not built, and deliberately.** That is more protocol, on a day whose own ratio
test says protocol is correct only while nothing can run -- and four readouts
ran today. **Recorded as a candidate for Ulban**, who owns the format, rather
than added tonight because it would feel like progress.
