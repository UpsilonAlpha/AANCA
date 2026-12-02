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
