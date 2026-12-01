---
type: observation
status: supported
evidence: ours
sources: [structure.py, crop.py, torch_graph.py, sigma_breakdown.py]
---

# Fifty-two of 450 catalogue entries are too short to crop and one of them sits in the held-out sixteen, so every held-out number is over fifteen; the chain-break alarm I raised beside it was my own measurement error

Prompted by a correction from the RFD4-Proteina scoping session, which pointed
out that deleting a residue disconnects a bond graph exactly when that residue
is a **cut vertex** -- chemistry-neutral, and *worse* for short crops than for
long chains. `aanca.structure.load_protein` does delete residues ("non-standard
residue names are dropped rather than guessed at"), so the warning applied and
I audited the pool.

## The real defect: 52 entries cannot supply a crop, and one is an evaluation slot

Over the first 450 of 1,903 catalogue files, median length 328 residues:

    shorter than `crop_size = 128`    52 of 450  (11.6 %)
    shortest entries                  1A7Z 2, 1VS2 2, 1OB7 5, 2ONV 6, 2ONW 6,
                                      1OB6 10, 10GZ 12, 10HB 12, 2BFI 12
    with non-finite coordinates       0 of 450

**2BFI is 12 residues and is in the held-out sixteen.** It is the crop that
`scripts/sigma_breakdown.py` reports failing to load in every bin of every arm,
counted as `no_crop`. So the held-out split is effectively **fifteen**, and
every held-out number this project has reported -- `fit_intact` 2.528 A
included, if it shares the split -- is a mean over fifteen crops while the
configuration says sixteen. Nothing is *wrong* with the numbers; the
denominator is simply not what `eval_structures = 16` implies, and a reader
would assume otherwise.

## The NaN class is latent here but does not currently bite

Zero of 450 entries carry a non-finite coordinate, so the defect the other
session described -- unresolved atoms written as the literal characters `nan`,
accepted by `float()`, poisoning a whole structure through attention -- has no
instance in this pool. It is not impossible here, though: parsing is biotite's,
which raises on a malformed float, but `float("nan")` succeeds in Python, and
`torch_graph.py:530` folds non-finite distances into `edge_mask` **silently**
rather than raising, so a NaN coordinate would present as a residue with fewer
edges and then as `degree.clamp_min(1.0)`, not as an error. Worth a guard if
the catalogue is ever extended; not worth a run now.

## And the false alarm, which was mine

I measured that **45 % of usable entries carry an intra-chain `res_id` gap**
(732 gaps over 261 entries, mean 6.2 each) and then that **57.6 % of
128-residue contiguous windows contain a chain break**, and I took the second
number to mean that most training crops are disconnected fragments.

**That is wrong, because the trainer does not use contiguous windows.**
`crop.crop_indices` returns *"the ``size`` residues nearest ``seed_residue``"*
-- a spatial ball, and its docstring says why: *"a window along the chain would
cut away the contacts that matter while keeping distant ones that do not. It
also crosses chains freely, which is the point."* Sequence discontinuity inside
a crop is therefore the **design**, not a defect, and the 57.6 % figure
describes an object this project never constructs.

The design also already handles the consequence I was worried about.
`crop.contact_sets` forces bonded sequence neighbours into every residue's set
*regardless of distance*, precisely so that *"a residue whose bonded neighbour
was cropped away has incomplete perception"*; and `Crop.supervised` marks
*"residues whose perception is complete, and so the only ones the loss may
touch."* Both predate this audit.

**The methodological point, which the other session made about itself and which
applies here.** It warned that a single event will support whichever mechanism
you were already thinking about -- it had inferred a chemistry-specific
mechanism from one glycan record. I did the same shape of thing from the
opposite direction: handed a warning about cut vertices, I measured the
quantity that would confirm it rather than the quantity the code actually uses,
and the figure was real while the inference was not. The audit's one genuine
finding is the dead evaluation slot, which has nothing to do with cut vertices.

## supports

- [[the-architecture-turns-protein-structure-questions-into-ablations-with-controls]]
