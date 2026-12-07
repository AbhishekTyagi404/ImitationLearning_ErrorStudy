# Experimental protocol: epoch count from validation trips, and independent corruption draws

This protocol, the epoch selection rule and the analysis were written in code and in this file before any
experimental run. They were committed to the repository after the validation run and the draw datasets
existed, and before any test trip was driven, so the git history alone does not prove the order; this is
not a preregistration. Everything below writes only to `experimental/`; the published `data/`, `models/`,
`results/` and `Reports/` stay unchanged.

## Why

The published results have two known weaknesses, both stated in the write up of the study:

1. **Epoch count chosen on the test trips.** 120 epochs was picked from clean success on the same 200
   test trips used for every result.
2. **One corruption draw.** `CORRUPT_SEED = 7` picks the 100 flawed trips once; training seeds vary the
   network, not which trips are spoiled.

## Fix 1: epoch count from validation trips

- Validation trips: 200 trips from `train_bc.val_pairs` (seed `VAL_SEED = 24680`). Any start and goal pair
  that appears among the 200 test trips is skipped, so validation and test share no route.
- Clean BC, training seeds 0 to 4, trained to 160 epochs; checkpoints at 20, 40, ..., 160 are scored on
  the validation trips (a checkpoint at epoch E is identical to a run of E epochs; `run_experimental.py
  check` verifies this).
- **Rule:** for each epoch, average validation success and collision rate over the five seeds. Keep the
  epochs whose mean success is within 1.0 point of the best. Among them pick the lowest mean collision
  rate; if still tied, the fewest epochs.
- The selected count is written to `experimental/validation/selection.json` and used for **every** new
  policy, clean and corrupted. `exp_job.py` refuses to drive a test trip before that file exists.

## Fix 2: independent corruption draws

- Draw seeds 101 to 110 (ten draws). Each draw picks its own 100 of the 500 trips (20%) and its own flawed
  driver randomness (`corrupt.flaw_seed`). Within a draw, the six error types share the same trips and
  randomness, exactly as in the original design; between draws both change. The selected trip IDs are saved
  in `experimental/corruption_draws/draw_<d>/selected_trips_100.json`.
- The original draw (seed 7) is **not** pooled into the new analysis. It is shown alongside as the historical
  result, since it was already used to form the hypotheses.
- Per draw: clean BC and the six errors, each trained with seeds `10*d + r` for r = 0, 1, 2 (three
  replicates). Clean BC gets its own policies in every draw, so draws are independent and every error is
  compared with clean at the same seed. Total: 10 draws x 7 datasets x 3 seeds = 210 policies.
- Everything is scored once on the original 200 test trips (`TEST_SEED = 12345`).
- If time runs short, the fallback, decided now, is to stop after replicate r = 1 (two seeds per draw,
  140 policies). The runner trains replicate 0 of every draw before replicate 1, so a partial run still
  covers all ten draws.

## Analysis (`src/stats_draws.py`)

- Unit of replication: the draw. For each error and draw, the mean over replicates of
  (error - clean at the same seed).
- Primary outcome: collision rate. Secondary: success rate and efficiency over all trips.
- Reported: mean effect; a hierarchical bootstrap 95% interval (draws, then replicates within draws);
  a t interval over draws; how many draws agree in sign; an exact sign flip permutation test over the
  ten draw means (floor 2/1024 = 0.002), with Holm correction across the six errors; the spread between
  draws and within draws.
- **A finding replicates** when its hierarchical interval excludes zero **and** its Holm corrected
  sign flip p < 0.05.
- Whatever the outcome, every number is published, including findings that do not replicate.

## Order of commands

```
python src/run_experimental.py check
python src/run_experimental.py validate --jobs N
python src/run_experimental.py corrupt --draws 101 110 --jobs N
python src/run_experimental.py train --draws 101 102 --reps 1 --jobs N     # pilot: 14 policies
python src/run_experimental.py train --draws 101 110 --reps 3 --jobs N     # full run (skips the pilot jobs)
python src/stats_draws.py
```
