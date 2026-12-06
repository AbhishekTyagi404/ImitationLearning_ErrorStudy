"""Experimental fix 1: choose the epoch count on validation trips, never on the test trips.

Run:  python src/select_epochs.py --seed 0          (one clean BC run, scored at every checkpoint)
      python src/select_epochs.py --decide          (applies the rule below to every seed scored so far)
      (src/run_experimental.py validate runs seeds 0 to 4 in parallel, then --decide)

What it does
  Clean BC is trained once per seed up to the largest candidate epoch. At each candidate epoch the current
  network drives VAL_TRIPS validation trips (train_bc.val_pairs: their own random seed, and no start and goal
  pair that appears among the 200 test trips). A checkpoint at epoch E is the same network a run with
  epochs=E returns, since saving a checkpoint changes neither the weights nor the batch order.

Selection rule (fixed in experimental/PROTOCOL.md before any run)
  1. For each candidate epoch, average validation success and validation collision rate over the seeds.
  2. Keep the epochs whose mean success is within TOLERANCE points of the best mean success.
  3. Among those, pick the lowest mean collision rate; if that still ties, the fewest epochs.
  The test trips are never driven by this script.

Writes
  experimental/validation/scores_seed<k>.csv    one row per checkpoint
  experimental/validation/checkpoint_table.csv  mean and std over seeds per epoch
  experimental/validation/selection.json        the chosen epoch count, read by src/exp_job.py
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluate import evaluate
from train_bc import VAL_SEED, load_dataset, train, val_pairs

CANDIDATES = (20, 40, 60, 80, 100, 120, 140, 160)
VAL_TRIPS = 200
TOLERANCE = 1.0        # points of validation success
OUT = Path("experimental") / "validation"


def score_seed(data, seed):
    X, Y, n = load_dataset(data)
    print(f"Validation run: {data} ({n} trips, {len(X)} steps), seed {seed}, checkpoints {CANDIDATES}", flush=True)
    rows = []

    def on_checkpoint(epoch, policy):
        t0 = time.time()
        policy.eval()
        trips = evaluate(lambda obs: policy.act(obs["observation"], obs["desired_goal"]), VAL_TRIPS,
                         pairs_fn=val_pairs)
        policy.train()
        rows.append(dict(seed=seed, epoch=epoch, val_trips=VAL_TRIPS, val_seed=VAL_SEED,
                         success_rate=round(trips.success.mean(), 4),
                         collision_rate=round(trips.collided.mean(), 4)))
        print(f"  checkpoint {epoch:3d}: validation success {rows[-1]['success_rate']:.1%}  "
              f"collisions {rows[-1]['collision_rate']:.1%}  ({time.time() - t0:.0f} s)", flush=True)

    train(X, Y, seed, epochs=max(CANDIDATES), checkpoints=CANDIDATES, on_checkpoint=on_checkpoint)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"scores_seed{seed}.csv", index=False)
    print(f"Saved {OUT / f'scores_seed{seed}.csv'}")


def decide():
    files = sorted(OUT.glob("scores_seed*.csv"))
    if not files:
        raise SystemExit("no validation scores yet: run --seed k first")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    table = df.groupby("epoch").agg(seeds=("seed", "nunique"),
                                    success_mean=("success_rate", "mean"), success_std=("success_rate", "std"),
                                    collision_mean=("collision_rate", "mean"),
                                    collision_std=("collision_rate", "std")).reset_index()
    if table.seeds.nunique() != 1:
        raise SystemExit(f"seeds are missing at some epochs:\n{table}")
    best = table.success_mean.max()
    eligible = table[table.success_mean >= best - TOLERANCE / 100]
    pick = eligible.sort_values(["collision_mean", "epoch"]).iloc[0]
    table["eligible"] = table.epoch.isin(eligible.epoch)
    table["selected"] = table.epoch == pick.epoch
    table.round(4).to_csv(OUT / "checkpoint_table.csv", index=False)
    result = dict(selected_epochs=int(pick.epoch), seeds=sorted(df.seed.unique().tolist()),
                  candidates=list(CANDIDATES), val_trips=VAL_TRIPS, val_seed=VAL_SEED, tolerance_points=TOLERANCE,
                  rule="highest mean validation success; among epochs within the tolerance of the best, lowest "
                       "mean validation collision rate; then fewest epochs. Test trips never used.",
                  decided_at=datetime.now().isoformat(timespec="seconds"))
    (OUT / "selection.json").write_text(json.dumps(result, indent=1))
    print(table.round(4).to_string(index=False))
    print(f"\nSelected epoch count: {result['selected_epochs']}   (saved {OUT / 'selection.json'})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--data", default="data/expert_clean.npz")
    parser.add_argument("--decide", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.decide:
        decide()
    elif args.seed is not None:
        score_seed(args.data, args.seed)
    else:
        parser.error("give --seed k or --decide")


if __name__ == "__main__":
    main()
