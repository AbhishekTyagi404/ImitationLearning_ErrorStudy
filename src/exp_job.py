"""One experimental job: train a BC policy for the epoch count chosen on the validation trips, then score it once on
the 200 fixed test trips. Called by src/run_experimental.py; can also be run by hand.

Run:  python src/exp_job.py --data experimental/corruption_draws/draw_101/delayed_turn.npz \
                            --draw 101 --dataset delayed_turn --seed 1010

Refuses to run before experimental/validation/selection.json exists, so the test trips can never be
driven before the epoch count is fixed. Skips the job if its result row already exists.

Writes
  experimental/models/draw_<d>/<dataset>_seed<k>.pt
  experimental/results/trips/draw_<d>/<dataset>_seed<k>.csv     one row per test trip
  experimental/results/rows/draw_<d>__<dataset>_seed<k>.csv     one summary row (merged by run_experimental.py)
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch

from evaluate import evaluate, summarize
from train_bc import load_dataset, train

EXP = Path("experimental")
SELECTION = EXP / "validation" / "selection.json"
EXPERT_CACHE = EXP / "results" / "expert_test.csv"
TEST_TRIPS = 200


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--draw", type=int, required=True)
    parser.add_argument("--dataset", required=True, help="label: expert_clean or an error name")
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    if not SELECTION.exists():
        raise SystemExit(f"{SELECTION} is missing: choose the epoch count on validation trips first")
    if not EXPERT_CACHE.exists():
        raise SystemExit(f"{EXPERT_CACHE} is missing: run src/run_experimental.py train (it builds it once)")
    epochs = json.loads(SELECTION.read_text())["selected_epochs"]

    name = f"{args.dataset}_seed{args.seed}"
    row_path = EXP / "results" / "rows" / f"draw_{args.draw}__{name}.csv"
    if row_path.exists():
        print(f"skip {row_path} (already scored)")
        return

    torch.set_num_threads(2)
    t0 = time.time()
    X, Y, n = load_dataset(args.data)
    policy = train(X, Y, args.seed, epochs=epochs)
    model_path = EXP / "models" / f"draw_{args.draw}" / f"{name}.pt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(policy.state_dict(), model_path)
    t_train = time.time() - t0

    policy.eval()
    trips = evaluate(lambda obs: policy.act(obs["observation"], obs["desired_goal"]), TEST_TRIPS)
    expert = pd.read_csv(EXPERT_CACHE)
    trips["expert_travelled"] = expert.travelled.where(expert.success)
    trips["expert_steps"] = expert.steps.where(expert.success)
    trip_path = EXP / "results" / "trips" / f"draw_{args.draw}" / f"{name}.csv"
    trip_path.parent.mkdir(parents=True, exist_ok=True)
    trips.to_csv(trip_path, index=False)

    s = summarize(trips)
    s["efficiency_all"] = round(float((trips.success * trips.expert_travelled / trips.travelled).fillna(0).mean()), 4)
    row = dict(draw=args.draw, dataset=args.dataset, seed=args.seed, model=name, epochs=epochs, n_trips=TEST_TRIPS,
               **s, train_seconds=round(t_train), total_seconds=round(time.time() - t0),
               evaluated_at=datetime.now().isoformat(timespec="seconds"))
    row_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(row_path, index=False)
    print(f"draw {args.draw} {name:28s} epochs {epochs}  success {s['success_rate']:6.1%}  "
          f"collisions {s['collision_rate']:6.1%}  ({row['total_seconds']} s)", flush=True)


if __name__ == "__main__":
    main()
