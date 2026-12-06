"""Runner for the two experimental fixes. Every output goes under experimental/; nothing in data/, models/
or results/ is touched. Every stage is resumable: finished jobs are skipped.

Stages, in order (see experimental/PROTOCOL.md):
  python src/run_experimental.py check                        reproducibility checks (about 2 minutes)
  python src/run_experimental.py validate --jobs 3            fix 1: choose the epoch count on validation trips
  python src/run_experimental.py corrupt --draws 101 110 --jobs 3
                                                              fix 2: six error datasets per independent draw
  python src/run_experimental.py train --draws 101 110 --reps 3 --jobs 3
                                                              clean + six errors per draw, scored on the test trips
  python src/run_experimental.py collect                      merge rows into experimental/results/results.csv
  python src/stats_draws.py                                   statistics with the draw as the unit

Design of one draw d (fix 2): the six error datasets share the same 100 flawed trips and the same flawed driver
randomness; a different draw uses different trips and different randomness. Every draw also gets its own clean
BC policies. Training seeds are 10*d + r for replicate r, shared by clean and the six errors inside that draw,
so a comparison is paired by seed inside a draw, and draws are independent of each other.

--jobs N runs N trainings at once (each uses 2 CPU threads). A good value is about (CPU cores) / 2.
"""
import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

SINGLE = ["wrong_left", "wrong_right", "speed_fast", "delayed_turn", "wall_hugging", "missing_recovery"]
EXP = Path("experimental")
PY = sys.executable


def run_all(commands, jobs, label):
    """commands: list of (name, [argv lists run in sequence]). Logs go to experimental/logs/."""
    log_dir = EXP / "logs" / label
    log_dir.mkdir(parents=True, exist_ok=True)
    t0, done, failed = time.time(), 0, []

    def one(name, argvs):
        with open(log_dir / f"{name}.log", "a") as log:
            for argv in argvs:
                log.write(f"\n$ {' '.join(argv)}\n")
                log.flush()
                if subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT).returncode != 0:
                    return name, False
        return name, True

    print(f"{label}: {len(commands)} jobs, {jobs} at a time; logs in {log_dir}", flush=True)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(one, n, a) for n, a in commands]
        for f in as_completed(futures):
            name, ok = f.result()
            done += 1
            if not ok:
                failed.append(name)
            per = (time.time() - t0) / done
            print(f"  [{done}/{len(commands)}] {'ok  ' if ok else 'FAIL'} {name}   "
                  f"elapsed {(time.time() - t0) / 60:.1f} min, about {per * (len(commands) - done) / 60:.0f} min left",
                  flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} jobs failed, see their logs in {log_dir}: {failed}")


def stage_check():
    """1) the refactored corrupt.py rebuilds an original dataset exactly; 2) a checkpoint equals a shorter run;
    3) validation and test trips share no route; 4) two draws pick different trips."""
    import numpy as np
    import torch
    sys.path.insert(0, "src")
    import corrupt
    from common import make_env
    from train_bc import load_dataset, test_pairs, train, val_pairs

    print("1) rebuilding data/delayed_turn.npz with the original draw (seed 7) ...", flush=True)
    _, d, _ = corrupt.collect("delayed_turn", 500, 0)
    old = np.load("data/delayed_turn.npz", allow_pickle=True)
    same = all(np.array_equal(d[k], old[k]) for k in ("episode", "step", "obs", "goal", "action", "corrupted"))
    print(f"   identical to the submitted dataset: {same}")

    print("2) checkpoint at epoch 20 of a 40 epoch run vs a 20 epoch run (clean data, seed 0) ...", flush=True)
    torch.set_num_threads(2)
    X, Y, _ = load_dataset("data/expert_clean.npz")
    snap = {}
    train(X, Y, 0, epochs=40, checkpoints=(20,),
          on_checkpoint=lambda e, p: snap.update({k: v.clone() for k, v in p.state_dict().items()}))
    short = train(X, Y, 0, epochs=20).state_dict()
    same_ckpt = all(torch.equal(snap[k], short[k]) for k in short)
    print(f"   identical weights: {same_ckpt}")

    env = make_env()
    test = {(tuple(s), tuple(g)) for s, g, _ in test_pairs(env, 200)}
    val = {(tuple(s), tuple(g)) for s, g, _ in val_pairs(env, 200)}
    print(f"3) validation routes {len(val)} distinct, shared with the test trips: {len(test & val)}")

    a = corrupt.corrupted_trips(500, None, 101)
    b = corrupt.corrupted_trips(500, None, 102)
    o = corrupt.corrupted_trips(500)
    print(f"4) draw 101 vs 102: {len(a & b)} of 100 trips shared; vs the original draw: {len(a & o)} and {len(b & o)}"
          " (about 20 expected by chance)")
    ok = same and same_ckpt and not (test & val) and len(a) == len(b) == 100 and a != b
    print("\nALL CHECKS PASSED" if ok else "\nA CHECK FAILED: stop and report it")
    if not ok:
        raise SystemExit(1)


def stage_validate(args):
    seeds = range(args.seeds[0], args.seeds[1] + 1)
    out = EXP / "validation"
    cmds = [(f"seed{s}", [[PY, "src/select_epochs.py", "--seed", str(s)]]) for s in seeds
            if not (out / f"scores_seed{s}.csv").exists()]
    if cmds:
        run_all(cmds, args.jobs, "validate")
    subprocess.run([PY, "src/select_epochs.py", "--decide"], check=True)


def draws_of(args):
    return list(range(args.draws[0], args.draws[1] + 1))


def stage_corrupt(args):
    cmds = []
    for d in draws_of(args):
        folder = EXP / "corruption_draws" / f"draw_{d}"
        todo = [e for e in SINGLE if not (folder / f"{e}.npz").exists()]
        if todo:
            cmds.append((f"draw_{d}", [[PY, "src/corrupt.py", "--error", e, "--draw-seed", str(d)] for e in todo]))
    if cmds:
        run_all(cmds, args.jobs, "corrupt")
    print("corruption draws ready")


def stage_train(args):
    sel = EXP / "validation" / "selection.json"
    if not sel.exists():
        raise SystemExit("run the validate stage first: the epoch count must be fixed before any test trip is driven")
    cache = EXP / "results" / "expert_test.csv"
    if not cache.exists():
        sys.path.insert(0, "src")
        from evaluate import run_expert
        print("scoring the expert driver on the 200 test trips once (reference distances) ...", flush=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        run_expert(200).to_csv(cache, index=False)
    cmds = []
    for r in range(args.reps):
        for d in draws_of(args):        # replicate 0 of every draw first, so a partial run still covers all draws
            seed = 10 * d + r
            datasets = [("expert_clean", Path("data/expert_clean.npz"))] + \
                       [(e, EXP / "corruption_draws" / f"draw_{d}" / f"{e}.npz") for e in SINGLE]
            for name, data in datasets:
                if (EXP / "results" / "rows" / f"draw_{d}__{name}_seed{seed}.csv").exists():
                    continue
                if not data.exists():
                    raise SystemExit(f"missing {data}: run the corrupt stage for draw {d} first")
                cmds.append((f"draw_{d}__{name}_seed{seed}",
                             [[PY, "src/exp_job.py", "--data", str(data), "--draw", str(d), "--dataset", name,
                               "--seed", str(seed)]]))
    if cmds:
        run_all(cmds, args.jobs, "train")
    stage_collect()


def stage_collect():
    rows = sorted((EXP / "results" / "rows").glob("*.csv"))
    if not rows:
        raise SystemExit("no results yet")
    df = pd.concat([pd.read_csv(p) for p in rows], ignore_index=True).sort_values(["draw", "seed", "dataset"])
    df.to_csv(EXP / "results" / "results.csv", index=False)
    print(f"merged {len(df)} policies into {EXP / 'results' / 'results.csv'}")
    print(df.pivot_table(index="dataset", columns="draw", values="collision_rate", aggfunc="count")
          .fillna(0).astype(int).to_string())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["check", "validate", "corrupt", "train", "collect"])
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--seeds", nargs=2, type=int, default=(0, 4), help="validation seeds, inclusive")
    parser.add_argument("--draws", nargs=2, type=int, default=(101, 110), help="draw seeds, inclusive")
    parser.add_argument("--reps", type=int, default=3, help="training seeds per draw")
    args = parser.parse_args()
    if args.stage == "check":
        stage_check()
    elif args.stage == "validate":
        stage_validate(args)
    elif args.stage == "corrupt":
        stage_corrupt(args)
    elif args.stage == "train":
        stage_train(args)
    else:
        stage_collect()


if __name__ == "__main__":
    main()
