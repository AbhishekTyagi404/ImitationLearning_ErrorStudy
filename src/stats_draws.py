"""Statistics for the experimental runs (fix 2), with the corruption draw as the unit. Reads experimental/results/results.csv.

Run:  python src/stats_draws.py

The unit of replication is the corruption draw, not the policy. For error e, draw d and replicate r, the paired
difference is  diff = metric(e, d, seed 10d+r) - metric(clean, d, seed 10d+r).  Each draw has its own clean
policies, so the draws are independent of each other. For each error it reports:

  effect          mean over draws of the draw mean difference (points)
  hier. 95% CI    hierarchical bootstrap: resample draws with replacement, then replicates inside each drawn
                  draw with replacement (10,000 draws of both)
  t 95% CI        classic t interval over the draw means (D - 1 degrees of freedom)
  draws > 0       how many draws show the effect in the same direction as the overall mean
  sign flip p     exact permutation test over draws: flip the sign of each draw mean in all 2^D ways;
                  two sided. Holm correction across the six errors. Floor 2 / 2^D (0.002 at ten draws).
  sd between      spread of the effect between draws, after removing the part explained by replicate noise
  sd within       spread of the paired difference between replicates inside one draw (training noise)

Also lists the original single draw (seed 7, 120 epochs, ten seeds, results/results.csv) next to it.

Writes
  experimental/results/draw_effects.csv     one row per error, draw: mean paired difference
  experimental/results/draw_summary.csv     one row per error and metric
"""
import itertools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SINGLE = ["delayed_turn", "missing_recovery", "wall_hugging", "speed_fast", "wrong_left", "wrong_right"]
METRICS = {"collision_rate": "collisions", "success_rate": "success", "efficiency_all": "efficiency over all trips"}
EXP = Path("experimental") / "results"
N_BOOT = 10_000
warnings.filterwarnings("ignore", category=RuntimeWarning)   # constant columns in tiny pilots


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def sign_flip_p(x):
    x = np.asarray(x, float)
    obs = abs(x.mean())
    flips = np.array(list(itertools.product([1, -1], repeat=len(x))))
    return float(np.mean(np.abs((flips * x).mean(1)) >= obs - 1e-12))


def hier_boot(diffs_by_draw, rng):
    draws = list(diffs_by_draw)
    out = np.empty(N_BOOT)
    for b in range(N_BOOT):
        picked = rng.choice(len(draws), len(draws), replace=True)
        means = []
        for i in picked:
            x = diffs_by_draw[draws[i]]
            means.append(x[rng.integers(0, len(x), len(x))].mean())
        out[b] = np.mean(means)
    return np.percentile(out, [2.5, 97.5])


def original_draw(metric):
    """The submitted single draw: seed 7, 120 epochs chosen on the test trips, ten seeds paired with clean."""
    path = Path("results/results.csv")
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    df = df[(df.n_trips == 200) & df.seed.between(0, 9)]
    if metric not in df:
        return {}
    clean = df[df.dataset == "expert_clean"].set_index("seed")[metric]
    out = {}
    for e in SINGLE:
        x = df[df.dataset == e].set_index("seed")[metric]
        common = x.index.intersection(clean.index)
        if len(common):
            out[e] = 100 * (x[common] - clean[common]).mean()
    return out


def main():
    df = pd.read_csv(EXP / "results.csv")
    rng = np.random.default_rng(0)
    effect_rows, summary = [], []
    for metric, label in METRICS.items():
        clean = df[df.dataset == "expert_clean"].set_index(["draw", "seed"])[metric]
        orig = original_draw(metric)
        block = []
        for e in SINGLE:
            x = df[df.dataset == e].set_index(["draw", "seed"])[metric]
            common = x.index.intersection(clean.index)
            if not len(common):
                continue
            diff = 100 * (x[common] - clean[common])
            by_draw = {d: g.values for d, g in diff.groupby(level="draw")}
            means = np.array([v.mean() for v in by_draw.values()])
            for d, v in by_draw.items():
                effect_rows.append(dict(metric=metric, error=e, draw=d, reps=len(v), mean_diff=round(v.mean(), 3)))
            D = len(means)
            reps = np.array([len(v) for v in by_draw.values()])
            within = np.sqrt(np.mean([v.var(ddof=1) for v in by_draw.values()])) if reps.min() > 1 else np.nan
            between_var = means.var(ddof=1) - (within ** 2 / reps.mean() if reps.min() > 1 else 0) if D > 1 else np.nan
            t_ci = stats.t.interval(0.95, D - 1, loc=means.mean(), scale=means.std(ddof=1) / np.sqrt(D)) \
                if D > 1 else (np.nan, np.nan)
            h_ci = hier_boot(by_draw, rng) if D > 1 else (np.nan, np.nan)
            sign = np.sign(means.mean())
            block.append(dict(metric=metric, error=e, draws=D, reps_per_draw=int(reps.min()),
                              effect=round(means.mean(), 2),
                              hier_lo=round(h_ci[0], 2), hier_hi=round(h_ci[1], 2),
                              t_lo=round(t_ci[0], 2), t_hi=round(t_ci[1], 2),
                              draws_same_sign=f"{int((np.sign(means) == sign).sum())}/{D}",
                              sign_flip_p=round(sign_flip_p(means), 4),
                              sd_between=round(np.sqrt(max(between_var, 0)), 2) if D > 1 else np.nan,
                              sd_within=round(within, 2),
                              original_draw=round(orig.get(e, np.nan), 2)))
        if block:
            adj = holm([b["sign_flip_p"] for b in block])
            for b, a in zip(block, adj):
                b["holm_p"] = round(a, 4)
                b["replicates"] = bool(b["hier_lo"] > 0 or b["hier_hi"] < 0) and a < 0.05
            summary += block
            t = pd.DataFrame(block)
            print(f"\n=== {label} (change against clean BC in points; draws are the unit) ===")
            print(t[["error", "draws", "reps_per_draw", "effect", "hier_lo", "hier_hi", "draws_same_sign",
                     "sign_flip_p", "holm_p", "sd_between", "sd_within", "original_draw", "replicates"]]
                  .to_string(index=False))
    pd.DataFrame(effect_rows).to_csv(EXP / "draw_effects.csv", index=False)
    pd.DataFrame(summary).to_csv(EXP / "draw_summary.csv", index=False)
    clean = df[df.dataset == "expert_clean"]
    print(f"\nClean BC at {df.epochs.iloc[0]} epochs: success {100 * clean.success_rate.mean():.2f}%, "
          f"collisions {100 * clean.collision_rate.mean():.2f}% over {len(clean)} policies")
    print(f"Saved {EXP / 'draw_effects.csv'} and {EXP / 'draw_summary.csv'}")
    print("'replicates' = hierarchical interval excludes zero AND Holm corrected sign flip p over draws < 0.05")


if __name__ == "__main__":
    main()
