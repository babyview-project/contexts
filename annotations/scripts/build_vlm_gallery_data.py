#!/usr/bin/env python3
"""Build data/vlm_ratings.json: the video LLMs' activity ratings for the admin gallery.

Reads the per-shard label-scoring outputs (inference/vlm_label_scoring.py: one row per model, prompt
version, task, clip and label, with the label's probability) and writes, for each task:
  - each model's top 3 labels per clip and prompt version
  - the "ranked afterwards" version (posthoc): from the no-ranking prompt's probabilities, every label
    above --posthoc-threshold (and always the top label) is a candidate, and the candidate in the earliest
    tier of activities.json's activityPriority wins, then the more probable one
  - Krippendorff's alpha between models per prompt version, over every scored clip

The gallery shows ratings for the clips it serves; the alphas also cover the scored clips that aren't in the
app. Agreement with coders is computed by the server from the live annotations.

    python scripts/build_vlm_gallery_data.py \
        --raw-dir /data2/tsepuri/vlm_label_scoring/rankings/out --out data/vlm_ratings.json
"""

import argparse
import glob
import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

MODELS = ["qwen3.8-27b", "internvl3.5-30b-a3b", "kimi-vl-a3b"]
CONDITIONS = {
    "instructions": "No ranking",
    "posthoc": "No ranking, ranked afterwards",
    "ranking": "Ranking",
    "ranking_listed": "Ranking, listed",
    "ranking_moving": "Ranking + moving around",
    "ranking_moving_listed": "Ranking + moving around, listed",
    "other_first": "Ranking, other first",
    "moved_first": "Ranking, moved first",
    "instructions_no_none": "No ranking, no 'no activity'",
    "ranking_listed_no_none": "Ranking, listed, no 'no activity'",
    "ranking_moving_listed_no_none": "Ranking + moving around, listed, no 'no activity'",
}
# Highest agreement between models on 1000 clips (irr/rankings.qmd)
BEST = {"do": "ranking_moving_listed_no_none", "see": "posthoc"}
LOCOMOTION = {"do": ["walking", "crawling", "being moved around"], "see": ["walking", "crawling"]}


def alpha(counts):
    """Krippendorff's nominal alpha from a clips x labels count matrix (clips with < 2 ratings dropped)."""
    m = counts.sum(1)
    counts, m = counts[m >= 2], m[m >= 2]
    if not len(m):
        return None
    d = (m * (m - 1) - (counts * (counts - 1)).sum(1)) / (m - 1)
    nc = counts.sum(0)
    n = nc.sum()
    denom = n ** 2 - (nc ** 2).sum()
    return None if denom == 0 else float(1 - (n - 1) * d.sum() / denom)


def model_alpha(tops, models):
    t = tops[tops.model.isin(models)]
    counts = pd.crosstab(t.videoFilename, t.label).to_numpy()
    return alpha(counts)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", default="/data2/tsepuri/vlm_label_scoring/rankings/out")
    p.add_argument("--activities", default=os.path.join(here, "..", "activities.json"))
    p.add_argument("--posthoc-threshold", type=float, default=0.10)
    p.add_argument("--top", type=int, default=3, help="labels kept per clip, model and prompt version")
    p.add_argument("--out", default=os.path.join(here, "..", "data", "vlm_ratings.json"))
    args = p.parse_args()

    files = sorted(glob.glob(os.path.join(args.raw_dir, "*_shard*of*.csv")))
    d = pd.concat((pd.read_csv(f, usecols=["model", "condition", "task", "videoFilename", "label", "prob"]) for f in files),
                  ignore_index=True)
    d["label"] = d.label.replace({"playing without toy": "playing without object"})
    d = d.drop_duplicates(["model", "condition", "task", "videoFilename", "label"], keep="last")
    priority = json.load(open(args.activities))["activityPriority"]

    def tier(task, label):
        labels = LOCOMOTION[task] if label == "moving around" else [label]
        hits = [i for i, t in enumerate(priority[task]) if any(l in t for l in labels)]
        return min(hits) if hits else 0  # "*" tier

    d["tier"] = [tier(t, l) for t, l in zip(d.task, d.label)]
    key = ["model", "condition", "task", "videoFilename"]

    # Keep only prompt versions every model finished on every clip
    cov = d.groupby(["model", "condition", "task"]).videoFilename.nunique().reset_index()
    full = cov.groupby(["condition", "task"]).filter(
        lambda g: set(g.model) == set(MODELS) and g.videoFilename.nunique() == 1)[["condition", "task"]].drop_duplicates()
    d = d.merge(full, on=["condition", "task"])

    ranked = d.sort_values(key + ["prob"], ascending=[True] * 4 + [False])
    top_n = ranked.groupby(key).head(args.top)

    base = d[d.condition == "instructions"].copy()
    base["max"] = base.groupby(key).prob.transform("max")
    cand = base[(base.prob > args.posthoc_threshold) | (base.prob == base["max"])]
    post = cand.sort_values(key + ["tier", "prob"], ascending=[True] * 4 + [True, False]).groupby(key).head(1)
    post = post.assign(condition="posthoc")
    top_n = pd.concat([top_n, post[top_n.columns]], ignore_index=True)

    out = {"built": datetime.now(timezone.utc).isoformat(timespec="seconds"), "models": MODELS,
           "posthocThreshold": args.posthoc_threshold, "locomotion": LOCOMOTION, "best": BEST, "tasks": {}}
    for task in ["do", "see"]:
        t = top_n[top_n.task == task]
        conds = [c for c in CONDITIONS if c in set(t.condition)]
        tops = t.sort_values("prob", ascending=False).groupby(["model", "condition", "videoFilename"]).head(1)
        alphas = {}
        for c in conds:
            tc = tops[tops.condition == c]
            alphas[c] = {"all": model_alpha(tc, MODELS), "qwen+internvl": model_alpha(tc, MODELS[:2]),
                         "clips": int(tc.videoFilename.nunique())}
        clips = {}
        for (video, cond, model), g in t.groupby(["videoFilename", "condition", "model"], sort=False):
            clips.setdefault(video, {}).setdefault(cond, {})[model] = [[l, round(float(pr), 4)] for l, pr in zip(g.label, g.prob)]
        out["tasks"][task] = {"conditions": [{"key": c, "label": CONDITIONS[c],
                                              "mergesLocomotion": c.startswith("ranking_moving")} for c in conds],
                              "modelAlpha": alphas, "clips": clips}
        print(f"{task}: {len(clips)} clips, {len(conds)} prompt versions")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
