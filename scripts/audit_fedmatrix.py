#!/usr/bin/env python3
"""Read-only diagnostics for the archived FedMATRIX CIFAR-100 studies.
Run python3 audit_fedmatrix.py /path/to/fedmatrix-lora (standard library only).
Inputs are the archived CSVs at be924db820739a6e021c6730c657eee096d470f2.
The value-count predictor is a post-hoc diagnostic, not a trained V-only model.
"""
import argparse
import csv
import json
import math
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean, median, stdev


def require(condition, why):
    if not condition:
        raise ValueError(why)


def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def group(r):
    return r["distribution"], r["checkpoint"], int(r["seed"]), int(r["client_id"])


def mask(r):
    m = sorted(json.loads(r.get("matrix_indices") or r["mask"]))
    require(len(set(m)) == len(m) == int(r["matrix_count"]) == 12 and
            int(r["rank"]) == 8 and int(r["train_steps"]) == 20, "Unexpected treatment")
    return tuple(m)


def ranks(x):
    # Average rank for ties. Adding a constant to ranks leaves r_s unchanged.
    out = [0.] * len(x)
    ids = sorted(range(len(x)), key=x.__getitem__)
    start = 0
    while start < len(x):
        end = start + 1
        while end < len(x) and x[ids[end]] == x[ids[start]]:
            end += 1
        for j in ids[start:end]:
            out[j] = (start + end - 1) / 2
        start = end
    return [r - (len(out) - 1) / 2 for r in out]


def spearman(x, y):
    require(len(x) == len(y) and all(math.isfinite(t) for t in x+y), "Invalid ranking")
    a, b = ranks(x), ranks(y)
    norm = math.sqrt(sum(t*t for t in a)*sum(t*t for t in b))
    require(norm > 0, "Constant ranking. Report separately before aggregation.")
    return sum(u*v for u, v in zip(a, b)) / norm


def summarize(d):
    # Equal client weights within each seed. Report mean and sample SD over seeds.
    by_seed, by_setting = defaultdict(list), defaultdict(list)
    for key, x in d.items():
        by_seed[key[:3]].append(x)
    for key, x in sorted(by_seed.items()):
        require(len(x) == 5, "Need five clients per seed")
        by_setting[key[:2]].append(mean(x))
    require(len(by_setting) == 6 and all(len(v) == 3 for v in by_setting.values()),
            "Expected six cells with three seeds each")
    return by_setting


def main(root):
    assets = root / "paper_assets"
    folder = assets / "05_figures" / "experiment_p2_20261027"
    names = {}
    for r in rows(folder / "score_inputs.csv"):
        mod = re.fullmatch(r"vit\.encoder\.layer\.(\d+)\.attention\.attention\.(query|key|value)",
                           r["candidate_module"])
        require(mod is not None, "Unknown module")
        j = int(r["matrix_index"])
        require(names.setdefault(j, mod.groups()) == mod.groups(), "Inconsistent index")
    require(len(set(names.values())) == len(names) == 36, "Missing module names")

    def counts(r):
        items = [names[j] for j in mask(r)]
        return sum(x[1] == "value" for x in items), len(set(x[0] for x in items))

    pairs, pool = defaultdict(dict), defaultdict(dict)
    for r in rows(folder / "all_results.csv"):
        if r["method"] in {"Local-Matrix", "Local-Layer"}:
            row = pairs[group(r)]
            require(r["status"] == "feasible" and r["method"] not in row, "Missing or duplicate")
            row[r["method"]] = r
    for r in rows(assets / "04_manuscript" / "generated" / "a_corrected_configuration_records.csv"):
        g = pool[group(r)]
        key = mask(r)
        require(key not in g, "Duplicate configuration")
        g[key] = r
    require(len(pairs) == 90 and set(pairs) == set(pool), "Different populations")
    val, blocks, extra, timing, memory, overlap, margins = [], [], {}, [], [], 0, []
    for key, p in pairs.items():
        m, l = p["Local-Matrix"], p["Local-Layer"]
        require(counts(l) == (4, 4), "Unexpected layer mask")
        for field in ("trainable_parameters", "val_loss_before", "modeled_latency_sec",
                      "paired_training_seed", "train_steps", "rank", "matrix_count"):
            require(math.isclose(float(m[field]), float(l[field]), abs_tol=1e-8), field)
        vm, bm = counts(m)
        val.append(vm)
        blocks.append(bm)
        memory.append(float(m["memory_gb"]) - float(l["memory_gb"]))
        timing.append(float(m["train_seconds"]) / float(l["train_seconds"]) - 1)
        gain = float(m["val_loss_reduction"])
        extra[key] = gain - float(l["val_loss_reduction"])
        sm, sl = (float(row["calibrated_score_sum"]) for row in (m, l))
        require(sm > 0 and sm + 1e-12 >= sl, "Check the paired score sums")
        margins.append((sm-sl)/sm)
        require(len(pool[key]) == 12, "Incomplete configuration set")
        if mask(m) in pool[key] and math.isclose(
                gain, float(pool[key][mask(m)]["val_loss_reduction"]), abs_tol=1e-9):
            overlap += 1
    sets = summarize(extra)
    print("Paired units / positive differences / seed means above zero:",
          len(pairs), sum(x>0 for x in extra.values()), sum(x>0 for xs in sets.values() for x in xs))
    print(f"Matrix mean V count {mean(val):.4f}, mean blocks {mean(blocks):.4f}. Layer gives 4 of each.")
    print("Cases where V count equals blocks covered:", sum(v==b for v,b in zip(val,blocks)))
    print("Positive score gaps:", sum(x>0 for x in margins),
          f"Median fractional score loss from grouping {(median(margins)):.2%}")
    print(f"Mean modeled memory difference {mean(memory):+.4f} GB")
    print(f"Recorded train_seconds median paired relative difference {median(timing):+.2%}")
    print("Timing is descriptive only. Training order and GPU synchronization were not controlled for timing.")
    print("Matrix masks with identical recorded gain in ranking data:", overlap)
    for key, v in sorted(sets.items()):
        print(*key, f"matrix minus layer {mean(v):+.5f} +/- {stdev(v):.5f}")
    for only_random in (False, True):
        summary = {}
        selected = {k:[r for r in g.values() if not only_random or r["method"]=="Random"]
                    for k,g in pool.items()}
        sizes = list(map(len, selected.values()))
        print("Random subset" if only_random else "All configurations",
              f"rows={sum(sizes)} range per unit={min(sizes)}..{max(sizes)}")
        for name in ("pred_local_raw", "pred_local_depth", "V_count"):
            coeffs = {}
            for key, rs in selected.items():
                x = [counts(r)[0] if name=="V_count" else float(r[name]) for r in rs]
                y = [float(r["val_loss_reduction"]) for r in rs]
                coeffs[key] = spearman(x, y)
            summary[name] = summarize(coeffs)
        print("partition state", *summary)
        for key in sorted(sets):
            print(*key, *(f"{mean(s[key]):.4f}+/-{stdev(s[key]):.4f}" for s in summary.values()))
        print("Macro mean", *(f"{mean(map(mean, s.values())):.6f}" for s in summary.values()))
        # Exploratory comparison with identical V count. Every pair stays inside
        # one client, one partition, one seed and one checkpoint. No iid claim.
        hits = defaultdict(dict)
        pair_count = 0
        for key, rs in selected.items():
            local = defaultdict(list)
            for a, b in combinations(rs, 2):
                if counts(a)[0] != counts(b)[0]:
                    continue
                dy = float(a["val_loss_reduction"]) - float(b["val_loss_reduction"])
                if dy == 0:
                    continue
                pair_count += 1
                for name in ("pred_local_raw", "pred_local_depth", "physical_block_sum"):
                    if name == "physical_block_sum":
                        x1, x2 = (sum(int(names[j][0]) for j in mask(r)) for r in (a, b))
                    else:
                        x1, x2 = float(a[name]), float(b[name])
                    local[name].append(0.5 if x1 == x2 else float((x1-x2)*dy > 0))
            require(bool(local), "Unit without any eligible same-V pair")
            for name, values in local.items():
                hits[name][key] = mean(values)
        print("Same-V pairs (dependent):", pair_count)
        for name, values in hits.items():
            print(name, "macro accuracy", f"{mean(map(mean, summarize(values).values())):.4%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("repo", type=Path, nargs="?", default=Path.cwd())
    main(ap.parse_args().repo)
