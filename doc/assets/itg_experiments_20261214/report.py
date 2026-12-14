"""Tabulate training windows and matched Level03 evaluations. No simulator required."""
import argparse
from collections import Counter
import csv
import json
import math
from statistics import mean, median, quantiles, stdev

from run import DQ, GROUPS, HARD8, directory


def curve(path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    events = EventAccumulator(str(path), size_guidance={"scalars": 0}).Reload()
    window = range(25200, 26401, 240)

    def series(name):
        values = {p.step: p.value for p in events.Scalars("SuccessRate / " + name) if p.step <= 30000}
        if not all(step in values for step in window):
            raise ValueError(f"{path}: 25.2–26.4k window incomplete for {name}")
        return values

    total = series("total")
    hard = [series(name) for name in HARD8]
    first = min((s for s in total if total[s] >= .90), default=None)
    if first is None and max(total) < 29760:
        first = "unfinished"
    print(path.name, "log_total=%.4f hard8=%.4f first90=%s last=%s" % (
        mean(total[s] for s in window), mean(v[s] for s in window for v in hard),
        first or ">30000", max(total)))


def read(group, seed, opt):
    path = directory(group, seed, opt.smoke)
    tag = ("hard" if opt.hard else "level03") + f"_{opt.step}_e2026"
    root = path / "eval" / tag
    summary = json.loads((root / "summary.json").read_text())
    recipe = json.loads((path / "itg_variant.json").read_text())
    settings, names = summary["settings"], summary["objects"]
    n, slots = (1, 1) if opt.smoke else (100, 20)
    if (recipe["group"] != group or recipe["training_seed"] != seed or recipe["smoke"] != opt.smoke
            or names != recipe["objects"] or len(set(names)) != 45 or not set(HARD8) <= set(names)
            or summary["checkpoint_step"] != opt.step or settings["seed"] != 2026
            or settings["episodes_per_object"] != n or settings["envs_per_object"] != slots
            or not summary["environment"]["deterministic_policy"]
            or settings["task"]["preset"] != ("hard" if opt.hard else None)):
        raise ValueError(f"{root}: unexpected run or protocol")
    rows = {}
    with (root / "episodes.csv").open() as f:
        for r in csv.DictReader(f):
            name, wave, slot = r["object"], int(r["wave"]), int(r["slot"])
            key = (name, wave, slot)
            if (key in rows or not 0 <= slot < slots or not 0 <= wave < n // slots
                    or int(r["env_id"]) != slot * len(names) + names.index(name)):
                raise ValueError(f"Invalid or duplicate slot {key}")
            for col in ("success", "closure_found", "ever_lifted"):
                r[col] = {"True": True, "False": False}[r[col]]
            r["by5"] = r["success"] and float(r["seconds"]) <= 5.
            rows[key] = r
    if len(rows) != 45 * n:
        raise ValueError(f"Incomplete records: {root}")
    return rows, (names, settings, recipe["bank_sha256"])


def describe(label, rows):
    closed = [r for r in rows if r["closure_found"]]

    def med(field):
        vals = [float(r[field]) for r in closed if r.get(field)]
        return f"{median(vals):.4f}({len(vals)})" if vals else "NA"

    print(label, "n", len(rows), "close", len(closed), "lift&close", sum(r["ever_lifted"] for r in closed),
          "success&close", sum(r["success"] for r in closed),
          "by5", sum(r["by5"] for r in rows), "outcomes", dict(Counter(r["outcome"] for r in rows)))
    print("  median(n)", " ".join(f"{f}={med(f)}" for f in
          ("closure_s", "closure_rel_speed_mps", "closure_distance_m", "closure_candidate_m", "pre_lead_m")))


def compare(opt, seed):
    print(f"\n{opt.left} vs {opt.right} s{seed} step={opt.step}", "hard" if opt.hard else "Level03")
    a, protocol = read(opt.left, seed, opt)
    b, other = read(opt.right, seed, opt)
    if protocol != other or a.keys() != b.keys():
        raise ValueError("Mismatched bank, objects, evaluation conditions or episode keys")
    if all(r.get("start_object_x") for rows in (a, b) for r in rows.values()):
        drift = [math.sqrt(sum((float(a[k][f])-float(b[k][f]))**2
                               for f in ("start_object_x", "start_object_y", "start_object_z"))) for k in a]
        print(f"initial object XYZ: >1mm={sum(x>.001 for x in drift)}/{len(drift)}, max={max(drift):.5g} m")
    else:
        print("initial object XYZ unavailable")
    describe(opt.left, list(a.values()))
    describe(opt.right, list(b.values()))
    common = [k for k in a if a[k]["success"] and b[k]["success"]]
    if common:
        print("both successful", len(common), "mean seconds A-B",
              round(mean(float(a[k]["seconds"])-float(b[k]["seconds"]) for k in common), 4))
    for metric in ("closure_s", "closure_rel_speed_mps", "closure_candidate_m", "pre_lead_m",
                   "base_path_ratio"):
        matched = [k for k in a if a[k].get(metric) and b[k].get(metric)]
        if matched:
            differences = [float(a[k][metric]) - float(b[k][metric]) for k in matched]
            print("paired", metric, "n", len(matched), "median A-B", round(median(differences), 5))
    delta = {}

    def subset(label, keys):
        keys = list(keys)
        if not keys:
            print(label, "n=0")
            return
        x, y = ([int(rows[k]["success"]) for k in keys] for rows in (a, b))
        wins = sum(i > j for i, j in zip(x, y))
        losses = sum(i < j for i, j in zip(x, y))
        delta[label] = 100 * (mean(x) - mean(y))
        print(f"{label:12} n={len(x):4} SR={mean(x):.4f}/{mean(y):.4f} "
              f"delta_pp={delta[label]:+.2f} wins/losses={wins}/{losses}")

    import yaml
    asset = yaml.safe_load((DQ / "data/cfg/DQ_teacher_d1_piper_shapes.yaml").read_text())
    if set(protocol[0]) != set(asset["keep"]) | set(asset["add"]):
        raise ValueError("Object selection changed")
    subset("all45", a)
    for name, objects in (("hard8", HARD8), ("original26", asset["keep"]), ("geometry19", asset["add"])):
        subset(name, (k for k in a if k[0] in objects))
    if opt.speed:
        c, ref = read("C", seed, opt)
        if protocol != ref or c.keys() != a.keys():
            raise ValueError("C reference is not aligned")
        for metric in ("closure_object_speed_mps", "early_speed_xy_mps"):
            print("reference C:", metric)
            prefix = "close_" if metric.startswith("closure") else "early_"
            bins = {name: [] for name in ("low", "mid", "high", "NA")}
            speeds = [float(r[metric]) for r in c.values() if r.get(metric)]
            if len(speeds) < 3:
                print("insufficient reference speeds; missing", len(c)-len(speeds))
                continue
            lo, hi = quantiles(speeds, n=3, method="inclusive")
            print("tercile boundaries (m/s)", round(lo, 5), round(hi, 5))
            for k in a:
                v = c[k].get(metric)
                bins["NA" if not v else "low" if float(v)<lo else "mid" if float(v)<hi else "high"].append(k)
            for label, keys in bins.items():
                subset(prefix + label, keys)
            if prefix+"low" in delta and prefix+"high" in delta:
                delta[prefix+"H-L"] = delta[prefix+"high"] - delta[prefix+"low"]
                print(prefix+"H-L", round(delta[prefix+"H-L"], 2), "pp")
    return delta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="mode", required=True)
    training = cmd.add_parser("curve")
    training.add_argument("group", choices=GROUPS)
    paired = cmd.add_parser("pair")
    paired.add_argument("left", choices=GROUPS)
    paired.add_argument("right", choices=GROUPS)
    paired.add_argument("--speed", action="store_true", help="Bin with the same seed's C evaluation")
    paired.add_argument("--step", type=int)
    paired.add_argument("--hard", action="store_true")
    paired.add_argument("--smoke", action="store_true")
    for parser in (training, paired):
        parser.add_argument("seeds", type=int, nargs="+")
    opt = p.parse_args()
    if len(set(opt.seeds)) != len(opt.seeds):
        p.error("Repeated training seed")
    if opt.mode == "curve":
        for seed in opt.seeds:
            curve(directory(opt.group, seed, False))
        return
    if opt.step is None:
        opt.step = 24 if opt.smoke else 25000
    deltas = [compare(opt, seed) for seed in opt.seeds]
    if len(deltas) > 1:
        print("\nAcross training seeds", opt.seeds, "paired differences, pp (mean +/- sample SD)")
        for key in deltas[0]:
            if all(key in d for d in deltas):
                values = [d[key] for d in deltas]
                print(f"{key:12} {mean(values):+.2f} +/- {stdev(values):.2f}")


if __name__ == "__main__":
    main()
