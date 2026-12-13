"""Recompute approach / target-aperture / hold diagnostics, no GPU required."""
from pathlib import Path
import csv
import sys
import zipfile
import json
import numpy as np

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parent / "itg_chapters_20261213"))
from diagnose import read, ARCHIVE, SHA
import hashlib


def save(name, header, rows):
    with (D / name).open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header.split())
        w.writerows(rows)


def archive_timing():
    assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() == SHA
    rows, cover = [], []
    with zipfile.ZipFile(ARCHIVE) as f:
        for method in ("pos", "pose", "C"):
            z = read(f, method)
            held, closed = z["success"], z["closure_found"]
            assert (closed | ~held).all()
            eligible = held & np.isfinite(z["entry6"])
            elapsed = z["pre"][eligible] - z["entry6"][eligible]
            steps = z["step_pre"][eligible] - z["entry6index"][eligible]
            assert (elapsed >= steps*.14 - 1e-5).all() and (elapsed <= steps*.16 + 1e-5).all()
            assert np.array_equal(steps == 0, elapsed == 0)
            rows.append([method, len(held), sum(held), sum(eligible), sum(steps == 0),
                         sum(steps == 1), sum(steps >= 2),
                         *np.round(np.quantile(elapsed, [.1, .5, .9]), 4)])
            d, prev = z["pre_x"][:, 6:36], z["prev_x"][:, 6:36]
            assert np.isfinite(d[closed]).all() and np.isfinite(prev[closed]).all()
            for cm in (3, 4, 5, 6, 8):
                one = closed & (d.min(axis=1) <= cm/100)
                both = closed & (np.maximum(d, prev).min(axis=1) <= cm/100)
                assert np.all(~both | one)
                cover.append([method, cm, sum(held), sum(closed & ~held), sum(one & held),
                              sum(one & ~held), sum(both & held), sum(both & ~held)])
    save("approach.csv", "model n held entered6_held same_step one_step two_or_more p10_s p50_s p90_s", rows)
    save("persistence.csv", "model cm held failed_after_closure one_held one_failed two_held two_failed", cover)


def lag_timing(root):
    summary = json.loads((root / "summary.json").read_text())
    assert summary["checkpoint_step"] == 25000
    assert summary["environment"]["scalers_unchanged"] and summary["environment"]["hold_steps"] == 10
    names = summary["objects"]
    assert len(names) == 30
    rows = sorted(csv.DictReader((root / "episodes.csv").open()),
                  key=lambda r: (int(r["wave"]), int(r["env_id"])))
    assert len(rows) == 3840
    for w in range(4):
        z = np.load(root / ("wave_%d.npz" % w))
        assert np.isclose(z["dt"], .005)
        assert np.all(np.isin(z["ticks"], (28, 32)))
        assert np.array_equal(z["applied"], z["delay_ticks"] * np.isfinite(z["t"][0]))
        for i, ticks in enumerate(z["delay_ticks"]):
            r = rows[w*960+i]
            assert int(r["wave"]) == w and int(r["env_id"]) == i and r["object"] == names[i % 30]
            r.update(dict(zip(z["cols"], z["t"][:, i])))
            r["ms"] = int(ticks * 5)
            if np.isfinite(r["pre_s"]):
                assert r["origin_m"] < .2 and r["old_target_m"] >= r["new_target_m"] - 1e-6
                assert r["pre_s"] + r["cycle_s"] <= float(r["seconds"]) + .00001
                assert r["ms"] * .001 < r["cycle_s"]
    groups, strata = [], []
    for ms in [0, 40, 80, 120]:
        trial = [r for r in rows if r["ms"] == ms]
        assert len(trial) == 960
        for name in names:
            for wave in range(4):
                sub = [r for r in trial if r["object"] == name and int(r["wave"]) == wave]
                assert len(sub) == 8
                strata.append([ms, name, wave, len(sub), sum(r["success"] == "True" for r in sub)])
        triggered = [r for r in trial if np.isfinite(r["pre_s"])]
        held = sum(r["success"] == "True" for r in trial)
        lifted = sum(r["ever_lifted"] == "True" for r in trial)
        # Ignore terminal-step readings for width statistics.
        live = [r for r in triggered if r["pre_s"]+r["cycle_s"] < float(r["seconds"])-1e-5]
        stats = [np.median([r[k] for r in live]) for k in ("width_pre_m", "width_post_m", "origin_m",
                                                           "speed_mps", "old_target_m", "new_target_m")]
        groups.append([ms,len(trial),len(triggered),lifted,held,round(100*held/len(trial),3),
                       sum(r["object_fell"]=="True" for r in trial),
                       sum(r["success"]=="True" and float(r["seconds"])<=5.00001 for r in trial),
                       len(live), *np.round(stats, 6)])
    save("lag_effect.csv","delay_ms n triggered ever_lifted held held_pct fell held_by_5s n_live "
         "pre_width_m post_width_m pre_dist_m pre_speed_mps old_target_m new_target_m",groups)
    save("blocks.csv","delay_ms object wave n held",strata)
    counts = np.array([s[-1] for s in strata]).reshape(4, 30, 4)
    print("Held per wave in groups 0/40/80/120",counts.sum(axis=1))
    print("Objects with fewer holds than 0ms", (counts.sum(2)<counts[0].sum(1)).sum(1))
    # Neyman plug-in upper variance bound per object x wave stratum, n = 8 per arm.
    # Descriptive marginal intervals, without multiplicity or seed effects.
    estimates = []
    for j in range(1,4):
        p, c = counts[j] / 8, counts[0] / 8
        gap = np.mean(p-c)
        se = np.sqrt(np.sum((p*(1-p)+c*(1-c))/7)) / p.size
        change = (counts[j]-counts[0]).sum(1)
        estimates.append([j*40, *np.round(np.array([gap, se, gap-1.96*se, gap+1.96*se])*100, 5),
                          sum(change<0),sum(change==0),sum(change>0)])
    save("contrast.csv","delay_ms diff_pp se_pp low95_pp high95_pp objects_down same up",estimates)
    # Predefined object subset from the original study. Include all assigned episodes.
    hard = set("pitcher power_drill book_holder_3 lipton_tea sugar_box plate_holder phillips_screwdriver plastic_banana".split())
    assert hard.issubset(names)
    per_object=[]
    for name in names:
        for ms in [0,40,80,120]:
            trial = [r for r in rows if r["ms"] == ms and r["object"] == name]
            assert len(trial)==32
            t = sum(np.isfinite(r["pre_s"]) for r in trial)
            held = sum(r["success"]=="True" for r in trial)
            lifted = sum(r["ever_lifted"]=="True" for r in trial)
            assert not any(r["success"]=="True" and r["ever_lifted"]!="True" for r in trial)
            per_object.append([name,int(name in hard),ms,len(trial),t,lifted,held])
    save("objects.csv","object hard8 delay_ms n triggered lifted held",per_object)


if __name__ == "__main__":
    archive_timing()
    if len(sys.argv) > 1:
        lag_timing(Path(sys.argv[1]))

