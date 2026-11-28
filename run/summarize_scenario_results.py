#!/usr/bin/env python3
"""Summarise ScenarioScheduler result files (scenario_results_*.json) into comparison tables per predictor.

Arguments are LABEL=GLOB (several files per label are merged) or plain globs (label from each file's meta block).
Writes <out>_per_scenario.csv, <out>_summary.csv, <out>_summary.md and, with --latex, <out>_summary.tex
(needs \\usepackage{booktabs}). Run from the repository root, e.g.:
    python run/summarize_scenario_results.py static="ExperimentRecordings/scenario_results_static_*.json" pp="ExperimentRecordings/scenario_results_pp_*.json"

Metric definitions (keep in sync with the report). Lap times and overtakes are from the final try of a scenario;
crash, failure, lap and overtake counts are summed over all tries.
    other failures     all non-crash failures: leave_track, spinning, stuck, timeout, other
    lap1_time          first lap of the final try (random standing start)
    mean_lap_time      mean of laps 2..N of the final try ("clean" laps)
    first-try success  scenarios completed on the first try / scenarios
    crashes per lap    (car + wall) / laps_total
    failures per lap   (car + wall + other failures) / laps_total
    overtakes per lap  overtakes_total / laps_total
    lap time (all)     pooled mean +- std over the clean laps of all final tries
    lap time (common)  pooled mean over scenarios completed by every label. Use this one to compare predictors:
                       "all" averages over a different subset per label, so failing hard scenarios looks faster.
"""

import argparse
import csv
import glob
import json
import math
import os
import sys
from datetime import datetime

import numpy as np

NAN = float("nan")


# -----------------------------------------------------------------------------
# Loading and consistency checks
# -----------------------------------------------------------------------------
def label_from_meta(meta, path):
    """Derive a run label from the meta block written in on_simulation_end."""
    if meta.get("label"):
        return str(meta["label"])
    if meta.get("use_prediction") is False:
        return "static"
    pred = meta.get("opponent_predictor")
    if pred:
        if pred == "gp" and meta.get("gp_mode"):
            return f"gp-{meta['gp_mode']}"
        return str(pred)
    # Old files do not record the predictor: fall back to the file name.
    return os.path.splitext(os.path.basename(path))[0]


def parse_spec(spec):
    """'label=pattern' -> (label, pattern); 'pattern' -> (None, pattern)."""
    if "=" in spec and not os.path.exists(spec):
        label, pattern = spec.split("=", 1)
        return label.strip(), pattern.strip()
    return None, spec


def scenario_key(meta, rec):
    # The scenario file is part of the key, so runs on several maps can be merged
    # and scenarios are only matched across labels if they come from the same file.
    return (meta.get("scenario_file", "?"), int(rec.get("scenario", -1)), rec.get("seed"))


def load_runs(specs):
    runs = {}
    for spec in specs:
        label, pattern = parse_spec(spec)
        files = sorted(glob.glob(pattern))
        if not files:
            sys.exit(f"error: no file matches {pattern!r}")
        for path in files:
            with open(path) as f:
                data = json.load(f)  # Python's json accepts the NaN tokens json.dump writes
            meta = data.get("meta", {})
            lab = label or label_from_meta(meta, path)
            run = runs.setdefault(lab, {"files": [], "metas": [], "records": {}})
            run["files"].append(path)
            run["metas"].append(meta)
            for rec in data.get("scenarios", []):
                key = scenario_key(meta, rec)
                if key in run["records"]:
                    print(f"warning [{lab}]: scenario {key[1]} (seed {key[2]}) appears twice; "
                          f"keeping the one from {os.path.basename(path)}")
                run["records"][key] = rec
    return runs


def expected_scenarios(meta):
    if "n_scenarios" in meta:
        return int(meta["n_scenarios"])
    path = meta.get("scenario_file")
    if path and os.path.exists(path):
        with open(path) as f:
            return len(json.load(f).get("scenarios", []))
    return None


def check_runs(runs):
    """Warn about truncated runs and protocol differences between labels."""
    for lab, run in runs.items():
        expected = {}
        for meta in run["metas"]:
            n = expected_scenarios(meta)
            if n is not None:
                expected[meta.get("scenario_file", "?")] = n
        for sf, n in expected.items():
            got = sum(1 for k in run["records"] if k[0] == sf)
            if got < n:
                print(f"warning [{lab}]: only {got}/{n} scenarios of {sf} recorded "
                      f"(run stopped early, e.g. SIMULATION_LENGTH reached?)")
    for field in ("laps_per_try", "max_retries", "map_name", "opponents_controller",
                  "number_of_opponents", "experiment_max_length"):
        values = {str(m.get(field)) for run in runs.values() for m in run["metas"] if field in m}
        if len(values) > 1:
            print(f"warning: runs differ in {field}: {sorted(values)}")


# -----------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------
def finite(xs):
    out = []
    for x in xs:
        if x is None:
            continue
        x = float(x)
        if math.isfinite(x):
            out.append(x)
    return out


def mean_or_nan(xs):
    return float(np.mean(xs)) if len(xs) else NAN


def ratio(a, b):
    return a / b if b else NAN


def scenario_row(label, key, rec, skip_first_lap):
    laps = finite(rec.get("final_lap_times", []))
    clean = laps[1:] if skip_first_lap else laps
    reasons = {str(k): int(v) for k, v in (rec.get("failures_by_reason") or {}).items()}
    # The scheduler counts timeouts separately, not in other_failures or failures_by_reason.
    timeouts = int(rec.get("timeouts", 0))
    if timeouts:
        reasons["timeout"] = timeouts
    row = dict(
        label=label,
        scenario_file=key[0],
        scenario=key[1],
        seed=key[2],
        completed=bool(rec.get("completed", False)),
        final_outcome=rec.get("final_outcome"),
        tries=int(rec.get("final_try", 1)),
        tries_allowed=rec.get("tries_allowed"),
        car_crashes=int(rec.get("car_collisions", 0)),
        wall_crashes=int(rec.get("wall_collisions", 0)),
        other_failures=int(rec.get("other_failures", 0)) + timeouts,
        failure_reasons=";".join(f"{k}:{v}" for k, v in sorted(reasons.items())),
        laps_total=int(rec.get("laps_total", 0)),
        overtakes_total=int(rec.get("overtakes_total", 0)),
        final_overtakes=int(rec.get("final_overtakes", 0)),
        lap1_time=laps[0] if laps else NAN,
        mean_lap_time=mean_or_nan(clean),
        n_clean_laps=len(clean),
    )
    row["_clean_laps"] = clean
    row["_reasons"] = reasons
    row["_key"] = key
    return row


def common_completed_keys(rows_by_label):
    sets = [{r["_key"] for r in rows if r["completed"]} for rows in rows_by_label.values()]
    return set.intersection(*sets) if sets else set()


def summarise(rows, common):
    n = len(rows)
    completed = sum(r["completed"] for r in rows)
    first_try = sum(r["completed"] and r["tries"] == 1 for r in rows)
    laps = sum(r["laps_total"] for r in rows)
    car = sum(r["car_crashes"] for r in rows)
    wall = sum(r["wall_crashes"] for r in rows)
    other = sum(r["other_failures"] for r in rows)
    reasons = {}
    for r in rows:
        for k, v in r["_reasons"].items():
            reasons[k] = reasons.get(k, 0) + v
    overtakes = sum(r["overtakes_total"] for r in rows)
    clean_all = [t for r in rows for t in r["_clean_laps"]]
    clean_common = [t for r in rows if r["_key"] in common for t in r["_clean_laps"]]
    lap1 = finite([r["lap1_time"] for r in rows if r["completed"]])
    out = dict(
        scenarios=n,
        completed=completed,
        completion_share=ratio(completed, n),
        first_try_success=ratio(first_try, n),
        mean_tries=mean_or_nan([r["tries"] for r in rows]),
        car_crashes=car,
        wall_crashes=wall,
        other_failures=other,
        laps_total=laps,
        crashes_per_lap=ratio(car + wall, laps),
        failures_per_lap=ratio(car + wall + other, laps),
        overtakes_total=overtakes,
        overtakes_per_lap=ratio(overtakes, laps),
        lap1_mean=mean_or_nan(lap1),
        lap_time_mean=mean_or_nan(clean_all),
        lap_time_std=float(np.std(clean_all, ddof=1)) if len(clean_all) > 1 else NAN,
        n_clean_laps=len(clean_all),
        lap_time_common=mean_or_nan(clean_common),
        n_common_scenarios=len(common),
    )
    for k, v in sorted(reasons.items()):
        out[f"fail_{k}"] = v
    return out


# -----------------------------------------------------------------------------
# Formatting
# -----------------------------------------------------------------------------
def summary_rows(skip_first_lap, reasons=()):
    laps_name = "laps 2+" if skip_first_lap else "all laps"
    reason_rows = [(f"fail_{k}", f"  of which {k}", "d") for k in reasons]
    return [
        ("scenarios", "Scenarios", "d"),
        ("completion_share", "Completion share", "pct"),
        ("first_try_success", "First-try success", "pct"),
        ("mean_tries", "Mean tries per scenario", ".2f"),
        ("car_crashes", "Car crashes (all tries)", "d"),
        ("wall_crashes", "Wall crashes (all tries)", "d"),
        ("other_failures", "Other failures (all tries)", "d"),
        *reason_rows,
        ("laps_total", "Laps (all tries)", "d"),
        ("crashes_per_lap", "Crashes per lap", ".3f"),
        ("failures_per_lap", "Failures per lap (incl. crashes)", ".3f"),
        ("overtakes_total", "Overtakes (all tries)", "d"),
        ("overtakes_per_lap", "Overtakes per lap", ".2f"),
        ("lap1_mean", "Lap 1 time [s]", ".2f"),
        ("lap_time_mean", f"Lap time, {laps_name} [s]", ".2f"),
        ("lap_time_std", f"Lap time std, {laps_name} [s]", ".2f"),
        ("lap_time_common", f"Lap time, {laps_name}, common scenarios [s]", ".2f"),
        ("n_common_scenarios", "Common completed scenarios", "d"),
    ]


def fmt(v, f):
    if v is None or v == "":
        return "0" if f == "d" else "–"
    if isinstance(v, float) and math.isnan(v):
        return "–"
    if f == "pct":
        return f"{100 * v:.0f}%"
    if f == "d":
        return str(int(v))
    return format(v, f)


def markdown_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def per_scenario_table(rows_by_label):
    header = ["Scenario", "Seed", "Predictor", "Outcome", "Tries", "Car", "Wall",
              "Other", "Laps", "Overtakes", "Lap 1 [s]", "Mean lap [s]"]
    all_rows = [r for rows in rows_by_label.values() for r in rows]
    order = {lab: i for i, lab in enumerate(rows_by_label)}
    all_rows.sort(key=lambda r: (r["scenario_file"], r["scenario"], order[r["label"]]))
    body = [[
        str(r["scenario"]), str(r["seed"]), r["label"], str(r["final_outcome"]),
        str(r["tries"]), str(r["car_crashes"]), str(r["wall_crashes"]),
        str(r["other_failures"]), str(r["laps_total"]), str(r["overtakes_total"]),
        fmt(r["lap1_time"], ".2f"), fmt(r["mean_lap_time"], ".2f"),
    ] for r in all_rows]
    return markdown_table(header, body)


def latex_table(labels, summaries, rows):
    esc = lambda s: s.replace("_", r"\_").replace("%", r"\%").replace("–", "--")
    lines = [
        r"\begin{tabular}{l" + "r" * len(labels) + "}",
        r"\toprule",
        " & ".join(["Metric"] + [esc(l) for l in labels]) + r" \\",
        r"\midrule",
    ]
    for key, name, f in rows:
        cells = [esc(fmt(summaries[l].get(key), f)) for l in labels]
        lines.append(" & ".join([esc(name)] + cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def write_csv(path, dict_rows):
    if not dict_rows:
        return
    keys = [k for k in dict_rows[0] if not k.startswith("_")]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(dict_rows)


# -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Summarise scenario_results_*.json files.")
    ap.add_argument("runs", nargs="+", help="LABEL=GLOB or GLOB (label then comes from meta)")
    ap.add_argument("--out", default=None, help="output prefix (default ExperimentRecordings/summary_<time>)")
    ap.add_argument("--keep-first-lap", action="store_true",
                    help="include lap 1 in the lap-time average (default: report it separately)")
    ap.add_argument("--latex", action="store_true", help="also write a booktabs LaTeX table")
    ap.add_argument("--no-per-scenario", action="store_true", help="do not print the per-scenario table")
    args = ap.parse_args()

    runs = load_runs(args.runs)
    check_runs(runs)
    skip_first = not args.keep_first_lap

    rows_by_label = dict(
        (lab, [scenario_row(lab, k, rec, skip_first) for k, rec in run["records"].items()])
        for lab, run in runs.items()
    )
    common = common_completed_keys(rows_by_label)
    summaries = dict((lab, summarise(rows, common)) for lab, rows in rows_by_label.items())
    labels = list(summaries)
    all_reasons = sorted({k[5:] for s in summaries.values() for k in s if k.startswith("fail_")})
    srows = summary_rows(skip_first, all_reasons)

    md = ["## Summary", ""]
    md.append(markdown_table(["Metric"] + labels,
                             [[name] + [fmt(summaries[l].get(k), f) for l in labels] for k, name, f in srows]))
    md += ["", "Files:"] + [f"- {lab}: " + ", ".join(os.path.basename(p) for p in run["files"])
                            for lab, run in runs.items()]
    per_scen = per_scenario_table(rows_by_label)
    text_out = "\n".join(md)
    print(text_out)
    if not args.no_per_scenario:
        print("\n## Per scenario\n")
        print(per_scen)

    out = args.out or os.path.join("ExperimentRecordings", f"summary_{datetime.now():%Y-%m-%d_%H-%M-%S}")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    write_csv(out + "_per_scenario.csv", [r for rows in rows_by_label.values() for r in rows])
    summary_keys = list(dict.fromkeys(k for l in labels for k in summaries[l]))
    write_csv(out + "_summary.csv",
              [dict([("label", l)] + [(k, summaries[l].get(k, 0 if k.startswith("fail_") else NAN))
                                      for k in summary_keys]) for l in labels])
    with open(out + "_summary.md", "w") as f:
        f.write(text_out + "\n\n## Per scenario\n\n" + per_scen + "\n")
    if args.latex:
        with open(out + "_summary.tex", "w") as f:
            f.write(latex_table(labels, summaries, srows) + "\n")
    print(f"\nWrote {out}_summary.md / _summary.csv / _per_scenario.csv" + (" / _summary.tex" if args.latex else ""))


if __name__ == "__main__":
    main()
