"""Recalculate quantitative tables and descriptive intervals on CPU."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
import numpy as np

from metrics import (
    DATA,
    ROOT,
    conditions,
    require_replay_inputs,
    all_intervals,
    check_probability,
    errors,
    initialization_weighting,
    predictions,
    primary,
    rows,
    write,
)

MODELS = list(product("AB", ("cnn", "bigru", "transformer")))
RULES = ("latest", "mean", "max", "top2")


def performance(name, low=1):
    truth, pred, members, _ = predictions(name)
    mask = truth >= low
    error = np.abs(truth - pred)[mask]
    single = np.abs(members - truth)[:, mask]
    _, sums, size = errors(name, low)
    _, member_sums, _ = errors(name, low, member=True)
    return dict(
        condition=name,
        minimum_count=low,
        windows=len(error),
        mae=error.mean(),
        exact=100 * (error == 0).mean(),
        within_one=100 * (error <= 1).mean(),
        within_two=100 * (error <= 2).mean(),
        macro=(sums / size).mean(),
        member_mae=single.mean(),
        member_macro=(member_sums / size).mean(),
    )


def signal_statistics():
    groups = defaultdict(list)
    recordings = {row["recording"]: row for row in rows(ROOT / "splits/recordings.csv")}
    for row in rows(DATA / "signals.csv"):
        data = recordings[row["recording"]]
        split = "train" if data["purpose"] == "fit" else "test"
        groups[row["metric"], data["environment"], split, data["count"]].append(float(row["value"]))
    same_count = defaultdict(list)
    for (metric, environment, split, _), values in groups.items():
        same_count[metric, environment, split].append(np.mean(values))
    return [
        dict(
            metric=metric,
            environment=env,
            split=split,
            counts=len(values),
            value=np.mean(values) * (1 if metric == "mean_shape_rms_db" else 100),
        )
        for (metric, env, split), values in same_count.items()
    ]


def teacher_controls():
    with np.load(DATA / "teacher.npz") as f:
        rec = f["recording"]
        if len(set(rec)) != 32:
            raise ValueError("Expected hall counts 2 through 33")
        scores = defaultdict(list)
        for name, error in zip(f["condition"], f["errors"], strict=True):
            parts = name.split("_")
            if parts[0] == "control":
                key = ("_".join(parts[1:-2]), parts[-2])
            else:
                key = ("_".join(parts[1:3]), parts[-1])
            scores[key].append(np.mean([error[rec == r].mean() for r in np.unique(rec)]))
    return [
        dict(condition=key, student=student, models=len(values), macro=np.mean(values))
        for (key, student), values in scores.items()
    ]


def decision_grid():
    grid = sorted(rows(DATA / "decisions.csv"), key=lambda r: int(r["position"]))
    if [int(r["position"]) for r in grid] != list(range(386)):
        raise ValueError("Missing or repeated grid position")
    lookup = {(r["recording"], r["segment"], float(r["end"])): i for i, r in enumerate(grid)}
    if len(lookup) != len(grid):
        raise ValueError("Duplicate endpoint")
    histories = []
    for (recording, segment, end), i in lookup.items():
        complete = all((recording, segment, end - j) in lookup for j in range(0, 57, 4))
        if complete and int(grid[i]["offset"]) + 300 >= 640:
            histories.append([lookup[recording, segment, end - j] for j in range(56, -1, -8)])
    if len(histories) != 260:
        raise ValueError("Unexpected common endpoint count")
    return grid, np.array(histories)


def occupancy():
    grid, history = decision_grid()
    current = [grid[i] for i in history[:, -1]]
    room = np.array([int(r["room"]) for r in current])
    truth = np.array([int(r["count"]) for r in current])
    results, points = [], []
    for env, model in MODELS:
        members = []
        for seed in range(42, 47):
            with np.load(DATA / f"occupancy/{env}_{model}_{seed}.npz") as data:
                p = data["probability"].astype(float)
                if p.shape != (386, 3):
                    raise ValueError("Invalid decision probabilities")
                check_probability(p)
                members.append(p)
        score = 1 - np.mean(members, axis=0)[:, 0]
        for duration in (32, 64):
            x = score[history[:, -(duration // 8) :]]
            pooled = (x[:, -1], x.mean(1), x.max(1), np.sort(x)[:, -2:].mean(1))
            for rule, values in zip(RULES, pooled):
                positive = values >= 0.5
                rates = np.array(
                    [
                        [positive[(room == r) & (truth == n)].mean() for n in range(3)]
                        for r in (1, 2, 3)
                    ]
                )
                ba = 0.5 * (1 - rates[:, 0]) + 0.25 * (rates[:, 1] + rates[:, 2])
                meta = dict(environment=env, model=model, history=duration, rule=rule)
                results.append(
                    dict(
                        **meta,
                        macro_ba=100 * ba.mean(),
                        detected=int(positive[(room == 2) & (truth == 1)].sum()),
                        false_alarms=int(positive[(room == 2) & (truth == 0)].sum()),
                        room1=100 * ba[0],
                        room2=100 * ba[1],
                        room3=100 * ba[2],
                    )
                )
                for row, value in zip(current, values):
                    points.append(
                        dict(
                            **meta,
                            position=row["position"],
                            room=row["room"],
                            count=row["count"],
                            end=row["end"],
                            score=value,
                        )
                    )
    return results, points


def table_values(tests, stats, teacher, signals, detection):
    """Numeric cells in reading order. Interval endpoints are in intervals.csv."""
    values = []

    def emit(table, label, cells):
        for col, number in enumerate(cells, 1):
            values.append(dict(table=table, row=label, column=col, value=number))

    def fields(name, *keys):
        return [stats[name][key] for key in keys]

    for env, model in product(
        "AB", ("cnn", "separate_transformer_teacher", "separate_bigru_teacher")
    ):
        name = env + "_" + model
        emit("IV", name, fields(name, "mae", "exact", "within_one", "within_two", "macro"))
    for env, arch, init in product("AB", ("transformer", "bigru"), ("scratch", "teacher")):
        raw, separate = [
            stats[f"{env}_{rep}_{arch}_{init}"]["mae"] for rep in ("raw_mean", "separate")
        ]
        emit("V", f"{env}_{arch}_{init}", [raw, separate, separate - raw])
    for test in tests:
        emit(
            "VI", test["environment"] + "_" + test["comparison"], [test["estimate"], test["holm_p"]]
        )
    for comp in ("full", "mean_only", "temporal_only", "none"):
        cells = []
        for model in ("bigru", "transformer"):
            key = f"A_component_{model}_scratch_{comp}"
            cells.extend([stats[key]["mae"], performance(key, 2)["mae"]])
        emit("VII", comp, cells)
    for field in (
        "mean_shape_rms_db",
        "complex_scalar_residual",
        "second_mode_fraction",
        "removed_temporal_fraction",
    ):
        cells = [
            next(
                r["value"]
                for r in signals
                if (r["metric"], r["split"], r["environment"]) == (field, s, e)
            )
            for s, e in product(("test", "train"), "AB")
        ]
        emit("VIII", field, cells)
    for init in "RDFLJB":
        cells = []
        for env, arch in product("AB", "GT"):
            model = {"G": "bigru", "T": "transformer"}[arch]
            if init == "L" and arch == "T":
                continue
            if init == "L":
                name = f"{env}_separate_bigru_logit_only"
            elif init == "B":
                name = f"{env}_{model}_teacher_balanced_weight"
            else:
                name = f"{env}_{arch}_{init}_full"
            cells.append(stats[name]["mae"])
        emit("IX", init, cells)
    for control in ("conv_only", "bn_only", "stems_transferred"):
        prefix = "A_" if control == "stems_transferred" else "A_conv_bn_"
        emit(
            "IX",
            control,
            [stats[f"{prefix}{model}_{control}"]["mae"] for model in ("bigru", "transformer")],
        )
    for condition in ("R100", "R120", "D20_100", "I_F", "G_F", "T_F", "I_J", "G_J", "T_J"):
        emit(
            "X",
            condition,
            [
                next(
                    r["macro"] for r in teacher if r["condition"] == condition and r["student"] == a
                )
                for a in "GT"
            ],
        )
    for env, arch, init in product("AB", "GT", "RDFJ"):
        key = f"{env}_{arch}_{init}"
        cells = [
            stats[key + "_" + comp][metric]
            for metric, comp in product(("member_mae", "mae"), ("none", "full"))
        ]
        emit("XI", key, cells + [cells[3] - cells[2]])
    for arch, init in product("GT", "RDFJ"):
        key = f"{arch}_{init}"
        cells = [
            np.mean([stats[f"fold{f}_{key}_{comp}"][metric] for f in (1, 2)])
            for comp, metric in product(
                ("none", "mean_only", "temporal_only", "full"), ("member_macro", "macro")
            )
        ]
        emit("XII", key, cells)
    for model in (
        "identity_mlp",
        "local_cnn",
        "tcn",
        "transformer",
        "matched_bigru",
        "matched_gru",
        "bigru",
    ):
        emit(
            "XIII",
            model,
            [
                v
                for env in "AB"
                for v in fields(f"{env}_separate_{model}_teacher", "mae", "exact", "within_two")
            ],
        )
    for model, suffix in product(("transformer", "bigru"), ("", "_square")):
        emit(
            "XIV",
            model + suffix,
            [
                v
                for env in "AB"
                for v in fields(f"{env}_separate_{model}_teacher{suffix}", "mae", "exact")
            ],
        )
    for code in range(8):
        model = f"recipe_{code:03b}" if code != 7 else "separate_bigru_teacher"
        emit(
            "XV",
            f"{code:03b}",
            [v for env in "AB" for v in fields(f"{env}_{model}", "mae", "exact", "within_two")],
        )
    for setting in ("p1_c1", "p1_c0", "p0_c1", "p0_c0"):
        emit("XVI", setting, fields("B_factor_" + setting, "member_mae", "mae"))
    for row in detection:
        key = "_".join(str(row[k]) for k in ("environment", "model", "history", "rule"))
        emit("XVII", key, [row["macro_ba"], row["detected"], row["false_alarms"]])
    return values


def epoch_selection():
    from statistics import median_low

    runs = rows(DATA / "development.csv")
    result = []
    for family in ("teacher", "downstream"):
        group = [r for r in runs if r["family"] == family]
        if len(group) != 10 or len({(r["seed"], r["fold"]) for r in group}) != 10:
            raise ValueError("Expected two folds and five seeds per family")
        result.append(dict(family=family, epochs=median_low(int(r["best_epoch"]) for r in group)))
    return result


def first_evaluation():
    # This evaluation uses its own 2 s grid, before the retrospective study.
    result = []
    data = rows(DATA / "first_evaluation.csv")
    for model in ("earlier", "TCN"):
        group = [r for r in data if r["model"] == model]
        correct = {
            (int(r["room"]), int(r["occupants"])): int(r["correct"]) / int(r["decisions"])
            for r in group
        }
        scores = [
            0.5 * correct[room, 0] + 0.25 * correct[room, 1] + 0.25 * correct[room, 2]
            for room in (1, 2, 3)
        ]
        result.append(
            dict(
                model=model,
                decisions=sum(int(r["decisions"]) for r in group),
                macro_ba=100 * np.mean(scores),
                room2_one_recall=100 * correct[2, 1],
            )
        )
    return result


def run(output):
    output.mkdir(exist_ok=True, parents=True)
    stats = {key: performance(key) for key in conditions()}
    tests = primary()
    weighting = initialization_weighting()
    intervals, folds = all_intervals(tests, weighting)
    teacher, signals = teacher_controls(), signal_statistics()
    detection, points = occupancy()
    cells = table_values(tests, stats, teacher, signals, detection)
    for name, records in dict(
        epochs=epoch_selection(),
        first_evaluation=first_evaluation(),
        counting=list(stats.values()),
        holm=tests,
        intervals=intervals,
        v_d1_weighting_comparison=weighting,
        paired_folds=folds,
        teacher=teacher,
        signals=signals,
        occupancy=detection,
        scores=points,
        tables=cells,
    ).items():
        write(output / f"{name}.csv", records)
    print(
        f"Computed {len(cells)} numeric cells, {len(intervals)} interval occurrences and {len(detection)} occupancy settings."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output"))
    args = parser.parse_args()
    require_replay_inputs(parser)
    run(args.output)
