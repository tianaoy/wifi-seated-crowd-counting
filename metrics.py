"""Count errors, recording bootstrap and paired tests from portable arrays."""

import csv
import json
from functools import lru_cache
from pathlib import Path
from itertools import product

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results"
DRAWS = 20_000
SEEDS = [42, 123, 456, 789, 1024]


@lru_cache(None)
def conditions():
    return json.loads((DATA / "conditions.json").read_text(encoding="utf8"))


@lru_cache(None)
def contrast_weights():
    return json.loads((DATA / "weights.json").read_text(encoding="utf8"))


def require_replay_inputs(parser):
    """Check the entry files before creating output directories."""
    for path in (DATA / "conditions.json", DATA / "weights.json", ROOT / "splits/windows.csv"):
        if not path.is_file():
            parser.error(
                f"Missing {path.relative_to(ROOT)}. Replay requires the separate results/ "
                "and splits/ inputs described in docs/experiments.md."
            )


def rows(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, records):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


@lru_cache(None)
def window_index():
    return {row["window"]: row for row in rows(ROOT / "splits/windows.csv")}


def check_probability(p):
    if not np.isfinite(p).all() or np.any(p < 0) or not np.allclose(p.sum(-1), 1, atol=1e-6):
        raise ValueError("Invalid class probabilities")


@lru_cache(None)
def predictions(condition):
    windows = window_index()
    with np.load(DATA / conditions()[condition], allow_pickle=False) as data:
        p = data["probability"]
        check_probability(p)
        keys = data["window"]
        order = data["bootstrap_order"]
        if p.shape[:2] != (5, len(keys)) or data["seeds"].tolist() != SEEDS:
            raise ValueError(f"Seed or window mismatch for {condition}")
        if len(set(keys)) != len(keys):
            raise ValueError(f"Duplicate window in {condition}")
        truth = np.array([int(windows[key]["count"]) for key in keys])
        recording = np.array([windows[key]["recording"] for key in keys])
        unique = np.unique(order)
        if not np.array_equal(unique, np.arange(len(unique))) or len(unique) != len(set(recording)):
            raise ValueError(f"Invalid bootstrap order in {condition}")
        for rank in unique:
            if len(set(recording[order == rank])) != 1:
                raise ValueError(f"Unpaired recordings in {condition}")
        return truth, p.mean(0).argmax(1) + 1, p.argmax(2) + 1, order


@lru_cache(None)
def errors(condition, low=1, high=33, member=False):
    truth, ensemble, members, order = predictions(condition)
    mask = (truth >= low) & (truth <= high)
    error = np.abs(ensemble - truth)
    if member:
        error = np.abs(members - truth).mean(0)
    ranks = np.unique(order[mask])
    sizes = np.bincount(order)[ranks]
    sums = np.bincount(order, weights=error)[ranks]
    labels = np.array([truth[order == rank][0] for rank in ranks])
    return labels, sums, sizes


def indices(rng, size):
    return rng.integers(size, size=(DRAWS, size))


@lru_cache(None)
def estimate(condition, seed=20260825, low=1, high=33, macro=False):
    _, sums, sizes = errors(condition, low, high)
    ix = indices(np.random.default_rng(seed), len(sizes))
    if macro:
        means = sums / sizes
        return means.mean(), means[ix].mean(1)
    return sums.sum() / sizes.sum(), sums[ix].sum(1) / sizes[ix].sum(1)


def contrast(terms, **scope):
    """Sum in stored order. Changing cancellation near zero affects tail counts."""
    results = []
    for name, weight in terms:
        labels, _, sizes = errors(name, scope.get("low", 1), scope.get("high", 33))
        if results and (not np.array_equal(labels, reference) or not np.array_equal(sizes, counts)):
            raise ValueError(f"Unpaired units for {name}")
        reference, counts = labels, sizes
        point, draws = estimate(name, **scope)
        results.append((weight * point, weight * draws))
    return sum(x for x, _ in results), sum(x for _, x in results)


def pair(first, second, **scope):
    return contrast([(first, 1), (second, -1)], **scope)


def summary(point, draws):
    lower, upper = np.quantile(draws, [0.025, 0.975])
    return dict(estimate=point, lower=lower, upper=upper)


def primary(reorder=False):
    tests = []
    for env, effect in product("AB", ("representation", "initialization", "count_labels")):
        weights = contrast_weights()[f"{env}_{effect}"]
        if reorder and len(weights) == 8:
            weights = [weights[i] for i in (0, 4, 1, 5, 2, 6, 3, 7)]
        point, draws = contrast(weights)
        tail = min((draws >= 0).sum(), (draws <= 0).sum())
        raw = min(1.0, 2 * (1 + tail) / (DRAWS + 1))
        tests.append(dict(environment=env, comparison=effect, **summary(point, draws), raw_p=raw))
    running = 0.0
    for remaining, test in zip(range(len(tests), 0, -1), sorted(tests, key=lambda x: x["raw_p"])):
        running = max(running, remaining * test["raw_p"])
        test["holm_p"] = min(running, 1.0)
    return tests


def difference(first, second, ix, low=1, macro=False, member=False):
    labels, sums, sizes = errors(first, low, member=member)
    other_labels, other_sums, other_sizes = errors(second, low, member=member)
    if not np.array_equal(labels, other_labels) or not np.array_equal(sizes, other_sizes):
        raise ValueError(f"Pairing differs for {first} and {second}")
    delta = sums / sizes - other_sums / other_sizes
    weights = np.ones_like(sizes) if macro else sizes
    return summary(
        np.average(delta, weights=weights), ((delta * weights)[ix]).sum(1) / weights[ix].sum(1)
    )


def paired_counts(arch, first, second):
    """Each count is one paired observation across the two validation folds."""
    fold_values = []
    for fold in ("fold1", "fold2"):
        by_condition = []
        for treatment in (first, second):
            labels, sums, sizes = errors(f"{fold}_{arch}_{treatment}")
            if sorted(labels) != [i for i in range(1, 17) if i != 8]:
                raise ValueError(f"Invalid validation counts for {fold}")
            by_condition.append((sums / sizes)[labels.argsort()])
        fold_values.append(by_condition[0] - by_condition[1])
    return np.mean(fold_values, axis=0)


def initialization():
    """Keep the original generator stream even for unreported contrasts."""
    rng = np.random.default_rng(20261015)
    intervals = []
    subset = {}
    for domain, arch in product(("A", "B", "fold1", "fold2"), "GT"):
        labels = errors(f"{domain}_{arch}_R_full")[0]
        masks = [labels > 0, labels > 1, (labels >= 2) & (labels <= 16)]
        if domain == "A":
            masks.append(labels >= 17)
        for scope, mask in enumerate(masks):
            ix = indices(rng, int(mask.sum()))
            if domain in "AB" and scope == 0:
                for init in "RDFJ":
                    name = f"{domain}_{arch}_{init}"
                    intervals.append(difference(name + "_full", name + "_none", ix))
            if domain == "A" and scope == 1:
                for macro in (False, True):
                    subset[arch, macro] = difference(
                        f"A_{arch}_R_full", f"A_{arch}_R_none", ix, low=2, macro=macro
                    )
    folds = []
    # Two contrasts per initialization, four feature vs. label contrasts, three interactions.
    for arch, size_index, method, slot in product("GT", range(3), range(7), range(15)):
        ix = indices(rng, (15, 14, 14)[size_index])
        if size_index != 0 or method != 1 or slot not in (0, 2, 4, 6, 8):
            continue
        if slot == 8:
            first, second = "F_full", "D_full"
        else:
            init = "RDFJ"[slot // 2]
            first, second = init + "_full", init + "_none"
        delta = paired_counts(arch, first, second)
        folds.append(
            dict(
                encoder=arch,
                comparison=first + " - " + second,
                **summary(delta.mean(), delta[ix].mean(1)),
            )
        )
    return intervals, subset, folds


def initialization_weighting():
    """Compare joint and scratch MAE with the same recording draws under both weightings."""
    seed = 20260825
    results = []
    for env, room, maximum in [("A", "hall", 33), ("B", "conference room", 16)]:
        terms = contrast_weights()[f"{env}_initialization"]
        for minimum in (1, 2):
            for aggregation, macro in (("equal recordings", True), ("equal windows", False)):
                point, draws = contrast(terms, low=minimum, high=maximum, macro=macro, seed=seed)
                # These flags describe the manuscript and do not select the data or estimator.
                reported = (minimum == 1 and macro) or (minimum == 2 and not macro)
                results.append(
                    dict(
                        room=room,
                        counts=f"{minimum} to {maximum}",
                        aggregation=aggregation,
                        estimate_in_V_D1=reported,
                        interval_in_V_D1=reported and env == "A",
                        **summary(point, draws),
                        bootstrap_unit="recording",
                        seed=seed,
                        draws=DRAWS,
                    )
                )
    return results


def all_intervals(tests, weighting):
    """Order follows the paper. Repeated citations use the same estimate."""
    values = []

    def add(section, result):
        values.append(
            dict(
                location=section,
                estimate=result["estimate"],
                lower=result["lower"],
                upper=result["upper"],
            )
        )

    systems = [
        [
            env + "_" + key
            for key in ("cnn", "separate_transformer_teacher", "separate_bigru_teacher")
        ]
        for env in "AB"
    ]
    for group in systems:
        for name in group:
            add("Table IV", summary(*estimate(name)))
    for cnn, transformer, bigru in systems:
        for first, second in [(cnn, transformer), (cnn, bigru), (transformer, bigru)]:
            add("V-B1", summary(*pair(first, second, seed=20260820)))
    for test in tests[::3]:
        add("V-C1", test)
    rep = contrast_weights()["A_representation"]
    interaction = contrast_weights()["A_interaction"]
    for terms, scope in [
        (rep, dict(macro=True)),
        (rep, dict(low=2)),
        (rep, dict(low=2, macro=True)),
        (rep, dict(low=2, high=31)),
        (interaction, {}),
        (interaction, dict(low=2)),
    ]:
        add("V-C2", summary(*contrast(terms, **scope)))
    for env, arch, init in product("AB", ("transformer", "bigru"), ("scratch", "teacher")):
        add("Table V", summary(*contrast(contrast_weights()[f"{env}_{arch}_{init}"])))
    for test in tests:
        add("Table VI", test)
    main, subset, folds = initialization()
    for row in (main[0], main[4]):
        add("V-C3", dict(estimate=-row["estimate"], lower=-row["upper"], upper=-row["lower"]))
    for macro, arch in product((False, True), "GT"):
        add("V-C3", subset[arch, macro])
    for row in weighting:
        if row["interval_in_V_D1"]:
            add("V-D1", row)
    for row in main:
        add("Table XI", row)
    add("V-E1", main[10])
    for row in folds[4::5]:
        add("V-E2", row)
    for arch, env in product(("transformer", "bigru"), "AB"):
        add("Table XIV", summary(*contrast(contrast_weights()[env + "_" + arch])))
    for env in "AB":
        for term in ("sampler", "ordinal", "masking"):
            add("Table XV", summary(*contrast(contrast_weights()[env + "_" + term])))
        if env == "A":
            add("Table XV", summary(*contrast(contrast_weights()["A_ordinal_mask"])))
    for low in (1, 2):
        add(
            "V-F1",
            summary(*pair("A_separate_identity_mlp_teacher", "A_separate_bigru_teacher", low=low)),
        )
    for env in "AB":
        add("V-F1", summary(*contrast(contrast_weights()[env + "_matched"])))
    generator = np.random.default_rng(20261016)
    indices(generator, 33)
    ix = indices(generator, 32)
    for i in (1, 2):
        add(
            "V-F1",
            difference(
                f"A_matched_permutation_{i}",
                "A_matched_original",
                ix,
                low=2,
                macro=True,
                member=True,
            ),
        )
    add("V-F3", summary(*contrast(contrast_weights()["A_ordinal_mask"])))
    add(
        "V-F4", summary(*pair("B_full_paired_fixed_bigru_scratch", "B_factor_p0_c0", seed=20260909))
    )
    return values, folds
