"""Compare two benchmark runs on the same test examples, with paired bootstrap confidence intervals.

    python -m trialx.compare results/ft_fp16.json results/ft_gguf_q4.json
    python -m trialx.compare A.json B.json --resamples 2000 --seed 1 --out results/q4_vs_fp16.md

A difference between two rows of summary.csv can be real or can be noise from which ~300
trials happen to be in the test set. The paired bootstrap estimates that noise: resample the
test examples with replacement, rescore both runs on the *same* resample, and record the
difference (B minus A). Repeating that many times gives a 95% interval for the difference.
If the interval excludes 0, the gap is unlikely to come from test-set sampling alone.

Both runs are rescored from their saved raw outputs with the current scoring code, so the
numbers here can differ from a summary.csv row written before a scoring fix.
"""
import argparse
import json
import os
import random

from trialx.evaluate import percentile, positive_int
from trialx.scoring import LIST_FIELDS, aggregate, score_example

METRIC_NAMES = ["overall", "study_type_accuracy", "intervention_types_f1", "interventions_f1",
                "conditions_f1", "valid_json_rate"]


class CompareError(ValueError):
    """The two result files cannot be compared example by example."""


def load_run(path):
    with open(path, encoding="utf-8") as in_file:
        details = json.load(in_file)
    if not isinstance(details.get("outputs"), list) or not details["outputs"]:
        raise CompareError(f"{path}: no 'outputs' list; is this a results/<run-name>.json file?")
    run_name = details.get("metrics", {}).get("run_name") or os.path.splitext(os.path.basename(path))[0]
    data_sha256 = details.get("run", {}).get("data_sha256")
    outputs_by_id = {}
    for output in details["outputs"]:
        nct_id = output["nct_id"]
        if nct_id in outputs_by_id:
            raise CompareError(f"{path}: {nct_id} appears more than once")
        outputs_by_id[nct_id] = output
    return {"path": path, "name": run_name, "data_sha256": data_sha256, "outputs_by_id": outputs_by_id}


def pair_examples(run_a, run_b):
    """Line up the two runs by NCT ID. Returns a list of (nct_id, labels, output_a, output_b)."""
    if run_a["data_sha256"] and run_b["data_sha256"] and run_a["data_sha256"] != run_b["data_sha256"]:
        raise CompareError("the runs used different test files (data_sha256 differs)")
    ids_a = set(run_a["outputs_by_id"])
    ids_b = set(run_b["outputs_by_id"])
    if ids_a != ids_b:
        only_a = len(ids_a - ids_b)
        only_b = len(ids_b - ids_a)
        raise CompareError(f"the runs scored different examples ({only_a} only in {run_a['name']}, "
                           f"{only_b} only in {run_b['name']}); rerun both with the same --limit")
    pairs = []
    for nct_id in run_a["outputs_by_id"]:  # keep run A's order so the report is stable
        output_a = run_a["outputs_by_id"][nct_id]
        output_b = run_b["outputs_by_id"][nct_id]
        pairs.append((nct_id, output_a["labels"], output_a["output"], output_b["output"]))
    return pairs


def bootstrap_differences(scores_a, scores_b, resamples, seed):
    """For each resample of example indices, record metric(B) - metric(A) on that same resample."""
    random_generator = random.Random(seed)
    example_count = len(scores_a)
    differences = {metric_name: [] for metric_name in METRIC_NAMES}
    for _ in range(resamples):
        indices = [random_generator.randrange(example_count) for _ in range(example_count)]
        metrics_a = aggregate([scores_a[index] for index in indices])
        metrics_b = aggregate([scores_b[index] for index in indices])
        for metric_name in METRIC_NAMES:
            differences[metric_name].append(metrics_b[metric_name] - metrics_a[metric_name])
    return differences


def compare(run_a, run_b, resamples=1000, seed=0):
    pairs = pair_examples(run_a, run_b)
    scores_a = [score_example(output_a, labels) for _, labels, output_a, _ in pairs]
    scores_b = [score_example(output_b, labels) for _, labels, _, output_b in pairs]
    metrics_a = aggregate(scores_a)
    metrics_b = aggregate(scores_b)
    differences = bootstrap_differences(scores_a, scores_b, resamples, seed)

    metric_rows = []
    for metric_name in METRIC_NAMES:
        metric_rows.append({
            "metric": metric_name,
            "a": metrics_a[metric_name],
            "b": metrics_b[metric_name],
            "difference": metrics_b[metric_name] - metrics_a[metric_name],
            "low": percentile(differences[metric_name], 0.025),
            "high": percentile(differences[metric_name], 0.975),
        })

    # Per-example view: which trials got worse or better in B, by the per-example overall score.
    changed_examples = []
    for (nct_id, _, _, _), score_a, score_b in zip(pairs, scores_a, scores_b, strict=True):
        overall_a = aggregate([score_a])["overall"]
        overall_b = aggregate([score_b])["overall"]
        if overall_a == overall_b:
            continue
        worse_fields = []
        for field_name in LIST_FIELDS:
            if score_b["counts"][field_name]["tp"] < score_a["counts"][field_name]["tp"]:
                worse_fields.append(field_name)
        if score_a["study_type_correct"] and not score_b["study_type_correct"]:
            worse_fields.insert(0, "study_type")
        if score_a["parsed_ok"] and not score_b["parsed_ok"]:
            worse_fields.insert(0, "invalid JSON")
        changed_examples.append({"nct_id": nct_id, "a": overall_a, "b": overall_b, "worse_fields": worse_fields})
    changed_examples.sort(key=lambda example: example["b"] - example["a"])

    return {
        "name_a": run_a["name"],
        "name_b": run_b["name"],
        "examples": len(pairs),
        "resamples": resamples,
        "seed": seed,
        "metrics": metric_rows,
        "regressions": [example for example in changed_examples if example["b"] < example["a"]],
        "improvements": [example for example in changed_examples if example["b"] > example["a"]],
    }


def render_markdown(result, show=10):
    name_a = result["name_a"]
    name_b = result["name_b"]
    lines = [
        f"# {name_b} vs {name_a}",
        "",
        f"{result['examples']} paired test examples, {result['resamples']} bootstrap resamples "
        f"(seed {result['seed']}). Difference = {name_b} minus {name_a}.",
        "",
        f"| Metric | {name_a} | {name_b} | Difference | 95% interval | Interval excludes 0 |",
        "|---|---|---|---|---|---|",
    ]
    for row in result["metrics"]:
        excludes_zero = "yes" if row["low"] > 0 or row["high"] < 0 else "no"
        lines.append(f"| {row['metric']} | {row['a']:.3f} | {row['b']:.3f} | {row['difference']:+.3f} | "
                     f"[{row['low']:+.3f}, {row['high']:+.3f}] | {excludes_zero} |")
    lines.append("")
    lines.append(f"{len(result['regressions'])} examples scored lower in {name_b}, "
                 f"{len(result['improvements'])} scored higher.")
    if result["regressions"] and show:
        lines.append("")
        lines.append(f"Largest drops in {name_b} (per-example overall score):")
        lines.append("")
        for example in result["regressions"][:show]:
            fields = ", ".join(example["worse_fields"]) or "more false positives"
            lines.append(f"- {example['nct_id']}: {example['a']:.2f} -> {example['b']:.2f} ({fields})")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Paired bootstrap comparison of two benchmark runs.")
    parser.add_argument("run_a", help="baseline results/<run-name>.json")
    parser.add_argument("run_b", help="results/<run-name>.json to compare against the baseline")
    parser.add_argument("--resamples", type=positive_int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--show", type=int, default=10, help="how many regressed examples to list")
    parser.add_argument("--out", help="Markdown file to write (default: results/compare_<b>_vs_<a>.md)")
    args = parser.parse_args(argv)

    for path in (args.run_a, args.run_b):
        if not os.path.isfile(path):
            parser.error(f"{path} not found; run trialx.evaluate first")
    try:
        result = compare(load_run(args.run_a), load_run(args.run_b), args.resamples, args.seed)
    except CompareError as error:
        parser.error(str(error))

    report = render_markdown(result, args.show)
    out_path = args.out or os.path.join("results", f"compare_{result['name_b']}_vs_{result['name_a']}.md")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as out_file:
        out_file.write(report)
    print(report, end="")
    return result


if __name__ == "__main__":
    main()
