"""Plan, score and assemble the hg38 reference CB benchmark."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import csv
import fcntl
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import sqlite3
import statistics
import time

from benchmark_manifest import DATASETS, MANIFEST_FIELDS, write_tsv
from brain_magnet.inference import sha256_file

ROOT = Path("results/benchmark")
FASTA = Path("data/reference/hg38.fa")
CHECKPOINT = Path("checkpoint_NSC_212697.2D.pth")
SEED = 913
BACKGROUNDS = 100
SCORE_FIELDS = ("prediction", "cb_raw", "status", "error", "inference_seconds")
SOURCES = ("scripts/benchmark.py", "src/brain_magnet/inference.py", "src/brain_magnet/model.py",
           "src/brain_magnet/train_cnn.py")


def load_manifest(path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if len({row["record_id"] for row in rows}) != len(rows):
        raise ValueError(f"{path}: duplicate record_id")
    return rows, sha256_file(path)


def load_plan(root, stage):
    path = root / stage / "plan.json"
    plan = json.loads(path.read_text())
    snapshot = path.with_name("manifest.tsv")
    rows, digest = load_manifest(snapshot if snapshot.exists() else root / "manifest.tsv")
    if plan["manifest_sha256"] != digest:
        raise ValueError(f"{path}: manifest has changed")
    return plan, rows


def make_plan(args):
    rows, digest = load_manifest(args.root / "manifest.tsv")
    selected = [row for row in rows if row["status"] == "ready"]
    unique = {row["sequence_sha256"]: row["record_id"] for row in reversed(selected)}
    settings = dict(
        fasta=str(args.fasta), fasta_index_sha256=sha256_file(str(args.fasta) + ".fai"),
        checkpoint=str(args.checkpoint), checkpoint_sha256=sha256_file(args.checkpoint),
        backgrounds=BACKGROUNDS, seed=SEED,
        source_sha256={path: sha256_file(path) for path in SOURCES},
    )
    reused = []
    if args.stage == "pilot":
        strata = defaultdict(list)
        for row in selected:
            if not row["variant_qc"]:
                strata[row["dataset"], row["label"]].append(row)
        labels = {(row["dataset"], row["label"]) for row in rows}
        rng = random.Random(SEED)
        sampled = [row["record_id"] for label in sorted(labels)
                   for row in rng.sample(strata[label], args.pilot_per_label)]
        chunks = [sampled, list(reversed(sampled))]
    else:
        pilot_plan, _ = load_plan(args.root, "pilot")
        if pilot_plan["settings"] != settings:
            raise ValueError("Full-run settings differ from the pilot")
        pilot_scores, _ = validate_pilot(args.root)
        reused = sorted(pilot_scores.keys() & unique.keys())
        remaining = [record for key, record in unique.items() if key not in pilot_scores]
        chunks = [remaining[i:i + args.chunk_size] for i in range(0, len(remaining), args.chunk_size)]
    plan = dict(settings=settings, manifest_sha256=digest, stage=args.stage,
                chunks=chunks, reused_pilot_keys=reused, unique_ready_windows=len(unique))
    directory = args.root / args.stage
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "plan.json"
    output = json.dumps(plan, indent=2, sort_keys=True) + "\n"
    if path.exists() and path.read_text() != output:
        raise ValueError(f"{path} already identifies a different run. Choose a fresh results directory.")
    snapshot = directory / "manifest.tsv"
    if not snapshot.exists():
        shutil.copyfile(args.root / "manifest.tsv", snapshot)
    elif sha256_file(snapshot) != digest:
        raise ValueError(f"{snapshot} does not match the manifest used for this run")
    path.write_text(output)
    print(f"{path}: {len(chunks)} tasks, {len(unique)} unique ready windows, {len(reused)} pilot windows reused")


def score_db(path, fingerprint):
    db = sqlite3.connect(path)
    try:
        db.execute("CREATE TABLE IF NOT EXISTS metadata (fingerprint TEXT PRIMARY KEY)")
        db.execute("CREATE TABLE IF NOT EXISTS scores (sequence_sha256 TEXT PRIMARY KEY, prediction REAL, "
                   "cb_raw REAL, status TEXT, error TEXT, inference_seconds REAL)")
        actual = db.execute("SELECT fingerprint FROM metadata").fetchone()
        if actual is None:
            db.execute("INSERT INTO metadata VALUES (?)", (fingerprint,))
            db.commit()
        elif actual[0] != fingerprint:
            raise ValueError(f"{path}: belongs to a different plan or chunk")
    except Exception:
        db.close()
        raise
    return db


def chunk_fingerprint(root, stage, task):
    return f"{sha256_file(root / stage / 'plan.json')}:{task}"


def result_path(root, stage, task):
    return root / stage / f"chunk_{task:04}.sqlite"


def worker(args):
    import torch
    from pyfaidx import Fasta
    from brain_magnet.inference import centered_variant_region, load_model, score_sequence, seed_inference

    plan, rows = load_plan(args.root, args.stage)
    settings = plan["settings"]
    if not 0 <= args.task < len(plan["chunks"]):
        raise ValueError(f"Unknown task {args.task}")
    for path, digest in settings["source_sha256"].items():
        if sha256_file(path) != digest:
            raise ValueError(f"{path} has changed since planning")
    by_id = {row["record_id"]: row for row in rows}
    chunk = {by_id[record]["sequence_sha256"]: by_id[record] for record in plan["chunks"][args.task]}
    path = result_path(args.root, args.stage, args.task)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with closing(score_db(path, chunk_fingerprint(args.root, args.stage, args.task))) as db:
            completed = {key for key, status in db.execute("SELECT sequence_sha256, status FROM scores")
                         if status == "scored" or not args.retry_errors}
            remaining = [(key, row) for key, row in chunk.items() if key not in completed]
            print(f"Task {args.task}: {len(completed & chunk.keys())} saved, {len(remaining)} to score")
            if not remaining:
                return
            if (sha256_file(settings["checkpoint"]) != settings["checkpoint_sha256"]
                    or sha256_file(settings["fasta"] + ".fai") != settings["fasta_index_sha256"]):
                raise ValueError("Checkpoint or FASTA index has changed since planning")
            t0 = time.perf_counter()
            model = load_model(settings["checkpoint"], "cuda")
            print(f"Model loaded on {torch.cuda.get_device_name()} in {time.perf_counter() - t0:.3f}s")
            # This SHAP fork removes its temporary hooks only on successful attribution.
            original_hooks = [
                (module, set(module._forward_hooks), set(module._backward_hooks))
                for module in model.modules()
            ]
            genome = Fasta(settings["fasta"], as_raw=True, sequence_always_upper=True, rebuild=False)
            try:
                for index, (key, row) in enumerate(remaining, 1):
                    start = time.perf_counter()
                    try:
                        region = centered_variant_region(genome, row["chrom"], int(row["pos"]), row["ref"])
                        if (region.start, region.end, region.pos - 1 - region.start) != tuple(
                            int(row[field]) for field in ("region_start", "region_end", "target_offset")
                        ) or hashlib.sha256(region.sequence.encode("ascii")).hexdigest() != key:
                            raise ValueError("Current hg38 window does not match the manifest")
                        seed_inference(settings["seed"])
                        prediction, scores = score_sequence(
                            model, region.sequence, "cuda", backgrounds=settings["backgrounds"], seed=settings["seed"]
                        )
                        cb = float(scores[int(row["target_offset"])])
                        if not math.isfinite(prediction) or not math.isfinite(cb):
                            raise ValueError("Non-finite prediction or CB score")
                        status, error = "scored", ""
                    except Exception as exc:
                        for module, forward, backward in original_hooks:
                            for hooks, original in ((module._forward_hooks, forward),
                                                    (module._backward_hooks, backward)):
                                for handle in hooks.keys() - original:
                                    del hooks[handle]
                            for attr in ("x", "y"):
                                if attr in module._parameters:
                                    delattr(module, attr)
                        prediction, cb, status = None, None, "failed"
                        error = f"{type(exc).__name__}: {exc}"
                        print(f'{row["record_id"]} {row["chrom"]}:{row["pos"]}: {error}')
                    db.execute("INSERT OR REPLACE INTO scores VALUES (?, ?, ?, ?, ?, ?)",
                               (key, prediction, cb, status, error, time.perf_counter() - start))
                    db.commit()
                    if index % 25 == 0 or index == len(remaining):
                        print(f"Task {args.task}: wrote {index}/{len(remaining)} pending windows")
            finally:
                genome.close()


def read_chunk(root, plan, task, by_id):
    stage = plan["stage"]
    path = result_path(root, stage, task)
    results = {}
    if path.exists():
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            fingerprint = db.execute("SELECT fingerprint FROM metadata").fetchone()
            if fingerprint != (chunk_fingerprint(root, stage, task),):
                raise ValueError(f"{path}: belongs to a different plan or chunk")
            for key, *result in db.execute("SELECT * FROM scores"):
                results[key] = dict(zip(SCORE_FIELDS, result))
    expected = {by_id[row]["sequence_sha256"] for row in plan["chunks"][task]}
    if results.keys() - expected:
        raise ValueError(f"{path}: unexpected windows")
    return results, len(expected - results.keys())


def validate_pilot(root):
    plan, rows = load_plan(root, "pilot")
    by_id = {row["record_id"]: row for row in rows}
    left, missing_a = read_chunk(root, plan, 0, by_id)
    right, missing_b = read_chunk(root, plan, 1, by_id)
    if missing_a or missing_b or left.keys() != right.keys():
        raise ValueError(f"Pilot incomplete: {missing_a}, {missing_b} missing windows")
    if any(score["status"] != "scored" for score in [*left.values(), *right.values()]):
        failures = [score["error"] for score in [*left.values(), *right.values()] if score["error"]]
        raise ValueError(f"Pilot has failed windows: {Counter(failures)}")
    fields = ("prediction", "cb_raw")
    for key in left:
        for field in fields:
            if not math.isclose(left[key][field], right[key][field], rel_tol=1e-6, abs_tol=1e-8):
                raise ValueError(f"Pilot score differed between task assignments: {key} {field}")
    elapsed = [score["inference_seconds"] for score in [*left.values(), *right.values()]]
    sorted_elapsed = sorted(elapsed)
    report = dict(
        pilot_windows=len(left), repeat_windows=len(right),
        exactly_matching_windows=sum(all(left[key][f] == right[key][f] for f in fields) for key in left),
        mean_inference_seconds=statistics.mean(elapsed),
        p95_inference_seconds=sorted_elapsed[math.ceil(0.95 * len(elapsed)) - 1],
        eligible_full_windows=plan["unique_ready_windows"],
        estimated_full_gpu_hours=statistics.mean(elapsed) * plan["unique_ready_windows"] / 3600,
    )
    target = root / "pilot"
    (target / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    score_rows = [dict(by_id[record], **left[by_id[record]["sequence_sha256"]]) for record in plan["chunks"][0]]
    write_tsv(target / "scores.tsv", FINAL_FIELDS, score_rows)
    return left, report


FINAL_FIELDS = MANIFEST_FIELDS + tuple(field for field in SCORE_FIELDS if field not in MANIFEST_FIELDS)


def gather(args):
    plan, rows = load_plan(args.root, "full")
    by_id = {row["record_id"]: row for row in rows}
    results, missing = {}, {}
    if plan["reused_pilot_keys"]:
        pilot, _ = validate_pilot(args.root)
        results.update({key: pilot[key] for key in plan["reused_pilot_keys"]})
    for task in range(len(plan["chunks"])):
        chunk, count = read_chunk(args.root, plan, task, by_id)
        if count:
            missing[task] = count
        if chunk.keys() & results.keys():
            raise ValueError(f"Repeated score keys in task {task}")
        results.update(chunk)
    if missing:
        raise ValueError(f"Missing scores by task: {missing}")
    eligible = {row["sequence_sha256"] for row in rows if row["status"] == "ready"}
    if results.keys() != eligible:
        raise ValueError("The completed chunk keys do not match the reference windows in the manifest")

    outputs, failures = defaultdict(list), []
    for row in rows:
        if row["status"] == "ready":
            row.update(results[row["sequence_sha256"]])
        else:
            row["status"] = "failed"
        if row["status"] != "scored":
            failures.append(row)
        outputs[row["dataset"]].append(row)

    summary = []
    for dataset in DATASETS:
        selected = outputs[dataset]
        write_tsv(args.root / f"{dataset}_bm_complete.tsv", FINAL_FIELDS, selected)
        for label in ["all", *sorted({row["label"] for row in selected})]:
            group = [row for row in selected if label == "all" or row["label"] == label]
            counts = Counter(row["status"] for row in group)
            summary.append(dict(dataset=dataset, label=label, requested=len(group), scored=counts["scored"],
                                failed=counts["failed"], missing_alt=sum("missing_alt" in row["variant_qc"].split(",")
                                                                        for row in group)))
    write_tsv(args.root / "failed_variants.tsv", FINAL_FIELDS, failures)
    write_tsv(args.root / "summary.tsv", ("dataset", "label", "requested", "scored", "failed", "missing_alt"), summary)
    for row in summary:
        if row["label"] == "all":
            print(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("stage", choices=("pilot", "full"))
    plan.add_argument("--chunk-size", type=int, default=200)
    plan.add_argument("--pilot-per-label", type=int, default=4)
    plan.add_argument("--fasta", type=Path, default=FASTA)
    plan.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    run = commands.add_parser("worker")
    run.add_argument("stage", choices=("pilot", "full"))
    run.add_argument("--task", type=int, required=True)
    run.add_argument("--retry-errors", action="store_true")
    commands.add_parser("verify-pilot")
    commands.add_parser("gather")
    args = parser.parse_args()
    if args.command == "plan":
        make_plan(args)
    elif args.command == "worker":
        worker(args)
    elif args.command == "verify-pilot":
        print(json.dumps(validate_pilot(args.root)[1], indent=2))
    else:
        gather(args)


if __name__ == "__main__":
    main()
