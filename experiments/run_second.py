"""Validate and compare the GMM-MAIN second-order Euler objective."""

import argparse
from datetime import datetime, timezone
from importlib import metadata
import os
from pathlib import Path
import platform
import sys

import yaml

from experiments.run_gmm import ROOT, source_hashes
from experiments.artifacts import read_json, record_stage
from flow_schedule.protocol import sha256_file, write_json


def frozen_inputs(formal, prefit):
    archive = {
        "main_config": formal / "config.yaml",
        "g3_status": formal / "g3_status.json",
        "g3_policy": formal / "g3_protocol.json",
        "candidate_bank": formal / "candidate_bank.json",
        "g3_choices": formal / "candidate_bank_selected.json",
        "g3_baseline_rank": formal / "ranking.csv",
        "g3_baseline_gaps": formal / "g3_selection_gap.csv",
        "g3_validation_samples": formal / "repeat_0" / "fit_validation.npz",
        "g3_diagnostic_samples": formal / "raw" / "g3" / "diagnostic_draws.npz",
        "g3_bootstrap": formal / "raw" / "g3" / "bootstrap_weights.npz",
        "prefit_status": prefit / "g1_status.json",
        "prefit_arrays": prefit / "raw" / "g1_arrays.npz",
        "postfit_status": formal / "postfit_g1" / "g1_status.json",
        "postfit_arrays": formal / "postfit_g1" / "raw" / "g1_arrays.npz",
    }
    checksums = {name: sha256_file(path) for name, path in archive.items()}
    g3 = read_json(archive["g3_status"])
    policy = read_json(archive["g3_policy"])
    pre = read_json(archive["prefit_status"])
    post = read_json(archive["postfit_status"])
    if not (pre["passed"] and post["passed"] and g3["status"] == "completed" and g3["candidate_count"] == 97):
        raise ValueError("The extension requires verified G1 and the completed 97-candidate G3 archive.")
    if g3["bank_sha256"] != checksums["candidate_bank"] or g3["selection_sha256"] != checksums["g3_choices"]:
        raise ValueError("Original candidate bank or selections disagree with the archived G3 checksums.")
    if policy["validation_inputs_sha256"] != checksums["g3_validation_samples"]:
        raise ValueError("The repeat-0 validation archive differs from G3.")
    if post["inputs"]["prefit_arrays_sha256"] != checksums["prefit_arrays"]:
        raise ValueError("Archived pre-fit arrays differ from the verified post-fit inputs.")
    return checksums


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("g1", "ranking", "benchmark"))
    parser.add_argument("--formal", type=Path, default=ROOT / "runs/gmm_main/formal")
    parser.add_argument("--prefit", type=Path, default=ROOT / "runs/gmm_main/prefit")
    parser.add_argument("--policy", type=Path, default=ROOT / "configs" / "gmm_second.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/gmm_main/second")
    args = parser.parse_args()
    formal, prefit, output = (p.resolve() for p in (args.formal, args.prefit, args.output))
    if any(base == output or base in output.parents for base in (formal, prefit)):
        parser.error("Use a separate destination for the extension artifacts.")
    ancestors = frozen_inputs(formal, prefit)
    policy_bytes = args.policy.read_bytes()
    policy = yaml.safe_load(policy_bytes)
    config = yaml.safe_load((formal / "config.yaml").read_bytes())
    config["second"] = policy
    sources = source_hashes()
    output.mkdir(parents=True, exist_ok=True)
    (output / "logs").mkdir(exist_ok=True)
    manifest_dir = output / "stage_manifests"
    manifest_dir.mkdir(exist_ok=True)
    snapshot = output / "extension_policy.yaml"
    if snapshot.exists() and snapshot.read_bytes() != policy_bytes:
        parser.error("The destination already contains another extension policy.")
    if not snapshot.exists():
        snapshot.write_bytes(policy_bytes)
    input_path = output / "frozen_inputs.json"
    inherited = {"sha256": ancestors, "formal": str(formal), "prefit": str(prefit)}
    if input_path.exists() and read_json(input_path) != inherited:
        parser.error("Frozen input archives have changed.")
    if not input_path.exists():
        write_json(input_path, inherited)

    g1_receipt = output / "g1_verified.json"
    gate_identity = {
        "extension_policy_sha256": sha256_file(snapshot),
        "inputs_sha256": ancestors,
        "second_source_sha256": sources["src/flow_schedule/second.py"],
        "g1_source_sha256": sources["experiments/second_g1.py"],
    }
    if args.stage != "g1":
        if not g1_receipt.exists() or read_json(g1_receipt) != gate_identity:
            parser.error("Complete the extension's numerical G1 check with these frozen inputs first.")

    timestamp = datetime.now(timezone.utc)
    attempt = f"{args.stage}_{timestamp:%Y%m%dT%H%M%S_%fZ}"
    manifest = {
        "stage": args.stage, "status": "running", "started_utc": timestamp.isoformat(),
        "source_sha256": sources, "verification_inputs": gate_identity, "dtype": config["dtype"],
        "device": config["device"], "python": sys.version, "platform": platform.platform(),
        "logical_cpus": os.cpu_count(), "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "dependencies": dict(sorted((d.metadata["Name"], d.version) for d in metadata.distributions())),
    }
    manifest_path = manifest_dir / f"{attempt}.json"
    with record_stage(manifest_path, output / "logs" / f"{attempt}.log", manifest):
        stage_output = output / args.stage
        stage_output.mkdir(exist_ok=True)
        if args.stage == "g1":
            from experiments.second_g1 import run_second_g1

            result = run_second_g1(config, formal, stage_output, prefit)
            if not result["passed"]:
                raise RuntimeError("Second-order expansion has unresolved G1 acceptance checks.")
            write_json(g1_receipt, gate_identity)
        elif args.stage == "ranking":
            from experiments.second_rank import run_second_rank

            rank_policy = policy["ranking"]
            run_second_rank(config, formal, stage_output, q_steps=rank_policy["q_steps"],
                            check_steps=rank_policy["q_check_steps"])
        else:
            from experiments.second_cost import run_second_cost

            run_second_cost(config, formal, stage_output)
    print(f"{attempt} completed: {output}")


if __name__ == "__main__":
    main()
