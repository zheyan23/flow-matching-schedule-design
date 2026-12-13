"""Run resumable stages of the formal GMM experiments."""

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
from flow_schedule.protocol import seed_tuple, sha256_file


def check_prefit(gate, config, sources):
    status = read_json(gate)
    manifest = read_json(gate.with_name("run_manifest.json"))
    if not status["passed"] or manifest["config_sha256"] != sha256_file(config):
        raise ValueError("Formal stages require a passing pre-fit G1 with the frozen configuration.")
    if any(sources.get(key) != value for key, value in manifest["source_sha256"].items()
           if key.startswith("src/")):
        raise ValueError("The core source differs from the verified pre-fit G1 implementation.")


def postfit_g1(config, output, gate):
    from experiments.g1 import run_g1

    selections_path = output / "repeat_0" / "selected_schedules.json"
    selections = read_json(selections_path)["schedules"]
    labels = ("LEAD", "BOUND", "LIP")
    if any(selections[method]["theta"] is None for method in labels):
        raise ValueError("Every repeat-0 LEAD/BOUND/LIP schedule must have selected parameters.")
    selected = {method: selections[method]["theta"] for method in labels}
    destination = output / "postfit_g1"
    destination.mkdir(exist_ok=True)
    checkpoint = destination / "g1_status.json"
    inputs = {
        "config_sha256": sha256_file(output / "config.yaml"),
        "selections_sha256": sha256_file(selections_path),
        "prefit_status_sha256": sha256_file(gate),
        "prefit_arrays_sha256": sha256_file(gate.parent / "raw" / "g1_arrays.npz"),
    }
    if checkpoint.exists():
        status = read_json(checkpoint)
        if status["inputs"] != inputs:
            raise ValueError("Post-fit G1 checkpoint corresponds to different frozen inputs.")
        return status["passed"]
    (destination / "raw").mkdir(exist_ok=True)
    return run_g1(config, destination, selected=selected, prefit_directory=gate.parent, inputs=inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("g2-fit", "postfit-g1", "g2-eval", "g2-report", "g3"))
    parser.add_argument("--repeat", type=int)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "gmm_main.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/gmm_main/formal")
    parser.add_argument("--gate", type=Path,
                        default=ROOT / "runs/gmm_main/prefit/g1_status.json")
    args = parser.parse_args()
    config_bytes = args.config.read_bytes()
    config = yaml.safe_load(config_bytes)
    if args.stage in ("g2-fit", "g2-eval") and args.repeat not in range(config["formal"]["repeats"]):
        parser.error("Supply an in-range --repeat for this stage.")
    source = source_hashes()
    check_prefit(args.gate, args.config, source)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    snapshot = output / "config.yaml"
    if snapshot.exists() and snapshot.read_bytes() != config_bytes:
        parser.error("Output directory already has a different configuration.")
    if not snapshot.exists():
        snapshot.write_bytes(config_bytes)
    (output / "logs").mkdir(exist_ok=True)
    (output / "stage_manifests").mkdir(exist_ok=True)
    (output / "raw").mkdir(exist_ok=True)

    timestamp = datetime.now(timezone.utc)
    repeat_suffix = "" if args.repeat is None else f"_repeat_{args.repeat}"
    attempt = f"{args.stage}{repeat_suffix}_{timestamp:%Y%m%dT%H%M%S_%fZ}"
    info_path = output / "stage_manifests" / f"{attempt}.json"
    info = {
        "stage": args.stage,
        "repeat": args.repeat,
        "started_utc": timestamp.isoformat(),
        "status": "running",
        "config_sha256": sha256_file(snapshot),
        "prefit_status_sha256": sha256_file(args.gate),
        "source_sha256": source,
        "python": sys.version,
        "platform": platform.platform(),
        "processor": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
        "logical_cpus": os.cpu_count(),
        "dependencies": dict(sorted((pkg.metadata["Name"], pkg.version) for pkg in metadata.distributions())),
        "thread_environment": {key: os.environ.get(key) for key in
                               ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "seeds": {name: seed_tuple(config, name, args.repeat or 0) for name in config["streams"]},
    }
    with record_stage(info_path, output / "logs" / f"{attempt}.log", info):
        if args.stage == "g2-fit":
            from experiments.g2_fit import run_g2_fit

            run_g2_fit(config, output, args.repeat)
        elif args.stage == "postfit-g1":
            if not postfit_g1(config, output, args.gate):
                raise RuntimeError("Post-fit G1 recorded unresolved numerical checks.")
        elif args.stage == "g2-eval":
            from experiments.g2_eval import run_g2_eval

            run_g2_eval(config, output, args.repeat)
        elif args.stage == "g2-report":
            from experiments.g2_audit import write_g2_audit
            from experiments.g2_eval import run_g2_report

            run_g2_report(config, output)
            write_g2_audit(config, output)
        else:
            from experiments.g3 import run_g3

            run_g3(config, output)
    print(f"{attempt} completed: {output}")


if __name__ == "__main__":
    main()
