"""Run the Gaussian-mixture convergence diagnostics before fitting."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from importlib import metadata
import logging
import os
from pathlib import Path
import platform
import subprocess
import sys
import traceback

import yaml

from flow_schedule.protocol import seed_tuple, sha256_file, write_json


ROOT = Path(__file__).resolve().parents[1]


def git_head(path):
    if not (path / ".git").exists():
        return None
    try:
        result = subprocess.run(
            ["git", "-c", f"safe.directory={path.resolve().as_posix()}", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True, check=True, text=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def source_hashes():
    files = sorted((ROOT / "src" / "flow_schedule").glob("*.py"))
    files += sorted((ROOT / "experiments").glob("*.py"))
    return {file.relative_to(ROOT).as_posix(): sha256_file(file) for file in files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["g1"])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "gmm_main.yaml")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config_bytes = args.config.read_bytes()
    config = yaml.safe_load(config_bytes)
    if config["device"] != "cpu" or config["dtype"] != "float64":
        parser.error("Analytic-GMM stages require CPU and float64.")
    config_hash = sha256_file(args.config)
    code_hashes = source_hashes()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "raw").mkdir()
    (output / "logs").mkdir()
    (output / "config.yaml").write_bytes(config_bytes)
    manifest = {
        "stage": args.stage,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "interpreter": sys.executable,
        "platform": platform.platform(),
        "processor": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
        "logical_cpus": os.cpu_count(),
        "dependencies": dict(sorted((pkg.metadata["Name"], pkg.version) for pkg in metadata.distributions())),
        "dtype": config["dtype"],
        "device": config["device"],
        "config_sha256": config_hash,
        "source_sha256": code_hashes,
        "workspace_head": git_head(ROOT),
        "repeat0_stream_tuples": {name: seed_tuple(config, name) for name in config["streams"]},
    }
    write_json(output / "run_manifest.json", manifest)
    try:
        with (output / "logs" / "run.log").open("w", encoding="utf-8") as log:
            with redirect_stdout(log), redirect_stderr(log):
                logging.basicConfig(stream=log, level=logging.INFO, format="%(levelname)s %(message)s")
                try:
                    from experiments.g1 import run_g1

                    code = 0 if run_g1(config, output) else 1
                except Exception:
                    traceback.print_exc()
                    raise
    except Exception:
        manifest["exit_code"] = 1
        raise
    else:
        manifest["exit_code"] = code
    finally:
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "run_manifest.json", manifest)
    print(f"{args.stage} exit={code}. Artifacts: {output}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
