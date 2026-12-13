"""File IO for the resumable experiment stages."""

from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import json
import logging
import sys
import traceback

import numpy as np

from flow_schedule.protocol import write_json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path, data):
    partial = path.with_suffix(".tmp")
    write_json(partial, data)
    partial.replace(path)


def atomic_npz(path, *, compressed=False, **arrays):
    partial = path.with_suffix(".tmp")
    save = np.savez_compressed if compressed else np.savez
    with partial.open("wb") as stream:
        save(stream, **arrays)
    partial.replace(path)


@contextmanager
def record_stage(manifest_path, log_path, manifest):
    """Log a stage and finalize its manifest on success or failure."""
    write_json(manifest_path, manifest)
    terminal = sys.stdout
    try:
        with log_path.open("w", encoding="utf-8") as log:
            logging.basicConfig(
                level=logging.INFO, format="%(asctime)s %(message)s",
                handlers=[logging.StreamHandler(log), logging.StreamHandler(terminal)],
            )
            with redirect_stdout(log), redirect_stderr(log):
                try:
                    yield
                except BaseException:
                    traceback.print_exc()
                    raise
    except BaseException:
        manifest["status"] = "failed"
        raise
    else:
        manifest["status"] = "completed"
    finally:
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(manifest_path, manifest)
