"""Deterministic experiment streams and portable run artifacts."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import qmc


def seed_tuple(config, purpose, repeat=0):
    return [
        config["master_seed"], config["experiment_code"], config["case"]["code"],
        repeat, config["streams"][purpose],
    ]


def rng(config, purpose, repeat=0):
    return np.random.default_rng(np.random.SeedSequence(seed_tuple(config, purpose, repeat)))


def sobol_candidates(config):
    ranking = config["ranking"]
    lower, upper = config["schedule"]["bounds"]
    sampler = qmc.Sobol(d=4, scramble=True, rng=rng(config, "sobol"))
    points = sampler.random_base2(ranking["sobol_power"])[:ranking["retained_sobol"]]
    return qmc.scale(points, [lower] * 4, [upper] * 4)


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_csv(path, rows):
    if not rows:
        raise ValueError("CSV requires at least one row")
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    Path(path).write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
