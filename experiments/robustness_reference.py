"""Audit SYM/HARD reference coordinates and derivative formulas."""

import argparse
import csv
from datetime import datetime, timezone
from decimal import Decimal, localcontext
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import ndtri
import yaml

from experiments.run_gmm import ROOT, source_hashes
from flow_schedule.gmm import GMM, transformed_jacobian_diagonal, transformed_velocity, variance
from flow_schedule.protocol import rng, seed_tuple, sha256_file, sobol_candidates, write_csv, write_json
from flow_schedule.schedule import Schedule


REFERENCE_TIMES = (0., .25, .5, .75, .9, 1.)
DERIVATIVE_TOLERANCE = 2e-6
NORMALIZER = Decimal(
    "0.3989422804014326779399460599343818684758586311649346576659258296706579258993018385012523339"
)


def _decimal_cdf(x):
    """Evaluate a high-precision normal CDF without the production tail/root code."""
    term = integral = x
    ratio = -x * x / 2
    for k in range(1, 1000):
        term *= ratio / k
        updated = integral + term / (2 * k + 1)
        if updated == integral:
            return Decimal("0.5") + NORMALIZER * integral
        integral = updated
    raise ArithmeticError("Decimal normal integral did not converge")


def decimal_inverse_longitudinal(model, s, z):
    """Bisect the full CDF in 85-digit Decimal arithmetic for local audit points."""
    if s == 0:
        return float(z)
    with localcontext() as ctx:
        ctx.prec = 85
        time, z, p, rho = map(lambda x: Decimal.from_float(float(x)), (s, z, model.p, model.rho))
        sigma = ((1 - time)**2 + time**2).sqrt()
        shift = time * rho
        target = _decimal_cdf(z)
        left, right = sigma*z - shift, sigma*z + shift
        while right - left > Decimal("1e-18"):
            mid = (left + right) / 2
            mixture = p * _decimal_cdf((mid-shift)/sigma) + (1-p) * _decimal_cdf((mid+shift)/sigma)
            if mixture < target:
                left = mid
            else:
                right = mid
        return float((left + right) / 2)


def _rms(vectors):
    return float(np.sqrt(np.mean(np.sum(vectors**2, axis=-1))))


def _pdf(x):
    return np.exp(-x**2/2) / np.sqrt(2*np.pi)


def _inverse_condition(model, s, z, y):
    sigma = np.sqrt(variance(s))
    left = (1-model.p)*_pdf((y+s*model.rho)/sigma)
    right = model.p*_pdf((y-s*model.rho)/sigma)
    return sigma*_pdf(z)/(left+right)


def _first(f, h):
    return (f(-2*h) - 8*f(-h) + 8*f(h) - f(2*h)) / (12*h)


def _second(f, h):
    return (-f(-2*h) + 16*f(-h) - 30*f(0.) + 16*f(h) - f(2*h)) / (12*h*h)


def _derivative_rows(config, model):
    rows = []
    # Both high-curvature and saturated posterior regions, with both coordinates active.
    constraints = np.array([-3., -1., 0., .8, 3.])
    gamma = .5 * (np.log(model.p) - np.log1p(-model.p))
    for time in (.12, .33, .66, .91):
        base_x = np.stack(((constraints-gamma)*variance(time)/(time*model.rho),
                           np.linspace(-2., 2., len(constraints))), axis=-1)
        v, diagonal, acceleration = model.velocity_jacobian_acceleration(time, base_x)
        direction = np.array([.6, -.8])
        v_at_offset = lambda h: model.velocity(time, base_x + h*direction)
        checks = [
            ("jacobian_action", diagonal*direction, _first(v_at_offset, 2e-5)),
            ("hessian_action", model.hessian_action(time, base_x, direction, direction),
             _second(v_at_offset, 2e-4)),
            ("partial_time_derivative", model.time_derivative(time, base_x),
             _first(lambda h: model.velocity(time+h, base_x), 2e-5)),
            ("material_acceleration", acceleration,
             _first(lambda h: model.velocity(time+h, base_x+h*v), 2e-5)),
        ]
        for name, exact, numerical in checks:
            delta = np.abs(exact-numerical)
            rows.append({
                "field": "base", "time": time, "derivative": name,
                "max_absolute_delta": float(delta.max()),
                "max_scaled_delta": float(np.max(delta/np.maximum(1., np.abs(exact)))),
            })

    for label, theta in (("identity", np.zeros(4)), ("first_sobol", sobol_candidates(config)[0])):
        schedule = Schedule(theta, order=config["schedule"]["quadrature"])
        for time in (.16, .44, .81):
            point = schedule.evaluate(time)
            s = float(point.s)
            y = np.stack(((constraints-gamma)*variance(s)/(s*model.rho),
                          np.linspace(-2., 2., len(constraints))), axis=-1)
            x = point.c*y
            v, _, a = model.velocity_jacobian_acceleration(s, y)
            velocity = transformed_velocity(model, point, x)
            acceleration = point.ddc*y + (2*point.dc*point.ds+point.c*point.dds)*v + point.c*point.ds**2*a
            checks = [
                ("jacobian_action", transformed_jacobian_diagonal(model, point, x)*direction,
                 _first(lambda h: transformed_velocity(model, point, x+h*direction), 2e-5)),
                ("material_acceleration", acceleration, _first(
                    lambda h: transformed_velocity(model, schedule.evaluate(time+h), x+h*velocity), 2e-5)),
            ]
            for name, exact, numerical in checks:
                delta = np.abs(exact-numerical)
                rows.append({
                    "field": label, "time": time, "derivative": name,
                    "max_absolute_delta": float(delta.max()),
                    "max_scaled_delta": float(np.max(delta/np.maximum(1., np.abs(exact)))),
                })
    return rows


def _references(config, model, times, z, chunk_size):
    num = config["numerics"]
    coarse = np.stack([model.quantile(t, z, xtol=num["quantile_xtol"], rtol=num["quantile_rtol"])
                       for t in times])
    quantile = np.stack([model.quantile(t, z, xtol=num["reference_refined_xtol"],
                                      rtol=num["reference_refined_rtol"]) for t in times])
    ode = model.ode_reference(z, times, rtol=num["ode_rtol"], atol=num["ode_atol"],
                              max_step=.05, chunk_size=chunk_size)
    tight = model.ode_reference(z, times, rtol=max(num["ode_rtol"]/6, 100*np.finfo(float).eps),
                                atol=num["ode_atol"]/10, max_step=.02, chunk_size=chunk_size)
    return coarse, quantile, ode, tight


def audit_references(config_path, output):
    config_path, output = Path(config_path), Path(output)
    config = yaml.safe_load(config_path.read_bytes())
    if config["case"]["id"] not in {"GMM-SYM", "GMM-HARD"}:
        raise ValueError("Supply a SYM or HARD formal configuration.")
    settings = config["g1"]
    times = np.array(REFERENCE_TIMES)
    model = GMM(p=config["case"]["p"], rho=config["case"]["rho"])
    z = rng(config, "g1").standard_normal((settings["samples"], 2))
    source_hash = source_hashes()
    manifest = {
        "case": config["case"], "config_sha256": sha256_file(config_path),
        "dtype": config["dtype"], "device": config["device"], "source_sha256": source_hash,
        "fixed_seed": seed_tuple(config, "g1"), "times": times.tolist(),
        "fixed_ode_chunk_size": settings["ode_chunk_size"], "stress_ode_chunk_size": 1,
        "refined_ode_max_step": .02,
        "refined_ode_rtol": max(config["numerics"]["ode_rtol"]/6, 100*np.finfo(float).eps),
        "refined_ode_atol": config["numerics"]["ode_atol"]/10,
        "decimal_precision_digits": 85, "decimal_bracket_x_width": 1e-18,
        "derivative_max_scaled_tolerance": DERIVATIVE_TOLERANCE,
    }
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "reference_status.json"
    if checkpoint.exists():
        cached = json.loads(checkpoint.read_text(encoding="utf-8"))
        # Independently added stage entry points do not change this calculation.
        for key in ("config_sha256", "fixed_seed", "times", "derivative_max_scaled_tolerance"):
            if cached[key] != manifest[key]:
                raise ValueError(f"Existing reference checkpoint has incompatible {key}.")
        consumed = ("experiments/robustness_reference.py", "src/flow_schedule/gmm.py",
                    "src/flow_schedule/protocol.py", "src/flow_schedule/schedule.py")
        if any(cached["source_sha256"][key] != source_hash[key] for key in consumed):
            raise ValueError("Existing reference checkpoint has different numerical source files.")
        return cached
    started = perf_counter()
    started_utc = datetime.now(timezone.utc)
    coarse, quantile, ode, tight = _references(config, model, times, z, settings["ode_chunk_size"])
    summary = []
    center = float(ndtri(1-model.p))
    conditioning = _inverse_condition(model, times[:, None], z[:, 0][None, :], quantile[..., 0])
    for i, s in enumerate(times):
        sample_deviation = np.abs(quantile[i, :, 0]-tight[i, :, 0])
        worst = np.argmax(sample_deviation)
        summary.append({
            "time": float(s), "samples": len(z),
            "coarse_quantile_difference_rmse": _rms(quantile[i]-coarse[i]),
            "dop853_difference_rmse": _rms(quantile[i]-ode[i]),
            "refined_dop853_difference_rmse": _rms(quantile[i]-tight[i]),
            "between_dop853_difference_rmse": _rms(ode[i]-tight[i]),
            "refined_dop853_longitudinal_max_abs_diff": float(sample_deviation[worst]),
            "refined_dop853_longitudinal_argmax_index": int(worst),
            "max_inverse_condition": float(conditioning[i].max()),
        })

    offsets = np.array([-5e-5, -1e-6, -1e-7, -1e-9, -5e-14, 0., 5e-14, 1e-9, 1e-7, 1e-6, 5e-5])
    stress = np.column_stack((center+offsets, np.linspace(-.5, .5, len(offsets))))
    _, probe_quantile, probe_ode, probe_tight = _references(config, model, times, stress, 1)
    closest = np.argsort(np.abs(z[:, 0]-center), kind="stable")[:8]
    decimal_rows = []
    for i, s in enumerate(times):
        for label, source, quant, normal, refined, indices in (
            ("fixed_nearest", z[closest], quantile[i, closest], ode[i, closest], tight[i, closest], closest),
            ("valley_probe", stress, probe_quantile[i], probe_ode[i], probe_tight[i], np.arange(len(stress))),
        ):
            for j, (source_sample, quantile_coord, ode_coord, refined_coord) in enumerate(
                zip(source[:, 0], quant[:, 0], normal[:, 0], refined[:, 0])
            ):
                independent = decimal_inverse_longitudinal(model, s, source_sample)
                decimal_rows.append({
                    "time": float(s), "group": label, "index": int(indices[j]),
                    "z_longitudinal": float(source_sample), "distance_to_valley_z": float(source_sample-center),
                    "quantile_coordinate": float(quantile_coord), "decimal_coordinate": independent,
                    "dop853_coordinate": float(ode_coord), "refined_dop853_coordinate": float(refined_coord),
                    "quantile_abs_error_to_decimal": float(abs(quantile_coord-independent)),
                    "dop853_abs_error_to_decimal": float(abs(ode_coord-independent)),
                    "refined_dop853_abs_error_to_decimal": float(abs(refined_coord-independent)),
                    "inverse_condition": float(_inverse_condition(model, s, source_sample, independent)),
                })

    derivatives = _derivative_rows(config, model)
    derivative_max = max(row["max_scaled_delta"] for row in derivatives)
    decimal_maxima = {
        group: {key: max(row[key] for row in decimal_rows if row["group"] == group)
                for key in ("quantile_abs_error_to_decimal", "dop853_abs_error_to_decimal",
                            "refined_dop853_abs_error_to_decimal", "inverse_condition")}
        for group in ("fixed_nearest", "valley_probe")
    }
    write_csv(output / "reference_resolution.csv", summary)
    write_csv(output / "quantile_coordinate_probes.csv", decimal_rows)
    write_csv(output / "derivative_precision.csv", derivatives)
    np.savez_compressed(output / "reference_arrays.npz", times=times, z=z, quantile_coarse=coarse,
                        quantile_refined=quantile, dop853=ode, dop853_refined=tight)
    result = {
        **manifest, "started_utc": started_utc.isoformat(), "status": "completed",
        "endpoint": summary[-1], "decimal_probe_maxima": decimal_maxima,
        "derivative_max_scaled_delta": derivative_max,
        "derivative_passed": derivative_max <= DERIVATIVE_TOLERANCE,
        "elapsed_seconds": perf_counter()-started,
    }
    write_json(checkpoint, result)
    return result


def audit_g1_resolution(config_path, output, reference_dir, g1_directories):
    """Compare archived residual floors with the independent dense-reference audit."""
    cfg = yaml.safe_load(Path(config_path).read_bytes())
    max_fraction = cfg["g1"]["max_floor_fraction"]
    reference_dir, output = Path(reference_dir), Path(output)
    audit_status = json.loads((reference_dir / "reference_status.json").read_text(encoding="utf-8"))
    if audit_status["config_sha256"] != sha256_file(config_path):
        raise ValueError("The independent reference audit and G1 configuration differ.")
    with np.load(reference_dir / "reference_arrays.npz") as ref:
        z = ref["z"]
        refined, tightened = ref["quantile_refined"][-1], ref["dop853_refined"][-1]
    coordinate_envelope = np.array([audit_status["decimal_probe_maxima"]["fixed_nearest"]
                                   ["quantile_abs_error_to_decimal"], _rms(tightened-refined)])
    independent_floor = float(coordinate_envelope.max())
    rows, inputs = [], {}
    for directory in map(Path, g1_directories):
        raw_path, convergence_path = directory / "raw/g1_arrays.npz", directory / "g1_convergence.csv"
        status = json.loads((directory / "g1_status.json").read_text(encoding="utf-8"))
        phase = status["phase"]
        with np.load(raw_path) as raw:
            if not np.array_equal(z, raw["z"]) or not np.array_equal(refined, raw["reference"]):
                raise ValueError(f"G1 trajectory and reference arrays do not match for {directory}.")
        source_name = directory.as_posix()
        inputs[source_name] = {"phase": phase, "arrays": sha256_file(raw_path),
                               "convergence": sha256_file(convergence_path)}
        with convergence_path.open(encoding="utf-8", newline="") as stream:
            for source in csv.DictReader(stream):
                corrected = float(source["corrected_rmse"])
                reported_floor = float(source["corrected_floor"])
                ref_floor = float(status["reference_floor_rmse"])
                combined_floor = reported_floor + max(0., independent_floor-ref_floor)
                rows.append({
                    "phase": phase, "source": source_name, "schedule": source["schedule"], "N": int(source["N"]),
                    "reported_corrected_rmse": corrected, "reported_corrected_floor": reported_floor,
                    "independent_reference_envelope": independent_floor,
                    "combined_corrected_floor": combined_floor,
                    "combined_floor_fraction": combined_floor/corrected if corrected > 0 else None,
                    "reported_unresolved": source["unresolved_corrected"] == "True",
                    "unresolved_with_independent_reference": combined_floor > max_fraction*corrected,
                })
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "g1_reference_resolution.csv", rows)
    write_json(output / "g1_reference_resolution_status.json", {
        "config_sha256": sha256_file(config_path), "g1_inputs": inputs,
        "reference_audit_sha256": sha256_file(reference_dir / "reference_status.json"),
        "max_floor_fraction": max_fraction, "rows": len(rows),
        "unresolved_rows": [row for row in rows if row["unresolved_with_independent_reference"]],
    })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--g1", type=Path, action="append", default=[],
                        help="Existing G1 directory to audit against the reference; repeat for post-fit.")
    args = parser.parse_args()
    status = audit_references(args.config, args.output)
    if args.g1:
        audit_g1_resolution(args.config, args.output, args.output, args.g1)
    print(f"{status['case']['id']} reference audit completed in {status['elapsed_seconds']:.2f}s. "
          f"Derivative gate passed={status['derivative_passed']}.")
    return 0 if status["derivative_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
