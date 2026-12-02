"""Paired, single-case latency at a common verified discrete residual tolerance."""

import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.sparse import diags
from scipy.sparse.linalg import cg, spsolve
from itwinai.components import Predictor

from darcy import digest, operator
from model import distributed_fno

RTOL = 1e-8
METHODS = ("zero", "physical", "fno", "direct")


class WarmStart(Predictor):
    def __init__(self, manifest, weights):
        super().__init__(distributed_fno().cuda().eval())
        self.model.load_state_dict(torch.load(weights, weights_only=True))
        self.mean, self.std = manifest["mean"], manifest["std"]
        torch.cuda.synchronize()

    @torch.inference_mode()
    def execute(self, field):
        start = perf_counter()
        norm = (field.astype(np.float32) - self.mean) / self.std
        normalized = perf_counter()
        a = torch.from_numpy(norm).unsqueeze(0).cuda()
        torch.cuda.synchronize()
        uploaded = perf_counter()
        pred = self.model(a)
        torch.cuda.synchronize()
        inferred = perf_counter()
        guess = pred.cpu().numpy().astype(np.float64).ravel()
        return guess, dict(
            normalize_s=normalized - start,
            upload_s=uploaded - normalized,
            inference_s=inferred - uploaded,
            download_s=perf_counter() - inferred,
        )


def solve_case(field, method, warm, unit, b):
    start = perf_counter()
    A = operator(field)
    nb = np.linalg.norm(b)
    assembled = perf_counter()

    timings = dict(normalize_s=0.0, upload_s=0.0, inference_s=0.0, download_s=0.0)
    if method == "physical":
        guess = unit * np.mean(1.0 / field)
    elif method == "fno":
        guess, timings = warm.execute(field)
    else:
        guess = np.zeros_like(b)
    guessed = perf_counter()

    raw = guess
    recovery = "none"
    if not np.isfinite(guess).all():
        guess = np.zeros_like(b)
        recovery = "nonfinite_to_zero"
    initial = np.linalg.norm(b - A @ guess) / nb
    checked = perf_counter()
    iterations = 0

    def count(_):
        nonlocal iterations
        iterations += 1

    M = None if method == "direct" else diags(1.0 / A.diagonal(), format="csr")
    prepared = perf_counter()

    def correct(x):
        return cg(A, b, x0=x, M=M, rtol=RTOL, atol=0.0, maxiter=2000, callback=count)

    if method == "direct":
        solution, info = spsolve(A, b), 0
    elif initial <= RTOL:
        solution, info = guess, 0
    else:
        solution, info = correct(guess)
    final = np.linalg.norm(b - A @ solution) / nb

    first_info = info
    if method == "fno" and (info != 0 or not final <= RTOL):
        recovery = "retry_from_zero"
        solution, info = correct(np.zeros_like(b))
        final = np.linalg.norm(b - A @ solution) / nb
    end = perf_counter()

    record = dict(
        method=method,
        latency_s=end - start,
        operator_s=assembled - start,
        guess_s=guessed - assembled,
        initial_check_s=checked - guessed,
        preconditioner_s=prepared - checked,
        solve_verify_s=end - prepared,
        **timings,
        initial_residual=initial,
        final_residual=final,
        iterations=iterations,
        first_status=first_info,
        status=info,
        converged=(info == 0 and final <= RTOL),
        recovery=recovery,
    )
    return record, raw, solution


def main():
    root = Path("artifacts")
    manifest = json.loads((root / "data/manifest.json").read_text())
    run = json.loads((root / "local/run.json").read_text())
    weights = root / "local/best_model/model.pt"
    assert digest(weights) == run["checkpoint_sha256"]
    assert digest(root / "data/manifest.json") == run["data_manifest_sha256"]

    start = perf_counter()
    warm = WarmStart(manifest, weights)
    load_s = perf_counter() - start

    n = manifest["grid"]
    b = np.ones(n * n)
    start = perf_counter()
    unit = spsolve(operator(np.ones((n, n))), b)
    unit_setup_s = perf_counter() - start

    with np.load(root / "data/validation.npz") as data:
        for method in METHODS:
            solve_case(data["a"][0], method, warm, unit, b)

    with (root / "cases.csv").open("w") as f:
        writer = None
        for split in ("ordinary", "shifted"):
            path = root / "data" / f"{split}.npz"
            assert digest(path) == manifest["splits"][split]["sha256"]
            with np.load(path) as data:
                fields, refs = data["a"], data["u"]

            for rep in range(3):
                for i, (field, ref) in enumerate(zip(fields, refs, strict=True)):
                    offset = (i + rep) % len(METHODS)
                    for method in METHODS[offset:] + METHODS[:offset]:
                        row, raw, solution = solve_case(field, method, warm, unit, b)

                        report_start = perf_counter()
                        target = ref.ravel()
                        row.update(
                            split=split,
                            case=i,
                            repetition=rep,
                            raw_field_error=np.linalg.norm(raw - target)
                            / np.linalg.norm(target),
                            final_field_error=np.linalg.norm(solution - target)
                            / np.linalg.norm(target),
                        )
                        row["field_metrics_s"] = perf_counter() - report_start

                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                f.flush()
                print(split, rep + 1, flush=True)

    (root / "evaluation.json").write_text(
        json.dumps(
            dict(
                model_load_s=load_s,
                physical_setup_s=unit_setup_s,
                rtol=RTOL,
                maxiter=2000,
                repeats=3,
                timing="input array to verified solution; offline field errors and CSV IO excluded",
                checkpoint_sha256=digest(weights),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
