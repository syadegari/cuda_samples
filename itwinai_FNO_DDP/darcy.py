"""Verified float64 discretization and reproducible split generation."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from upstream import REVISION, tutorial

# IDs are (split, index). RNG streams and coefficient contrasts fixed before training.
SPLITS = {
    "train": (1024, 100, 12),
    "validation": (128, 101, 12),
    "ordinary": (256, 102, 12),
    "shifted": (256, 103, 30),
}


def operator(field):
    """Shared harmonic flux across each interior face; replicated a at exterior faces."""
    a = np.asarray(field, dtype=np.float64)
    n = len(a)
    x = 2 * a[:, :-1] * a[:, 1:] / (a[:, :-1] + a[:, 1:])
    y = 2 * a[:-1] * a[1:] / (a[:-1] + a[1:])

    diagonal = np.zeros_like(a)
    diagonal[:, :-1] += x
    diagonal[:, 1:] += x
    diagonal[:-1] += y
    diagonal[1:] += y

    diagonal[:, 0] += a[:, 0]
    diagonal[:, -1] += a[:, -1]
    diagonal[0] += a[0]
    diagonal[-1] += a[-1]

    horizontal = -np.pad(x, ((0, 0), (0, 1))).ravel()[:-1]
    vertical = -y.ravel()
    return (
        diags(
            [vertical, horizontal, diagonal.ravel(), horizontal, vertical],
            [-n, -1, 0, 1, n],
            format="csr",
        )
        * (n + 1) ** 2
    )


def verify():
    errors = []
    for n in (8, 16, 32):
        A = operator(np.ones((n, n)))
        v = np.sin(np.pi * np.arange(1, n + 1) / (n + 1))
        exact = np.outer(v, v).ravel()
        errors.append(
            np.linalg.norm(spsolve(A, 2 * np.pi**2 * exact) - exact)
            / np.linalg.norm(exact)
        )
    orders = np.log(np.divide(errors[:-1], errors[1:])) / np.log([17 / 9, 33 / 17])
    assert np.min(orders) > 1.95

    a = np.where(tutorial.gaussian_random_field(1, 8) >= 0, 30.0, 3.0)
    A = operator(a[0])
    assert (A - A.T).nnz == 0 and np.linalg.eigvalsh(A.toarray()).min() > 0
    ref = tutorial.solve_darcy(a, tol=1e-11).ravel()
    np.testing.assert_allclose(spsolve(A, np.ones(64)), ref, rtol=1e-10, atol=1e-13)
    return orders.tolist()


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def generate(out):
    orders = verify()
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(grid=64, revision=REVISION, refinement_orders=orders, splits={})

    for name, (count, seed, high) in SPLITS.items():
        start = perf_counter()
        psi = tutorial.gaussian_random_field(count, 64, rng=np.random.default_rng(seed))
        a = np.where(psi >= 0, high, 3).astype(np.uint8)
        b = np.ones(64**2)
        u = np.empty(a.shape, dtype=np.float64)
        worst = 0.0

        for i, field in enumerate(a):
            A = operator(field)
            solution = spsolve(A, b)
            residual = np.linalg.norm(b - A @ solution) / np.linalg.norm(b)
            if not residual < 1e-10:
                raise ValueError(f"Bad reference for {name}/{i}: {residual}")
            worst = max(worst, residual)
            u[i] = solution.reshape(64, 64)

        path = out / f"{name}.npz"
        np.savez(path, a=a, u=u)
        meta["splits"][name] = dict(
            count=count,
            seed=seed,
            phases=[3, high],
            sha256=digest(path),
            worst_reference_residual=worst,
            seconds=perf_counter() - start,
        )
        if name == "train":
            meta.update(mean=float(a.mean()), std=float(a.std()))
        print(name, meta["splits"][name], flush=True)
    (out / "manifest.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("artifacts/data"))
    generate(p.parse_args().out)
