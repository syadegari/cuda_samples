"""Audit case coverage and aggregate paired local measurements."""

import json
import math
from pathlib import Path

import pandas as pd

from darcy import SPLITS
from evaluate import METHODS, RTOL


def main():
    root = Path("artifacts")
    rows = pd.read_csv(root / "cases.csv")
    summary = []
    for split in ("ordinary", "shifted"):
        selected = rows[rows.split == split]
        expected = pd.MultiIndex.from_product(
            [range(SPLITS[split][0]), range(3), METHODS],
            names=["case", "repetition", "method"],
        )
        keys = selected.set_index(expected.names).index
        assert keys.sort_values().equals(expected.sort_values()), (
            f"Incomplete or repeated cases in {split}"
        )

        for method in METHODS:
            runs = selected[selected.method == method]
            assert (
                runs.converged == ((runs.status == 0) & (runs.final_residual <= RTOL))
            ).all()
            medians = runs.groupby("case").median(numeric_only=True)
            summary.append(
                dict(
                    split=split,
                    method=method,
                    cases=len(medians),
                    median_ms=1000 * medians.latency_s.median(),
                    p95_ms=1000 * medians.latency_s.quantile(0.95),
                    median_iterations=medians.iterations.median(),
                    median_raw_field_error=medians.raw_field_error.median(),
                    max_final_residual=runs.final_residual.max(),
                    max_final_field_error=runs.final_field_error.max(),
                    failures=int((~runs.converged).sum()),
                    recoveries=int((runs.recovery != "none").sum()),
                )
            )

    stats = pd.DataFrame(summary)
    stats.to_csv(root / "summary.csv", index=False)
    print(stats.to_string(index=False))

    data = json.loads((root / "data/manifest.json").read_text())
    training = json.loads((root / "local/run.json").read_text())
    setup = json.loads((root / "evaluation.json").read_text())
    # Forecast a stream with the same within-split workload, using mean costs.
    extra = sum(data["splits"][s]["seconds"] for s in ("train", "validation"))
    extra += training["seconds"] + setup["model_load_s"]

    amortization = []
    for split in ("ordinary", "shifted"):
        group = rows[rows.split == split]
        hybrid = group[group.method == "fno"]
        for method in ("zero", "physical", "direct"):
            baseline = group[group.method == method]
            saving = baseline.latency_s.mean() - hybrid.latency_s.mean()
            valid = baseline.converged.all() and hybrid.converged.all()
            cost = extra - (setup["physical_setup_s"] if method == "physical" else 0)
            amortization.append(
                dict(
                    split=split,
                    baseline=method,
                    mean_saving_s=saving,
                    break_even_cases=int(math.ceil(cost / saving))
                    if valid and saving > 0
                    else None,
                )
            )
    (root / "amortization.json").write_text(json.dumps(amortization, indent=2))


if __name__ == "__main__":
    main()
