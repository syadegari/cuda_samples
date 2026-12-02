"""Launch the itwinai Darcy scaling experiment from the modal-bench client environment."""

import argparse
import hashlib
import json
import uuid
from pathlib import Path

import modal

from modal_job import benchmark
from scaling_report import collect_records, summarize

ROOT = Path(__file__).resolve().parent
REVISION = "fc5b2a53e2f6a03b611ea0abf0a0176ee6b8042f"


def training_image():
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("git", "build-essential", "libgomp1", "libgl1", "libglib2.0-0")
        .pip_install("uv==0.13.10")
        .add_local_file(
            ROOT / "requirements-local.txt", "/work/requirements-local.txt", copy=True
        )
        .run_commands(
            "git init -q /work/.upstream",
            "git -C /work/.upstream remote add origin https://github.com/interTwin-eu/itwinai.git",
            f"git -C /work/.upstream fetch --depth 1 origin {REVISION}",
            f"git -C /work/.upstream checkout --detach {REVISION}",
            "uv venv --python 3.12 /opt/darcy",
            "cd /work/.upstream && uv pip install --python /opt/darcy/bin/python "
            "-r /work/requirements-local.txt '.[torch]'",
            "/opt/darcy/bin/python -c 'from itwinai.torch.trainer import TorchTrainer; "
            'import torch; assert torch.__version__ == "2.6.0+cu126"\'',
        )
        .add_local_python_source("modal_job")
    )
    for name in (
        "gpu_worker.py",
        "darcy.py",
        "local_train.py",
        "model.py",
        "upstream.py",
        "artifacts/data/train.npz",
        "artifacts/data/validation.npz",
        "artifacts/data/manifest.json",
    ):
        image = image.add_local_file(ROOT / name, "/work/" + name)
    return image


def argument_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "-NGPU",
        "--ngpu",
        dest="counts",
        nargs="+",
        type=int,
        choices=[1, 2, 4],
        required=True,
        help="Active GPU counts. Multiple counts share one host sized to the largest.",
    )
    p.add_argument("--gpu", choices=["L4", "A10", "L40S", "T4"], default="L4")
    p.add_argument("--batch", nargs="+", type=int, choices=[32, 128], default=[32, 128])
    p.add_argument(
        "--steps",
        type=int,
        help="Measured steps per trial. Default calibrates on one GPU for about 40 seconds per batch.",
    )
    p.add_argument("--repetitions", type=int, default=3)
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and display the plan offline",
    )
    return p


def build_plan(args):
    if (args.steps is not None and args.steps < 1) or args.repetitions < 1:
        raise ValueError("--steps and --repetitions must be positive")
    for values in (args.counts, args.batch):
        if len(set(values)) != len(values):
            raise ValueError("Specify each GPU count and batch size once")

    data = ROOT / "artifacts/data"
    manifest_bytes = (data / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["revision"] != REVISION:
        raise ValueError(
            "Frozen dataset and training image use different tutorial revisions"
        )

    for split in ("train", "validation"):
        with (data / f"{split}.npz").open("rb") as f:
            checksum = hashlib.file_digest(f, "sha256").hexdigest()
        if checksum != manifest["splits"][split]["sha256"]:
            raise ValueError(f"Frozen {split} data differs from its manifest")

    count = max(args.counts)
    return {
        "allocation": f"{args.gpu}:{count}" if count > 1 else args.gpu,
        "allocation_timeout_seconds": None,
        "active_gpus": args.counts,
        "global_batches": args.batch,
        "measured_steps": args.steps or "1-GPU pilot per batch",
        "warmup_steps": 20,
        "repetitions": args.repetitions,
        "revision": REVISION,
        "dataset_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
    }


def main():
    parser = argument_parser()
    args = parser.parse_args()
    try:
        plan = build_plan(args)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(plan, indent=2), flush=True)
    if args.dry_run:
        return

    app = modal.App("itwinai-darcy-scaling")
    job = app.function(
        image=training_image(),
        gpu=plan["allocation"],
        cpu=4,
        memory=16384,
        max_containers=1,
        single_use_containers=True,
        timeout=7200,
    )(benchmark)

    out = ROOT / "artifacts/modal" / uuid.uuid4().hex
    out.mkdir(parents=True)
    print(f"Saving results to {out}", flush=True)
    (out / "plan.json").write_text(json.dumps(plan, indent=2))

    with modal.enable_output(), app.run(), (out / "records.jsonl").open("w") as f:
        stream = job.remote_gen(args.counts, args.batch, args.steps, args.repetitions)
        rows = collect_records(stream, f)

    if len(rows) != len(args.batch) * len(args.counts) * args.repetitions:
        raise RuntimeError("Incomplete scaling matrix")
    summary = json.dumps(summarize(rows), indent=2)
    (out / "summary.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
