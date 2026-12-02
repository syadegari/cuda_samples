"""Run a scaling matrix in a single GPU allocation, streaming each completed trial."""

import json
import math
import os
import socket
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic


def benchmark(counts, batches, steps, repetitions):
    yield from run_trials(
        Path("/work"),
        Path("/opt/darcy/bin/python"),
        counts,
        batches,
        steps,
        repetitions,
    )


def _run_trial(project, python, result, devices, batch, steps, *, kind, rep):
    count = len(devices)
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": ",".join("GPU-" + u for u in devices),
        "OMP_NUM_THREADS": str(4 // count),
        "MKL_NUM_THREADS": str(4 // count),
        "OPENBLAS_NUM_THREADS": "1",
        "PATH": f"{python.parent}:{os.environ['PATH']}",
    }
    result.unlink(missing_ok=True)
    started = monotonic()
    subprocess.run(
        [
            python,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nnodes=1",
            f"--nproc-per-node={count}",
            "gpu_worker.py",
            "--global-batch",
            str(batch),
            "--steps",
            str(steps),
            "--output",
            result,
        ],
        cwd=project,
        env=env,
        check=True,
        timeout=1200,
    )
    return {
        **json.loads(result.read_text()),
        "kind": kind,
        "rep": rep,
        "visible_uuids": devices,
        "subprocess_seconds": monotonic() - started,
    }


def _inspect_host(python, requested):
    devices = json.loads(
        subprocess.check_output(
            [
                python,
                "-c",
                (
                    "import json,torch; print(json.dumps([str(torch.cuda.get_device_properties(i).uuid) "
                    "for i in range(torch.cuda.device_count())]))"
                ),
            ],
            text=True,
        )
    )
    if len(devices) != requested or len(set(devices)) != requested:
        raise RuntimeError(
            f"Expected {requested} distinct visible GPUs, found {devices}"
        )

    topology = subprocess.run(
        ["nvidia-smi", "topo", "-m"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    return {
        "kind": "host",
        "host": socket.gethostname(),
        "allocated_gpus": len(devices),
        "uuids": devices,
        "inventory": subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,uuid,pci.bus_id,driver_version",
                "--format=csv",
            ],
            text=True,
        ),
        "topology": topology.stdout if topology.returncode == 0 else None,
        "topology_exit_code": topology.returncode,
        "topology_diagnostic": topology.stdout if topology.returncode else None,
    }


def run_trials(project, python, counts, batches, steps, repetitions):
    host = _inspect_host(python, max(counts))
    devices = host["uuids"]
    yield host

    with TemporaryDirectory() as temp:
        result = Path(temp) / "result.json"

        for batch in batches:
            measured = steps
            if measured is None:
                pilot = _run_trial(
                    project, python, result, devices[:1], batch, 50, kind="pilot", rep=0
                )
                yield pilot
                measured = math.ceil(40 * pilot["steps"] / pilot["seconds"])

            for rep in range(repetitions):
                offset = rep % len(counts)
                for count in counts[offset:] + counts[:offset]:
                    yield _run_trial(
                        project, python, result, devices[:count], batch, measured,
                        kind="trial", rep=rep + 1,
                    )
