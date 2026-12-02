"""Workers and evidence checks for the local itwinai DDP experiment."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, TensorDataset

from darcy import digest
from local_train import DarcyData, DarcyTrainer
from model import distributed_fno
from upstream import REVISION, tutorial

ATOL, RTOL = 1e-6, 1e-5
MANIFEST = Path("artifacts/data/manifest.json")


def fingerprint(model):
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode())
        h.update(tensor.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


class VerificationTrainer(DarcyTrainer):
    def _load_checkpoint(self, checkpoint_dir):
        audit = json.loads((Path(checkpoint_dir) / "resume.json").read_text())
        if audit["identity"] != self.identity:
            raise ValueError("Checkpoint dataset or training configuration differs")
        super()._load_checkpoint(checkpoint_dir)
        # itwinai saves the wrapped DDP state and restores into the bare FNO.
        consume_prefix_in_state_dict_if_present(self.model_state_dict, "module.")
        self.model.load_state_dict(self.model_state_dict, strict=True)
        self.model_state_dict = None
        self.train_glob_step = audit["updates"]
        self.validation_glob_step = audit["validation_batches"]
        self.best_validation_metric = audit["best_validation"]

    def save_checkpoint(self, name, best_validation_metric=None, **kwargs):
        path = super().save_checkpoint(name, best_validation_metric, **kwargs)
        if path:
            # Periodic checkpoints precede the stock best-model bookkeeping.
            write_json(
                Path(path) / "resume.json",
                {
                    "identity": self.identity,
                    "updates": self.train_glob_step,
                    "validation_batches": self.validation_glob_step,
                    "best_validation": min(
                        float(self.best_validation_metric), self.metric
                    ),
                },
            )
        return path

    def set_epoch(self):
        super().set_epoch()
        self.seen = []
        self.rank = self.strategy.global_rank()
        self.world = self.strategy.global_world_size()
        assert self.world == self.identity["world"] and self.device == "cpu"
        if self.world > 1:
            assert (
                isinstance(self.model, DistributedDataParallel)
                and dist.get_backend() == "gloo"
            )
        self.bare = self.model.module if self.world > 1 else self.model
        self.start_hash = fingerprint(self.bare)

    def train_step(self, batch, batch_idx):
        x, y, ids = batch
        self.seen.extend(ids.tolist())
        return super().train_step((x, y), batch_idx)

    @torch.no_grad()
    def validation_epoch(self):
        self.model.eval()
        data = self.validation_dataloader.dataset
        # Exclude DistributedSampler padding. Evaluation uses the synchronized FNO
        # directly so ranks may have unequal numbers of batches.
        ids = range(self.rank, len(data), self.world)
        totals = torch.zeros(2, dtype=torch.float64)
        val_ids = []
        for x, y, index in DataLoader(
            data,
            sampler=ids,
            batch_size=self.config.batch_size,
            generator=self.torch_rng,
        ):
            err = torch.linalg.vector_norm(self.bare(x) - y, dim=(1, 2))
            err /= torch.linalg.vector_norm(y, dim=(1, 2))
            totals[0] += err.double().sum()
            totals[1] += len(index)
            val_ids.extend(index.tolist())
            self.validation_glob_step += 1
        if self.world > 1:
            dist.all_reduce(totals)
        assert totals[1].item() == len(data)
        mean = totals[0] / totals[1]
        self.metric = mean.item()
        local = {
            "rank": self.rank,
            "train_ids": self.seen,
            "validation_ids": val_ids,
            "start_hash": self.start_hash,
            "end_hash": fingerprint(self.bare),
            "loader_rng": hashlib.sha256(
                self.torch_rng.get_state().numpy().tobytes()
            ).hexdigest(),
            "backend": dist.get_backend() if self.world > 1 else None,
            "strategy": type(self.strategy).__name__,
            "threads": torch.get_num_threads(),
        }
        ranks = self.strategy.allgather_obj(local) if self.world > 1 else [local]
        for key, length in (
            ("train_ids", len(self.train_dataloader.dataset)),
            ("validation_ids", len(data)),
        ):
            assert sorted(i for r in ranks for i in r[key]) == list(range(length))
        assert len({r["end_hash"] for r in ranks}) == 1
        # The loader generator consumes one seed per iterator; for this
        # deterministic configuration the rank-zero generator can restore both.
        assert len({r["loader_rng"] for r in ranks}) == 1
        if self.rank == 0:
            # Independent serial traversal, using the tutorial loss on an unsharded dataset.
            errors = []

            for x, y, _ in DataLoader(data, batch_size=32):
                errors.append(len(y) * tutorial.relative_l2(self.bare(x), y).double())
            serial = sum(errors) / len(data)
            torch.testing.assert_close(mean, serial, rtol=RTOL, atol=ATOL)
            record = {
                "epoch": self.current_epoch + 1,
                "updates": self.train_glob_step,
                "lr": self.optimizer.param_groups[0]["lr"],
                "validation": self.metric,
                "serial_validation": serial.item(),
                "ranks": ranks,
            }
            write_json(
                Path(self.checkpoints_location)
                / f"audit-{self.current_epoch + 1}.json",
                record,
            )
        return mean


def worker(root, phase):
    assert not torch.cuda.is_available()
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    probe = phase in {"serial", "step"}
    world = 1 if phase == "serial" else 2
    assert int(os.environ.get("WORLD_SIZE", "1")) == world
    train, val, _ = DarcyData().execute()

    # SGD uses a deliberately odd validation split. Each case retains its frozen split index.
    def indexed(dataset, n):
        x, y = dataset.tensors
        return TensorDataset(x[:n], y[:n], torch.arange(n))

    train = indexed(train, 32 if probe else len(train))
    val = indexed(val, 127 if probe else len(val))
    out = root / ("split" if phase in ("first", "resume") else phase)
    config = {
        "batch_size": 32 // world,
        "optimizer": "sgd" if probe else "adam",
        "optim_lr": 0.001,
        "optim_momentum": 0.0,
        "lr_scheduler": "step",
        "lr_scheduler_step_size": 3,
        "lr_scheduler_gamma": 0.5,
        "shuffle_train": not probe,
        "num_workers_dataloader": 0,
        "dist_backend": "gloo",
    }
    trainer = VerificationTrainer(
        model=distributed_fno(),
        config=config,
        random_seed=0,
        strategy="ddp" if world > 1 else None,
        epochs=1 if probe else (3 if phase == "first" else 6),
        checkpoints_location=out,
        checkpoint_every=1 if probe else 3,
        disable_tqdm=True,
        from_checkpoint=out / "epoch_2" if phase == "resume" else None,
    )
    trainer.identity = {
        "revision": REVISION,
        "torch": str(torch.__version__),
        "seed": 0,
        "data": digest(MANIFEST),
        "model": "FNO2d width32 modes12 layers4 real-pair",
        "world": world,
        "train_cases": len(train),
        "val_cases": len(val),
        "config": config,
    }
    trainer.execute(train, val)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def weights(path):
    state = load(path / "model.pt")
    consume_prefix_in_state_dict_if_present(state, "module.")
    return state


def compare(root):
    def audit(run, epoch):
        return json.loads((root / run / f"audit-{epoch}.json").read_text())

    step = audit("step", 1)
    serial = audit("serial", 1)
    assert serial["updates"] == step["updates"] == 1
    assert all(
        r["start_hash"] == serial["ranks"][0]["start_hash"] for r in step["ranks"]
    )
    a, b = weights(root / "serial/epoch_0"), weights(root / "step/epoch_0")
    torch.testing.assert_close(a, b, rtol=RTOL, atol=ATOL)
    delta = max((a[k] - b[k]).abs().max().item() for k in a)
    assert step["ranks"][0]["start_hash"] != step["ranks"][0]["end_hash"]
    full = [audit("full", n) for n in range(1, 7)]
    split = [audit("split", n) for n in range(1, 7)]
    for epoch, (a_run, b_run) in enumerate(zip(full, split, strict=True), start=1):
        assert a_run == b_run, f"Epoch {epoch} trace differs across runs"
        assert a_run["updates"] == 32 * epoch
    for rank in range(2):
        orders = {tuple(epoch["ranks"][rank]["train_ids"]) for epoch in full}
        assert len(orders) == 6, f"Sampler did not reshuffle each epoch on rank {rank}"
    max_metric_diff = max(
        abs(r["validation"] - r["serial_validation"]) for r in [step, *full]
    )
    for epoch in (2, 5):
        left, right = (root / s / f"epoch_{epoch}" for s in ("full", "split"))
        expected, actual = weights(left), weights(right)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        restart_delta = max(
            (actual[k] - expected[k]).abs().max().item() for k in expected
        )
        x, y = load(left / "state.pt"), load(right / "state.pt")
        torch.testing.assert_close(x, y, rtol=0, atol=0)
        counts = {int(v["step"]) for v in x["optimizer_state_dict"]["state"].values()}
        assert counts == {(epoch + 1) * 32}
        assert (left / "resume.json").read_bytes() == (
            right / "resume.json"
        ).read_bytes()
    assert split[3]["ranks"][0]["start_hash"] == split[2]["ranks"][0]["end_hash"]
    assert full[2]["lr"] == 0.001 and full[3]["lr"] == 0.0005
    report = {
        "status": "passed",
        "world_size": len(step["ranks"]),
        "global_batch": len(serial["ranks"][0]["train_ids"]),
        "rank_batch": [len(r["train_ids"]) for r in step["ranks"]],
        "checkpoint_updates": split[2]["updates"],
        "atol": ATOL,
        "rtol": RTOL,
        "sgd_max_abs_weight_difference": delta,
        "validation_max_abs_difference": max_metric_diff,
        "odd_validation_counts": [len(r["validation_ids"]) for r in step["ranks"]],
        "updates": full[-1]["updates"],
        "final_validation": full[-1]["validation"],
        "resumed_max_abs_weight_difference": restart_delta,
        "exact_adam_scheduler_rng": True,
        "exact_sample_order_all_epochs": True,
    }
    write_json(root / "summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "phase", choices=["serial", "step", "full", "first", "resume", "compare"]
    )
    p.add_argument("root", type=Path)
    args = p.parse_args()
    if args.phase == "compare":
        compare(args.root)
    else:
        worker(args.root, args.phase)
