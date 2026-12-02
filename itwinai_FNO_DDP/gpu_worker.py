"""One torchrun process per visible GPU. The launcher supplies a fresh output file."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler

from darcy import digest
from local_train import DarcyData, DarcyTrainer
from model import distributed_fno
from upstream import REVISION

WARMUP = 20


def _parameter_hash(model):
    checksum = hashlib.sha256()
    for param in model.parameters():
        checksum.update(param.detach().cpu().contiguous().numpy().tobytes())
    return checksum.hexdigest()


class ScalingTrainer(DarcyTrainer):
    def train(self):
        rank = self.strategy.global_rank()
        world = self.strategy.global_world_size()
        expected = int(os.environ["WORLD_SIZE"])
        if world != expected or torch.cuda.current_device() != rank:
            raise RuntimeError(
                "Unexpected itwinai world size or rank-to-device mapping"
            )
        if world > 1 and (
            dist.get_backend() != "nccl"
            or not isinstance(self.model, torch.nn.parallel.DistributedDataParallel)
        ):
            raise RuntimeError("DDP/NCCL initialization failed")

        seconds, peak = self._time_training_steps(rank, world)
        bare = self.model.module if world > 1 else self.model
        model_hash = _parameter_hash(bare)
        validation_error = self._validation_relative_l2(bare, rank, world)

        details = {
            "rank": rank,
            "device": str(self.device),
            "gpu": torch.cuda.get_device_name(),
            "seconds": seconds,
            "peak_allocated_bytes": peak,
            "model_sha256": model_hash,
        }
        ranks = self.strategy.allgather_obj(details) if world > 1 else [details]
        if len({r["model_sha256"] for r in ranks}) != 1:
            raise RuntimeError("GPU model replicas disagree after training")

        if rank == 0:
            self._write_result(ranks, validation_error)

    def _time_training_steps(self, rank, world):
        # Use a common epoch permutation on all configurations, including one GPU.
        dataset = self.train_dataloader.dataset
        batch = self.config.batch_size
        if len(dataset) % (batch * world):
            raise ValueError(
                "Frozen training split must contain complete global batches"
            )

        sampler = DistributedSampler(dataset, world, rank, seed=0)
        loader = DataLoader(dataset, sampler=sampler, batch_size=batch, num_workers=0)

        self.model.train()
        for step in range(WARMUP + self.measured_steps):
            if step == WARMUP:
                torch.cuda.synchronize()
                self.strategy.barrier()
                torch.cuda.synchronize()
                start = perf_counter()

            epoch, index = divmod(step, len(loader))
            if index == 0:
                sampler.set_epoch(epoch)
                batches = iter(loader)
                if epoch:
                    self.lr_scheduler.step()

            self.train_step(next(batches), index)
            self.train_glob_step += 1

        torch.cuda.synchronize()
        seconds = perf_counter() - start
        return seconds, torch.cuda.max_memory_allocated()

    @torch.no_grad()
    def _validation_relative_l2(self, bare, rank, world):
        batch = self.config.batch_size
        val = self.validation_dataloader.dataset
        total = torch.zeros(2, device=self.device, dtype=torch.float64)
        bare.eval()

        for x, y in DataLoader(
            val, sampler=range(rank, len(val), world), batch_size=batch
        ):
            y = y.to(self.device)
            err = torch.linalg.vector_norm(bare(x.to(self.device)) - y, dim=(1, 2))
            target_norm = torch.linalg.vector_norm(y, dim=(1, 2))
            total[0] += (err / target_norm).double().sum()
            total[1] += len(y)

        if world > 1:
            dist.all_reduce(total)
        if total[1].item() != len(val) or not torch.isfinite(total).all():
            raise RuntimeError("Incomplete or nonfinite validation")
        return (total[0] / total[1]).item()

    def _write_result(self, ranks, validation_error):
        world = self.strategy.global_world_size()
        batch = self.config.batch_size
        duration = max(r["seconds"] for r in ranks)
        result = {
            "gpus": world,
            "global_batch": world * batch,
            "per_rank_batch": batch,
            "steps": self.measured_steps,
            "warmup": WARMUP,
            "seconds": duration,
            "samples_per_s": self.measured_steps * world * batch / duration,
            "validation_relative_l2": validation_error,
            "ranks": ranks,
            "strategy": type(self.strategy).__name__,
            "backend": "nccl" if world > 1 else None,
            "seed": 0,
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "nccl": torch.cuda.nccl.version(),
            "revision": REVISION,
            "dataset_manifest_sha256": digest(Path("artifacts/data/manifest.json")),
        }
        self.result_path.write_text(json.dumps(result, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--global-batch", type=int, choices=(32, 128), required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    world, rank = int(os.environ["WORLD_SIZE"]), int(os.environ["LOCAL_RANK"])
    if world not in (1, 2, 4) or torch.cuda.device_count() != world or a.steps < 1:
        raise ValueError(
            "Launch one rank per visible GPU and supply a positive step count"
        )
    torch.cuda.set_device(rank)
    torch.manual_seed(0)
    train, val, _ = DarcyData().execute()
    trainer = ScalingTrainer(
        model=distributed_fno().to(rank),
        epochs=1,
        random_seed=0,
        strategy="ddp" if world > 1 else None,
        checkpoints_location=a.output.parent,
        config={
            "batch_size": a.global_batch // world,
            "num_workers_dataloader": 0,
            "dist_backend": "nccl",
            "optimizer": "adam",
            "optim_lr": 0.001,
            "lr_scheduler": "step",
            "lr_scheduler_step_size": 10,
            "lr_scheduler_gamma": 0.5,
        },
        disable_tqdm=True,
    )
    trainer.result_path, trainer.measured_steps = a.output, a.steps
    trainer.execute(train, val)


if __name__ == "__main__":
    main()
