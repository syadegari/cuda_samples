"""Run the pinned Darcy FNO using itwinai's data component, pipeline and trainer."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import TensorDataset
from itwinai.components import DataGetter, monitor_exec
from itwinai.pipeline import Pipeline
from itwinai.torch.trainer import TorchTrainer

from darcy import digest
from model import distributed_fno
from upstream import tutorial, REVISION


class DarcyData(DataGetter):
    def __init__(self, parity=False):
        super().__init__()
        self.save_parameters(parity=parity)
        self.parity = parity

    @monitor_exec
    def execute(self):
        if self.parity:
            train = tutorial.make_dataset(256, 32, 0)
            validation = tutorial.make_dataset(64, 32, 1)
            mean, std = train[0].mean(), train[0].std()
        else:
            root = Path("artifacts/data")
            manifest = json.loads((root / "manifest.json").read_text())
            train = _load_split(root, "train", manifest)
            validation = _load_split(root, "validation", manifest)
            mean, std = manifest["mean"], manifest["std"]

        train_data = _normalized_dataset(train, mean, std)
        validation_data = _normalized_dataset(validation, mean, std)
        return train_data, validation_data, None


def _load_split(root, name, manifest):
    path = root / f"{name}.npz"
    if digest(path) != manifest["splits"][name]["sha256"]:
        raise ValueError(f"Dataset digest mismatch for {name}")

    with np.load(path) as data:
        return data["a"].astype("float32"), data["u"].astype("float32")


def _normalized_dataset(split, mean, std):
    fields, solutions = split
    inputs = torch.from_numpy((fields - mean) / std)
    return TensorDataset(inputs, torch.from_numpy(solutions))


class DarcyTrainer(TorchTrainer):
    def _set_lr_scheduler_from_config(self):
        # The pinned stock StepLR constructor ignores lr_scheduler_gamma.
        self.lr_scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=self.config.lr_scheduler_step_size,
            gamma=self.config.lr_scheduler_gamma,
        )

    def set_epoch(self):
        # itwinai invokes this before each epoch. Decay after ten completed epochs.
        if self.current_epoch == 0:
            self._set_epoch_dataloaders(0)
        else:
            super().set_epoch()

    def create_model_loss_optimizer(self):
        super().create_model_loss_optimizer()
        self.loss = tutorial.relative_l2

    def log(self, item, identifier, *args, **kwargs):
        super().log(item, identifier, *args, **kwargs)
        if identifier in ("train_loss_epoch", "global_validation_loss_epoch"):
            print(f"epoch={self.current_epoch + 1} {identifier}={item:.8f}", flush=True)


class TutorialParityTrainer(DarcyTrainer):
    """Match the standalone script's use of the global CPU RNG for sample ordering."""

    def create_dataloaders(self, *args, **kwargs):
        super().create_dataloaders(*args, **kwargs)
        self.train_dataloader.generator = None
        self.train_dataloader.sampler.generator = None
        self.validation_dataloader.generator = None
        torch.set_rng_state(self.post_init_rng)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parity", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("The local training experiment requires CUDA")
    epochs, batch = (1, 16) if args.parity else (20, 32)
    out = Path("artifacts") / ("parity" if args.parity else "local")

    torch.manual_seed(0)
    model = tutorial.FNO2d() if args.parity else distributed_fno()
    post_init_rng = torch.get_rng_state()
    cls = TutorialParityTrainer if args.parity else DarcyTrainer
    trainer = cls(
        config=dict(
            optimizer="adam",
            optim_lr=0.001,
            lr_scheduler="step",
            lr_scheduler_step_size=10,
            lr_scheduler_gamma=0.5,
            batch_size=batch,
            shuffle_train=True,
            num_workers_dataloader=0,
        ),
        model=model,
        epochs=epochs,
        random_seed=0,
        strategy=None,
        checkpoints_location=out,
        disable_tqdm=True,
    )
    if args.parity:
        trainer.post_init_rng = post_init_rng

    start = perf_counter()
    Pipeline([DarcyData(args.parity), trainer]).execute()
    torch.cuda.synchronize()

    record = dict(
        revision=REVISION,
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        strategy=type(trainer.strategy).__name__,
        epochs=epochs,
        batch=batch,
        steps=trainer.train_glob_step,
        seed=0,
        effective_loss="per-example relative L2, batch mean",
        model=dict(width=32, modes=12, layers=4),
        seconds=perf_counter() - start,
        peak_bytes=torch.cuda.max_memory_allocated(),
        best_validation=float(trainer.best_validation_metric),
        checkpoint_sha256=digest(out / "best_model/model.pt"),
    )
    if args.parity:
        reference = torch.load(
            "artifacts/upstream.pt", map_location="cpu", weights_only=True
        )
        integrated = torch.load(
            out / "best_model/model.pt", map_location="cpu", weights_only=True
        )
        for key, weight in reference.items():
            torch.testing.assert_close(integrated[key], weight, rtol=1e-5, atol=1e-6)
    else:
        record["data_manifest_sha256"] = digest(Path("artifacts/data/manifest.json"))
    (out / "run.json").write_text(json.dumps(record, indent=2))
    print(record)


if __name__ == "__main__":
    main()
