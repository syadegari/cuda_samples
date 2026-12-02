# Training a Darcy Fourier neural operator with itwinai and PyTorch DDP

This demo benchmarks a Fourier neural operator (FNO) for Darcy flow on one Modal host with four NVIDIA L40S GPUs. The trainer uses itwinai and runs one PyTorch process per active GPU. The two- and four-GPU runs synchronize gradients with NCCL.

## L40S scaling results

Each row holds the global batch size and number of optimizer updates fixed across GPU counts. Times are medians of three timed training windows after 20 warm-up steps. Speedup uses one GPU on the same host as the baseline.

| Global batch | Timed updates | 1 GPU | 2 GPUs | 4 GPUs | 4-GPU speedup |
|---:|---:|---:|---:|---:|---:|
| 32 | 6,496 | 38.91 s | 38.81 s | 41.59 s | 0.94× |
| 128 | 1,161 | 39.08 s | 15.03 s | 8.59 s | 4.55× |

At global batch 32, four GPUs processed eight samples each per update and took longer than one GPU. At global batch 128, each GPU processed 32 samples and the four-GPU training window was 4.55× faster. Validation relative L2 error at batch 128 was 0.05414 across GPU counts. These timings cover input batching, transfers, and training updates. Startup and validation are outside the timed window. [Run plan](results/l40s/plan.json) · [Raw records](results/l40s/records.jsonl) · [Scaling summary](results/l40s/summary.json)

The host returned exit code 255 for `nvidia-smi topo -m`. The worker recorded the diagnostic and completed all 18 trials. Interconnect topology is unavailable for this run.

## How the code fits together

`darcy.py` generates permeability fields and solves for reference pressures. It saves four dataset splits and a manifest with their hashes and training-set normalization. Three experiments use those files independently. The Modal benchmark starts each trial from a seeded model initialization. The workstation solver study uses a checkpoint from local training.

```mermaid
flowchart TD
    data["darcy.py · frozen splits and manifest"]
    data -->|train and validation| launch["run_modal.py · submit from workstation"]
    data -->|train and validation| train["local_train.py · train FNO"]
    data -->|train and validation| verify["verify_ddp.py · CPU restart check"]

    subgraph modalHost["One Modal GPU host"]
        sweep["modal_job.py · schedule trials"]
        worker["gpu_worker.py · train and validate"]
        sweep -->|torchrun · one process per active GPU| worker
    end
    launch -->|stage data and start sweep| sweep
    worker -->|trial records via sweep| report["scaling_report.py · aggregate on workstation"]

    train -->|best checkpoint| solve["evaluate.py · compare solver starts"]
    data -->|ordinary and shifted test cases| solve
    solve -->|cases.csv| summary["summarize.py · solver latency and accuracy"]
    verify --> audit["Serial agreement and restart audit"]
```

- **Shared training code.** `upstream.py` loads the pinned itwinai Darcy tutorial. `model.py` adapts its FNO spectral weights for DDP. The trainers share `DarcyData`, which loads and normalizes the splits, and `DarcyTrainer`, which configures the tutorial loss and learning-rate schedule. [Tutorial loader](upstream.py) · [Model](model.py) · [Data and trainer](local_train.py)
- **GPU scaling.** To trace a timing result, start at `run_modal.main()`, follow `modal_job.run_trials()` to `ScalingTrainer._time_training_steps()`, then return to the client. The worker times the updates, checks validation error and replica agreement, and reports the slowest rank’s duration. The client writes the streamed records and computes median time, speedup and efficiency. [Launcher](run_modal.py) · [Trial loop](modal_job.py) · [GPU worker](gpu_worker.py) · [Scaling report](scaling_report.py)
- **Solver study.** `run-local.sh` checks the tutorial integration, runs a two-rank smoke test, and trains the local model. On each test case, its prediction, a zero field, and a physical guess each initialize the same correction solver. A sparse direct solve provides a fourth comparison. [Local workflow](run-local.sh) · [Evaluation](evaluate.py) · [Solver report](summarize.py)
- **DDP verification.** `run-ddp-check.sh` launches a serial reference and two-process CPU jobs. `verify_ddp.py` compares a distributed update with the serial update, then compares six uninterrupted epochs with a checkpoint restart after epoch three. [Verification launcher](run-ddp-check.sh) · [Checks](verify_ddp.py)

## Run the Modal training benchmark

Local training and verification use the project-local `.venv`. The Modal launcher uses the existing `modal-bench` Conda environment (Modal SDK 1.6.2). The image builds a separate Python 3.12 environment in `/opt/darcy` using the pinned itwinai revision and project dependency lock. It stages the two frozen training/validation archives and manifest before the GPU allocation.

From the root of `cuda_samples`, prepare the pinned environment and generate the data once. These commands use Linux, Git and Python 3.12. Run the remaining commands from the demo directory.

```bash
cd itwinai_FNO_DDP
./setup-local.sh
.venv/bin/python darcy.py
```

With a configured Modal account and the Modal client installed (`modal==1.6.2` in the `modal-bench` Conda environment used here), verify the plan offline, then submit the sweep.

```bash
conda run -n modal-bench python run_modal.py -NGPU 1 2 4 --gpu L40S --dry-run
conda run --no-capture-output -n modal-bench python run_modal.py -NGPU 1 2 4 --gpu L40S
```

When submitting over SSH, open `tmux new -s itwinai-modal` in the demo directory and run the submission command inside it. Detach with `Ctrl-b`, then `d`. The client continues on the submitting computer while it stays awake and online. Reconnect with `tmux attach -t itwinai-modal`.

Use a single count to request exactly that many GPUs. A list reserves one machine with the largest count for the entire session. Each trial starts a fresh torchrun subprocess with one process per active GPU and checks rank mapping. Multi-GPU runs use the itwinai DDP strategy with NCCL. The default runs global batches 32 and 128, three repetitions per count, and rotates count order. For each global batch a one-GPU pilot selects a fixed number of measured steps targeting about 40 seconds on one GPU. An explicit `--steps` skips calibration. Each trial warms up for 20 updates and reports the slowest rank's synchronized training interval, validation relative L2, and replica agreement.

The client streams hardware metadata and completed trials into `artifacts/modal/<run-id>/records.jsonl`. It writes same-host speedup and parallel efficiency to `summary.json` for matrices including one active GPU. Training windows include input batching, transfers, and optimizer updates. Validation, initialization and teardown fall outside those windows. Checkpoint restart was verified on two CPU ranks.

GPU options are `L4`, `A10`, `L40S`, and `T4`. A 1/2/4 sweep occupies four GPUs even during its smaller trials. [Modal GPU guide](https://modal.com/docs/guide/gpu) · [Resource pricing](https://modal.com/pricing)

## Measured workstation results

On 25 November 2026, the standalone and integrated one-epoch checkpoints passed the per-tensor comparison on the RTX 4070 Ti SUPER. The main 64×64 pipeline completed 640 Adam updates and achieved a best validation relative L2 error of 0.04872. All 6,144 timed solves met the recomputed residual criterion without recovery.

| Test split | Initial guess or solver | Median latency (ms) | Median CG iterations |
|---|---|---:|---:|
| ordinary | Zero | 11.82 | 240 |
| ordinary | Physical | 12.49 | 247 |
| ordinary | FNO | 14.44 | 237 |
| ordinary | Sparse direct | 9.24 | — |
| shifted | Zero | 12.18 | 243 |
| shifted | Physical | 13.16 | 255 |
| shifted | FNO | 16.21 | 266 |
| shifted | Sparse direct | 7.67 | — |

Across the 256 ordinary cases, the FNO's median raw relative field error was 3.81%. The small reduction in correction iterations did not recover the inference and transfer cost. For the 256 higher-contrast cases the raw median field error reached 107.43%, and the neural guess increased correction work. The single-case timings yielded no measured break-even point against any of the three alternatives on either split. These results use a single training seed and one workstation.

## Reproduce the workstation study

From this directory on a Linux CUDA workstation with Python 3.12 and git, run the following. The setup uses a project-local virtual environment. The second command regenerates the local experiment in `artifacts/` and replaces prior run outputs there.

```bash
./setup-local.sh
./run-local.sh
```

The shell script lists the individual commands for running a single stage. Use one CPU thread per process for the benchmark and keep GPU inference synchronized at timing boundaries. The frozen requirements describe the tested Linux environment. Source, checkpoint, dataset, and run identities are recorded alongside the outputs.

## What the code exercises

1. Run one epoch of the original 32×32 example. Run the same data, initialization, sample order, optimizer, loss and batch size through an itwinai Pipeline, DataGetter and TorchTrainer. Compare every tensor in the two saved model state dictionaries.
2. Start two actual CPU/Gloo processes, perform a backward pass and SGD step on different rank-local inputs, and check parameter agreement. The pinned PyTorch/Gloo combination rejected the native complex weights during its initial broadcast. The main model stores each spectral weight as a pair of real values and passes a complex view to the original spectral layer. The smoke test checks the forward values and every parameter gradient against the unmodified FNO with zero tolerance before starting the distributed update.
3. Build four 64×64 splits with disjoint seed streams. The training, validation and ordinary test fields use coefficient phases 3 and 12. The shifted test fields use 3 and 30. Store raw fields, float64 direct-solve references, and normalization fitted on training inputs. Each reference must pass a recomputed relative residual below 1e-10.
4. Train the tutorial's four-layer, width-32, 12-mode FNO for 20 epochs with batch size 32 and relative L2 loss. Use itwinai's best-validation checkpoint. The trainer explicitly applies the tutorial StepLR decay of 0.5 after ten completed epochs.
5. Run float64 Jacobi-preconditioned CG from zero, a cached physical guess, and the FNO prediction. Apply the same 2,000-iteration cap and 1e-8 relative residual criterion and recompute the residual on the returned field. The physical guess scales the unit-coefficient solution by the mean of reciprocal permeability. Time a fresh sparse direct solve as an additional reference.

The sparse operator uses one positive harmonic conductivity per shared face and zero pressure at the exterior Dirichlet nodes. Its energy is the sum of positive weights times squared neighbor differences plus positive boundary terms, so it is symmetric positive definite for the generated fields. Its positive diagonal supports Jacobi preconditioning. The executable checks include comparison with the original matrix-free solver, a small-matrix eigenvalue check, and a manufactured sine solution on three grids.

## Reading the evidence

- `artifacts/upstream.log`, `parity/run.json`, and `ddp-smoke.log` record the initial checks. Paths following the first are also relative to `artifacts/`.
- `data/manifest.json` contains the seeds, case counts, SHA-256 digests, reference checks and generation costs. A case is identified by its split and zero-based index.
- `local/run.json`, `train.log`, and `local/best_model/` identify the training run, validation history and evaluated weights.
- `cases.csv` contains every case, method and repetition. Latency covers assembly, guess construction, residual checks, preconditioning, correction and recovery through the return of a verified solution. Field-error diagnostics and CSV output happen afterward. Raw prediction error and initial residual are available on the FNO rows. Guess timing includes normalization, transfers and inference, so summing those columns again double-counts work.
- `summary.csv` takes each case's median over three warmed-up trials, then reports the median and 95th percentile across cases. Method order rotates by case and repetition. `amortization.json` uses mean latency savings and one-time costs to estimate the number of future cases required to recover training cost when a saving exists.

## Verify CPU DDP and checkpoint restart

After generating the frozen dataset, run `./run-ddp-check.sh` from this directory. Each invocation creates a fresh evidence directory under `artifacts/ddp/`. It launches a serial process and four independent two-process jobs with GPUs hidden. The serial run has four Torch threads, and each distributed rank has two. The worker uses the project's full-size Darcy FNO and itwinai trainer. Data-loader workers are disabled.

- **Single update.** Run plain SGD on the first 32 frozen training fields, in one serial batch and in two rank-local batches of 16. Check the initial state, the IDs actually seen by each rank, exact agreement between ranks after the step, and every weight against the serial result at float32 tolerances of `rtol=1e-5` and `atol=1e-6`.
- **Validation.** Sum individual relative L2 errors and counts across ranks in float64. Check the global result against a separate serial evaluation of the same weights. The SGD test deliberately uses 127 validation fields, so the ranks receive 64 and 63 and one local batch is short. Strided evaluation avoids sampler padding. The Adam runs use all 128 validation fields.
- **Restart.** Compare six uninterrupted Adam epochs on all 1,024 training fields with three epochs, a completed checkpoint, a fresh two-process launch, and three more epochs. The verification schedule halves the learning rate at the first resumed epoch. Each epoch records ordered case IDs per rank, model hashes, loader RNG hashes, update count, learning rate and validation metrics. Compare the saved Adam moments and step counters, scheduler, model weights and loader RNG at epochs three and six.
- **Checkpoint handling.** The pinned itwinai trainer saves DDP weights with a `module.` prefix and loads them into an unwrapped model. The verification trainer removes that prefix and strictly checks the keys. An additional `resume.json` records the counters, best metric, frozen dataset manifest digest, model configuration and world size alongside the stock checkpoint. A resume checks that identity before loading. The tested scope is a completed epoch with the same world size, deterministic sampling, fixed normalization, and no stochastic augmentation or dropout.

The workstation run observed a maximum SGD weight difference of 3.32e-7 against serial training. During the six Adam epochs the largest distributed-versus-serial validation difference was 3.70e-9. The 127-case SGD validation probe differed by 1.40e-6 at a mean relative L2 error of 18.68, within the declared combined absolute and relative tolerance. The resumed run restored update 96 and finished at update 192 with identical final parameters, Adam and scheduler state, sample order and relative validation L2 of 0.08072227. PyTorch logged a gradient-stride warning for the 1×1 convolution weights during CPU DDP. Its potential timing impact belongs in the GPU performance study.

The command writes `summary.json` only after the comparisons pass. Each phase also has a process log, and the epoch audit files contain the individual sample IDs. The two training paths use separate checkpoint directories.

## Upstream attribution

The FNO architecture, random-field sampler, loss and original baseline are loaded directly from the pinned interTwin-eu/itwinai tutorial. The local additions are the data and training integration, numerical operator checks, correction and timing study. [Upstream tutorial source and license](https://github.com/interTwin-eu/itwinai/tree/fc5b2a53e2f6a03b611ea0abf0a0176ee6b8042f/tutorials/claude-skill/fno-darcy)
