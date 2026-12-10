# Gradient compression in synchronous data-parallel training

This project trains an FP32 image classifier on EMNIST and measures how gradient compression affects training time, loss, and accuracy. It compares uncompressed gradient exchange with Quantized SGD (QSGD), including whether switching QSGD settings between epochs saves time over using the fastest fixed setting.

| Entry point | What it does |
| --- | --- |
| [`distributed_training.py`](distributed_training.py) | Trains one configuration, optionally for multiple repetitions, on a single device or across workers on one machine. It supports FP32 all-reduce, FP32 all-gather, and QSGD with compressed all-gather. |
| [`experiments.ipynb`](experiments.ipynb) | Launches paired benchmarks or parameter sweeps and analyzes saved results. It compares runtimes, reports the fastest benchmark method per epoch at matched workloads, and plots training and validation metrics. |
| [`compare_quantization_schedule.py`](compare_quantization_schedule.py) | Runs the four-epoch comparison of FP32 all-reduce, the selected fixed QSGD setting, and the selected per-epoch schedule. It evaluates each trained model on the official test split. |

## Requirements and installation

- **Platform.** Linux and Python 3.10 or newer. Install compatible builds of PyTorch and torchvision for your Python version and hardware. See the [PyTorch installation selector](https://pytorch.org/get-started/locally/).
- **GPU runs.** Use an NVIDIA GPU with a driver compatible with your CUDA-enabled PyTorch build. Multi-GPU runs require NCCL and use one process per GPU on a single machine. The trainer also supports CPU runs and uses Gloo for multiple CPU processes. The schedule comparison script requires CUDA.
- **Dependencies.** [`requirements.txt`](requirements.txt) declares PyTorch 2.3 and torchvision 0.18 as minimums. It also includes JupyterLab, NumPy, pandas, and Matplotlib for the notebook and analysis. Parquet step archives require a separate `pyarrow` installation.
- **Data.** EMNIST downloads to the configured data directory on first use. The directory must be writable for downloads and accessible to all workers. You can also point the run at an existing torchvision cache. The trainer's synthetic dataset works offline. See the [EMNIST dataset](https://www.nist.gov/itl/products-and-services/emnist-dataset).

Run the commands below from the repository root, where `distributed_training.py` and `requirements.txt` are located.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install your selected PyTorch and torchvision builds in the active environment, then install the remaining dependencies.

```bash
python -m pip install -r requirements.txt
python -c 'import torch, torchvision; print(torch.__version__, torchvision.__version__); print("Visible CUDA GPUs:", torch.cuda.device_count())'
```

## Run the trainer

Start with an offline CPU run. This trains a small model for two updates and saves the loss, accuracy, and timing record.

```bash
python distributed_training.py \
  --set device=cpu --set num_gpus=0 --set dataset=synthetic \
  --set epochs=1 --set max_steps=2 --set local_batch_size=16 \
  --set 'hidden_dims=[16]' --set output_file=results/smoke.json
```

For one GPU, use `python distributed_training.py` with `--set device=cuda --set num_gpus=1`. For multiple GPUs, use `torchrun` and set `--nproc-per-node` to the GPU count. This example runs a short 2-bit QSGD benchmark on two visible GPUs.

```bash
torchrun --standalone --nproc-per-node=2 distributed_training.py \
  --set device=cuda --set num_gpus=2 --set epochs=1 --set max_steps=20 \
  --set train_size_limit=8192 --set validation_size_limit=1024 \
  --set synchronization=compressed_allgather --set evaluate_test=false \
  --set quantization_bits=2 --set normalization=max --set quantization_bucket_size=512 \
  --set output_file=results/paired.json
```

To get a matched FP32 baseline, rerun with `synchronization=fp32_allreduce` and the same training settings. `fp32_allgather` is also available as an uncompressed control. Select physical GPUs with `CUDA_VISIBLE_DEVICES` before launching. The optional `gpu_ids` setting indexes the resulting visible-device list. For a two-process CPU run, use the same `torchrun` launcher with `device=cpu`, `num_gpus=0`, and `cpu_processes=2`.

### Change training settings

Use `--config path/to/config.json` for a JSON object containing `ExperimentConfig` fields. Repeat `--set NAME=VALUE` to override the JSON file or the defaults. Use JSON for arrays, booleans, and `null`, and quote arguments containing shell-sensitive characters such as `'hidden_dims=[1024,512,256]'`.

| To change | Settings |
| --- | --- |
| Hardware and workers | `device` (`auto`, `cuda`, or `cpu`), `num_gpus`, `gpu_ids`, `cpu_processes`, `cpu_threads`, and `num_workers`. `timeout_seconds` sets the process-group timeout and can be increased for a slow first dataset download. |
| Data and evaluation | `dataset` (`emnist` or `synthetic`), `data_dir` (trainer default `./data`), `emnist_split` (default `byclass`), `validation_fraction`, `split_seed`, and the train, validation, and test size limits. `evaluate_test=false` skips held-out testing while retaining epoch validation. |
| Model and optimizer | `hidden_dims` (default `[1024,512,256]`), `activation`, `learning_rate` (default `0.01`), `optimizer` (`sgd` or `adamw`), `momentum`, `weight_decay`, and `scheduler`. The dataset supplies the default input shape and class count. |
| Batch size and budget | `local_batch_size` is the batch per worker. A supplied `global_batch_size` sets the total and must divide evenly across workers. `epochs` and `max_steps` cap training. A configured validation target can stop training at an epoch boundary. Use `stop_on_target=false` to keep training through the budget. |
| Gradient exchange | `synchronization` selects `fp32_allreduce` (default), `fp32_allgather`, or `compressed_allgather`. The compressed path uses `compression=qsgd` by default and also supports an `identity` control with FP32 payloads. |
| QSGD | `quantization_bits` accepts 2, 4, or 8. `quantization_levels` optionally sets the number of positive magnitude levels. `normalization` selects the L2 norm (`l2`) or maximum magnitude (`max`). `quantization_bucket_size` is the number of gradient values sharing one scale (`null` uses one scale per communication bucket). `encoding=auto` packs 2- and 4-bit indices and uses one signed byte per index at 8 bits. Explicit `packed`, `integer`, and `elias` options support codec comparisons. |
| Communication buckets | `communication_bucket_bytes` caps the original FP32 data in one communication bucket (default 4 MiB). This controls how much data the trainer exchanges in one bucket, while `quantization_bucket_size` controls the smaller scale groups inside it. |
| Repetitions and output | `seed` controls model and training order, and `compression_seed` controls stochastic rounding. Set `repetitions`, `warmup_steps`, and `output_file` to control the measurement and archive. The trainer writes to `./results/experiments.json` by default. |
| Instrumentation | Use `mode=benchmark` for lightweight runtime measurement. Use `mode=diagnostic` to enable `detailed_timing` and `gradient_error`. `step_metrics`, `step_metrics_format`, and `save_checkpoint` control optional per-step output and final weights. |

### Set a custom per-epoch schedule

Set the initial scale rule and group size at the top level, then add entries to `quantization_schedule`. Each entry takes effect at the start of its one-based `start_epoch`. The epochs must be in increasing order, starting at 2 or later and within the configured training budget. For example, save this as `schedule.json` and pass it with `--config schedule.json`.

```json
{
  "epochs": 4,
  "synchronization": "compressed_allgather",
  "quantization_bits": 2,
  "normalization": "max",
  "quantization_bucket_size": 1024,
  "quantization_schedule": [
    {"start_epoch": 3, "normalization": "max", "bucket_size": 512}
  ]
}
```

The schedule uses groups of 1,024 for epochs 1–2 and 512 for epochs 3–4. This is one continuous training run. Each stage can change the scale rule and group size. Bit width and encoding apply to the entire run.

## Run or analyze a sweep in the notebook

Start JupyterLab in the same environment from the repository root. This command exposes GPUs 0 and 1 to the notebook.

```bash
CUDA_VISIBLE_DEVICES=0,1 jupyter lab experiments.ipynb
```

Select the kernel from your project environment. The imports cell defaults to the lab computer's GPU IDs `4,5,6,7` if `CUDA_VISIBLE_DEVICES` is unset. Choose the available devices before importing PyTorch. Restart the kernel if you change device visibility.

In **Experiment configuration**, set `DATA_DIR` and `OUTPUT_FILE` for your machine, then pick a `RUN` mode. The notebook defaults to `~/data/cosc-6368-project-datasets` for data and `~/data/cosc-6368-project-results/4-gpu-sweep-2.json` for results.

| `RUN` | Behavior |
| --- | --- |
| `None` | Reads `OUTPUT_FILE` and runs the analysis without training. Use `ANALYZE_IDS` to select saved experiment IDs and `SUMMARY_CSV` to export the results table. |
| `"single"` | Runs the base configuration with `SINGLE_OVERRIDES`. |
| `"initial"` | Runs a small benchmark suite with capped data and up to two epochs and 12 updates. |
| `"diagnostic"` | Uses the capped suite to collect reconstruction errors and phase timings, with separate benchmark trials for runtime. |
| `"expanded"` | Sweeps all combinations of `QUANTIZATION_BITS`, `QUANTIZATION_BUCKET_SIZES`, and `NORMALIZATION_METHODS` for each seed. The notebook currently plans 18 QSGD configurations and one FP32 all-reduce baseline per seed and repetition. |
| `"scaling"` | Compares fixed-local and fixed-global batch sizes across `SCALING_GPU_COUNTS`. Set `SCALING_GLOBAL_BATCH_SIZE` to a multiple of each selected count. |

Set `NUM_GPUS`, `LOCAL_BATCH_SIZE` or `GLOBAL_BATCH_SIZE`, `EPOCHS`, `LEARNING_RATE`, `HIDDEN_DIMS`, `SEEDS`, and `REPETITIONS` near the top of the configuration cell. Use `EXTRA_CONFIG` for trainer fields such as `communication_bucket_bytes`, `evaluate_test`, or `stop_on_target`. The expanded sweep defaults to four epochs, a learning rate of 0.05, 128 images per GPU, and 32 MiB communication buckets. The default validation accuracy target is 0.95. Set it to `None` or set `stop_on_target=False` in `EXTRA_CONFIG` for fixed-budget timings. The launch cell's `BASELINES` tuple determines which uncompressed controls to run.

With `EXPANDED_DIAGNOSTICS=False`, the expanded run collects benchmark timings and epoch loss and accuracy. Set it to `True` to also collect diagnostic measurements. Diagnostics run a separate training pass with extra measurements. The fastest-method table uses benchmark records and matches the epoch, step count, samples, and workload.

## Compare the fixed and per-epoch settings

[`compare_quantization_schedule.py`](compare_quantization_schedule.py) launches its own trials using the settings selected from the notebook's four-epoch sweep. It trains three methods with the same SGD learning rate of 0.05, MLP widths of 8,192, 8,192, 1,024, and 512, and 128 images per GPU.

| Method | Gradient exchange |
| --- | --- |
| FP32 all-reduce | Full-precision gradient averaging for all four epochs. |
| Best fixed QSGD | Packed 2-bit maximum scaling with groups of 512 for all four epochs. |
| Per-epoch QSGD | Packed 2-bit maximum scaling with groups of 1,024 in epochs 1–2 and 512 in epochs 3–4. |

Run the comparison with three trials per method, as in the report. The script's default is five.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python compare_quantization_schedule.py \
  --num-gpus 4 --repetitions 3 \
  --data-dir ~/data/cosc-6368-project-datasets \
  --output results/schedule-comparison.json
```

The script launches the GPU workers itself. Set `--num-gpus`, `--repetitions`, `--data-dir`, and `--output` to change the GPU count, trial count, and paths. The default output is `~/data/cosc-6368-project-results/epoch-quantization-comparison.json`. To compare a different model, learning rate, fixed quantizer, or schedule, edit the `baseline`, `fixed`, and `scheduled` configurations in `main()`. These settings are defined in the script using the selected sweep results.

The script prints each trial's training time, validation accuracy, test cross-entropy, test accuracy, test sample count, and test time. It prints training time and the scheduled setting for each epoch, followed by means and medians for total training, each epoch, and testing.

## Results and resuming a suite

The trainer appends each trial to the `experiments` list in the output JSON. A record contains its ID, completion status, settings, hardware and software metadata, `summary`, and `epoch_metrics`. Benchmarks include training and validation loss and accuracy. With `evaluate_test=true`, the summary also includes held-out test metrics. Optional checkpoints and CSV or Parquet step archives live in the output file's sibling `<file-stem>-artifacts` directory. Use `load_results()` and `load_step_metrics()` to read them in Python.

Notebook launches automatically reuse matching completed trials in `OUTPUT_FILE`. The schedule comparison does the same when given `--resume`. For scripts using the Python API, use `run_experiments(configurations, resume=True)`. Reuse continues a suite at trial boundaries. Matching uses the stored settings and repetition index, so increasing `repetitions` can reuse earlier trials and changing the visible GPUs can still match an existing trial. Use a new archive for fresh timings or different hardware. The direct trainer CLI appends fresh trials when rerun.

## How to interpret the benchmarks

- **Training time.** `training_runtime` sums the slowest worker's training time for each epoch. It includes batch loading, forward and backward passes, gradient exchange, and optimizer work. Setup, warm-up, validation, and test are timed separately.
- **Matching runs.** Hold the model, seed, batch size, optimizer, and budget fixed when comparing gradient exchange. Check step counts when an accuracy target can stop a run early. Compare validation during tuning and use held-out testing for the final configurations.
- **Diagnostics.** Local reconstruction error compares a decoded gradient with its original. Aggregate error uses an additional FP32 reference reduction of the same gradients. Phase timing and reference reductions add work, so use benchmark records for runtime comparisons. `profile_data_loading=true` requires detailed diagnostic timing and `num_workers=0`.
- **Communication.** The archive records collective counts, payload sizes, and estimates of ring traffic. The trainer estimates traffic from message sizes, including encoding metadata and padding.

## How gradient compression works

Each worker computes gradients from its own part of a batch. FP32 all-reduce sums those gradients across workers. In the QSGD path, each worker divides its gradient into groups, computes a scale for each group, and stochastically rounds each value to a signed index. The reconstructed value equals the original in expectation. Workers all-gather the packets and scales, reconstruct each contribution, and average them before updating the model. Smaller groups can reduce rounding error and require more scale bytes. See the [QSGD paper](https://arxiv.org/pdf/1610.02132).

The fixed-width codecs send the scale bytes and indices in one all-gather per communication bucket. The optional Elias codec is a CPU reference that encodes gaps between nonzero indices, their signs, and their magnitudes. It exchanges lengths and may pad messages to the largest payload, with extra CPU and device-transfer costs on CUDA.
