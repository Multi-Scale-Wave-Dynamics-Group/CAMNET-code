# CAMNET SFNO and Tracer Pipeline

This directory contains two runnable code paths:

- `sfno_pipeline/`: an independent compact PyTorch SFNO-style workflow.
- `camnet/` plus `train_camnet.py`: the CAMNET SFNO and tracer workflow,
  derived from NVIDIA Modulus-Makani.

The compact workflow is:

```text
HDF5 physical fields
  -> history-window dataset
  -> compact spectral neural operator
  -> train / validate
  -> checkpoint
  -> autoregressive inference
  -> prediction-target plots and ACC/RMSE curves
```

## Compact SFNO

- Physical SFNO training loop
- Validation loop
- Checkpoint save/load
- Autoregressive inference
- Saving `pred_outputs.npy`, `targ_outputs.npy`, `acc_curves.npy`, and `rmse_curves.npy`
- Plotting prediction-vs-target maps and metric curves

The compact model is a small SFNO/FNO-style spectral neural operator implemented in `sfno_pipeline/model.py` using `torch.fft`.

## CAMNET SFNO and Tracer

CAMNET includes the extracted Modulus-Makani modules needed by the coupled
tracer workflow under the renamed `camnet` Python namespace:

- `camnet/models/networks/tracer_sfno.py`
- `camnet/models/tracer_stepper.py`
- `camnet/utils/tracer_trainer.py`
- `camnet/utils/tracer_inferencer.py`
- `camnet/utils/loss_tracer.py`
- `camnet/utils/parse_tracer_metada.py`
- `camnet/utils/dataloaders/*tracer*`
- `tracer/tracer_train.py`
- `tracer/plot_tracer_raw_outputs.py`
- `config/sfnonet.yaml`

This path keeps the CAMNET distributed model parallelism, DALI loaders, torch-harmonics SFNO implementation, and tracer/CAM-NET finetuning code.

New code should use `camnet.*`. Compatibility for checkpoint metadata serialized
before the rename is handled internally without retaining an old package folder.

For WACCM-X reproduction and comparison with the existing CAM-NET/SFNO runs,
use this CAMNET path. The compact `sfno_pipeline` is useful for lightweight
experiments, but it uses planar `torch.fft` layers and is not the same spherical
harmonic architecture as CAMNET `SFNO`.

## Layout

```text
camnet_extracted/
├── config/
│   ├── sfnonet.yaml
│   └── sfno_pipeline.yaml
├── camnet/
│   ├── inference.py
│   ├── models/
│   ├── mpu/
│   ├── third_party/
│   └── utils/
├── sfno_pipeline/
│   ├── config.py
│   ├── data.py
│   ├── engine.py
│   ├── metrics.py
│   ├── model.py
│   └── plotting.py
├── scripts/
│   ├── train_sfno.py
│   ├── infer_sfno.py
│   └── plot_sfno_outputs.py
├── tracer/
│   ├── tracer_train.py
│   ├── tracer_train.pbs
│   ├── preprocessor_with_tracer.py
│   └── plot_tracer_raw_outputs.py
├── train_camnet.py
├── train.py
├── inference.py
├── plot_sfno_outputs.py
├── pyproject.toml
├── FILE_MANIFEST.tsv
├── SHA256SUMS
└── README.md
```

## Setup

From this directory:

```bash
export PYTHONPATH=$(pwd):${PYTHONPATH}
```

or:

```bash
pip install -e .
```

## Configuration

Edit `config/sfno_pipeline.yaml` before running outside the original Derecho/GLADE environment.

Important fields:

- `dataset.train_data_path`
- `dataset.valid_data_path`
- `dataset.inference_data_path`
- `dataset.metadata_json_path`
- `dataset.normalization.global_means_path`
- `dataset.normalization.global_stds_path`

The config builds physical channels from:

```yaml
variables: [U, V, OMEGA, T]
level_indices: [0, 5, ..., 140]
```

## Compact SFNO Train

```bash
python scripts/train_sfno.py \
  --config-file config/sfno_pipeline.yaml \
  --config-name physical_sfno \
  --run-name physical_run
```

Useful overrides:

```bash
python scripts/train_sfno.py \
  --batch-size 2 \
  --max-epochs 1 \
  --learning-rate 2.5e-4 \
  --device cuda
```

Training writes:

```text
outputs_sfno/<run-name>/
├── checkpoints/
│   ├── best.pt
│   └── latest.pt
├── resolved_config.yaml
└── training_log.json
```

## Compact SFNO Inference

```bash
python scripts/infer_sfno.py \
  --config-file config/sfno_pipeline.yaml \
  --config-name physical_sfno \
  --checkpoint outputs_sfno/physical_run/checkpoints/best.pt \
  --sample-index 0 \
  --steps 20 \
  --run-name physical_run
```

Inference writes:

```text
outputs_sfno/<run-name>/inference/sample_000000/
├── pred_outputs.npy
├── targ_outputs.npy
├── acc_curves.npy
├── rmse_curves.npy
└── metadata.json
```

## Plot

```bash
python scripts/plot_sfno_outputs.py \
  --config-file config/sfno_pipeline.yaml \
  --config-name physical_sfno \
  --prediction outputs_sfno/physical_run/inference/sample_000000/pred_outputs.npy \
  --target outputs_sfno/physical_run/inference/sample_000000/targ_outputs.npy \
  --acc-curves outputs_sfno/physical_run/inference/sample_000000/acc_curves.npy \
  --rmse-curves outputs_sfno/physical_run/inference/sample_000000/rmse_curves.npy \
  --channels U_level_idx_30 V_level_idx_30 T_level_idx_30 \
  --leads 0 3 6 \
  --out-dir figures
```

Compact root wrappers are also available:

```bash
python train.py ...
python inference.py ...
python plot_sfno_outputs.py ...
```

## CAMNET Physical SFNO Training

Validate the WACCM-X files, statistics, channel metadata, model registration,
and grid compatibility first:

```bash
python scripts/validate_camnet_waccmx.py \
  --config-file config/sfnonet.yaml \
  --config-name sfno_linear_73chq_sc3_layers8_edim384_asgl2
```

Run the full physical SFNO directly with:

```bash
torchrun --nproc_per_node=4 train_camnet.py \
  --yaml_config config/sfnonet.yaml \
  --training_mode physical \
  --config sfno_linear_73chq_sc3_layers8_edim384_asgl2 \
  --batch_size 8 \
  --multistep_count 1 \
  --log_video 0 \
  --run_num 00
```

On Derecho, submit `qsub train_camnet_sfno.pbs`. For a short end-to-end test
of the full 82M-parameter SFNO and real WACCM-X loader, submit
`qsub train_camnet_sfno_smoke.pbs`.

Physical checkpoints are written below
`outputs_first_stage/<config-name>/<run-num>/training_checkpoints/`. Reusing the
same config name and run number automatically restores model, optimizer,
scheduler, epoch, and iteration state when `ckpt_mp0.tar` exists.

The currently available physical training split contains 2003--2011 and the
validation split contains 2012--2013. The original parent SFNO log used an
older 2001--2011 training split, so restore 2001--2002 or retrain both models
on 2003--2011 before claiming a strict same-data comparison.

## CAMNET Tracer Training

Use the CAMNET launcher for the full SFNO/tracer path:

```bash
python train_camnet.py \
  --yaml_config config/sfnonet.yaml \
  --training_mode=tracer \
  --config sfno_tracer_coupled \
  --run_num 01 \
  --pretrained_checkpoint_path /glade/campaign/univ/uerf0005/modulus-makani/outputs_first_stage/sfno_linear_73chq_sc3_layers8_edim384_asgl2/03/training_checkpoints/
```

The compatibility wrapper defaults to tracer mode:

```bash
python tracer/tracer_train.py \
  --yaml_config config/sfnonet.yaml \
  --config sfno_tracer_coupled \
  --run_num 01 \
  --pretrained_checkpoint_path /glade/campaign/univ/uerf0005/modulus-makani/outputs_first_stage/sfno_linear_73chq_sc3_layers8_edim384_asgl2/03/training_checkpoints/
```

CAMNET inference remains available through:

```bash
python camnet/inference.py \
  --yaml_config config/sfnonet.yaml \
  --config sfno_tracer_coupled \
  --mode score
```
