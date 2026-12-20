---
authors:
  - Zhiyuan Chen
date: 2025-06-12
---

# runner

`runner` provides an experiment runner for fine-tuning, evaluating, and running inference with MultiMolecule models.
It extends DanLing's runner stack with molecular-sequence defaults: tokenizer loading, dataset/task inference,
automatic prediction-head construction, optimizer parameter grouping for pre-trained backbones, stream metrics for
training, and global metrics for evaluation.

The runner is intended for supervised workflows where a pre-trained sequence model is adapted to one or more labels
in a local or Hugging Face dataset. It builds a [`MonoModel`][multimolecule.MonoModel] (single task, sequence-only
backbone) or [`PolyModel`][multimolecule.PolyModel] (multi-task / multi-input composition) depending on the inferred
network shape.

## Quick Start

Create a `config.yaml` in the working directory:

```yaml
pretrained: multimolecule/rnafm

data:
  root: data/my-rna-task
  train: train.parquet
  validation: valid.parquet
  test: test.parquet
  sequence_cols: [sequence]
  label_cols: [activity]
  truncation: true
  max_seq_length: 512

dataloader:
  batch_size: 16
  num_workers: 4

network:
  backbone:
    sequence: {}

optim:
  type: adamw
  lr: 1.0e-4
  weight_decay: 1.0e-2
  pretrained_ratio: 1.0e-2

sched:
  type: cosine
  final_lr: 0.0

epochs: 10
```

Launch via the `mmtrain` / `mmevaluate` / `mminfer` console scripts; see [api](../api) for CLI overrides, optional
flags, and the working-directory contract.

## Programmatic Usage

For embedded use without the CLI orchestration:

```python
from multimolecule.runner import Config, RUNNERS

config = Config(
    pretrained="multimolecule/rnafm",
    data={"root": "data/my-rna-task", "sequence_cols": ["sequence"], "label_cols": ["activity"]},
    optim={"lr": 1.0e-4, "weight_decay": 1.0e-2, "pretrained_ratio": 1.0e-2},
    epochs=10,
)
config.interpolate()

runner = RUNNERS.build(config)
runner.train()
```

`config.interpolate()` runs [`Config.post`][multimolecule.runner.Config.post], which fills in `epochs` defaults,
propagates `pretrained` into `network.backbone.sequence.name`, and derives `name` when not set.

## Data And Tasks

`data.root` can be a local directory or a Hugging Face dataset ID. Local datasets may define split files explicitly
with keys such as `train`, `validation`, `test`, and `infer`; otherwise the runner discovers dataset files using the
standard Hugging Face data-file patterns.

[`Dataset`][multimolecule.data.Dataset] infers a task for each label column:

- task level: sequence, token, or contact
- task type: binary, multiclass, multilabel, or regression
- number of labels or classes

Select columns by their source names. Labels keep their names by default.
`data.column_names_map` renames only columns present in each split. Use the final names in
`data.tasks`, `data.discrete_map`, and `network.heads`. The runner fills in missing head settings from the inferred tasks.

Training saves the resolved `data.tasks` and `data.discrete_map` in `trainer.yaml` and the checkpoint.
Reuse that configuration for evaluation to keep the training label IDs. Explicit settings take precedence.

## Model Construction

The `pretrained` field is copied into `network.backbone.sequence.name` unless the backbone already specifies a name.
Set `use_pretrained: false` to keep the architecture but initialize weights from scratch.

The optimizer supports `pretrained_ratio`, which scales the backbone learning rate and weight decay while leaving
heads and necks at the base optimizer settings. This is the usual setup for fine-tuning a pre-trained encoder with
newly initialized task heads.

By default, `network.type: auto` keeps the pretrained task head with [`MonoModel`][multimolecule.MonoModel] for a
single `sequence`, `token` or `contact` task with a named pretrained sequence backbone and no neck.
Multi-task and multi-input networks use [`PolyModel`][multimolecule.PolyModel] with new task heads.
For a single pretrained task, set `network.type: poly` explicitly to choose a separate encoder type or
apply backbone dropout. This builds a new task head.

Set `network.type: mono` or `network.type: poly` explicitly to bypass auto dispatch.

## Metrics

Runner metrics are built from `danling.METRICS`, which requires DanLing `>=0.4.0`.

- training uses `mode: stream` for low-overhead batch-averaged metrics
- evaluation uses `mode: global` for dataset-level metrics such as AUROC and AUPRC
- multi-task runs use [`MultiTaskMetrics`][danling.MultiTaskMetrics] with macro aggregation

This keeps training cheap while avoiding approximate validation metrics for scores that need the full evaluation set.

## Checkpoints And EMA

During training, `checkpoint` restores the full training state. Without an explicit path, `resume: true`
selects the latest checkpoint. For evaluation and inference, `checkpoint` loads only model weights, preferring
EMA weights when available. Use the saved `trainer.yaml` to retain training label IDs.

Optional exponential moving average can be enabled with:

```yaml
ema:
  enabled: true
  decay: 0.9999
  warmup: true
  update_every: 8
  use_buffers: false
```

DanLing manages a PyTorch `AveragedModel`. EMA is disabled by default. When enabled,
evaluation, inference and model-only exports use its weights. The first successful
optimizer step copies the model. At steps 9, 17 and every eight steps thereafter,
the decay is `min(decay, 1 - step ** (-2/3))`. Set `warmup: false` for fixed decay.
Full checkpoints restore both models and the update schedule.
