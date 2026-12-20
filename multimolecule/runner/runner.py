# MultiMolecule
# Copyright (C) 2024-Present  MultiMolecule

# This file is part of MultiMolecule.

# MultiMolecule is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# any later version.

# MultiMolecule is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://multimolecule.danling.org/about/license-faq>.

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from functools import cached_property
from pathlib import Path
from typing import Any, cast
from warnings import warn

import danling as dl
import pyarrow as pa
import torch
from chanfig import FlatDict, NestedDict
from danling import METRICS, MultiTaskMetrics, NestedTensor
from danling.runners.utils import RunnerMode
from datasets import get_dataset_split_names
from datasets.data_files import DataFilesDict, get_data_patterns
from torch import Tensor
from transformers import AutoTokenizer

from multimolecule import defaults
from multimolecule.data import DATASETS, Dataset, no_collate
from multimolecule.modules import MODELS, Criterion, ModelBase, MonoModel, PolyModel
from multimolecule.tasks import Task, TaskType

from .config import Config, DataConfig
from .registry import RUNNERS


@RUNNERS.register("multimolecule", default=True)
class Runner(dl.Runner):
    r"""
    Train, evaluate, and run inference with supervised MultiMolecule models.

    Extends [`dl.Runner`][danling.Runner] with molecular-sequence defaults. It loads a tokenizer from the configured
    pre-trained backbone, builds datasets, infers task metadata from labels, constructs one prediction head per
    task, and wires DanLing stream/global metrics into the train and evaluation loops.

    Args:
        config: Runner configuration. Either a [`Config`][multimolecule.runner.Config] instance or any mapping that
            it can be built from.
    """

    config: Config
    model: ModelBase
    optimizer: Any

    def __init__(self, config: Config | Mapping[str, Any]) -> None:
        if not isinstance(config, Config):
            config = Config(config)
        config.boot()
        # Resolve training metadata before DanLing derives the workspace from the configuration.
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(self.pretrained_name)
        self.datasets = self.build_datasets()
        datasets, network = self.datasets, self.network

        super().__init__(config)
        self.datasets = datasets
        self.model = cast(ModelBase, MODELS.build(**network))
        self._loss_heads = network.heads
        if isinstance(self.model, MonoModel) and not self.model.dense_input:
            self._loss_heads = {self.model.task: self.model.module.config.head}
        elif isinstance(self.model, PolyModel) or (
            isinstance(self.model, MonoModel) and (self.model.head_config.type or "").split(".", 1)[0] == "token"
        ):
            special = self.tokenizer("")["input_ids"]
            start = int(self.tokenizer.bos_token_id in special or self.tokenizer.cls_token_id in special)
            if isinstance(self.model, MonoModel):
                self.model.token_slice = slice(start, start - len(special) or None)
            else:
                for head in self.model.heads.values():
                    head.bos_token_id = special[0] if start else None
                    head.eos_token_id = special[-1] if len(special) > start else None
        self.train_metrics = self.build_metrics(mode="stream")
        self.evaluate_metrics = self.build_metrics(mode="global")

    def __post_init__(self) -> None:
        super().__post_init__()
        self.config.yaml(os.path.join(self.workspace.dir, "trainer.yaml"))

    @cached_property
    def pretrained_name(self) -> str:
        return self.config.pretrained or self.config.network.backbone.sequence.name

    @property
    def train_splits(self) -> list[str]:
        # The source split may be called "train" even when used for evaluation.
        return sorted(name for name, dataset in self.datasets.items() if dataset.train)

    @cached_property
    def score_split(self) -> str | None:
        if self.config.score.split is not None:
            return self.config.score.split
        labeled = (split for split in self.evaluate_splits if self.datasets[split].label_cols)
        return min(labeled, key=lambda split: not split.lower().startswith("val"), default=None)

    @cached_property
    def tasks(self) -> NestedDict[str, Task]:
        if not self.datasets:
            raise ValueError("No datasets found")
        splits = self.train_splits or self.datasets
        return NestedDict({name: task for split in splits for name, task in self.datasets[split].tasks.items()})

    @cached_property
    def task(self) -> Task:
        if len(self.tasks) != 1:
            raise ValueError(f"Expected exactly one task, got {len(self.tasks)}")
        return next(iter(self.tasks.values()))

    @cached_property
    def network(self) -> NestedDict:
        network = NestedDict(self.config.network)
        heads = network.heads
        legacy_head = network.pop("head", None)
        for name, task in self.tasks.items():
            # Infer task metadata only, leaving the checkpoint's architecture intact.
            head = NestedDict(num_labels=task.num_labels, problem_type=task.type, type=task.level)
            settings = heads.get(name, legacy_head if len(self.tasks) == 1 else None)
            heads[name] = head.merge(settings or {})
        if not heads:
            raise ValueError("Specify network.heads when no labels are available to infer the prediction tasks.")
        return network

    def build_optimizer(self) -> None:
        if not self.train_splits or self.optimizer is not None or self.model is None:
            return
        optim_config = self.config.get("optim") or self.config.get("optimizer")
        if not isinstance(optim_config, Mapping) or not optim_config:
            return
        optim_kwargs = {k: v for k, v in optim_config.items() if v is not None}
        pretrained_ratio = optim_kwargs.pop("pretrained_ratio", None)
        model = self.unwrap(self.model)
        if (
            pretrained_ratio is not None
            and isinstance(model, ModelBase)
            and "lr" in optim_kwargs
            and "weight_decay" in optim_kwargs
        ):
            parameters = model.trainable_parameters(
                lr=optim_kwargs["lr"],
                weight_decay=optim_kwargs["weight_decay"],
                pretrained_ratio=pretrained_ratio,
            )
        else:
            parameters = list(self.iter_optimizer_parameters())
        self.optimizer = dl.OPTIMIZERS.build(params=parameters, **optim_kwargs)

    def auto_restore(self) -> None:
        """Resume training state or load just the model for evaluation."""
        if not self.config.training and self.config.checkpoint is not None:
            self.load_pretrained(self.config.checkpoint)
        elif self.config.checkpoint is not None or self.config.resume:
            super().auto_restore()

    @classmethod
    def from_checkpoint(cls, checkpoint: Mapping | bytes | str | os.PathLike, *args, **kwargs) -> Runner:
        config = cls.read_config(checkpoint, *args, **kwargs)
        runner = cls(Config(config, checkpoint=None, resume=False))
        runner.load_checkpoint(checkpoint, *args, **kwargs)
        return runner

    @classmethod
    def from_pretrained(
        cls, config: Config | Mapping, checkpoint: Mapping | bytes | str | os.PathLike, *args, **kwargs
    ) -> Runner:
        runner = cls(Config(config, checkpoint=None, resume=False))
        runner.load_pretrained(checkpoint, *args, **kwargs)
        return runner

    def load_pretrained(self, checkpoint: Mapping | bytes | str | os.PathLike, *args, **kwargs) -> None:
        pretrained = self.config.pretrained
        super().load_pretrained(checkpoint, *args, **kwargs)
        self.config.pretrained = pretrained

    def train_step(self, data: Mapping[str, Any]) -> tuple[Any, Tensor | None]:
        data = self.to_device(data)
        with self.train_context():
            output = self.model(**data)
            loss = self._output_loss(output)
            self._update_metrics(output, data)
            self.backward(loss)
            self.step()
        return output, loss

    def evaluate_step(self, data: Mapping[str, Any]) -> tuple[Any, Tensor | None]:
        data = self.to_device(data)
        model = self.ema or self.model
        with self._loss_batch(data) as batch, self.infer_context():
            output = model(**data)
            loss = self._output_loss(output, required=False)
        if batch.weight != 0:
            self._update_metrics(output, data)
        for name, result in output.items():
            head = self._loss_heads[name]
            if result.loss is None or head.get("loss_weight") == 0:
                continue
            count = self._loss_count(name, data[name]) if batch.weight is None else batch.weight
            meter = self.meters[f"loss/{name}"]
            if count:
                value = result.loss
                if head.get("criterion") == "rmse":
                    value = value.item() ** 2
                meter.update(value, n=count)
        return output, loss

    def _loss_count(self, name: str, target: Tensor) -> float:
        """Count the observations represented by a task's mean loss."""
        head = self._loss_heads[name]
        options = head.get("loss") or {}
        if options.get("reduction") == "sum":
            return 1
        if isinstance(target, NestedTensor):
            target = target.values()
        if head["problem_type"] == TaskType.Regression:
            return float(target.numel() - target.isnan().sum()) if options.get("ignore_nan", True) else target.numel()
        ignore_index = options.get("ignore_index", -100)
        valid = target.ne(ignore_index) if ignore_index is not None else torch.ones_like(target, dtype=torch.bool)
        if head["problem_type"] == TaskType.MultiLabel:
            valid = valid.all(-1)
        if head["problem_type"] == TaskType.MultiClass and options.get("weight") is not None:
            # The checkpoint can supply different weights from the serialized configuration.
            model = self.ema.module if self.ema is not None else self.unwrap(self.model)
            if isinstance(model, MonoModel):
                task = model if model.dense_input else model.module
                if not hasattr(task, "criterion"):
                    level = head["type"].split(".", 1)[0]
                    task = getattr(task, f"{level}_head")
            else:
                task = model.heads[name]
            criterion = task.criterion
            if isinstance(criterion, Criterion):
                criterion = criterion.loss
            return float(criterion.weight[target[valid]].sum())
        return float(valid.sum())

    def get_epoch_result(self):
        result = super().get_epoch_result()
        if self.mode != RunnerMode.evaluate:
            return result

        # Each task has its own denominator. Combine the losses after reducing all batches.
        losses = []
        for name, head in self._loss_heads.items():
            key = f"loss/{name}"
            if key not in result:
                continue
            value = result.pop(key)
            if (head.get("loss") or {}).get("reduction") == "sum":
                total = torch.as_tensor(self.meters[key].sum, dtype=torch.float64, device=self.all_reduce_device())
                value = self._sum_loss_for_reporting(total).item()
            if head.get("criterion") == "rmse":
                value = math.copysign(math.sqrt(value), head.get("loss_weight") or 1)
            losses.append(value)
        if losses:
            result.loss = sum(losses)
        return result

    def infer_step(self, data: Mapping[str, Any]) -> list[tuple]:
        data = self.to_device(data)
        with self.infer_context():
            output = (self.ema or self.model)(**data)
        predictions = [self._as_list(output[name].logits) for name in self.network.heads]
        labels = [data[name].cpu().tolist() for name in self.datasets[self.split].label_cols]
        return list(zip(*predictions, *labels, strict=True))

    @torch.inference_mode()
    def infer(self, split: str = "infer") -> NestedDict | FlatDict | list:
        r"""
        Run inference on `split` and return the predictions, optionally paired with labels.

        Args:
            split: Dataloader split to iterate. Defaults to `"infer"` to match the runner's inference
                dataset convention.

        Returns:
            One of four shapes depending on the number of tasks and whether the batch carries labels:

            | tasks | labels | return type                        | shape                                        |
            | ----- | ------ | ---------------------------------- | -------------------------------------------- |
            | 1     | yes    | [`FlatDict`][chanfig.FlatDict]     | `{"predict": [...], "label": [...]}`         |
            | N     | yes    | [`NestedDict`][chanfig.NestedDict] | `{task: {"predict": [...], "label": [...]}}` |
            | 1     | no     | `list`                             | bare predictions for the single task         |
            | N     | no     | [`FlatDict`][chanfig.FlatDict]     | `{task: [...]}`                              |

            "Labels in batch" is true when the dataloader yields the task name as a key. For pure
            inference splits without ground-truth columns, branches 3 and 4 apply. If no split carries
            labels, specify the prediction heads in `network.heads`.
        """
        if split == "infer" and split not in self.dataloaders:
            split = next((key for key in defaults.INFERENCE_SPLITS if key in self.dataloaders), split)
        (self.ema or self.model).eval()
        preds: dict[str, list] = {name: [] for name in self.network.heads}
        labels: dict[str, list] = {name: [] for name in self.datasets[split].label_cols}
        columns = [*preds.values(), *labels.values()]
        # DanLing gathers rows in dataset order, excluding distributed padding.
        for row in super().infer(split, stream=False):
            for column, value in zip(columns, row, strict=True):
                column.append(value)

        if labels:
            if len(preds) == 1:
                task = next(iter(preds))
                return FlatDict(predict=preds[task], label=labels.get(task, []))
            return NestedDict(
                {task: {"predict": values, "label": labels.get(task, [])} for task, values in preds.items()}
            )
        if len(preds) == 1:
            return next(iter(preds.values()))
        return FlatDict(preds)

    def _output_loss(self, output: Mapping[str, Any], required: bool = True) -> Tensor | None:
        losses = [task_output.loss for task_output in output.values() if task_output.loss is not None]
        if not losses:
            if required:
                raise ValueError("Model output does not contain a loss. Did you pass labels in the batch?")
            return None
        return sum(losses)

    def _update_metrics(self, output: Mapping[str, Any], data: Mapping[str, Any]) -> None:
        if self.metrics is None:
            return
        payload = {
            task: {"input": task_output.logits, "target": data[task]}
            for task, task_output in output.items()
            if task in data
        }
        if not payload:
            return
        if isinstance(self.metrics, MultiTaskMetrics):
            self.metrics.update(payload)
            return
        task_payload = next(iter(payload.values()))
        self.metrics.update(task_payload["input"], task_payload["target"])

    def build_metrics(self, mode: str):
        if len(self.tasks) == 1:
            task = self.task
            return METRICS.build(
                type=task.type,
                mode=mode,
                num_labels=task.num_labels,
                distributed=self.distributed,
                device=self.device,
            )
        metrics = MultiTaskMetrics(aggregate="macro")
        for name, task in self.tasks.items():
            metrics[name] = METRICS.build(
                type=task.type,
                mode=mode,
                num_labels=task.num_labels,
                distributed=self.distributed,
                device=self.device,
            )
        return metrics

    def build_datasets(self) -> NestedDict[str, Dataset]:
        if isinstance(self.config.data, str):
            self.config.data = DataConfig(root=self.config.data)
        config = {k: v for k, v in self.config.data.items() if v is not None}
        root = config.pop("root", None)
        if root is None:
            raise ValueError(f"Unable to build dataset for {config}, root is not specified.")
        ratio = config.pop("ratio", None)
        local_root = Path(root).expanduser().resolve()
        local = local_root.is_dir()
        sources = {key: config.pop(key) for key in defaults.DATASET_SPLITS if key in config}
        if not sources:
            if local:
                sources = self._local_splits(str(local_root))
            else:
                sources = {split: split for split in get_dataset_split_names(root)}
        if not sources:
            raise ValueError(f"No splits found for dataset {root}. Please specify at least one split in the config.")

        if "label_col" in config:
            config.setdefault("label_cols", [config.pop("label_col")])
        if self.config.train_splits is None:
            train_splits = [name for name in sources if name.partition("-")[0] in defaults.TRAIN_SPLITS]
        else:
            train_splits = super().train_splits
        other_splits = [name for name in sources if name not in train_splits]
        if train_splits and not self.config.training:
            warn("Training is disabled, ignoring training splits", RuntimeWarning, stacklevel=2)
            train_splits = []

        if local:
            sources = {name: str(local_root / path) for name, path in sources.items()}

        # Use only training rows when available. Evaluation-only runs share a label space, too.
        reference = train_splits or other_splits
        tables = {}
        if len(reference) > 1 and ("tasks" not in config or "discrete_map" not in config):
            table_options = {
                k: config[k] for k in ("feature_cols", "label_cols", "nan_process", "fill_value") if k in config
            }
            selected = []
            for name in reference:
                source = sources[name]
                table, _ = Dataset.build_table(
                    source if local else root, split=name if local else source, **table_options
                )
                if not isinstance(table, pa.Table):
                    table = table.table
                tables[name] = table
                # Drop irrelevant columns only after applying the same row selection as the actual split.
                excluded = set(Dataset.get_id_cols(table.column_names, config.get("id_cols")))
                excluded.update(config.get("ignored_cols", ()))
                selected.append(table.select([col for col in table.column_names if col not in excluded]))
            shared = pa.concat_tables(selected, promote_options="permissive")
            options = config | {"preprocess": False, "nan_process": "ignore"}
            if "feature_cols" in config:
                options["feature_cols"] = [col for col in config["feature_cols"] if col in shared.column_names]
            metadata = DATASETS.build(shared, tokenizer=self.tokenizer, **options)
            config.setdefault("tasks", metadata.tasks)
            config.setdefault("discrete_map", metadata.discrete_map)

        result = NestedDict()
        for name in train_splits + other_splits:
            source = sources[name]
            is_train = name in train_splits
            options = config | {"nan_process": "ignore"} if name in tables else config
            result[name] = DATASETS.build(
                tables.get(name, source if local else root),
                split=name if local else source,
                train=is_train,
                ratio=ratio if is_train else None,
                tokenizer=self.tokenizer,
                **options,
            )
            if is_train and len(train_splits) == 1:
                config.setdefault("tasks", result[name].tasks)
                config.setdefault("discrete_map", result[name].discrete_map)
        if train_splits:
            self.config.data.update(tasks=config["tasks"], discrete_map=config["discrete_map"])
        return result

    @staticmethod
    def _local_splits(root: str) -> dict[str, str]:
        sources = {}
        for split, files in DataFilesDict.from_local_or_remote(get_data_patterns(root), root).items():
            for index, path in enumerate(files):
                name = str(split) if len(files) == 1 else f"{split}-{index:05d}-of-{len(files):05d}"
                sources[name] = path
        return sources

    @staticmethod
    def _as_list(value: Any) -> list:
        if isinstance(value, Tensor):
            value = value.detach().cpu()
            if value.ndim > 1 and value.shape[-1] == 1:
                value = value.squeeze(-1)
            return value.tolist()
        if isinstance(value, list):
            return value
        return [value]

    @staticmethod
    def collate_fn(batch: Any) -> Any:
        return no_collate(batch)
