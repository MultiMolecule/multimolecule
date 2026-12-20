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

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any

import torch
from chanfig import FlatDict
from danling import NestedTensor
from torch import Tensor, nn
from torch.nn import functional as F

from .backbones import BACKBONES
from .backbones.sequence import _dense_input_ids
from .criterions import CRITERIONS, Criterion, CrossEntropyLoss
from .functional import scale_loss, unpad_sequences
from .heads import HEADS, BaseHeadConfig, BasePredictionHead, HeadConfig
from .necks import NECKS, BERTNeck
from .registry import MODELS

if TYPE_CHECKING:
    from transformers.models.auto.auto_factory import _BaseAutoModelClass

_DECAY_PATTERNS: list[str] = ["weight", "conv", "fc"]
_NO_DECAY_PATTERNS: list[str] = ["bias", "bn", "norm"]

_MONO_HEAD_TYPES: frozenset[str] = frozenset({"sequence", "token", "contact"})


class ModelBase(nn.Module, ABC):
    r"""
    Abstract base for all multimolecule models.

    Defines the contract that the runner expects: `forward` returns a per-task mapping (one
    [`HeadOutput`][multimolecule.modules.HeadOutput] per task), and `trainable_parameters` produces optimizer
    parameter groups with separate learning-rate scaling for the pretrained backbone.

    Subclass to expose new model topologies through [`MODELS`][multimolecule.modules.MODELS]; the runner
    discriminates models with `isinstance(model, ModelBase)` rather than against any concrete subclass.
    """

    decay_patterns: list[str] = _DECAY_PATTERNS
    no_decay_patterns: list[str] = _NO_DECAY_PATTERNS

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Mapping[str, Any]:
        r"""
        Run the model and return a per-task mapping of outputs.

        Returns:
            A mapping from task name to a `HeadOutput`-like object exposing `.loss` and `.logits`.
        """

    @abstractmethod
    def trainable_parameters(
        self,
        lr: float,
        weight_decay: float,
        pretrained_ratio: float = 1e-2,
    ) -> list[dict]:
        r"""
        Build parameter groups for the optimizer.

        Args:
            lr: Base learning rate for newly initialized parameters.
            weight_decay: Base weight decay for newly initialized parameters.
            pretrained_ratio: Multiplier applied to the backbone learning rate and weight decay.

        Returns:
            A list of parameter group dicts compatible with [`torch.optim.Optimizer`][torch.optim.Optimizer].
        """


def _make_param_groups(
    named_parameters: Iterable[tuple[str, nn.Parameter]],
    lr: float,
    weight_decay: float,
    lr_ratio: float = 1.0,
    decay_patterns: list[str] | None = None,
    no_decay_patterns: list[str] | None = None,
) -> list[dict]:
    decay_patterns = decay_patterns if decay_patterns is not None else _DECAY_PATTERNS
    no_decay_patterns = no_decay_patterns if no_decay_patterns is not None else _NO_DECAY_PATTERNS
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    for name, param in named_parameters:
        if not param.requires_grad:
            continue
        if any(w in name for w in decay_patterns):
            decay_params.append(param)
        elif any(b in name for b in no_decay_patterns):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    param_groups: list[dict] = []
    if decay_params:
        param_groups.append({"params": decay_params, "weight_decay": weight_decay * lr_ratio, "lr": lr * lr_ratio})
    if no_decay_params:
        param_groups.append({"params": no_decay_params, "weight_decay": 0.0, "lr": lr * lr_ratio})
    return param_groups


@MODELS.register("poly")
class PolyModel(ModelBase):
    r"""
    Compose a backbone, optional neck, and one head per task into a single trainable model.

    Use when the task graph involves multiple labels, extra non-sequence features, or a neck transform.
    For the single-task / single-input case, prefer [`MonoModel`][multimolecule.MonoModel].
    """

    def __init__(
        self,
        backbone: dict,
        heads: dict,
        neck: dict | None = None,
        max_length: int = 1024,
        truncation: bool = False,
        probing: bool = False,
    ):
        super().__init__()

        # Backbone
        self.backbone = BACKBONES.build(**backbone)
        backbone_config = self.backbone.config
        out_channels = self.backbone.out_channels

        # Neck
        if neck:
            options = {**neck, "embed_dim": out_channels}
            if neck.get("type") == "bert":
                options.setdefault("num_discrete", 0)
                options.setdefault("num_continuous", 0)
                options.update(
                    attention_heads=backbone_config.num_attention_heads, max_length=max_length, truncation=truncation
                )
            self.neck = NECKS.build(**options)
            out_channels = self.neck.out_channels
        else:
            self.neck = None

        # Heads
        self.heads = nn.ModuleDict()
        for name, head in heads.items():
            if head.get("hidden_size") is None:
                head = {**head, "hidden_size": out_channels}
            self.heads[name] = HEADS.build(backbone_config, head)
        if any(getattr(h, "require_attentions", False) for h in self.heads.values()):
            self.backbone.sequence.config.output_attentions = True

        if probing:
            for param in self.backbone.parameters():
                param.requires_grad = False

    def forward(
        self,
        sequence: NestedTensor | Tensor,
        discrete: Tensor | None = None,
        continuous: Tensor | None = None,
        dataset: str | None = None,
        attention_mask: Tensor | None = None,
        **labels: NestedTensor | Tensor,
    ) -> FlatDict:
        unknown = labels.keys() - self.heads.keys()
        if unknown:
            raise ValueError(f"Got labels for unknown tasks {sorted(unknown)}; known tasks are {list(self.heads)}.")
        ret = FlatDict()
        input_ids = sequence
        if isinstance(attention_mask, NestedTensor):
            attention_mask = attention_mask.tensor
        if attention_mask is not None and isinstance(sequence, NestedTensor):
            # Pre-encoded rows may include padding inside their stored lengths.
            sequence, mask = sequence.tensor_mask
            attention_mask = mask & attention_mask.bool()
        mask_kwargs = {"attention_mask": attention_mask} if attention_mask is not None else {}
        output, _ = self.backbone(sequence, discrete, continuous, **mask_kwargs)
        if self.neck is not None:
            neck_inputs = {
                "cls_token": output["pooler_output"],
                "all_tokens": output["last_hidden_state"],
                "discrete": discrete,
                "continuous": continuous,
            }
            if isinstance(self.neck, BERTNeck):
                if attention_mask is not None:
                    neck_inputs["attention_mask"] = attention_mask
                elif isinstance(sequence, NestedTensor):
                    neck_inputs["attention_mask"] = sequence.mask
                elif self.backbone.config.pad_token_id is not None:
                    neck_inputs["attention_mask"] = sequence.ne(self.backbone.config.pad_token_id)
            features = self.neck(**neck_inputs)
            output["pooler_output"] = features.cls_token
            output["last_hidden_state"] = features.all_tokens
        # Every configured head runs; labels are optional so unlabeled inference still returns predictions.
        for task, head in self.heads.items():
            ret[task] = head(output, input_ids=input_ids, labels=labels.get(task), **mask_kwargs)
        return ret

    def trainable_parameters(
        self,
        lr: float,
        weight_decay: float,
        pretrained_ratio: float = 1e-2,
        decay_patterns: list[str] | None = None,
        no_decay_patterns: list[str] | None = None,
    ) -> list[dict]:
        decay_patterns = decay_patterns if decay_patterns is not None else self.decay_patterns
        no_decay_patterns = no_decay_patterns if no_decay_patterns is not None else self.no_decay_patterns
        param_groups: list[dict] = []
        param_groups.extend(
            _make_param_groups(
                self.heads.named_parameters(),
                lr,
                weight_decay,
                decay_patterns=decay_patterns,
                no_decay_patterns=no_decay_patterns,
            )
        )
        if isinstance(self.backbone, nn.Module):
            param_groups.extend(
                _make_param_groups(
                    self.backbone.named_parameters(),
                    lr,
                    weight_decay,
                    lr_ratio=pretrained_ratio,
                    decay_patterns=decay_patterns,
                    no_decay_patterns=no_decay_patterns,
                )
            )
        if isinstance(self.neck, nn.Module):
            param_groups.extend(
                _make_param_groups(
                    self.neck.named_parameters(),
                    lr,
                    weight_decay,
                    decay_patterns=decay_patterns,
                    no_decay_patterns=no_decay_patterns,
                )
            )
        return param_groups


@MODELS.register("mono")
class MonoModel(ModelBase):
    r"""
    Single-task wrapper around a multimolecule `AutoModelFor*` prediction model.

    Use when the task graph is a single sequence-, token-, or contact-level prediction with no neck and a
    sequence-only backbone — i.e. when the underlying HF prediction model already does what `PolyModel`
    would assemble. Standalone checkpoints are compatible with the bare `AutoModelFor*` model.

    Args:
        backbone: Backbone configuration. Must contain a single `sequence` sub-dict whose `name` resolves to
            a Hugging Face model identifier.
        heads: Per-task head configuration; must contain exactly one entry whose `type` is `"sequence"`,
            `"token"`, or `"contact"`.
        neck: Must be unset; rejected if provided.
        probing: When `True`, freeze the encoder (`base_model`) parameters so only the head trains.
    """

    token_slice: slice | None = None

    def __init__(
        self,
        backbone: dict,
        heads: dict,
        neck: dict | None = None,
        max_length: int = 1024,  # noqa: ARG002 — accepted for API parity with PolyModel
        truncation: bool = False,  # noqa: ARG002
        probing: bool = False,
        **_: Any,
    ):
        super().__init__()
        if neck:
            raise ValueError("MonoModel does not support a neck; use PolyModel.")
        if len(heads) != 1:
            raise ValueError(f"MonoModel supports exactly one head, got {len(heads)}.")
        if set(backbone.keys()) != {"sequence"}:
            raise ValueError(f"MonoModel only supports a sequence-only backbone, got keys {sorted(backbone.keys())}.")

        self.task = next(iter(heads))
        head_config = BaseHeadConfig(next(iter(heads.values())))
        sequence_config = backbone["sequence"]
        pretrained_name = sequence_config.get("name")
        if not pretrained_name:
            raise ValueError("MonoModel requires `backbone.sequence.name` to be set.")

        if sequence_config.get("type") or sequence_config.get("dropout"):
            raise ValueError(
                "A separate encoder type or backbone dropout requires network.type='poly' and a new task head."
            )

        self.module = _build_module(
            _auto_classes_for(head_config.get("type")),
            pretrained_name,
            use_pretrained=sequence_config.get("use_pretrained", True),
            head_config=head_config,
        )
        if sequence_config.get("gradient_checkpoint"):
            self.module.activation_checkpointing_enable()

        from multimolecule.models.configuration_utils import PreTrainedConfig

        if head_config.get("loss"):
            head_config.loss = head_config.loss_options(dtype=self.module.dtype)
        self.dense_input = not isinstance(self.module.config, PreTrainedConfig)
        self.criterion = None
        if self.dense_input:
            self.head_config = HeadConfig(head_config)
            self.head_config.num_labels = self.module.config.num_labels
            if self.head_config.problem_type in CRITERIONS or self.head_config.get("criterion"):
                self.criterion = CRITERIONS.build(self.head_config)
            elif self.head_config.get("loss"):
                if self.head_config["type"].startswith("token"):
                    self.criterion = CrossEntropyLoss(self.head_config)
                else:
                    self.criterion = self._transformers_loss
            if isinstance(self.criterion, nn.Module):
                self.criterion.to(self.module.device, self.module.dtype)
        elif head_config.get("loss"):
            # Create task losses after loading so the checkpoint cannot replace their weights.
            for head in (self.module, *self.module.children()):
                if isinstance(head, BasePredictionHead) or isinstance(getattr(head, "criterion", None), Criterion):
                    criterion = head.criterion
                    criterion.config.loss = head_config["loss"]
                    head.criterion = type(criterion)(criterion.config).to(self.module.device, self.module.dtype)
        self.loss_weight = head_config.get("loss_weight")

        if probing:
            for param in self.module.base_model.parameters():
                param.requires_grad = False

    def _transformers_loss(self, logits: Tensor, labels: Tensor) -> Tensor:
        """Apply loss options to logits using Transformers' sequence classification rules."""
        options = {k: v.to(logits) if isinstance(v, Tensor) else v for k, v in self.head_config.loss.items()}
        config = self.module.config
        if config.problem_type is None:
            if config.num_labels == 1:
                config.problem_type = "regression"
            elif labels.dtype in (torch.long, torch.int):
                config.problem_type = "single_label_classification"
            else:
                config.problem_type = "multi_label_classification"
        if config.problem_type == "regression":
            return F.mse_loss(logits.reshape_as(labels), labels, **options)
        if config.problem_type == "multi_label_classification":
            return F.binary_cross_entropy_with_logits(logits, labels, **options)
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), **options)

    def forward(self, **inputs: Any) -> Mapping[str, Any]:
        labels = inputs.pop(self.task, None)
        if "input_ids" not in inputs and "sequence" in inputs:
            inputs["input_ids"] = inputs.pop("sequence")
        for unused in ("discrete", "continuous", "dataset"):
            inputs.pop(unused, None)
        if self.dense_input and inputs.get("input_ids") is not None:
            inputs["input_ids"] = _dense_input_ids(inputs["input_ids"], self.module, inputs)
        if labels is not None and self.criterion is None:
            if self.dense_input and isinstance(labels, NestedTensor):
                labels = labels.tensor.masked_fill(~labels.mask, -100)
            inputs["labels"] = labels
        output = self.module(**inputs)
        if self.token_slice is not None:
            logits = unpad_sequences(output[0], inputs["attention_mask"])[:, self.token_slice]
            if isinstance(output, tuple):
                output = (logits, *output[1:])
            else:
                output["logits"] = logits
        if labels is not None and self.dense_input:
            # Transformers returns loss first when given labels and logits first otherwise.
            if self.criterion is None:
                loss, logits = output[:2]
            else:
                logits = output[0]
                loss = self.criterion(logits, labels)
            loss = scale_loss(loss, logits, self.loss_weight)
            if isinstance(output, tuple):
                output = (loss, *output[1:]) if self.criterion is None else (loss, *output)
            else:
                output["loss"] = loss
                output.move_to_end("loss", last=False)
        return FlatDict({self.task: output})

    def trainable_parameters(
        self,
        lr: float,
        weight_decay: float,
        pretrained_ratio: float = 1e-2,
        decay_patterns: list[str] | None = None,
        no_decay_patterns: list[str] | None = None,
    ) -> list[dict]:
        decay_patterns = decay_patterns if decay_patterns is not None else self.decay_patterns
        no_decay_patterns = no_decay_patterns if no_decay_patterns is not None else self.no_decay_patterns
        backbone_param_ids = {id(p) for p in self.module.base_model.parameters()}
        backbone_named = ((n, p) for n, p in self.module.named_parameters() if id(p) in backbone_param_ids)
        head_named = ((n, p) for n, p in self.module.named_parameters() if id(p) not in backbone_param_ids)
        return _make_param_groups(
            head_named, lr, weight_decay, decay_patterns=decay_patterns, no_decay_patterns=no_decay_patterns
        ) + _make_param_groups(
            backbone_named,
            lr,
            weight_decay,
            lr_ratio=pretrained_ratio,
            decay_patterns=decay_patterns,
            no_decay_patterns=no_decay_patterns,
        )

    def state_dict(self, *args: Any, destination: Any = None, prefix: str = "", keep_vars: bool = False):
        return self.module.state_dict(*args, destination=destination, prefix=prefix, keep_vars=keep_vars)

    def _fqn_modifiers(self) -> dict[str, str]:
        """Tell PyTorch distributed checkpointing which child owns the bare model keys."""
        return {name: "module" for name, _ in self.module.named_children()}

    def _load_from_state_dict(self, state_dict, prefix, *args):
        # The checkpoint has bare model keys. PyTorch recurses through the registered child names.
        weights = {prefix + "module." + key[len(prefix) :]: value for key, value in state_dict.items()}
        state_dict.clear()
        state_dict.update(weights)
        # A separate loss belongs to the task configuration, not the bare model.
        if isinstance(self.criterion, nn.Module):
            self.criterion.state_dict(destination=state_dict, prefix=prefix + "criterion.")
        super()._load_from_state_dict(state_dict, prefix, *args)


def _auto_classes_for(level: str | None) -> list[type[_BaseAutoModelClass]]:
    """Resolve the candidate `AutoModelFor*` classes to try for a given head type/task level.

    Returns the multimolecule class first (preferred — matches multimolecule head semantics) followed by
    the HuggingFace stock equivalent when one exists, so backbones registered only with `transformers` (e.g.
    `bert-base-uncased`) still load through `MonoModel`.
    """
    if not level:
        raise ValueError("MonoModel requires the head config to specify a `type`.")
    # Tolerate richer head types like "contact.logits.linear" by taking the first component.
    head_kind = level.split(".", 1)[0]

    from transformers import AutoModelForSequenceClassification, AutoModelForTokenClassification

    from multimolecule.models.modeling_auto import (
        AutoModelForContactPrediction,
        AutoModelForRnaSecondaryStructurePrediction,
        AutoModelForSequencePrediction,
        AutoModelForTokenPrediction,
    )

    mapping: dict[str, list[type]] = {
        "sequence": [AutoModelForSequencePrediction, AutoModelForSequenceClassification],
        "token": [AutoModelForTokenPrediction, AutoModelForTokenClassification],
        "contact": [AutoModelForContactPrediction, AutoModelForRnaSecondaryStructurePrediction],
    }
    if head_kind not in mapping:
        raise ValueError(
            f"MonoModel does not support head type {level!r}; expected one of "
            f"{sorted(_MONO_HEAD_TYPES)} or use PolyModel."
        )
    return mapping[head_kind]


def _build_module(
    auto_classes: list[type[_BaseAutoModelClass]],
    pretrained_name: str,
    use_pretrained: bool,
    head_config: Mapping[str, Any],
) -> nn.Module:
    """Try each `AutoModelFor*` class in order; return the first one that loads `pretrained_name`."""
    from transformers import AutoConfig

    from multimolecule.models.configuration_utils import PreTrainedConfig

    config = AutoConfig.from_pretrained(pretrained_name)
    if head_config.get("num_labels") is not None:
        config.num_labels = head_config["num_labels"]
    if isinstance(config, PreTrainedConfig):
        # MultiMolecule task types belong to the native head. HF's problem_type has a different vocabulary.
        config.head = HeadConfig(
            config.head or {}, **{k: v for k, v in head_config.items() if v is not None and k != "loss"}
        )

    for cls in auto_classes:
        if type(config) in cls._model_mapping:
            if use_pretrained:
                return cls.from_pretrained(pretrained_name, config=config)
            return cls.from_config(config)
    raise ValueError(f"No prediction model registered for {type(config).__name__} and {head_config.get('type')}.")
