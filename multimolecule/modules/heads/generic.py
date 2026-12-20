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

from typing import TYPE_CHECKING, Tuple

import torch
from danling import NestedTensor
from torch import Tensor, nn
from transformers.activations import ACT2FN

from ..criterions import CRITERIONS
from ..functional import compute_loss
from .config import HeadConfig
from .output import HeadOutput
from .transform import HEAD_TRANSFORMS_HF

if TYPE_CHECKING:
    from multimolecule.models import PreTrainedConfig


class BasePredictionHead(nn.Module):
    r"""
    Shared configuration and sequence masking for prediction heads.

    Args:
        config: Model configuration.
        head_config: Head settings. Defaults to `config.head`.
    """

    config: HeadConfig
    r"""The configuration object for the head."""

    num_labels: int
    r"""Number of labels for the head."""

    output_name: str | None
    r"""Default model output field."""

    require_attentions: bool = False
    r"""Whether the head requires attentions from the model."""

    bos_token_id: int | None = None
    r"""The ID of the beginning-of-sequence token. Usually is an alias of `cls_token_id`."""

    pad_token_id: int | None = None
    r"""The ID of the padding token."""

    eos_token_id: int | None = None
    r"""The ID of the end-of-sequence token. In rare cases, it is an alias of `sep_token_id`."""

    loss_weight: float | None = None
    r"""Loss multiplier. `None` leaves the loss unchanged."""

    criterion: nn.Module

    def __init__(self, config: PreTrainedConfig, head_config: HeadConfig | None = None):
        super().__init__()
        if head_config is None:
            head_config = config.head or HeadConfig(num_labels=config.num_labels)
        if not isinstance(head_config, HeadConfig):
            head_config = HeadConfig(head_config)
        if not head_config.num_labels:
            head_config.num_labels = config.num_labels
        if not head_config.hidden_size:
            head_config.hidden_size = config.hidden_size
        if not head_config.problem_type:
            head_config.problem_type = config.problem_type
        self.config = head_config
        self.loss_weight = head_config.loss_weight
        self.bos_token_id = getattr(config, "bos_token_id", getattr(config, "cls_token_id", None))
        self.eos_token_id = getattr(config, "eos_token_id", None)
        self.pad_token_id = getattr(config, "pad_token_id", None)
        self.num_labels = self.config.num_labels  # type: ignore[assignment]
        if getattr(self.config, "output_name", None) is not None:
            self.output_name = self.config.output_name

    def _output(self, logits: Tensor, labels: Tensor | None) -> HeadOutput:
        if isinstance(labels, NestedTensor) and not isinstance(logits, NestedTensor):
            logits = labels.nested_like(logits, strict=False)
        return HeadOutput(logits, compute_loss(self.criterion, logits, labels, self.loss_weight))

    def get_attention_mask(self, input_ids: NestedTensor | Tensor) -> Tensor:
        r"""
        Return a `(batch_size, seq_length)` mask with 1 for valid tokens and 0 for padding.

        A `NestedTensor` supplies its own mask. For dense inputs, all tokens are valid if `pad_token_id` is unset.

        Examples:
            >>> import torch
            >>> from multimolecule.models.configuration_utils import PreTrainedConfig
            >>> from multimolecule.modules.heads.generic import BasePredictionHead
            >>> head = BasePredictionHead(PreTrainedConfig(num_labels=2, hidden_size=128))
            >>> input_ids = torch.tensor([[1, 2, 3, 0, 0], [4, 5, 0, 0, 0]])
            >>> mask = head.get_attention_mask(input_ids)
            >>> mask
            tensor([[1, 1, 1, 0, 0],
                    [1, 1, 0, 0, 0]], dtype=torch.int32)
        """
        if isinstance(input_ids, NestedTensor):
            return input_ids.mask
        if input_ids is None:
            raise ValueError(
                f"Unable to infer attention mask for {self.__class__.__name__}, because input_ids is None."
            )
        if self.pad_token_id is None:
            return torch.ones_like(input_ids, dtype=torch.int32)
        return input_ids.ne(self.pad_token_id).int()

    @staticmethod
    def _token_ids_tensor(input_ids: NestedTensor | Tensor | None) -> Tensor | None:
        if isinstance(input_ids, NestedTensor):
            return input_ids.tensor
        return input_ids

    def _has_leading_special_token(self, input_ids: NestedTensor | Tensor | None) -> bool:
        if self.bos_token_id is None:
            return False
        ids = self._token_ids_tensor(input_ids)
        if ids is None:
            return True
        return bool(ids[..., 0].eq(self.bos_token_id).all().item())

    def _has_eos_token(self, input_ids: NestedTensor | Tensor | None) -> bool:
        if self.eos_token_id is None:
            return False
        ids = self._token_ids_tensor(input_ids)
        if ids is None:
            return True
        return bool(ids.eq(self.eos_token_id).any(dim=-1).all().item())

    def remove_special_tokens(
        self, output: Tensor, attention_mask: Tensor | None = None, input_ids: NestedTensor | Tensor | None = None
    ) -> Tuple[Tensor, Tensor, Tensor]:
        r"""
        Remove sequence boundary tokens and mask padded output positions.

        Args:
            output: Token representations of shape `(batch_size, seq_length, hidden_size)`.
            attention_mask: Valid positions of shape `(batch_size, seq_length)`.
            input_ids: Token IDs used to locate boundary tokens. Without IDs, the last valid position
                identifies the end token.

        Returns:
            The trimmed output, attention mask and token IDs. Omitted masks and IDs remain `None`.

        Examples:
            >>> import torch
            >>> from multimolecule.models.configuration_utils import PreTrainedConfig
            >>> from multimolecule.modules.heads.generic import BasePredictionHead
            >>> head = BasePredictionHead(PreTrainedConfig(num_labels=2, hidden_size=4))
            >>> output = torch.randn(1, 6, 4)
            >>> attention_mask = torch.tensor([[1, 1, 1, 1, 0, 0]])
            >>> input_ids = torch.tensor([[1, 10, 20, 2, 0, 0]])
            >>> new_out, new_mask, new_ids = head.remove_special_tokens(output, attention_mask, input_ids)
            >>> output.shape[1], new_out.shape[1]
            (6, 4)
            >>> new_mask
            tensor([[1, 1, 0, 0]])
        """
        if self._has_leading_special_token(input_ids):
            output = output[..., 1:, :]
            if attention_mask is not None:
                attention_mask = attention_mask[..., 1:]
            if input_ids is not None:
                input_ids = input_ids[..., 1:]
        if self._has_eos_token(input_ids):
            if input_ids is not None:
                eos_mask = input_ids.ne(self.eos_token_id).to(output.device)
                input_ids = input_ids.masked_fill(~eos_mask, self.pad_token_id or 0)
                if isinstance(eos_mask, NestedTensor) and not isinstance(output, NestedTensor):
                    eos_mask = eos_mask.tensor
                input_ids = input_ids[..., :-1]
            elif attention_mask is not None:
                last_valid_indices = attention_mask.sum(dim=-1) - 1
                seq_length = attention_mask.size(-1)
                eos_mask = torch.arange(seq_length, device=output.device) != last_valid_indices.unsqueeze(1)
            else:
                raise ValueError("Unable to remove EOS tokens because input_ids and attention_mask are both None")
            output = (output * eos_mask.unsqueeze(-1))[..., :-1, :]
            if attention_mask is not None:
                if isinstance(eos_mask, NestedTensor):
                    eos_mask = eos_mask.tensor
                attention_mask = (attention_mask * eos_mask)[..., :-1]
        if attention_mask is not None and not isinstance(output, NestedTensor):
            output = output * attention_mask.unsqueeze(-1)
        return output, attention_mask, input_ids

    def remove_special_tokens_2d(
        self, output: Tensor, attention_mask: Tensor | None = None, input_ids: NestedTensor | Tensor | None = None
    ) -> Tuple[Tensor, Tensor, Tensor]:
        r"""
        Remove sequence boundary tokens from both axes of a pairwise prediction.

        Args:
            output: Pairwise scores of shape `(batch_size, seq_length, seq_length, channels)`.
            attention_mask: Valid positions of shape `(batch_size, seq_length)`.
            input_ids: Token IDs used to locate boundary tokens.

        Returns:
            The trimmed scores, pairwise mask and token IDs. A pair is valid when both tokens are valid.

        Examples:
            >>> import torch
            >>> from multimolecule.models.configuration_utils import PreTrainedConfig
            >>> from multimolecule.modules.heads.generic import BasePredictionHead
            >>> head = BasePredictionHead(PreTrainedConfig(num_labels=2, hidden_size=4))
            >>> output = torch.randn(1, 5, 5, 1)
            >>> input_ids = torch.tensor([[1, 10, 20, 2, 0]])
            >>> attention_mask = torch.tensor([[1, 1, 1, 1, 0]])
            >>> new_out, new_mask, new_ids = head.remove_special_tokens_2d(output, attention_mask, input_ids)
            >>> output.shape, new_out.shape
            (torch.Size([1, 5, 5, 1]), torch.Size([1, 3, 3, 1]))
            >>> new_mask.shape
            torch.Size([1, 3, 3])
        """
        if self._has_leading_special_token(input_ids):
            output = output[..., 1:, 1:, :]
            if attention_mask is not None:
                attention_mask = attention_mask[..., 1:]
            if input_ids is not None:
                input_ids = input_ids[..., 1:]
        if self._has_eos_token(input_ids):
            if input_ids is not None:
                eos_mask = input_ids.ne(self.eos_token_id).to(output.device)
                if isinstance(input_ids, Tensor):
                    input_ids = input_ids.masked_fill(~eos_mask, self.pad_token_id or 0)
                if isinstance(eos_mask, NestedTensor):
                    eos_mask = eos_mask.tensor
                input_ids = input_ids[..., :-1]
            elif attention_mask is not None:
                last_valid_indices = attention_mask.sum(dim=-1) - 1
                seq_length = attention_mask.size(-1)
                eos_mask = torch.arange(seq_length, device=output.device) != last_valid_indices.unsqueeze(1)
            else:
                raise ValueError("Unable to remove EOS tokens because input_ids and attention_mask are both None")
            if attention_mask is not None:
                attention_mask = (attention_mask * eos_mask)[..., :-1]
            eos_mask = eos_mask.unsqueeze(1) * eos_mask.unsqueeze(2)
            output = (output * eos_mask.unsqueeze(-1))[..., :-1, :-1, :]
        if attention_mask is not None:
            attention_mask = attention_mask.unsqueeze(1) * attention_mask.unsqueeze(2)
            output = output * attention_mask.unsqueeze(-1)
        return output, attention_mask, input_ids

    @staticmethod
    def symmetrize(x: Tensor) -> Tensor:
        r"""
        Make output symmetric by averaging the tensor with its transpose.

        Args:
            x: Input tensor of shape (batch_size, seq_length, seq_length, channels).

        Returns:
            Symmetric tensor with the same shape as input.

        Examples:
            >>> import torch
            >>> from multimolecule.modules.heads.generic import BasePredictionHead
            >>> x = torch.tensor([[[[1.0], [2.0]], [[3.0], [4.0]]]])
            >>> x.squeeze(-1)
            tensor([[[1., 2.],
                     [3., 4.]]])
            >>> symmetric = BasePredictionHead.symmetrize(x)
            >>> symmetric.squeeze(-1)
            tensor([[[1.0000, 2.5000],
                     [2.5000, 4.0000]]])
            >>> torch.allclose(symmetric, symmetric.transpose(1, 2))
            True
        """
        return (x + x.transpose(1, 2)) / 2

    @staticmethod
    def average_product_correct(x: Tensor) -> Tensor:
        r"""
        Apply average product correction (APC) to each contact map.

        Subtract `row_sum * column_sum / total_sum` independently for each sample and channel.

        Args:
            x: Contact scores of shape `(batch_size, seq_length, seq_length, channels)`.

        Returns:
            Corrected scores with the same shape as `x`.

        Examples:
            >>> import torch
            >>> from multimolecule.modules.heads.generic import BasePredictionHead
            >>> x = torch.tensor([[[[0.8, 0.6], [0.7, 0.5]], [[0.6, 0.4], [0.5, 0.3]]]])
            >>> x.squeeze(-1)
            tensor([[[[0.8000, 0.6000],
                      [0.7000, 0.5000]],
            <BLANKLINE>
                     [[0.6000, 0.4000],
                      [0.5000, 0.3000]]]])
            >>> corrected = BasePredictionHead.average_product_correct(x)
            >>> corrected.squeeze(-1)
            tensor([[[[-0.0077, -0.0111],
                      [ 0.0077,  0.0111]],
            <BLANKLINE>
                     [[ 0.0077,  0.0111],
                      [-0.0077, -0.0111]]]])
            >>> row_sums = corrected.sum(dim=2).squeeze()
            >>> col_sums = corrected.sum(dim=1).squeeze()
            >>> torch.allclose(row_sums, torch.tensor([[0.0, 0.0], [-0.0, -0.0]]), atol=1e-6)
            True
            >>> torch.allclose(col_sums, torch.tensor([[0.0, 0.0], [-0.0, -0.0]]), atol=1e-6)
            True
        """
        return x - x.sum(1, keepdims=True) * x.sum(2, keepdims=True) / x.sum((1, 2), keepdims=True)


class PredictionHead(BasePredictionHead):
    r"""
    Transform hidden states and project them to output labels.

    Args:
        config: Model configuration.
        head_config: Head settings. Defaults to `config.head`.
    """

    def __init__(self, config: PreTrainedConfig, head_config: HeadConfig | None = None):
        super().__init__(config, head_config)
        self.dropout = nn.Dropout(self.config.dropout)
        self.transform = HEAD_TRANSFORMS_HF.build(self.config)
        self.decoder = nn.Linear(self.config.hidden_size, self.num_labels, bias=self.config.bias)
        self.activation = ACT2FN[self.config.act] if self.config.act is not None else None
        self.criterion = CRITERIONS.build(self.config)

    def forward(self, embeddings: Tensor, labels: Tensor | None, **kwargs) -> HeadOutput:
        r"""
        Forward pass of the PredictionHead.

        Args:
            embeddings: The embeddings to be passed through the head.
            labels: The labels for the head.
        """
        output = self.dropout(embeddings)
        output = self.transform(output)
        output = self.decoder(output)
        if self.activation is not None:
            output = self.activation(output)
        return self._output(output, labels)
