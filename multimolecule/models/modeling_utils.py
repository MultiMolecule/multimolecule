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

from torch import Tensor
from transformers import initialization as init
from transformers.modeling_utils import PreTrainedModel as PreTrainedModel_

from multimolecule.modules import BasePredictionHead, Criterion, MaskedLMHead


class PreTrainedModel(PreTrainedModel_):
    """Base class for models with MultiMolecule prediction heads."""

    def initialize_weights(self) -> None:
        for head in self.children():
            if not isinstance(head, (BasePredictionHead, Criterion)) or getattr(head, "_is_hf_initialized", False):
                continue
            if isinstance(head, MaskedLMHead) and head.config.bias:
                init.zeros_(head.bias)
            criterion = head.criterion if isinstance(head, BasePredictionHead) else head
            loss = criterion.loss if isinstance(criterion, Criterion) else criterion
            for name, value in head.config.loss_options(dtype=self.dtype).items():
                if isinstance(value, Tensor):
                    init.copy_(getattr(loss, name), value)
        super().initialize_weights()
