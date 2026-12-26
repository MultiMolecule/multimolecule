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


from transformers import (
    AutoBackbone,
    AutoConfig,
    AutoModel,
    AutoModelForMaskedLM,
    AutoModelForPreTraining,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
)

from multimolecule.tokenisers import ProteinTokenizer

from ..modeling_auto import (
    AutoModelForContactPrediction,
    AutoModelForSequencePrediction,
    AutoModelForTokenPrediction,
)
from .configuration_esm2 import Esm2Config
from .modeling_esm2 import (
    Esm2ForContactPrediction,
    Esm2ForMaskedLM,
    Esm2ForPreTraining,
    Esm2ForPreTrainingOutput,
    Esm2ForSequencePrediction,
    Esm2ForTokenPrediction,
    Esm2Model,
    Esm2PreTrainedModel,
)

__all__ = [
    "ProteinTokenizer",
    "Esm2Config",
    "Esm2Model",
    "Esm2PreTrainedModel",
    "Esm2ForContactPrediction",
    "Esm2ForSequencePrediction",
    "Esm2ForTokenPrediction",
    "Esm2ForMaskedLM",
    "Esm2ForPreTraining",
    "Esm2ForPreTrainingOutput",
]

AutoConfig.register("esm2", Esm2Config, exist_ok=True)
AutoBackbone.register(Esm2Config, Esm2Model)
AutoModel.register(Esm2Config, Esm2Model)
AutoModelForContactPrediction.register(Esm2Config, Esm2ForContactPrediction)
AutoModelForSequencePrediction.register(Esm2Config, Esm2ForSequencePrediction)
AutoModelForSequenceClassification.register(Esm2Config, Esm2ForSequencePrediction)
AutoModelForTokenPrediction.register(Esm2Config, Esm2ForTokenPrediction)
AutoModelForTokenClassification.register(Esm2Config, Esm2ForTokenPrediction)
AutoModelForMaskedLM.register(Esm2Config, Esm2ForMaskedLM)
AutoModelForPreTraining.register(Esm2Config, Esm2ForPreTraining)
AutoTokenizer.register(Esm2Config, ProteinTokenizer)
