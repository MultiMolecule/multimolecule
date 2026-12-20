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

from typing import Callable, List, Type

from danling import NestedTensor
from torch import Tensor, nn
from torch.nn import functional as F
from transformers.activations import ACT2FN

from ..layers import LayerNorm2d, SymmetricConv2d, SymmetricConvTranspose2d
from .registry import NETWORKS
from .resnet import BasicBlock, BottleneckBlock, _init_weights, conv1x1


@NETWORKS.register("unet")
class UNet(nn.Module):
    def __init__(
        self,
        num_layers: int,
        hidden_size: int,
        num_channels: int | None = None,
        num_labels: int = 1,
        block: Type[BasicBlock | BottleneckBlock] | str = "auto",
        projection: str = "conv",
        normalization: Callable[..., nn.Module] | None = None,
        activation: str = "relu",
        zero_init_residual: bool = True,
        symmetric: bool = False,
    ) -> None:
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}.")
        if num_layers % 2:
            raise ValueError(f"{self.__class__.__name__} requires an even number of layers, but got {num_layers}.")
        if projection not in ("conv", "pool"):
            raise ValueError(f"projection must be 'conv' or 'pool', got {projection!r}.")
        super().__init__()
        if isinstance(block, str):
            block = block.lower()
            if block == "auto":
                block = BasicBlock if num_layers < 6 else BottleneckBlock
            elif block in ("basic", "basicblock"):
                block = BasicBlock
            elif block in ("bottleneck", "bottleneckblock"):
                block = BottleneckBlock
            else:
                raise ValueError(f"Unable to resolve block type: {block}. Please use 'auto', 'basic', or 'bottleneck'.")
        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {hidden_size}.")
        if num_channels is None:
            num_channels = max(1, hidden_size // 8)
        if num_channels <= 0:
            raise ValueError(f"num_channels must be positive, got {num_channels}.")
        if normalization is None:
            normalization = LayerNorm2d

        self.projection = conv1x1(hidden_size, num_channels, symmetric=symmetric)
        self.norm = normalization(num_channels)
        self.activation = ACT2FN[activation]
        self.encoder = Encoder(
            num_layers // 2,
            num_channels,
            block=block,
            projection=projection,
            normalization=normalization,
            activation=activation,
            symmetric=symmetric,
        )
        self.decoder = Decoder(
            num_layers // 2,
            num_channels,
            block=block,
            projection=projection,
            normalization=normalization,
            activation=activation,
            symmetric=symmetric,
        )
        self.prediction = nn.Linear(num_channels, num_labels)
        self.nonlinearity = activation
        _init_weights(self, activation, zero_init_residual)

    def forward(self, x: Tensor) -> Tensor:
        x = self.projection(x.transpose(1, -1))
        x = self.norm(x)
        x = self.activation(x)
        x = self.decoder(self.encoder(x))
        x = self.prediction(x.transpose(1, -1))
        return x


class Encoder(nn.Module):
    def __init__(
        self,
        num_layers: int,
        num_channels: int,
        block: Type[BasicBlock | BottleneckBlock] = BottleneckBlock,
        normalization: Callable[..., nn.Module] | None = None,
        activation: str = "relu",
        projection: str = "conv",
        symmetric: bool = False,
    ):
        super().__init__()
        layers = []
        for _ in range(num_layers):
            layers.append(EncoderLayer(num_channels, block, normalization, activation, projection, symmetric=symmetric))
            num_channels *= 2
        self.layers = nn.ModuleList(layers)

    def forward(self, contact_map: Tensor) -> List[Tensor]:
        output = [contact_map]
        for layer in self.layers:
            contact_map = layer(contact_map)
            output.append(contact_map)
        return output


class EncoderLayer(nn.Module):
    def __init__(
        self,
        num_channels: int,
        block: Type[BasicBlock | BottleneckBlock] = BottleneckBlock,
        normalization: Callable[..., nn.Module] | None = None,
        activation: str = "relu",
        projection: str = "conv",
        symmetric: bool = False,
    ):
        super().__init__()
        if projection == "conv":
            Layer = SymmetricConv2d if symmetric else nn.Conv2d
            self.projection = Layer(num_channels, num_channels * 2, kernel_size=2, stride=2)
        else:
            self.projection = nn.Sequential(
                nn.MaxPool2d(kernel_size=2, stride=2),
                conv1x1(num_channels, num_channels * 2, symmetric=symmetric),
            )
        self.layer = block(
            num_channels * 2, stride=1, normalization=normalization, activation=activation, symmetric=symmetric
        )

    def forward(self, contact_map: Tensor) -> Tensor:
        return self.layer(self.projection(contact_map))


class Decoder(nn.Module):
    def __init__(
        self,
        num_layers: int,
        num_channels: int,
        block: Type[BasicBlock | BottleneckBlock] = BottleneckBlock,
        normalization: Callable[..., nn.Module] | None = None,
        activation: str = "relu",
        projection: str = "conv",
        symmetric: bool = False,
    ):
        super().__init__()
        layers = []
        num_channels = num_channels * 2**num_layers
        for _ in range(num_layers):
            layers.append(DecoderLayer(num_channels, block, normalization, activation, projection, symmetric=symmetric))
            num_channels //= 2
        self.layers = nn.ModuleList(layers)

    def forward(self, encoder_outputs: List[Tensor]) -> Tensor:
        output = encoder_outputs[-1]
        for layer, residual in zip(self.layers, encoder_outputs[-2::-1]):
            output = layer(output, residual)
        return output


class DecoderLayer(nn.Module):
    def __init__(
        self,
        num_channels: int,
        block: Type[BasicBlock | BottleneckBlock] = BottleneckBlock,
        normalization: Callable[..., nn.Module] | None = None,
        activation: str = "relu",
        projection: str = "conv",
        symmetric: bool = False,
    ):
        super().__init__()
        if projection == "conv":
            Layer = SymmetricConvTranspose2d if symmetric else nn.ConvTranspose2d
            self.projection = Layer(num_channels, num_channels // 2, kernel_size=2, stride=2)
        else:
            self.projection = nn.Sequential(
                conv1x1(num_channels, num_channels // 2, symmetric=symmetric),
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            )
        self.layer = block(
            num_channels // 2, stride=1, normalization=normalization, activation=activation, symmetric=symmetric
        )

    def forward(self, contact_map: Tensor, residual: Tensor) -> Tensor:
        contact_map = self.projection(contact_map)
        if isinstance(residual, NestedTensor):
            contact_map = NestedTensor(self._residual(c, r) for c, r in zip(contact_map.unbind(), residual.unbind()))
        else:
            contact_map = self._residual(contact_map, residual)
        return self.layer(contact_map)

    @staticmethod
    def _residual(contact_map: Tensor, residual: Tensor) -> Tensor:
        height = residual.shape[-2] - contact_map.shape[-2]
        width = residual.shape[-1] - contact_map.shape[-1]
        if height or width:
            contact_map = F.pad(contact_map, (0, width, 0, height))
        return contact_map + residual
