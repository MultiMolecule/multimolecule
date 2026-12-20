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

from typing import Callable, Type

from torch import Tensor, nn
from transformers.activations import ACT2FN

from ..layers import LayerNorm2d, SymmetricConv2d
from .registry import NETWORKS


@NETWORKS.register("resnet")
class ResNet(nn.Module):
    def __init__(
        self,
        num_layers: int,
        hidden_size: int,
        num_channels: int | None = None,
        num_labels: int = 1,
        block: Type[BasicBlock | BottleneckBlock] | str = "auto",
        normalization: Callable[..., nn.Module] | None = None,
        activation: str = "relu",
        zero_init_residual: bool = True,
        symmetric: bool = False,
    ) -> None:
        super().__init__()
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}.")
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
        self.layers = nn.Sequential(
            *[
                block(num_channels, normalization=normalization, activation=activation, symmetric=symmetric)
                for _ in range(num_layers)
            ]
        )
        self.prediction = nn.Linear(num_channels, num_labels)
        self.nonlinearity = activation
        _init_weights(self, activation, zero_init_residual)

    def forward(self, x: Tensor) -> Tensor:
        x = self.projection(x.transpose(1, -1))
        x = self.norm(x)
        x = self.activation(x)
        x = self.layers(x)
        x = self.prediction(x.transpose(1, -1))
        return x


class BottleneckBlock(nn.Module):

    def __init__(
        self,
        in_channels: int,
        out_channels: int | None = None,
        hidden_channels: int | None = None,
        stride: int = 1,
        downsample: nn.Module | None = None,
        groups: int = 1,
        dilation: int = 1,
        normalization: Callable[..., nn.Module] | None = None,
        activation: str = "relu",
        symmetric: bool = False,
    ) -> None:
        super().__init__()
        if out_channels is None:
            out_channels = in_channels
        if hidden_channels is None:
            hidden_channels = max(1, max(out_channels, in_channels) // 4)
        if normalization is None:
            normalization = LayerNorm2d
        # Both self.conv2 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv1x1(in_channels, hidden_channels, symmetric=symmetric)
        self.norm1 = normalization(hidden_channels)
        self.conv2 = conv3x3(hidden_channels, hidden_channels, stride, groups, dilation, symmetric=symmetric)
        self.norm2 = normalization(hidden_channels)
        self.conv3 = conv1x1(hidden_channels, out_channels, symmetric=symmetric)
        self.norm3 = normalization(out_channels)
        self.activation = ACT2FN[activation]
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        identity = x

        out = self.conv1(x)
        out = self.norm1(out)
        out = self.activation(out)

        out = self.conv2(out)
        out = self.norm2(out)
        out = self.activation(out)

        out = self.conv3(out)
        out = self.norm3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.activation(out)

        return out


class BasicBlock(nn.Module):

    def __init__(
        self,
        in_channels: int,
        out_channels: int | None = None,
        hidden_channels: int | None = None,
        stride: int = 1,
        downsample: nn.Module | None = None,
        groups: int = 1,
        dilation: int = 1,
        normalization: Callable[..., nn.Module] | None = None,
        activation: str = "relu",
        symmetric: bool = False,
    ) -> None:
        super().__init__()
        if out_channels is None:
            out_channels = in_channels
        if hidden_channels is None:
            hidden_channels = max(1, max(out_channels, in_channels) // 4)
        if normalization is None:
            normalization = LayerNorm2d
        if dilation > 1:
            raise NotImplementedError(f"{self.__class__.__name__} does not support dilation > 1")
        if groups != 1:
            raise NotImplementedError(f"{self.__class__.__name__} only supports groups=1")
        # Both self.conv1 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv3x3(in_channels, hidden_channels, stride, symmetric=symmetric)
        self.norm1 = normalization(hidden_channels)
        self.activation = ACT2FN[activation]
        self.conv2 = conv3x3(hidden_channels, out_channels, symmetric=symmetric)
        self.norm2 = normalization(out_channels)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        identity = x

        out = self.conv1(x)
        out = self.norm1(out)
        out = self.activation(out)

        out = self.conv2(out)
        out = self.norm2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.activation(out)

        return out


def _init_weights(model: nn.Module, activation: str, zero_init_residual: bool) -> None:
    nonlinearity = activation if activation in ("relu", "leaky_relu", "tanh", "selu") else "relu"
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity=nonlinearity)
        elif zero_init_residual and isinstance(module, (BasicBlock, BottleneckBlock)):
            norm = module.norm3 if isinstance(module, BottleneckBlock) else module.norm2
            weight = getattr(norm, "weight", None)
            if weight is not None:
                nn.init.zeros_(weight)


def conv1x1(
    in_channels: int, out_channels: int, stride: int = 1, bias: bool = False, symmetric: bool = False
) -> nn.Conv2d:
    """1x1 convolution"""
    Layer = SymmetricConv2d if symmetric else nn.Conv2d
    return Layer(in_channels, out_channels, kernel_size=1, stride=stride, bias=bias)


def conv3x3(
    in_channels: int,
    out_channels: int,
    stride: int = 1,
    groups: int = 1,
    dilation: int = 1,
    bias: bool = False,
    symmetric: bool = False,
) -> nn.Conv2d:
    """3x3 convolution with padding"""
    Layer = SymmetricConv2d if symmetric else nn.Conv2d
    return Layer(
        in_channels,
        out_channels,
        kernel_size=3,
        stride=stride,
        padding=dilation,
        groups=groups,
        bias=bias,
        dilation=dilation,
    )
