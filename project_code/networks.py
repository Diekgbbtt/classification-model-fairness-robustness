import re
from typing import List, Optional, Tuple

import torch
import torch.nn as nn


class MinMax(nn.Module):
    """GroupSort with groups of size 2: each consecutive pair (a, b) becomes (max(a, b), min(a, b))."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pairs = x.unflatten(-1, (-1, 2))
        return torch.stack([pairs.max(-1).values, pairs.min(-1).values], dim=-1).flatten(-2)


class Abs(nn.Module):
    """Elementwise absolute value."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.abs()


class ResidualBlock(nn.Module):
    """Computes x + path(x)."""

    def __init__(self, path: nn.Sequential) -> None:
        super().__init__()
        self.path = path

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.path(x)


ACTIVATIONS = {
    "relu": nn.ReLU,
    "relu6": nn.ReLU6,
    "abs": Abs,
    "minmax": MinMax,
    "silu": nn.SiLU,
    "gelu": lambda: nn.GELU(approximate="tanh"),
    "identity": None,
}
MODIFIERS = {"bn", "res"}
SKIP = re.compile(r"res(\d+)to(\d+)")


def MLP(
    dims: List[int],
    act: str,
    batch_norm: bool = False,
    residual: bool = False,
    skip: Optional[Tuple[int, int]] = None,
) -> nn.Sequential:
    """
    Create a multi-layer perceptron with the given dimensions and activation function.
    """
    assert len(dims) > 1, "At least two dimensions are required to create MLP"
    if act not in ACTIVATIONS:
        raise NotImplementedError(f"Activation function {act} not implemented")
    layers: List[nn.Module] = []
    ends = [0]  
    for in_dim, out_dim in zip(dims[:-2], dims[1:-1]):
        if act == "minmax" and out_dim % 2 != 0:
            raise ValueError(f"minmax needs even hidden widths, got {out_dim}")
        block: List[nn.Module] = [nn.Linear(in_dim, out_dim)]
        if batch_norm:
            block.append(nn.BatchNorm1d(out_dim))
        if ACTIVATIONS[act] is not None:
            block.append(ACTIVATIONS[act]())
        if residual and in_dim == out_dim:
            layers.append(ResidualBlock(nn.Sequential(*block)))
        else:
            layers.extend(block)
        ends.append(len(layers))
    if skip is not None:
        a, b = skip
        if not 1 <= a < b <= len(dims) - 2 or dims[a] != dims[b]:
            raise ValueError(f"Skip res{a}to{b} needs 1 <= a < b <= {len(dims) - 2}, equal widths")
        layers[ends[a] : ends[b]] = [ResidualBlock(nn.Sequential(*layers[ends[a] : ends[b]]))]
    layers.append(nn.Linear(dims[-2], dims[-1]))
    return nn.Sequential(*layers)


def get_network(
    name: str,
    in_dim: int = 28,
    num_class: int = -1,
    weight_path: str = "",
    device: str = "cpu",
    train: bool = False,
) -> nn.Sequential:
    """Get network with specific architecture in eval mode.

    Args:
        name (str): Network architecture descriptor of the form
            <act>[-bn][-res][-res<a>to<b>]_<h1>_..._<hn>, e.g. relu_100_50, minmax-bn-res_64_64_64
            or relu-res1to4_50_50_50_50_50 (hidden layer 1's output added to hidden layer 4's).
        in_dim (int, optional): Input dimension. Defaults to 28.
        num_class (int, optional): Number of output classes. Defaults to 10.
        weight_path (str, optional): Path to load model weights from. Defaults to "".
        device (str, optional): Device to load model on. Defaults to "cpu".

    Returns:
        nn.Sequential: Resulting model
    """

    head, *dim_parts = name.split("_")
    act, *modifiers = head.split("-")
    if act not in ACTIVATIONS:
        raise NotImplementedError(f"Network {name} not implemented. Use format e.g. relu_100_50")
    skips = [tuple(int(g) for g in m.groups()) for m in map(SKIP.fullmatch, modifiers) if m]
    unknown = {m for m in modifiers if not SKIP.fullmatch(m)} - MODIFIERS
    if len(skips) > 1:
        unknown.update(f"res{a}to{b}" for a, b in skips[1:])
    if unknown:
        raise ValueError(f"Unknown modifiers {sorted(unknown)} in network name {name!r}")
    try:
        hidden_dims = [int(d) for d in dim_parts]
    except ValueError:
        raise ValueError(f"Invalid dynamic MLP network name: {name!r}")

    dims = [in_dim] + hidden_dims
    if num_class > 0:
        dims.append(num_class)
    else:
        dims.append(dims[-1])  # Default to last hidden layer size if not specified -> gives a last linear
    model: Optional[nn.Sequential] = nn.Sequential(
        nn.Flatten(),
        *MLP(
            dims,
            act,
            batch_norm="bn" in modifiers,
            residual="res" in modifiers,
            skip=skips[0] if skips else None,
        ),
    )

    if len(weight_path) > 0:
        model.load_state_dict(torch.load(weight_path, map_location="cpu", weights_only=True))

    model.to(device)
    if not train:
        model.eval()
    else:
        model.train()

    return model
