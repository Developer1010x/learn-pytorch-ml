"""Chapter 16 exercises: Keras. Check with: uv run --group keras learn check 16"""

import keras
import torch
from torch import nn


def keras_mlp(sizes: list[int]) -> keras.Sequential:
    """Exercise 1 (easy).

    keras_mlp([64, 32, 10]) takes 64 inputs, has a Dense layer with 32 units and ReLU, and a
    Dense layer with 10 units and no activation. It must work for any number of sizes.
    """
    raise NotImplementedError


def copy_weights(source: nn.Linear, target: keras.layers.Dense) -> None:
    """Exercise 2 (medium).

    Copy weight and bias from a PyTorch layer to a Keras layer that is already built.
    """
    raise NotImplementedError


def to_keras_images(images: torch.Tensor) -> torch.Tensor:
    """Exercise 3 (medium).

    PyTorch images are (batch, channels, rows, columns). Return the same images as
    (batch, rows, columns, channels), the default of Keras with TensorFlow.
    """
    raise NotImplementedError
