"""Solutions for chapter 16."""

import keras
import torch
from torch import nn


def keras_mlp(sizes: list[int]) -> keras.Sequential:
    model = keras.Sequential([keras.Input(shape=(sizes[0],))])
    for units in sizes[1:-1]:
        model.add(keras.layers.Dense(units, activation="relu"))
    model.add(keras.layers.Dense(sizes[-1]))
    return model


def copy_weights(source: nn.Linear, target: keras.layers.Dense) -> None:
    target.set_weights([source.weight.detach().numpy().T, source.bias.detach().numpy()])


def to_keras_images(images: torch.Tensor) -> torch.Tensor:
    return images.permute(0, 2, 3, 1)
