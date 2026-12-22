import keras
import torch
from torch import nn

from learn.checker import check, close, same


@check(
    "Exercise 1: keras_mlp",
    "Start with keras.Input(shape=(sizes[0],)). Then add one Dense for each further size.",
    'Every Dense has activation="relu", except the last one.',
)
def mlp(work):
    for sizes in ([64, 32, 10], [5, 2], [8, 7, 6, 5]):
        model = work.keras_mlp(sizes)
        same(tuple(model.input_shape), (None, sizes[0]), "the input shape")
        got = [(layer.units, layer.activation.__name__) for layer in model.layers]
        expected = [(n, "relu") for n in sizes[1:-1]] + [(sizes[-1], "linear")]
        same(got, expected, f"the layers of keras_mlp({sizes})")


@check(
    "Exercise 2: copy_weights",
    "target.set_weights([kernel, bias]) wants NumPy arrays. One of them needs a transpose.",
    "source.weight.detach().numpy().T",
)
def copy(work):
    torch.manual_seed(0)
    source = nn.Linear(4, 4)  # square, so a missing transpose gives no shape error
    target = keras.layers.Dense(4)
    target.build((None, 4))
    work.copy_weights(source, target)
    x = torch.randn(3, 4)
    out = torch.tensor(keras.ops.convert_to_numpy(target(x.numpy())))
    close(out, source(x).detach(), "the output of the Keras layer")


@check(
    "Exercise 3: to_keras_images",
    "This is `permute` again, as in chapter 1.",
    "Channels are at position 1 and must go to the end.",
)
def layout(work):
    images = torch.arange(24).reshape(2, 3, 2, 2)
    expected = torch.stack([images[:, c] for c in range(3)], dim=3)
    close(work.to_keras_images(images), expected, "to_keras_images(images)")
