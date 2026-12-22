# learn-pytorch-ml

[![ci](https://github.com/Developer1010x/learn-pytorch-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/Developer1010x/learn-pytorch-ml/actions/workflows/ci.yml)

A hands-on course: from tensors, to PyTorch, to training real models on your own data. There
are 15 short chapters, one optional chapter and a final project. Each chapter has runnable
code, a common mistake that you see fail and then fix, and exercises that check themselves.

**Who it is for.** You know basic Python: functions, lists, loops and classes. You do not need
to know machine learning. School mathematics is enough. The language is kept simple for readers
whose first language is not English.

**What you need.** A normal laptop. Everything runs on the CPU. If you have an NVIDIA GPU or an
Apple computer, the code uses it. The data is included in the repository.

## Start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```bash
git clone https://github.com/Developer1010x/learn-pytorch-ml
cd learn-pytorch-ml
uv sync
uv run learn check 01
```

The last command creates `work/ch01.py` and tells you that 0 of 4 exercises pass. Now:

1. Read [chapter 1](chapters/01_tensors/README.md).
2. Write your answers in `work/ch01.py`.
3. Run `uv run learn check 01` again, until all exercises pass.

```text
$ uv run learn check 01
Chapter 01: Tensors: shape, dtype, device and strides
Checking work/ch01.py

PASS  Exercise 1: make_grid
WRONG Exercise 2: to_channels_first
      The shape is right, but the pixels are mixed up. That is what reshape does.
      Hint: This is a kind of transpose, so reshape gives mixed-up pixels.
TODO  Exercise 3: zero_first_row
      Hint: Make a copy first, then write to the copy.
```

| Command | What it does |
|---|---|
| `uv run learn list` | show all chapters |
| `uv run learn run 03` | run the code of chapter 3 |
| `uv run learn check 03` | check your exercises, with one hint for each problem |
| `uv run learn check 03 --hints` | show all hints |

Git ignores the `work/` folder, so you can update the course without losing your answers.
Solutions are in [`solutions/`](solutions/). Try first, and look later.

**Notebooks.** Each chapter also has a `lesson.ipynb` with the same content. Open it in your
editor, or run `uv run --group notebook jupyter lab`.

## Chapters

| | Chapter | The mistake you will see |
|---|---|---|
| 1 | [Tensors: shape, dtype, device, strides](chapters/01_tensors/README.md) | changing a view changes the original |
| 2 | [Broadcasting, indexing and einsum](chapters/02_broadcasting/README.md) | a wrong shape that gives no error |
| 3 | [Autograd](chapters/03_autograd/README.md) | gradients add up |
| 4 | [Gradient descent by hand](chapters/04_gradient_descent/README.md) | inputs that are not scaled |
| 5 | [Classification with logistic regression](chapters/05_logistic_regression/README.md) | softmax twice |
| 6 | [Overfitting: training, validation, test](chapters/06_overfitting/README.md) | data leakage |
| 7 | [nn.Module and the training loop](chapters/07_modules/README.md) | layers in a Python list |
| 8 | [Dataset and DataLoader](chapters/08_data_loading/README.md) | sorted data without shuffling |
| 9 | [Hidden layers: the MLP](chapters/09_mlp/README.md) | no activation function |
| 10 | [Convolutions](chapters/10_cnn/README.md) | the wrong size after the convolutions |
| 11 | [Embeddings](chapters/11_embeddings/README.md) | padding inside the mean |
| 12 | [A small attention model](chapters/12_attention/README.md) | softmax over the wrong dimension |
| 13 | [Transfer learning](chapters/13_transfer/README.md) | the optimizer still holds the old head |
| 14 | [When a model does not learn](chapters/14_debugging/README.md) | three broken programs to diagnose |
| 15 | [Save, load and serve](chapters/15_save_and_serve/README.md) | forgetting the scaling |
| 16 | [Optional: the same model in Keras](chapters/16_keras_optional/README.md) | forgetting `from_logits` |
| | [Capstone: your own CSV file or photos](capstone/README.md) | a checklist for real projects |

**Why this order?** Chapters 1 to 3 give you the tools. Chapters 4 and 5 train models with those
tools only, so that nothing is magic. Chapter 6, honest evaluation, comes **before** neural
networks, because every later result depends on it. Chapters 7 and 8 replace hand-written code
with the PyTorch helpers. Chapters 9 to 12 change only the model, while the training loop stays
the same. Chapters 13 to 15 are about real work: little data, bugs, and use by other people.

On one page: [glossary and cheat sheet](docs/CHEATSHEET.md).

## How the course is tested

- Every chapter has one source file, `lesson.py`. The page and the notebook are generated from
  it, and the printed output comes from a real run. CI fails if they do not match.
- CI runs every lesson again and compares the output. Small numeric differences between
  computers are allowed.
- CI proves that every solution passes and that every unsolved exercise fails.
- The checks also have to refuse typical wrong answers
  ([`tests/test_wrong_answers.py`](tests/test_wrong_answers.py)).

On an Apple laptop, with one CPU thread and other programs running, all 15 main lessons together
took 57 seconds and the full test run took 52 seconds.

```bash
uv run learn build          # run the lessons, write pages and notebooks again
uv run learn build --check  # only compare
uv run ruff check . && uv run ruff format --check .
uv run --group vision pytest
```

If you change a chapter, edit `lesson.py` and run `uv run learn build` with the chapter number.

## Limitations

- The datasets are small, so that everything runs on a laptop. The accuracies here say little
  about large problems.
- Most comparisons use one random seed, or five in chapter 13. They show an effect. They are
  not a benchmark.
- There is no training on several GPUs, no mixed precision, no `torch.compile`, no
  reinforcement learning and no image generation.
- The web server in chapter 15 is for learning. It is not ready for the public internet.
- The pages were built on macOS (Apple silicon) with Python 3.12, PyTorch 2.16 and TensorFlow
  2.22. On other systems the last digits of some results can be different.
- Chapter 16 needs TensorFlow, a download of more than 200 MB. Its first start can take minutes.

Data sources and licences: [data/README.md](data/README.md). Why each chapter is built as it is,
with questions and answers: [TEACHING-NOTES.md](TEACHING-NOTES.md).

## Next steps

- [tensorgrad](https://github.com/Developer1010x/tensorgrad): build an autograd engine from scratch
- [gpt-from-scratch](https://github.com/Developer1010x/gpt-from-scratch): build a GPT from scratch

## Licence

The code and text are MIT, see [LICENSE](LICENSE). The data has its own licences.
