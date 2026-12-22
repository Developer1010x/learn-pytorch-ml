# Capstone: train on your own data

Now you do it alone, with data that nobody prepared for you. Choose a table (CSV) or photos.
The two scripts here are complete and short. Run them first, then read them, then change them.
Every step in them comes from a chapter.

## Path A: a CSV file

```bash
uv run python capstone/csv_model.py train data/penguins.csv --target species
uv run python capstone/csv_model.py predict data/penguins.csv
```

Replace the file and the target column with your own. The first row must hold the column names.
Use `--ignore` for columns that the model must not use, such as an id, or a value that you only
know after the event you want to predict.

The script splits the data, scales numbers, turns text columns into 0/1 columns, trains with
early stopping, and compares the result with a simple baseline. If the target is a number with
more than 20 different values, it does regression.

## Path B: photos

```bash
uv sync --group vision
uv run --group vision python capstone/image_model.py train my_photos
uv run --group vision python capstone/image_model.py predict some_photo.jpg
```

Make one folder per class, with at least 10 photos in each. More is better:

```text
my_photos/
  ripe/    1.jpg  2.jpg  ...
  unripe/  1.jpg  2.jpg  ...
```

The first run downloads a ResNet-18 that was pretrained on photos (about 45 MB, from
`download.pytorch.org`). The script keeps it frozen and trains only a new last layer
(chapter 13). Then it lists every test photo that it got wrong. Look at those photos.

Before you publish a model that is based on pretrained weights, check the licence of the
weights and of the data that they were trained on.

## Checklist

**Before training**

- [ ] I can say in one sentence what goes in, what comes out, and who uses the answer.
- [ ] I am allowed to use this data. It has no private information that I do not need.
- [ ] I looked at 20 random examples and their labels myself.
- [ ] I counted the examples per class.
- [ ] I removed columns that contain the answer or are only known later (chapter 6).
- [ ] If there are many rows per person, place or day, whole groups stay in one set
      (chapter 9). The scripts here split **row by row**, so you must change `split` for this.

**During training**

- [ ] I wrote down the result of a simple baseline.
- [ ] The first loss is near log(number of classes) (chapter 14).
- [ ] The model can overfit one small batch (chapter 14).
- [ ] I compared training and validation loss (chapter 6).
- [ ] I changed one thing at a time and wrote down each result.

**After training**

- [ ] I used the test set once.
- [ ] I looked at the wrong answers and at the confusion matrix (chapter 5).
- [ ] I tested examples that are different: another camera, another month, another person.
- [ ] Scaling values and class names are saved with the weights (chapter 15).
- [ ] I wrote down what the model must **not** be used for.

If a wrong answer could harm somebody, for example in health, money or law, a course project is
not enough. Ask an expert in that field, and do not let the model decide alone.

## Exercises

1. Give `csv_model.py` a confusion matrix for classification.
2. Add a `--group` option that keeps all rows with the same value of a column in one set.
3. Fine-tune the last block of the ResNet with a small learning rate, and compare.
4. Put your model behind the HTTP server from chapter 15.

## Where to go next

- [tensorgrad](https://github.com/Developer1010x/tensorgrad): build your own autograd engine
- [gpt-from-scratch](https://github.com/Developer1010x/gpt-from-scratch): build a GPT
