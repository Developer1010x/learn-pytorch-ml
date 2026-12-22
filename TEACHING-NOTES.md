# Teaching notes

Why the course is built as it is, and the questions that a learner or an interviewer may ask.
Every number in this file is printed in the chapter it refers to.

## Decisions for the whole course

**One source file per chapter.** Tutorials rot when the text, the notebook and the code are
three copies. Here `lesson.py` is the only file that a person edits. `learn build` runs it, puts
the output into the notebook, and renders the page from the notebook. `learn build --check`
compares the files without running anything. The tests run the code and compare the output.

**Why not Jupytext?** It would do the conversion. But the page also needs the output, and the
output needs a comparison with tolerance. That part had to be written anyway, and the parser is
short (`src/learn/lessons.py`). The cell markers are the same as in Jupytext, so editors that
know the format can run the cells.

**Why a tolerance?** Floating-point results differ a little between processors and library
versions. Text and whole numbers must match exactly. Decimal numbers may differ by 5% or 0.02.
A few cells are marked `loose`, because their output is random or can really be different on
another machine: only the number of lines is compared. The price: a change inside the tolerance is
not noticed.

**Learners work on a copy.** `learn check` copies the starter to `work/`, which Git ignores. So
the starters stay unsolved, CI can prove that they fail, and an update never destroys answers.

**The checks are tested too.** A check that accepts everything also "passes" the solution. So
`tests/test_wrong_answers.py` puts typical mistakes into the solutions and expects a refusal.

**Few dependencies.** The main install is PyTorch and NumPy. Keras, torchvision and Jupyter are
in separate groups. There is no plotting library: tables and small SVG figures are enough here.

**Small data, in the repository.** No account, no download that can disappear. The Boston
housing dataset is not used: it contains a variable about race that was built on a racist
assumption, and scikit-learn removed it for this reason.

## Chapter by chapter

### 1. Tensors

Strides come early because they explain three things at once: why a transpose is instant, why
`view` sometimes fails, and why writing to a slice changes the original.

- **What is the difference between `view` and `reshape`?** `view` never copies and raises an
  error if it cannot give a view. `reshape` copies when it must. Use `view` if you depend on
  shared memory.
- **Why does a transpose followed by `view` fail?** The strides `(1, 3)` with shape `(3, 2)` are
  not in reading order, so one new stride cannot describe the flat result.

### 2. Broadcasting

The `[n, 1]` minus `[n]` bug is shown with perfect predictions, because then the correct error is
0 and the wrong one is 2.5. Nobody can say "maybe the model is just bad".

- **What does a model learn with that bug?** Every prediction is compared with every target, so
  the best single answer is the mean of the targets.

### 3. Autograd

First a slope with two function calls, then autograd, then the same number by hand. The learner
sees that all three agree.

- **Why do gradients accumulate?** If a value is used twice, the chain rule adds both paths. It
  also lets you split a large batch into parts and add their gradients.
- **`no_grad` or `detach`?** `no_grad` is for a block of code, `detach` for one tensor.
- **What is the cost of backward?** Reverse mode gives the gradient of one output for all inputs
  in one pass. That fits training: one loss, many weights.

### 4. Gradient descent by hand

The loop is compared with the exact least-squares answer, so the learner knows that it is right.

- **Why does scaling help?** The slope for `w` is multiplied by the input. With inputs near 200,
  the curve is very steep for `w` and flat for `b`. No single learning rate fits both.
- **Is 0.39 kg good?** Always answering with the mean gives 0.80 kg. Without that comparison the
  number means nothing.

### 5. Logistic regression

"Softmax twice" was chosen because it hides so well: the loss falls, but it cannot go below 0.551
with three classes.

- **Why cross-entropy and not squared error?** It punishes confident wrong answers strongly, and
  its gradient for the logits is simply probabilities minus the one-hot label. With squared error
  after softmax, the gradient almost disappears when the model is very wrong.

### 6. Overfitting

This chapter is before neural networks on purpose. The leakage example uses coin flips, so any
result far from 0.5 must be wrong: selecting columns on all rows gives 0.78, and selecting them
on the training rows gives 0.48.

- **Why both a validation and a test set?** Choosing the best of many models on one set makes the
  score of the winner too good.
- **When would you use k-fold?** With little data. It costs k trainings, and preprocessing must be
  repeated inside each fold.

### 7. nn.Module

The Python list mistake shows what registration means better than a definition does.

- **Does `eval()` switch gradients off?** No. It changes layers such as dropout and BatchNorm.
  `no_grad` stops the recording. You usually want both.

### 8. Data loading

The same sorted data with and without shuffling: 0.24 against 0.92. The list of predicted digits
shows why.

- **When should you raise `num_workers`?** When the model waits for data. For small data in memory
  the extra processes only add cost.

### 9. MLP

- **Why does a network need a non-linear function?** Two linear layers equal one. Exercise 1 makes
  the learner compute that single layer.
- **Why is the test result lower than validation?** The test digits come from 13 other writers. The
  MLP has 0.976 on validation and 0.950 on new writers. The split decides what you measure.

### 10. CNN

- **Why fewer parameters and a better result?** 6,090 parameters against 9,610. The same kernel is
  used at every position. That is a true assumption about images.
- **Are CNNs independent of position?** Convolution moves the output when the input moves. The
  `Linear` layer at the end is not independent. With digits moved by one pixel the CNN falls to
  0.674 and the MLP to 0.515.

### 11. Embeddings

The course does not stop at 0.830 accuracy. It asks what the model uses, finds names and topics,
hides the names, and measures 0.772.

- **Is hiding names a complete test?** No. Topic words remain. A real test would use another book by
  each author. The chapter says so.
- **The sentences come from the same two books in training and validation. Is that a leak?** The
  rows are different, but both sets share names and topic, so the result is only valid for these
  two books. This is the same grouping problem as in chapter 9.

### 12. Attention

The task is made up on purpose: a plain mean cannot solve it, so the reason for attention is
visible. The mean stays below 0.4, and attention reaches 1.00.

- **Why divide by the square root of the size?** For random vectors the dot product has a variance
  that grows with the size. Large scores make softmax almost one-hot, and then gradients vanish.
- **Do attention weights explain a model?** Only with care. Here the model found another plan than
  the one we had in mind, and the chapter shows it.

### 13. Transfer learning

The first version of this chapter had only task B, and we expected transfer to win. It did not.
Instead of hiding that, the chapter now has both cases. Even or odd with 15 images: 0.982 for the
frozen backbone, 0.877 from scratch. For 7, 8 and 9, which the backbone never saw: 0.865 against
0.874, so no gain.

- **When does transfer fail?** When the pretrained features do not separate what your question
  needs, or when the new task is easy enough without them.
- **Why evaluation mode for a frozen backbone?** BatchNorm updates its running mean in training mode
  without any gradient.
- **Is the test set used too often here?** For a comparison of three methods in a lesson it is fine.
  In a project, choose the method on validation data.

### 14. Debugging

- **What do you check first when a model does not learn?** Data, first loss, one batch, gradients,
  learning rate. The order goes from cheap to expensive, and each step excludes a group of causes.
- **What does it mean if one batch cannot be overfitted?** The problem is in the code or the model,
  not in the amount of data.

### 15. Save and serve

- **Why `weights_only=True`, if it is already the default?** It has been the default since PyTorch
  2.6. Written down, it shows the intention, protects people with older versions, and stops
  somebody from removing it without thinking. The chapter shows a file that runs code, and the
  loader that refuses it.
- **Does it make any file safe?** No. It reduces the risk. Only load files from sources you trust, or
  use a format with no code in it, such as safetensors.
- **What is missing for production?** Encryption, login, rate limits, timeouts, logs, metrics,
  versioned models and a plan to go back. The standard-library server answers one request at a time.

### 16. Keras (optional)

Both models start from the same weights, so "it is the same mathematics" is checked and not only
claimed.

## Known weak points

- Learners can read the solutions. Hints come first, but nothing stops anyone.
- `learn check` runs the learner's code with no sandbox. It is their own code on their own machine.
- A check has no time limit. An endless loop must be stopped with Ctrl+C.
- The course has not been tried with a group of learners. The order and the exercises are based on
  judgement.
