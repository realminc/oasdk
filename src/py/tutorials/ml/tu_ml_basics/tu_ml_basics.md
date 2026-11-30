# Fit a linear regression model in Python

Train one `Linear` layer to learn `y = 2x + 1` from five samples. The last
batch has one sample, giving the tutorial a check for partial-batch handling.

## Run

Install the native package from the sibling OA checkout in an activated
virtual environment, then run the tutorial from the OA SDK root.

```sh
(cd ../oa-dev && maturin develop --release)
python src/py/tutorials/ml/tu_ml_basics/tu_ml_basics.py
```

To select a particular Vulkan device, append `--device INDEX`.

## Fit and evaluate

Build a sequence of `(input, target)` batches, then choose a model, optimizer,
loss, and whichever callbacks you want. This example reports a training
summary and evaluates the same five samples before and after fitting.

```python
initial = oa.ml.Training.evaluate(model.forward, batches, oa.ml.loss.mse)

training = oa.ml.Training(optimizer, runtime=runtime)
training.add_callback(oa.ml.SummaryCallback())
history = training.fit(model, batches, oa.ml.loss.mse, epochs=EPOCHS)

evaluation = oa.ml.Training.evaluate(model.forward, batches, oa.ml.loss.mse)
```

`fit` owns the gradient tape, backward pass, optimizer update, and lifecycle
callbacks. Each epoch in `history.epochs` includes sample-weighted loss and
sample count. `evaluate` accepts a prediction callable. For a model with
training-sensitive layers, enter evaluation mode before passing its forward
method. To author the forward/loss step yourself, use `fit_with`. The manual
regression example shows how to own the entire update loop.

[Runnable tutorial](tu_ml_basics.py) ·
[Manual regression](../../../examples/ml/ex_ml_regression.py) ·
[Rust walkthrough](../../../../rs/tutorials/ml/tu_ml_basics/tu_ml_basics.md)
