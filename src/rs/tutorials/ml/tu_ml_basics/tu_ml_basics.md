# Fit a linear regression model in Rust

Train one `Linear` layer to learn `y = 2x + 1` from five samples. The last
batch has one sample, so the example also checks the reported sample count
and evaluates loss over an uneven split.

## Run

From the OA SDK root, with `oa-dev` as a sibling checkout:

```sh
cargo run --release --example tu_ml_basics
```

To select a particular Vulkan device, append `-- --device INDEX`.

## Fit and evaluate

Build a `MatrixDataset` and a `DataLoader` with batch size two. Create the
model and pass its recursive parameter list to AdamW. The same loader can be
used for initial evaluation, training, and final evaluation because each run
resets it.

```rust
let initial = Training::evaluate(&model, &mut loader, loss::mse)?;

let mut training = Training::new(&runtime, &mut optimizer, TrainingConfig::new())?;
training.add_callback(&mut summary);
let history = training.fit(&model, &mut loader, EPOCHS, loss::mse)?;

let evaluation = Training::evaluate(&model, &mut loader, loss::mse)?;
```

`fit` owns the tape, backward pass, update, and lifecycle callbacks. Its
history reports the loss and sample count for each epoch. The example checks
that every sample is counted and that the final predictions lie within 0.1
of the known line. For a custom forward or objective, use `fit_with`. The
manual regression example shows how to own every tape and update explicitly.

[Runnable tutorial](tu_ml_basics.rs) ·
[Manual regression](../../../examples/ml/ex_ml_regression.rs) ·
[Python walkthrough](../../../../py/tutorials/ml/tu_ml_basics/tu_ml_basics.md)
