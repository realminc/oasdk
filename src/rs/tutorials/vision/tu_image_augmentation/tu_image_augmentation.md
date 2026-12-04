# Train with image augmentation in Rust

Load flowers, preview random transforms, and train a small CNN. This follows
the dataset preprocessing and classification sections of the
[TensorFlow data augmentation tutorial](https://www.tensorflow.org/tutorials/images/data_augmentation).
The OA examples use Oxford Flowers 102 through OADS. TensorFlow’s walkthrough
uses the five-class TF Flowers pack.
[Oxford Flowers 102 dataset](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/)

## Run in Rust

From the OASDK root:

```sh
cargo run --release --example tu_image_augmentation
cargo run --release --example tu_image_augmentation -- var/tutorials/flowers-smoke 1 32
```

OADS downloads and verifies the pack on first use and reuses the cache on
later runs. The image archive is about 345 MB. Set `OA_DATA_DIR` to share a cache between the two languages.
The program defaults to five epochs. Pass an output directory, `0` epochs
for preview only, or an epoch count and a per-split limit for a smoke run.

## 1. Load and inspect flowers

OADS uses the official 1,020 training, 1,020 validation, and 6,149 test images.
Each photo has one label from the 102 categories. OA decodes one image at a
time to planar FP32 RGB and scales byte intensities into `[0, 1]`. Previewing
the first training row shows a passion flower.

## 2. Resize and compose random layers

The preview resizes to 180×180. The first tile is the evaluation view and the
remaining tiles are eight training views. Each training view samples
horizontal and vertical flips independently at probability 0.5 and a rotation
up to ±0.2 turns. Newly exposed pixels are black.

![Passion flower evaluation view followed by eight flipped and rotated views](asset/augmentation.png)

Rust composes reusable stages in a typed `AugmentationPipeline`. Supply one
training key per row. Pass `None` for evaluation.

```rust
let resize = AugmentationPipeline::new([
    Transform::Resize { width: 180, height: 180, interpolation: InterpolationMode::Bilinear },
])?;
let augment = AugmentationPipeline::new([
    Transform::RandomFlip { horizontal: 0.5, vertical: 0.5 },
    Transform::RandomRotation { turns: 0.2 },
])?;
let resized = resize.prepare_batch(&images, None)?;
let training = augment.prepare_batch(&resized, Some(&keys))?;
let evaluation = augment.prepare_batch(&resized, None)?;
```

## 3. Feed the training pipeline into a CNN

Training uses 48×48 images and batches of up to 16. The pipeline decodes each
photo, resizes it on the GPU, and concatenates the results into an NCHW batch.
The pipeline then augments the full batch with one Vulkan dispatch per active
geometric stage. The host samples six affine coefficients per image per
stage and uploads those coefficients. Image pixels stay on the GPU through
the classifier forward pass.
Class labels stay in the same row order. The model uses three convolution,
ReLU, and max-pooling blocks, followed by a 64-unit dense layer and 102 logits.
Adam updates the weights using sparse categorical cross-entropy.

```rust
let logits = model.forward(&input)?;
let error = loss::cross_entropy(&logits, &targets)?;
tape.backward(&error)?;
optimizer.step()?;
```

This example runs augmentation in the data pipeline before each forward pass.
It does not cache augmented images between epochs. The final PNG is an
explicit pixel readback for inspection. Metric reporting reads the loss and
logits.

## 4. Evaluate on held-out photos

Evaluation uses the same resize and pixel scale. It bypasses random geometry
for validation and test images. The program prints train and validation loss
and accuracy per epoch, then evaluates the test split once. A limited smoke
run checks model updates and reporting with a small subset. Both entry points
printed the same metrics and produced byte-identical figures on Intel Iris Xe.

```text
epoch 1: train loss 4.6263 accuracy 0.00% · validation loss 4.6196 accuracy 0.00%
test loss 4.5966 accuracy 0.00%
```

## 5. Apply individual image operations

Use the same OA image methods directly to inspect a flip, grayscale, or
brightness and contrast adjustment without invoking the classifier.

```rust
let mirrored = image.flip(true, false)?;
let gray = image.grayscale()?;
let brighter = image.brightness_contrast(0.1, 1.0)?;
```

The grid shows the resized input, horizontal flip, grayscale, brightness
adjustment, center crop, and quarter-turn rotation in reading order.

![Six direct image operations applied to the same flower](asset/image-operations.png)
