# Detect objects in one image with native OA inference

Run the fixed 416×416 Tiny YOLOv3 network from an OA model artifact. The
example prints zero-based COCO class IDs, confidence scores, and corner
coordinates in pixels of the original image.

## Run in Rust

From the OASDK root, download the checkpoint and sample image. Pass an output
directory to save both figures.

```sh
python3 tool/oasdk fetch object-detection
assets=var/tutorials/object_detection
cargo run --release --example tu_object_detection -- --convert "$assets/yolov3-tiny.weights" "$assets/yolov3-tiny.oam"
cargo run --release --example tu_object_detection -- "$assets/yolov3-tiny.oam" "$assets/dog.jpg" detection-output
```

The download command uses Python 3.11 or later and `curl`. It reuses both files
when their SHA-256 digests match. Convert once, then reuse the local `.oam`.
Conversion and inference use an OA Vulkan runtime.

Omit the output directory to print detections only. The figures below were
generated on Intel Iris Xe with Mesa 26.3.1.

## 1. Load and inspect the inputs

The checkpoint is Joseph Redmon’s original pretrained Darknet **YOLOv3-tiny
COCO** release. Darknet supplies the learned weights. The SDK supplies the
native forward pass and does no training in this example.
[Darknet release and model table](https://pjreddie.com/darknet/yolo/)

| File | SHA-256 |
| --- | --- |
| `yolov3-tiny.weights` | `dccea06f59b781ec1234ddf8d1e94b9519a97f4245748a7d4db75d5b7080a42c` |
| `dog.jpg` | `5a9522051c3cec2bbd2f6323fccba32e8fbf3ddcc2b3e2fd46b04c720bc6f866` |

OA decodes the image to normalized NCHW RGB. An affine warp reproduces
Darknet’s endpoint-aligned bilinear resize. Gray letterboxing gives a
`[1, 3, 416, 416]` input while preserving the original aspect ratio.

## 2. Run the native Tiny YOLOv3 model

`oasdk::ml::nn::YoloV3Tiny` registers OA convolution layers and batch
normalization. The converter stores weights and running statistics in the
native `.oam` file. Inference restores that artifact in evaluation mode.
The topology and anchor order follow the
[original configuration](https://github.com/pjreddie/darknet/blob/master/cfg/yolov3-tiny.cfg).

```rust
let detector = YoloV3Tiny::load_model_on(&runtime, model_path)?;
let [coarse, fine] = detector.forward_heads(&input)?;
assert_eq!(coarse.shape(), &[1, 255, 13, 13]);
assert_eq!(fine.shape(), &[1, 255, 26, 26]);
```

Both heads stay on the GPU until the tutorial reads them to decode candidates.
The same model instance can process more images without reloading weights.

## 3. Decode boxes and remove overlaps

Each head predicts box offsets, objectness, and 80 class scores for three
anchors per cell. The tutorial reads the logits, multiplies objectness by
each class probability, and keeps scores of at least `0.25`. It uploads
center-format boxes, scores, and class IDs to `oa::vision::nms`. NMS
suppresses same-class overlaps at IoU `0.45`. Selected boxes are mapped back
to the original image as pixel corners. IDs index the
[Darknet COCO class list](https://github.com/pjreddie/darknet/blob/master/data/coco.names).

## 4. Visualize the detections

`detections.png` draws the selected boxes on the original image with class
names and confidence scores. OA's `CvFrame` composites these diagnostic
overlays on the CPU. Labels for classes sharing identical coordinates are
grouped on the image so they stay readable.

![Dog, bicycle, and car/truck detections drawn on the Darknet sample image](asset/detections.png)

`confidence.png` uses `oa::plot::Figure` to plot one bar per retained class
prediction, ordered by score. The four drawn boxes yield six bars because the
two overlapping vehicle boxes each retained both car and truck scores.

![Bar chart of the six retained confidence scores](asset/confidence.png)

## 5. Compare with Darknet

From a built Darknet checkout, run:

```sh
./darknet detector test cfg/coco.data cfg/yolov3-tiny.cfg \
  /path/to/yolov3-tiny.weights /path/to/dog.jpg -thresh 0.25
```

The reference reports a dog, a bicycle, and car/truck candidates. NMS is
class-aware, so the same region can retain both a car and a truck prediction.
The OA run on Intel Iris Xe with Mesa 26.3.1 found the same six detections
as the Darknet CPU reference. The largest confidence difference was 0.0025
and the largest box-corner difference was 0.2 pixels.

## Reuse the pretrained features

Create fresh output layers for a different label set with
`with_new_heads_on`. The new model copies the pretrained feature weights and
running statistics and enables gradients for its two output layers. After
training the heads, call `fine_tune_last_backbone` and construct a new optimizer
over the enabled parameters at a lower learning rate. Both stages keep the
running batch-normalization statistics fixed.

```rust
let pretrained = YoloV3Tiny::load_model_on(&runtime, model_path)?;
let detector = pretrained.with_new_heads_on(&runtime, 2, 42)?;
let trainable = detector.all_parameters()?.into_iter().filter(|p| p.requires_grad());
let mut optimizer = oa::ml::AdamW::new(trainable, 1e-3)?;
```

Actual detection training needs a box-labeled dataset, target assignment, and
a detection loss. The focused SDK regression uses a synthetic loss to check
which parameters update in each stage:

```sh
OA_YOLO_MODEL="$assets/yolov3-tiny.oam" cargo test --release --test oasdk \
  yolo_transfer_enables_only_the_selected_parameters -- --ignored
```
