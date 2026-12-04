// Fixed 416x416 YOLOv3-tiny topology from pjreddie/darknet cfg/yolov3-tiny.cfg.
use std::path::Path;

mod figures;

use oa::image::{BorderMode, ImageFormat, InterpolationMode};
use oa::{Error, Matrix, Result, Runtime, image, vision};

use oasdk::ml::nn::YoloV3Tiny;

const SIDE: usize = YoloV3Tiny::INPUT_SIZE;
const CLASSES: usize = 80;
const THRESHOLD: f32 = 0.25;
const ANCHORS: [[f32; 2]; 6] = [
	[10., 14.],
	[23., 27.],
	[37., 58.],
	[81., 82.],
	[135., 169.],
	[344., 319.],
];

fn main() -> Result<()> {
	let args: Vec<_> = std::env::args_os().skip(1).collect();
	if let [flag, input, output] = args.as_slice()
		&& flag == "--convert"
	{
		return YoloV3Tiny::convert_darknet_on(&Runtime::current()?, input, output);
	}
	let [weights, input_path, rest @ ..] = args.as_slice() else {
		return Err(Error::invalid_argument(
			"usage: tu_object_detection <model.oam> <image> [output-dir] or --convert <yolov3-tiny.weights> <model.oam>",
		));
	};
	let output_dir = match rest {
		[] => None,
		[dir] => Some(Path::new(dir)),
		_ => {
			return Err(Error::invalid_argument(
				"expected at most one output directory",
			));
		}
	};
	let runtime = Runtime::current()?;
	let detector = YoloV3Tiny::load_model_on(&runtime, weights)?;
	if detector.classes() != CLASSES {
		return Err(Error::invalid_argument(
			"the tutorial expects a COCO detector with 80 classes",
		));
	}
	let input = image::decode_file_on(&runtime, input_path, ImageFormat::Rgb)?;
	let (width, height) = (input.width(), input.height());
	let longest = width.max(height) as u64;
	let resized_width = ((width as u64 * SIDE as u64 / longest) as u32).max(1);
	let resized_height = ((height as u64 * SIDE as u64 / longest) as u32).max(1);
	let horizontal = SIDE as u32 - resized_width;
	let vertical = SIDE as u32 - resized_height;
	// Darknet's bilinear resize maps the endpoints of each axis.
	let scale_x = (width - 1) as f32 / resized_width.saturating_sub(1).max(1) as f32;
	let scale_y = (height - 1) as f32 / resized_height.saturating_sub(1).max(1) as f32;
	let transform = Matrix::new_from_f32_on(&runtime, [2, 3], &[scale_x, 0., 0., 0., scale_y, 0.])?;
	let input = input
		.warp_affine(
			&transform,
			resized_width,
			resized_height,
			InterpolationMode::Bilinear,
			BorderMode::Replicate,
			0.,
		)?
		.pad(
			horizontal / 2,
			horizontal - horizontal / 2,
			vertical / 2,
			vertical - vertical / 2,
			BorderMode::Constant,
			0.5,
		)?
		.into_matrix();
	let heads = detector.forward_heads(&input)?;
	let mut boxes = Vec::new();
	let mut scores = Vec::new();
	let mut classes = Vec::new();
	for (head, anchors) in heads.iter().zip([&ANCHORS[3..], &ANCHORS[..3]]) {
		let grid = head.shape()[2];
		let area = grid * grid;
		let values = head.read_f32()?;
		for (anchor, [aw, ah]) in anchors.iter().enumerate() {
			for cell in 0..area {
				let logit = |channel| values[(anchor * (CLASSES + 5) + channel) * area + cell];
				let objectness = sigmoid(logit(4));
				if objectness < THRESHOLD {
					continue;
				}
				let x = (cell % grid) as f32 + sigmoid(logit(0));
				let y = (cell / grid) as f32 + sigmoid(logit(1));
				let x = x * SIDE as f32 / grid as f32;
				let y = y * SIDE as f32 / grid as f32;
				let box_width = aw * logit(2).exp();
				let box_height = ah * logit(3).exp();
				for class in 0..CLASSES {
					let score = objectness * sigmoid(logit(5 + class));
					if score >= THRESHOLD {
						// OA NMS takes center coordinates and full extents.
						boxes.extend_from_slice(&[x, y, box_width, box_height]);
						scores.push(score);
						classes.push(class as i32);
					}
				}
			}
		}
	}
	println!("COCO class IDs are zero-based. Boxes are xyxy in original image pixels.");
	let count = scores.len();
	let selected = if count == 0 {
		println!("No detections at score threshold {THRESHOLD}.");
		Vec::new()
	} else {
		vision::nms(
			&Matrix::new_from_f32_on(&runtime, [count, 4], &boxes)?,
			&Matrix::new_from_f32_on(&runtime, [count], &scores)?,
			&Matrix::new_from_slice_on(&runtime, [count], &classes)?,
			vision::NmsConfig::default(),
		)?
		.indices
		.read::<i32>()?
	};
	let mut detections = Vec::new();
	for index in selected.into_iter().take_while(|&index| index >= 0) {
		let index = index as usize;
		let b = &boxes[index * 4..index * 4 + 4];
		let x = |v: f32| {
			((v - (horizontal / 2) as f32) * width as f32 / resized_width as f32).clamp(0., width as f32)
		};
		let y = |v: f32| {
			((v - (vertical / 2) as f32) * height as f32 / resized_height as f32).clamp(0., height as f32)
		};
		let bounds = [
			x(b[0] - 0.5 * b[2]),
			y(b[1] - 0.5 * b[3]),
			x(b[0] + 0.5 * b[2]),
			y(b[1] + 0.5 * b[3]),
		];
		let [left, top, right, bottom] = bounds;
		let class = classes[index];
		let score = scores[index];
		println!("class {class:2}  score {score:.4}  [{left:.1}, {top:.1}, {right:.1}, {bottom:.1}]");
		detections.push(figures::Detection {
			class,
			score,
			bounds,
		});
	}
	if let Some(dir) = output_dir {
		figures::save(&runtime, Path::new(input_path), dir, &detections)?;
	}
	Ok(())
}

fn sigmoid(value: f32) -> f32 {
	1. / (1. + (-value).exp())
}
