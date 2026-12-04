//! Native inference for the original COCO Tiny YOLOv3 model.
//!
//! Donor: pjreddie/darknet cfg/yolov3-tiny.cfg, convolutional weight
//! serialization, and CPU batch-normalization rule. OA composes its existing
//! GPU layers and preserves the original batch-normalization state.

use std::{
	io::{Cursor, Read},
	path::Path,
	rc::Rc,
};

use oa::ml::matrix::{UpsampleMode, leaky_relu, max_pool_2d, upsample_2d};
use oa::ml::nn::{BatchNorm2d, Conv2d};
use oa::ml::{
	Module, ModuleArtifact, ModuleArtifactMetadata, ModuleRegistry, save_module_artifact,
};
use oa::{Error, Matrix, Result, Runtime, matrix};

const ARCHITECTURE: &str = "YoloV3Tiny";
// Darknet uses sqrt(variance) + 1e-6. OA uses sqrt(variance + epsilon).
// The squared epsilon preserves the minimum denominator and the donor statistics.
const EPSILON: f32 = 1e-12;

struct Layer {
	conv: Rc<Conv2d>,
	norm: Option<Rc<BatchNorm2d>>,
}

impl Layer {
	fn forward(&self, input: &Matrix) -> Result<Matrix> {
		let output = self.conv.forward(input)?;
		match &self.norm {
			Some(norm) => leaky_relu(&norm.forward(&output)?, 0.1),
			None => Ok(output),
		}
	}
}

/// Pretrained 416×416 Tiny YOLOv3 model with resident OA convolution weights.
pub struct YoloV3Tiny {
	backbone: [Layer; 7],
	shared: Layer,
	coarse: [Layer; 2],
	fine: [Layer; 3],
	classes: usize,
	registry: ModuleRegistry,
}

impl YoloV3Tiny {
	/// Side length of a normalized RGB input image after letterboxing.
	pub const INPUT_SIZE: usize = 416;

	/// Initialize a model with two detection heads for the given class count.
	pub fn new_on(runtime: &Runtime, classes: usize, mut seed: u64) -> Result<Self> {
		Self::build(classes, |input, output, kernel, normalized| {
			let layer = initialized_layer(runtime, input, output, kernel, normalized, seed)?;
			seed = seed.wrapping_add(1);
			Ok(layer)
		})
	}

	/// Copy pretrained feature layers and initialize fresh output layers.
	///
	/// The source and destination own independent parameter storage. Start
	/// training with the preserved feature layers frozen in evaluation mode.
	pub fn with_new_heads_on(&self, runtime: &Runtime, classes: usize, seed: u64) -> Result<Self> {
		let runtime_marker = Matrix::new_from_f32_on(runtime, [1], &[0.])?;
		if !runtime_marker.same_runtime(&self.backbone[0].conv.weight().data()) {
			return Err(Error::invalid_argument(
				"the new heads must share the source model runtime",
			));
		}
		let mut features =
			self
				.backbone
				.iter()
				.chain([&self.shared, &self.coarse[0], &self.fine[0], &self.fine[1]]);
		let mut seed = seed;
		let model = Self::build(classes, |input, output, kernel, normalized| {
			if !normalized {
				let layer = initialized_layer(runtime, input, output, kernel, false, seed)?;
				seed = seed.wrapping_add(1);
				return Ok(layer);
			}
			let layer = features
				.next()
				.ok_or_else(|| Error::failed_precondition("missing pretrained feature layer"))?;
			let norm = layer
				.norm
				.as_ref()
				.ok_or_else(|| Error::failed_precondition("missing pretrained normalization"))?;
			let conv = Conv2d::new_from_matrices(
				layer.conv.weight().data().copy()?,
				layer.conv.bias().data().copy()?,
				1,
				kernel / 2,
				1,
			)?;
			let norm = BatchNorm2d::new_from_matrices(
				norm.weight().data().copy()?,
				norm.bias().data().copy()?,
				norm.running_mean(),
				norm.running_variance(),
				norm.epsilon(),
				norm.momentum(),
			)?;
			Ok(Layer {
				conv: Rc::new(conv),
				norm: Some(Rc::new(norm)),
			})
		})?;
		model.train_heads_only()?;
		Ok(model)
	}

	/// Train only the two output convolutions, with all BN state frozen.
	pub fn train_heads_only(&self) -> Result<()> {
		self.eval();
		for entry in self.all_named_parameters()? {
			let train = entry.path().starts_with("coarse_output_conv.")
				|| entry.path().starts_with("fine_output_conv.");
			entry.parameter().set_requires_grad(train);
		}
		Ok(())
	}

	/// Also train the last backbone block while keeping its running BN statistics fixed.
	pub fn fine_tune_last_backbone(&self) -> Result<()> {
		self.train_heads_only()?;
		for parameter in self.backbone[6].conv.all_parameters()? {
			parameter.set_requires_grad(true);
		}
		if let Some(norm) = &self.backbone[6].norm {
			for parameter in norm.all_parameters()? {
				parameter.set_requires_grad(true);
			}
		}
		Ok(())
	}

	fn build(
		classes: usize,
		mut make: impl FnMut(usize, usize, usize, bool) -> Result<Layer>,
	) -> Result<Self> {
		if !(1..=4096).contains(&classes) {
			return Err(Error::invalid_argument(
				"Tiny YOLOv3 expects 1 to 4096 classes",
			));
		}
		let mut registry = ModuleRegistry::default();
		let mut conv = |name: &str, input, output, kernel, normalized| {
			let layer = make(input, output, kernel, normalized)?;
			registry.register_module(format!("{name}_conv"), layer.conv.clone())?;
			if let Some(norm) = &layer.norm {
				registry.register_module(format!("{name}_norm"), norm.clone())?;
			}
			Ok::<_, Error>(layer)
		};
		let output = 3 * (classes + 5);
		let backbone = [
			conv("backbone_0", 3, 16, 3, true)?,
			conv("backbone_1", 16, 32, 3, true)?,
			conv("backbone_2", 32, 64, 3, true)?,
			conv("backbone_3", 64, 128, 3, true)?,
			conv("backbone_4", 128, 256, 3, true)?,
			conv("backbone_5", 256, 512, 3, true)?,
			conv("backbone_6", 512, 1024, 3, true)?,
		];
		let shared = conv("shared", 1024, 256, 1, true)?;
		let coarse = [
			conv("coarse_features", 256, 512, 3, true)?,
			conv("coarse_output", 512, output, 1, false)?,
		];
		let fine = [
			conv("fine_projection", 256, 128, 1, true)?,
			conv("fine_features", 384, 256, 3, true)?,
			conv("fine_output", 256, output, 1, false)?,
		];
		Ok(Self {
			backbone,
			shared,
			coarse,
			fine,
			classes,
			registry,
		})
	}

	/// Convert the original Darknet COCO checkpoint into an OA model artifact.
	pub fn convert_darknet_on(
		runtime: &Runtime,
		input: impl AsRef<Path>,
		output: impl AsRef<Path>,
	) -> Result<()> {
		let bytes = std::fs::read(input).map_err(|source| Error::io("Darknet weights", source))?;
		if bytes.len() != 35_434_956 || bytes[..12] != [0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0] {
			return Err(Error::invalid_argument(
				"expected the original YOLOv3-tiny Darknet weights",
			));
		}
		let mut weights = Cursor::new(&bytes[20..]);
		let model = Self::build(80, |input, output, kernel, normalized| {
			convolution(runtime, &mut weights, input, output, kernel, normalized)
		})?;
		if weights.position() != weights.get_ref().len() as u64 {
			return Err(Error::invalid_argument(
				"unexpected trailing Darknet weights",
			));
		}
		model.save_model(output)
	}

	/// Save registered parameters and running statistics to a native OA file.
	pub fn save_model(&self, path: impl AsRef<Path>) -> Result<()> {
		save_module_artifact(
			path.as_ref(),
			self,
			ModuleArtifactMetadata {
				architecture: ARCHITECTURE.into(),
				config_version: 1,
				d_model: Self::INPUT_SIZE as u32,
				n_layers: 13,
				d_vocab: self.classes as u32,
				arch_config: Vec::new(),
			},
			|name| Ok(name.to_owned()),
		)
	}

	/// Restore the model from a native OA artifact and enter evaluation mode.
	pub fn load_model_on(runtime: &Runtime, path: impl AsRef<Path>) -> Result<Self> {
		let artifact = ModuleArtifact::load(path.as_ref())?;
		let config = artifact.metadata();
		if config.architecture != ARCHITECTURE
			|| config.config_version != 1
			|| config.d_model != Self::INPUT_SIZE as u32
			|| config.n_layers != 13
			|| !config.arch_config.is_empty()
			|| !(1..=4096).contains(&config.d_vocab)
		{
			return Err(Error::checkpoint_corrupt(
				"expected a Tiny YOLOv3 v1 model artifact",
			));
		}
		let model = Self::new_on(runtime, config.d_vocab as usize, 0)?;
		artifact.restore(runtime, &model, |name| Ok(name.to_owned()))?;
		model.eval();
		Ok(model)
	}

	/// Number of classes per detection head.
	pub const fn classes(&self) -> usize {
		self.classes
	}

	/// Evaluate a batch of FP32 NCHW images and return the 13×13 and 26×26 logits.
	///
	/// Both heads stay on the device. Callers decode anchors and apply NMS.
	pub fn forward_heads(&self, input: &Matrix) -> Result<[Matrix; 2]> {
		if !matches!(input.shape(), [batch, 3, 416, 416] if *batch > 0) {
			return Err(Error::invalid_argument(
				"Tiny YOLOv3 expects [N, 3, 416, 416]",
			));
		}
		let mut features = input.clone();
		for layer in &self.backbone[..4] {
			features = max_pool_2d(&layer.forward(&features)?, 2, 2, 0)?.output;
		}
		let route = self.backbone[4].forward(&features)?;
		let features = max_pool_2d(&route, 2, 2, 0)?.output;
		let features = self.backbone[5].forward(&features)?;
		// Darknet's stride-one pool adds one cell on the right and bottom.
		let features = matrix::pad(
			&features,
			&[0, 0, 0, 0, 0, 1, 0, 1],
			matrix::PadMode::Constant,
			f32::MIN,
		)?;
		let features = max_pool_2d(&features, 2, 1, 0)?.output;
		let features = self.backbone[6].forward(&features)?;
		let shared = self.shared.forward(&features)?;
		let coarse = self.coarse[1].forward(&self.coarse[0].forward(&shared)?)?;
		let fine = self.fine[0].forward(&shared)?;
		let fine = upsample_2d(&fine, 2, UpsampleMode::Nearest)?;
		let fine = matrix::concat(&[fine, route], 1)?;
		let fine = self.fine[2].forward(&self.fine[1].forward(&fine)?)?;
		Ok([coarse, fine])
	}
}

impl Module for YoloV3Tiny {
	/// Return one row per image with the flattened coarse head followed by the fine head.
	fn forward(&self, input: &Matrix) -> Result<Matrix> {
		let [coarse, fine] = self.forward_heads(input)?;
		let batch = input.shape()[0];
		matrix::concat(
			&[
				coarse.reshape([batch, coarse.num_elements() / batch])?,
				fine.reshape([batch, fine.num_elements() / batch])?,
			],
			1,
		)
	}

	fn registry(&self) -> &ModuleRegistry {
		&self.registry
	}
}

fn initialized_layer(
	runtime: &Runtime,
	input: usize,
	output: usize,
	kernel: usize,
	normalized: bool,
	seed: u64,
) -> Result<Layer> {
	let conv = Conv2d::new_with_seed_on(runtime, input, output, kernel, 1, kernel / 2, 1, seed)?;
	let norm = normalized
		.then(|| BatchNorm2d::new_with_options_on(runtime, output, EPSILON, 0.1))
		.transpose()?;
	Ok(Layer {
		conv: Rc::new(conv),
		norm: norm.map(Rc::new),
	})
}

fn convolution(
	runtime: &Runtime,
	weights: &mut Cursor<&[u8]>,
	input_channels: usize,
	channels: usize,
	kernel: usize,
	normalized: bool,
) -> Result<Layer> {
	let read = |weights: &mut Cursor<&[u8]>, count: usize| -> Result<Vec<f32>> {
		let mut bytes = vec![0; count * 4];
		weights
			.read_exact(&mut bytes)
			.map_err(|source| Error::io("Darknet weight tensor", source))?;
		let values: Vec<_> = bytes
			.chunks_exact(4)
			.map(|value| f32::from_le_bytes(value.try_into().unwrap()))
			.collect();
		if values.iter().any(|value| !value.is_finite()) {
			return Err(Error::invalid_argument("non-finite Darknet tensor"));
		}
		Ok(values)
	};
	let bias = read(weights, channels)?;
	let norm = if normalized {
		let scales = read(weights, channels)?;
		let means = read(weights, channels)?;
		let variances = read(weights, channels)?;
		if variances.iter().any(|&value| value < 0.) {
			return Err(Error::invalid_argument("negative Darknet running variance"));
		}
		let vector = |values: &[f32]| Matrix::new_from_f32_on(runtime, [channels], values);
		Some(Rc::new(BatchNorm2d::new_from_matrices(
			vector(&scales)?,
			vector(&bias)?,
			vector(&means)?,
			vector(&variances)?,
			EPSILON,
			0.1,
		)?))
	} else {
		None
	};
	let filters = read(weights, channels * input_channels * kernel * kernel)?;
	let filters = Matrix::new_from_f32_on(
		runtime,
		[channels, input_channels, kernel, kernel],
		&filters,
	)?;
	// In Darknet's normalized blocks the serialized biases belong to BN.
	let bias = if normalized { vec![0.; channels] } else { bias };
	let bias = Matrix::new_from_f32_on(runtime, [channels], &bias)?;
	let conv = Conv2d::new_from_matrices(filters, bias, 1, kernel / 2, 1)?;
	Ok(Layer {
		conv: Rc::new(conv),
		norm,
	})
}
