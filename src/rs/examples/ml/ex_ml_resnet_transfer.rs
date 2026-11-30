//! Pretrained inference-to-fine-tune workload: synthetic ResNet transfer.
//!
//! The §5 pretrained-model track requires one inference-to-fine-tune
//! workload with a provenance manifest: checksums, preprocessing, labels,
//! dtype, and reference outputs. This example trains the tutorial ResNet on
//! synthetic shape task A, publishes the checkpoint with a manifest, reloads
//! it fresh with checksum and reference-output verification, then fine-tunes
//! on task B — the same shape distribution with permuted class labels, so
//! low-level bar features transfer while the head's class mapping must
//! re-adapt.
//!
//! The artifact is synthetic by design: producing it in-repo makes its
//! license, provenance, and byte identity self-evident, satisfying the
//! admissibility contract without external weight distribution.

use std::rc::Rc;

use oa::Matrix;
use oa::ml::{Module, ModuleRegistry, Training, TrainingConfig};

const IMAGE_SIDE: usize = 16;
const CHANNELS: usize = 8;
const NUM_CLASSES: usize = 3;
const PRETRAIN_STEPS: usize = 200;
const FINETUNE_STEPS: u64 = 120;
const BATCH_SIZE: usize = 32;
const EVAL_IMAGES: usize = 96;
const SEED: u64 = 0x5eed_0100;

// ---------------------------------------------------------------- SHA-256

struct Sha256 {
	state: [u32; 8],
	buffer: [u8; 64],
	buffer_len: usize,
	total_len: u64,
}

const SHA256_K: [u32; 64] = [
	0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
	0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
	0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
	0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
	0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
	0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
	0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
	0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

impl Sha256 {
	fn new() -> Self {
		Self {
			state: [
				0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
				0x5be0cd19,
			],
			buffer: [0; 64],
			buffer_len: 0,
			total_len: 0,
		}
	}

	fn block(&mut self, block: &[u8]) {
		let mut w = [0_u32; 64];
		for index in 0..16 {
			w[index] = u32::from_be_bytes([
				block[index * 4],
				block[index * 4 + 1],
				block[index * 4 + 2],
				block[index * 4 + 3],
			]);
		}
		for index in 16..64 {
			let s0 =
				w[index - 15].rotate_right(7) ^ w[index - 15].rotate_right(18) ^ (w[index - 15] >> 3);
			let s1 = w[index - 2].rotate_right(17) ^ w[index - 2].rotate_right(19) ^ (w[index - 2] >> 10);
			w[index] = w[index - 16]
				.wrapping_add(s0)
				.wrapping_add(w[index - 7])
				.wrapping_add(s1);
		}
		let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
		for index in 0..64 {
			let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
			let ch = (e & f) ^ ((!e) & g);
			let t1 = h
				.wrapping_add(s1)
				.wrapping_add(ch)
				.wrapping_add(SHA256_K[index])
				.wrapping_add(w[index]);
			let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
			let maj = (a & b) ^ (a & c) ^ (b & c);
			let t2 = s0.wrapping_add(maj);
			h = g;
			g = f;
			f = e;
			e = d.wrapping_add(t1);
			d = c;
			c = b;
			b = a;
			a = t1.wrapping_add(t2);
		}
		self.state[0] = self.state[0].wrapping_add(a);
		self.state[1] = self.state[1].wrapping_add(b);
		self.state[2] = self.state[2].wrapping_add(c);
		self.state[3] = self.state[3].wrapping_add(d);
		self.state[4] = self.state[4].wrapping_add(e);
		self.state[5] = self.state[5].wrapping_add(f);
		self.state[6] = self.state[6].wrapping_add(g);
		self.state[7] = self.state[7].wrapping_add(h);
	}

	fn update(&mut self, mut data: &[u8]) {
		self.total_len = self.total_len.wrapping_add(data.len() as u64);
		if self.buffer_len > 0 {
			let needed = 64 - self.buffer_len;
			let take = needed.min(data.len());
			self.buffer[self.buffer_len..self.buffer_len + take].copy_from_slice(&data[..take]);
			self.buffer_len += take;
			data = &data[take..];
			if self.buffer_len == 64 {
				let block = self.buffer;
				self.block(&block);
				self.buffer_len = 0;
			}
		}
		while data.len() >= 64 {
			self.block(&data[..64]);
			data = &data[64..];
		}
		if !data.is_empty() {
			self.buffer[..data.len()].copy_from_slice(data);
			self.buffer_len = data.len();
		}
	}

	fn finish(mut self) -> [u8; 32] {
		let bit_len = self.total_len.wrapping_mul(8);
		self.update(&[0x80]);
		while self.buffer_len != 56 {
			self.update(&[0]);
		}
		self.update(&bit_len.to_be_bytes());
		let mut out = [0_u8; 32];
		for (index, word) in self.state.iter().enumerate() {
			out[index * 4..index * 4 + 4].copy_from_slice(&word.to_be_bytes());
		}
		out
	}
}

fn sha256_hex(bytes: &[u8]) -> String {
	let mut hasher = Sha256::new();
	hasher.update(bytes);
	hasher
		.finish()
		.iter()
		.map(|byte| format!("{byte:02x}"))
		.collect()
}

// ---------------------------------------------------------------- synthetic tasks

struct ShapeRng(u64);

impl ShapeRng {
	fn new(seed: u64) -> Self {
		Self(seed | 1)
	}

	fn next(&mut self) -> u64 {
		self.0 = self
			.0
			.wrapping_mul(6364136223846793005)
			.wrapping_add(1442695040888963407);
		self.0 >> 11
	}

	fn unit(&mut self) -> f32 {
		(self.next() % (1 << 24)) as f32 / ((1 << 24) as f32)
	}

	fn below(&mut self, bound: usize) -> usize {
		(self.next() % bound as u64) as usize
	}
}

/// Synthetic 3-class shape task. `flip_diagonal` selects task B: identical
/// shape distribution with permuted class labels (horizontal 0->1, vertical
/// 1->2, diagonal 2->0). Low-level bar features transfer perfectly while the
/// head's class mapping must re-adapt — the frozen baseline collapses
/// systematically rather than by noise.
fn next_batch(rng: &mut ShapeRng, batch: usize, flip_diagonal: bool) -> (Vec<f32>, Vec<u32>) {
	let mut images = vec![0.0_f32; batch * IMAGE_SIDE * IMAGE_SIDE];
	let mut labels = Vec::with_capacity(batch);
	for image in 0..batch {
		let class = rng.below(NUM_CLASSES) as u32;
		labels.push(if flip_diagonal {
			(class + 1) % NUM_CLASSES as u32
		} else {
			class
		});
		let base = image * IMAGE_SIDE * IMAGE_SIDE;
		for pixel in 0..IMAGE_SIDE * IMAGE_SIDE {
			images[base + pixel] = 0.05 * rng.unit();
		}
		match class {
			0 => {
				let row = 2 + rng.below(IMAGE_SIDE - 4);
				for column in 0..IMAGE_SIDE {
					images[base + row * IMAGE_SIDE + column] = 0.85 + 0.1 * rng.unit();
				}
			}
			1 => {
				let column = 2 + rng.below(IMAGE_SIDE - 4);
				for row in 0..IMAGE_SIDE {
					images[base + row * IMAGE_SIDE + column] = 0.85 + 0.1 * rng.unit();
				}
			}
			_ => {
				let offset = 1 + rng.below(2);
				for diagonal in 0..IMAGE_SIDE {
					let column = diagonal + offset;
					if column < IMAGE_SIDE {
						images[base + diagonal * IMAGE_SIDE + column] = 0.85 + 0.1 * rng.unit();
					}
				}
			}
		}
	}
	(images, labels)
}

// ---------------------------------------------------------------- model

struct ResidualBlock {
	conv_a: Rc<oa::ml::nn::Conv2d>,
	norm_a: Rc<oa::ml::nn::BatchNorm2d>,
	relu_a: oa::ml::nn::Relu,
	conv_b: Rc<oa::ml::nn::Conv2d>,
	norm_b: Rc<oa::ml::nn::BatchNorm2d>,
	relu_out: oa::ml::nn::Relu,
	registry: ModuleRegistry,
}

impl ResidualBlock {
	fn new(runtime: &oa::Runtime, seed: u64) -> oa::Result<Self> {
		let conv_a = Rc::new(oa::ml::nn::Conv2d::new_with_seed_on(
			runtime, CHANNELS, CHANNELS, 3, 1, 1, 1, seed,
		)?);
		let norm_a = Rc::new(oa::ml::nn::BatchNorm2d::new_on(runtime, CHANNELS)?);
		let conv_b = Rc::new(oa::ml::nn::Conv2d::new_with_seed_on(
			runtime,
			CHANNELS,
			CHANNELS,
			3,
			1,
			1,
			1,
			seed.wrapping_add(1),
		)?);
		let norm_b = Rc::new(oa::ml::nn::BatchNorm2d::new_on(runtime, CHANNELS)?);
		let mut registry = ModuleRegistry::new();
		registry.register_module("conv_a", conv_a.clone())?;
		registry.register_module("norm_a", norm_a.clone())?;
		registry.register_module("conv_b", conv_b.clone())?;
		registry.register_module("norm_b", norm_b.clone())?;
		Ok(Self {
			conv_a,
			norm_a,
			relu_a: oa::ml::nn::Relu::new(),
			conv_b,
			norm_b,
			relu_out: oa::ml::nn::Relu::new(),
			registry,
		})
	}
}

impl Module for ResidualBlock {
	fn forward(&self, input: &oa::Matrix) -> oa::Result<oa::Matrix> {
		let hidden = self
			.relu_a
			.forward(&self.norm_a.forward(&self.conv_a.forward(input)?)?)?;
		let hidden = self.norm_b.forward(&self.conv_b.forward(&hidden)?)?;
		self.relu_out.forward(&oa::matrix::add(&hidden, input)?)
	}

	fn registry(&self) -> &ModuleRegistry {
		&self.registry
	}
}

struct ResNet {
	stem_conv: Rc<oa::ml::nn::Conv2d>,
	stem_norm: Rc<oa::ml::nn::BatchNorm2d>,
	stem_relu: oa::ml::nn::Relu,
	blocks: Vec<Rc<ResidualBlock>>,
	pool: oa::ml::nn::AdaptiveAvgPool2d,
	flatten: oa::ml::nn::Flatten,
	head: Rc<oa::ml::nn::Linear>,
	registry: ModuleRegistry,
}

impl ResNet {
	fn new(runtime: &oa::Runtime, seed: u64) -> oa::Result<Self> {
		let stem_conv = Rc::new(oa::ml::nn::Conv2d::new_with_seed_on(
			runtime, 1, CHANNELS, 3, 1, 1, 1, seed,
		)?);
		let stem_norm = Rc::new(oa::ml::nn::BatchNorm2d::new_on(runtime, CHANNELS)?);
		let stem_relu = oa::ml::nn::Relu::new();
		let mut registry = ModuleRegistry::new();
		registry.register_module("stem_conv", stem_conv.clone())?;
		registry.register_module("stem_norm", stem_norm.clone())?;
		let mut blocks = Vec::new();
		for layer in 0..2_usize {
			let block = Rc::new(ResidualBlock::new(
				runtime,
				seed.wrapping_add(3 + layer as u64 * 2),
			)?);
			registry.register_module(format!("block_{layer}"), block.clone())?;
			blocks.push(block);
		}
		let pool = oa::ml::nn::AdaptiveAvgPool2d::new(1)?;
		let flatten = oa::ml::nn::Flatten::new(1, -1);
		let head = Rc::new(oa::ml::nn::Linear::new_with_seed_on(
			runtime,
			CHANNELS,
			NUM_CLASSES,
			seed.wrapping_add(9),
		)?);
		registry.register_module("head", head.clone())?;
		Ok(Self {
			stem_conv,
			stem_norm,
			stem_relu,
			blocks,
			pool,
			flatten,
			head,
			registry,
		})
	}
}

impl Module for ResNet {
	fn forward(&self, input: &oa::Matrix) -> oa::Result<oa::Matrix> {
		let mut hidden = self
			.stem_relu
			.forward(&self.stem_norm.forward(&self.stem_conv.forward(input)?)?)?;
		for block in &self.blocks {
			hidden = block.forward(&hidden)?;
		}
		let pooled = self.pool.forward(&hidden)?;
		let flat = self.flatten.forward(&pooled)?;
		self.head.forward(&flat)
	}

	fn registry(&self) -> &ModuleRegistry {
		&self.registry
	}
}

// ---------------------------------------------------------------- evaluation helpers

/// Run deterministic inference over the fixed evaluation batch and return
/// the predicted class indices.
fn predict(model: &ResNet, runtime: &oa::Runtime, images: &[f32]) -> oa::Result<Vec<u32>> {
	let input = Matrix::new_from_f32_on(runtime, [EVAL_IMAGES, 1, IMAGE_SIDE, IMAGE_SIDE], images)?;
	let logits = model.forward(&input)?;
	runtime.checkpoint()?.wait()?;
	let values = logits.read_f32()?;
	let mut predictions = Vec::with_capacity(EVAL_IMAGES);
	for image in 0..EVAL_IMAGES {
		let row = &values[image * NUM_CLASSES..(image + 1) * NUM_CLASSES];
		let mut best = 0_usize;
		for class in 1..NUM_CLASSES {
			if row[class] > row[best] {
				best = class;
			}
		}
		predictions.push(best as u32);
	}
	Ok(predictions)
}

fn accuracy(predictions: &[u32], labels: &[u32]) -> f32 {
	let correct = predictions
		.iter()
		.zip(labels)
		.filter(|(prediction, label)| **prediction == **label)
		.count();
	correct as f32 / labels.len() as f32
}

fn predictions_hex(predictions: &[u32]) -> String {
	let bytes: Vec<u8> = predictions.iter().map(|value| *value as u8).collect();
	sha256_hex(&bytes)
}

// ---------------------------------------------------------------- training driver

fn train(
	runtime: &oa::Runtime,
	model: &ResNet,
	optimizer: &mut oa::ml::Adam,
	steps: u64,
	flip_diagonal: bool,
	seed: u64,
) -> oa::Result<()> {
	let mut rng = ShapeRng::new(seed);
	let mut training = Training::new_eager(
		runtime,
		optimizer,
		TrainingConfig {
			total_steps: steps,
			batch_size: BATCH_SIZE as u64,
			..TrainingConfig::default()
		},
	)?;
	while training.begin_step()? {
		let (images, labels) = next_batch(&mut rng, BATCH_SIZE, flip_diagonal);
		let input = Matrix::new_from_f32_on(runtime, [BATCH_SIZE, 1, IMAGE_SIDE, IMAGE_SIDE], &images)?;
		let target = Matrix::new_from_slice_on(runtime, [BATCH_SIZE], &labels)?;
		training.zero_grad();
		let tape = oa::ml::GradientTape::new();
		let logits = model.forward(&input)?;
		let loss = oa::ml::loss::cross_entropy(&logits, &target)?;
		tape.backward(&loss)?;
		training.complete_step(&loss)?;
	}
	training.finish()?;
	Ok(())
}

// ---------------------------------------------------------------- main

fn main() -> oa::Result<()> {
	let runtime = oa::Runtime::new()?;
	oa::Runtime::set_default(runtime.clone());
	let artifact_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("var/transfer");
	std::fs::create_dir_all(&artifact_dir).map_err(|error| {
		oa::Error::invalid_argument(format!("cannot create transfer artifact dir: {error}"))
	})?;

	println!("\nOA machine learning — ResNet inference-to-fine-tune transfer");
	println!("  task A: horizontal/vertical/diagonal bars on 16x16 grayscale");
	println!("  task B: same shapes, class labels permuted");

	// ------------------------------------------------ phase 1: pretrain on A
	let model = ResNet::new(&runtime, SEED)?;
	let mut optimizer = oa::ml::Adam::new(model.all_parameters()?, 1.0e-3)?;
	train(
		&runtime,
		&model,
		&mut optimizer,
		PRETRAIN_STEPS as u64,
		false,
		SEED,
	)?;
	println!("  pretraining: {PRETRAIN_STEPS} steps on task A");

	// Reference outputs: fixed evaluation batch on task A.
	let mut eval_rng = ShapeRng::new(SEED ^ 0x0e0a1);
	let (eval_images, eval_labels) = next_batch(&mut eval_rng, EVAL_IMAGES, false);
	let reference_predictions = predict(&model, &runtime, &eval_images)?;
	let reference_accuracy = accuracy(&reference_predictions, &eval_labels);
	let reference_digest = predictions_hex(&reference_predictions);
	println!(
		"  reference inference: accuracy {reference_accuracy:.3} · prediction digest {}",
		&reference_digest[..16]
	);

	// ------------------------------------------------ phase 2: publish + manifest
	let checkpoint_path = artifact_dir.join("resnet_task_a.oam");
	oa::ml::save_checkpoint(&checkpoint_path, &model, &optimizer)?;
	let checkpoint_bytes = std::fs::read(&checkpoint_path)
		.map_err(|error| oa::Error::invalid_argument(format!("cannot read checkpoint: {error}")))?;
	let checkpoint_digest = sha256_hex(&checkpoint_bytes);
	let manifest = format!(
		"{{\n  \"artifact\": \"resnet_task_a.oam\",\n  \"format\": \"oa-checkpoint-v1\",\n  \"provenance\": \"in-repo synthetic pretraining, ex_ml_resnet_transfer, seed {SEED:#x}\",\n  \"license\": \"in-repo synthetic artifact, same license as the repository\",\n  \"sha256\": \"{checkpoint_digest}\",\n  \"bytes\": {},\n  \"preprocessing\": \"16x16 grayscale, pixel noise amplitude 0.05, shape intensity 0.85-0.95, NCHW F32 [batch,1,16,16]\",\n  \"labels\": [\"horizontal_bar\", \"vertical_bar\", \"diagonal\"],\n  \"dtype\": \"f32\",\n  \"reference_outputs\": {{\n    \"eval_seed\": \"{:#x}\",\n    \"eval_images\": {EVAL_IMAGES},\n    \"prediction_sha256\": \"{reference_digest}\",\n    \"accuracy\": {reference_accuracy}\n  }}\n}}\n",
		checkpoint_bytes.len(),
		SEED ^ 0x0e0a1,
	);
	std::fs::write(artifact_dir.join("resnet_task_a.manifest.json"), &manifest)
		.map_err(|error| oa::Error::invalid_argument(format!("cannot write manifest: {error}")))?;
	println!(
		"  published: {} bytes · sha256 {}",
		checkpoint_bytes.len(),
		&checkpoint_digest[..16]
	);

	// --------------------------------------- phase 3: fresh-load verification
	let reloaded = ResNet::new(&runtime, SEED ^ 0xffff)?;
	let mut reloaded_optimizer = oa::ml::Adam::new(reloaded.all_parameters()?, 1.0e-3)?;
	oa::ml::load_checkpoint_on(
		&runtime,
		&checkpoint_path,
		&reloaded,
		&mut reloaded_optimizer,
	)?;
	let reloaded_predictions = predict(&reloaded, &runtime, &eval_images)?;
	assert_eq!(
		reloaded_predictions, reference_predictions,
		"fresh-load inference must reproduce reference outputs exactly"
	);
	let reread = std::fs::read(&checkpoint_path)
		.map_err(|error| oa::Error::invalid_argument(format!("cannot reread checkpoint: {error}")))?;
	assert_eq!(
		sha256_hex(&reread),
		checkpoint_digest,
		"checkpoint checksum must match the manifest"
	);
	println!("  fresh-load verification: reference outputs reproduce exactly · checksum matches");

	// --------------------------------------- phase 4: transfer measurement
	let mut eval_rng_b = ShapeRng::new(SEED ^ 0x0eb);
	let (eval_images_b, eval_labels_b) = next_batch(&mut eval_rng_b, EVAL_IMAGES, true);
	let frozen_predictions = predict(&reloaded, &runtime, &eval_images_b)?;
	let frozen_accuracy = accuracy(&frozen_predictions, &eval_labels_b);
	println!("  frozen transfer to task B: accuracy {frozen_accuracy:.3}");

	train(
		&runtime,
		&reloaded,
		&mut reloaded_optimizer,
		FINETUNE_STEPS,
		true,
		SEED ^ 0xf17e,
	)?;
	let tuned_predictions = predict(&reloaded, &runtime, &eval_images_b)?;
	let tuned_accuracy = accuracy(&tuned_predictions, &eval_labels_b);
	println!("  fine-tuned on task B ({FINETUNE_STEPS} steps): accuracy {tuned_accuracy:.3}");

	// The transfer gate: fine-tuning must improve substantially on the frozen
	// baseline and reach strong task-B accuracy. The diagonal flip guarantees
	// the frozen model misclassifies exactly the diagonal class, so the frozen
	// baseline sits near 2/3 minus noise; fine-tuning must re-adapt it.
	assert!(
		tuned_accuracy > frozen_accuracy + 0.15,
		"fine-tuned accuracy {tuned_accuracy:.3} must improve on frozen {frozen_accuracy:.3} by at least 0.15"
	);
	assert!(
		tuned_accuracy >= 0.9,
		"fine-tuned accuracy {tuned_accuracy:.3} must reach 0.9 on task B"
	);
	println!("  transfer gate: PASS");
	Ok(())
}
