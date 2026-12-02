//! SCAN compositional-generalization seq2seq workload support.
//!
//! Word-level vocabularies, right-padded batching, additive key-padding
//! masks, and masked-loss labels for the variable-length command-to-action
//! task. The canonical fixed-length suite in [`crate::ml::nlp`] keeps its
//! separate regression role; this module qualifies the padding/mask contract
//! on real variable-length data.

use std::collections::BTreeMap;

use oa::{Matrix, Result, Runtime};

/// Padding token index in both vocabularies.
pub const PAD: u32 = 0;
/// Beginning-of-sequence token in the target vocabulary.
pub const BOS: u32 = 1;
/// End-of-sequence token in the target vocabulary.
pub const EOS: u32 = 2;
/// Additive mask value at padding positions.
pub const MASK_PADDING: f32 = -1.0e9;

/// Word-level vocabulary with deterministic alphabetical index assignment.
pub struct Vocab {
	pub tokens: BTreeMap<String, u32>,
	pub words: Vec<String>,
}

impl Vocab {
	/// Build from whitespace-separated words over all examples, reserving
	/// indices `0..reserved` for special tokens.
	pub fn build(examples: &[Vec<String>], reserved: u32) -> Self {
		let mut words = Vec::new();
		let mut tokens = BTreeMap::new();
		let mut vocabulary = std::collections::BTreeSet::new();
		for example in examples {
			for word in example {
				vocabulary.insert(word.clone());
			}
		}
		for (index, word) in vocabulary.into_iter().enumerate() {
			tokens.insert(word.clone(), reserved + index as u32);
			words.push(word);
		}
		Self { tokens, words }
	}

	pub fn len(&self) -> usize {
		self.words.len()
	}

	pub fn is_empty(&self) -> bool {
		self.words.is_empty()
	}

	pub fn encode(&self, words: &[String]) -> Result<Vec<u32>> {
		words
			.iter()
			.map(|word| {
				self
					.tokens
					.get(word)
					.copied()
					.ok_or_else(|| oa::Error::data_loss(format!("unknown word {word}")))
			})
			.collect()
	}
}

/// One tokenized SCAN example: command words and action words.
pub struct ScanExample {
	pub command: Vec<u32>,
	pub actions: Vec<u32>,
}

/// Decode an oads SCAN byte-matrix field into per-example word lists.
///
/// Rows are zero-padded little-endian byte values; text truncates at the
/// first zero byte and splits on whitespace.
/// Whitespace-split words per example for one SCAN field pair.
pub type ScanWords = (Vec<Vec<String>>, Vec<Vec<String>>);

pub fn decode_examples(decoded: &oads::core::decode::Decoded) -> Result<ScanWords> {
	let commands = decoded
		.matrix("command")
		.map_err(|error| oa::Error::data_loss(error.to_string()))?;
	let actions = decoded
		.matrix("actions")
		.map_err(|error| oa::Error::data_loss(error.to_string()))?;
	let rows = commands.shape[0];
	let command_width = commands.shape.get(1).copied().unwrap_or(0);
	let action_width = actions.shape.get(1).copied().unwrap_or(0);
	let mut command_words = Vec::with_capacity(rows);
	let mut action_words = Vec::with_capacity(rows);
	for row in 0..rows {
		let command = row_text(&commands.values[row * command_width..(row + 1) * command_width]);
		let action = row_text(&actions.values[row * action_width..(row + 1) * action_width]);
		command_words.push(command.split_whitespace().map(str::to_owned).collect());
		action_words.push(action.split_whitespace().map(str::to_owned).collect());
	}
	Ok((command_words, action_words))
}

fn row_text(bytes: &[f32]) -> String {
	bytes
		.iter()
		.take_while(|value| **value != 0.0)
		.map(|value| *value as u8 as char)
		.collect()
}

/// Tokenize every example and report the geometry the workload fixes.
pub fn tokenize(
	command_words: &[Vec<String>],
	action_words: &[Vec<String>],
	source_vocab: &Vocab,
	target_vocab: &Vocab,
) -> Result<Vec<ScanExample>> {
	let mut examples = Vec::with_capacity(command_words.len());
	for (command, actions) in command_words.iter().zip(action_words.iter()) {
		examples.push(ScanExample {
			command: source_vocab.encode(command)?,
			actions: target_vocab.encode(actions)?,
		});
	}
	Ok(examples)
}

/// Fixed workload geometry derived from the training split.
pub struct ScanGeometry {
	pub source_length: usize,
	/// Maximum actions length plus BOS and EOS slots.
	pub target_length: usize,
}

impl ScanGeometry {
	pub fn measure(examples: &[ScanExample]) -> Self {
		let source_length = examples
			.iter()
			.map(|example| example.command.len())
			.max()
			.unwrap_or(1);
		let actions = examples
			.iter()
			.map(|example| example.actions.len())
			.max()
			.unwrap_or(1);
		Self {
			source_length,
			target_length: actions + 2,
		}
	}
}

/// One right-padded training batch with masks and masked-loss inputs, held
/// as host values until the training loop uploads them.
pub struct ScanBatch {
	pub source: Vec<u32>,
	pub target: Vec<u32>,
	pub labels: Vec<u32>,
	pub loss_mask: Vec<f32>,
	pub valid_count: usize,
	pub source_mask: Vec<f32>,
	pub cross_mask: Vec<f32>,
}

/// Build the additive key-padding mask values `[rows, keys]` with one
/// identical pattern repeated per row: visible below `valid`, padding after.
fn mask_values(rows: usize, keys: usize, valid: &[usize], rows_per_batch: usize) -> Vec<f32> {
	let mut values = vec![0.0_f32; rows * keys];
	for batch in 0..valid.len() {
		for row in 0..rows_per_batch {
			for key in valid[batch]..keys {
				values[(batch * rows_per_batch + row) * keys + key] = MASK_PADDING;
			}
		}
	}
	values
}

/// Right-pad a batch: source tokens zero-padded, target input is
/// `BOS actions...` right-padded, labels are `actions... EOS` right-padded,
/// loss mask covers exactly the action and EOS positions.
pub fn build_batch(
	examples: &[&ScanExample],
	geometry: &ScanGeometry,
	heads: usize,
) -> Result<ScanBatch> {
	let batch = examples.len();
	let source_length = geometry.source_length;
	let target_length = geometry.target_length;
	let mut source = vec![PAD; batch * source_length];
	let mut target = vec![PAD; batch * target_length];
	let mut labels = vec![PAD; batch * target_length];
	let mut loss_mask = vec![0.0_f32; batch * target_length];
	let mut valid_source = Vec::with_capacity(batch);
	let mut valid_count = 0_usize;
	for (index, example) in examples.iter().enumerate() {
		if example.command.len() > source_length || example.actions.len() + 2 > target_length {
			return Err(oa::Error::invalid_argument(format!(
				"example exceeds workload geometry: command {} > {source_length} or actions {} + 2 > {target_length}",
				example.command.len(),
				example.actions.len(),
			)));
		}
		valid_source.push(example.command.len());
		for (position, token) in example.command.iter().enumerate() {
			source[index * source_length + position] = *token;
		}
		// Target input: BOS then actions then PAD. Labels: actions then EOS.
		target[index * target_length] = BOS;
		for (position, token) in example.actions.iter().enumerate() {
			target[index * target_length + position + 1] = *token;
			labels[index * target_length + position] = *token;
			loss_mask[index * target_length + position] = 1.0;
		}
		let eos_position = example.actions.len();
		labels[index * target_length + eos_position] = EOS;
		loss_mask[index * target_length + eos_position] = 1.0;
		valid_count += eos_position + 1;
	}
	let rows_per_batch_source = heads * source_length;
	let rows_per_batch_cross = heads * target_length;
	let source_mask = mask_values(
		batch * rows_per_batch_source,
		source_length,
		&valid_source,
		rows_per_batch_source,
	);
	let cross_mask = mask_values(
		batch * rows_per_batch_cross,
		source_length,
		&valid_source,
		rows_per_batch_cross,
	);
	Ok(ScanBatch {
		source,
		target,
		labels,
		loss_mask,
		valid_count,
		source_mask,
		cross_mask,
	})
}

/// Upload one batch's tensors for a masked training step.
pub struct ScanBatchTensors {
	pub source: Matrix,
	pub target: Matrix,
	pub labels: Matrix,
	pub loss_mask: Matrix,
	pub valid_count: usize,
	pub source_mask: Matrix,
	pub cross_mask: Matrix,
}

pub fn upload_batch(
	runtime: &Runtime,
	batch: &ScanBatch,
	batch_size: usize,
	geometry: &ScanGeometry,
	heads: usize,
) -> Result<ScanBatchTensors> {
	let source_length = geometry.source_length;
	let target_length = geometry.target_length;
	Ok(ScanBatchTensors {
		source: Matrix::new_from_slice_on(runtime, [batch_size, source_length], &batch.source)?,
		target: Matrix::new_from_slice_on(runtime, [batch_size, target_length], &batch.target)?,
		labels: Matrix::new_from_slice_on(runtime, [batch_size * target_length], &batch.labels)?,
		loss_mask: Matrix::new_from_f32_on(runtime, [batch_size * target_length], &batch.loss_mask)?,
		valid_count: batch.valid_count,
		source_mask: Matrix::new_from_f32_on(
			runtime,
			[batch_size * heads * source_length, source_length],
			&batch.source_mask,
		)?,
		cross_mask: Matrix::new_from_f32_on(
			runtime,
			[batch_size * heads * target_length, source_length],
			&batch.cross_mask,
		)?,
	})
}
