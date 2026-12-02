//! SCAN variable-length seq2seq workload: word-level command-to-action
//! translation with right-padding, additive key-padding masks, masked
//! cross-entropy, greedy decoding, exact-match evaluation, and checkpoint
//! reload. The variable-length companion to the fixed-length seq2seq
//! tutorial — the workload that qualifies the padding/mask contract.

use oa::ml::{LossMetric, Module, Training, TrainingConfig};
use oa::{Cli, Matrix};

use oasdk::ml::scan::{
	BOS, EOS, ScanGeometry, Vocab, build_batch, decode_examples, tokenize, upload_batch,
};

const MODEL_WIDTH: usize = 64;
const HIDDEN_WIDTH: usize = 128;
const NUM_HEADS: usize = 4;
const NUM_LAYERS: usize = 2;
const TRAINING_STEPS: usize = 3000;
const BATCH_SIZE: usize = 32;
const EVAL_EXAMPLES: usize = 100;
const SEED: u64 = 0x5CA4_E2C0;

#[derive(Default)]
struct ScanConfig {
	steps: u64,
	batch: u64,
	lr: f32,
	eval: u64,
}

fn main() -> oa::Result<()> {
	let mut cli = Cli::new(
		"ex_nlp_scan_seq2seq",
		"OA Example — SCAN variable-length seq2seq",
	);
	cli.add_option(
		"--steps",
		|c: &mut ScanConfig| &mut c.steps,
		"training steps",
	);
	cli.add_option("--batch", |c: &mut ScanConfig| &mut c.batch, "batch size");
	cli.add_option("--lr", |c: &mut ScanConfig| &mut c.lr, "learning rate");
	cli.add_option(
		"--eval",
		|c: &mut ScanConfig| &mut c.eval,
		"evaluation examples",
	);
	if !cli.parse() {
		return Ok(());
	}
	let steps = if cli.config().steps > 0 {
		cli.config().steps as usize
	} else {
		TRAINING_STEPS
	};
	let batch_size = if cli.config().batch > 0 {
		cli.config().batch as usize
	} else {
		BATCH_SIZE
	};
	let lr = if cli.config().lr > 0.0 {
		cli.config().lr
	} else {
		0.003
	};
	let eval_examples = if cli.config().eval > 0 {
		cli.config().eval as usize
	} else {
		EVAL_EXAMPLES
	};

	// Variable-length data: word-level tokenization over the simple split.
	println!("loading SCAN simple split (fetch + verify on first use)…");
	let train_decoded = oads::Scan::decode(&oads::ScanConfig {
		split: oads::ScanSplit::Train,
		cache_dir: None,
	})
	.map_err(|error| oa::Error::data_loss(error.to_string()))?;
	let test_decoded = oads::Scan::decode(&oads::ScanConfig {
		split: oads::ScanSplit::Test,
		cache_dir: None,
	})
	.map_err(|error| oa::Error::data_loss(error.to_string()))?;
	let (train_commands, train_actions) = decode_examples(&train_decoded)?;
	let (test_commands, test_actions) = decode_examples(&test_decoded)?;
	let source_vocab = Vocab::build(&train_commands, 1); // 0 = PAD
	let mut action_plus_special = train_actions.clone();
	for words in &mut action_plus_special {
		let _ = words;
	}
	let target_vocab = Vocab::build(&train_actions, 3); // 0 PAD, 1 BOS, 2 EOS
	let train_examples = tokenize(
		&train_commands,
		&train_actions,
		&source_vocab,
		&target_vocab,
	)?;
	let geometry = ScanGeometry::measure(&train_examples);
	println!(
		"train: {} examples · source vocab {} · target vocab {}",
		train_examples.len(),
		source_vocab.len() + 1,
		target_vocab.len() + 3,
	);
	println!(
		"geometry: source length {} · target length {}",
		geometry.source_length, geometry.target_length,
	);

	// The test split stays inside the train-derived geometry on the simple
	// split; verify rather than assume, since masks depend on it.
	let test_examples = tokenize(&test_commands, &test_actions, &source_vocab, &target_vocab);
	let test_examples = match test_examples {
		Ok(examples) => examples,
		Err(error) => {
			println!("test split exceeds train vocabulary: {error} — skipping those rows");
			let mut kept_commands = Vec::new();
			let mut kept_actions = Vec::new();
			for (command, actions) in test_commands.iter().zip(test_actions.iter()) {
				let covered = command
					.iter()
					.all(|word| source_vocab.tokens.contains_key(word))
					&& actions
						.iter()
						.all(|word| target_vocab.tokens.contains_key(word));
				if covered {
					kept_commands.push(command.clone());
					kept_actions.push(actions.clone());
				}
			}
			tokenize(&kept_commands, &kept_actions, &source_vocab, &target_vocab)?
		}
	};

	let runtime = oa::Runtime::new()?;
	oa::Runtime::set_default(runtime.clone());
	let model = oa::ml::nn::EncoderDecoder::new_with_seed(
		source_vocab.len() + 1,
		target_vocab.len() + 3,
		geometry.source_length,
		geometry.target_length,
		MODEL_WIDTH,
		HIDDEN_WIDTH,
		NUM_LAYERS,
		NUM_HEADS,
		1.0e-5,
		SEED,
	)?;
	let mut optimizer = oa::ml::AdamW::new(model.all_parameters()?, lr)?;

	println!("\n=== SCAN variable-length seq2seq ===");
	println!("model: EncoderDecoder width {MODEL_WIDTH} · {NUM_LAYERS} layers · {NUM_HEADS} heads");
	println!(
		"params: {} · optimizer AdamW(lr={lr})",
		model.num_parameters()?
	);
	println!("training: {steps} steps · batch {batch_size} · masked loss + key-padding masks\n");

	let mut loss_metric = LossMetric::default();
	let mut training = Training::new(
		&runtime,
		&mut optimizer,
		TrainingConfig {
			total_steps: steps as u64,
			batch_size: batch_size as u64,
			sequence_length: (geometry.source_length + geometry.target_length) as u64,
			sequence_unit: "token".into(),
			timer_name: "scan_seq2seq_training_step".into(),
			..TrainingConfig::default()
		},
	)?;
	training.add_metric(&mut loss_metric);

	let mut sampler = ScanSampler::new(SEED ^ 0x5EED, train_examples.len());
	let mut initial_loss = 0.0_f32;
	for _ in 0..steps {
		assert!(training.step(
			|| {
				let indices = sampler.next_batch(batch_size);
				let picked = indices
					.iter()
					.map(|index| &train_examples[*index])
					.collect::<Vec<_>>();
				let batch = build_batch(&picked, &geometry, NUM_HEADS)?;
				upload_batch(&runtime, &batch, batch_size, &geometry, NUM_HEADS)
			},
			|tensors| {
				let tape = oa::ml::GradientTape::new();
				let logits = model.forward_masked(
					&tensors.source,
					&tensors.target,
					&tensors.source_mask,
					&tensors.cross_mask,
				)?;
				let loss = oa::ml::loss::cross_entropy_masked(
					&logits,
					&tensors.labels,
					&tensors.loss_mask,
					tensors.valid_count,
				)?;
				tape.backward(&loss)?;
				Ok(loss)
			},
		)?);
		let snapshot = training.snapshot();
		if snapshot.step_count() == 1 {
			initial_loss = snapshot.last_loss().unwrap_or_default();
		}
		if snapshot.step_count().is_multiple_of(50) {
			println!(
				"  step {} · loss {:.4}",
				snapshot.step_count(),
				snapshot.last_loss().unwrap_or_default()
			);
		}
	}
	let training_result = training.finish()?;
	let final_loss = training_result.last_loss().unwrap_or_default();
	println!("\ntraining: loss {initial_loss:.4} → {final_loss:.4}");

	// Greedy exact-match evaluation with per-example masks.
	let mut exact = 0_usize;
	let mut evaluated = 0_usize;
	for example in test_examples.iter().take(eval_examples) {
		if example.command.len() > geometry.source_length
			|| example.actions.len() + 2 > geometry.target_length
		{
			continue;
		}
		evaluated += 1;
		let prediction = greedy_decode(&runtime, &model, example, &geometry)?;
		if prediction == example.actions {
			exact += 1;
		}
		if evaluated <= 3 {
			println!(
				"  probe {evaluated}: expected {:?} got {:?} (command {:?})",
				example.actions, prediction, example.command,
			);
		}
	}
	let accuracy = exact as f32 / evaluated.max(1) as f32;
	println!(
		"evaluation: greedy exact-match {exact}/{evaluated} ({:.1}%)",
		accuracy * 100.0,
	);

	// Checkpoint reload: serialized state must restore bitwise behavior.
	let checkpoint = oa::Path::var_rel("checkpoints/scan_seq2seq");
	let optimizer = oa::ml::AdamW::new(model.all_parameters()?, lr)?;
	oa::ml::save_checkpoint(&checkpoint, &model, &optimizer)?;
	let reloaded = oa::ml::nn::EncoderDecoder::new_with_seed(
		source_vocab.len() + 1,
		target_vocab.len() + 3,
		geometry.source_length,
		geometry.target_length,
		MODEL_WIDTH,
		HIDDEN_WIDTH,
		NUM_LAYERS,
		NUM_HEADS,
		1.0e-5,
		SEED.wrapping_add(1),
	)?;
	let mut reloaded_optimizer = oa::ml::AdamW::new(reloaded.all_parameters()?, lr)?;
	oa::ml::load_checkpoint(&checkpoint, &reloaded, &mut reloaded_optimizer)?;
	let probe = &test_examples[0];
	let before = greedy_decode(&runtime, &model, probe, &geometry)?;
	let after = greedy_decode(&runtime, &reloaded, probe, &geometry)?;
	let reload_exact = before == after;
	println!("reload: checkpoint round-trip exact = {reload_exact}");

	// Qualification gates.
	let baseline = (target_vocab.len() as f64).ln();
	println!(
		"\nrandom-loss baseline ln({}) = {baseline:.4}",
		target_vocab.len()
	);
	let gates = [
		(
			"loss decreased substantially",
			final_loss < initial_loss * 0.5,
		),
		("exact-match above 50%", accuracy > 0.5),
		("checkpoint round-trip exact", reload_exact),
	];
	let mut pass = true;
	for (name, ok) in gates {
		println!("  {} {}", if ok { "PASS" } else { "FAIL" }, name);
		pass &= ok;
	}
	if !pass {
		return Err(oa::Error::failed_precondition(
			"SCAN seq2seq qualification gates failed",
		));
	}
	println!("\nSCAN variable-length seq2seq qualification passed");
	Ok(())
}

/// Greedy-decode one example: encode once with the key-padding mask, then
/// step the causal decoder, reading the argmax at the frontier position.
fn greedy_decode(
	runtime: &oa::Runtime,
	model: &oa::ml::nn::EncoderDecoder,
	example: &oasdk::ml::scan::ScanExample,
	geometry: &ScanGeometry,
) -> oa::Result<Vec<u32>> {
	let heads = NUM_HEADS;
	let mut source = vec![0_u32; geometry.source_length];
	for (position, token) in example.command.iter().enumerate() {
		source[position] = *token;
	}
	let keys = geometry.source_length;
	let mut mask_values = vec![0.0_f32; heads * keys * keys];
	for row in 0..heads * keys {
		for key in example.command.len()..keys {
			mask_values[row * keys + key] = oasdk::ml::scan::MASK_PADDING;
		}
	}
	let source_mask = Matrix::new_from_f32_on(runtime, [heads * keys, keys], &mask_values)?;
	let source_matrix = Matrix::new_from_slice_on(runtime, [1, geometry.source_length], &source)?;
	let encoder_output = model.encode_masked(&source_matrix, &source_mask)?;

	let target_length = geometry.target_length;
	let mut decoded = vec![0_u32; target_length];
	decoded[0] = BOS;
	let mut produced = Vec::new();
	// Cross mask: the same key-padding pattern repeated per query row,
	// invariant across decode positions.
	let rows = heads * target_length;
	let mut cross_values = vec![0.0_f32; rows * keys];
	for row in 0..rows {
		for key in example.command.len()..keys {
			cross_values[row * keys + key] = oasdk::ml::scan::MASK_PADDING;
		}
	}
	let cross_mask = Matrix::new_from_f32_on(runtime, [rows, keys], &cross_values)?;
	for position in 0..target_length - 1 {
		let prefix = Matrix::new_from_slice_on(runtime, [1, target_length], &decoded)?;
		let logits = model.decode_masked(&prefix, &encoder_output, &cross_mask)?;
		let width = model.target_vocab_size();
		let values = logits.read_f32()?;
		let row = &values[position * width..(position + 1) * width];
		let next = row
			.iter()
			.enumerate()
			.max_by(|left, right| left.1.total_cmp(right.1))
			.map(|(index, _)| index as u32)
			.expect("nonempty vocabulary logits");
		produced.push(next);
		if next == EOS {
			break;
		}
		decoded[position + 1] = next;
	}
	// Drop the trailing EOS from the produced sequence for exact comparison.
	if produced.last() == Some(&EOS) {
		produced.pop();
	}
	Ok(produced)
}

/// Deterministic index sampler with reshuffled epochs.
struct ScanSampler {
	state: u64,
	order: Vec<usize>,
	cursor: usize,
}

impl ScanSampler {
	fn new(seed: u64, count: usize) -> Self {
		let mut sampler = Self {
			state: seed,
			order: (0..count).collect(),
			cursor: count,
		};
		sampler.shuffle();
		sampler.cursor = 0;
		sampler
	}

	fn next(&mut self) -> usize {
		self.state = self
			.state
			.wrapping_mul(6364136223846793005)
			.wrapping_add(1442695040888963407);
		(self.state >> 33) as usize
	}

	fn shuffle(&mut self) {
		for index in (1..self.order.len()).rev() {
			let swap = self.next() % (index + 1);
			self.order.swap(index, swap);
		}
	}

	fn next_batch(&mut self, batch: usize) -> Vec<usize> {
		let mut indices = Vec::with_capacity(batch);
		for _ in 0..batch {
			if self.cursor >= self.order.len() {
				self.shuffle();
				self.cursor = 0;
			}
			indices.push(self.order[self.cursor]);
			self.cursor += 1;
		}
		indices
	}
}
