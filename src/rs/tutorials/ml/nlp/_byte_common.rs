use oa::ml::{LossMetric, Module, ProgressBarCallback, SummaryCallback, Training, TrainingConfig};
use oa::plot::{Figure, FigureConfig, LineStyle, Theme};
use oa::{Color, LogMetrics};
use oasdk::ml::nlp;

#[derive(Default)]
struct Options {
	steps: usize,
	plot: String,
}

pub struct Tutorial<'text> {
	pub title: &'text str,
	pub description: &'text str,
	pub timer_name: &'text str,
	pub checkpoint_stem: &'text str,
	pub learning_rate: f32,
	pub expected_loss: f32,
	pub loss_tolerance: f32,
	pub expected_accuracy: f32,
	pub expected_generation: &'text [u8],
}

pub fn run<M: Module>(
	tutorial: Tutorial<'_>,
	construct: impl Fn() -> oa::Result<M>,
) -> oa::Result<()> {
	let Tutorial {
		title,
		description,
		timer_name,
		checkpoint_stem,
		learning_rate,
		expected_loss,
		loss_tolerance,
		expected_accuracy,
		expected_generation,
	} = tutorial;
	let mut cli = oa::Cli::new("tu_nlp_byte", title);
	cli.add_option(
		"--steps",
		|options: &mut Options| &mut options.steps,
		"training steps (default 300)",
	);
	cli.add_option(
		"--plot",
		|options: &mut Options| &mut options.plot,
		"render the loss curve to an image file",
	);
	if !cli.parse() {
		return Ok(());
	}
	let steps = if cli.config().steps == 0 {
		nlp::TRAINING_STEPS
	} else {
		cli.config().steps
	};
	let runtime = oa::Runtime::new()?;
	oa::Runtime::set_default(runtime.clone());
	let model = construct()?;
	// Complete asynchronous parameter initialization before isolated capture.
	runtime.checkpoint()?.wait()?;
	let mut optimizer = oa::ml::AdamW::new(model.all_parameters()?, learning_rate)?;
	let mut sampler = nlp::ByteSampler::new(nlp::BATCH_SIZE)?;

	println!("\n╔══════════════════════════════════════════════════════════════════╗");
	println!("║  {title:<62}║");
	println!("╚══════════════════════════════════════════════════════════════════╝\n");
	println!("tokenizer: raw bytes · vocab={}", oa::ml::byte::VOCAB_SIZE);
	println!("Task: dense next-byte prediction at every position\n");
	println!("Model: {description}");
	println!(
		"params: {}    Optimizer: AdamW(lr={learning_rate})\n",
		model.num_parameters()?
	);

	let mut loss_metric = LossMetric::default();
	let mut progress = ProgressBarCallback::default();
	let mut summary_callback = SummaryCallback::new();
	let mut training = Training::new(
		&runtime,
		&mut optimizer,
		TrainingConfig {
			total_steps: steps as u64,
			batch_size: nlp::BATCH_SIZE as u64,
			sequence_length: nlp::CONTEXT_LENGTH as u64,
			sequence_unit: "byte token".into(),
			source_unit: "byte".into(),
			source_units_per_sample: nlp::CONTEXT_LENGTH as f64,
			timer_name: timer_name.into(),
			enable_gpu_timing: true,
			..TrainingConfig::default()
		},
	)?;
	training.add_metric(&mut loss_metric);
	training.add_callback(&mut progress);
	training.add_callback(&mut summary_callback);

	let mut metrics = LogMetrics::new();
	let log_dir = oa::Path::var_rel(format!("log/nlp/{timer_name}"));
	if let Err(e) = metrics.open(&log_dir) {
		eprintln!("[OA] metrics unavailable: {e}");
	}

	let mut initial_loss = 0.0_f32;
	let mut loss_curve = Vec::new();
	let mut last_input = Vec::new();
	let mut last_target = Vec::new();
	for _ in 0..steps {
		assert!(training.step(
			|| {
				let (input_values, target_values) = sampler.next_values()?;
				last_input.clone_from(&input_values);
				last_target.clone_from(&target_values);
				Ok((
					oa::Matrix::new_from_slice([nlp::BATCH_SIZE, nlp::CONTEXT_LENGTH], &input_values)?,
					oa::Matrix::new_from_slice([nlp::BATCH_SIZE * nlp::CONTEXT_LENGTH], &target_values)?,
				))
			},
			|(input, target)| {
				let tape = oa::ml::GradientTape::new();
				let logits = model.forward(&input)?;
				let loss = oa::ml::loss::cross_entropy(&logits, &target)?;
				tape.backward(&loss)?;
				Ok(loss)
			},
		)?);
		let snap = training.snapshot();
		if snap.step_count() == 1 {
			initial_loss = snap.last_loss().unwrap_or_default();
		}
		if let Some(loss) = snap.last_loss() {
			loss_curve.push(loss);
			metrics.log_scalar("loss", snap.step_count() as i64, loss as f64);
		}
	}
	let program_diagnostics = training
		.training_program()
		.map(|program| program.diagnostics());
	let result = training.finish()?;
	let final_training_loss = result.last_loss().unwrap_or_default();

	let input = oa::Matrix::new_from_slice([nlp::BATCH_SIZE, nlp::CONTEXT_LENGTH], &last_input)?;
	let target = oa::Matrix::new_from_slice([nlp::BATCH_SIZE * nlp::CONTEXT_LENGTH], &last_target)?;
	let logits = model.forward(&input)?;
	let accuracy = nlp::accuracy(&logits, &target)?;
	let evaluation_loss = oa::ml::loss::cross_entropy(&logits, &target)?.read_f32()?[0];
	let generated = nlp::generate_bytes_greedy(
		&runtime,
		&model,
		nlp::GENERATION_PROMPT.as_bytes(),
		nlp::GENERATION_LENGTH,
	)?;

	println!("\nEvaluation:");
	println!(
		"  Random-loss baseline ln({}) = {:.4}",
		oa::ml::byte::VOCAB_SIZE,
		(oa::ml::byte::VOCAB_SIZE as f64).ln()
	);
	println!("  byte-token accuracy: {:.1}%", accuracy * 100.0);
	println!("  post-update evaluation loss: {evaluation_loss:.6}");
	println!(
		"\nGeneration:\n  prompt: {:?}\n  generated: {:?}",
		nlp::GENERATION_PROMPT,
		String::from_utf8_lossy(&generated)
	);
	if let Some(diagnostics) = program_diagnostics {
		println!(
			"program: {} nodes · {} recording · {} cache hits · {} uploads",
			diagnostics.node_count(),
			diagnostics.command_recording_count(),
			diagnostics.command_cache_hit_count(),
			diagnostics.input_upload_count(),
		);
	}

	let plot_path = cli.config().plot.as_str();
	if !plot_path.is_empty() {
		write_loss_curve(&loss_curve, title, oa::ml::byte::VOCAB_SIZE, plot_path)?;
		println!("plot: {plot_path}");
	}

	let checkpoint = oa::Path::temp().join(format!("{checkpoint_stem}-{}.oam", std::process::id()));
	oa::ml::save_checkpoint(&checkpoint, &model, &optimizer)?;
	let reloaded = construct()?;
	let mut reloaded_optimizer = oa::ml::AdamW::new(reloaded.all_parameters()?, learning_rate)?;
	oa::ml::load_checkpoint(&checkpoint, &reloaded, &mut reloaded_optimizer)?;
	assert_eq!(reloaded_optimizer.step_count(), optimizer.step_count());
	assert_eq!(
		nlp::accuracy(&reloaded.forward(&input)?, &target)?,
		accuracy
	);
	assert_eq!(
		nlp::generate_bytes_greedy(
			&runtime,
			&reloaded,
			nlp::GENERATION_PROMPT.as_bytes(),
			nlp::GENERATION_LENGTH,
		)?,
		generated
	);
	oa::Filesystem::remove_file(&checkpoint).expect("remove completed Byte checkpoint");
	println!("checkpoint: optimizer step, accuracy, and exact generation restored");

	assert!(initial_loss > 5.0);
	assert!(final_training_loss < initial_loss);
	assert!(evaluation_loss.is_finite());
	// Exact canonical convergence applies to the complete 300-step recipe.
	if steps == nlp::TRAINING_STEPS {
		assert!((evaluation_loss - expected_loss).abs() < loss_tolerance);
		assert!((accuracy - expected_accuracy).abs() < 0.001);
		assert_eq!(generated, expected_generation);
	}
	if oa::EnvFlag::is_set("OA_JIT_TRACE") {
		println!("fusion census: {}", runtime.fusion_stats());
	}
	Ok(())
}

/// Render the recorded loss curve through `oa::plot` — the same headless GPU
/// composition `tu_viewer_video` uses for its poster asset.
fn write_loss_curve(
	loss_curve: &[f32],
	title: &str,
	vocab_size: usize,
	path: &str,
) -> oa::Result<()> {
	let mut fig = Figure::new(FigureConfig {
		title: format!("{title} training"),
		width: 960,
		height: 540,
		theme: Theme::Dark,
		..Default::default()
	});
	fig.title(&format!("{title} — dense next-token LM"));
	let steps: Vec<f32> = (1..=loss_curve.len()).map(|s| s as f32).collect();
	let ax = fig.ax(0, 0);
	ax.title("training loss");
	ax.x_label("optimizer step");
	ax.y_label("cross entropy");
	ax.grid(true);
	ax.legend(true);
	let baseline = (vocab_size as f32).ln();
	let peak_loss = loss_curve.iter().copied().fold(baseline, f32::max);
	ax.limits(0.0, loss_curve.len() as f32 + 1.0, 0.0, peak_loss + 0.3);
	ax.plot_xy(
		&steps,
		loss_curve,
		LineStyle {
			color: Color::new(0.24, 0.65, 1.0, 1.0),
			label: "train".to_owned(),
			width: 1.6,
			antialias_samples: 4,
			..Default::default()
		},
	);
	ax.plot_xy(
		&[
			*steps.first().unwrap_or(&0.0),
			*steps.last().unwrap_or(&1.0),
		],
		&[baseline, baseline],
		LineStyle {
			color: Color::new(0.565, 0.565, 0.565, 1.0),
			label: format!("ln({vocab_size}) baseline"),
			width: 1.35,
			antialias_samples: 4,
			..Default::default()
		},
	);
	fig.save_to(path)
}
