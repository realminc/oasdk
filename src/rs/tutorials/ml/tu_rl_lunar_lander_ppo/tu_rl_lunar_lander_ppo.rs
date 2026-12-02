use std::path::PathBuf;
use std::time::Instant;

use oa::ml::{
	AdamW, CategoricalActorCritic, CategoricalActorCriticConfig, Module,
	environment::Environment,
	evaluation::{PolicyEvaluationConfig, PolicyEvaluationMetrics, evaluate_categorical},
	training::{PpoTrainer, PpoTrainerConfig, RolloutTrainingPhase},
};
use oa::runtime::SdlWindow;
use oa::{
	DeviceSelection, Matrix, Result, Runtime, RuntimeRequirements, Viewer, ViewerConfig, ViewerMode,
};
use oasdk::ml::rl::{
	LUNAR_LANDER_2D_ACTION_COUNT, LUNAR_LANDER_2D_OBSERVATION_SIZE, LunarLander2d,
	LunarLander2dConfig, LunarLander2dFrameState, LunarLander2dLiveSource, LunarLander2dOutcome,
	read_lane0_frame,
};

mod plots;

const ENVIRONMENTS: u32 = 64;
const HORIZON: usize = 128;
const LIVE_COLLECTION_STEPS: usize = 8;
const DEFAULT_ROLLOUTS: u64 = 300;
const UPDATE_EPOCHS: u64 = 4;
const EVALUATION_INTERVAL: u64 = 20;
const HIDDEN_SIZE: usize = 64;
const TRAINING_SEED: u64 = 0x1a2b_3c4d;
const EVALUATION_SEED: u64 = 0x0e7a_2d01;
const DEMO_SEED: u64 = 104;
const LEARNING_RATE: f32 = 3.0e-4;
const EVALUATION_HORIZON: usize = 600;

struct CliOptions {
	train: bool,
	rollouts: u64,
	output: PathBuf,
	viewer: bool,
	skip_plots: bool,
	device: DeviceSelection,
}

fn parse_args() -> Result<CliOptions> {
	let mut args = std::env::args().skip(1).peekable();
	let default_live_training = args.peek().is_none();
	let mut options = CliOptions {
		train: default_live_training,
		rollouts: DEFAULT_ROLLOUTS,
		output: PathBuf::from("var/tutorials/rl_lunar_lander_ppo/rust"),
		viewer: default_live_training,
		skip_plots: false,
		device: DeviceSelection::Automatic,
	};
	while let Some(arg) = args.next() {
		match arg.as_str() {
			"--train" => options.train = true,
			"--rollouts" => {
				let value = args
					.next()
					.ok_or_else(|| oa::Error::invalid_argument("--rollouts requires a value"))?;
				options.rollouts = value
					.parse::<u64>()
					.map_err(|_| oa::Error::invalid_argument("invalid --rollouts integer"))?;
				options.train = true;
			}
			"--output" => {
				let value = args
					.next()
					.ok_or_else(|| oa::Error::invalid_argument("--output requires a path"))?;
				options.output = PathBuf::from(value);
				options.train = true;
			}
			"--device-index" => {
				let value = args
					.next()
					.ok_or_else(|| oa::Error::invalid_argument("--device-index requires a value"))?;
				options.device = DeviceSelection::Index(
					value
						.parse()
						.map_err(|_| oa::Error::invalid_argument("invalid --device-index integer"))?,
				);
			}
			"--viewer" => options.viewer = true,
			"--viewer-only" => {
				options.train = false;
				options.viewer = true;
			}
			"--skip-plots" => {
				options.skip_plots = true;
				options.train = true;
			}
			"-h" | "--help" => {
				println!(
					"Usage: tu_rl_lunar_lander_ppo [--train] [--rollouts N] [--output DIR] [--viewer] [--viewer-only] [--skip-plots] [--device-index N]\n  default (no flags): train PPO with the Vulkan viewer"
				);
				std::process::exit(0);
			}
			other => {
				return Err(oa::Error::invalid_argument(format!(
					"unknown argument: {other}"
				)));
			}
		}
	}
	Ok(options)
}

fn create_runtime(
	presentation: bool,
	device: DeviceSelection,
) -> Result<(Runtime, Option<SdlWindow>)> {
	if presentation {
		let probe = SdlWindow::new_hidden("OA · Lunar Lander 2D", 64, 64)?;
		let extensions = probe.required_instance_extensions()?;
		let runtime = Runtime::builder()
			.devices(device)
			.requirements(RuntimeRequirements::default().presentation())
			.instance_extensions(extensions)
			.build()?;
		// Keep SDL video initialized until the viewer closes.
		Ok((runtime, Some(probe)))
	} else {
		Ok((Runtime::builder().devices(device).build()?, None))
	}
}

fn evaluate(
	runtime: &Runtime,
	model: &CategoricalActorCritic,
	seed: u64,
) -> Result<PolicyEvaluationMetrics> {
	let mut environment = LunarLander2d::new(
		runtime,
		LunarLander2dConfig {
			environments: ENVIRONMENTS,
			max_episode_steps: EVALUATION_HORIZON as u32,
			seed,
			..LunarLander2dConfig::default()
		},
	)?;
	let initialized = environment.submit()?;
	environment.wait(&initialized)?;
	let result = evaluate_categorical(
		&mut environment,
		model,
		PolicyEvaluationConfig {
			horizon: EVALUATION_HORIZON,
			seed,
		},
	)?;
	environment.close()?;
	Ok(result)
}

fn argmax_action(logits: &[f32]) -> i32 {
	logits
		.iter()
		.take(LUNAR_LANDER_2D_ACTION_COUNT)
		.enumerate()
		.max_by(|(_, a), (_, b)| a.total_cmp(b))
		.map(|(idx, _)| idx as i32)
		.unwrap_or(0)
}

/// Record one greedy 1-lane GPU episode for 2D Vulkan filmstrips and telemetry plots.
fn record_episode(
	runtime: &Runtime,
	model: &CategoricalActorCritic,
	seed: u64,
) -> Result<(Vec<LunarLander2dFrameState>, [f32; 4])> {
	let mut env = LunarLander2d::new(
		runtime,
		LunarLander2dConfig {
			environments: 1,
			max_episode_steps: EVALUATION_HORIZON as u32,
			seed,
			..LunarLander2dConfig::default()
		},
	)?;
	let init = env.submit()?;
	env.wait(&init)?;
	let first = read_lane0_frame(&env, seed, 0, 0, 0, false, false, Vec::new())?;
	let mut frames = vec![first];
	let mut trail = Vec::new();
	let mut action_counts = [0.0_f32; 4];

	for step in 1..=(EVALUATION_HORIZON as u32) {
		let logits = model.forward(env.observation())?.read_f32()?;
		let action = argmax_action(&logits);
		action_counts[action as usize] += 1.0;

		if let Some(prev) = frames.last()
			&& step.is_multiple_of(3)
		{
			trail.push([prev.x, prev.y]);
		}

		let action_matrix = Matrix::new_from_slice_on(runtime, [1], &[action])?;
		let transition = env.step(&action_matrix)?;
		let event = env.submit()?;
		env.wait(&event)?;
		let terminated = transition.terminated().read::<u8>()?[0] != 0;
		let truncated = transition.truncated().read::<u8>()?[0] != 0;
		let frame = read_lane0_frame(
			&env,
			seed,
			0,
			action,
			step,
			terminated,
			truncated,
			trail.clone(),
		)?;
		frames.push(frame);
		if terminated || truncated {
			break;
		}
	}
	env.close()?;
	Ok((frames, action_counts))
}

fn pick_filmstrip_frames(
	frames: &[LunarLander2dFrameState],
	stage_titles: [&str; 4],
) -> Vec<(String, LunarLander2dFrameState)> {
	let last = frames.len().saturating_sub(1);
	let indices = [0, last / 3, (last * 2) / 3, last];
	stage_titles
		.into_iter()
		.zip(indices)
		.map(|(title, idx)| {
			let f = frames[idx].clone();
			let caption = format!(
				"{title} (step {}, alt {:.1}m, {})",
				f.step,
				(f.y - 0.70).max(0.0),
				f.outcome.label()
			);
			(caption, f)
		})
		.collect()
}

fn run_viewer(runtime: &Runtime, source: &mut LunarLander2dLiveSource<'_>) -> Result<()> {
	let mut viewer = Viewer::new(ViewerConfig {
		mode: ViewerMode::Live,
		title: "OA · Lunar Lander 2D PPO".to_owned(),
		width: 1280,
		height: 720,
		show_help: false,
		show_stats: false,
		show_timeline: false,
		..ViewerConfig::default()
	});
	viewer.set_live_source(source);
	viewer.run(runtime)
}

fn main() -> Result<()> {
	let options = parse_args()?;
	let open_viewer = !options.train || options.viewer;
	let (runtime, _presentation_probe) = create_runtime(open_viewer, options.device)?;
	Runtime::set_default(runtime.clone());

	if !options.train {
		let mut source = LunarLander2dLiveSource::new(&runtime, None, DEMO_SEED)?;
		return run_viewer(&runtime, &mut source);
	}

	let model = CategoricalActorCritic::new(CategoricalActorCriticConfig {
		observation_size: LUNAR_LANDER_2D_OBSERVATION_SIZE,
		action_count: LUNAR_LANDER_2D_ACTION_COUNT,
		hidden_size: HIDDEN_SIZE,
		seed: TRAINING_SEED,
	})?;
	let mut optimizer = AdamW::new_with_hyperparameters(
		model.all_parameters()?,
		LEARNING_RATE,
		0.9,
		0.999,
		1.0e-8,
		0.0,
	)?;

	println!("\nOA reinforcement learning — LunarLander-2D PPO");
	println!(
		"  actor-critic: {} -> {} -> {} · {} discrete actions · {} GPU envs x {} horizon x {} rollouts",
		LUNAR_LANDER_2D_OBSERVATION_SIZE,
		HIDDEN_SIZE,
		HIDDEN_SIZE,
		LUNAR_LANDER_2D_ACTION_COUNT,
		ENVIRONMENTS,
		HORIZON,
		options.rollouts,
	);

	let before = evaluate(&runtime, &model, EVALUATION_SEED)?;
	println!(
		"  untrained: mean return {:+.2} ({} completed episodes)",
		before.mean_completed_return, before.completed_episodes,
	);

	let untrained_frames = if options.skip_plots {
		Vec::new()
	} else {
		record_episode(&runtime, &model, DEMO_SEED)?.0
	};

	let mut environment = LunarLander2d::new(
		&runtime,
		LunarLander2dConfig {
			environments: ENVIRONMENTS,
			max_episode_steps: EVALUATION_HORIZON as u32,
			seed: TRAINING_SEED,
			..LunarLander2dConfig::default()
		},
	)?;

	if options.viewer {
		// Commit the initial reset before creating the viewer's playback environment.
		let initialized = environment.submit()?;
		environment.wait(&initialized)?;
	}
	let mut eval_rollouts = vec![0.0_f32];
	let mut eval_returns = vec![before.mean_completed_return];
	let mut total_losses = Vec::with_capacity(options.rollouts as usize);
	let mut entropies = Vec::with_capacity(options.rollouts as usize);
	let mut final_eval: Option<PolicyEvaluationMetrics> = None;

	let started = Instant::now();
	let mut wall = started.elapsed();
	let snapshot = {
		let mut trainer = PpoTrainer::new(
			&runtime,
			&model,
			&mut optimizer,
			PpoTrainerConfig {
				rollouts: options.rollouts,
				horizon: HORIZON,
				environments: ENVIRONMENTS as usize,
				update_epochs: UPDATE_EPOCHS,
				observation_shape: vec![LUNAR_LANDER_2D_OBSERVATION_SIZE],
				seed: TRAINING_SEED,
				enable_gpu_timing: true,
				gae: oa::ml::advantage::GaeConfig {
					gamma: 0.995,
					..oa::ml::advantage::GaeConfig::default()
				},
				..PpoTrainerConfig::default()
			},
		)?;
		let mut last_recorded = 0_u64;
		let mut collected = 0;
		let mut first_frame = options.viewer;
		let collection_steps = if options.viewer {
			LIVE_COLLECTION_STEPS
		} else {
			HORIZON
		};
		let mut advance = || -> Result<Option<(Option<LunarLander2dFrameState>, [String; 4])>> {
			if trainer.is_done() {
				return Ok(None);
			}
			if std::mem::take(&mut first_frame) {
				return Ok(Some((
					None,
					[
						format!("Rollout: 0/{}", options.rollouts),
						"Starting PPO".into(),
						"Loss: —".into(),
						format!("Eval: {:.1}", before.mean_completed_return),
					],
				)));
			}
			let mut frame = None;
			if trainer.needs_collection() || collected != 0 {
				if environment.execution().submission_count() == 0
					&& !environment.execution().has_active_recording()
					&& !environment.holds_committed_state()
				{
					environment.reset(TRAINING_SEED)?;
				}
				environment.begin()?;
				if collected == 0 {
					trainer.begin_collection()?;
				}
				let end = (collected + collection_steps).min(HORIZON);
				let mut preview_action = None;
				for step in collected..end {
					let selected = trainer.act(environment.observation())?;
					let transition = environment.step(&selected.action)?;
					trainer.observe(
						transition.observation(),
						transition.next_observation(),
						transition.reward(),
						transition.terminated(),
						transition.truncated(),
						&selected,
					)?;
					environment.reset_completed()?;
					if options.viewer && step + 1 == end {
						preview_action = Some(selected.action);
					}
				}
				if end == HORIZON {
					trainer.end_collection()?;
				}
				// Release the recorder and retire this batch before drawing the preview.
				let event = environment.submit()?;
				environment.wait(&event)?;
				if let Some(action) = preview_action {
					frame = Some(read_lane0_frame(
						&environment,
						TRAINING_SEED,
						environment.episode_index().read::<u32>()?[0],
						action.read::<i32>()?[0],
						environment.episode_steps().read::<u32>()?[0],
						false,
						false,
						Vec::new(),
					)?);
				}
				if end < HORIZON {
					collected = end;
					let metrics = trainer.metrics();
					return Ok(Some((
						frame,
						[
							format!("Rollout: {}/{}", metrics.rollout, options.rollouts),
							format!("Collect: {end}/{HORIZON}"),
							format!("Loss: {:.3}", metrics.total_loss),
							format!(
								"Eval: {:.1}",
								eval_returns.last().copied().unwrap_or_default()
							),
						],
					)));
				}
				collected = 0;
			}
			trainer.update()?;
			let metrics = trainer.metrics();
			if trainer.phase() != RolloutTrainingPhase::Update && metrics.rollout != last_recorded {
				last_recorded = metrics.rollout;
				total_losses.push(metrics.total_loss);
				entropies.push(metrics.entropy);
				let is_final = metrics.rollout == options.rollouts;
				let should_eval = is_final || metrics.rollout.is_multiple_of(EVALUATION_INTERVAL);
				if should_eval {
					println!(
						"  evaluating rollout {}/{}",
						metrics.rollout, options.rollouts
					);
					let eval = evaluate(&runtime, &model, EVALUATION_SEED)?;
					eval_rollouts.push(metrics.rollout as f32);
					eval_returns.push(eval.mean_completed_return as f32);
					println!(
						"  rollout {}/{} · loss {:.5} · eval return {:.2}",
						metrics.rollout, options.rollouts, metrics.total_loss, eval.mean_completed_return,
					);
					if is_final {
						final_eval = Some(eval);
					}
				}
			}
			wall = started.elapsed();
			Ok(Some((
				frame,
				[
					format!("Rollout: {}/{}", metrics.rollout, options.rollouts),
					format!("Loss: {:.3}", metrics.total_loss),
					format!("Entropy: {:.3}", metrics.entropy),
					format!(
						"Eval: {:.1}",
						eval_returns.last().copied().unwrap_or_default()
					),
				],
			)))
		};
		if options.viewer {
			let mut source = LunarLander2dLiveSource::new(&runtime, Some(&model), DEMO_SEED)?;
			source.set_training_tick(advance);
			run_viewer(&runtime, &mut source)?;
		} else {
			while advance()?.is_some() {}
		}
		if !trainer.is_done() {
			environment.close()?;
			println!("  training stopped when the viewer closed");
			return Ok(());
		}
		trainer.finish()?
	};
	environment.close()?;

	let after = match final_eval {
		Some(eval) => eval,
		None => evaluate(&runtime, &model, EVALUATION_SEED)?,
	};
	println!(
		"  trained:   mean return {:+.2} ({} completed episodes)",
		after.mean_completed_return, after.completed_episodes,
	);
	println!(
		"  improvement: {:+.2}",
		after.mean_completed_return - before.mean_completed_return,
	);

	// Checkpoint save + reload parity verification.
	let checkpoint = std::env::temp_dir().join("oars_lunar_lander_2d_ppo.oam");
	oa::ml::save_checkpoint(&checkpoint, &model, &optimizer)?;
	let restored_model = CategoricalActorCritic::new(CategoricalActorCriticConfig {
		observation_size: LUNAR_LANDER_2D_OBSERVATION_SIZE,
		action_count: LUNAR_LANDER_2D_ACTION_COUNT,
		hidden_size: HIDDEN_SIZE,
		seed: TRAINING_SEED,
	})?;
	let mut restored_optimizer = AdamW::new_with_hyperparameters(
		restored_model.all_parameters()?,
		LEARNING_RATE,
		0.9,
		0.999,
		1.0e-8,
		0.0,
	)?;
	oa::ml::load_checkpoint(&checkpoint, &restored_model, &mut restored_optimizer)?;
	let restored = evaluate(&runtime, &restored_model, EVALUATION_SEED)?;
	std::fs::remove_file(&checkpoint).expect("remove LunarLander2d checkpoint");

	println!(
		"  training:    {:.2}s wall · {:.2} ms/update wall · {:.2} ms/update GPU · {} transitions",
		wall.as_secs_f64(),
		snapshot.wall_ms_per_step(),
		snapshot.gpu_timing_stats().mean_ms,
		u64::from(ENVIRONMENTS) * HORIZON as u64 * options.rollouts,
	);
	println!(
		"  checkpoint: restored return {:+.2} · AdamW step {}",
		restored.mean_completed_return,
		restored_optimizer.step_count(),
	);
	assert!((restored.mean_completed_return - after.mean_completed_return).abs() < 1e-4);
	assert_eq!(restored_optimizer.step_count(), optimizer.step_count());

	if !options.skip_plots {
		std::fs::create_dir_all(&options.output)
			.map_err(|error| oa::Error::io("create tutorial output directory", error))?;

		// Pick a visually clean seed from a small deterministic pool for the trained demo filmstrip.
		let mut best_frames = Vec::new();
		let mut best_counts = [0.0_f32; 4];
		let mut best_return = f32::NEG_INFINITY;
		for offset in 0..8_u64 {
			let (frames, counts) = record_episode(&runtime, &model, DEMO_SEED + offset)?;
			let ret = frames
				.last()
				.map(|f| f.episode_return)
				.unwrap_or(f32::NEG_INFINITY);
			let landed = frames
				.last()
				.is_some_and(|f| f.outcome == LunarLander2dOutcome::Landed);
			let best_landed = best_frames
				.last()
				.is_some_and(|f: &LunarLander2dFrameState| f.outcome == LunarLander2dOutcome::Landed);
			if (landed && !best_landed) || (ret > best_return && (landed || !best_landed)) {
				best_return = ret;
				best_frames = frames;
				best_counts = counts;
			}
		}

		let untrained_picks = pick_filmstrip_frames(
			&untrained_frames,
			[
				"1. Spawn",
				"2. Early flight",
				"3. Late flight",
				"4. Final state",
			],
		);
		let untrained_refs: Vec<(&str, LunarLander2dFrameState)> = untrained_picks
			.iter()
			.map(|(s, f)| (s.as_str(), f.clone()))
			.collect();
		let fig_untrained = plots::filmstrip_figure(
			&runtime,
			"LunarLander-2D untrained policy (random actor-critic)",
			&untrained_refs,
		)?;

		let fig_training =
			plots::training_history_figure(&eval_rollouts, &eval_returns, &total_losses, &entropies);

		let trained_alts: Vec<f32> = best_frames.iter().map(|f| (f.y - 0.70).max(0.0)).collect();
		let trained_vy: Vec<f32> = best_frames.iter().map(|f| f.vy).collect();
		let fig_eval = plots::before_after_figure(
			before.mean_completed_return,
			after.mean_completed_return,
			restored.mean_completed_return,
			&trained_alts,
			&trained_vy,
			&best_counts,
		);

		let trained_picks = pick_filmstrip_frames(
			&best_frames,
			[
				"1. Spawn",
				"2. Early flight",
				"3. Late flight",
				"4. Final state",
			],
		);
		let trained_refs: Vec<(&str, LunarLander2dFrameState)> = trained_picks
			.iter()
			.map(|(s, f)| (s.as_str(), f.clone()))
			.collect();
		let fig_trained = plots::filmstrip_figure(
			&runtime,
			"LunarLander-2D trained PPO policy flight",
			&trained_refs,
		)?;

		for (name, fig) in [
			("01_untrained_filmstrip.jpg", &fig_untrained),
			("02_training_history.jpg", &fig_training),
			("03_before_after_eval.jpg", &fig_eval),
			("04_trained_filmstrip.jpg", &fig_trained),
		] {
			let path = options.output.join(name);
			let path_str = path
				.to_str()
				.ok_or_else(|| oa::Error::invalid_argument("output path must be UTF-8"))?;
			fig.save_to_on(&runtime, path_str)?;
		}
		if let Some(last) = best_frames.last() {
			println!(
				"  demo ep:   {} steps · outcome '{}' · return {:+.1}",
				last.step,
				last.outcome.label(),
				last.episode_return,
			);
		}
		println!(
			"  figures:   wrote 4 dark-theme 2D Vulkan/plot JPEGs to {}",
			options.output.display()
		);
	}

	Ok(())
}
