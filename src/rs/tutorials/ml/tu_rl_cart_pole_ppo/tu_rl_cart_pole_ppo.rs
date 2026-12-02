use std::path::PathBuf;
use std::time::Instant;

use oa::ml::{
	AdamW, CategoricalActorCritic, CategoricalActorCriticConfig, Module, RolloutBuffer,
	RolloutConfig, RolloutTransition, advantage,
	environment::Environment,
	evaluation::{PolicyEvaluationConfig, PolicyEvaluationMetrics, evaluate_categorical},
	policy,
	training::{PpoTrainer, PpoTrainerConfig, RolloutTrainingPhase},
};
use oa::runtime::SdlWindow;
use oa::{
	DeviceSelection, Matrix, Result, Runtime, RuntimeRequirements, Viewer, ViewerConfig, ViewerMode,
};
use oasdk::ml::rl::{CartPole, CartPoleConfig, CartPoleFrameState, CartPoleLiveSource};

mod plots;

const ROLLOUT_PRIMER_ENVS: usize = 32;
const ROLLOUT_PRIMER_HORIZON: usize = 64;
const ROLLOUT_PRIMER_SEED: u64 = 20_260_716;

const ENVIRONMENTS: u32 = 64;
const HORIZON: usize = 128;
const LIVE_COLLECTION_STEPS: usize = 8;
const DEFAULT_ROLLOUTS: u64 = 40;
const UPDATE_EPOCHS: u64 = 4;
const EVALUATION_INTERVAL: u64 = 10;
const TRAINING_SEED: u64 = 0x0a11_ce55;
const EVALUATION_SEED: u64 = 0x0e7a1;
const LEARNING_RATE: f32 = 2.5e-4;
const EVALUATION_HORIZON: usize = 500;

struct CliOptions {
	train: bool,
	rollouts: u64,
	output: PathBuf,
	viewer: bool,
	device: DeviceSelection,
	skip_plots: bool,
}

fn parse_args() -> Result<CliOptions> {
	let mut args = std::env::args().skip(1).peekable();
	let default_live_training = args.peek().is_none();
	let mut options = CliOptions {
		train: default_live_training,
		rollouts: DEFAULT_ROLLOUTS,
		output: PathBuf::from("var/tutorials/rl_cart_pole_ppo/rust"),
		viewer: default_live_training,
		device: DeviceSelection::Automatic,
		skip_plots: false,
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
					"Usage: tu_rl_cart_pole_ppo [--train] [--rollouts N] [--output DIR] [--viewer] [--viewer-only] [--skip-plots] [--device-index N]\n  default (no flags): train PPO with the Vulkan viewer"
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
		let probe = SdlWindow::new_hidden("OA · CartPole-v1 PPO", 64, 64)?;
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

/// Section 1: demonstrate a zero-host-readback vectorized GPU rollout and GAE pass.
fn run_rollout_primer(runtime: &Runtime) -> Result<()> {
	let mut environment = CartPole::new(
		runtime,
		CartPoleConfig {
			environments: ROLLOUT_PRIMER_ENVS as u32,
			max_episode_steps: 500,
			seed: ROLLOUT_PRIMER_SEED,
			..CartPoleConfig::default()
		},
	)?;
	let mut rollout = RolloutBuffer::new(
		runtime,
		RolloutConfig {
			time: ROLLOUT_PRIMER_HORIZON,
			environments: ROLLOUT_PRIMER_ENVS,
			observation_shape: vec![4],
		},
	)?;
	let policy_weight = Matrix::new_from_f32_on(
		runtime,
		[2, 4],
		&[0.0, -0.1, -4.0, -1.0, 0.0, 0.1, 4.0, 1.0],
	)?;
	let value = Matrix::new_from_f32_on(runtime, [ROLLOUT_PRIMER_ENVS], &[0.0; ROLLOUT_PRIMER_ENVS])?;

	rollout.reset()?;
	for step in 0..ROLLOUT_PRIMER_HORIZON {
		let logits = oa::matrix::matmul(environment.observation(), &policy_weight)?;
		let selected =
			policy::sample_categorical(&logits, &value, ROLLOUT_PRIMER_SEED + step as u64 + 1)?;
		let transition = environment.step(&selected.action)?;
		rollout.append(&RolloutTransition::new(
			transition.observation().clone(),
			selected.action,
			transition.reward().clone(),
			selected.value,
			value.clone(),
			selected.log_probability,
			transition.terminated().clone(),
			transition.truncated().clone(),
		))?;
		environment.reset_completed()?;
	}
	rollout.finalize(advantage::GaeConfig::default())?;
	let completion = environment.submit()?;
	environment.wait(&completion)?;

	let reward = rollout.batch().reward().read_f32()?;
	let terminated = rollout.batch().terminated().read::<u8>()?;
	let truncated = rollout.batch().truncated().read::<u8>()?;
	let valid = rollout.batch().valid().read::<u8>()?;
	let adv = rollout.batch().advantage().read_f32()?;
	let reward_sum = reward.iter().copied().map(f64::from).sum::<f64>();
	let episodes = terminated
		.iter()
		.zip(&truncated)
		.filter(|(t, tr)| **t != 0 || **tr != 0)
		.count();
	assert!(valid.iter().all(|v| *v == 1));
	assert!(adv.iter().all(|v| v.is_finite()));
	assert_eq!(rollout.len(), ROLLOUT_PRIMER_HORIZON);
	assert!(reward_sum > 0.0);
	environment.close()?;

	println!(
		"  primer: {ROLLOUT_PRIMER_ENVS} envs x {ROLLOUT_PRIMER_HORIZON} steps ({} transitions) · {reward_sum:.0} reward · {episodes} episodes · 0 host reads during collection",
		ROLLOUT_PRIMER_ENVS * ROLLOUT_PRIMER_HORIZON
	);
	Ok(())
}

fn evaluate(
	runtime: &Runtime,
	model: &CategoricalActorCritic,
	seed: u64,
) -> Result<PolicyEvaluationMetrics> {
	let mut environment = CartPole::new(
		runtime,
		CartPoleConfig {
			environments: ENVIRONMENTS,
			max_episode_steps: 500,
			seed,
			..CartPoleConfig::default()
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

/// Record one greedy 1-lane GPU episode for plotting and Vulkan filmstrip rendering.
fn record_episode(
	runtime: &Runtime,
	model: &CategoricalActorCritic,
	seed: u64,
) -> Result<Vec<CartPoleFrameState>> {
	let mut env = CartPole::new(
		runtime,
		CartPoleConfig {
			environments: 1,
			max_episode_steps: 500,
			seed,
			..CartPoleConfig::default()
		},
	)?;
	let init = env.submit()?;
	env.wait(&init)?;
	let initial_obs = env.observation().read_f32()?;
	let mut frames = vec![CartPoleFrameState {
		cart_position: initial_obs[0],
		cart_velocity: initial_obs[1],
		pole_angle: initial_obs[2],
		pole_angular_velocity: initial_obs[3],
		action: 1,
		step: 0,
		max_steps: 500,
		terminated: false,
		truncated: false,
	}];
	for step in 1..=500_u32 {
		let logits = model.forward(env.observation())?.read_f32()?;
		let action = if logits[1] >= logits[0] { 1_i32 } else { 0_i32 };
		let action_matrix = Matrix::new_from_slice_on(runtime, [1], &[action])?;
		let transition = env.step(&action_matrix)?;
		let event = env.submit()?;
		env.wait(&event)?;
		let obs = transition.observation().read_f32()?;
		let terminated = transition.terminated().read::<u8>()?[0] != 0;
		let truncated = transition.truncated().read::<u8>()?[0] != 0;
		frames.push(CartPoleFrameState {
			cart_position: obs[0],
			cart_velocity: obs[1],
			pole_angle: obs[2],
			pole_angular_velocity: obs[3],
			action,
			step,
			max_steps: 500,
			terminated,
			truncated,
		});
		if terminated || truncated {
			break;
		}
	}
	env.close()?;
	Ok(frames)
}

fn select_key_frames(frames: &[CartPoleFrameState]) -> Vec<(&'static str, CartPoleFrameState)> {
	let last = frames.len().saturating_sub(1);
	let i1 = last / 3;
	let i2 = (last * 2) / 3;
	vec![
		("1. Episode start", frames[0]),
		("2. Early control", frames[i1]),
		("3. Mid-episode", frames[i2]),
		("4. Episode end", frames[last]),
	]
}

fn run_viewer(runtime: &Runtime, source: &mut CartPoleLiveSource<'_>) -> Result<()> {
	let mut viewer = Viewer::new(ViewerConfig {
		mode: ViewerMode::Live,
		title: "OA · CartPole-v1 PPO".to_owned(),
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
		let mut source = CartPoleLiveSource::new(&runtime, None, EVALUATION_SEED)?;
		return run_viewer(&runtime, &mut source);
	}

	println!("\nOA reinforcement learning — CartPole-v1 PPO");
	run_rollout_primer(&runtime)?;

	let model = CategoricalActorCritic::new(CategoricalActorCriticConfig {
		observation_size: 4,
		action_count: 2,
		hidden_size: 64,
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

	println!("  separate actor/critic: each 4 -> 64 -> 64 (ReLU/Tanh)");
	println!("  heads: categorical policy 2 · scalar value 1");
	println!(
		"  rollout: {ENVIRONMENTS} env x {HORIZON} steps · {UPDATE_EPOCHS} PPO epochs · {} rollouts",
		options.rollouts
	);

	let before = evaluate(&runtime, &model, EVALUATION_SEED)?;
	println!(
		"  before: {:.2} mean completed return ({} episodes)",
		before.mean_completed_return, before.completed_episodes
	);
	let untrained_episode = if options.skip_plots {
		Vec::new()
	} else {
		record_episode(&runtime, &model, EVALUATION_SEED)?
	};

	let mut environment = CartPole::new(
		&runtime,
		CartPoleConfig {
			environments: ENVIRONMENTS,
			max_episode_steps: 500,
			seed: TRAINING_SEED,
			..CartPoleConfig::default()
		},
	)?;
	if options.viewer {
		// CartPole::new records the initial reset. Commit it before the
		// preview environment opens its own transaction on the same Runtime.
		let initialized = environment.submit()?;
		environment.wait(&initialized)?;
	}
	let mut rollout_losses = Vec::with_capacity(options.rollouts as usize);
	let mut eval_x = vec![0.0_f32];
	let mut eval_y = vec![before.mean_completed_return as f32];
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
				observation_shape: vec![4],
				seed: TRAINING_SEED,
				enable_gpu_timing: true,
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
		let mut advance = || -> Result<Option<(Option<CartPoleFrameState>, [String; 4])>> {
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
					let obs = environment.observation().read_f32()?;
					frame = Some(CartPoleFrameState {
						cart_position: obs[0],
						cart_velocity: obs[1],
						pole_angle: obs[2],
						pole_angular_velocity: obs[3],
						action: action.read::<i32>()?[0],
						step: environment.episode_steps().read::<u32>()?[0],
						max_steps: 500,
						..CartPoleFrameState::default()
					});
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
							format!("Eval: {:.1}", eval_y.last().copied().unwrap_or_default()),
						],
					)));
				}
				collected = 0;
			}
			trainer.update()?;
			let metrics = trainer.metrics();
			if trainer.phase() != RolloutTrainingPhase::Update && metrics.rollout != last_recorded {
				last_recorded = metrics.rollout;
				rollout_losses.push(metrics.total_loss);
				let is_final = metrics.rollout == options.rollouts;
				let should_eval =
					is_final || metrics.rollout == 5 || metrics.rollout.is_multiple_of(EVALUATION_INTERVAL);
				if should_eval {
					println!(
						"  evaluating rollout {}/{}",
						metrics.rollout, options.rollouts
					);
					let eval = evaluate(&runtime, &model, EVALUATION_SEED)?;
					eval_x.push(metrics.rollout as f32);
					eval_y.push(eval.mean_completed_return as f32);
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
					format!("Eval: {:.1}", eval_y.last().copied().unwrap_or_default()),
				],
			)))
		};
		if options.viewer {
			let mut source = CartPoleLiveSource::new(&runtime, Some(&model), EVALUATION_SEED)?;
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
	let checkpoint = std::env::temp_dir().join("oars_cart_pole_ppo.oam");
	oa::ml::save_checkpoint(&checkpoint, &model, &optimizer)?;
	let restored_model = CategoricalActorCritic::new(CategoricalActorCriticConfig {
		observation_size: 4,
		action_count: 2,
		hidden_size: 64,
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
	std::fs::remove_file(&checkpoint).expect("remove completed CartPole checkpoint");

	println!(
		"  after:  {:.2} mean completed return ({} episodes)",
		after.mean_completed_return, after.completed_episodes
	);
	println!(
		"  improvement: {:+.2}",
		after.mean_completed_return - before.mean_completed_return
	);
	println!(
		"  checkpoint: {:.2} restored return · AdamW step {}",
		restored.mean_completed_return,
		restored_optimizer.step_count()
	);
	println!(
		"  training: {:.2}s wall · {:.2} ms/update wall · {:.2} ms/update GPU · {} transitions",
		wall.as_secs_f64(),
		snapshot.wall_ms_per_step(),
		snapshot.gpu_timing_stats().mean_ms,
		u64::from(ENVIRONMENTS) * HORIZON as u64 * options.rollouts
	);

	if options.rollouts >= DEFAULT_ROLLOUTS {
		assert!(after.mean_completed_return >= before.mean_completed_return + 25.0);
		assert!(after.mean_completed_return >= 75.0);
	}
	assert_eq!(restored.mean_completed_return, after.mean_completed_return);
	assert_eq!(restored.completed_episodes, after.completed_episodes);
	assert_eq!(restored_optimizer.step_count(), optimizer.step_count());

	if !options.skip_plots {
		std::fs::create_dir_all(&options.output)
			.map_err(|error| oa::Error::io("create tutorial output directory", error))?;
		let trained_episode = record_episode(&runtime, &model, EVALUATION_SEED)?;

		let untrained_angles: Vec<f32> = untrained_episode
			.iter()
			.map(|f| f.pole_angle.to_degrees())
			.collect();
		let trained_angles: Vec<f32> = trained_episode
			.iter()
			.map(|f| f.pole_angle.to_degrees())
			.collect();

		let f1 = plots::filmstrip_figure(
			&runtime,
			"Untrained CartPole-v1 episode (Vulkan headless)",
			&select_key_frames(&untrained_episode),
		)?;
		let f2 = plots::training_history_figure(&eval_x, &eval_y, &rollout_losses);
		let f3 = plots::before_after_figure(
			before.mean_completed_return as f32,
			after.mean_completed_return as f32,
			restored.mean_completed_return as f32,
			&untrained_angles,
			&trained_angles,
		);
		let f4 = plots::filmstrip_figure(
			&runtime,
			"Trained CartPole-v1 PPO episode (Vulkan headless)",
			&select_key_frames(&trained_episode),
		)?;

		for (name, fig) in [
			("01_untrained_filmstrip.jpg", &f1),
			("02_training_history.jpg", &f2),
			("03_before_after_eval.jpg", &f3),
			("04_trained_filmstrip.jpg", &f4),
		] {
			let path = options.output.join(name);
			let path_str = path
				.to_str()
				.ok_or_else(|| oa::Error::invalid_argument("output path must be UTF-8"))?;
			fig.save_to_on(&runtime, path_str)?;
		}
		println!(
			"  figures: wrote 4 dark-theme Vulkan/plot JPEGs to {}",
			options.output.display()
		);
	}

	Ok(())
}
