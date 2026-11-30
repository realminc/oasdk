use oa::ml::environment::Environment;
use oasdk::ml::rl::{CartPole, CartPoleConfig};

#[derive(Clone, Copy)]
struct CpuStep {
	state: [f32; 4],
	reward: f32,
	terminated: u8,
	truncated: u8,
}

fn step_cpu(state: &[f32], action: i32, episode_steps: u32, config: CartPoleConfig) -> CpuStep {
	let [mut x, mut x_velocity, mut angle, mut angle_velocity] =
		<[f32; 4]>::try_from(state).expect("CartPole state width");
	let valid_action = action == 0 || action == 1;
	let force = if action == 1 {
		config.force_magnitude
	} else {
		-config.force_magnitude
	};
	let total_mass = config.cart_mass + config.pole_mass;
	let pole_mass_length = config.pole_mass * config.half_pole_length;
	let cosine = angle.cos();
	let sine = angle.sin();
	let temporary = (force + pole_mass_length * angle_velocity * angle_velocity * sine) / total_mass;
	let angle_acceleration = (config.gravity * sine - cosine * temporary)
		/ (config.half_pole_length * (4.0 / 3.0 - config.pole_mass * cosine * cosine / total_mass));
	let x_acceleration = temporary - pole_mass_length * angle_acceleration * cosine / total_mass;
	x += config.time_step * x_velocity;
	x_velocity += config.time_step * x_acceleration;
	angle += config.time_step * angle_velocity;
	angle_velocity += config.time_step * angle_acceleration;
	let state = [x, x_velocity, angle, angle_velocity];
	let invalid_state = state.into_iter().any(f32::is_nan);
	let terminated = (!valid_action
		|| invalid_state
		|| x.abs() > config.position_threshold
		|| angle.abs() > config.angle_threshold_radians) as u8;
	let truncated = (terminated == 0 && episode_steps + 1 >= config.max_episode_steps) as u8;
	CpuStep {
		state,
		reward: if valid_action { 1.0 } else { 0.0 },
		terminated,
		truncated,
	}
}

#[test]
fn dynamics_identity_covers_behavior_but_not_lane_or_seed_policy() {
	let reference = CartPoleConfig::default();
	let identity = reference.dynamics_identity();
	let changed = [
		CartPoleConfig {
			max_episode_steps: 501,
			..reference
		},
		CartPoleConfig {
			gravity: 9.81,
			..reference
		},
		CartPoleConfig {
			cart_mass: 1.01,
			..reference
		},
		CartPoleConfig {
			pole_mass: 0.11,
			..reference
		},
		CartPoleConfig {
			half_pole_length: 0.51,
			..reference
		},
		CartPoleConfig {
			force_magnitude: 10.1,
			..reference
		},
		CartPoleConfig {
			time_step: 0.021,
			..reference
		},
		CartPoleConfig {
			position_threshold: 2.5,
			..reference
		},
		CartPoleConfig {
			angle_threshold_radians: 0.21,
			..reference
		},
	];
	assert!(
		changed
			.into_iter()
			.all(|config| config.dynamics_identity() != identity)
	);
	assert_eq!(
		CartPoleConfig {
			environments: 7,
			..reference
		}
		.dynamics_identity(),
		identity
	);
	assert_eq!(
		CartPoleConfig {
			seed: 99,
			..reference
		}
		.dynamics_identity(),
		identity
	);
}

test_vk!(cart_pole_gpu_step_matches_scalar_cpu_oracle, runtime, {
	let config = CartPoleConfig {
		environments: 4,
		seed: 0x1234_5678_9abc_def0,
		..CartPoleConfig::default()
	};
	let mut environment = CartPole::new(&runtime, config)?;
	let initial_reset = environment.submit()?;
	environment.wait(&initial_reset)?;
	let initial = environment.observation().read_f32()?;
	let actions = [0_i32, 1, 1, 0];
	let action = oa::Matrix::new_from_slice([4], &actions)?;
	let transition = environment.step(&action)?;
	let completion = environment.submit()?;
	environment.wait(&completion)?;

	assert_eq!(transition.observation().read_f32()?, initial);
	let actual_state = transition.next_observation().read_f32()?;
	let actual_reward = transition.reward().read_f32()?;
	let actual_terminated = transition.terminated().read::<u8>()?;
	let actual_truncated = transition.truncated().read::<u8>()?;
	let actual_done = environment.done().read::<u8>()?;
	assert_eq!(environment.episode_steps().read::<u32>()?, [1, 1, 1, 1]);
	for lane in 0..config.environments as usize {
		let expected = step_cpu(&initial[lane * 4..lane * 4 + 4], actions[lane], 0, config);
		for component in 0..4 {
			let actual = actual_state[lane * 4 + component];
			let expected = expected.state[component];
			assert!(
				(actual - expected).abs() <= 1.0e-5,
				"lane {lane} component {component}: {actual} != {expected}"
			);
		}
		assert_eq!(actual_reward[lane], expected.reward);
		assert_eq!(actual_terminated[lane], expected.terminated);
		assert_eq!(actual_truncated[lane], expected.truncated);
		assert_eq!(actual_done[lane], expected.terminated | expected.truncated);
	}
	environment.close()?;
	Ok(())
});

test_vk!(
	cart_pole_reset_and_done_lifecycle_is_deterministic,
	runtime,
	{
		let config = CartPoleConfig {
			environments: 3,
			max_episode_steps: 1,
			seed: 918_273_645,
			..CartPoleConfig::default()
		};
		let mut environment = CartPole::new(&runtime, config)?;
		let event = environment.submit()?;
		environment.wait(&event)?;
		let first_initial = environment.observation().read_f32()?;

		environment.reset(config.seed)?;
		let event = environment.submit()?;
		environment.wait(&event)?;
		assert_eq!(environment.observation().read_f32()?, first_initial);
		assert_eq!(environment.episode_index().read::<u32>()?, [0, 0, 0]);

		let actions = oa::Matrix::new_from_slice([3], &[0_i32, 1, 0])?;
		environment.step(&actions)?;
		let event = environment.submit()?;
		environment.wait(&event)?;
		assert_eq!(environment.done().read::<u8>()?, [1, 1, 1]);
		assert_eq!(environment.episode_steps().read::<u32>()?, [1, 1, 1]);
		let terminal_state = environment.observation().read_f32()?;

		let ignored = environment.step(&actions)?;
		let event = environment.submit()?;
		environment.wait(&event)?;
		assert_eq!(environment.observation().read_f32()?, terminal_state);
		assert_eq!(ignored.reward().read_f32()?, [0.0, 0.0, 0.0]);
		assert_eq!(environment.episode_steps().read::<u32>()?, [1, 1, 1]);

		environment.reset_completed()?;
		let event = environment.submit()?;
		environment.wait(&event)?;
		assert_eq!(environment.done().read::<u8>()?, [0, 0, 0]);
		assert_eq!(environment.episode_steps().read::<u32>()?, [0, 0, 0]);
		assert_eq!(environment.episode_index().read::<u32>()?, [1, 1, 1]);
		assert_ne!(environment.observation().read_f32()?, first_initial);
		environment.close()?;
		Ok(())
	}
);

test_vk!(
	cart_pole_invalid_action_terminates_only_its_lane,
	runtime,
	{
		let mut environment = CartPole::new(
			&runtime,
			CartPoleConfig {
				environments: 2,
				seed: 7,
				..CartPoleConfig::default()
			},
		)?;
		let action = oa::Matrix::new_from_slice([2], &[7_i32, 1])?;
		let transition = environment.step(&action)?;
		let event = environment.submit()?;
		environment.wait(&event)?;
		assert_eq!(transition.reward().read_f32()?, [0.0, 1.0]);
		assert_eq!(transition.terminated().read::<u8>()?, [1, 0]);
		assert_eq!(environment.done().read::<u8>()?, [1, 0]);
		environment.close()?;
		Ok(())
	}
);

test_vk!(
	cart_pole_records_multiple_steps_in_one_ssa_transaction,
	runtime,
	{
		let mut environment = CartPole::new(
			&runtime,
			CartPoleConfig {
				environments: 2,
				seed: 11,
				..CartPoleConfig::default()
			},
		)?;
		let actions = oa::Matrix::new_from_slice([2], &[0_i32, 1])?;
		environment.step(&actions)?;
		environment.reset_completed()?;
		environment.step(&actions)?;
		let event = environment.submit()?;
		environment.wait(&event)?;
		assert_eq!(environment.episode_steps().read::<u32>()?, [2, 2]);
		environment.close()?;
		Ok(())
	}
);

test_vk!(
	cart_pole_cursor_replay_matches_eager_reset_and_step,
	runtime,
	{
		use oa::ml::environment::CompiledEnvironment;
		let seed = 0x9e37_79b9_85eb_ca6b_u64;
		let config = CartPoleConfig {
			environments: 4,
			max_episode_steps: 500,
			..CartPoleConfig::default()
		};
		// One environment transaction owns the runtime capture slot at a time:
		// submit and wait each construction reset before opening the next.
		let mut eager = CartPole::new(&runtime, CartPoleConfig { seed, ..config })?;
		let event = eager.submit()?;
		eager.wait(&event)?;
		let mut replay = CartPole::new(&runtime, CartPoleConfig { seed: 0, ..config })?;
		let event = replay.submit()?;
		replay.wait(&event)?;
		let cursor =
			oa::Matrix::new_from_slice([7], &[0_u32, 1, 0, seed as u32, (seed >> 32) as u32, 0, 0])?;

		// Full reset through the captured cursor program is bit-exact with the
		// eager push-seeded reset under the same collection seed.
		let (plan, ()) = runtime.capture(|| replay.record_reset_replay(false, &cursor))?;
		let event = runtime.submit(&plan)?;
		event.wait()?;
		assert_eq!(
			replay.observation().read_f32()?,
			eager.observation().read_f32()?
		);

		// A captured deterministic step replays bit-exact against the eager step;
		// lane 0's invalid action terminates it for the completed-reset check.
		let action = oa::Matrix::new_from_slice([4], &[5_i32, 1, 0, 1])?;
		let expected = eager.step(&action)?;
		let event = eager.submit()?;
		eager.wait(&event)?;
		let (plan, step) = runtime.capture(|| replay.record_step_replay(&action, &cursor))?;
		let event = runtime.submit(&plan)?;
		event.wait()?;
		assert_eq!(
			step.observation().read_f32()?,
			expected.observation().read_f32()?
		);
		assert_eq!(
			replay.observation().read_f32()?,
			eager.observation().read_f32()?
		);
		assert_eq!(step.reward().read_f32()?, expected.reward().read_f32()?);
		assert_eq!(
			step.terminated().read::<u8>()?,
			expected.terminated().read::<u8>()?
		);
		assert_eq!(replay.done().read::<u8>()?, eager.done().read::<u8>()?);

		// Completed-lane reset through the captured cursor program restores only
		// the done lane with its advanced episode index, bit-exact with eager.
		eager.reset_completed()?;
		let event = eager.submit()?;
		eager.wait(&event)?;
		let (plan, ()) = runtime.capture(|| replay.record_reset_replay(true, &cursor))?;
		let event = runtime.submit(&plan)?;
		event.wait()?;
		assert_eq!(
			replay.observation().read_f32()?,
			eager.observation().read_f32()?
		);
		assert_eq!(
			replay.episode_index().read::<u32>()?,
			eager.episode_index().read::<u32>()?
		);
		assert_eq!(replay.done().read::<u8>()?, eager.done().read::<u8>()?);
		eager.close()?;
		replay.close()?;
		Ok(())
	}
);

test_vk!(
	cart_pole_compiled_collect_matches_eager_bit_exact,
	runtime,
	{
		use oa::ml::training::{PpoTrainer, PpoTrainerConfig};
		use oa::ml::{
			AdamW, CategoricalActorCritic, CategoricalActorCriticConfig, CompiledRollout, Module,
		};
		const ENVS: u32 = 4;
		const HORIZON: usize = 4;
		const SEED: u64 = 0x5eed_5eed;
		let mut batches = Vec::new();
		for compiled in [false, true] {
			let model = CategoricalActorCritic::new(CategoricalActorCriticConfig {
				observation_size: 4,
				action_count: 2,
				hidden_size: 8,
				seed: 77,
			})?;
			let mut optimizer = AdamW::new(model.all_parameters()?, 0.001)?;
			let mut environment = CartPole::new(
				&runtime,
				CartPoleConfig {
					environments: ENVS,
					seed: SEED,
					..CartPoleConfig::default()
				},
			)?;
			let event = environment.submit()?;
			environment.wait(&event)?;
			let config = PpoTrainerConfig {
				rollouts: 1,
				horizon: HORIZON,
				environments: ENVS as usize,
				update_epochs: 1,
				observation_shape: vec![4],
				seed: SEED,
				..PpoTrainerConfig::default()
			};
			let mut trainer = PpoTrainer::new(&runtime, &model, &mut optimizer, config)?;
			if compiled {
				let mut program = CompiledRollout::new();
				assert!(program.diagnostics().is_none());
				trainer.collect_compiled(&mut environment, &mut program, SEED, 0, 0.0)?;
				assert_eq!(program.replay_count(), HORIZON as u64);
				assert_eq!(program.command_recording_count(), 3);
				let diagnostics = program
					.diagnostics()
					.expect("compiled collection exposes captured plan diagnostics");
				assert!(diagnostics.step().node_count() > 0);
				assert!(diagnostics.step().peak_memory_bytes() > 0);
				assert!(diagnostics.gae().node_count() > 0);
				assert!(diagnostics.resume().is_none());
			} else {
				trainer.begin_collection()?;
				runtime.checkpoint()?.wait()?;
				environment.reset(SEED)?;
				for _ in 0..HORIZON {
					let observation = environment.observation().clone();
					let policy = trainer.act(&observation)?;
					let transition = environment.step(&policy.action)?;
					trainer.observe(
						transition.observation(),
						transition.next_observation(),
						transition.reward(),
						transition.terminated(),
						transition.truncated(),
						&policy,
					)?;
					environment.reset_completed()?;
				}
				trainer.end_collection()?;
				let event = environment.submit()?;
				environment.wait(&event)?;
			}
			let batch = trainer.batch();
			let actions = batch.action().read::<i32>()?;
			let floats = [
				batch.observation(),
				batch.reward(),
				batch.value(),
				batch.next_value(),
				batch.old_log_probability(),
				batch.advantage(),
				batch.returns(),
			]
			.iter()
			.map(|matrix| matrix.read_f32())
			.collect::<oa::Result<Vec<_>>>()?;
			batches.push((actions, floats));
			environment.close()?;
		}
		assert_eq!(batches[0], batches[1]);
		Ok(())
	}
);

test_vk!(
	cart_pole_compiled_continuing_matches_eager_across_chunks,
	runtime,
	{
		use oa::ml::training::{PpoTrainer, PpoTrainerConfig};
		use oa::ml::{
			AdamW, CategoricalActorCritic, CategoricalActorCriticConfig, CompiledRollout, Module,
		};
		const ENVS: u32 = 4;
		const HORIZON: usize = 3;
		const SEED: u64 = 0x0c0f_fee1;
		let mut outcomes = Vec::new();
		for compiled in [false, true] {
			let mut environment = CartPole::new(
				&runtime,
				CartPoleConfig {
					environments: ENVS,
					seed: SEED,
					..CartPoleConfig::default()
				},
			)?;
			let event = environment.submit()?;
			environment.wait(&event)?;
			let model = CategoricalActorCritic::new(CategoricalActorCriticConfig {
				observation_size: 4,
				action_count: 2,
				hidden_size: 8,
				seed: 77,
			})?;
			let mut optimizer = AdamW::new(model.all_parameters()?, 0.001)?;
			let config = PpoTrainerConfig {
				rollouts: 2,
				horizon: HORIZON,
				environments: ENVS as usize,
				update_epochs: 1,
				observation_shape: vec![4],
				seed: SEED,
				..PpoTrainerConfig::default()
			};
			let mut trainer = PpoTrainer::new(&runtime, &model, &mut optimizer, config)?;
			let mut program = CompiledRollout::new();
			let mut chunks = Vec::new();
			for chunk in 0..2_u64 {
				if compiled {
					trainer.collect_compiled_continuing(&mut environment, &mut program, SEED, 0, 0.0)?;
				} else {
					trainer.begin_collection()?;
					runtime.checkpoint()?.wait()?;
					if chunk == 0 {
						environment.reset(SEED)?;
					} else {
						// Continuing collection resumes on carried state; opening
						// the transaction mirrors the compiled resume plan, which
						// touches rollout storage only.
						oa::ml::environment::Environment::begin(&mut environment)?;
					}
					for _ in 0..HORIZON {
						let observation = environment.observation().clone();
						let policy = trainer.act(&observation)?;
						let transition = environment.step(&policy.action)?;
						trainer.observe(
							transition.observation(),
							transition.next_observation(),
							transition.reward(),
							transition.terminated(),
							transition.truncated(),
							&policy,
						)?;
						environment.reset_completed()?;
					}
					trainer.end_collection()?;
					let event = environment.submit()?;
					environment.wait(&event)?;
				}
				let batch = trainer.batch();
				chunks.push((
					batch.action().read::<i32>()?,
					[
						batch.observation(),
						batch.reward(),
						batch.value(),
						batch.next_value(),
						batch.old_log_probability(),
						batch.advantage(),
						batch.returns(),
					]
					.iter()
					.map(|matrix| matrix.read_f32())
					.collect::<oa::Result<Vec<_>>>()?,
				));
				trainer.update()?;
			}
			if compiled {
				// Two chunks replay the captured step twice each; the resume plan
				// joins the reset/step/GAE recordings after the first chunk.
				assert_eq!(program.replay_count(), (HORIZON * 2) as u64);
				assert_eq!(program.command_recording_count(), 3);
				assert!(
					program
						.diagnostics()
						.expect("captured plans")
						.resume()
						.is_some()
				);
			}
			outcomes.push(chunks);
			environment.close()?;
		}
		assert_eq!(outcomes[0], outcomes[1]);
		Ok(())
	}
);

test_vk!(
	cart_pole_state_capture_restore_is_bitwise_faithful,
	runtime,
	{
		let config = CartPoleConfig {
			environments: 4,
			seed: 77,
			..CartPoleConfig::default()
		};
		// Drive a few environment transactions so state, episode counters,
		// and the done mask all diverge from construction.
		let (observation, steps, index, snapshot) = {
			let mut environment = CartPole::new(&runtime, config)?;
			environment.reset(5)?;
			let action = oa::Matrix::new_from_slice([4], &[1_i32, 0, 1, 1])?;
			for _ in 0..3 {
				environment.begin()?;
				let _ = environment.step(&action)?;
				environment.reset_completed()?;
				let event = environment.submit()?;
				environment.wait(&event)?;
			}
			let snapshot = environment.capture_state()?;
			runtime.checkpoint()?.wait()?;
			let observation = environment.observation().read_f32()?;
			let steps = environment.episode_steps().read::<u32>()?;
			let index = environment.episode_index().read::<u32>()?;
			environment.close()?;
			(observation, steps, index, snapshot)
		};

		// A fresh environment restored from the snapshot exposes exactly the
		// captured matrices, and the constructor's initial reset does not
		// interfere.
		let mut environment = CartPole::new(&runtime, config)?;
		let initial = environment.submit()?;
		environment.wait(&initial)?;
		environment.restore_state(&snapshot)?;
		runtime.checkpoint()?.wait()?;
		assert_eq!(environment.observation().read_f32()?, observation);
		assert_eq!(environment.episode_steps().read::<u32>()?, steps);
		assert_eq!(environment.episode_index().read::<u32>()?, index);
		environment.close()?;
		Ok(())
	}
);

test_vk!(
	cart_pole_driver_fresh_environment_resume_matches_uninterrupted_bitwise,
	runtime,
	{
		use oa::ml::{
			Adam, Module,
			training::{PpoDriverConfig, PpoTrainerConfig, drive_categorical_ppo},
		};

		let trainer_config = |rollouts| PpoTrainerConfig {
			rollouts,
			horizon: 8,
			environments: 4,
			update_epochs: 2,
			observation_shape: vec![4],
			seed: 123,
			..PpoTrainerConfig::default()
		};
		let env_config = CartPoleConfig {
			environments: 4,
			seed: 77,
			..CartPoleConfig::default()
		};
		let driver_config = PpoDriverConfig {
			evaluation_interval: 0,
			evaluation_horizon: 8,
			training_seed: 5,
			evaluation_seed: 91,
		};
		let make_model = || {
			oa::ml::CategoricalActorCritic::new(oa::ml::CategoricalActorCriticConfig {
				observation_size: 4,
				action_count: 2,
				hidden_size: 16,
				seed: 17,
			})
		};
		let checkpoint = std::env::temp_dir().join(format!(
			"oasdk_cartpole_resume_oracle_{}.oam",
			std::process::id()
		));
		let checkpoint_path = checkpoint.to_string_lossy().into_owned();

		// Reference: two rollouts in one uninterrupted driven run.
		let reference = {
			let model = make_model()?;
			let mut optimizer = Adam::new(model.all_parameters()?, 1.0e-3)?;
			let mut environment = CartPole::new(&runtime, env_config)?;
			{
				let mut trainer =
					oa::ml::training::PpoTrainer::new(&runtime, &model, &mut optimizer, trainer_config(2))?;
				drive_categorical_ppo(
					&mut trainer,
					&model,
					&mut environment,
					|| CartPole::new(&runtime, env_config),
					&driver_config,
				)?;
				trainer.finish()?;
			}
			runtime.checkpoint()?.wait()?;
			let mut values = Vec::new();
			for parameter in model.all_parameters()? {
				values.push(parameter.data().read_f32()?);
			}
			environment.close()?;
			values
		};

		// Part one: first rollout only, then checkpoint model/optimizer, the
		// action cursor, and the environment state.
		let (action_index, snapshot) = {
			let model = make_model()?;
			let mut optimizer = Adam::new(model.all_parameters()?, 1.0e-3)?;
			let mut environment = CartPole::new(&runtime, env_config)?;
			let action_index;
			{
				let mut trainer =
					oa::ml::training::PpoTrainer::new(&runtime, &model, &mut optimizer, trainer_config(1))?;
				drive_categorical_ppo(
					&mut trainer,
					&model,
					&mut environment,
					|| CartPole::new(&runtime, env_config),
					&driver_config,
				)?;
				action_index = trainer.action_index();
				trainer.finish()?;
			}
			runtime.checkpoint()?.wait()?;
			oa::ml::save_checkpoint(&checkpoint_path, &model, &optimizer)?;
			let snapshot = environment.capture_state()?;
			runtime.checkpoint()?.wait()?;
			environment.close()?;
			(action_index, snapshot)
		};

		// Part two: fresh model, optimizer, and environment restored purely
		// from the checkpoint artifacts, then the second rollout driven by
		// the same driver — which must not re-reset the restored environment.
		let resumed = {
			let model = make_model()?;
			let mut optimizer = Adam::new(model.all_parameters()?, 1.0e-3)?;
			oa::ml::load_checkpoint(&checkpoint_path, &model, &mut optimizer)?;
			let mut environment = CartPole::new(&runtime, env_config)?;
			let initial = environment.submit()?;
			environment.wait(&initial)?;
			environment.restore_state(&snapshot)?;
			runtime.checkpoint()?.wait()?;
			{
				let mut trainer =
					oa::ml::training::PpoTrainer::new(&runtime, &model, &mut optimizer, trainer_config(1))?;
				trainer.restore_action_index(action_index)?;
				drive_categorical_ppo(
					&mut trainer,
					&model,
					&mut environment,
					|| CartPole::new(&runtime, env_config),
					&driver_config,
				)?;
				trainer.finish()?;
			}
			runtime.checkpoint()?.wait()?;
			let mut values = Vec::new();
			for parameter in model.all_parameters()? {
				values.push(parameter.data().read_f32()?);
			}
			environment.close()?;
			values
		};
		let _ = std::fs::remove_file(&checkpoint);

		assert_eq!(reference.len(), resumed.len());
		let mut mismatches = 0_usize;
		for (index, (reference_values, resumed_values)) in
			reference.iter().zip(resumed.iter()).enumerate()
		{
			if reference_values != resumed_values {
				mismatches += 1;
				let first = reference_values
					.iter()
					.zip(resumed_values.iter())
					.position(|(a, b)| a != b);
				if mismatches <= 2 {
					println!(
						"parameter {index} diverges at element {:?}: reference {:?} resumed {:?}",
						first,
						&reference_values[..4.min(reference_values.len())],
						&resumed_values[..4.min(resumed_values.len())],
					);
				}
			}
		}
		println!("mismatched parameters: {mismatches}/{}", reference.len());
		assert_eq!(
			mismatches, 0,
			"fresh-environment resume must reproduce the uninterrupted run bit-exactly"
		);
		Ok(())
	}
);

test_vk!(
	epsilon_greedy_selects_argmax_at_zero_and_streams_deterministic_noise,
	runtime,
	{
		use oasdk::ml::rl::epsilon_greedy;

		// Four lanes x two actions with distinct argmax positions.
		let q = oa::Matrix::new_from_f32(
			[4, 2],
			&[
				1.0, 2.0, // lane 0 -> action 1
				3.0, 0.5, // lane 1 -> action 0
				-1.0, -0.5, // lane 2 -> action 1
				0.25, 0.25, // lane 3 -> action 0 (first argmax wins ties)
			],
		)?;
		let greedy = epsilon_greedy(&runtime, &q, 4, 2, 0.0, 77, 0)?;
		runtime.checkpoint()?.wait()?;
		assert_eq!(greedy.read::<i32>()?, vec![1, 0, 1, 0]);

		// Full exploration is deterministic per seed and selection index and
		// stays in range.
		let first = epsilon_greedy(&runtime, &q, 4, 2, 1.0, 77, 0)?.read::<i32>()?;
		let repeated = epsilon_greedy(&runtime, &q, 4, 2, 1.0, 77, 0)?.read::<i32>()?;
		assert_eq!(first, repeated);
		assert!(first.iter().all(|action| (0..2).contains(action)));
		// A different selection index streams different noise.
		let second = epsilon_greedy(&runtime, &q, 4, 2, 1.0, 77, 1)?.read::<i32>()?;
		// Not every lane need differ, but the stream as a whole must not be
		// identical noise reuse — verify over several indices instead.
		let mut any_difference = first != second;
		for index in 2..8 {
			let next = epsilon_greedy(&runtime, &q, 4, 2, 1.0, 77, index)?.read::<i32>()?;
			if next != first {
				any_difference = true;
			}
		}
		assert!(any_difference, "selection noise must stream, not repeat");
		Ok(())
	}
);

test_vk!(
	dqn_driver_fills_replay_and_completes_updates_on_cart_pole,
	runtime,
	{
		use oa::ml::{Adam, Module, ReplayBuffer, training::DqnTrainer};
		use oasdk::ml::rl::{DqnDriverConfig, drive_dqn};
		use std::rc::Rc;

		// Small Q-network: 4 -> 32 -> 32 -> 2.
		let make_q = |seed: u64| -> oa::Result<oa::ml::nn::Sequential> {
			let mut network = oa::ml::nn::Sequential::new();
			network.add(Rc::new(oa::ml::nn::Linear::new_with_seed_on(
				&runtime, 4, 32, seed,
			)?))?;
			network.add(Rc::new(oa::ml::nn::Relu::new()))?;
			network.add(Rc::new(oa::ml::nn::Linear::new_with_seed_on(
				&runtime,
				32,
				32,
				seed + 1,
			)?))?;
			network.add(Rc::new(oa::ml::nn::Relu::new()))?;
			network.add(Rc::new(oa::ml::nn::Linear::new_with_seed_on(
				&runtime,
				32,
				2,
				seed + 2,
			)?))?;
			Ok(network)
		};
		let online = make_q(41)?;
		let target = make_q(41)?;
		let mut optimizer = Adam::new(online.all_parameters()?, 1.0e-3)?;
		let replay = ReplayBuffer::new(
			&runtime,
			oa::ml::ReplayConfig {
				capacity: 4_096,
				observation_shape: vec![4],
				action_shape: vec![],
				action_dtype: oa::DType::I32,
			},
		)?;
		let mut environment = CartPole::new(
			&runtime,
			CartPoleConfig {
				environments: 8,
				seed: 77,
				..CartPoleConfig::default()
			},
		)?;
		// The constructor's initial reset holds capture open; target
		// synchronization at trainer construction submits eager copies and
		// cannot overlap it.
		let initial = environment.submit()?;
		environment.wait(&initial)?;
		let updates = 20_u64;
		let report = {
			let mut trainer = DqnTrainer::new(
				&runtime,
				&online,
				&target,
				&mut optimizer,
				&replay,
				oa::ml::training::DqnTrainerConfig {
					updates,
					batch_size: 32,
					target_update_interval: 5,
					observation_shape: vec![4],
					seed: 91,
					..oa::ml::training::DqnTrainerConfig::default()
				},
			)?;
			let report = drive_dqn(
				&runtime,
				&mut trainer,
				&online,
				&mut environment,
				&replay,
				&DqnDriverConfig {
					epsilon_start: 0.5,
					epsilon_end: 0.05,
					epsilon_decay_steps: 500,
					warmup_steps: 4,
					updates_per_step: 1,
					seed: 5,
					interaction_budget: 10_000,
				},
				4,
				2,
			)?;
			trainer.finish()?;
			report
		};
		environment.close()?;
		assert_eq!(report.updates_completed, updates);
		assert!(report.final_mean_abs_td_error.is_finite());
		println!(
			"dqn smoke: {} interactions -> {} updates · td {:.5} · {:.1}s",
			report.interaction_steps,
			report.updates_completed,
			report.final_mean_abs_td_error,
			report.training_seconds,
		);
		Ok(())
	}
);
