use oa::ml::environment::Environment;
use oasdk::ml::rl::{Pendulum, PendulumConfig};

#[derive(Clone, Copy)]
struct CpuStep {
	state: [f32; 2],
	reward: f32,
}

fn angle_normalize(value: f32) -> f32 {
	value - std::f32::consts::TAU * ((value + std::f32::consts::PI) / std::f32::consts::TAU).floor()
}

fn step_cpu(state: [f32; 2], torque: f32, config: PendulumConfig) -> CpuStep {
	let [theta, theta_dot] = state;
	let torque = torque.clamp(-config.max_torque, config.max_torque);
	let cost = angle_normalize(theta).powi(2) + 0.1 * theta_dot.powi(2) + 0.001 * torque.powi(2);
	let acceleration = (-3.0 * config.gravity / (2.0 * config.length)
		* (theta + std::f32::consts::PI).sin()
		+ 3.0 / (config.mass * config.length * config.length) * torque)
		* config.time_step;
	let new_dot = (theta_dot + acceleration).clamp(-config.max_speed, config.max_speed);
	let new_theta = theta + new_dot * config.time_step;
	CpuStep {
		state: [new_theta, new_dot],
		reward: -cost,
	}
}

#[test]
fn dynamics_identity_covers_behavior_but_not_lane_or_seed_policy() {
	let reference = PendulumConfig::default();
	let identity = reference.dynamics_identity();
	let changed = PendulumConfig {
		gravity: 9.81,
		..reference
	};
	assert_ne!(identity, changed.dynamics_identity());
	let lanes = PendulumConfig {
		environments: 8,
		..reference
	};
	assert_eq!(identity, lanes.dynamics_identity());
}

test_vk!(pendulum_step_matches_cpu_oracle, runtime, {
	let config = PendulumConfig {
		environments: 4,
		seed: 42,
		..PendulumConfig::default()
	};
	let mut environment = Pendulum::new(&runtime, config)?;
	let initial_reset = environment.submit()?;
	environment.wait(&initial_reset)?;
	let initial = environment.observation().read_f32()?;
	// Every lane's initial observation must be on the unit circle.
	for lane in 0..4 {
		let cosine = initial[lane * 3];
		let sine = initial[lane * 3 + 1];
		assert!(
			(cosine * cosine + sine * sine - 1.0).abs() < 1e-4,
			"lane {lane} observation off unit circle"
		);
	}
	// Drive zero-torque steps and compare dynamics against the CPU oracle.
	let action = oa::Matrix::new_from_f32_on(&runtime, [4, 1], &[0.0; 4])?;
	let mut cpu_states: Vec<[f32; 2]> = (0..4)
		.map(|lane| {
			let cosine = initial[lane * 3];
			let sine = initial[lane * 3 + 1];
			[sine.atan2(cosine), initial[lane * 3 + 2]]
		})
		.collect();
	for step in 0..20 {
		let transition = environment.step(&action)?;
		let completion = environment.submit()?;
		environment.wait(&completion)?;
		let next_observation = transition.next_observation().read_f32()?;
		let rewards = transition.reward().read_f32()?;
		for lane in 0..4 {
			let cpu = step_cpu(cpu_states[lane], 0.0, config);
			cpu_states[lane] = cpu.state;
			if step > 0 {
				let device_cosine = next_observation[lane * 3];
				let device_sine = next_observation[lane * 3 + 1];
				let device_dot = next_observation[lane * 3 + 2];
				assert!(
					(device_cosine - cpu.state[0].cos()).abs() < 2e-3
						&& (device_sine - cpu.state[0].sin()).abs() < 2e-3
						&& (device_dot - cpu.state[1]).abs() < 2e-3,
					"lane {lane} step {step}: device [{device_cosine},{device_sine},{device_dot}] cpu {:?}",
					cpu.state
				);
			}
			assert!(
				(rewards[lane] - cpu.reward).abs() < 2e-3,
				"lane {lane} step {step} reward {} vs cpu {}",
				rewards[lane],
				cpu.reward
			);
		}
	}
	environment.close()?;
	Ok(())
});

test_vk!(
	sac_driver_fills_replay_and_completes_updates_on_pendulum,
	runtime,
	{
		use oa::ml::{Adam, Module, ReplayBuffer, training::SacTrainer};
		use oasdk::ml::rl::{SacDriverConfig, drive_sac};
		use std::rc::Rc;

		// Actor: 3 -> 32 -> 32 -> 2 (mean, log_std for the scalar torque).
		let actor = {
			let mut network = oa::ml::nn::Sequential::new();
			network.add(Rc::new(oa::ml::nn::Linear::new_with_seed_on(
				&runtime, 3, 32, 51,
			)?))?;
			network.add(Rc::new(oa::ml::nn::Relu::new()))?;
			network.add(Rc::new(oa::ml::nn::Linear::new_with_seed_on(
				&runtime, 32, 32, 52,
			)?))?;
			network.add(Rc::new(oa::ml::nn::Relu::new()))?;
			network.add(Rc::new(oa::ml::nn::Linear::new_with_seed_on(
				&runtime, 32, 2, 53,
			)?))?;
			network
		};
		// Twin critics: (observation 3 + action 1) -> 32 -> 1.
		let make_critic = |seed: u64| -> oa::Result<oa::ml::nn::Sequential> {
			let mut network = oa::ml::nn::Sequential::new();
			network.add(Rc::new(oa::ml::nn::Linear::new_with_seed_on(
				&runtime, 4, 32, seed,
			)?))?;
			network.add(Rc::new(oa::ml::nn::Relu::new()))?;
			network.add(Rc::new(oa::ml::nn::Linear::new_with_seed_on(
				&runtime,
				32,
				1,
				seed + 1,
			)?))?;
			Ok(network)
		};
		let critic1 = make_critic(61)?;
		let critic2 = make_critic(63)?;
		let target_critic1 = make_critic(61)?;
		let target_critic2 = make_critic(63)?;
		let mut actor_optimizer = Adam::new(actor.all_parameters()?, 1.0e-3)?;
		let mut critic_parameters = critic1.all_parameters()?;
		critic_parameters.extend(critic2.all_parameters()?);
		let mut critic_optimizer = Adam::new(critic_parameters, 1.0e-3)?;
		let replay = ReplayBuffer::new(
			&runtime,
			oa::ml::ReplayConfig {
				capacity: 4_096,
				observation_shape: vec![3],
				action_shape: vec![1],
				action_dtype: oa::DType::F32,
			},
		)?;
		let mut environment = Pendulum::new(
			&runtime,
			PendulumConfig {
				environments: 8,
				seed: 88,
				..PendulumConfig::default()
			},
		)?;
		// The constructor's initial reset holds capture open; target
		// synchronization at trainer construction submits eager copies and
		// cannot overlap it.
		let initial = environment.submit()?;
		environment.wait(&initial)?;
		let updates = 20_u64;
		let report = {
			let mut trainer = SacTrainer::new(
				&runtime,
				&actor,
				&critic1,
				&critic2,
				&target_critic1,
				&target_critic2,
				&mut actor_optimizer,
				&mut critic_optimizer,
				&replay,
				oa::ml::training::SacTrainerConfig {
					updates,
					batch_size: 32,
					target_update_interval: 5,
					observation_shape: vec![3],
					action_dimensions: 1,
					action_minimum: -2.0,
					action_maximum: 2.0,
					seed: 92,
					loss: oa::ml::loss::SacLossConfig::default(),
				},
			)?;
			let report = drive_sac(
				&runtime,
				&mut trainer,
				&actor,
				&mut environment,
				&replay,
				&SacDriverConfig {
					warmup_steps: 4,
					updates_per_step: 1,
					seed: 6,
					interaction_budget: 10_000,
				},
				3,
				1,
				-2.0,
				2.0,
			)?;
			trainer.finish()?;
			report
		};
		environment.close()?;
		assert_eq!(report.updates_completed, updates);
		assert!(report.final_actor_loss.is_finite());
		assert!(report.final_critic_loss.is_finite());
		println!(
			"sac smoke: {} interactions -> {} updates · actor {:.5} critic {:.5} · {:.1}s",
			report.interaction_steps,
			report.updates_completed,
			report.final_actor_loss,
			report.final_critic_loss,
			report.training_seconds,
		);
		Ok(())
	}
);
