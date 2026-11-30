//! SAC learning validation on Pendulum.
//!
//! The §4 exit gate requires an environment-level learning gate for SAC on a
//! continuous-control workload. This example trains actor and twin critics
//! through the SDK off-policy driver — vectorized stochastic interaction,
//! replay feeding, update/target-sync pacing — and measures behavior before
//! and after over a fixed evaluation window: mean per-step reward on the
//! training environment distribution under the stochastic policy.
//!
//! Evaluation uses the stochastic policy rather than the mean-action
//! deterministic variant because the operation catalog does not yet expose a
//! composable elementwise tanh for the mean path; the protocol is identical
//! before and after training, so the comparison isolates learning. Pendulum
//! cost is theta^2 + 0.1 theta_dot^2 + 0.001 torque^2 negated: random torque
//! behavior averages roughly -4 to -8 per step while a swing-up policy
//! approaches -1.
//!
//! The qualified recipe uses 32 lanes, batch 128, Adam 3e-4, entropy
//! coefficient 0.2, four updates per interaction, and exact target critic
//! synchronization every 500 updates.

use std::rc::Rc;

use oa::matrix;
use oa::ml::{
	Adam, Module, ReplayBuffer, ReplayConfig,
	environment::Environment,
	policy,
	training::{SacTrainer, SacTrainerConfig},
};
use oasdk::ml::rl::{Pendulum, PendulumConfig, SacDriverConfig, drive_sac};

fn env_u64(name: &str, default: u64) -> u64 {
	std::env::var(name)
		.ok()
		.and_then(|value| value.parse().ok())
		.unwrap_or(default)
}

const LANES: u32 = 32;
const HIDDEN: usize = 64;
const OBSERVATION: usize = 3;
const ACTION_DIM: usize = 1;
const CAPACITY: usize = 50_000;
const BATCH: usize = 128;
const WARMUP_STEPS: u64 = 100;
const SEED: u64 = 0x5ac0_0001;
const MAX_TORQUE: f32 = 2.0;

fn make_actor(runtime: &oa::Runtime, seed: u64) -> oa::Result<oa::ml::nn::Sequential> {
	let mut network = oa::ml::nn::Sequential::new();
	network.add(Rc::new(oa::ml::nn::Linear::new_with_seed_on(
		runtime,
		OBSERVATION,
		HIDDEN,
		seed,
	)?))?;
	network.add(Rc::new(oa::ml::nn::Relu::new()))?;
	network.add(Rc::new(oa::ml::nn::Linear::new_with_seed_on(
		runtime,
		HIDDEN,
		HIDDEN,
		seed + 1,
	)?))?;
	network.add(Rc::new(oa::ml::nn::Relu::new()))?;
	network.add(Rc::new(oa::ml::nn::Linear::new_with_seed_on(
		runtime,
		HIDDEN,
		2 * ACTION_DIM,
		seed + 2,
	)?))?;
	Ok(network)
}

fn make_critic(runtime: &oa::Runtime, seed: u64) -> oa::Result<oa::ml::nn::Sequential> {
	let mut network = oa::ml::nn::Sequential::new();
	network.add(Rc::new(oa::ml::nn::Linear::new_with_seed_on(
		runtime,
		OBSERVATION + ACTION_DIM,
		HIDDEN,
		seed,
	)?))?;
	network.add(Rc::new(oa::ml::nn::Relu::new()))?;
	network.add(Rc::new(oa::ml::nn::Linear::new_with_seed_on(
		runtime,
		HIDDEN,
		HIDDEN,
		seed + 1,
	)?))?;
	network.add(Rc::new(oa::ml::nn::Relu::new()))?;
	network.add(Rc::new(oa::ml::nn::Linear::new_with_seed_on(
		runtime,
		HIDDEN,
		1,
		seed + 2,
	)?))?;
	Ok(network)
}

/// Measure mean per-step reward under the stochastic policy over a fixed
/// interaction window with no learning. The sampling seeds derive from the
/// fixed evaluation seed and the interaction index, identical across the
/// before/after measurements.
fn measure_reward(
	runtime: &oa::Runtime,
	actor: &oa::ml::nn::Sequential,
	steps: u64,
) -> oa::Result<f32> {
	let mut environment = Pendulum::new(
		runtime,
		PendulumConfig {
			environments: LANES,
			seed: SEED ^ 0x0e7a1,
			..PendulumConfig::default()
		},
	)?;
	let initial = environment.submit()?;
	environment.wait(&initial)?;
	let mut total_reward = 0.0_f32;
	for index in 0..steps {
		environment.begin()?;
		let recorded = (|| {
			let observation = environment.observation().clone();
			let flat = matrix::reshape(&observation, [LANES as usize, OBSERVATION])?;
			let output = actor.forward(&flat)?;
			let mean = matrix::slice(&output, 1, 0, 1)?;
			let log_stddev = matrix::slice(&output, 1, 1, 2)?;
			let value = matrix::full_on(runtime, [LANES as usize], 0.0)?;
			let noise_seed = (SEED ^ 0x5eed).wrapping_add(index.wrapping_mul(0x9e37_79b9));
			let sampled = policy::sample_tanh_normal(
				&mean,
				&log_stddev,
				&value,
				-MAX_TORQUE,
				MAX_TORQUE,
				noise_seed,
				1.0e-6,
			)?;
			let transition = environment.step(&sampled.action)?;
			environment.reset_completed()?;
			Ok::<oa::Matrix, oa::Error>(transition.reward().clone())
		})();
		let reward = match recorded {
			Ok(reward) => reward,
			Err(error) => {
				let _ = environment.cancel();
				return Err(error);
			}
		};
		let event = environment.submit()?;
		environment.wait(&event)?;
		total_reward += reward.read_f32()?.iter().sum::<f32>();
	}
	environment.close()?;
	Ok(total_reward / (steps as f32 * LANES as f32))
}

fn main() -> oa::Result<()> {
	let runtime = oa::Runtime::new()?;
	oa::Runtime::set_default(runtime.clone());
	let updates = env_u64("OA_SAC_GATE_UPDATES", 20_000);
	let updates_per_step = env_u64("OA_SAC_GATE_UPDATES_PER_STEP", 4);
	let eval_steps = env_u64("OA_SAC_GATE_EVAL_STEPS", 200);
	let target_update_interval = env_u64("OA_SAC_GATE_TARGET_INTERVAL", 500);

	println!("\nOA reinforcement learning — Pendulum SAC");
	println!(
		"  actor: {OBSERVATION} -> {HIDDEN} -> {HIDDEN} -> {} · twin critics · replay {CAPACITY} · batch {BATCH}",
		2 * ACTION_DIM
	);
	println!("  updates: {updates} · lanes {LANES} · warmup {WARMUP_STEPS} interactions");
	println!(
		"  updates per interaction: {updates_per_step} · target sync interval: {target_update_interval}"
	);

	let actor = make_actor(&runtime, 41)?;
	let critic1 = make_critic(&runtime, 51)?;
	let critic2 = make_critic(&runtime, 53)?;
	let target_critic1 = make_critic(&runtime, 51)?;
	let target_critic2 = make_critic(&runtime, 53)?;
	let mut actor_optimizer = Adam::new(actor.all_parameters()?, 3.0e-4)?;
	let mut critic_parameters = critic1.all_parameters()?;
	critic_parameters.extend(critic2.all_parameters()?);
	let mut critic_optimizer = Adam::new(critic_parameters, 3.0e-4)?;
	let replay = ReplayBuffer::new(
		&runtime,
		ReplayConfig {
			capacity: CAPACITY,
			observation_shape: vec![OBSERVATION],
			action_shape: vec![ACTION_DIM],
			action_dtype: oa::DType::F32,
		},
	)?;

	let untrained_reward = measure_reward(&runtime, &actor, eval_steps)?;
	println!("  untrained evaluation: mean reward per step {untrained_reward:.3}");

	let mut environment = Pendulum::new(
		&runtime,
		PendulumConfig {
			environments: LANES,
			seed: SEED,
			..PendulumConfig::default()
		},
	)?;
	let initial = environment.submit()?;
	environment.wait(&initial)?;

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
			SacTrainerConfig {
				updates,
				batch_size: BATCH,
				target_update_interval,
				observation_shape: vec![OBSERVATION],
				action_dimensions: ACTION_DIM,
				action_minimum: -MAX_TORQUE,
				action_maximum: MAX_TORQUE,
				seed: SEED,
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
				warmup_steps: WARMUP_STEPS,
				updates_per_step,
				seed: SEED,
				interaction_budget: 200_000,
			},
			OBSERVATION,
			ACTION_DIM,
			-MAX_TORQUE,
			MAX_TORQUE,
		)?;
		trainer.finish()?;
		report
	};
	environment.close()?;

	println!(
		"  training: {} interactions -> {} updates · actor {:.5} critic {:.5} · {:.1}s wall",
		report.interaction_steps,
		report.updates_completed,
		report.final_actor_loss,
		report.final_critic_loss,
		report.training_seconds,
	);
	let trained_reward = measure_reward(&runtime, &actor, eval_steps)?;
	println!("  trained evaluation: mean reward per step {trained_reward:.3}");

	// The learning gate: trained behavior must improve over the untrained
	// baseline by a clear margin. Random-torque Pendulum averages roughly
	// -4 to -8 per step; reaching -2.5 evidences swing-up learning rather
	// than noise.
	assert!(
		trained_reward > untrained_reward + 1.0,
		"trained reward {trained_reward:.3} must improve on untrained {untrained_reward:.3} by at least 1.0"
	);
	assert!(
		trained_reward > -2.5,
		"trained reward {trained_reward:.3} must reach -2.5 per step"
	);
	println!("  learning gate: PASS");
	Ok(())
}
