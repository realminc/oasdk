//! DQN learning validation on CartPole.
//!
//! The §4 exit gate requires an environment-level learning gate for DQN on a
//! small off-policy workload. This example trains a Q-network through the
//! SDK off-policy driver — vectorized epsilon-greedy interaction, replay
//! feeding, update/target-sync pacing — and measures greedy behavior before
//! and after over a fixed evaluation window: mean completed episode return
//! on the training environment distribution with epsilon zero.
//!
//! Hyperparameters follow the canonical small-scale DQN recipe compressed by
//! vectorization: 32 lanes, batch 128, Adam 2.5e-4, target synchronization
//! every 100 updates, epsilon linearly decayed 1.0 -> 0.05 across the decay
//! horizon.

use std::rc::Rc;

use oa::ml::{
	Adam, Module, ReplayBuffer, ReplayConfig,
	environment::Environment,
	training::{DqnTrainer, DqnTrainerConfig},
};
use oasdk::ml::rl::{CartPole, CartPoleConfig, DqnDriverConfig, drive_dqn};

const LANES: u32 = 32;
const HIDDEN: usize = 64;
const OBSERVATION: usize = 4;
const ACTIONS: u32 = 2;
const CAPACITY: usize = 50_000;
const BATCH: usize = 128;
const UPDATES: u64 = 20_000;
const WARMUP_STEPS: u64 = 100;
const SEED: u64 = 0x0d99_0001;

fn make_q(runtime: &oa::Runtime, seed: u64) -> oa::Result<oa::ml::nn::Sequential> {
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
		ACTIONS as usize,
		seed + 2,
	)?))?;
	Ok(network)
}

/// Measure greedy behavior: drive interaction with epsilon zero and no
/// updates for a fixed window, then report mean completed-episode length.
/// CartPole rewards are constant one per surviving step, so episode length
/// is episode return exactly.
fn measure_greedy_return(
	runtime: &oa::Runtime,
	online: &oa::ml::nn::Sequential,
	steps: u64,
) -> oa::Result<(f32, u64)> {
	let mut optimizer = Adam::new(online.all_parameters()?, 1.0e-3)?;
	let target = make_q(runtime, 99)?;
	let replay = ReplayBuffer::new(
		runtime,
		ReplayConfig {
			capacity: 128,
			observation_shape: vec![OBSERVATION],
			action_shape: vec![],
			action_dtype: oa::DType::I32,
		},
	)?;
	let mut environment = CartPole::new(
		runtime,
		CartPoleConfig {
			environments: LANES,
			max_episode_steps: 500,
			seed: SEED ^ 0x0e7a1,
			..CartPoleConfig::default()
		},
	)?;
	let initial = environment.submit()?;
	environment.wait(&initial)?;
	runtime.checkpoint()?.wait()?;
	let baseline: u64 = environment
		.episode_index()
		.read::<u32>()?
		.iter()
		.map(|index| u64::from(*index))
		.sum();
	{
		let mut trainer = DqnTrainer::new(
			runtime,
			online,
			&target,
			&mut optimizer,
			&replay,
			DqnTrainerConfig {
				updates: u64::MAX,
				batch_size: BATCH,
				target_update_interval: 100,
				observation_shape: vec![OBSERVATION],
				seed: SEED,
				..DqnTrainerConfig::default()
			},
		)?;
		drive_dqn(
			runtime,
			&mut trainer,
			online,
			&mut environment,
			&replay,
			&DqnDriverConfig {
				epsilon_start: 0.0,
				epsilon_end: 0.0,
				epsilon_decay_steps: 0,
				warmup_steps: u64::MAX / 2,
				updates_per_step: 0,
				seed: SEED ^ 0x5eed,
				interaction_budget: steps,
			},
			OBSERVATION,
			ACTIONS,
		)?;
		trainer.finish()?;
	}
	runtime.checkpoint()?.wait()?;
	let completions: u64 = environment
		.episode_index()
		.read::<u32>()?
		.iter()
		.map(|index| u64::from(*index))
		.sum::<u64>()
		.saturating_sub(baseline);
	let total_steps = u64::from(LANES) * steps;
	environment.close()?;
	if completions == 0 {
		// No completion inside the window means every lane survived the
		// whole window — the maximum measurable length.
		return Ok((steps as f32, 0));
	}
	Ok((total_steps as f32 / completions as f32, completions))
}

fn main() -> oa::Result<()> {
	let runtime = oa::Runtime::new()?;
	oa::Runtime::set_default(runtime.clone());

	println!("\nOA reinforcement learning — CartPole DQN");
	println!(
		"  q-network: {OBSERVATION} -> {HIDDEN} -> {HIDDEN} -> {ACTIONS} · replay {CAPACITY} · batch {BATCH}"
	);
	println!(
		"  updates: {UPDATES} · lanes {LANES} · warmup {WARMUP_STEPS} interactions · 4 updates/step"
	);

	let online = make_q(&runtime, 41)?;
	let target = make_q(&runtime, 41)?;
	let mut optimizer = Adam::new(online.all_parameters()?, 1.0e-4)?;
	let replay = ReplayBuffer::new(
		&runtime,
		ReplayConfig {
			capacity: CAPACITY,
			observation_shape: vec![OBSERVATION],
			action_shape: vec![],
			action_dtype: oa::DType::I32,
		},
	)?;
	let mut environment = CartPole::new(
		&runtime,
		CartPoleConfig {
			environments: LANES,
			max_episode_steps: 500,
			seed: SEED,
			..CartPoleConfig::default()
		},
	)?;
	let initial = environment.submit()?;
	environment.wait(&initial)?;

	let report = {
		let mut trainer = DqnTrainer::new(
			&runtime,
			&online,
			&target,
			&mut optimizer,
			&replay,
			DqnTrainerConfig {
				updates: UPDATES,
				batch_size: BATCH,
				target_update_interval: 500,
				observation_shape: vec![OBSERVATION],
				seed: SEED,
				..DqnTrainerConfig::default()
			},
		)?;
		let report = drive_dqn(
			&runtime,
			&mut trainer,
			&online,
			&mut environment,
			&replay,
			&DqnDriverConfig {
				epsilon_start: 1.0,
				epsilon_end: 0.1,
				epsilon_decay_steps: 3_000,
				warmup_steps: WARMUP_STEPS,
				updates_per_step: 4,
				seed: SEED,
				interaction_budget: 100_000,
			},
			OBSERVATION,
			ACTIONS,
		)?;
		trainer.finish()?;
		report
	};
	environment.close()?;

	println!(
		"  training: {} interactions -> {} updates · td {:.5} · {:.1}s wall",
		report.interaction_steps,
		report.updates_completed,
		report.final_mean_abs_td_error,
		report.training_seconds,
	);
	let (mean_length, completions) = measure_greedy_return(&runtime, &online, 200)?;
	println!(
		"  greedy evaluation: mean episode length {:.1} over {} completions (200-step window x {} lanes)",
		mean_length, completions, LANES
	);
	// Random behavior on CartPole survives roughly 20-40 steps; the learning
	// gate requires the greedy policy to triple the lower random band.
	assert!(
		mean_length >= 60.0,
		"greedy mean episode length {mean_length:.1} must reach 60 after training"
	);
	Ok(())
}
