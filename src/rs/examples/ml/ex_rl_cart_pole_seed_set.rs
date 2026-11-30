//! Multi-seed PPO learning validation on CartPole.
//!
//! The §4 exit gate requires PPO learning validated across a documented seed
//! set rather than one tuned seed. This example trains the tutorial workload
//! — 64 environments × 128-step horizon × 40 rollouts, 4 PPO epochs, AdamW
//! 2.5e-4 — once per seed in `SEED_SET` and evaluates before/after on
//! independent evaluation seeds through the shared driver's protocol
//! (evaluation horizon 500, seed offset per evaluation record).
//!
//! Every seed derives all run seeds deterministically: model initialization,
//! trainer action sampling, and the training environment use the seed
//! directly; evaluation uses `seed ^ EVALUATION_MASK` so learning claims never
//! measure the training distribution. The step budget is fixed at
//! 64 × 128 × 40 = 327 680 environment transitions per seed.
//!
//! Gates per seed: improvement of at least +25 mean completed return and a
//! final mean completed return of at least 75 — the tutorial floors. The
//! distribution line publishes min/mean/max across the seed set.

use std::time::Instant;

use oa::ml::{
	AdamW, CategoricalActorCritic, CategoricalActorCriticConfig, Module,
	environment::Environment,
	evaluation::{PolicyEvaluationConfig, PolicyEvaluationMetrics, evaluate_categorical},
	training::{PpoTrainer, PpoTrainerConfig},
};
use oasdk::ml::rl::{CartPole, CartPoleConfig};

/// Documented validation seed set. Each entry is one independent training
/// run; the set is fixed so the published distribution is reproducible.
const SEED_SET: [u64; 3] = [0x0a11_ce55, 0x5eed_0002, 0x5eed_0003];
/// Evaluation seeds differ from every training seed bit pattern.
const EVALUATION_MASK: u64 = 0x0e7a_1000_0000_0000;

const ENVIRONMENTS: u32 = 64;
const HORIZON: usize = 128;
const ROLLOUTS: u64 = 40;
const UPDATE_EPOCHS: u64 = 4;
const LEARNING_RATE: f32 = 2.5e-4;
const EVALUATION_HORIZON: usize = 500;
const MAX_EPISODE_STEPS: u32 = 500;

fn evaluate(
	runtime: &oa::Runtime,
	model: &CategoricalActorCritic,
	seed: u64,
) -> oa::Result<PolicyEvaluationMetrics> {
	let mut environment = CartPole::new(
		runtime,
		CartPoleConfig {
			environments: ENVIRONMENTS,
			max_episode_steps: MAX_EPISODE_STEPS,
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

struct SeedOutcome {
	seed: u64,
	before: f32,
	after: f32,
	episodes: u64,
	training_seconds: f64,
}

fn train_one_seed(runtime: &oa::Runtime, seed: u64) -> oa::Result<SeedOutcome> {
	let evaluation_seed = seed ^ EVALUATION_MASK;
	let model = CategoricalActorCritic::new(CategoricalActorCriticConfig {
		observation_size: 4,
		action_count: 2,
		hidden_size: 64,
		seed,
	})?;
	let mut optimizer = AdamW::new_with_hyperparameters(
		model.all_parameters()?,
		LEARNING_RATE,
		0.9,
		0.999,
		1.0e-8,
		0.0,
	)?;
	let before = evaluate(runtime, &model, evaluation_seed)?;
	let mut environment = CartPole::new(
		runtime,
		CartPoleConfig {
			environments: ENVIRONMENTS,
			max_episode_steps: MAX_EPISODE_STEPS,
			seed,
			..CartPoleConfig::default()
		},
	)?;
	let started = Instant::now();
	{
		let mut trainer = PpoTrainer::new(
			runtime,
			&model,
			&mut optimizer,
			PpoTrainerConfig {
				rollouts: ROLLOUTS,
				horizon: HORIZON,
				environments: ENVIRONMENTS as usize,
				update_epochs: UPDATE_EPOCHS,
				observation_shape: vec![4],
				seed,
				..PpoTrainerConfig::default()
			},
		)?;
		oa::ml::training::drive_categorical_ppo(
			&mut trainer,
			&model,
			&mut environment,
			|| {
				CartPole::new(
					runtime,
					CartPoleConfig {
						environments: ENVIRONMENTS,
						max_episode_steps: MAX_EPISODE_STEPS,
						seed: evaluation_seed,
						..CartPoleConfig::default()
					},
				)
			},
			&oa::ml::training::PpoDriverConfig {
				evaluation_interval: 0,
				evaluation_horizon: EVALUATION_HORIZON,
				training_seed: seed,
				evaluation_seed,
			},
		)?;
		trainer.finish()?;
	}
	environment.close()?;
	let training_seconds = started.elapsed().as_secs_f64();
	let after = evaluate(runtime, &model, evaluation_seed)?;
	Ok(SeedOutcome {
		seed,
		before: before.mean_completed_return,
		after: after.mean_completed_return,
		episodes: after.completed_episodes,
		training_seconds,
	})
}

fn main() -> oa::Result<()> {
	let runtime = oa::Runtime::new()?;
	oa::Runtime::set_default(runtime.clone());

	println!("\nOA reinforcement learning — CartPole PPO seed-set validation");
	println!(
		"  workload: {ENVIRONMENTS} env x {HORIZON} steps x {ROLLOUTS} rollouts · {} transitions/seed",
		u64::from(ENVIRONMENTS) * HORIZON as u64 * ROLLOUTS
	);
	println!(
		"  protocol: independent evaluation seeds (seed ^ {EVALUATION_MASK:#x}) · evaluation horizon {EVALUATION_HORIZON}"
	);
	println!("  seeds:    {:x?}", SEED_SET);

	let mut outcomes = Vec::new();
	for &seed in &SEED_SET {
		let outcome = train_one_seed(&runtime, seed)?;
		println!(
			"  seed {:x}: before {:.2} -> after {:.2} (improvement {:+.2}, {} episodes, {:.1}s)",
			outcome.seed,
			outcome.before,
			outcome.after,
			outcome.after - outcome.before,
			outcome.episodes,
			outcome.training_seconds,
		);
		outcomes.push(outcome);
	}

	let returns: Vec<f32> = outcomes.iter().map(|outcome| outcome.after).collect();
	let mean = returns.iter().sum::<f32>() / returns.len() as f32;
	let minimum = returns.iter().copied().fold(f32::INFINITY, f32::min);
	let maximum = returns.iter().copied().fold(f32::NEG_INFINITY, f32::max);
	let improvements: Vec<f32> = outcomes
		.iter()
		.map(|outcome| outcome.after - outcome.before)
		.collect();
	let mean_improvement = improvements.iter().sum::<f32>() / improvements.len() as f32;
	println!(
		"  distribution: final return min {:.2} · mean {:.2} · max {:.2} · mean improvement {:+.2}",
		minimum, mean, maximum, mean_improvement
	);

	for outcome in &outcomes {
		assert!(
			outcome.after >= outcome.before + 25.0,
			"seed {:x} must improve by at least +25 (got {:+.2})",
			outcome.seed,
			outcome.after - outcome.before,
		);
		assert!(
			outcome.after >= 75.0,
			"seed {:x} must reach mean completed return 75 (got {:.2})",
			outcome.seed,
			outcome.after,
		);
	}
	Ok(())
}
