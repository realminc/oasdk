//! Off-policy SAC interaction driving over continuous-action environments.
//!
//! The SAC trainer owns replay updates and target synchronization; this
//! module owns the missing interaction half: stochastic continuous action
//! selection through the shared tanh-squashed Gaussian sampler, environment
//! stepping, and replay feeding at the correct boundary semantics. The
//! sampler's noise derives deterministically from the configured seed and a
//! host-advanced interaction index, so runs reproduce exactly while
//! successive interactions never reuse noise.

use oa::Matrix;
use oa::ml::environment::Environment;
use oa::ml::training::SacTrainer;
use oa::ml::{Module, ReplayBuffer, ReplayTransition, policy};
use oa::{Error, Runtime, matrix};

/// Configuration for [`drive_sac`].
#[derive(Clone, Debug)]
pub struct SacDriverConfig {
	/// Interaction steps before the first update — the replay warmup
	/// frontier. Warmup actions come from the stochastic policy exactly as
	/// post-warmup actions do; the trainer requires one full batch minimum.
	pub warmup_steps: u64,
	/// Updates per interaction step once warming is complete.
	pub updates_per_step: u64,
	/// Seed for action-sampling noise and the initial environment reset.
	pub seed: u64,
	/// Total interaction steps bounding the run when the update budget does
	/// not close first.
	pub interaction_budget: u64,
}

impl Default for SacDriverConfig {
	fn default() -> Self {
		Self {
			warmup_steps: 1_000,
			updates_per_step: 1,
			seed: 0x5ac0_0000,
			interaction_budget: 100_000,
		}
	}
}

/// Report returned by [`drive_sac`].
#[derive(Clone, Debug, Default)]
pub struct SacDriverReport {
	/// Vector interaction steps executed.
	pub interaction_steps: u64,
	/// Updates completed at the end of driving.
	pub updates_completed: u64,
	/// Actor loss of the final update.
	pub final_actor_loss: f32,
	/// Critic loss of the final update.
	pub final_critic_loss: f32,
	/// Wall seconds inside the driver.
	pub training_seconds: f64,
}

/// Drive stochastic-policy interaction and SAC updates to the update budget.
///
/// The loop interleaves one vectorized environment interaction with
/// `updates_per_step` trainer updates once replay warmup completes. Every
/// interaction is one recorded transaction: the actor forward, tanh-squashed
/// Gaussian sampling, the step kernel, the replay append copy (capturing the
/// pre-reset successor, so truncation bootstrap reads the correct state),
/// and the completed-lane reset. Driving ends when the trainer completes its
/// update budget or the interaction budget is exhausted.
///
/// The actor module receives `[lanes, observation_elements]` and must return
/// `[lanes, 2 * action_dimensions]` — mean then log-standard-deviation,
/// exactly as the trainer's update-time composition requires.
///
/// # Errors
///
/// Returns environment, sampling, replay, or update errors.
#[expect(
	clippy::too_many_arguments,
	reason = "the driver takes the trainer, model, environment, replay, and continuous-action geometry explicitly"
)]
pub fn drive_sac<E: Environment>(
	runtime: &Runtime,
	trainer: &mut SacTrainer<'_, '_>,
	actor: &dyn Module,
	environment: &mut E,
	replay: &ReplayBuffer,
	config: &SacDriverConfig,
	observation_elements: usize,
	action_dimensions: usize,
	action_minimum: f32,
	action_maximum: f32,
) -> oa::Result<SacDriverReport> {
	let started = std::time::Instant::now();
	let lanes = environment.environments();
	let mut interaction_index = 0_u64;
	let mut interaction_steps = 0_u64;
	let mut report = SacDriverReport::default();

	// Finalize any constructor-recorded reset before eager setup: first-use
	// pipeline work cannot submit while the construction transaction holds
	// capture open.
	if environment.execution().has_active_recording() {
		let event = environment.submit()?;
		environment.wait(&event)?;
	}
	if environment.execution().submission_count() == 0
		&& !environment.execution().has_active_recording()
		&& !environment.holds_committed_state()
	{
		environment.reset(config.seed)?;
		let event = environment.submit()?;
		environment.wait(&event)?;
	}

	// The first actor forward compiles pipelines through eager setup; run one
	// throwaway interaction-shape forward outside every transaction so the
	// recorded loop never hits first-use compilation mid-capture.
	{
		let warmup_observation = Matrix::new_from_f32_on(
			runtime,
			[lanes as usize, observation_elements],
			&vec![0.0_f32; lanes as usize * observation_elements],
		)?;
		let _ = actor.forward(&warmup_observation)?;
		runtime.checkpoint()?.wait()?;
	}

	while !trainer.is_done() && interaction_steps < config.interaction_budget {
		environment.begin()?;
		let recorded = (|| {
			let observation = environment.observation().clone();
			let flat = matrix::reshape(&observation, [lanes as usize, observation_elements])?;
			let output = actor.forward(&flat)?;
			let width = action_dimensions
				.checked_mul(2)
				.ok_or_else(|| Error::resource_exhausted("SAC driver actor width overflows"))?;
			if output.shape() != [lanes as usize, width] {
				return Err(Error::invalid_argument(
					"SAC driver actor must return [lanes, 2 * action_dimensions]",
				));
			}
			let split = i64::try_from(action_dimensions)
				.map_err(|_| Error::resource_exhausted("SAC action width exceeds i64"))?;
			let end = i64::try_from(width)
				.map_err(|_| Error::resource_exhausted("SAC actor width exceeds i64"))?;
			let mean = matrix::slice(&output, 1, 0, split)?;
			let log_stddev = matrix::slice(&output, 1, split, end)?;
			let value = matrix::full_on(runtime, [lanes as usize], 0.0)?;
			let noise_seed = config
				.seed
				.wrapping_add(interaction_index.wrapping_mul(0x9e37_79b9));
			interaction_index = interaction_index
				.checked_add(1)
				.ok_or_else(|| Error::resource_exhausted("SAC interaction index exhausted"))?;
			let sampled = policy::sample_tanh_normal(
				&mean,
				&log_stddev,
				&value,
				action_minimum,
				action_maximum,
				noise_seed,
				1.0e-6,
			)?;
			let transition = environment.step(&sampled.action)?;
			replay.append(&ReplayTransition::new(
				transition.observation().clone(),
				sampled.action.clone(),
				transition.next_observation().clone(),
				transition.reward().clone(),
				transition.terminated().clone(),
				transition.truncated().clone(),
			))?;
			environment.reset_completed()?;
			Ok::<(), oa::Error>(())
		})();
		if let Err(error) = recorded {
			let _ = environment.cancel();
			return Err(error);
		}
		let event = environment.submit()?;
		environment.wait(&event)?;
		interaction_steps += 1;

		if interaction_steps > config.warmup_steps {
			for _ in 0..config.updates_per_step {
				if !trainer.update()? {
					break;
				}
			}
		}
	}

	report.interaction_steps = interaction_steps;
	report.updates_completed = trainer.metrics().update;
	report.final_actor_loss = trainer.metrics().actor_loss;
	report.final_critic_loss = trainer.metrics().critic_loss;
	report.training_seconds = started.elapsed().as_secs_f64();
	Ok(report)
}
