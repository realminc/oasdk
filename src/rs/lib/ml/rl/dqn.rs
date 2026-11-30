//! Off-policy DQN interaction driving over vectorized environments.
//!
//! The DQN trainer owns replay updates and target synchronization; this
//! module owns the missing interaction half: epsilon-greedy action selection
//! through the SDK-owned extension kernel, environment stepping, and replay
//! feeding at the correct boundary semantics. Per-lane epsilon mixtures
//! cannot compose from the operation catalog (no comparison/select
//! primitives), so selection dispatches one extension kernel per interaction
//! step. Randomness streams deterministically from the configured seed and a
//! host-advanced selection index.

use oa::Matrix;
use oa::compute::{Kernel, KernelBinding, KernelPush};
use oa::ml::Module;
use oa::ml::environment::Environment;
use oa::ml::training::DqnTrainer;
use oa::ml::{ReplayBuffer, ReplayTransition};
use oa::{Runtime, matrix};

const WORKGROUP_SIZE: [u32; 3] = [256, 1, 1];
const EPSILON_GREEDY_SPIRV: &[u8] =
	include_bytes!(concat!(env!("OA_SHADER_DIR"), "/ml_epsilon_greedy_f32.spv"));

/// Per-lane epsilon-greedy action selection over Q-value rows.
///
/// `q` is a `[lanes, action_count]` F32 matrix; the result is a `[lanes]`
/// I32 action vector. With probability `epsilon` each lane selects a
/// uniform-random action, otherwise the first argmax of its row. Noise is a
/// deterministic function of `seed`, `selection_index`, and lane, so runs
/// reproduce exactly while successive selections never reuse noise.
///
/// # Errors
///
/// Returns kernel compilation, validation, or dispatch errors.
pub fn epsilon_greedy(
	runtime: &Runtime,
	q: &Matrix,
	lanes: u32,
	action_count: u32,
	epsilon: f32,
	seed: u64,
	selection_index: u64,
) -> oa::Result<Matrix> {
	let action = Matrix::new_from_slice_on(runtime, [lanes as usize], &vec![0_i32; lanes as usize])?;
	epsilon_greedy_into(
		runtime,
		q,
		&action,
		lanes,
		action_count,
		epsilon,
		seed,
		selection_index,
	)?;
	Ok(action)
}

/// [`epsilon_greedy`] writing into caller-owned output storage.
///
/// The output matrix must be allocated before any open capture transaction:
/// allocation-upload pairs are eager work and cannot submit mid-capture,
/// while this dispatch itself records in order.
///
/// # Errors
///
/// Returns kernel compilation, validation, or dispatch errors.
#[allow(
	clippy::too_many_arguments,
	reason = "the selection boundary keeps lanes, action count, epsilon, seed, and the noise cursor explicit"
)]
pub fn epsilon_greedy_into(
	runtime: &Runtime,
	q: &Matrix,
	action: &Matrix,
	lanes: u32,
	action_count: u32,
	epsilon: f32,
	seed: u64,
	selection_index: u64,
) -> oa::Result<()> {
	let kernel = Kernel::compile(
		runtime,
		"sdk.rl.epsilon_greedy",
		EPSILON_GREEDY_SPIRV,
		2,
		WORKGROUP_SIZE,
	)?;
	runtime.dispatch_kernel(
		&kernel,
		&[KernelBinding::Read(q), KernelBinding::Write(action)],
		&[
			KernelPush::U32(lanes),
			KernelPush::U32(action_count),
			KernelPush::F32(epsilon),
			KernelPush::U32(seed as u32),
			KernelPush::U32((seed >> 32) as u32),
			KernelPush::U32(selection_index as u32),
		],
		[lanes.div_ceil(WORKGROUP_SIZE[0]), 1, 1],
	)
}

/// Configuration for [`drive_dqn`].
#[derive(Clone, Debug)]
pub struct DqnDriverConfig {
	/// Epsilon at the first interaction step.
	pub epsilon_start: f32,
	/// Epsilon after the decay horizon.
	pub epsilon_end: f32,
	/// Interaction steps over which epsilon decays linearly; zero keeps
	/// `epsilon_end` throughout.
	pub epsilon_decay_steps: u64,
	/// Interaction steps before the first update — the replay warmup
	/// frontier. The driver always collects at least one batch.
	pub warmup_steps: u64,
	/// Updates per interaction step once warming is complete.
	pub updates_per_step: u64,
	/// Seed for action-selection noise and the initial environment reset.
	pub seed: u64,
	/// Total interaction steps bounding the run when the update budget does
	/// not close first.
	pub interaction_budget: u64,
}

impl Default for DqnDriverConfig {
	fn default() -> Self {
		Self {
			epsilon_start: 1.0,
			epsilon_end: 0.05,
			epsilon_decay_steps: 10_000,
			warmup_steps: 1_000,
			updates_per_step: 1,
			seed: 0x0d9e_0000,
			interaction_budget: 100_000,
		}
	}
}

/// Report returned by [`drive_dqn`].
#[derive(Clone, Debug, Default)]
pub struct DqnDriverReport {
	/// Vector interaction steps executed.
	pub interaction_steps: u64,
	/// Updates completed at the end of driving.
	pub updates_completed: u64,
	/// Mean absolute TD error of the final update.
	pub final_mean_abs_td_error: f32,
	/// Wall seconds inside the driver.
	pub training_seconds: f64,
}

/// Drive epsilon-greedy interaction and DQN updates to the update budget.
///
/// The loop interleaves one vectorized environment interaction with
/// `updates_per_step` trainer updates once replay warmup completes. Every
/// interaction is one recorded transaction: selection noise, the step
/// kernel, the replay append copy (capturing the pre-reset successor, so
/// truncation bootstrap reads the correct state), and the completed-lane
/// reset. The environment must hold committed state or never have been
/// submitted — the driver applies the seeded initial reset exactly as the
/// PPO driver does. Driving ends when the trainer completes its update
/// budget or the interaction budget is exhausted.
///
/// # Errors
///
/// Returns environment, selection, replay, or update errors.
#[allow(
	clippy::too_many_arguments,
	reason = "the driver boundary keeps the trainer, model, environment, replay, and shape contracts explicit"
)]
pub fn drive_dqn<E: Environment>(
	runtime: &Runtime,
	trainer: &mut DqnTrainer<'_, '_>,
	online: &dyn Module,
	environment: &mut E,
	replay: &ReplayBuffer,
	config: &DqnDriverConfig,
	observation_elements: usize,
	action_count: u32,
) -> oa::Result<DqnDriverReport> {
	let started = std::time::Instant::now();
	let lanes = environment.environments();
	let mut selection_index = 0_u64;
	let mut interaction_steps = 0_u64;
	let mut report = DqnDriverReport::default();

	// Finalize any constructor-recorded reset before eager setup: allocation
	// uploads and first-dispatch pipeline work cannot submit while the
	// construction transaction holds capture open.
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

	let action = Matrix::new_from_slice_on(runtime, [lanes as usize], &vec![0_i32; lanes as usize])?;
	// Kernel compilation and pipeline creation happen outside every
	// transaction: first-use setup may submit eager work, which open capture
	// forbids.
	let kernel = Kernel::compile(
		runtime,
		"sdk.rl.epsilon_greedy",
		EPSILON_GREEDY_SPIRV,
		2,
		WORKGROUP_SIZE,
	)?;
	let warmup_q = Matrix::new_from_slice_on(
		runtime,
		[lanes as usize, action_count as usize],
		&vec![0.0_f32; lanes as usize * action_count as usize],
	)?;
	runtime.dispatch_kernel(
		&kernel,
		&[
			KernelBinding::Read(&warmup_q),
			KernelBinding::Write(&action),
		],
		&[
			KernelPush::U32(lanes),
			KernelPush::U32(action_count),
			KernelPush::F32(0.0),
			KernelPush::U32(config.seed as u32),
			KernelPush::U32((config.seed >> 32) as u32),
			KernelPush::U32(0),
		],
		[lanes.div_ceil(WORKGROUP_SIZE[0]), 1, 1],
	)?;
	runtime.checkpoint()?.wait()?;
	while !trainer.is_done() && interaction_steps < config.interaction_budget {
		let fraction = if config.epsilon_decay_steps == 0 {
			1.0
		} else {
			(interaction_steps as f32 / config.epsilon_decay_steps as f32).min(1.0)
		};
		let epsilon = config.epsilon_start + (config.epsilon_end - config.epsilon_start) * fraction;

		environment.begin()?;
		let recorded = (|| {
			let observation = environment.observation().clone();
			let flat = matrix::reshape(&observation, [lanes as usize, observation_elements])?;
			let q = online.forward(&flat)?;
			epsilon_greedy_into(
				runtime,
				&q,
				&action,
				lanes,
				action_count,
				epsilon,
				config.seed,
				selection_index,
			)?;
			selection_index = selection_index
				.checked_add(1)
				.ok_or_else(|| oa::Error::resource_exhausted("DQN selection index exhausted"))?;
			let transition = environment.step(&action)?;
			replay.append(&ReplayTransition::new(
				transition.observation().clone(),
				action.clone(),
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
	report.final_mean_abs_td_error = trainer.metrics().mean_abs_td_error;
	report.training_seconds = started.elapsed().as_secs_f64();
	Ok(report)
}
