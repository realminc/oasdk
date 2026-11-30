//! SDK-owned vectorized Pendulum-v1 continuous-control environment.
//!
//! Internal state per lane is `[theta, theta_dot]`; the public observation
//! surface is `[cos(theta), sin(theta), theta_dot]` written by every kernel,
//! matching the Gymnasium-v1 continuous-control contract. Actions are
//! continuous torques clamped on device to [-max_torque, max_torque].
//! Pendulum never terminates by dynamics; episodes truncate at the time
//! limit. This is the continuous-action qualification workload for SAC.

use oa::compute::{Kernel, KernelBinding, KernelPush};
use oa::ml::environment::{Environment, EnvironmentExecution};
use oa::ml::{EnvironmentSpace, EnvironmentSpec, EnvironmentTransition};
use oa::{DType, Error, Matrix, Result, Runtime};

const RESET_SPIRV: &[u8] =
	include_bytes!(concat!(env!("OA_SHADER_DIR"), "/ml_pendulum_reset_f32.spv"));
const RESET_CURSOR_SPIRV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/ml_pendulum_reset_cursor_f32.spv"
));
const STEP_SPIRV: &[u8] =
	include_bytes!(concat!(env!("OA_SHADER_DIR"), "/ml_pendulum_step_f32.spv"));

const WORKGROUP_SIZE: [u32; 3] = [256, 1, 1];

/// Versioned dynamics and vector-lane policy for Pendulum-v1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PendulumConfig {
	/// Number of independent GPU environment lanes.
	pub environments: u32,
	/// Time-limit truncation threshold per episode.
	pub max_episode_steps: u32,
	/// Deterministic reset seed.
	pub seed: u64,
	/// Gravitational acceleration.
	pub gravity: f32,
	/// Pendulum mass.
	pub mass: f32,
	/// Pendulum length.
	pub length: f32,
	/// Euler integration interval.
	pub time_step: f32,
	/// Angular-velocity clamp magnitude.
	pub max_speed: f32,
	/// Applied-torque clamp magnitude.
	pub max_torque: f32,
}

impl PendulumConfig {
	/// Version of the complete step-dynamics identity.
	pub const DYNAMICS_VERSION: u32 = 1;

	/// Return a stable identity over every behavior-changing dynamics field.
	pub fn dynamics_identity(self) -> u64 {
		const OFFSET: u64 = 14_695_981_039_346_656_037;
		const PRIME: u64 = 1_099_511_628_211;
		fn hash_u32(mut hash: u64, value: u32) -> u64 {
			for byte in value.to_le_bytes() {
				hash ^= u64::from(byte);
				hash = hash.wrapping_mul(PRIME);
			}
			hash
		}
		[
			Self::DYNAMICS_VERSION,
			self.max_episode_steps,
			self.gravity.to_bits(),
			self.mass.to_bits(),
			self.length.to_bits(),
			self.time_step.to_bits(),
			self.max_speed.to_bits(),
			self.max_torque.to_bits(),
		]
		.into_iter()
		.fold(OFFSET, hash_u32)
	}
}

impl Default for PendulumConfig {
	fn default() -> Self {
		Self {
			environments: 1,
			max_episode_steps: 200,
			seed: 1,
			gravity: 10.0,
			mass: 1.0,
			length: 1.0,
			time_step: 0.05,
			max_speed: 8.0,
			max_torque: 2.0,
		}
	}
}

/// Device-resident Pendulum episode state captured at a quiescent boundary.
#[must_use]
pub struct PendulumState {
	state: Matrix,
	observation: Matrix,
	done: Matrix,
	episode_steps: Matrix,
	episode_index: Matrix,
}

/// Vectorized GPU Pendulum workload over the reusable Environment lifecycle.
#[must_use]
pub struct Pendulum<'runtime> {
	runtime: &'runtime Runtime,
	execution: EnvironmentExecution,
	config: PendulumConfig,
	spec: EnvironmentSpec,
	state: Matrix,
	observation: Matrix,
	transition_observation: Matrix,
	reward: Matrix,
	terminated: Matrix,
	truncated: Matrix,
	done: Matrix,
	episode_steps: Matrix,
	episode_index: Matrix,
	reset_kernel: Kernel,
	reset_cursor_kernel: Kernel,
	step_kernel: Kernel,
	pending_seed: Option<u64>,
	has_committed_state: bool,
	has_pending_full_reset: bool,
}

impl<'runtime> Pendulum<'runtime> {
	/// Construct Pendulum storage and record its deterministic initial reset.
	///
	/// # Errors
	///
	/// Returns an error for invalid dynamics, allocation, schema, or recording.
	pub fn new(runtime: &'runtime Runtime, config: PendulumConfig) -> Result<Self> {
		validate_config(config)?;
		let environments = config.environments as usize;
		let state = Matrix::new_from_f32_on(runtime, [environments, 2], &vec![0.0; environments * 2])?;
		let observation =
			Matrix::new_from_f32_on(runtime, [environments, 3], &vec![0.0; environments * 3])?;
		let transition_observation =
			Matrix::new_from_f32_on(runtime, [environments, 3], &vec![0.0; environments * 3])?;
		let reward = Matrix::new_from_f32_on(runtime, [environments], &vec![0.0; environments])?;
		let terminated = Matrix::new_from_slice_on(runtime, [environments], &vec![0_u8; environments])?;
		let truncated = Matrix::new_from_slice_on(runtime, [environments], &vec![0_u8; environments])?;
		let done = Matrix::new_from_slice_on(runtime, [environments], &vec![0_u8; environments])?;
		let episode_steps =
			Matrix::new_from_slice_on(runtime, [environments], &vec![0_u32; environments])?;
		let episode_index =
			Matrix::new_from_slice_on(runtime, [environments], &vec![0_u32; environments])?;
		let spec = EnvironmentSpec::new(
			EnvironmentSpace::continuous(
				"observation",
				[3],
				DType::F32,
				f64::NEG_INFINITY,
				f64::INFINITY,
			)?,
			EnvironmentSpace::continuous(
				"action",
				[1],
				DType::F32,
				-f64::from(config.max_torque),
				f64::from(config.max_torque),
			)?,
			EnvironmentSpace::continuous("reward", [], DType::F32, -16.28, 0.0)?,
			EnvironmentSpace::binary("terminated", [])?,
			EnvironmentSpace::binary("truncated", [])?,
		)?;
		let mut result = Self {
			runtime,
			execution: EnvironmentExecution::new(runtime),
			config,
			spec,
			state,
			observation,
			transition_observation,
			reward,
			terminated,
			truncated,
			done,
			episode_steps,
			episode_index,
			reset_kernel: Kernel::compile(
				runtime,
				"sdk.rl.pendulum_reset",
				RESET_SPIRV,
				5,
				WORKGROUP_SIZE,
			)?,
			reset_cursor_kernel: Kernel::compile(
				runtime,
				"sdk.rl.pendulum_reset_cursor",
				RESET_CURSOR_SPIRV,
				6,
				WORKGROUP_SIZE,
			)?,
			step_kernel: Kernel::compile(
				runtime,
				"sdk.rl.pendulum_step",
				STEP_SPIRV,
				9,
				WORKGROUP_SIZE,
			)?,
			pending_seed: None,
			has_committed_state: false,
			has_pending_full_reset: false,
		};
		Environment::reset(&mut result, config.seed)?;
		Ok(result)
	}

	/// Return the complete dynamics configuration.
	pub const fn config(&self) -> PendulumConfig {
		self.config
	}

	/// Return the done mask used by completed-lane reset.
	pub const fn done(&self) -> &Matrix {
		&self.done
	}

	/// Return per-lane steps in the current episode.
	pub const fn episode_steps(&self) -> &Matrix {
		&self.episode_steps
	}

	/// Return per-lane deterministic episode indices.
	pub const fn episode_index(&self) -> &Matrix {
		&self.episode_index
	}

	/// Snapshot every piece of episode state that carries across a quiescent
	/// collection/update boundary.
	///
	/// # Errors
	///
	/// Returns an error when device copies fail.
	pub fn capture_state(&self) -> Result<PendulumState> {
		Ok(PendulumState {
			state: self.state.copy()?,
			observation: self.observation.copy()?,
			done: self.done.copy()?,
			episode_steps: self.episode_steps.copy()?,
			episode_index: self.episode_index.copy()?,
		})
	}

	/// Restore a previously captured state snapshot.
	///
	/// # Errors
	///
	/// Returns an error when the snapshot geometry or lane count mismatches,
	/// or device copies fail.
	pub fn restore_state(&mut self, snapshot: &PendulumState) -> Result<()> {
		if snapshot.state.shape() != self.state.shape()
			|| snapshot.observation.shape() != self.observation.shape()
			|| snapshot.done.shape() != self.done.shape()
			|| snapshot.episode_steps.shape() != self.episode_steps.shape()
			|| snapshot.episode_index.shape() != self.episode_index.shape()
		{
			return Err(Error::invalid_argument(
				"Pendulum state snapshot geometry does not match the environment",
			));
		}
		self.state = snapshot.state.copy()?;
		self.observation = snapshot.observation.copy()?;
		self.done = snapshot.done.copy()?;
		self.episode_steps = snapshot.episode_steps.copy()?;
		self.episode_index = snapshot.episode_index.copy()?;
		self.pending_seed = None;
		self.has_committed_state = true;
		self.has_pending_full_reset = false;
		Ok(())
	}

	fn effective_seed(&self) -> u64 {
		self.pending_seed.unwrap_or(self.config.seed)
	}

	fn record_reset_impl(&mut self, only_done: bool, cursor: Option<&Matrix>) -> Result<()> {
		if only_done && !self.has_committed_state && !self.has_pending_full_reset {
			return Err(Error::failed_precondition(
				"Pendulum completed reset requires submitted state or an earlier full reset",
			));
		}
		if !only_done {
			self.has_pending_full_reset = true;
		}
		if let Some(cursor) = cursor {
			return self.runtime.dispatch_kernel(
				&self.reset_cursor_kernel,
				&[
					KernelBinding::ReadWrite(&self.done),
					KernelBinding::Write(&self.state),
					KernelBinding::Write(&self.observation),
					KernelBinding::Write(&self.episode_steps),
					KernelBinding::ReadWrite(&self.episode_index),
					KernelBinding::Read(cursor),
				],
				&[
					KernelPush::U32(self.config.environments),
					KernelPush::U32(u32::from(only_done)),
				],
				[self.config.environments.div_ceil(WORKGROUP_SIZE[0]), 1, 1],
			);
		}
		let seed = self.effective_seed();
		self.runtime.dispatch_kernel(
			&self.reset_kernel,
			&[
				KernelBinding::ReadWrite(&self.done),
				KernelBinding::Write(&self.state),
				KernelBinding::Write(&self.observation),
				KernelBinding::Write(&self.episode_steps),
				KernelBinding::ReadWrite(&self.episode_index),
			],
			&[
				KernelPush::U32(self.config.environments),
				KernelPush::U32(seed as u32),
				KernelPush::U32((seed >> 32) as u32),
				KernelPush::U32(u32::from(only_done)),
			],
			[self.config.environments.div_ceil(WORKGROUP_SIZE[0]), 1, 1],
		)
	}
}

impl Environment for Pendulum<'_> {
	fn runtime(&self) -> &Runtime {
		self.runtime
	}

	fn spec(&self) -> &EnvironmentSpec {
		&self.spec
	}

	fn environments(&self) -> u32 {
		self.config.environments
	}

	fn observation(&self) -> &Matrix {
		&self.observation
	}

	fn execution(&self) -> &EnvironmentExecution {
		&self.execution
	}

	fn execution_mut(&mut self) -> &mut EnvironmentExecution {
		&mut self.execution
	}

	fn holds_committed_state(&self) -> bool {
		self.has_committed_state
	}

	fn record_reset(&mut self, seed: u64) -> Result<()> {
		self.pending_seed = Some(seed);
		self.record_reset_impl(false, None)
	}

	fn record_step(&mut self, action: &Matrix) -> Result<EnvironmentTransition> {
		if !self.has_committed_state && !self.has_pending_full_reset {
			return Err(Error::failed_precondition(
				"Pendulum step requires submitted state or an earlier full reset",
			));
		}
		self.runtime.dispatch_kernel(
			&self.step_kernel,
			&[
				KernelBinding::Read(action),
				KernelBinding::ReadWrite(&self.state),
				KernelBinding::ReadWrite(&self.observation),
				KernelBinding::Write(&self.transition_observation),
				KernelBinding::Write(&self.reward),
				KernelBinding::Write(&self.terminated),
				KernelBinding::Write(&self.truncated),
				KernelBinding::ReadWrite(&self.done),
				KernelBinding::ReadWrite(&self.episode_steps),
			],
			&[
				KernelPush::U32(self.config.environments),
				KernelPush::U32(self.config.max_episode_steps),
				KernelPush::F32(self.config.gravity),
				KernelPush::F32(self.config.mass),
				KernelPush::F32(self.config.length),
				KernelPush::F32(self.config.time_step),
				KernelPush::F32(self.config.max_speed),
				KernelPush::F32(self.config.max_torque),
			],
			[self.config.environments.div_ceil(WORKGROUP_SIZE[0]), 1, 1],
		)?;
		Ok(EnvironmentTransition::new(
			self.transition_observation.clone(),
			self.observation.clone(),
			self.reward.clone(),
			self.terminated.clone(),
			self.truncated.clone(),
		))
	}

	fn record_reset_completed(&mut self) -> Result<()> {
		self.record_reset_impl(true, None)
	}

	fn commit_recorded_state(&mut self) {
		if let Some(seed) = self.pending_seed.take() {
			self.config.seed = seed;
		}
		if self.has_pending_full_reset {
			self.has_committed_state = true;
		}
		self.has_pending_full_reset = false;
	}

	fn rollback_recorded_state(&mut self) {
		self.pending_seed = None;
		self.has_pending_full_reset = false;
	}
}

fn validate_config(config: PendulumConfig) -> Result<()> {
	let finite = [
		config.gravity,
		config.mass,
		config.length,
		config.time_step,
		config.max_speed,
		config.max_torque,
	]
	.into_iter()
	.all(f32::is_finite);
	if !finite
		|| config.environments == 0
		|| config.max_episode_steps == 0
		|| config.environments > u32::MAX / 4
		|| config.mass <= 0.0
		|| config.length <= 0.0
		|| config.time_step <= 0.0
		|| config.max_speed <= 0.0
		|| config.max_torque <= 0.0
	{
		return Err(Error::invalid_argument(
			"Pendulum received an invalid environment configuration",
		));
	}
	Ok(())
}

impl oa::ml::environment::CompiledEnvironment for Pendulum<'_> {
	fn replay_initialized(&self) -> bool {
		self.has_committed_state
	}

	fn replay_slots(&self) -> Vec<&Matrix> {
		vec![
			&self.state,
			&self.observation,
			&self.done,
			&self.episode_steps,
			&self.episode_index,
		]
	}

	fn replay_identity(&self) -> Vec<u64> {
		vec![
			self.state.value_id(),
			self.observation.value_id(),
			self.transition_observation.value_id(),
			self.reward.value_id(),
			self.terminated.value_id(),
			self.truncated.value_id(),
			self.done.value_id(),
			self.episode_steps.value_id(),
			self.episode_index.value_id(),
			self.config.dynamics_identity(),
			u64::from(self.config.environments),
			u64::from(self.config.max_episode_steps),
		]
	}

	fn record_reset_replay(&mut self, only_done: bool, cursor: &Matrix) -> Result<()> {
		self.record_reset_impl(only_done, Some(cursor))
	}

	fn record_step_replay(
		&mut self,
		action: &Matrix,
		_cursor: &Matrix,
	) -> Result<EnvironmentTransition> {
		self.record_step(action)
	}

	fn replay_observation(&mut self, _observation: Matrix) {
		self.has_committed_state = true;
		self.has_pending_full_reset = false;
	}
}
