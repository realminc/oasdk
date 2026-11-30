//! SDK-owned vectorized CartPole-v1 environment.

use oa::compute::{Kernel, KernelBinding, KernelPush};
use oa::ml::environment::{Environment, EnvironmentExecution};
use oa::ml::{EnvironmentSpace, EnvironmentSpec, EnvironmentTransition};
use oa::{DType, Error, Matrix, Result, Runtime};

/// SPIR-V embedded while `oa_sdk` shares the `oa` build's shader staging; the
/// standalone SDK crate will stage `src/slang/ml/rl/cart_pole/` itself.
const RESET_SPIRV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/ml_cart_pole_reset_f32.spv"
));
const RESET_CURSOR_SPIRV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/ml_cart_pole_reset_cursor_f32.spv"
));
const STEP_SPIRV: &[u8] =
	include_bytes!(concat!(env!("OA_SHADER_DIR"), "/ml_cart_pole_step_f32.spv"));

const WORKGROUP_SIZE: [u32; 3] = [256, 1, 1];

/// Versioned dynamics and vector-lane policy for CartPole-v1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CartPoleConfig {
	/// Number of independent GPU environment lanes.
	pub environments: u32,
	/// Time-limit truncation threshold per episode.
	pub max_episode_steps: u32,
	/// Deterministic reset seed.
	pub seed: u64,
	/// Gravitational acceleration.
	pub gravity: f32,
	/// Cart mass.
	pub cart_mass: f32,
	/// Pole mass.
	pub pole_mass: f32,
	/// Half pole length used by the standard equations.
	pub half_pole_length: f32,
	/// Magnitude of the left/right action force.
	pub force_magnitude: f32,
	/// Euler integration interval.
	pub time_step: f32,
	/// Absolute cart-position termination threshold.
	pub position_threshold: f32,
	/// Absolute pole-angle termination threshold in radians.
	pub angle_threshold_radians: f32,
}

impl CartPoleConfig {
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
			self.cart_mass.to_bits(),
			self.pole_mass.to_bits(),
			self.half_pole_length.to_bits(),
			self.force_magnitude.to_bits(),
			self.time_step.to_bits(),
			self.position_threshold.to_bits(),
			self.angle_threshold_radians.to_bits(),
		]
		.into_iter()
		.fold(OFFSET, hash_u32)
	}
}

impl Default for CartPoleConfig {
	fn default() -> Self {
		Self {
			environments: 1,
			max_episode_steps: 500,
			seed: 1,
			gravity: 9.8,
			cart_mass: 1.0,
			pole_mass: 0.1,
			half_pole_length: 0.5,
			force_magnitude: 10.0,
			time_step: 0.02,
			position_threshold: 2.4,
			angle_threshold_radians: 0.209_439_52,
		}
	}
}

/// Device-resident CartPole episode state captured at a quiescent boundary.
///
/// Produced by [`CartPole::capture_state`] and consumed by
/// [`CartPole::restore_state`] for exact training resume. The matrices are
/// deep copies; the snapshot owns no environment lifetime.
#[must_use]
pub struct CartPoleState {
	state: Matrix,
	done: Matrix,
	episode_steps: Matrix,
	episode_index: Matrix,
}

/// Vectorized GPU CartPole workload over the reusable Environment lifecycle.
#[must_use]
pub struct CartPole<'runtime> {
	runtime: &'runtime Runtime,
	execution: EnvironmentExecution,
	config: CartPoleConfig,
	spec: EnvironmentSpec,
	state: Matrix,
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

impl<'runtime> CartPole<'runtime> {
	/// Construct CartPole storage and record its deterministic initial reset.
	///
	/// # Errors
	///
	/// Returns an error for invalid dynamics, allocation, schema, or recording.
	pub fn new(runtime: &'runtime Runtime, config: CartPoleConfig) -> Result<Self> {
		validate_config(config)?;
		let environments = config.environments as usize;
		let state = Matrix::new_from_f32_on(runtime, [environments, 4], &vec![0.0; environments * 4])?;
		let transition_observation =
			Matrix::new_from_f32_on(runtime, [environments, 4], &vec![0.0; environments * 4])?;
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
				[4],
				DType::F32,
				f64::NEG_INFINITY,
				f64::INFINITY,
			)?,
			EnvironmentSpace::discrete("action", 2, DType::I32)?,
			EnvironmentSpace::continuous("reward", [], DType::F32, 0.0, 1.0)?,
			EnvironmentSpace::binary("terminated", [])?,
			EnvironmentSpace::binary("truncated", [])?,
		)?;
		let mut result = Self {
			runtime,
			execution: EnvironmentExecution::new(runtime),
			config,
			spec,
			state,
			transition_observation,
			reward,
			terminated,
			truncated,
			done,
			episode_steps,
			episode_index,
			reset_kernel: Kernel::compile(
				runtime,
				"sdk.rl.cart_pole_reset",
				RESET_SPIRV,
				4,
				WORKGROUP_SIZE,
			)?,
			reset_cursor_kernel: Kernel::compile(
				runtime,
				"sdk.rl.cart_pole_reset_cursor",
				RESET_CURSOR_SPIRV,
				5,
				WORKGROUP_SIZE,
			)?,
			step_kernel: Kernel::compile(
				runtime,
				"sdk.rl.cart_pole_step",
				STEP_SPIRV,
				8,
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
	pub const fn config(&self) -> CartPoleConfig {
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
	/// The capture deep-copies the four device-resident state matrices. Step
	/// output buffers are excluded: they are overwritten by the next recorded
	/// step and carry no meaning between transactions. The environment must be
	/// idle — no open transaction and no pending submission — so the copies
	/// read settled values.
	///
	/// # Errors
	///
	/// Returns an error when device copies fail.
	pub fn capture_state(&self) -> Result<CartPoleState> {
		Ok(CartPoleState {
			state: self.state.copy()?,
			done: self.done.copy()?,
			episode_steps: self.episode_steps.copy()?,
			episode_index: self.episode_index.copy()?,
		})
	}

	/// Restore a previously captured state snapshot.
	///
	/// The environment must be newly constructed or idle: restoration replaces
	/// the state matrix handles, so any program captured before the restore
	/// would keep reading the pre-restore buffers. Fresh exact-resume flows
	/// restore before any collection or capture, keeping every later binding
	/// consistent. The restore re-copies the snapshot so repeated restores of
	/// one snapshot cannot alias.
	///
	/// # Errors
	///
	/// Returns an error when the snapshot geometry or lane count mismatches,
	/// or device copies fail.
	pub fn restore_state(&mut self, snapshot: &CartPoleState) -> Result<()> {
		if snapshot.state.shape() != self.state.shape()
			|| snapshot.done.shape() != self.done.shape()
			|| snapshot.episode_steps.shape() != self.episode_steps.shape()
			|| snapshot.episode_index.shape() != self.episode_index.shape()
		{
			return Err(Error::invalid_argument(
				"CartPole state snapshot geometry does not match the environment",
			));
		}
		self.state = snapshot.state.copy()?;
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
				"CartPole completed reset requires submitted state or an earlier full reset",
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

impl Environment for CartPole<'_> {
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
		&self.state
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
				"CartPole step requires submitted state or an earlier full reset",
			));
		}
		self.runtime.dispatch_kernel(
			&self.step_kernel,
			&[
				KernelBinding::Read(action),
				KernelBinding::ReadWrite(&self.state),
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
				KernelPush::F32(self.config.cart_mass),
				KernelPush::F32(self.config.pole_mass),
				KernelPush::F32(self.config.half_pole_length),
				KernelPush::F32(self.config.force_magnitude),
				KernelPush::F32(self.config.time_step),
				KernelPush::F32(self.config.position_threshold),
				KernelPush::F32(self.config.angle_threshold_radians),
			],
			[self.config.environments.div_ceil(WORKGROUP_SIZE[0]), 1, 1],
		)?;
		Ok(EnvironmentTransition::new(
			self.transition_observation.clone(),
			self.state.clone(),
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

fn validate_config(config: CartPoleConfig) -> Result<()> {
	let finite = [
		config.gravity,
		config.cart_mass,
		config.pole_mass,
		config.half_pole_length,
		config.force_magnitude,
		config.time_step,
		config.position_threshold,
		config.angle_threshold_radians,
	]
	.into_iter()
	.all(f32::is_finite);
	if !finite
		|| config.environments == 0
		|| config.max_episode_steps == 0
		|| config.environments > u32::MAX / 4
		|| config.cart_mass <= 0.0
		|| config.pole_mass <= 0.0
		|| config.half_pole_length <= 0.0
		|| config.force_magnitude <= 0.0
		|| config.time_step <= 0.0
		|| config.position_threshold <= 0.0
		|| config.angle_threshold_radians <= 0.0
	{
		return Err(Error::invalid_argument(
			"CartPole received an invalid environment configuration",
		));
	}
	Ok(())
}

impl oa::ml::environment::CompiledEnvironment for CartPole<'_> {
	fn replay_initialized(&self) -> bool {
		self.has_committed_state
	}

	fn replay_slots(&self) -> Vec<&Matrix> {
		vec![
			&self.state,
			&self.done,
			&self.episode_steps,
			&self.episode_index,
		]
	}

	fn replay_identity(&self) -> Vec<u64> {
		// The collection seed is deliberately absent: it arrives through
		// cursor words 3,4 so one captured plan serves every collection seed.
		vec![
			self.state.value_id(),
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
		// CartPole dynamics are deterministic; the captured step program
		// replays unchanged while the episode_index buffer differentiates
		// completed-lane resets on device.
		self.record_step(action)
	}

	fn replay_observation(&mut self, _observation: Matrix) {
		// `state` is fixed storage bound into the captured plans; the
		// submitted reset established committed device state.
		self.has_committed_state = true;
		self.has_pending_full_reset = false;
	}
}
