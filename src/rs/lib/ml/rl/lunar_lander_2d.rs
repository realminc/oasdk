//! SDK-owned vectorized 2D Lunar Lander environment (Gymnasium `LunarLander-v3` contract).
//!
//! Runs 2D rigid-body lunar descent physics, articulated two-leg terrain contact,
//! deterministic 11-chunk lunar mountain terrain with a centered flat helipad,
//! and Gymnasium's potential-based shaping + fuel + terminal (`+100` / `-100`)
//! reward structure entirely on the Vulkan compute device.

use oa::compute::{Kernel, KernelBinding, KernelPush};
use oa::ml::environment::{Environment, EnvironmentExecution};
use oa::ml::{EnvironmentSpace, EnvironmentSpec, EnvironmentTransition};
use oa::{DType, Error, Matrix, Result, Runtime};

const RESET_SPIRV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/ml_lunar_lander_2d_reset_f32.spv"
));
const RESET_CURSOR_SPIRV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/ml_lunar_lander_2d_reset_cursor_f32.spv"
));
const STEP_SPIRV: &[u8] = include_bytes!(concat!(
	env!("OA_SHADER_DIR"),
	"/ml_lunar_lander_2d_step_f32.spv"
));

const WORKGROUP_SIZE: [u32; 3] = [256, 1, 1];

/// Number of float observations emitted per lane (`[x, y, vx, vy, angle, omega, left_leg, right_leg]`).
pub const LUNAR_LANDER_2D_OBSERVATION_SIZE: usize = 8;
/// Number of discrete actions (`0=Nothing, 1=LeftEngine, 2=MainEngine, 3=RightEngine`).
pub const LUNAR_LANDER_2D_ACTION_COUNT: usize = 4;
/// Number of terrain vertices spanning `x in [-10.0, 10.0]` (matching Gymnasium `CHUNKS = 11`).
pub const LUNAR_LANDER_2D_TERRAIN_CHUNKS: usize = 11;

const PHYSICS_WIDTH: usize = 12;

/// Outcome status of a 2D Lunar Lander episode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LunarLander2dOutcome {
	/// Episode is still running.
	#[default]
	Flying = 0,
	/// Both landing legs settled gently on the lunar surface.
	Landed = 1,
	/// Hull touched terrain or legs impacted above safe speed/angle limits.
	Crashed = 2,
	/// Lander drifted outside horizontal or upper viewport bounds.
	OutOfBounds = 3,
	/// Episode hit `max_episode_steps`.
	Timeout = 4,
}

impl LunarLander2dOutcome {
	/// Decode the float-encoded outcome word stored in the GPU physics buffer.
	pub fn from_code(code: f32) -> Self {
		match code.round() as i32 {
			1 => Self::Landed,
			2 => Self::Crashed,
			3 => Self::OutOfBounds,
			4 => Self::Timeout,
			_ => Self::Flying,
		}
	}

	/// Human-readable short status label for telemetry panels and logs.
	pub const fn label(self) -> &'static str {
		match self {
			Self::Flying => "flying",
			Self::Landed => "landed",
			Self::Crashed => "crashed",
			Self::OutOfBounds => "out of bounds",
			Self::Timeout => "timeout",
		}
	}
}

/// Human-readable label for a discrete 2D Lunar Lander action (`0..=3`).
pub const fn lunar_lander_2d_action_label(action: i32) -> &'static str {
	match action {
		0 => "Nothing",
		1 => "Left eng",
		2 => "Main eng",
		3 => "Right eng",
		_ => "Invalid",
	}
}

/// Versioned dynamics and vector-lane policy for 2D Lunar Lander.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LunarLander2dConfig {
	/// Number of independent GPU environment lanes.
	pub environments: u32,
	/// Time-limit truncation threshold per episode (default 600 steps = 12 s at 50 Hz).
	pub max_episode_steps: u32,
	/// Deterministic reset and terrain seed.
	pub seed: u64,
	/// Gravitational acceleration in m/s² (negative downward, default `-10.0`).
	pub gravity: f32,
	/// Main engine upward acceleration along local `+Y` in m/s² (default `22.0`).
	pub main_engine_accel: f32,
	/// Side orientation engine lateral acceleration in m/s² (default `2.6`).
	pub side_engine_accel: f32,
	/// Side orientation engine angular acceleration in rad/s² (default `4.2`).
	pub side_torque_accel: f32,
	/// Integration time step in seconds (default `0.02` = 50 Hz).
	pub time_step: f32,
	/// Half-width of the flat helipad centered at `x = 0` in meters (default `2.0`).
	pub helipad_half_width: f32,
	/// Initial random displacement/velocity scale (`1.0` = standard).
	pub initial_random: f32,
	/// Optional wind power (`0.0` disables wind, matching Gymnasium default).
	pub wind_power: f32,
}

impl LunarLander2dConfig {
	/// Version of the complete 2D step-dynamics identity.
	pub const DYNAMICS_VERSION: u32 = 2;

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
			self.main_engine_accel.to_bits(),
			self.side_engine_accel.to_bits(),
			self.side_torque_accel.to_bits(),
			self.time_step.to_bits(),
			self.helipad_half_width.to_bits(),
			self.initial_random.to_bits(),
			self.wind_power.to_bits(),
		]
		.into_iter()
		.fold(OFFSET, hash_u32)
	}
}

impl Default for LunarLander2dConfig {
	fn default() -> Self {
		Self {
			environments: 1,
			max_episode_steps: 600,
			seed: 1,
			gravity: -10.0,
			main_engine_accel: 22.0,
			side_engine_accel: 2.6,
			side_torque_accel: 4.2,
			time_step: 0.02,
			helipad_half_width: 2.0,
			initial_random: 1.0,
			wind_power: 0.0,
		}
	}
}

/// Device-resident 2D Lunar Lander episode state captured at a quiescent boundary.
#[must_use]
pub struct LunarLander2dState {
	observation: Matrix,
	physics: Matrix,
	done: Matrix,
	episode_steps: Matrix,
	episode_index: Matrix,
	lane_seed: Matrix,
}

/// Vectorized GPU 2D Lunar Lander environment over the reusable `Environment` lifecycle.
#[must_use]
pub struct LunarLander2d<'runtime> {
	runtime: &'runtime Runtime,
	execution: EnvironmentExecution,
	config: LunarLander2dConfig,
	spec: EnvironmentSpec,
	observation: Matrix,
	transition_observation: Matrix,
	physics: Matrix,
	reward: Matrix,
	terminated: Matrix,
	truncated: Matrix,
	done: Matrix,
	episode_steps: Matrix,
	episode_index: Matrix,
	lane_seed: Matrix,
	reset_kernel: Kernel,
	reset_cursor_kernel: Kernel,
	step_kernel: Kernel,
	pending_seed: Option<u64>,
	has_committed_state: bool,
	has_pending_full_reset: bool,
}

impl<'runtime> LunarLander2d<'runtime> {
	/// Construct 2D Lunar Lander storage and record its deterministic initial reset.
	///
	/// # Errors
	///
	/// Returns an error for invalid dynamics, allocation, schema, or recording.
	pub fn new(runtime: &'runtime Runtime, config: LunarLander2dConfig) -> Result<Self> {
		validate_config(config)?;
		let envs = config.environments as usize;
		let observation = Matrix::new_from_f32_on(
			runtime,
			[envs, LUNAR_LANDER_2D_OBSERVATION_SIZE],
			&vec![0.0; envs * LUNAR_LANDER_2D_OBSERVATION_SIZE],
		)?;
		let transition_observation = Matrix::new_from_f32_on(
			runtime,
			[envs, LUNAR_LANDER_2D_OBSERVATION_SIZE],
			&vec![0.0; envs * LUNAR_LANDER_2D_OBSERVATION_SIZE],
		)?;
		let physics = Matrix::new_from_f32_on(
			runtime,
			[envs, PHYSICS_WIDTH],
			&vec![0.0; envs * PHYSICS_WIDTH],
		)?;
		let reward = Matrix::new_from_f32_on(runtime, [envs], &vec![0.0; envs])?;
		let terminated = Matrix::new_from_slice_on(runtime, [envs], &vec![0_u8; envs])?;
		let truncated = Matrix::new_from_slice_on(runtime, [envs], &vec![0_u8; envs])?;
		let done = Matrix::new_from_slice_on(runtime, [envs], &vec![0_u8; envs])?;
		let episode_steps = Matrix::new_from_slice_on(runtime, [envs], &vec![0_u32; envs])?;
		let episode_index = Matrix::new_from_slice_on(runtime, [envs], &vec![0_u32; envs])?;
		let lane_seed = Matrix::new_from_slice_on(runtime, [envs, 2], &vec![0_u32; envs * 2])?;

		let spec = EnvironmentSpec::new(
			EnvironmentSpace::continuous(
				"observation",
				[LUNAR_LANDER_2D_OBSERVATION_SIZE],
				DType::F32,
				-10.0,
				10.0,
			)?,
			EnvironmentSpace::discrete("action", LUNAR_LANDER_2D_ACTION_COUNT, DType::I32)?,
			EnvironmentSpace::continuous("reward", [], DType::F32, -512.0, 512.0)?,
			EnvironmentSpace::binary("terminated", [])?,
			EnvironmentSpace::binary("truncated", [])?,
		)?;

		let mut result = Self {
			runtime,
			execution: EnvironmentExecution::new(runtime),
			config,
			spec,
			observation,
			transition_observation,
			physics,
			reward,
			terminated,
			truncated,
			done,
			episode_steps,
			episode_index,
			lane_seed,
			reset_kernel: Kernel::compile(
				runtime,
				"sdk.rl.lunar_lander_2d_reset",
				RESET_SPIRV,
				6,
				WORKGROUP_SIZE,
			)?,
			reset_cursor_kernel: Kernel::compile(
				runtime,
				"sdk.rl.lunar_lander_2d_reset_cursor",
				RESET_CURSOR_SPIRV,
				7,
				WORKGROUP_SIZE,
			)?,
			step_kernel: Kernel::compile(
				runtime,
				"sdk.rl.lunar_lander_2d_step",
				STEP_SPIRV,
				11,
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
	pub const fn config(&self) -> LunarLander2dConfig {
		self.config
	}

	/// Return the internal per-lane physics state buffer (`[environments, 12]` F32).
	pub const fn physics(&self) -> &Matrix {
		&self.physics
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

	/// Return per-lane `(seed_lo, seed_hi)` words matching the GPU terrain generator.
	pub const fn lane_seed(&self) -> &Matrix {
		&self.lane_seed
	}

	/// Capture a deep-copied state snapshot at a quiescent boundary.
	pub fn capture_state(&self) -> Result<LunarLander2dState> {
		Ok(LunarLander2dState {
			observation: self.observation.copy()?,
			physics: self.physics.copy()?,
			done: self.done.copy()?,
			episode_steps: self.episode_steps.copy()?,
			episode_index: self.episode_index.copy()?,
			lane_seed: self.lane_seed.copy()?,
		})
	}

	/// Restore a previously captured state snapshot.
	pub fn restore_state(&mut self, snapshot: &LunarLander2dState) -> Result<()> {
		if snapshot.observation.shape() != self.observation.shape()
			|| snapshot.physics.shape() != self.physics.shape()
			|| snapshot.done.shape() != self.done.shape()
			|| snapshot.episode_steps.shape() != self.episode_steps.shape()
			|| snapshot.episode_index.shape() != self.episode_index.shape()
			|| snapshot.lane_seed.shape() != self.lane_seed.shape()
		{
			return Err(Error::invalid_argument(
				"LunarLander2d state snapshot geometry does not match the environment",
			));
		}
		self.observation = snapshot.observation.copy()?;
		self.physics = snapshot.physics.copy()?;
		self.done = snapshot.done.copy()?;
		self.episode_steps = snapshot.episode_steps.copy()?;
		self.episode_index = snapshot.episode_index.copy()?;
		self.lane_seed = snapshot.lane_seed.copy()?;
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
				"LunarLander2d completed reset requires submitted state or an earlier full reset",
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
					KernelBinding::Write(&self.observation),
					KernelBinding::Write(&self.physics),
					KernelBinding::Write(&self.episode_steps),
					KernelBinding::ReadWrite(&self.episode_index),
					KernelBinding::Write(&self.lane_seed),
					KernelBinding::Read(cursor),
				],
				&[
					KernelPush::U32(self.config.environments),
					KernelPush::U32(u32::from(only_done)),
					KernelPush::F32(self.config.initial_random),
				],
				[self.config.environments.div_ceil(WORKGROUP_SIZE[0]), 1, 1],
			);
		}
		let seed = self.effective_seed();
		self.runtime.dispatch_kernel(
			&self.reset_kernel,
			&[
				KernelBinding::ReadWrite(&self.done),
				KernelBinding::Write(&self.observation),
				KernelBinding::Write(&self.physics),
				KernelBinding::Write(&self.episode_steps),
				KernelBinding::ReadWrite(&self.episode_index),
				KernelBinding::Write(&self.lane_seed),
			],
			&[
				KernelPush::U32(self.config.environments),
				KernelPush::U32(seed as u32),
				KernelPush::U32((seed >> 32) as u32),
				KernelPush::U32(u32::from(only_done)),
				KernelPush::F32(self.config.initial_random),
			],
			[self.config.environments.div_ceil(WORKGROUP_SIZE[0]), 1, 1],
		)
	}
}

impl Environment for LunarLander2d<'_> {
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
				"LunarLander2d step requires submitted state or an earlier full reset",
			));
		}
		self.runtime.dispatch_kernel(
			&self.step_kernel,
			&[
				KernelBinding::Read(action),
				KernelBinding::ReadWrite(&self.observation),
				KernelBinding::Write(&self.transition_observation),
				KernelBinding::ReadWrite(&self.physics),
				KernelBinding::Write(&self.reward),
				KernelBinding::Write(&self.terminated),
				KernelBinding::Write(&self.truncated),
				KernelBinding::ReadWrite(&self.done),
				KernelBinding::ReadWrite(&self.episode_steps),
				KernelBinding::Read(&self.episode_index),
				KernelBinding::Read(&self.lane_seed),
			],
			&[
				KernelPush::U32(self.config.environments),
				KernelPush::U32(self.config.max_episode_steps),
				KernelPush::F32(self.config.gravity),
				KernelPush::F32(self.config.main_engine_accel),
				KernelPush::F32(self.config.side_engine_accel),
				KernelPush::F32(self.config.side_torque_accel),
				KernelPush::F32(self.config.time_step),
				KernelPush::F32(self.config.helipad_half_width),
				KernelPush::F32(self.config.wind_power),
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

impl oa::ml::environment::CompiledEnvironment for LunarLander2d<'_> {
	fn replay_initialized(&self) -> bool {
		self.has_committed_state
	}

	fn replay_slots(&self) -> Vec<&Matrix> {
		vec![
			&self.observation,
			&self.physics,
			&self.done,
			&self.episode_steps,
			&self.episode_index,
			&self.lane_seed,
		]
	}

	fn replay_identity(&self) -> Vec<u64> {
		vec![
			self.observation.value_id(),
			self.transition_observation.value_id(),
			self.physics.value_id(),
			self.reward.value_id(),
			self.terminated.value_id(),
			self.truncated.value_id(),
			self.done.value_id(),
			self.episode_steps.value_id(),
			self.episode_index.value_id(),
			self.lane_seed.value_id(),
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

fn validate_config(config: LunarLander2dConfig) -> Result<()> {
	let finite = [
		config.gravity,
		config.main_engine_accel,
		config.side_engine_accel,
		config.side_torque_accel,
		config.time_step,
		config.helipad_half_width,
		config.initial_random,
		config.wind_power,
	]
	.into_iter()
	.all(f32::is_finite);
	if !finite
		|| config.environments == 0
		|| config.max_episode_steps == 0
		|| config.environments > u32::MAX / (PHYSICS_WIDTH as u32)
		|| config.gravity >= 0.0
		|| config.main_engine_accel <= 0.0
		|| config.side_engine_accel <= 0.0
		|| config.side_torque_accel <= 0.0
		|| config.time_step <= 0.0
		|| config.helipad_half_width <= 0.0
		|| config.initial_random < 0.0
		|| config.wind_power < 0.0
	{
		return Err(Error::invalid_argument(
			"LunarLander2d received an invalid environment configuration",
		));
	}
	Ok(())
}

// ── Exact CPU mirror of the GPU terrain height generator ──────────────────────

fn mix32(mut value: u32) -> u32 {
	value ^= value >> 16;
	value = value.wrapping_mul(0x7feb_352d);
	value ^= value >> 15;
	value = value.wrapping_mul(0x846c_a68b);
	value ^= value >> 16;
	value
}

fn rand_unit(seed_lo: u32, seed_hi: u32, environment: u32, episode: u32, tag: u32) -> f32 {
	let mut value = mix32(seed_lo ^ mix32(seed_hi.wrapping_add(0x9e37_79b9)));
	value = mix32(value ^ mix32(environment.wrapping_add(0x85eb_ca6b)));
	value = mix32(value ^ mix32(episode.wrapping_add(0xc2b2_ae35)));
	value = mix32(value ^ mix32(tag.wrapping_add(0x27d4_eb2f)));
	((value >> 8) as f32) * (1.0 / 16_777_216.0)
}

fn raw_chunk_height(idx: u32, seed_lo: u32, seed_hi: u32, environment: u32, episode: u32) -> f32 {
	if (4..=6).contains(&idx) {
		return 0.0;
	}
	let r = rand_unit(seed_lo, seed_hi, environment, episode, 100 + idx);
	if idx == 3 || idx == 7 {
		0.35 + r * 1.45
	} else {
		0.85 + r * 2.95
	}
}

/// Return the 11 deterministic terrain heights spanning `x in [-10.0, 10.0]`
/// for `(seed, environment, episode)`, bit-identical to the GPU step shader.
pub fn lunar_lander_2d_terrain_heights(
	seed: u64,
	environment: u32,
	episode: u32,
) -> [f32; LUNAR_LANDER_2D_TERRAIN_CHUNKS] {
	let seed_lo = seed as u32;
	let seed_hi = (seed >> 32) as u32;
	let mut heights = [0.0_f32; LUNAR_LANDER_2D_TERRAIN_CHUNKS];
	for (i, slot) in heights.iter_mut().enumerate() {
		let idx = i as u32;
		if (4..=6).contains(&idx) {
			*slot = 0.0;
		} else {
			let prev = idx.saturating_sub(1);
			let next = (idx + 1).min(10);
			let h0 = raw_chunk_height(prev, seed_lo, seed_hi, environment, episode);
			let h1 = raw_chunk_height(idx, seed_lo, seed_hi, environment, episode);
			let h2 = raw_chunk_height(next, seed_lo, seed_hi, environment, episode);
			*slot = (h0 + h1 + h2) / 3.0;
		}
	}
	heights
}

/// Evaluate the linearly interpolated lunar terrain height at world `x in [-10, 10]`.
pub fn lunar_lander_2d_terrain_height_at(
	heights: &[f32; LUNAR_LANDER_2D_TERRAIN_CHUNKS],
	x: f32,
) -> f32 {
	let clamped = x.clamp(-10.0, 10.0);
	let pos = (clamped + 10.0) * 0.5;
	let i0 = (pos.floor() as usize).min(LUNAR_LANDER_2D_TERRAIN_CHUNKS - 2);
	let frac = (pos - i0 as f32).clamp(0.0, 1.0);
	heights[i0] + (heights[i0 + 1] - heights[i0]) * frac
}

/// Deterministic PD heuristic controller matching Gymnasium `LunarLander-v3`'s
/// built-in `heuristic(env, s)` for instant safe-landing demonstrations and evaluation.
pub fn scripted_landing_2d_action(obs: &[f32; LUNAR_LANDER_2D_OBSERVATION_SIZE]) -> i32 {
	let x = obs[0];
	let y = obs[1];
	let vx = obs[2];
	let vy = obs[3];
	let angle = obs[4];
	let omega = obs[5];
	let left_leg = obs[6] > 0.5;
	let right_leg = obs[7] > 0.5;

	// Once both legs are firmly down and slow, cut engines to settle cleanly.
	if left_leg && right_leg && vy.abs() < 0.14 && vx.abs() < 0.14 && angle.abs() < 0.18 {
		return 0;
	}

	// +angle is CCW (nose tilted left, pushing craft -X toward pad when x > 0).
	let mut angle_target = (x * 0.70 + vx * 1.10).clamp(-0.42, 0.42);
	if left_leg || right_leg || y < 0.10 {
		angle_target = 0.0;
	}

	// Target descent rate slows smoothly as altitude approaches the helipad.
	let desired_vy = if left_leg || right_leg {
		-0.02
	} else {
		-(0.52 * y.max(0.0) + 0.05).min(0.42)
	};
	let hover_todo = desired_vy - vy;
	let angle_todo = (angle_target - angle) * 1.35 - omega * 0.65;

	if hover_todo > 0.04 && hover_todo > angle_todo.abs() * 0.40 {
		2
	} else if angle_todo > 0.05 {
		3
	} else if angle_todo < -0.05 {
		1
	} else if hover_todo > 0.02 && y < 0.25 {
		2
	} else {
		0
	}
}
