//! Concrete reinforcement-learning workloads built on OA ML contracts.

mod cart_pole;
mod cart_pole_render;
mod dqn;
pub mod lunar_lander;
mod lunar_lander_2d;
mod lunar_lander_2d_render;
mod pendulum;
mod sac;

pub use cart_pole::{CartPole, CartPoleConfig, CartPoleState};
pub use cart_pole_render::{
	CartPoleFrameState, CartPoleLiveSource, draw_cart_pole_scene, render_cart_pole_texture,
};
pub use dqn::{DqnDriverConfig, DqnDriverReport, drive_dqn, epsilon_greedy};
pub use lunar_lander::{
	LUNAR_ENVIRONMENT_VERSION, LUNAR_OBSERVATION_SIZE, LUNAR_OBSERVATION_VERSION,
	LUNAR_PHYSICS_VERSION, LUNAR_RANDOM_VERSION, LUNAR_REWARD_VERSION, LUNAR_TERRAIN_VERSION,
	LunarAction, LunarContactDiagnostics, LunarControllerMode, LunarEndReason, LunarEpisodeManifest,
	LunarFirstEpisodeEvaluation, LunarFirstEpisodeEvaluationConfig, LunarLander3dConfig,
	LunarLander3dEpisodeTelemetry, LunarLander3dLiveSource, LunarLander3dRenderConfig,
	LunarLander3dRenderSession, LunarLander3dState, LunarLander3dVector, LunarLander3dVectorConfig,
	LunarLander3dVectorStep, LunarPhysicsResult, LunarRandomPurpose, LunarRewardTerms,
	LunarScalarEnvironment, LunarSupportSphere, LunarTeacherConfig, LunarTeacherMetrics,
	LunarTerrain, LunarTerrainConfig, LunarTerrainSample, LunarTerrainTriangle, LunarTransition,
	action_label, collect_ppo_rollout, end_reason_label, evaluate_first_episodes,
	pretrain_scripted_teacher, scripted_landing_action,
};
pub use lunar_lander_2d::{
	LUNAR_LANDER_2D_ACTION_COUNT, LUNAR_LANDER_2D_OBSERVATION_SIZE, LUNAR_LANDER_2D_TERRAIN_CHUNKS,
	LunarLander2d, LunarLander2dConfig, LunarLander2dOutcome, LunarLander2dState,
	lunar_lander_2d_action_label, lunar_lander_2d_terrain_height_at, lunar_lander_2d_terrain_heights,
	scripted_landing_2d_action,
};
pub use lunar_lander_2d_render::{
	LunarLander2dFrameState, LunarLander2dLiveSource, draw_lunar_lander_2d_scene, read_lane0_frame,
	render_lunar_lander_2d_texture,
};
pub use pendulum::{Pendulum, PendulumConfig, PendulumState};
pub use sac::{SacDriverConfig, SacDriverReport, drive_sac};
