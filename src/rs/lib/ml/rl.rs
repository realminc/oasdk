//! Concrete reinforcement-learning workloads built on OA ML contracts.

mod cart_pole;
mod dqn;
pub mod lunar_lander;
mod pendulum;
mod sac;

pub use cart_pole::{CartPole, CartPoleConfig, CartPoleState};
pub use dqn::{DqnDriverConfig, DqnDriverReport, drive_dqn, epsilon_greedy};
pub use lunar_lander::{
	LUNAR_ENVIRONMENT_VERSION, LUNAR_OBSERVATION_SIZE, LUNAR_OBSERVATION_VERSION,
	LUNAR_PHYSICS_VERSION, LUNAR_RANDOM_VERSION, LUNAR_REWARD_VERSION, LUNAR_TERRAIN_VERSION,
	LunarAction, LunarContactDiagnostics, LunarEndReason, LunarEpisodeManifest,
	LunarFirstEpisodeEvaluation, LunarFirstEpisodeEvaluationConfig, LunarLander3dConfig,
	LunarLander3dEpisodeTelemetry, LunarLander3dState, LunarLander3dVector,
	LunarLander3dVectorConfig, LunarLander3dVectorStep, LunarPhysicsResult, LunarRandomPurpose,
	LunarRewardTerms, LunarScalarEnvironment, LunarSupportSphere, LunarTeacherConfig,
	LunarTeacherMetrics, LunarTerrain, LunarTerrainConfig, LunarTerrainSample, LunarTerrainTriangle,
	LunarTransition, collect_ppo_rollout, evaluate_first_episodes, pretrain_scripted_teacher,
};
pub use pendulum::{Pendulum, PendulumConfig, PendulumState};
pub use sac::{SacDriverConfig, SacDriverReport, drive_sac};
