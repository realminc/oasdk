//! Teacher-assisted versus policy-only PPO comparison on Lunar Lander 3D.
//!
//! The §4 exit gate requires comparing Lunar Lander's teacher-assisted and
//! policy-only phases under the same independent evaluation protocol. Both
//! arms use the identical workload — 64 environments x 128-step horizon x 40
//! rollouts, 4 PPO epochs, AdamW 2.5e-4, same model seed — and are evaluated
//! with `evaluate_first_episodes` on the same independent protocol before
//! and after training. The teacher arm first runs scripted-teacher
//! pretraining; the policy-only arm starts PPO from the same initial
//! weights. Because both models are constructed with the same seed, their
//! initial parameters are bitwise identical, so the comparison isolates the
//! teacher phase exactly.

use std::time::Instant;

use oa::ml::{
	AdamW, CategoricalActorCritic, CategoricalActorCriticConfig, Module,
	environment::Environment,
	training::{PpoTrainer, PpoTrainerConfig},
};
use oasdk::ml::rl::{
	LUNAR_OBSERVATION_SIZE, LunarFirstEpisodeEvaluation, LunarFirstEpisodeEvaluationConfig,
	LunarLander3dConfig, LunarLander3dVector, LunarLander3dVectorConfig, LunarTeacherConfig,
	collect_ppo_rollout, evaluate_first_episodes, pretrain_scripted_teacher,
};

const ENVIRONMENTS: u32 = 64;
const HORIZON: usize = 128;
const ROLLOUTS: u64 = 40;
const UPDATE_EPOCHS: u64 = 4;
const HIDDEN_SIZE: usize = 64;
const TRAINING_SEED: u64 = 0x1a2b_3c4d;
const LEARNING_RATE: f32 = 2.5e-4;

fn print_evaluation(label: &str, value: &LunarFirstEpisodeEvaluation) {
	println!(
		"  {label}: return {:.3} [{:.3}, {:.3}] · safe {}/{} ({:.2}%, Wilson95 {:.2}%)",
		value.mean_return,
		value.minimum_return,
		value.maximum_return,
		value.safe_landings,
		value.expected_episodes,
		value.safe_landing_rate * 100.0,
		value.wilson_lower_95 * 100.0,
	);
}

fn train_ppo(
	runtime: &oa::Runtime,
	model: &CategoricalActorCritic,
	optimizer: &mut AdamW,
) -> oa::Result<f64> {
	let mut environment = LunarLander3dVector::flat(
		runtime,
		LunarLander3dVectorConfig {
			environments: ENVIRONMENTS,
			seed: TRAINING_SEED,
			environment: LunarLander3dConfig::default(),
		},
	)?;
	let started = Instant::now();
	{
		let mut trainer = PpoTrainer::new(
			runtime,
			model,
			optimizer,
			PpoTrainerConfig {
				rollouts: ROLLOUTS,
				horizon: HORIZON,
				environments: ENVIRONMENTS as usize,
				update_epochs: UPDATE_EPOCHS,
				observation_shape: vec![LUNAR_OBSERVATION_SIZE],
				seed: TRAINING_SEED,
				..PpoTrainerConfig::default()
			},
		)?;
		while !trainer.is_done() {
			if trainer.needs_collection() {
				collect_ppo_rollout(&mut environment, &mut trainer)?;
			}
			trainer.update()?;
		}
		trainer.finish()?;
	}
	environment.close()?;
	Ok(started.elapsed().as_secs_f64())
}

fn make_model() -> oa::Result<CategoricalActorCritic> {
	CategoricalActorCritic::new(CategoricalActorCriticConfig {
		observation_size: LUNAR_OBSERVATION_SIZE,
		action_count: 8,
		hidden_size: HIDDEN_SIZE,
		seed: TRAINING_SEED,
	})
}

fn make_optimizer(model: &CategoricalActorCritic) -> oa::Result<AdamW> {
	AdamW::new_with_hyperparameters(
		model.all_parameters()?,
		LEARNING_RATE,
		0.9,
		0.999,
		1.0e-8,
		0.0,
	)
}

struct Arm {
	evaluated: LunarFirstEpisodeEvaluation,
	training_seconds: f64,
	teacher_seconds: f64,
}

fn run_arm(runtime: &oa::Runtime, teacher: bool) -> oa::Result<Arm> {
	let model = make_model()?;
	let mut optimizer = make_optimizer(&model)?;
	let mut teacher_seconds = 0.0;
	if teacher {
		let started = Instant::now();
		pretrain_scripted_teacher(runtime, &model, LunarTeacherConfig::default())?;
		teacher_seconds = started.elapsed().as_secs_f64();
	}
	let training_seconds = train_ppo(runtime, &model, &mut optimizer)?;
	let evaluated = evaluate_first_episodes(
		runtime,
		&model,
		LunarFirstEpisodeEvaluationConfig::default(),
	)?;
	Ok(Arm {
		evaluated,
		training_seconds,
		teacher_seconds,
	})
}

fn main() -> oa::Result<()> {
	let runtime = oa::Runtime::new()?;
	oa::Runtime::set_default(runtime.clone());
	let evaluation_config = LunarFirstEpisodeEvaluationConfig::default();

	println!("\nOA reinforcement learning — Lunar Lander teacher comparison");
	println!(
		"  workload: {ENVIRONMENTS} env x {HORIZON} steps x {ROLLOUTS} rollouts · identical model seed for both arms"
	);

	let untrained_model = make_model()?;
	let before = evaluate_first_episodes(&runtime, &untrained_model, evaluation_config)?;
	print_evaluation("untrained", &before);

	println!("  training policy-only arm...");
	let policy_only = run_arm(&runtime, false)?;
	print_evaluation("policy-only", &policy_only.evaluated);
	println!("    wall: {:.1}s training", policy_only.training_seconds);

	println!("  training teacher-assisted arm...");
	let teacher = run_arm(&runtime, true)?;
	print_evaluation("teacher-assisted", &teacher.evaluated);
	println!(
		"    wall: {:.1}s teacher + {:.1}s training",
		teacher.teacher_seconds, teacher.training_seconds
	);

	println!(
		"  comparison: safe rate {:+.2}pp · mean return {:+.3} (teacher minus policy-only)",
		(teacher.evaluated.safe_landing_rate - policy_only.evaluated.safe_landing_rate) * 100.0,
		teacher.evaluated.mean_return - policy_only.evaluated.mean_return,
	);

	println!(
		"  action traces: untrained {:016x} · policy-only {:016x} · teacher {:016x}",
		before.action_trace_digest,
		policy_only.evaluated.action_trace_digest,
		teacher.evaluated.action_trace_digest,
	);

	// The teacher-assisted arm must reproduce its documented learning gate;
	// the policy-only arm is measurement, not assumption — the comparison's
	// purpose is publishing the difference, and bitwise action-trace
	// comparison separates behavioral collapse from ineffective movement.
	assert!(teacher.evaluated.safe_landing_rate >= 0.80);
	assert!(teacher.evaluated.wilson_lower_95 >= 0.75);
	Ok(())
}
