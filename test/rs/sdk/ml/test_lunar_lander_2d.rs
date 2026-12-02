//! GPU physics, terrain, scripted controller, and 2D Vulkan render tests for LunarLander2d.

use oa::Matrix;
use oa::ml::environment::Environment;
use oasdk::ml::rl::{
	LUNAR_LANDER_2D_OBSERVATION_SIZE, LunarLander2d, LunarLander2dConfig, LunarLander2dOutcome,
	lunar_lander_2d_terrain_height_at, lunar_lander_2d_terrain_heights, read_lane0_frame,
	render_lunar_lander_2d_texture, scripted_landing_2d_action,
};

#[test]
fn lunar_lander_2d_terrain_has_flat_helipad() {
	for seed in 1_u64..=16 {
		let heights = lunar_lander_2d_terrain_heights(seed, 0, 0);
		assert_eq!(heights[4], 0.0);
		assert_eq!(heights[5], 0.0);
		assert_eq!(heights[6], 0.0);
		for x in [-2.0_f32, -1.0, 0.0, 1.0, 2.0] {
			assert_eq!(lunar_lander_2d_terrain_height_at(&heights, x), 0.0);
		}
		assert!(heights[0] > 0.0 && heights[10] > 0.0);
	}
}

test_vk!(
	lunar_lander_2d_scripted_controller_lands_safely_and_renders,
	runtime,
	{
		let mut safe_landings = 0_u32;
		let mut total_return = 0.0_f32;
		let episodes = 16_u64;

		for ep in 0..episodes {
			let seed = 100 + ep;
			let mut env = LunarLander2d::new(
				&runtime,
				LunarLander2dConfig {
					environments: 1,
					seed,
					..LunarLander2dConfig::default()
				},
			)
			.expect("create LunarLander2d");
			let init = env.submit().expect("submit initial reset");
			env.wait(&init).expect("wait initial reset");

			let mut step = 0_u32;
			let mut last_action = 0_i32;
			let mut terminated = false;
			let mut truncated = false;
			for s in 1..=env.config().max_episode_steps {
				let obs_vec = env.observation().read_f32().expect("read observation");
				assert_eq!(obs_vec.len(), LUNAR_LANDER_2D_OBSERVATION_SIZE);
				assert!(obs_vec.iter().all(|v| v.is_finite()));
				let mut obs = [0.0_f32; LUNAR_LANDER_2D_OBSERVATION_SIZE];
				obs.copy_from_slice(&obs_vec);
				last_action = scripted_landing_2d_action(&obs);
				let action =
					Matrix::new_from_slice_on(&runtime, [1], &[last_action]).expect("upload action");
				let transition = env.step(&action).expect("record step");
				let done_ev = env.submit().expect("submit step");
				env.wait(&done_ev).expect("wait step");
				terminated = transition.terminated().read::<u8>().expect("read term")[0] != 0;
				truncated = transition.truncated().read::<u8>().expect("read trunc")[0] != 0;
				step = s;
				if terminated || truncated {
					break;
				}
			}

			let frame = read_lane0_frame(
				&env,
				seed,
				0,
				last_action,
				step,
				terminated,
				truncated,
				Vec::new(),
			)
			.expect("read final frame");
			if ep == 0 {
				let tex = render_lunar_lander_2d_texture(&runtime, 640, 400, &frame, "Test frame")
					.expect("render 2D frame");
				assert_eq!(tex.width(), 640);
				assert_eq!(tex.height(), 400);
			}
			if frame.outcome == LunarLander2dOutcome::Landed {
				safe_landings += 1;
			}
			total_return += frame.episode_return;
			env.close().expect("close LunarLander2d");
		}

		let mean_return = total_return / episodes as f32;
		assert!(
			safe_landings >= 14,
			"expected at least 14/16 safe landings, got {safe_landings}/16 (mean return {mean_return:.1})"
		);
		assert!(
			mean_return >= 180.0,
			"expected scripted controller mean return >= 180, got {mean_return:.1}"
		);
		Ok(())
	}
);

test_vk!(lunar_lander_2d_penalizes_ceiling_escape, runtime, {
	let mut env = LunarLander2d::new(
		&runtime,
		LunarLander2dConfig {
			initial_random: 0.0,
			..LunarLander2dConfig::default()
		},
	)?;
	let main_engine = Matrix::new_from_slice_on(&runtime, [1], &[2_i32])?;
	for step in 1..=64 {
		let transition = env.step(&main_engine)?;
		let event = env.submit()?;
		env.wait(&event)?;
		if transition.terminated().read::<u8>()?[0] != 0 {
			let frame = read_lane0_frame(&env, env.config().seed, 0, 2, step, true, false, Vec::new())?;
			assert_eq!(frame.outcome, LunarLander2dOutcome::OutOfBounds);
			assert!(transition.reward().read_f32()?[0] <= -250.0);
			assert!(frame.episode_return < -400.0);
			env.close()?;
			return Ok(());
		}
	}
	panic!("continuous upward thrust should leave the arena");
});
