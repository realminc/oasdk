// Gymnasium LunarLander-v3 inspired 2D vectorized environment step kernel.
// Simulates 2D rigid-body lander dynamics (50 Hz), two articulated landing legs,
// jagged 11-chunk lunar terrain with a flat helipad at x in [-2, 2], and the
// Potential-based shaping, fuel cost, and distinct landing and failure rewards.

import storage;
import attributes;

struct PushConstants {
	uint action_index;
	uint observation_index;
	uint transition_observation_index;
	uint physics_index;
	uint reward_index;
	uint terminated_index;
	uint truncated_index;
	uint done_index;
	uint episode_steps_index;
	uint episode_index_index;
	uint lane_seed_index;
	uint environments;
	uint max_episode_steps;
	float gravity;
	float main_engine_accel;
	float side_engine_accel;
	float side_torque_accel;
	float time_step;
	float helipad_half_width;
	float wind_power;
};

[[vk::push_constant]] PushConstants push;
[[vk::binding(0, 0)]] RWByteAddressBuffer storage_buffers[];

uint mix32(uint value) {
	value ^= value >> 16u;
	value *= 0x7feb352du;
	value ^= value >> 15u;
	value *= 0x846ca68bu;
	value ^= value >> 16u;
	return value;
}

float rand_unit(uint seed_lo, uint seed_hi, uint environment, uint episode, uint tag) {
	uint value = mix32(seed_lo ^ mix32(seed_hi + 0x9e3779b9u));
	value = mix32(value ^ mix32(environment + 0x85ebca6bu));
	value = mix32(value ^ mix32(episode + 0xc2b2ae35u));
	value = mix32(value ^ mix32(tag + 0x27d4eb2fu));
	return float(value >> 8u) * (1.0 / 16777216.0);
}

float raw_chunk_height(uint idx, uint seed_lo, uint seed_hi, uint environment, uint episode) {
	if (idx >= 4u && idx <= 6u) {
		return 0.0;
	}
	float r = rand_unit(seed_lo, seed_hi, environment, episode, 100u + idx);
	if (idx == 3u || idx == 7u) {
		return 0.35 + r * 1.45;
	}
	return 0.85 + r * 2.95;
}

float smoothed_chunk_height(uint idx, uint seed_lo, uint seed_hi, uint environment, uint episode) {
	if (idx >= 4u && idx <= 6u) {
		return 0.0;
	}
	uint prev_i = idx > 0u ? idx - 1u : 0u;
	uint next_i = idx < 10u ? idx + 1u : 10u;
	float h_prev = raw_chunk_height(prev_i, seed_lo, seed_hi, environment, episode);
	float h_curr = raw_chunk_height(idx, seed_lo, seed_hi, environment, episode);
	float h_next = raw_chunk_height(next_i, seed_lo, seed_hi, environment, episode);
	return (h_prev + h_curr + h_next) * (1.0 / 3.0);
}

float terrain_height_at(float x, uint seed_lo, uint seed_hi, uint environment, uint episode) {
	float clamped = clamp(x, -10.0, 10.0);
	float pos = (clamped + 10.0) * 0.5;
	uint i0 = min(uint(floor(pos)), 9u);
	uint i1 = i0 + 1u;
	float frac = clamp(pos - float(i0), 0.0, 1.0);
	float h0 = smoothed_chunk_height(i0, seed_lo, seed_hi, environment, episode);
	float h1 = smoothed_chunk_height(i1, seed_lo, seed_hi, environment, episode);
	return h0 + (h1 - h0) * frac;
}

[kernel_name("lunar_lander_2d_step")]
[domain("ml")]
[variant("gymnasium_2d")]
[dtype("f32")]
[status("experimental")]
[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 dispatch_thread_id : SV_DispatchThreadID) {
	uint environment = dispatch_thread_id.x;
	if (environment >= push.environments) {
		return;
	}

	if (load_u8(storage_buffers[push.done_index], environment) != 0u) {
		store_f32(storage_buffers[push.reward_index], environment, 0.0);
		store_u8(storage_buffers[push.terminated_index], environment, 0u);
		store_u8(storage_buffers[push.truncated_index], environment, 0u);
		return;
	}

	uint obs_base = environment * 8u;
	for (uint c = 0u; c < 8u; ++c) {
		float v = load_f32(storage_buffers[push.observation_index], obs_base + c);
		store_f32(storage_buffers[push.transition_observation_index], obs_base + c, v);
	}

	uint phys_base = environment * 12u;
	float x = load_f32(storage_buffers[push.physics_index], phys_base + 0u);
	float y = load_f32(storage_buffers[push.physics_index], phys_base + 1u);
	float vx = load_f32(storage_buffers[push.physics_index], phys_base + 2u);
	float vy = load_f32(storage_buffers[push.physics_index], phys_base + 3u);
	float angle = load_f32(storage_buffers[push.physics_index], phys_base + 4u);
	float omega = load_f32(storage_buffers[push.physics_index], phys_base + 5u);
	float prev_shaping = load_f32(storage_buffers[push.physics_index], phys_base + 8u);
	float settled_steps = load_f32(storage_buffers[push.physics_index], phys_base + 9u);
	float episode_return = load_f32(storage_buffers[push.physics_index], phys_base + 10u);

	uint seed_base = environment * 2u;
	uint seed_lo = load_u32(storage_buffers[push.lane_seed_index], seed_base + 0u);
	uint seed_hi = load_u32(storage_buffers[push.lane_seed_index], seed_base + 1u);
	uint episode = load_u32(storage_buffers[push.episode_index_index], environment);
	uint step_count = load_u32(storage_buffers[push.episode_steps_index], environment);

	int action = load_i32(storage_buffers[push.action_index], environment);
	bool valid_action = action >= 0 && action <= 3;

	float cos_a = cos(angle);
	float sin_a = sin(angle);

	float ax = 0.0;
	float ay = push.gravity;
	float alpha = 0.0;
	float fuel_penalty = 0.0;

	if (push.wind_power > 0.0) {
		float phase = 0.01 * (float(step_count) + float(episode * 37u));
		float wind = tanh(sin(2.0 * phase) + sin(3.14159265 * phase));
		ax += wind * push.wind_power * 0.15;
	}

	if (action == 2) {
		// Main engine along local +Y = (-sin(angle), cos(angle)).
		ax += -sin_a * push.main_engine_accel;
		ay += cos_a * push.main_engine_accel;
		fuel_penalty = 0.30;
	} else if (action == 1) {
		// Left orientation engine fires left: pushes +X_local and rotates CW (-omega).
		ax += cos_a * push.side_engine_accel;
		ay += sin_a * push.side_engine_accel;
		alpha -= push.side_torque_accel;
		fuel_penalty = 0.03;
	} else if (action == 3) {
		// Right orientation engine fires right: pushes -X_local and rotates CCW (+omega).
		ax -= cos_a * push.side_engine_accel;
		ay -= sin_a * push.side_engine_accel;
		alpha += push.side_torque_accel;
		fuel_penalty = 0.03;
	}

	// Mild aerodynamic/angular damping for numerical stability.
	float dt = push.time_step;
	vx += ax * dt;
	vy += ay * dt;
	omega = (omega + alpha * dt) * 0.992;
	x += vx * dt;
	y += vy * dt;
	angle += omega * dt;

	cos_a = cos(angle);
	sin_a = sin(angle);

	// Check 5 hull vertices against lunar terrain for crash.
	float hx[5] = { -0.46, 0.46, -0.54, 0.54, 0.0 };
	float hy[5] = {  0.46, 0.46, -0.24, -0.24, -0.44 };
	bool crashed = false;
	for (uint k = 0u; k < 5u; ++k) {
		float wx = x + hx[k] * cos_a - hy[k] * sin_a;
		float wy = y + hx[k] * sin_a + hy[k] * cos_a;
		if (wy <= terrain_height_at(wx, seed_lo, seed_hi, environment, episode)) {
			crashed = true;
		}
	}

	// Compute left & right landing-leg foot positions in world space.
	float lx_w = x + (-0.68) * cos_a - (-0.70) * sin_a;
	float ly_w = y + (-0.68) * sin_a + (-0.70) * cos_a;
	float rx_w = x + ( 0.68) * cos_a - (-0.70) * sin_a;
	float ry_w = y + ( 0.68) * sin_a + (-0.70) * cos_a;

	float h_l = terrain_height_at(lx_w, seed_lo, seed_hi, environment, episode);
	float h_r = terrain_height_at(rx_w, seed_lo, seed_hi, environment, episode);
	float pen_l = h_l - ly_w;
	float pen_r = h_r - ry_w;

	bool left_touch = pen_l >= -0.04;
	bool right_touch = pen_r >= -0.04;

	if ((pen_l > 0.0 || pen_r > 0.0) && !crashed) {
		if (vy < -4.8 || abs(vx) > 4.2 || abs(angle) > 0.65) {
			crashed = true;
		} else {
			float max_pen = max(pen_l, pen_r);
			y += max_pen;
			if (vy < 0.0) {
				vy = vy < -1.5 ? -0.06 * vy : 0.0;
			}
			vx *= 0.65;
			if (pen_l > 0.0 && pen_r > 0.0) {
				float dx_feet = max(rx_w - lx_w, 0.2);
				float slope = atan2(h_r - h_l, dx_feet);
				angle += (slope - angle) * 0.28;
				omega *= 0.50;
			} else if (pen_l > 0.0) {
				// Left foot hit first: rotate CW (-omega) to bring right foot down.
				omega = omega * 0.72 - 1.25 * dt * 12.0;
			} else {
				// Right foot hit first: rotate CCW (+omega) to bring left foot down.
				omega = omega * 0.72 + 1.25 * dt * 12.0;
			}
		}
	}

	float left_leg = left_touch ? 1.0 : 0.0;
	float right_leg = right_touch ? 1.0 : 0.0;

	bool out_of_bounds = abs(x) > 10.0 || y > 15.5;
	bool settled_now = !crashed && !out_of_bounds
		&& left_touch && right_touch
		&& abs(vx) < 0.30 && abs(vy) < 0.30
		&& abs(angle) < 0.22 && abs(omega) < 0.35;
	if (settled_now) {
		settled_steps += 1.0;
	} else {
		settled_steps = 0.0;
	}
	bool landed = settled_steps >= 10.0;

	uint next_steps = step_count + 1u;
	store_u32(storage_buffers[push.episode_steps_index], environment, next_steps);

	bool invalid_state = isnan(x) || isnan(y) || isnan(vx) || isnan(vy)
		|| isnan(angle) || isnan(omega);
	bool terminated = !valid_action || invalid_state || crashed || out_of_bounds || landed;
	bool truncated = !terminated && next_steps >= push.max_episode_steps;
	bool done = terminated || truncated;

	float obs_x = clamp(x * 0.1, -2.5, 2.5);
	float obs_y = clamp((y - 0.70) * 0.15, -2.5, 2.5);
	float obs_vx = clamp(vx * 0.2, -10.0, 10.0);
	float obs_vy = clamp(vy * (1.0 / 7.5), -10.0, 10.0);
	float obs_angle = clamp(angle, -6.2831855, 6.2831855);
	float obs_omega = clamp(omega * 0.4, -10.0, 10.0);

	float shaping = -100.0 * sqrt(obs_x * obs_x + obs_y * obs_y)
		- 100.0 * sqrt(obs_vx * obs_vx + obs_vy * obs_vy)
		- 100.0 * abs(obs_angle)
		+ 10.0 * left_leg
		+ 10.0 * right_leg;

	float reward = 0.0;
	if (valid_action && !invalid_state) {
		reward = (shaping - prev_shaping) - fuel_penalty;
		// Leaving the arena must cost more than attempting a descent and crashing.
		if (out_of_bounds) {
			reward -= 250.0;
		} else if (crashed || truncated) {
			reward -= 100.0;
		} else if (landed) {
			bool on_pad = abs(x) <= push.helipad_half_width;
			reward += on_pad ? 200.0 : 50.0;
		}
	}
	episode_return += reward;

	float outcome = 0.0;
	if (landed) {
		outcome = 1.0;
	} else if (crashed) {
		outcome = 2.0;
	} else if (out_of_bounds) {
		outcome = 3.0;
	} else if (truncated) {
		outcome = 4.0;
	}

	store_f32(storage_buffers[push.observation_index], obs_base + 0u, obs_x);
	store_f32(storage_buffers[push.observation_index], obs_base + 1u, obs_y);
	store_f32(storage_buffers[push.observation_index], obs_base + 2u, obs_vx);
	store_f32(storage_buffers[push.observation_index], obs_base + 3u, obs_vy);
	store_f32(storage_buffers[push.observation_index], obs_base + 4u, obs_angle);
	store_f32(storage_buffers[push.observation_index], obs_base + 5u, obs_omega);
	store_f32(storage_buffers[push.observation_index], obs_base + 6u, left_leg);
	store_f32(storage_buffers[push.observation_index], obs_base + 7u, right_leg);

	store_f32(storage_buffers[push.physics_index], phys_base + 0u, x);
	store_f32(storage_buffers[push.physics_index], phys_base + 1u, y);
	store_f32(storage_buffers[push.physics_index], phys_base + 2u, vx);
	store_f32(storage_buffers[push.physics_index], phys_base + 3u, vy);
	store_f32(storage_buffers[push.physics_index], phys_base + 4u, angle);
	store_f32(storage_buffers[push.physics_index], phys_base + 5u, omega);
	store_f32(storage_buffers[push.physics_index], phys_base + 6u, left_leg);
	store_f32(storage_buffers[push.physics_index], phys_base + 7u, right_leg);
	store_f32(storage_buffers[push.physics_index], phys_base + 8u, shaping);
	store_f32(storage_buffers[push.physics_index], phys_base + 9u, settled_steps);
	store_f32(storage_buffers[push.physics_index], phys_base + 10u, episode_return);
	store_f32(storage_buffers[push.physics_index], phys_base + 11u, outcome);

	store_f32(storage_buffers[push.reward_index], environment, reward);
	store_u8(storage_buffers[push.terminated_index], environment, terminated ? 1u : 0u);
	store_u8(storage_buffers[push.truncated_index], environment, truncated ? 1u : 0u);
	store_u8(storage_buffers[push.done_index], environment, done ? 1u : 0u);
}
