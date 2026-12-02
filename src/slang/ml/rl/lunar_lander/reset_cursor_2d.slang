// Cursor-seeded adaptation of lunar_lander_2d/reset.slang for compiled collection.
// Reset entropy arrives through rollout-cursor words 3,4 so captured plans replay
// under a fresh per-collection seed while storing each lane's seed for terrain queries.

import storage;
import attributes;

struct PushConstants {
	uint done_index;
	uint observation_index;
	uint physics_index;
	uint episode_steps_index;
	uint episode_index_index;
	uint lane_seed_index;
	uint cursor_index;
	uint environments;
	uint only_done;
	float initial_random;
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

float rand_sym(uint seed_lo, uint seed_hi, uint environment, uint episode, uint tag) {
	uint value = mix32(seed_lo ^ mix32(seed_hi + 0x9e3779b9u));
	value = mix32(value ^ mix32(environment + 0x85ebca6bu));
	value = mix32(value ^ mix32(episode + 0xc2b2ae35u));
	value = mix32(value ^ mix32(tag + 0x27d4eb2fu));
	float unit = float(value >> 8u) * (1.0 / 16777216.0);
	return unit * 2.0 - 1.0;
}

[kernel_name("lunar_lander_2d_reset_cursor")]
[domain("ml")]
[variant("vectorized_cursor")]
[dtype("f32")]
[status("experimental")]
[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 dispatch_thread_id : SV_DispatchThreadID) {
	uint environment = dispatch_thread_id.x;
	if (environment >= push.environments) {
		return;
	}
	if (push.only_done != 0u
		&& load_u8(storage_buffers[push.done_index], environment) == 0u) {
		return;
	}

	uint seed_lo = load_u32(storage_buffers[push.cursor_index], 3u);
	uint seed_hi = load_u32(storage_buffers[push.cursor_index], 4u);

	uint episode = 0u;
	if (push.only_done != 0u) {
		episode = load_u32(storage_buffers[push.episode_index_index], environment) + 1u;
	}
	store_u32(storage_buffers[push.episode_index_index], environment, episode);
	store_u32(storage_buffers[push.episode_steps_index], environment, 0u);
	store_u8(storage_buffers[push.done_index], environment, 0u);

	uint seed_base = environment * 2u;
	store_u32(storage_buffers[push.lane_seed_index], seed_base + 0u, seed_lo);
	store_u32(storage_buffers[push.lane_seed_index], seed_base + 1u, seed_hi);

	float scale = max(push.initial_random, 0.0);
	float x = rand_sym(seed_lo, seed_hi, environment, episode, 0u) * (1.6 * scale);
	float y = 9.35 + rand_sym(seed_lo, seed_hi, environment, episode, 1u) * (0.35 * scale);
	float vx = rand_sym(seed_lo, seed_hi, environment, episode, 2u) * (2.2 * scale);
	float vy = rand_sym(seed_lo, seed_hi, environment, episode, 3u) * (0.6 * scale);
	float angle = rand_sym(seed_lo, seed_hi, environment, episode, 4u) * (0.14 * scale);
	float omega = rand_sym(seed_lo, seed_hi, environment, episode, 5u) * (0.25 * scale);

	float obs_x = x * 0.1;
	float obs_y = (y - 0.70) * 0.15;
	float obs_vx = vx * 0.2;
	float obs_vy = vy * (1.0 / 7.5);
	float obs_omega = omega * 0.4;
	float shaping = -100.0 * sqrt(obs_x * obs_x + obs_y * obs_y)
		- 100.0 * sqrt(obs_vx * obs_vx + obs_vy * obs_vy)
		- 100.0 * abs(angle);

	uint obs_base = environment * 8u;
	store_f32(storage_buffers[push.observation_index], obs_base + 0u, obs_x);
	store_f32(storage_buffers[push.observation_index], obs_base + 1u, obs_y);
	store_f32(storage_buffers[push.observation_index], obs_base + 2u, obs_vx);
	store_f32(storage_buffers[push.observation_index], obs_base + 3u, obs_vy);
	store_f32(storage_buffers[push.observation_index], obs_base + 4u, angle);
	store_f32(storage_buffers[push.observation_index], obs_base + 5u, obs_omega);
	store_f32(storage_buffers[push.observation_index], obs_base + 6u, 0.0);
	store_f32(storage_buffers[push.observation_index], obs_base + 7u, 0.0);

	uint phys_base = environment * 12u;
	store_f32(storage_buffers[push.physics_index], phys_base + 0u, x);
	store_f32(storage_buffers[push.physics_index], phys_base + 1u, y);
	store_f32(storage_buffers[push.physics_index], phys_base + 2u, vx);
	store_f32(storage_buffers[push.physics_index], phys_base + 3u, vy);
	store_f32(storage_buffers[push.physics_index], phys_base + 4u, angle);
	store_f32(storage_buffers[push.physics_index], phys_base + 5u, omega);
	store_f32(storage_buffers[push.physics_index], phys_base + 6u, 0.0);
	store_f32(storage_buffers[push.physics_index], phys_base + 7u, 0.0);
	store_f32(storage_buffers[push.physics_index], phys_base + 8u, shaping);
	store_f32(storage_buffers[push.physics_index], phys_base + 9u, 0.0);
	store_f32(storage_buffers[push.physics_index], phys_base + 10u, 0.0);
	store_f32(storage_buffers[push.physics_index], phys_base + 11u, 0.0);
}
