// Vectorized Pendulum-v1 reset kernel.
// Full reset reproduces the configured seed; completed-lane reset advances
// that lane's episode index before sampling its next deterministic state.
// State layout per lane: [theta, theta_dot].

import storage;
import attributes;

struct PushConstants {
	uint done_index;
	uint state_index;
	uint observation_index;
	uint episode_steps_index;
	uint episode_index_index;
	uint environments;
	uint seed_low;
	uint seed_high;
	uint only_done;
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

float unit_noise(uint environment, uint episode, uint component) {
	uint value = mix32(push.seed_low ^ mix32(push.seed_high + 0x9e3779b9u));
	value = mix32(value ^ mix32(environment + 0x85ebca6bu));
	value = mix32(value ^ mix32(episode + 0xc2b2ae35u));
	value = mix32(value ^ mix32(component + 0x27d4eb2fu));
	return float(value >> 8u) * (1.0 / 16777216.0);
}

[kernel_name("pendulum_reset")]
[domain("ml")]
[variant("vectorized")]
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

	uint episode = 0u;
	if (push.only_done != 0u) {
		episode = load_u32(storage_buffers[push.episode_index_index], environment) + 1u;
	}
	store_u32(storage_buffers[push.episode_index_index], environment, episode);
	store_u32(storage_buffers[push.episode_steps_index], environment, 0u);
	store_u8(storage_buffers[push.done_index], environment, 0u);

	uint state_base = environment * 2u;
	float theta = unit_noise(environment, episode, 0u) * 6.283185307179586 - 3.141592653589793;
	float theta_dot = unit_noise(environment, episode, 1u) * 2.0 - 1.0;
	store_f32(storage_buffers[push.state_index], state_base + 0u, theta);
	store_f32(storage_buffers[push.state_index], state_base + 1u, theta_dot);

	uint obs_base = environment * 3u;
	store_f32(storage_buffers[push.observation_index], obs_base + 0u, cos(theta));
	store_f32(storage_buffers[push.observation_index], obs_base + 1u, sin(theta));
	store_f32(storage_buffers[push.observation_index], obs_base + 2u, theta_dot);
}
