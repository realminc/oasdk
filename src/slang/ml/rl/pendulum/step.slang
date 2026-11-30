// Vectorized Gymnasium Pendulum-v1 step kernel.
// One invocation advances one lane while preserving the pre-action
// observation in separate storage. State layout per lane: [theta, theta_dot];
// observation layout: [cos(theta), sin(theta), theta_dot] derived at read time
// by the environment surface. Pendulum never terminates; it truncates at the
// time limit. Action is a continuous torque clamped to [-max_torque, max_torque].

import storage;
import attributes;

struct PushConstants {
	uint action_index;
	uint state_index;
	uint observation_index;
	uint transition_observation_index;
	uint reward_index;
	uint terminated_index;
	uint truncated_index;
	uint done_index;
	uint episode_steps_index;
	uint environments;
	uint max_episode_steps;
	float gravity;
	float mass;
	float length;
	float time_step;
	float max_speed;
	float max_torque;
};

[[vk::push_constant]] PushConstants push;
[[vk::binding(0, 0)]] RWByteAddressBuffer storage_buffers[];

float angle_normalize(float value) {
	return value - 6.283185307179586 * floor((value + 3.141592653589793) * (1.0 / 6.283185307179586));
}

[kernel_name("pendulum_step")]
[domain("ml")]
[variant("gymnasium_euler")]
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

	uint state_base = environment * 2u;
	float theta = load_f32(storage_buffers[push.state_index], state_base + 0u);
	float theta_dot = load_f32(storage_buffers[push.state_index], state_base + 1u);

	uint obs_base = environment * 3u;
	store_f32(storage_buffers[push.transition_observation_index], obs_base + 0u, cos(theta));
	store_f32(storage_buffers[push.transition_observation_index], obs_base + 1u, sin(theta));
	store_f32(storage_buffers[push.transition_observation_index], obs_base + 2u, theta_dot);

	float torque = load_f32(storage_buffers[push.action_index], environment);
	bool valid_action = !isnan(torque);
	torque = clamp(torque, -push.max_torque, push.max_torque);
	float clamped_dot = clamp(theta_dot, -push.max_speed, push.max_speed);
	float costheta = cos(theta);
	float sintheta = sin(theta);

	float acceleration = (-3.0 * push.gravity / (2.0 * push.length)
			* sin(theta + 3.141592653589793)
		+ 3.0 / (push.mass * push.length * push.length) * torque) * push.time_step;
	float new_dot = clamp(theta_dot + acceleration, -push.max_speed, push.max_speed);
	float new_theta = theta + new_dot * push.time_step;

	store_f32(storage_buffers[push.state_index], state_base + 0u, new_theta);
	store_f32(storage_buffers[push.state_index], state_base + 1u, new_dot);
	store_f32(storage_buffers[push.observation_index], obs_base + 0u, cos(new_theta));
	store_f32(storage_buffers[push.observation_index], obs_base + 1u, sin(new_theta));
	store_f32(storage_buffers[push.observation_index], obs_base + 2u, new_dot);

	uint episode_steps = load_u32(storage_buffers[push.episode_steps_index], environment) + 1u;
	store_u32(storage_buffers[push.episode_steps_index], environment, episode_steps);
	bool invalid_state = isnan(new_theta) || isnan(new_dot);
	bool terminated = !valid_action || invalid_state;
	bool truncated = !terminated && episode_steps >= push.max_episode_steps;
	bool done = terminated || truncated;

	float normalized = angle_normalize(theta);
	float cost = normalized * normalized
		+ 0.1 * clamped_dot * clamped_dot
		+ 0.001 * torque * torque;
	store_f32(storage_buffers[push.reward_index], environment, -cost);
	store_u8(storage_buffers[push.terminated_index], environment, terminated ? 1u : 0u);
	store_u8(storage_buffers[push.truncated_index], environment, truncated ? 1u : 0u);
	store_u8(storage_buffers[push.done_index], environment, done ? 1u : 0u);
}
