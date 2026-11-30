// Per-lane epsilon-greedy action selection over Q-value rows.
// One invocation selects one lane's action: with probability epsilon a
// uniform-random action, otherwise the first argmax of the lane's Q row.
// Randomness streams deterministically from the seed and a host-advanced
// selection index, so identical seeds reproduce identical selections while
// successive selections never repeat the same noise.

import storage;
import attributes;

struct PushConstants {
	uint q_index;
	uint action_index;
	uint lanes;
	uint action_count;
	float epsilon;
	uint seed_low;
	uint seed_high;
	uint selection_index;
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

uint noise(uint lane, uint stream) {
	uint value = mix32(push.seed_low ^ mix32(push.seed_high + 0x9e3779b9u));
	value = mix32(value ^ mix32(lane + 0x85ebca6bu));
	value = mix32(value ^ mix32(push.selection_index + 0xc2b2ae35u));
	value = mix32(value ^ mix32(stream + 0x27d4eb2fu));
	return value;
}

[kernel_name("epsilon_greedy")]
[domain("ml")]
[variant("vectorized")]
[dtype("f32")]
[status("experimental")]
[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 dispatch_thread_id : SV_DispatchThreadID) {
	uint lane = dispatch_thread_id.x;
	if (lane >= push.lanes) {
		return;
	}

	uint row_base = lane * push.action_count;
	float best = load_f32(storage_buffers[push.q_index], row_base);
	uint best_index = 0u;
	for (uint action = 1u; action < push.action_count; action++) {
		float value = load_f32(storage_buffers[push.q_index], row_base + action);
		if (value > best) {
			best = value;
			best_index = action;
		}
	}

	float unit = float(noise(lane, 0u) >> 8u) * (1.0 / 16777216.0);
	uint selected = best_index;
	if (unit < push.epsilon) {
		selected = noise(lane, 1u) % push.action_count;
	}
	store_i32(storage_buffers[push.action_index], lane, int(selected));
}
