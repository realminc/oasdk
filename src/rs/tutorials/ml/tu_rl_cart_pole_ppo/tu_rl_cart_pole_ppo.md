# Balance CartPole-v1 with PPO in Rust

Train a discrete actor-critic policy to balance an inverted pendulum using
Proximal Policy Optimization (PPO) across 64 parallel Vulkan environments.
This OA walkthrough implements the classic control problem formalized in
[Gymnasium's CartPole-v1 environment](https://gymnasium.farama.org/environments/classic_control/cart_pole/),
ported to vectorized Slang compute shaders in `oasdk::ml::rl::CartPole`.
Rollout collection, advantage estimation, PPO updates, checkpoint verification,
and 2D Vulkan scene rendering all run on the same `oa::Runtime`. The figures
and measurements below were captured with OA 0.19.0 on Intel Iris Xe (ADL GT2)
with Mesa 26.3.1.

## Run in Rust

From the OASDK root, with `oa-dev` and `oads-dev` as sibling checkouts:

```sh
# Train PPO with the Vulkan viewer (default):
cargo run --release --example tu_rl_cart_pole_ppo

# Run headless GPU PPO training (40 rollouts) and generate four figures:
cargo run --release --example tu_rl_cart_pole_ppo -- --train

# Watch PPO training, then play back the resulting neural policy:
cargo run --release --example tu_rl_cart_pole_ppo -- --train --viewer --skip-plots
```

With `-- --train`, the example writes four dark-theme Vulkan/plot JPEGs to
`var/tutorials/rl_cart_pole_ppo/rust/`. Combine with `-- --viewer` to open the
interactive window during PPO training, `-- --rollouts N`
for a shorter or longer training budget, `-- --output DIR` to choose a figure
directory, or `-- --skip-plots` to skip headless rendering.
Use `-- --device-index N` to select an enumerated Vulkan device explicitly.

## 1. The CartPole-v1 environment on the GPU

A frictionless cart moves along a one-dimensional track while supporting a
hinged pole. At every 50 Hz Euler step (`dt = 0.02 s`), the policy observes a
4-element floating-point state vector and chooses one of two discrete forces
(`-10 N` left or `+10 N` right):

| Index | Observation | Termination bound |
| ---: | --- | --- |
| 0 | Cart position $x$ (m) | $|x| > 2.4$ |
| 1 | Cart velocity $\dot{x}$ (m/s) | Unbounded |
| 2 | Pole angle $\theta$ (rad) | $|\theta| > 12^\circ$ (`0.2094 rad`) |
| 3 | Pole angular velocity $\dot{\theta}$ (rad/s) | Unbounded |

Every surviving step awards `+1.0` reward, and an episode truncates after 500
steps (maximum return `500.0`). In OA, `CartPole` stores all environment lanes
in device-resident matrices and advances every lane in parallel with Slang
compute kernels (`ml_cart_pole_reset_f32`, `ml_cart_pole_step_f32`, and
`ml_cart_pole_reset_cursor_f32`).

Before any training, a randomly initialized policy applies biased pushes and
quickly tips past the $\pm 12^\circ$ limit. In the recorded baseline episode
below (rendered headlessly with OA's Vulkan 2D pipeline), the pole falls at
step 29:

![Four-frame Vulkan filmstrip of an untrained CartPole-v1 episode tipping at step 29](asset/01_untrained_filmstrip.jpg)

## 2. Zero-host-readback rollouts and GAE

Before launching the full PPO trainer, the tutorial runs a 32-environment
rollout primer that exposes the exact mechanics underneath `PpoTrainer`.
During collection, observations, sampled actions, log-probabilities, rewards,
and termination flags stay on the GPU without a single host readback. Calling
`environment.reset_completed()` resets only finished lanes in place, and
`rollout.finalize(GaeConfig::default())` computes Generalized Advantage
Estimation (GAE) and bootstrapped returns on the device before one final
`submit()` / `wait()` synchronization barrier:

```rust
rollout.reset()?;
for step in 0..ROLLOUT_PRIMER_HORIZON {
    let logits = oa::matrix::matmul(environment.observation(), &policy_weight)?;
    let selected =
        policy::sample_categorical(&logits, &value, ROLLOUT_PRIMER_SEED + step as u64 + 1)?;
    let transition = environment.step(&selected.action)?;
    rollout.append(&RolloutTransition::new(
        transition.observation().clone(),
        selected.action,
        transition.reward().clone(),
        selected.value,
        value.clone(),
        selected.log_probability,
        transition.terminated().clone(),
        transition.truncated().clone(),
    ))?;
    environment.reset_completed()?;
}
rollout.finalize(advantage::GaeConfig::default())?;
let completion = environment.submit()?;
environment.wait(&completion)?;
```

Across 32 lanes and 64 steps (`2,048` transitions), the linear heuristic policy
collects `2,048` total reward with `1` completed episode and verifies that
every valid mask is `1` and every computed GAE advantage is finite.

## 3. Separate actor-critic network

`CategoricalActorCritic` constructs independent actor and critic multi-layer
perceptrons so value-function gradients do not distort policy representations:

| Tower | Layers | Output |
| --- | --- | --- |
| Actor (policy) | `4 -> 64 -> 64 -> 2` | Unnormalized action logits (`Left`, `Right`) |
| Critic (value) | `4 -> 64 -> 64 -> 1` | Scalar state-value estimate $V(s)$ |

```rust
let model = CategoricalActorCritic::new(CategoricalActorCriticConfig {
    observation_size: 4,
    action_count: 2,
    hidden_size: 64,
    seed: TRAINING_SEED,
})?;
let mut optimizer = AdamW::new_with_hyperparameters(
    model.all_parameters()?,
    2.5e-4,
    0.9,
    0.999,
    1.0e-8,
    0.0,
)?;
```

AdamW uses zero weight decay with learning rate `2.5e-4`, matching standard
on-policy PPO practice.

## 4. Train 64 parallel environments with PPO

`PpoTrainer` alternates between device-side rollout collection (`64` lanes ×
`128` steps = `8,192` transitions per rollout) and `4` clipped-surrogate PPO
update epochs over the collected batch. Over `40` rollouts, the policy trains
on `327,680` environment transitions and `160` optimizer updates while
evaluating periodically on a held-out 64-lane environment with a 500-step
horizon. The headless loop submits a full rollout at once. The live path
submits eight collection steps per viewer update and uses the same 128-step
rollout for GAE and PPO. This excerpt shows the headless loop.

```rust
while !trainer.is_done() {
    if trainer.needs_collection() {
        environment.begin()?;
        trainer.begin_collection()?;
        for _ in 0..HORIZON {
            let selected = trainer.act(environment.observation())?;
            let transition = environment.step(&selected.action)?;
            trainer.observe(
                transition.observation(),
                transition.next_observation(),
                transition.reward(),
                transition.terminated(),
                transition.truncated(),
                &selected,
            )?;
            environment.reset_completed()?;
        }
        trainer.end_collection()?;
        let event = environment.submit()?;
        environment.wait(&event)?;
    }
    trainer.update()?;
}
```

The checked-in figures and the following output come from a 40-rollout
headless run on llvmpipe software Vulkan.

```text
OA reinforcement learning — CartPole-v1 PPO
  primer: 32 envs x 64 steps (2048 transitions) · 2048 reward · 1 episodes · 0 host reads during collection
  separate actor/critic: each 4 -> 64 -> 64 (ReLU/Tanh)
  heads: categorical policy 2 · scalar value 1
  rollout: 64 env x 128 steps · 4 PPO epochs · 40 rollouts
  before: 33.35 mean completed return (904 episodes)
  evaluating rollout 5/40
  rollout 5/40 · loss 42.16689 · eval return 323.20
  evaluating rollout 10/40
  rollout 10/40 · loss 47.93501 · eval return 268.06
  evaluating rollout 20/40
  rollout 20/40 · loss 64.53754 · eval return 279.04
  evaluating rollout 30/40
  rollout 30/40 · loss 79.72110 · eval return 436.52
  evaluating rollout 40/40
  rollout 40/40 · loss 89.61024 · eval return 448.77
  after:  448.77 mean completed return (64 episodes)
  improvement: +415.41
  checkpoint: 448.77 restored return · AdamW step 160
  training: 148.85s wall · 918.80 ms/update wall · 415.04 ms/update GPU · 327680 transitions
```

Notice that the PPO composite loss rises as the policy improves: because
episodes survive more than 13× longer, discounted return targets grow in
magnitude and dominate the squared value-error term while the clipped policy
surrogate stays bounded. Held-out episode return is therefore the primary
measure of progress.

![Held-out evaluation return rising from 33.35 to 448.77 alongside PPO composite loss](asset/02_training_history.jpg)

## 5. Evaluate and verify `.oam` checkpoint reload

After training, the example saves both the actor-critic parameters and AdamW
moment buffers into a native `.oam` checkpoint, loads them into a freshly
initialized model and optimizer, and re-runs the deterministic 64-lane
evaluation:

```rust
oa::ml::save_checkpoint(&checkpoint, &model, &optimizer)?;
oa::ml::load_checkpoint(&checkpoint, &restored_model, &mut restored_optimizer)?;
let restored = evaluate(&runtime, &restored_model, EVALUATION_SEED)?;
assert_eq!(restored.mean_completed_return, after.mean_completed_return);
assert_eq!(restored_optimizer.step_count(), optimizer.step_count());
```

Mean completed return improved from `33.35` to `448.77` in the figure run.
The reloaded checkpoint reproduced the final return and AdamW step `160`.

![Before and after mean returns, checkpoint parity, and pole-angle trajectories](asset/03_before_after_eval.jpg)

![Four-frame Vulkan filmstrip of the trained PPO policy balancing until step 338 in one recorded episode](asset/04_trained_filmstrip.jpg)

## 6. Interactive Vulkan viewer

Running `tu_rl_cart_pole_ppo` with no arguments is equivalent to
`-- --train --viewer`. Use `-- --viewer-only` for the scripted PD balance
demo. During training, the viewer shows lane 0 of the training environment
between PPO updates. The window opens after the primer and initial evaluation,
before the first PPO rollout. The right panel shows rollout and collection progress,
loss, entropy, and the latest held-out return. Scheduled evaluations run
synchronously on the viewer thread, so the display can pause during evaluation.
The viewer stays open and plays back the neural policy learned in that run
after training completes. Close it to run the checkpoint check and write
figures, or to stop an unfinished run.

```sh
cargo run --release --example tu_rl_cart_pole_ppo -- --viewer-only
cargo run --release --example tu_rl_cart_pole_ppo -- --train --viewer
```

| Key | Action |
| --- | --- |
| `Space` | Pause or resume the preview and live training |
| `Right` | Advance one training batch while training is paused, or one preview step during playback |
| `R` | Reset the episode during playback |
| `M` | Toggle between the active controller and manual input during playback |
| `A` | Take manual control and push left during playback |
| `D` | Take manual control and push right during playback |

The complete interactive training run on a physical Vulkan device remains
unverified after the latest viewer and evaluation changes.

## Figures generated

| File | Contents |
| --- | --- |
| `01_untrained_filmstrip.jpg` | Four headless Vulkan frames from an untrained baseline episode |
| `02_training_history.jpg` | Held-out evaluation return and PPO composite loss over 40 rollouts |
| `03_before_after_eval.jpg` | Untrained, trained, and `.oam`-restored returns plus pole-angle traces |
| `04_trained_filmstrip.jpg` | Four headless Vulkan frames from one trained-policy episode |

## Attribution

CartPole dynamics and episode limits follow Barto, Sutton, and Anderson (1983)
and the [Farama Gymnasium CartPole-v1 specification](https://gymnasium.farama.org/environments/classic_control/cart_pole/).

## Source

[Rust example](tu_rl_cart_pole_ppo.rs) ·
[Plot helpers](plots.rs)
