# Train a 2D Lunar Lander with PPO in Rust

This tutorial uses the SDK's `LunarLander2d` environment and a categorical
actor-critic network. The lander and its terrain are rendered in a 2D
SDL3/Vulkan viewer. The default run trains a fresh neural policy with PPO and shows lane 0
of the training environment. The viewer-only demo uses a scripted landing
controller.

## Run in Rust

From the SDK repository root, choose the mode you want.

```sh
# Train with the viewer and play back the resulting neural policy (default).
cargo run --release --example tu_rl_lunar_lander_ppo

# Train headlessly and write the tutorial figures.
cargo run --release --example tu_rl_lunar_lander_ppo -- --train

# Open the scripted flight demo immediately.
cargo run --release --example tu_rl_lunar_lander_ppo -- --viewer-only
```

With no flags, the example behaves as `--train --viewer`. The window opens
after the initial evaluation, before the first PPO rollout. The right panel
shows collection progress, PPO loss, entropy, and the latest held-out return.
Each live collection batch contains eight steps. Scheduled evaluations can
pause the display while they run on the viewer thread.

After training, the window stays open for playback of the learned policy.
Close it to verify the checkpoint and generate figures, or to stop an
unfinished run. Use `--rollouts N` to change the training budget,
`--output DIR` to choose a figure directory, and `--skip-plots` to skip
figure generation, and `--device-index N` to select an enumerated Vulkan
device explicitly. Combine these options with `--train --viewer` for live
training.

## Environment and PPO

Each GPU lane observes horizontal and vertical position and velocity, tilt,
angular rate, and two landing-leg contact flags. The four discrete actions
are coast, left orientation engine, main engine, and right orientation engine.
The environment uses seeded terrain with a flat landing pad, applies a
600-step time limit, and tracks landing, crash, and out-of-bounds outcomes.
The view covers the upper arena boundary at 15.5 m. The reward adds 200
for a settled landing on the pad and 50 off the pad. It subtracts 250 for
leaving the arena and 100 for crashing or timing out, in addition to
the step shaping and fuel cost.
The observation and action layout follows the Gymnasium task, with OA's own
dynamics and reward implementation.
[Gymnasium Lunar Lander](https://gymnasium.farama.org/environments/box2d/lunar_lander/)

The actor and critic each use two 64-wide hidden layers. During training, the
actor samples actions for 64 parallel lanes over 128 steps per rollout.
Finished lanes reset in place. The trainer computes generalized advantage
estimates from the retained transitions and applies four PPO update epochs
with AdamW and a reward discount of 0.995. The default 300 rollouts collect
2,457,600 transitions. The tutorial
evaluates a greedy policy at initialization, every 20 rollouts, and at the end,
using a fixed evaluation seed and a 600-step horizon.

The tutorial saves model parameters and AdamW state to a temporary `.oam`
checkpoint, reloads them into a fresh model and optimizer, and checks that
the mean completed return agrees within `1e-4` and that the optimizer step
count matches. It then removes the temporary file. The optional viewer
borrows the trained model from the same run.

## Verification

The earlier 100-rollout configuration could learn to climb out of the arena.
The current recipe penalizes escapes more heavily, rewards a settled pad
landing more strongly, and gives later rewards more weight in the PPO targets.

A 60-rollout software Vulkan run improved mean completed return from
−434.80 to −374.38 over 491,520 transitions. Checkpoint reload reproduced
−374.38 and AdamW step 240. The filmstrip episode still climbed to the ceiling
and terminated out of bounds. A separate dense ascent-penalty experiment
also escaped and scored worse at rollout 60. The 300-rollout verification
run ended after the rollout-80 evaluation, so reliable landing performance
remains unverified.

## Viewer controls

Manual flight and terrain reset apply during playback.

| Key | Action |
| --- | --- |
| `Space` | Pause or resume training or playback |
| `N` | Advance a training batch while paused, or advance one step during playback |
| `R` | Restart the episode with the next terrain seed |
| `M` | Toggle manual control and the active controller |
| `W` / `Up` | Take manual control and fire the main engine |
| `A` / `Left` | Take manual control and fire the left orientation engine |
| `D` / `Right` | Take manual control and fire the right orientation engine |
| `Q` / `Esc` | Close the viewer |

## Figures generated

The default output directory is `var/tutorials/rl_lunar_lander_ppo/rust/`.
The checked-in 2D figures come from the 60-rollout run above.

![Lunar Lander 2D under the freshly initialized actor](asset/01_untrained_filmstrip.jpg)

![Lunar Lander 2D PPO smoke-run metrics](asset/02_training_history.jpg)

![Lunar Lander 2D evaluation, reload, and flight telemetry](asset/03_before_after_eval.jpg)

![Lunar Lander 2D flight under the policy after training](asset/04_trained_filmstrip.jpg)

| File | Contents |
| --- | --- |
| `01_untrained_filmstrip.jpg` | Greedy flight with the freshly initialized actor |
| `02_training_history.jpg` | Held-out return, PPO loss, and policy entropy |
| `03_before_after_eval.jpg` | Baseline, trained, and restored returns with descent telemetry and action counts |
| `04_trained_filmstrip.jpg` | A greedy episode selected from eight deterministic demo seeds, preferring a landing when available |

[Rust example](tu_rl_lunar_lander_ppo.rs) ·
[Plot helpers](plots.rs)
