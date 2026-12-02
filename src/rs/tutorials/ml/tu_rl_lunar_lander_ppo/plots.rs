use oa::plot::{BarStyle, Figure, FigureConfig, LineStyle, Theme};
use oa::ui::UiStyle;
use oa::{Result, Runtime};
use oasdk::ml::rl::{LunarLander2dFrameState, render_lunar_lander_2d_texture};

const ACTION_LABELS: [&str; 4] = ["Nothing", "Left eng", "Main eng", "Right eng"];

fn figure(title: &str, rows: i32, cols: i32, width: u32, height: u32) -> Figure {
	Figure::new(FigureConfig {
		title: title.into(),
		rows,
		cols,
		width,
		height,
		theme: Theme::Dark,
		..FigureConfig::default()
	})
}

/// Render four 2D Lunar Lander episode frames on the GPU into a 2x2 labeled filmstrip.
pub(super) fn filmstrip_figure(
	runtime: &Runtime,
	title: &str,
	frames: &[(&str, LunarLander2dFrameState)],
) -> Result<Figure> {
	let mut fig = figure(title, 2, 2, 1280, 780);
	for (idx, (caption, frame)) in frames.iter().take(4).enumerate() {
		let row = (idx / 2) as i32;
		let col = (idx % 2) as i32;
		let tex = render_lunar_lander_2d_texture(runtime, 600, 340, frame, caption)?;
		let ax = fig.ax(row, col);
		ax.imshow(tex);
		ax.grid(false);
		ax.legend(false);
	}
	Ok(fig)
}

/// Dark-theme training history: held-out evaluation return + PPO loss & entropy.
pub(super) fn training_history_figure(
	eval_rollouts: &[f32],
	eval_returns: &[f32],
	total_loss: &[f32],
	entropies: &[f32],
) -> Figure {
	let pal = UiStyle::default().data_palette;
	let blue = pal[0];
	let green = pal[2];
	let purple = pal[3];
	let mut fig = figure("LunarLander-2D PPO training history", 1, 2, 1280, 460);

	{
		let ax = fig.ax(0, 0);
		ax.title("Held-out evaluation return (64 envs)");
		ax.x_label("PPO rollout");
		ax.y_label("Mean completed return");
		ax.plot_xy(
			eval_rollouts,
			eval_returns,
			LineStyle {
				color: green,
				label: "PPO mean return".into(),
				width: 2.5,
				..LineStyle::default()
			},
		);
		ax.grid(true);
		ax.legend(true);
	}

	{
		let rollouts: Vec<f32> = (1..=total_loss.len()).map(|i| i as f32).collect();
		let ax = fig.ax(0, 1);
		ax.title("PPO policy entropy (max ln 4 = 1.39) & loss");
		ax.x_label("PPO rollout");
		ax.y_label("Entropy (nats) / scaled loss");
		ax.plot_xy(
			&rollouts,
			entropies,
			LineStyle {
				color: purple,
				label: "Policy entropy".into(),
				width: 2.4,
				..LineStyle::default()
			},
		);
		// Normalize total loss into a comparable visual scale if very large.
		let max_loss = total_loss
			.iter()
			.copied()
			.fold(1.0_f32, |acc, v| acc.max(v.abs()));
		let scaled_loss: Vec<f32> = total_loss.iter().map(|v| v / max_loss).collect();
		ax.plot_xy(
			&rollouts,
			&scaled_loss,
			LineStyle {
				color: blue,
				label: "Normalized total loss".into(),
				width: 2.0,
				..LineStyle::default()
			},
		);
		ax.grid(true);
		ax.legend(true);
	}

	fig
}

/// Dark-theme before/after comparison: held-out mean returns + episode action usage.
pub(super) fn before_after_figure(
	before_return: f32,
	after_return: f32,
	restored_return: f32,
	trained_altitudes: &[f32],
	trained_vy: &[f32],
	action_counts: &[f32; 4],
) -> Figure {
	let pal = UiStyle::default().data_palette;
	let blue = pal[0];
	let coral = pal[1];
	let green = pal[2];
	let amber = pal[4];
	let mut fig = figure(
		"Before vs. after PPO evaluation and flight telemetry",
		1,
		3,
		1440,
		460,
	);

	{
		let ax = fig.ax(0, 0);
		ax.title("Held-out mean return (64 envs)");
		ax.y_label("Mean completed return");
		ax.bar(
			&[before_return, f32::NAN, f32::NAN],
			BarStyle {
				color: coral,
				label: "Untrained".into(),
				..BarStyle::default()
			},
		);
		ax.bar(
			&[f32::NAN, after_return, f32::NAN],
			BarStyle {
				color: blue,
				label: "Trained PPO".into(),
				..BarStyle::default()
			},
		);
		ax.bar(
			&[f32::NAN, f32::NAN, restored_return],
			BarStyle {
				color: green,
				label: "Restored .oam".into(),
				..BarStyle::default()
			},
		);
		ax.categories(&["Untrained", "Trained PPO", "Restored .oam"]);
		let min_y = before_return
			.min(after_return)
			.min(restored_return)
			.min(-20.0)
			* 1.15;
		let max_y = before_return
			.max(after_return)
			.max(restored_return)
			.max(50.0)
			* 1.15;
		ax.limits(-0.5, 2.5, min_y, max_y);
		ax.grid(true);
		ax.legend(true);
	}

	{
		let ax = fig.ax(0, 1);
		ax.title("Trained episode altitude & vertical speed");
		ax.x_label("Step (50 Hz)");
		ax.y_label("Meters / m/s");
		let steps: Vec<f32> = (0..trained_altitudes.len()).map(|i| i as f32).collect();
		ax.plot_xy(
			&steps,
			trained_altitudes,
			LineStyle {
				color: blue,
				label: "Altitude (m)".into(),
				width: 2.4,
				..LineStyle::default()
			},
		);
		ax.plot_xy(
			&steps,
			trained_vy,
			LineStyle {
				color: amber,
				label: "Vertical vel (m/s)".into(),
				width: 2.0,
				..LineStyle::default()
			},
		);
		ax.grid(true);
		ax.legend(true);
	}

	{
		let ax = fig.ax(0, 2);
		ax.title("Trained policy action mix");
		ax.y_label("Step count");
		ax.bar(
			action_counts,
			BarStyle {
				color: green,
				label: "Actions".into(),
				..BarStyle::default()
			},
		);
		ax.categories(&ACTION_LABELS);
		let max_c = action_counts.iter().copied().fold(10.0_f32, f32::max);
		ax.limits(-0.5, 3.5, 0.0, max_c * 1.18);
		ax.grid(true);
		ax.legend(false);
	}

	fig
}
