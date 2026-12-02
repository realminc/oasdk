use oa::plot::{BarStyle, Figure, FigureConfig, LineStyle, Theme};
use oa::ui::UiStyle;
use oa::{Result, Runtime};
use oasdk::ml::rl::{CartPoleFrameState, render_cart_pole_texture};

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

/// Render four CartPole episode frames on the GPU into a 2x2 labeled filmstrip.
pub(super) fn filmstrip_figure(
	runtime: &Runtime,
	title: &str,
	frames: &[(&str, CartPoleFrameState)],
) -> Result<Figure> {
	let mut fig = figure(title, 2, 2, 1280, 780);
	for (idx, (caption, frame)) in frames.iter().take(4).enumerate() {
		let row = (idx / 2) as i32;
		let col = (idx % 2) as i32;
		let tex = render_cart_pole_texture(runtime, 600, 340, frame, caption)?;
		let ax = fig.ax(row, col);
		ax.imshow(tex);
		ax.grid(false);
		ax.legend(false);
	}
	Ok(fig)
}

/// Dark-theme training history: held-out return progression + PPO loss curve.
pub(super) fn training_history_figure(
	eval_rollouts: &[f32],
	eval_returns: &[f32],
	rollout_losses: &[f32],
) -> Figure {
	let pal = UiStyle::default().data_palette;
	let blue = pal[0];
	let green = pal[2];
	let mut fig = figure("CartPole-v1 PPO training history", 1, 2, 1280, 460);

	{
		let ax = fig.ax(0, 0);
		ax.title("Held-out evaluation return");
		ax.x_label("PPO rollout");
		ax.y_label("Mean completed return");
		ax.plot_xy(
			eval_rollouts,
			eval_returns,
			LineStyle {
				color: green,
				label: "Mean return".into(),
				width: 2.5,
				..LineStyle::default()
			},
		);
		ax.grid(true);
		ax.legend(true);
	}

	{
		let rollouts: Vec<f32> = (1..=rollout_losses.len()).map(|i| i as f32).collect();
		let ax = fig.ax(0, 1);
		ax.title("PPO composite loss");
		ax.x_label("PPO rollout");
		ax.y_label("Loss");
		ax.plot_xy(
			&rollouts,
			rollout_losses,
			LineStyle {
				color: blue,
				label: "Total loss".into(),
				width: 2.5,
				..LineStyle::default()
			},
		);
		ax.grid(true);
		ax.legend(true);
	}

	fig
}

/// Dark-theme before/after comparison: mean returns bar chart + pole-angle trace.
pub(super) fn before_after_figure(
	before_return: f32,
	after_return: f32,
	restored_return: f32,
	untrained_angles_deg: &[f32],
	trained_angles_deg: &[f32],
) -> Figure {
	let pal = UiStyle::default().data_palette;
	let blue = pal[0];
	let coral = pal[1];
	let green = pal[2];
	let amber = pal[4];
	let mut fig = figure(
		"Before vs. after PPO evaluation and pole stability",
		1,
		2,
		1280,
		460,
	);

	{
		let ax = fig.ax(0, 0);
		ax.title("Held-out mean return (64 envs, 500-step horizon)");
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
		let max_y = before_return.max(after_return).max(restored_return) * 1.15;
		ax.limits(-0.5, 2.5, 0.0, max_y.max(100.0));
		ax.grid(true);
		ax.legend(true);
	}

	{
		let ax = fig.ax(0, 1);
		ax.title("Episode pole angle trajectory (degrees)");
		ax.x_label("Environment step");
		ax.y_label("Pole angle (deg)");
		let x_untrained: Vec<f32> = (0..untrained_angles_deg.len()).map(|i| i as f32).collect();
		let x_trained: Vec<f32> = (0..trained_angles_deg.len()).map(|i| i as f32).collect();
		let horizon = x_trained.len().max(x_untrained.len()).max(2) as f32;
		ax.plot_xy(
			&[0.0, horizon],
			&[12.0, 12.0],
			LineStyle {
				color: amber,
				label: "+/- 12 deg limit".into(),
				width: 1.5,
				..LineStyle::default()
			},
		);
		ax.plot_xy(
			&[0.0, horizon],
			&[-12.0, -12.0],
			LineStyle {
				color: amber,
				width: 1.5,
				..LineStyle::default()
			},
		);
		ax.plot_xy(
			&x_untrained,
			untrained_angles_deg,
			LineStyle {
				color: coral,
				label: "Untrained".into(),
				width: 2.2,
				..LineStyle::default()
			},
		);
		ax.plot_xy(
			&x_trained,
			trained_angles_deg,
			LineStyle {
				color: green,
				label: "Trained PPO".into(),
				width: 2.2,
				..LineStyle::default()
			},
		);
		ax.limits(0.0, horizon, -15.0, 15.0);
		ax.grid(true);
		ax.legend(true);
	}

	fig
}
