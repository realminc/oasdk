//! Vulkan 2D scene renderer and interactive Viewer source for CartPole-v1.
//!
//! Styled directly from OA's dark-grey UI and plot theme tokens (`UiStyle::default()`
//! and `UiStyle::viewer_dark()`) with neutral greys and zero bluish tint.
//!
//! Donor: `oacpp/sdk/cpp/tutorials/ml/rl/tuRlCartPoleViewer.cpp`.

use oa::input::{InputEvent, InputEventKind, Key};
use oa::ml::{CategoricalActorCritic, Module, environment::Environment};
use oa::render::texture_from_rgba8_on;
use oa::ui::{PixelRect, TextLayoutConfig, Ui, UiStyle};
use oa::viewer::{ViewerLiveCapabilities, ViewerLiveSource};
use oa::{Color, Matrix, Result, Runtime, Texture};

use super::{CartPole, CartPoleConfig};

const LIVE_STEP_MS: f32 = 20.0;
const LIVE_TERMINAL_HOLD_MS: f32 = 1200.0;

/// Snapshot of one CartPole-v1 lane used for rendering and trajectory plots.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CartPoleFrameState {
	/// Horizontal cart position in meters (`[-2.4, 2.4]` valid bounds).
	pub cart_position: f32,
	/// Horizontal cart velocity in m/s.
	pub cart_velocity: f32,
	/// Pole angle from vertical in radians (`±0.2094 rad ≈ ±12°` valid bounds).
	pub pole_angle: f32,
	/// Pole angular velocity in rad/s.
	pub pole_angular_velocity: f32,
	/// Discrete action applied (`0` = push left, `1` = push right).
	pub action: i32,
	/// Completed step count in the current episode.
	pub step: u32,
	/// Episode truncation horizon (500 for CartPole-v1).
	pub max_steps: u32,
	/// True when cart position or pole angle left safe bounds.
	pub terminated: bool,
	/// True when the episode reached `max_steps`.
	pub truncated: bool,
}

/// Neutral dark-grey palette resolved from OA's `UiStyle::default()` and `UiStyle::viewer_dark()`.
struct CartPoleTheme {
	backdrop: Color,
	scene_bg: Color,
	panel_bg: Color,
	border: Color,
	rail: Color,
	center_tick: Color,
	wheel: Color,
	pivot: Color,
	bar_track: Color,
	text: Color,
	text_muted: Color,
	pole_ok: Color,
	pole_fell: Color,
	cart_active: Color,
	cart_survived: Color,
	cart_fell: Color,
	arrow: Color,
	bound_marker: Color,
}

impl CartPoleTheme {
	fn dark() -> Self {
		let plot = UiStyle::default();
		let viewer = UiStyle::viewer_dark();
		Self {
			backdrop: plot.plot_background,               // #0A0A0A
			scene_bg: Color::new_from_u32(0x141414FF),    // neutral charcoal canvas
			panel_bg: viewer.background,                  // #181818
			border: Color::new(1.0, 1.0, 1.0, 0.14),      // neutral hairline
			rail: plot.plot_border,                       // #585858
			center_tick: Color::new_from_u32(0x787878FF), // neutral grey tick
			wheel: Color::new_from_u32(0xBDBDBDFF),       // neutral light-grey wheels
			pivot: Color::new_from_u32(0x141414FF),       // neutral dark hinge
			bar_track: plot.plot_surface,                 // #202020
			text: plot.text,                              // #F5F5F5
			text_muted: Color::new_from_u32(0xA4A4A4FF),  // neutral mid-grey
			pole_ok: Color::new_from_u32(0xF0F0F0FF),     // pure neutral off-white
			pole_fell: plot.data_palette[1],              // coral-red
			cart_active: plot.data_palette[0],            // OA palette cyan-blue
			cart_survived: plot.data_palette[2],          // OA palette emerald
			cart_fell: plot.data_palette[1],              // OA palette coral-red
			arrow: plot.data_palette[4],                  // OA palette amber
			bound_marker: Color::new(1.0, 0.47, 0.35, 0.60),
		}
	}
}

/// Draw the CartPole track, cart, pole, force arrow, and telemetry bar into `ui`.
pub fn draw_cart_pole_scene(
	ui: &mut Ui<'_>,
	rect: PixelRect,
	frame: &CartPoleFrameState,
	label: &str,
) -> Result<()> {
	if rect.w < 160 || rect.h < 120 {
		return Ok(());
	}
	let theme = CartPoleTheme::dark();
	ui.rect_raw(rect, theme.scene_bg, rect, 6.0);
	ui.rect_outline_raw(rect, theme.border, 1, rect);

	let ground_y = rect.y as f32 + rect.h as f32 * 0.72;
	let rail_left = rect.x as f32 + 28.0;
	let rail_right = (rect.x + rect.w as i32) as f32 - 28.0;
	let rail_y = ground_y + 18.0;

	// Track rail and ±2.4 m termination boundary markers.
	ui.line_at(
		[rail_left, rail_y],
		[rail_right, rail_y],
		theme.rail,
		2.0,
		rect,
	)?;
	let travel = rect.w as f32 * 0.34;
	let center_x = rect.x as f32 + rect.w as f32 * 0.5;
	for sign in [-1.0_f32, 1.0_f32] {
		let bx = center_x + sign * travel;
		ui.line_at(
			[bx, rail_y - 12.0],
			[bx, rail_y + 12.0],
			theme.bound_marker,
			2.0,
			rect,
		)?;
	}
	// Center reference tick.
	ui.line_at(
		[center_x, rail_y - 7.0],
		[center_x, rail_y + 7.0],
		theme.center_tick,
		1.5,
		rect,
	)?;

	// Cart geometry.
	let cart_x = center_x + (frame.cart_position / 2.4).clamp(-1.0, 1.0) * travel;
	let cart_w = ((rect.w as f32) * 0.11).clamp(48.0, 96.0) as u32;
	let cart_h = ((rect.h as f32) * 0.075).clamp(22.0, 42.0) as u32;
	let cart = PixelRect::new(
		cart_x.round() as i32 - (cart_w as i32) / 2,
		ground_y.round() as i32 - (cart_h as i32) / 2,
		cart_w,
		cart_h,
	);
	let cart_color = if frame.terminated {
		theme.cart_fell
	} else if frame.truncated {
		theme.cart_survived
	} else {
		theme.cart_active
	};
	ui.rect_raw(cart, cart_color, rect, 4.0);
	ui.rect_outline_raw(cart, Color::new(1.0, 1.0, 1.0, 0.55), 2, rect);

	// Wheels beneath the cart.
	let wheel_y = cart.y + cart.h as i32 - 3;
	for wx in [cart.x + 8, cart.x + cart.w as i32 - 16] {
		ui.rect_raw(PixelRect::new(wx, wheel_y, 8, 8), theme.wheel, rect, 4.0);
	}

	// Thrust / push force arrow indicator on the cart side.
	let arrow_y = ground_y;
	let arrow_color = theme.arrow;
	if frame.action == 1 {
		let x0 = (cart.x + cart.w as i32) as f32 + 6.0;
		let x1 = x0 + 26.0;
		ui.line_at([x0, arrow_y], [x1, arrow_y], arrow_color, 3.0, rect)?;
		ui.line_at(
			[x1 - 7.0, arrow_y - 5.0],
			[x1, arrow_y],
			arrow_color,
			2.5,
			rect,
		)?;
		ui.line_at(
			[x1 - 7.0, arrow_y + 5.0],
			[x1, arrow_y],
			arrow_color,
			2.5,
			rect,
		)?;
	} else {
		let x0 = cart.x as f32 - 6.0;
		let x1 = x0 - 26.0;
		ui.line_at([x0, arrow_y], [x1, arrow_y], arrow_color, 3.0, rect)?;
		ui.line_at(
			[x1 + 7.0, arrow_y - 5.0],
			[x1, arrow_y],
			arrow_color,
			2.5,
			rect,
		)?;
		ui.line_at(
			[x1 + 7.0, arrow_y + 5.0],
			[x1, arrow_y],
			arrow_color,
			2.5,
			rect,
		)?;
	}

	// Subtle ±12° safe-angle guide rays from pivot.
	let pivot = [cart_x, cart.y as f32];
	let pole_len = (rect.h as f32 * 0.42).min(210.0);
	for bound in [-0.209_439_52_f32, 0.209_439_52_f32] {
		let gx = pivot[0] + bound.sin() * (pole_len * 0.82);
		let gy = pivot[1] - bound.cos() * (pole_len * 0.82);
		ui.line_at(pivot, [gx, gy], Color::new(1.0, 1.0, 1.0, 0.14), 1.5, rect)?;
	}

	// Pole shaft and hinge pivot.
	let tip = [
		pivot[0] + frame.pole_angle.sin() * pole_len,
		pivot[1] - frame.pole_angle.cos() * pole_len,
	];
	let pole_color = if frame.terminated {
		theme.pole_fell
	} else {
		theme.pole_ok
	};
	ui.line_at(pivot, tip, pole_color, 7.0, rect)?;
	ui.rect_raw(
		PixelRect::new(
			pivot[0].round() as i32 - 5,
			pivot[1].round() as i32 - 5,
			10,
			10,
		),
		theme.pivot,
		rect,
		5.0,
	);
	ui.rect_raw(
		PixelRect::new(tip[0].round() as i32 - 4, tip[1].round() as i32 - 4, 8, 8),
		arrow_color,
		rect,
		4.0,
	);

	// Header label and numeric telemetry.
	let title_cfg = TextLayoutConfig {
		size: 14.0,
		..TextLayoutConfig::default()
	};
	let sub_cfg = TextLayoutConfig {
		size: 11.5,
		..TextLayoutConfig::default()
	};
	let status = if frame.terminated {
		"fell"
	} else if frame.truncated {
		"survived"
	} else {
		"balancing"
	};
	ui.text_at(
		label,
		[rect.x as f32 + 16.0, rect.y as f32 + 26.0],
		title_cfg,
		theme.text,
		rect,
	)?;
	let telemetry = format!(
		"step {:3}/{} · x {:+.2} m · angle {:+.1} deg · push {} · {}",
		frame.step,
		frame.max_steps,
		frame.cart_position,
		frame.pole_angle.to_degrees(),
		if frame.action == 1 { "right" } else { "left" },
		status,
	);
	ui.text_at(
		&telemetry,
		[rect.x as f32 + 16.0, rect.y as f32 + 45.0],
		sub_cfg,
		theme.text_muted,
		rect,
	)?;

	// Bottom episode-progress bar.
	let bar_w = rect.w.saturating_sub(32);
	let bar_rect = PixelRect::new(rect.x + 16, rect.y + rect.h as i32 - 18, bar_w, 6);
	ui.rect_raw(bar_rect, theme.bar_track, rect, 3.0);
	let progress = if frame.max_steps == 0 {
		0.0
	} else {
		(frame.step as f32 / frame.max_steps as f32).clamp(0.0, 1.0)
	};
	let fill_w = (bar_w as f32 * progress).round() as u32;
	if fill_w > 0 {
		ui.rect_raw(
			PixelRect::new(bar_rect.x, bar_rect.y, fill_w, 6),
			cart_color,
			rect,
			3.0,
		);
	}
	Ok(())
}

/// Render one CartPole frame offscreen on the GPU and return an `oa::Texture`.
pub fn render_cart_pole_texture(
	runtime: &Runtime,
	width: u32,
	height: u32,
	frame: &CartPoleFrameState,
	label: &str,
) -> Result<Texture> {
	let mut ui = Ui::init_with_style(runtime, width, height, UiStyle::default())?;
	ui.begin_frame(0.0);
	let rect = PixelRect::new(0, 0, width, height);
	draw_cart_pole_scene(&mut ui, rect, frame, label)?;
	ui.end_frame();
	let rgba = ui.render_rgba8()?;
	ui.close()?;
	texture_from_rgba8_on(runtime, &rgba, width as usize, height as usize)
}

type TrainingFrame = (Option<CartPoleFrameState>, [String; 4]);
type TrainingTick<'runtime> = Box<dyn FnMut() -> Result<Option<TrainingFrame>> + 'runtime>;

/// Interactive `oa::Viewer` live source demonstrating a CartPole-v1 policy on GPU.
pub struct CartPoleLiveSource<'runtime> {
	runtime: &'runtime Runtime,
	policy: Option<&'runtime CategoricalActorCritic>,
	environment: CartPole<'runtime>,
	frame: CartPoleFrameState,
	return_history: Vec<f32>,
	angle_history: Vec<f32>,
	episode_index: u64,
	seed: u64,
	manual: bool,
	manual_action: i32,
	paused: bool,
	step_requested: bool,
	reset_requested: bool,
	accumulated_ms: f32,
	terminal_hold_ms: f32,
	training_tick: Option<TrainingTick<'runtime>>,
	training_lines: Option<[String; 4]>,
}

impl<'runtime> CartPoleLiveSource<'runtime> {
	/// Create a live CartPole viewer source driving a 1-lane GPU environment.
	pub fn new(
		runtime: &'runtime Runtime,
		policy: Option<&'runtime CategoricalActorCritic>,
		seed: u64,
	) -> Result<Self> {
		let mut environment = CartPole::new(
			runtime,
			CartPoleConfig {
				environments: 1,
				max_episode_steps: 500,
				seed,
				..CartPoleConfig::default()
			},
		)?;
		let event = environment.submit()?;
		environment.wait(&event)?;
		let obs = environment.observation().read_f32()?;
		let frame = CartPoleFrameState {
			cart_position: obs[0],
			cart_velocity: obs[1],
			pole_angle: obs[2],
			pole_angular_velocity: obs[3],
			action: 1,
			step: 0,
			max_steps: 500,
			terminated: false,
			truncated: false,
		};
		Ok(Self {
			runtime,
			policy,
			environment,
			frame,
			return_history: Vec::new(),
			angle_history: vec![obs[2].to_degrees()],
			episode_index: 0,
			seed,
			manual: false,
			manual_action: 1,
			paused: false,
			step_requested: false,
			reset_requested: false,
			accumulated_ms: 0.0,
			terminal_hold_ms: 0.0,
			training_tick: None,
			training_lines: None,
		})
	}

	/// Advance training at most once per viewer update and display its latest metrics.
	/// Returning `None` hands the viewer back to policy playback.
	pub fn set_training_tick(
		&mut self,
		tick: impl FnMut() -> Result<Option<TrainingFrame>> + 'runtime,
	) {
		self.training_tick = Some(Box::new(tick));
	}

	fn reset_episode(&mut self) -> Result<()> {
		self.episode_index = self.episode_index.wrapping_add(1);
		let next = CartPole::new(
			self.runtime,
			CartPoleConfig {
				environments: 1,
				max_episode_steps: 500,
				seed: self.seed.wrapping_add(self.episode_index),
				..CartPoleConfig::default()
			},
		)?;
		let mut old = std::mem::replace(&mut self.environment, next);
		old.close()?;
		let event = self.environment.submit()?;
		self.environment.wait(&event)?;
		let obs = self.environment.observation().read_f32()?;
		self.frame = CartPoleFrameState {
			cart_position: obs[0],
			cart_velocity: obs[1],
			pole_angle: obs[2],
			pole_angular_velocity: obs[3],
			action: 1,
			step: 0,
			max_steps: 500,
			terminated: false,
			truncated: false,
		};
		self.angle_history.clear();
		self.angle_history.push(obs[2].to_degrees());
		self.accumulated_ms = 0.0;
		self.terminal_hold_ms = 0.0;
		Ok(())
	}

	fn step_once(&mut self) -> Result<()> {
		if self.frame.terminated || self.frame.truncated {
			return Ok(());
		}
		let action = if self.manual {
			self.manual_action
		} else if let Some(policy) = self.policy {
			let logits = policy.forward(self.environment.observation())?;
			let values = logits.read_f32()?;
			if values.get(1).copied().unwrap_or(0.0) >= values.first().copied().unwrap_or(0.0) {
				1
			} else {
				0
			}
		} else {
			let score = 3.0 * self.frame.pole_angle
				+ 1.0 * self.frame.pole_angular_velocity
				+ 0.35 * self.frame.cart_position
				+ 0.40 * self.frame.cart_velocity;
			i32::from(score >= 0.0)
		};
		let action_matrix = Matrix::new_from_slice_on(self.runtime, [1], &[action])?;
		let transition = self.environment.step(&action_matrix)?;
		let event = self.environment.submit()?;
		self.environment.wait(&event)?;
		let obs = transition.observation().read_f32()?;
		let terminated = transition.terminated().read::<u8>()?[0] != 0;
		let truncated = transition.truncated().read::<u8>()?[0] != 0;
		self.frame = CartPoleFrameState {
			cart_position: obs[0],
			cart_velocity: obs[1],
			pole_angle: obs[2],
			pole_angular_velocity: obs[3],
			action,
			step: self.frame.step + 1,
			max_steps: 500,
			terminated,
			truncated,
		};
		self.angle_history.push(obs[2].to_degrees());
		if self.angle_history.len() > 240 {
			self.angle_history.remove(0);
		}
		if terminated || truncated {
			self.return_history.push(self.frame.step as f32);
		}
		Ok(())
	}
}

impl ViewerLiveSource for CartPoleLiveSource<'_> {
	fn capabilities(&self) -> ViewerLiveCapabilities {
		ViewerLiveCapabilities {
			receives_events: true,
			..ViewerLiveCapabilities::default()
		}
	}

	fn open(&mut self, _runtime: &Runtime) -> Result<()> {
		println!(
			"CartPole viewer: Space=pause · Right=step · R=reset · M=policy/manual · A/D=push · Q/Esc=quit"
		);
		Ok(())
	}

	fn update(&mut self, delta_ms: f32) -> Result<()> {
		if let Some(tick) = self.training_tick.as_mut() {
			if self.paused && !self.step_requested {
				return Ok(());
			}
			self.step_requested = false;
			if let Some((frame, lines)) = tick()? {
				if let Some(frame) = frame {
					self.frame = frame;
				}
				self.training_lines = Some(lines);
				return Ok(());
			}
			self.training_tick = None;
			return self.reset_episode();
		}
		if self.reset_requested {
			self.reset_requested = false;
			return self.reset_episode();
		}
		if self.step_requested {
			self.step_requested = false;
			return self.step_once();
		}
		if self.paused {
			return Ok(());
		}
		if self.frame.terminated || self.frame.truncated {
			self.terminal_hold_ms += delta_ms.clamp(0.0, 250.0);
			if self.terminal_hold_ms >= LIVE_TERMINAL_HOLD_MS {
				return self.reset_episode();
			}
			return Ok(());
		}
		self.accumulated_ms = (self.accumulated_ms + delta_ms.clamp(0.0, 250.0)).min(250.0);
		while self.accumulated_ms >= LIVE_STEP_MS {
			self.accumulated_ms -= LIVE_STEP_MS;
			self.step_once()?;
			if self.frame.terminated || self.frame.truncated {
				break;
			}
		}
		Ok(())
	}

	fn render(&mut self, ui: &mut Ui<'_>, width: u32, height: u32) -> Result<()> {
		let theme = CartPoleTheme::dark();
		let screen = PixelRect::new(0, 0, width, height);
		ui.rect_raw(screen, theme.backdrop, screen, 0.0);
		let margin = 20_i32;
		let gap = 16_i32;
		let content_w = width.saturating_sub(2 * margin as u32 + gap as u32);
		let previous_sim_w = ((width as f32) * 0.68).round() as u32;
		let panel_w = (content_w.saturating_sub(previous_sim_w) / 2)
			.max(148)
			.min(content_w / 3);
		let sim_w = content_w - panel_w;
		let sim_h = height.saturating_sub(margin as u32 * 2);
		let sim_rect = PixelRect::new(margin, margin, sim_w, sim_h);
		let mode = if self.training_tick.is_some() {
			"PPO training lane 0"
		} else if self.manual {
			"manual"
		} else if self.policy.is_some() {
			"trained PPO policy"
		} else {
			"PD balance controller"
		};
		let title = format!(
			"CartPole-v1 · episode {} · {}{}",
			self.episode_index + 1,
			mode,
			if self.paused { " · paused" } else { "" }
		);
		draw_cart_pole_scene(ui, sim_rect, &self.frame, &title)?;

		// Right-hand telemetry panel (pure neutral dark grey).
		let panel_x = margin + sim_w as i32 + gap;
		if panel_w >= 148 {
			let panel = PixelRect::new(panel_x, margin, panel_w, sim_h);
			ui.rect_raw(panel, theme.panel_bg, panel, 6.0);
			ui.rect_outline_raw(panel, theme.border, 1, panel);
			let title_cfg = TextLayoutConfig {
				size: 21.0,
				..TextLayoutConfig::default()
			};
			let body_cfg = TextLayoutConfig {
				size: 18.0,
				..TextLayoutConfig::default()
			};
			ui.text_at(
				"Live telemetry",
				[panel.x as f32 + 10.0, panel.y as f32 + 32.0],
				title_cfg,
				theme.text,
				panel,
			)?;
			let lines = [
				format!("Pos: {:+.3} m", self.frame.cart_position),
				format!("Vel: {:+.3} m/s", self.frame.cart_velocity),
				format!("Angle: {:+.2} deg", self.frame.pole_angle.to_degrees()),
				format!("Rate: {:+.3} rad/s", self.frame.pole_angular_velocity),
				format!("Episodes: {}", self.return_history.len()),
				format!(
					"Mean: {:.1}",
					if self.return_history.is_empty() {
						self.frame.step as f32
					} else {
						self.return_history.iter().sum::<f32>() / self.return_history.len() as f32
					}
				),
			];
			for (i, line) in lines.iter().enumerate() {
				ui.text_at(
					line,
					[
						panel.x as f32 + 10.0,
						panel.y as f32 + 56.0 + i as f32 * 25.0,
					],
					body_cfg,
					theme.text_muted,
					panel,
				)?;
			}
			let mut controls_y = panel.y as f32 + 224.0;
			if let Some(lines) = &self.training_lines {
				ui.text_at(
					if self.training_tick.is_some() {
						"Training"
					} else {
						"Trained"
					},
					[panel.x as f32 + 10.0, controls_y],
					title_cfg,
					theme.text,
					panel,
				)?;
				for (i, line) in lines.iter().enumerate() {
					ui.text_at(
						line,
						[panel.x as f32 + 10.0, controls_y + 29.0 + i as f32 * 25.0],
						body_cfg,
						theme.text_muted,
						panel,
					)?;
				}
				controls_y += 134.0;
			}
			ui.text_at(
				"Controls",
				[panel.x as f32 + 10.0, controls_y],
				title_cfg,
				theme.text,
				panel,
			)?;
			for (i, hint) in [
				"Space: pause",
				"Right: step",
				"R: reset",
				"M: switch mode",
				"A/D: push",
				"Q/Esc: quit",
			]
			.iter()
			.enumerate()
			{
				ui.text_at(
					hint,
					[panel.x as f32 + 10.0, controls_y + 30.0 + i as f32 * 25.0],
					body_cfg,
					theme.text_muted,
					panel,
				)?;
			}
		}
		Ok(())
	}

	fn on_event(&mut self, event: &InputEvent) -> Result<()> {
		if event.kind != InputEventKind::KeyDown {
			return Ok(());
		}
		match event.key {
			Key::Space => self.paused = !self.paused,
			Key::Right => self.step_requested = true,
			Key::R => self.reset_requested = true,
			Key::M => self.manual = !self.manual,
			Key::A => {
				self.manual = true;
				self.manual_action = 0;
			}
			Key::D => {
				self.manual = true;
				self.manual_action = 1;
			}
			_ => {}
		}
		Ok(())
	}

	fn close(&mut self) -> Result<()> {
		self.environment.close()
	}
}
