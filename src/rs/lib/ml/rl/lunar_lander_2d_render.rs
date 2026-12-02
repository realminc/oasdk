//! Vulkan 2D scene renderer and interactive Viewer source for 2D Lunar Lander.
//!
//! Styled directly from OA's dark-grey UI and plot theme tokens (`UiStyle::default()`
//! and `UiStyle::viewer_dark()`) with neutral greys and zero bluish tint, depicting
//! Gymnasium `LunarLander-v3`'s jagged moon terrain, centered flat helipad, twin
//! yellow flags, chamfered lunar module, articulated landing legs, and animated
//! main/side thruster plumes.

use oa::input::{InputEvent, InputEventKind, Key};
use oa::ml::{CategoricalActorCritic, Module, environment::Environment};
use oa::render::texture_from_rgba8_on;
use oa::ui::{PixelRect, TextLayoutConfig, Ui, UiStyle};
use oa::viewer::{ViewerLiveCapabilities, ViewerLiveSource};
use oa::{Color, Matrix, Result, Runtime, Texture};

use super::{
	LUNAR_LANDER_2D_OBSERVATION_SIZE, LUNAR_LANDER_2D_TERRAIN_CHUNKS, LunarLander2d,
	LunarLander2dConfig, LunarLander2dOutcome, lunar_lander_2d_action_label,
	lunar_lander_2d_terrain_heights, scripted_landing_2d_action,
};

const LIVE_STEP_MS: f32 = 20.0;
const LIVE_TERMINAL_HOLD_MS: f32 = 1500.0;

const WORLD_X_MIN: f32 = -10.0;
const WORLD_X_MAX: f32 = 10.0;
const WORLD_Y_MIN: f32 = -1.6;
const WORLD_Y_MAX: f32 = 16.4;

/// Snapshot of one 2D Lunar Lander lane used for rendering, filmstrips, and telemetry.
#[derive(Clone, Debug, PartialEq)]
pub struct LunarLander2dFrameState {
	/// World horizontal position in meters (`[-10, 10]`, helipad `[-2, 2]`).
	pub x: f32,
	/// World vertical position in meters (`0.70` when standing upright on helipad).
	pub y: f32,
	/// Horizontal velocity in m/s.
	pub vx: f32,
	/// Vertical velocity in m/s.
	pub vy: f32,
	/// Lander angle from vertical in radians (`+` = CCW, nose tilted left).
	pub angle: f32,
	/// Angular velocity in rad/s.
	pub omega: f32,
	/// True when the left landing leg is contacting the lunar surface.
	pub left_leg_contact: bool,
	/// True when the right landing leg is contacting the lunar surface.
	pub right_leg_contact: bool,
	/// Discrete action applied (`0=Nothing, 1=LeftEng, 2=MainEng, 3=RightEng`).
	pub action: i32,
	/// Completed step count in the current episode.
	pub step: u32,
	/// Episode truncation horizon.
	pub max_steps: u32,
	/// Cumulative Gymnasium-scaled episode return.
	pub episode_return: f32,
	/// Episode outcome status.
	pub outcome: LunarLander2dOutcome,
	/// True when the episode ended via landing, crash, or bounds exit.
	pub terminated: bool,
	/// True when the episode reached `max_steps`.
	pub truncated: bool,
	/// Eleven terrain heights spanning `x in [-10.0, 10.0]` (`chunks 4..=6` = flat pad).
	pub terrain_heights: [f32; LUNAR_LANDER_2D_TERRAIN_CHUNKS],
	/// Optional recent `(x, y)` world trail breadcrumbs.
	pub trail: Vec<[f32; 2]>,
}

impl Default for LunarLander2dFrameState {
	fn default() -> Self {
		Self {
			x: 0.0,
			y: 9.35,
			vx: 0.0,
			vy: 0.0,
			angle: 0.0,
			omega: 0.0,
			left_leg_contact: false,
			right_leg_contact: false,
			action: 0,
			step: 0,
			max_steps: 600,
			episode_return: 0.0,
			outcome: LunarLander2dOutcome::Flying,
			terminated: false,
			truncated: false,
			terrain_heights: lunar_lander_2d_terrain_heights(1, 0, 0),
			trail: Vec::new(),
		}
	}
}

/// Neutral dark-grey palette derived directly from `UiStyle::default()` and `UiStyle::viewer_dark()`.
struct NeutralTheme {
	backdrop: Color,
	sky: Color,
	panel: Color,
	border: Color,
	grid: Color,
	terrain_fill: Color,
	terrain_sub: Color,
	terrain_ridge: Color,
	helipad: Color,
	text: Color,
	text_muted: Color,
	bar_track: Color,
	lander_body: Color,
	lander_landed: Color,
	lander_crashed: Color,
	flag_yellow: Color,
	flame_outer: Color,
	flame_inner: Color,
	leg_idle: Color,
	leg_contact: Color,
	trail: Color,
}

impl NeutralTheme {
	fn dark() -> Self {
		let plot = UiStyle::default();
		let viewer = UiStyle::viewer_dark();
		Self {
			backdrop: plot.plot_background,                 // #0A0A0A
			sky: Color::new_from_u32(0x111111FF),           // pure neutral near-black sky
			panel: viewer.background,                       // #181818
			border: plot.plot_border,                       // #585858
			grid: Color::new_from_u32(0x262626A6),          // subtle neutral grey ticks
			terrain_fill: Color::new_from_u32(0x8B8A85FF),  // sunlit lunar regolith
			terrain_sub: Color::new_from_u32(0x5F5E5AFF),   // deeper rock shadow
			terrain_ridge: Color::new_from_u32(0xBDBCB5FF), // crisp neutral lunar ridge
			helipad: Color::new_from_u32(0xDCDCDCFF),       // bright neutral pad deck
			text: plot.text,                                // #F5F5F5
			text_muted: Color::new_from_u32(0xA4A4A4FF),    // neutral mid-grey
			bar_track: plot.plot_surface,                   // #202020
			lander_body: plot.data_palette[3],              // OA palette violet (classic Gymnasium)
			lander_landed: plot.data_palette[2],            // OA palette emerald
			lander_crashed: plot.data_palette[1],           // OA palette coral-red
			flag_yellow: plot.data_palette[4],              // OA palette amber-yellow flags
			flame_outer: plot.data_palette[1],              // OA palette coral-orange flame
			flame_inner: plot.data_palette[4],              // OA palette bright amber core
			leg_idle: Color::new_from_u32(0xB8B8B8FF),      // neutral metallic strut
			leg_contact: plot.data_palette[2],              // OA palette emerald contact
			trail: Color::new_from_u32(0x66666699),         // neutral muted flight trail
		}
	}
}

fn world_to_screen(rect: PixelRect, wx: f32, wy: f32) -> [f32; 2] {
	let u = (wx - WORLD_X_MIN) / (WORLD_X_MAX - WORLD_X_MIN);
	let v = (wy - WORLD_Y_MIN) / (WORLD_Y_MAX - WORLD_Y_MIN);
	[
		rect.x as f32 + u * rect.w as f32,
		rect.y as f32 + (1.0 - v) * rect.h as f32,
	]
}

fn body_to_screen(rect: PixelRect, frame: &LunarLander2dFrameState, lx: f32, ly: f32) -> [f32; 2] {
	let cos_a = frame.angle.cos();
	let sin_a = frame.angle.sin();
	let wx = frame.x + lx * cos_a - ly * sin_a;
	let wy = frame.y + lx * sin_a + ly * cos_a;
	world_to_screen(rect, wx, wy)
}

/// Draw the 2D Lunar Lander terrain, flags, spacecraft, legs, plumes, and HUD into `ui`.
pub fn draw_lunar_lander_2d_scene(
	ui: &mut Ui<'_>,
	rect: PixelRect,
	frame: &LunarLander2dFrameState,
	label: &str,
) -> Result<()> {
	if rect.w < 180 || rect.h < 140 {
		return Ok(());
	}
	let theme = NeutralTheme::dark();

	// Scene frame & neutral dark-grey lunar sky.
	ui.rect_raw(rect, theme.sky, rect, 6.0);
	ui.rect_outline_raw(rect, Color::new(1.0, 1.0, 1.0, 0.14), 1, rect);

	// Subtle neutral altitude reference lines & stars (zero blue tint).
	for alt in [2.0_f32, 5.0, 8.0] {
		let p0 = world_to_screen(rect, WORLD_X_MIN, alt);
		let p1 = world_to_screen(rect, WORLD_X_MAX, alt);
		ui.line_at(p0, p1, theme.grid, 1.0, rect)?;
	}
	// Deterministic neutral stars in the upper sky.
	const STARS: [(f32, f32, u32); 18] = [
		(-8.8, 10.6, 2),
		(-7.2, 8.4, 2),
		(-5.6, 10.9, 3),
		(-4.1, 7.6, 2),
		(-2.8, 9.8, 2),
		(-1.1, 11.1, 2),
		(0.9, 10.4, 2),
		(2.5, 8.9, 3),
		(4.2, 10.7, 2),
		(5.9, 7.8, 2),
		(7.4, 10.2, 2),
		(8.9, 8.6, 3),
		(-8.1, 6.1, 2),
		(-3.4, 6.4, 2),
		(3.6, 6.0, 2),
		(8.2, 5.8, 2),
		(-6.3, 9.5, 2),
		(6.6, 9.3, 2),
	];
	for &(sx, sy, sz) in &STARS {
		let p = world_to_screen(rect, sx, sy);
		let lum = if sz > 2 { 0.42 } else { 0.28 };
		ui.rect_raw(
			PixelRect::new(p[0].round() as i32, p[1].round() as i32, sz, sz),
			Color::new(lum, lum, lum, 1.0),
			rect,
			1.0,
		);
	}

	// Filled jagged lunar terrain using GPU antialiased band shading.
	let y_lo = [WORLD_Y_MIN; LUNAR_LANDER_2D_TERRAIN_CHUNKS];
	ui.plot_band_at(
		&y_lo,
		&frame.terrain_heights,
		rect,
		WORLD_Y_MIN,
		WORLD_Y_MAX,
		theme.terrain_fill,
	)?;
	// Deeper subterranean shadow contour for depth without leaving neutral greys.
	let sub_hi: [f32; LUNAR_LANDER_2D_TERRAIN_CHUNKS] =
		std::array::from_fn(|i| (frame.terrain_heights[i] - 0.65).max(WORLD_Y_MIN));
	ui.plot_band_at(
		&y_lo,
		&sub_hi,
		rect,
		WORLD_Y_MIN,
		WORLD_Y_MAX,
		theme.terrain_sub,
	)?;

	// Crisp lunar mountain ridge polyline.
	for i in 0..(LUNAR_LANDER_2D_TERRAIN_CHUNKS - 1) {
		let x0 = WORLD_X_MIN + (i as f32) * 2.0;
		let x1 = x0 + 2.0;
		let p0 = world_to_screen(rect, x0, frame.terrain_heights[i]);
		let p1 = world_to_screen(rect, x1, frame.terrain_heights[i + 1]);
		ui.line_at(p0, p1, theme.terrain_ridge, 2.0, rect)?;
	}

	// Flat helipad deck highlight (x in [-2.0, 2.0], y = 0.0) and twin yellow flags.
	let pad_l = world_to_screen(rect, -2.0, 0.0);
	let pad_r = world_to_screen(rect, 2.0, 0.0);
	ui.line_at(pad_l, pad_r, theme.helipad, 3.5, rect)?;

	// Subtle vertical target guide at x = 0.
	let guide_bot = world_to_screen(rect, 0.0, 0.0);
	let guide_top = world_to_screen(rect, 0.0, 2.2);
	ui.line_at(guide_bot, guide_top, theme.grid, 1.2, rect)?;

	// Classic Gymnasium twin yellow flags flanking the landing pad.
	for &fx in &[-2.0_f32, 2.0_f32] {
		let base = world_to_screen(rect, fx, 0.0);
		let top = world_to_screen(rect, fx, 1.55);
		ui.line_at(base, top, theme.helipad, 2.0, rect)?;
		// Triangular pennant filled with horizontal strokes.
		let dir = if fx < 0.0 { 1.0 } else { -1.0 };
		let flag_w = 0.72 * dir;
		let rows = 5;
		for r in 0..rows {
			let t = r as f32 / (rows - 1) as f32;
			let y_row = 1.50 - t * 0.42;
			let w_row = flag_w * (1.0 - (t - 0.5).abs() * 1.8).max(0.18);
			let a = world_to_screen(rect, fx, y_row);
			let b = world_to_screen(rect, fx + w_row, y_row);
			ui.line_at(a, b, theme.flag_yellow, 2.4, rect)?;
		}
	}

	// Optional flight trajectory breadcrumb trail.
	if frame.trail.len() >= 2 {
		for pair in frame.trail.windows(2) {
			let p0 = world_to_screen(rect, pair[0][0], pair[0][1]);
			let p1 = world_to_screen(rect, pair[1][0], pair[1][1]);
			ui.line_at(p0, p1, theme.trail, 1.6, rect)?;
		}
	}

	// Engine thruster plumes (drawn behind lander hull).
	let flicker = if frame.step.is_multiple_of(2) {
		1.0
	} else {
		0.84
	};
	if !frame.terminated && frame.action == 2 {
		// Main engine exhaust cone below nozzle.
		let outer_len = 1.15 * flicker;
		let inner_len = 0.68 * flicker;
		for &(dx, len, width, color) in &[
			(-0.18_f32, outer_len * 0.82, 3.2_f32, theme.flame_outer),
			(0.18, outer_len * 0.82, 3.2, theme.flame_outer),
			(0.0, outer_len, 6.0, theme.flame_outer),
			(0.0, inner_len, 3.6, theme.flame_inner),
		] {
			let p0 = body_to_screen(rect, frame, dx * 0.6, -0.44);
			let p1 = body_to_screen(rect, frame, dx, -0.44 - len);
			ui.line_at(p0, p1, color, width, rect)?;
		}
	} else if !frame.terminated && frame.action == 1 {
		// Left orientation engine firing outward to the left.
		let p0 = body_to_screen(rect, frame, -0.46, 0.24);
		let p1 = body_to_screen(rect, frame, -0.46 - 0.72 * flicker, 0.24);
		let p2 = body_to_screen(rect, frame, -0.46 - 0.42 * flicker, 0.24);
		ui.line_at(p0, p1, theme.flame_outer, 4.2, rect)?;
		ui.line_at(p0, p2, theme.flame_inner, 2.2, rect)?;
	} else if !frame.terminated && frame.action == 3 {
		// Right orientation engine firing outward to the right.
		let p0 = body_to_screen(rect, frame, 0.46, 0.24);
		let p1 = body_to_screen(rect, frame, 0.46 + 0.72 * flicker, 0.24);
		let p2 = body_to_screen(rect, frame, 0.46 + 0.42 * flicker, 0.24);
		ui.line_at(p0, p1, theme.flame_outer, 4.2, rect)?;
		ui.line_at(p0, p2, theme.flame_inner, 2.2, rect)?;
	}

	// Articulated landing legs (matching physics foot points ±0.68, -0.70).
	let left_leg_color = if frame.left_leg_contact {
		theme.leg_contact
	} else {
		theme.leg_idle
	};
	let right_leg_color = if frame.right_leg_contact {
		theme.leg_contact
	} else {
		theme.leg_idle
	};
	for &(sign, color) in &[(-1.0_f32, left_leg_color), (1.0_f32, right_leg_color)] {
		let hip = body_to_screen(rect, frame, sign * 0.42, -0.14);
		let brace = body_to_screen(rect, frame, sign * 0.26, -0.38);
		let foot = body_to_screen(rect, frame, sign * 0.68, -0.70);
		let pad_a = body_to_screen(rect, frame, sign * 0.56, -0.70);
		let pad_b = body_to_screen(rect, frame, sign * 0.80, -0.70);
		ui.line_at(hip, foot, color, 2.8, rect)?;
		ui.line_at(brace, foot, color, 2.0, rect)?;
		ui.line_at(pad_a, pad_b, color, 3.6, rect)?;
	}

	// Main engine bell beneath hull.
	let noz_tl = body_to_screen(rect, frame, -0.18, -0.36);
	let noz_tr = body_to_screen(rect, frame, 0.18, -0.36);
	let noz_bl = body_to_screen(rect, frame, -0.26, -0.50);
	let noz_br = body_to_screen(rect, frame, 0.26, -0.50);
	let noz_mid_l = body_to_screen(rect, frame, -0.22, -0.43);
	let noz_mid_r = body_to_screen(rect, frame, 0.22, -0.43);
	ui.line_at(noz_mid_l, noz_mid_r, theme.border, 5.0, rect)?;
	ui.line_at(noz_tl, noz_bl, theme.leg_idle, 1.8, rect)?;
	ui.line_at(noz_tr, noz_br, theme.leg_idle, 1.8, rect)?;
	ui.line_at(noz_bl, noz_br, theme.leg_idle, 1.8, rect)?;

	// Angular ascent cabin above a broad descent stage.
	let hull_color = match frame.outcome {
		LunarLander2dOutcome::Landed => theme.lander_landed,
		LunarLander2dOutcome::Crashed | LunarLander2dOutcome::OutOfBounds => theme.lander_crashed,
		LunarLander2dOutcome::Flying | LunarLander2dOutcome::Timeout => theme.lander_body,
	};
	let px_per_m = (rect.h as f32) / (WORLD_Y_MAX - WORLD_Y_MIN);
	let scan_w = (px_per_m * 0.14).clamp(2.5, 9.0);
	const HULL_BANDS: [(f32, f32); 9] = [
		(0.42, 0.21),
		(0.32, 0.34),
		(0.22, 0.35),
		(0.11, 0.35),
		(0.00, 0.50),
		(-0.09, 0.50),
		(-0.18, 0.50),
		(-0.27, 0.50),
		(-0.36, 0.50),
	];
	let descent_color = Color::new_from_u32(0xBE9758FF);
	for &(ly, half_w) in &HULL_BANDS {
		let a = body_to_screen(rect, frame, -half_w, ly);
		let b = body_to_screen(rect, frame, half_w, ly);
		let color = if ly <= 0.0 { descent_color } else { hull_color };
		ui.line_at(a, b, color, scan_w, rect)?;
	}
	// Outline the angular cabin and descent stage.
	const HULL_POLY: [(f32, f32); 10] = [
		(-0.23, 0.46),
		(0.23, 0.46),
		(0.36, 0.31),
		(0.36, 0.02),
		(0.50, 0.02),
		(0.50, -0.38),
		(-0.50, -0.38),
		(-0.50, 0.02),
		(-0.36, 0.02),
		(-0.36, 0.31),
	];
	let outline_color = Color::new(0.95, 0.95, 0.95, 0.85);
	for i in 0..HULL_POLY.len() {
		let (x0, y0) = HULL_POLY[i];
		let (x1, y1) = HULL_POLY[(i + 1) % HULL_POLY.len()];
		ui.line_at(
			body_to_screen(rect, frame, x0, y0),
			body_to_screen(rect, frame, x1, y1),
			outline_color,
			2.0,
			rect,
		)?;
	}
	// Paired forward windows and the seam between the two stages.
	for side in [-1.0, 1.0] {
		ui.line_at(
			body_to_screen(rect, frame, side * 0.08, 0.19),
			body_to_screen(rect, frame, side * 0.22, 0.25),
			theme.sky,
			(px_per_m * 0.12).clamp(2.0, 7.0),
			rect,
		)?;
	}
	ui.line_at(
		body_to_screen(rect, frame, -0.50, 0.02),
		body_to_screen(rect, frame, 0.50, 0.02),
		outline_color,
		1.5,
		rect,
	)?;

	// Header title and telemetry bar.
	let title_cfg = TextLayoutConfig {
		size: 14.0,
		..TextLayoutConfig::default()
	};
	let sub_cfg = TextLayoutConfig {
		size: 11.5,
		..TextLayoutConfig::default()
	};
	ui.text_at(
		label,
		[rect.x as f32 + 16.0, rect.y as f32 + 24.0],
		title_cfg,
		theme.text,
		rect,
	)?;
	let telemetry = format!(
		"step {:3}/{} · x {:+.2} · alt {:.2} m · vy {:+.2} · tilt {:+.1} deg · {} · ret {:+.1}",
		frame.step,
		frame.max_steps,
		frame.x,
		(frame.y - 0.70).max(0.0),
		frame.vy,
		frame.angle.to_degrees(),
		frame.outcome.label(),
		frame.episode_return,
	);
	ui.text_at(
		&telemetry,
		[rect.x as f32 + 16.0, rect.y as f32 + 43.0],
		sub_cfg,
		theme.text_muted,
		rect,
	)?;

	// Bottom episode progress bar.
	let bar_w = rect.w.saturating_sub(32);
	let bar_rect = PixelRect::new(rect.x + 16, rect.y + rect.h as i32 - 16, bar_w, 5);
	ui.rect_raw(bar_rect, theme.bar_track, rect, 2.5);
	let progress = if frame.max_steps == 0 {
		0.0
	} else {
		(frame.step as f32 / frame.max_steps as f32).clamp(0.0, 1.0)
	};
	let fill_w = (bar_w as f32 * progress).round() as u32;
	if fill_w > 0 {
		ui.rect_raw(
			PixelRect::new(bar_rect.x, bar_rect.y, fill_w, 5),
			hull_color,
			rect,
			2.5,
		);
	}
	Ok(())
}

/// Render one 2D Lunar Lander frame offscreen on the GPU and return an `oa::Texture`.
pub fn render_lunar_lander_2d_texture(
	runtime: &Runtime,
	width: u32,
	height: u32,
	frame: &LunarLander2dFrameState,
	label: &str,
) -> Result<Texture> {
	let mut ui = Ui::init_with_style(runtime, width, height, UiStyle::default())?;
	ui.begin_frame(0.0);
	let rect = PixelRect::new(0, 0, width, height);
	draw_lunar_lander_2d_scene(&mut ui, rect, frame, label)?;
	ui.end_frame();
	let rgba = ui.render_rgba8()?;
	ui.close()?;
	texture_from_rgba8_on(runtime, &rgba, width as usize, height as usize)
}

type TrainingFrame = (Option<LunarLander2dFrameState>, [String; 4]);
type TrainingTick<'runtime> = Box<dyn FnMut() -> Result<Option<TrainingFrame>> + 'runtime>;

/// Interactive `oa::Viewer` live source demonstrating 2D Lunar Lander on GPU.
pub struct LunarLander2dLiveSource<'runtime> {
	runtime: &'runtime Runtime,
	policy: Option<&'runtime CategoricalActorCritic>,
	environment: LunarLander2d<'runtime>,
	frame: LunarLander2dFrameState,
	return_history: Vec<f32>,
	safe_landings: u32,
	episode_index: u64,
	seed: u64,
	manual: bool,
	key_main: bool,
	key_left: bool,
	key_right: bool,
	paused: bool,
	step_requested: bool,
	reset_requested: bool,
	accumulated_ms: f32,
	terminal_hold_ms: f32,
	training_tick: Option<TrainingTick<'runtime>>,
	training_lines: Option<[String; 4]>,
}

impl<'runtime> LunarLander2dLiveSource<'runtime> {
	/// Create a live 2D Lunar Lander viewer source driving a 1-lane GPU environment.
	pub fn new(
		runtime: &'runtime Runtime,
		policy: Option<&'runtime CategoricalActorCritic>,
		seed: u64,
	) -> Result<Self> {
		let mut environment = LunarLander2d::new(
			runtime,
			LunarLander2dConfig {
				environments: 1,
				seed,
				..LunarLander2dConfig::default()
			},
		)?;
		let event = environment.submit()?;
		environment.wait(&event)?;
		let frame = read_lane0_frame(&environment, seed, 0, 0, 0, false, false, Vec::new())?;
		Ok(Self {
			runtime,
			policy,
			environment,
			frame,
			return_history: Vec::new(),
			safe_landings: 0,
			episode_index: 0,
			seed,
			manual: false,
			key_main: false,
			key_left: false,
			key_right: false,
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
		let next_seed = self.seed.wrapping_add(self.episode_index);
		let next = LunarLander2d::new(
			self.runtime,
			LunarLander2dConfig {
				environments: 1,
				seed: next_seed,
				..LunarLander2dConfig::default()
			},
		)?;
		let mut old = std::mem::replace(&mut self.environment, next);
		old.close()?;
		let event = self.environment.submit()?;
		self.environment.wait(&event)?;
		self.frame = read_lane0_frame(
			&self.environment,
			next_seed,
			0,
			0,
			0,
			false,
			false,
			Vec::new(),
		)?;
		self.accumulated_ms = 0.0;
		self.terminal_hold_ms = 0.0;
		Ok(())
	}

	fn current_manual_action(&self) -> i32 {
		if self.key_main {
			2
		} else if self.key_left && !self.key_right {
			3 // Right RCS fires -> tilts nose LEFT & accelerates LEFT
		} else if self.key_right && !self.key_left {
			1 // Left RCS fires -> tilts nose RIGHT & accelerates RIGHT
		} else {
			0
		}
	}

	fn step_once(&mut self) -> Result<()> {
		if self.frame.terminated || self.frame.truncated {
			return Ok(());
		}
		let action = if self.manual {
			self.current_manual_action()
		} else if let Some(policy) = self.policy {
			let logits = policy.forward(self.environment.observation())?.read_f32()?;
			argmax_action(&logits)
		} else {
			let obs_vec = self.environment.observation().read_f32()?;
			let mut obs = [0.0_f32; LUNAR_LANDER_2D_OBSERVATION_SIZE];
			obs.copy_from_slice(&obs_vec[..LUNAR_LANDER_2D_OBSERVATION_SIZE]);
			scripted_landing_2d_action(&obs)
		};

		let action_matrix = Matrix::new_from_slice_on(self.runtime, [1], &[action])?;
		let transition = self.environment.step(&action_matrix)?;
		let event = self.environment.submit()?;
		self.environment.wait(&event)?;
		let terminated = transition.terminated().read::<u8>()?[0] != 0;
		let truncated = transition.truncated().read::<u8>()?[0] != 0;

		let mut trail = std::mem::take(&mut self.frame.trail);
		if self.frame.step.is_multiple_of(3) {
			trail.push([self.frame.x, self.frame.y]);
			if trail.len() > 120 {
				trail.remove(0);
			}
		}

		let cur_seed = self.seed.wrapping_add(self.episode_index);
		self.frame = read_lane0_frame(
			&self.environment,
			cur_seed,
			0,
			action,
			self.frame.step + 1,
			terminated,
			truncated,
			trail,
		)?;
		if terminated || truncated {
			self.return_history.push(self.frame.episode_return);
			if self.frame.outcome == LunarLander2dOutcome::Landed {
				self.safe_landings += 1;
			}
		}
		Ok(())
	}
}

impl ViewerLiveSource for LunarLander2dLiveSource<'_> {
	fn capabilities(&self) -> ViewerLiveCapabilities {
		ViewerLiveCapabilities {
			receives_events: true,
			..ViewerLiveCapabilities::default()
		}
	}

	fn open(&mut self, _runtime: &Runtime) -> Result<()> {
		println!(
			"Lunar Lander 2D viewer: Space=pause · N=step · R=reset · M=policy/manual · W/A/D or Arrows=thrust · Q/Esc=quit"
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
		let theme = NeutralTheme::dark();
		let screen = PixelRect::new(0, 0, width, height);
		ui.rect_raw(screen, theme.backdrop, screen, 0.0);

		let margin = 18_i32;
		let gap = 14_i32;
		let content_w = width.saturating_sub(2 * margin as u32 + gap as u32);
		let previous_sim_w = ((width as f32) * 0.70).round() as u32;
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
			"PD landing controller"
		};
		let title = format!(
			"LunarLander-2D · episode {} · {}{}",
			self.episode_index + 1,
			mode,
			if self.paused { " · paused" } else { "" }
		);
		draw_lunar_lander_2d_scene(ui, sim_rect, &self.frame, &title)?;

		// Right-hand neutral dark-grey telemetry panel.
		let panel_x = margin + sim_w as i32 + gap;
		if panel_w >= 148 {
			let panel = PixelRect::new(panel_x, margin, panel_w, sim_h);
			ui.rect_raw(panel, theme.panel, panel, 6.0);
			ui.rect_outline_raw(panel, Color::new(1.0, 1.0, 1.0, 0.14), 1, panel);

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
			let mean_return = if self.return_history.is_empty() {
				self.frame.episode_return
			} else {
				self.return_history.iter().sum::<f32>() / self.return_history.len() as f32
			};
			let legs = format!(
				"L:{}  R:{}",
				if self.frame.left_leg_contact {
					"ON"
				} else {
					"--"
				},
				if self.frame.right_leg_contact {
					"ON"
				} else {
					"--"
				}
			);
			let lines = [
				format!("X: {:+.2} m", self.frame.x),
				format!("Alt: {:.2} m", (self.frame.y - 0.70).max(0.0)),
				format!("VX: {:+.2} m/s", self.frame.vx),
				format!("VY: {:+.2} m/s", self.frame.vy),
				format!("Tilt: {:+.1} deg", self.frame.angle.to_degrees()),
				format!("Legs: {legs}"),
				format!(
					"Action: {}",
					lunar_lander_2d_action_label(self.frame.action)
				),
				format!("Return: {:+.1}", self.frame.episode_return),
				format!(
					"Landed: {}/{}",
					self.safe_landings,
					self.return_history.len()
				),
				format!("Mean: {:+.1}", mean_return),
			];
			for (i, line) in lines.iter().enumerate() {
				ui.text_at(
					line,
					[
						panel.x as f32 + 10.0,
						panel.y as f32 + 54.0 + i as f32 * 25.0,
					],
					body_cfg,
					theme.text_muted,
					panel,
				)?;
			}

			let mut ctrl_y = panel.y as f32 + 316.0;
			if let Some(lines) = &self.training_lines {
				ui.text_at(
					if self.training_tick.is_some() {
						"Training"
					} else {
						"Trained"
					},
					[panel.x as f32 + 10.0, ctrl_y],
					title_cfg,
					theme.text,
					panel,
				)?;
				for (i, line) in lines.iter().enumerate() {
					ui.text_at(
						line,
						[panel.x as f32 + 10.0, ctrl_y + 29.0 + i as f32 * 25.0],
						body_cfg,
						theme.text_muted,
						panel,
					)?;
				}
				ctrl_y += 134.0;
			}
			ui.text_at(
				"Controls",
				[panel.x as f32 + 10.0, ctrl_y],
				title_cfg,
				theme.text,
				panel,
			)?;
			for (i, hint) in [
				"Space: pause",
				"N: step",
				"R: new terrain",
				"M: switch mode",
				"W/Up: thrust",
				"A/Left: tilt left",
				"D/Right: tilt right",
				"Q/Esc: quit",
			]
			.iter()
			.enumerate()
			{
				ui.text_at(
					hint,
					[panel.x as f32 + 10.0, ctrl_y + 30.0 + i as f32 * 25.0],
					body_cfg,
					theme.text_muted,
					panel,
				)?;
			}
		}
		Ok(())
	}

	fn on_event(&mut self, event: &InputEvent) -> Result<()> {
		match event.kind {
			InputEventKind::KeyDown => match event.key {
				Key::Space => self.paused = !self.paused,
				Key::N => self.step_requested = true,
				Key::R => self.reset_requested = true,
				Key::M => self.manual = !self.manual,
				Key::W | Key::Up => {
					self.manual = true;
					self.key_main = true;
				}
				Key::A | Key::Left => {
					self.manual = true;
					self.key_left = true;
				}
				Key::D | Key::Right => {
					self.manual = true;
					self.key_right = true;
				}
				_ => {}
			},
			InputEventKind::KeyUp => match event.key {
				Key::W | Key::Up => self.key_main = false,
				Key::A | Key::Left => self.key_left = false,
				Key::D | Key::Right => self.key_right = false,
				_ => {}
			},
			_ => {}
		}
		Ok(())
	}

	fn close(&mut self) -> Result<()> {
		self.environment.close()
	}
}

/// Read lane 0 from a quiescent 1-lane `LunarLander2d` environment into a render frame.
#[allow(clippy::too_many_arguments)]
pub fn read_lane0_frame(
	environment: &LunarLander2d<'_>,
	seed: u64,
	episode: u32,
	action: i32,
	step: u32,
	terminated: bool,
	truncated: bool,
	trail: Vec<[f32; 2]>,
) -> Result<LunarLander2dFrameState> {
	let phys = environment.physics().read_f32()?;
	Ok(LunarLander2dFrameState {
		x: phys[0],
		y: phys[1],
		vx: phys[2],
		vy: phys[3],
		angle: phys[4],
		omega: phys[5],
		left_leg_contact: phys[6] > 0.5,
		right_leg_contact: phys[7] > 0.5,
		action,
		step,
		max_steps: environment.config().max_episode_steps,
		episode_return: phys[10],
		outcome: LunarLander2dOutcome::from_code(phys[11]),
		terminated,
		truncated,
		terrain_heights: lunar_lander_2d_terrain_heights(seed, 0, episode),
		trail,
	})
}

fn argmax_action(logits: &[f32]) -> i32 {
	logits
		.iter()
		.take(4)
		.enumerate()
		.max_by(|(_, a), (_, b)| a.total_cmp(b))
		.map(|(idx, _)| idx as i32)
		.unwrap_or(0)
}
