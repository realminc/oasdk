//! Vulkan 3D scene renderer and interactive Viewer source for Lunar Lander 3D.
//!
//! Donor: `oacpp/sdk/cpp/tutorials/ml/rl/lunarLander3d/lunarLander3dRender.{h,cpp}`
//! and `lunarLander3dViewerSource.{h,cpp}`.

use oa::core::transform::Transform;
use oa::core::vlm::{DQuat, DVec3, Quat, Vec2, Vec3, Vec4};
use oa::input::{InputEvent, InputEventKind, Key};
use oa::ml::{CategoricalActorCritic, Module};
use oa::render::{
	Camera, MeshData, MeshVertex, RenderFrame, Renderer, RendererConfig, Scene, SceneMesh,
	SceneMeshId, SceneNode, SceneNodeId, compile_scene, create_cube, texture_from_rgba8_on,
};
use oa::ui::{PixelRect, TextLayoutConfig, Ui};
use oa::viewer::{ViewerLiveCapabilities, ViewerLiveSource};
use oa::{Color, Error, Matrix, Result, Runtime, Texture};

use super::{
	LUNAR_OBSERVATION_SIZE, LunarAction, LunarEndReason, LunarEpisodeManifest, LunarLander3dConfig,
	LunarLander3dState, LunarScalarEnvironment, LunarSupportSphere, LunarTerrain,
	scripted_landing_action,
};

const TERRAIN_MESH_ID: SceneMeshId = SceneMeshId(1);
const HULL_MESH_ID: SceneMeshId = SceneMeshId(2);
const LEG_MESH_ID: SceneMeshId = SceneMeshId(3);
const FOOT_MESH_ID: SceneMeshId = SceneMeshId(4);
const PLUME_MESH_ID: SceneMeshId = SceneMeshId(5);

const TERRAIN_NODE_ID: SceneNodeId = SceneNodeId(1);
const LANDER_ROOT_NODE_ID: SceneNodeId = SceneNodeId(2);
const PLUME_NODE_ID: SceneNodeId = SceneNodeId(3);
const FIRST_LANDER_PART_NODE_ID: u64 = 10;

const LIVE_BASE_SEED: u64 = 0x4f41_4c55_4e41_5233;
const LIVE_MAX_ACCUMULATED_MS: f32 = 250.0;
const LIVE_TERMINAL_HOLD_MS: f32 = 2000.0;

/// Configuration for headless or live 3D Vulkan rendering of Lunar Lander 3D.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LunarLander3dRenderConfig {
	/// Color target width in pixels.
	pub width: u32,
	/// Color target height in pixels.
	pub height: u32,
	/// Number of simultaneously retained target ring slots (1..=4).
	pub target_slot_count: u32,
	/// Background clear color (linear RGBA).
	pub clear_color: Color,
}

impl Default for LunarLander3dRenderConfig {
	fn default() -> Self {
		Self {
			width: 960,
			height: 540,
			target_slot_count: 3,
			clear_color: Color::new(0.02, 0.03, 0.05, 1.0),
		}
	}
}

/// Reusable Vulkan 3D scene renderer over `oa::render::Renderer`.
pub struct LunarLander3dRenderSession<'runtime> {
	config: LunarLander3dRenderConfig,
	scene: Scene,
	renderer: Renderer<'runtime>,
}

impl<'runtime> LunarLander3dRenderSession<'runtime> {
	/// Create a 3D Vulkan render session for one Lunar Lander terrain and body layout.
	pub fn new(
		runtime: &'runtime Runtime,
		lander_config: &LunarLander3dConfig,
		terrain: &LunarTerrain,
		render_config: LunarLander3dRenderConfig,
	) -> Result<Self> {
		lander_config.validate()?;
		if lander_config.terrain != terrain.config() {
			return Err(Error::invalid_argument(
				"LunarLander3d renderer terrain config does not match lander config",
			));
		}
		if render_config.width == 0 || render_config.height == 0 {
			return Err(Error::invalid_argument(
				"LunarLander3d renderer requires non-zero dimensions",
			));
		}

		let terrain_mesh = build_terrain_mesh(terrain)?;
		let mut scene = Scene::default();
		scene.meshes.push(SceneMesh {
			id: TERRAIN_MESH_ID,
			name: "terrain".to_owned(),
			data: terrain_mesh,
		});
		scene.meshes.push(SceneMesh {
			id: HULL_MESH_ID,
			name: "lander hull cube".to_owned(),
			data: colored_cube(Vec4 {
				x: 0.08,
				y: 0.62,
				z: 0.96,
				w: 1.0,
			})?,
		});
		scene.meshes.push(SceneMesh {
			id: LEG_MESH_ID,
			name: "lander leg cube".to_owned(),
			data: colored_cube(Vec4 {
				x: 0.24,
				y: 0.42,
				z: 0.58,
				w: 1.0,
			})?,
		});
		scene.meshes.push(SceneMesh {
			id: FOOT_MESH_ID,
			name: "lander foot cube".to_owned(),
			data: colored_cube(Vec4 {
				x: 0.82,
				y: 0.90,
				z: 0.96,
				w: 1.0,
			})?,
		});
		scene.meshes.push(SceneMesh {
			id: PLUME_MESH_ID,
			name: "engine plume".to_owned(),
			data: colored_cube(Vec4 {
				x: 1.00,
				y: 0.55,
				z: 0.12,
				w: 1.0,
			})?,
		});

		scene.nodes.push(SceneNode {
			id: TERRAIN_NODE_ID,
			name: "terrain".to_owned(),
			parent: SceneNodeId(0),
			mesh: TERRAIN_MESH_ID,
			material: None,
			local_transform: Transform::default(),
			visible: true,
		});
		scene.nodes.push(SceneNode {
			id: LANDER_ROOT_NODE_ID,
			name: "lander".to_owned(),
			parent: SceneNodeId(0),
			mesh: SceneMeshId(0),
			material: None,
			local_transform: Transform::default(),
			visible: true,
		});
		scene.nodes.push(SceneNode {
			id: PLUME_NODE_ID,
			name: "engine_plume".to_owned(),
			parent: LANDER_ROOT_NODE_ID,
			mesh: PLUME_MESH_ID,
			material: None,
			local_transform: Transform::new(
				Vec3 {
					x: 0.0,
					y: -1.18,
					z: 0.0,
				},
				Quat::identity(),
				Vec3 {
					x: 0.22,
					y: 0.58,
					z: 0.22,
				},
				Vec3::default(),
			),
			visible: true,
		});

		let mut next_node_id = FIRST_LANDER_PART_NODE_ID;
		for support in lander_config.body_supports {
			let (offset, radius) = narrow_support(support)?;
			append_part_node(
				&mut scene,
				&mut next_node_id,
				"hull",
				HULL_MESH_ID,
				offset,
				Vec3 {
					x: radius * 0.72,
					y: radius * 0.72,
					z: radius * 0.72,
				},
			);
		}
		for support in lander_config.foot_supports {
			let (foot, radius) = narrow_support(support)?;
			let attachment_y = -0.20_f32;
			let leg_half_height = ((attachment_y - foot.y).abs() * 0.5).max(0.05);
			append_part_node(
				&mut scene,
				&mut next_node_id,
				"leg",
				LEG_MESH_ID,
				Vec3 {
					x: foot.x * 0.72,
					y: (attachment_y + foot.y) * 0.5,
					z: foot.z * 0.72,
				},
				Vec3 {
					x: 0.065,
					y: leg_half_height,
					z: 0.065,
				},
			);
			append_part_node(
				&mut scene,
				&mut next_node_id,
				"foot",
				FOOT_MESH_ID,
				foot,
				Vec3 {
					x: radius * 1.35,
					y: radius * 0.35,
					z: radius * 1.35,
				},
			);
		}

		let initial_mesh = compile_scene(&scene)?;
		let renderer = Renderer::new(
			runtime,
			RendererConfig {
				width: render_config.width,
				height: render_config.height,
				target_slot_count: render_config.target_slot_count,
				max_vertex_count: u32::try_from(initial_mesh.vertices.len())
					.map_err(|_| Error::out_of_range("LunarLander3d vertex count exceeds u32"))?,
				max_index_count: u32::try_from(initial_mesh.indices.len())
					.map_err(|_| Error::out_of_range("LunarLander3d index count exceeds u32"))?,
				clear_color: render_config.clear_color,
				light_direction: [0.38, 0.80, 0.46],
				ambient: 0.28,
				..RendererConfig::default()
			},
		)?;
		Ok(Self {
			config: render_config,
			scene,
			renderer,
		})
	}

	/// Return the donor default three-quarter perspective camera framing the pad.
	pub fn default_camera(width: u32, height: u32) -> Camera {
		let aspect = if height == 0 {
			1.0
		} else {
			width as f32 / height as f32
		};
		Camera::new_perspective(
			Vec3 {
				x: 16.0,
				y: 12.0,
				z: 16.0,
			},
			Vec3 {
				x: 0.0,
				y: 2.0,
				z: 0.0,
			},
			48.0,
			aspect,
			0.1,
			100.0,
		)
	}

	/// Return a camera that tracks the lander while keeping the landing pad visible.
	pub fn tracking_camera(state: &LunarLander3dState, width: u32, height: u32) -> Camera {
		let aspect = if height == 0 {
			1.0
		} else {
			width as f32 / height as f32
		};
		let target_y = (state.position.y as f32 * 0.45).clamp(1.2, 6.0);
		let target = Vec3 {
			x: (state.position.x as f32 * 0.35).clamp(-4.0, 4.0),
			y: target_y,
			z: (state.position.z as f32 * 0.35).clamp(-4.0, 4.0),
		};
		let eye = Vec3 {
			x: target.x + 13.5,
			y: (target_y + 8.5).max(8.5),
			z: target.z + 13.5,
		};
		Camera::new_perspective(eye, target, 46.0, aspect, 0.1, 100.0)
	}

	/// Render one Lunar Lander state on the GPU and return its generation-safe `RenderFrame`.
	pub fn render_frame(
		&mut self,
		state: &LunarLander3dState,
		camera: &Camera,
	) -> Result<RenderFrame> {
		self.update_scene_pose(state)?;
		let mesh = compile_scene(&self.scene)?;
		self.renderer.begin_frame_mesh(&mesh, camera)?;
		self.renderer.submit_frame()
	}

	/// Render one Lunar Lander state on the GPU and read back RGBA8 pixels.
	pub fn render_rgba8(&mut self, state: &LunarLander3dState, camera: &Camera) -> Result<Vec<u8>> {
		let frame = self.render_frame(state, camera)?;
		frame.consume_readback()
	}

	/// Return configured output width and height.
	pub const fn extent(&self) -> (u32, u32) {
		(self.config.width, self.config.height)
	}

	/// Reclaim completed ring slots without blocking.
	pub fn collect(&self) -> Result<usize> {
		self.renderer.collect()
	}

	/// Explicitly close the underlying Vulkan renderer session.
	pub fn close(self) -> Result<()> {
		self.renderer.close()
	}

	fn update_scene_pose(&mut self, state: &LunarLander3dState) -> Result<()> {
		if !state.is_finite() {
			return Err(Error::invalid_argument(
				"LunarLander3d renderer state must be finite",
			));
		}
		let position = narrow_vec3(state.position)?;
		let orientation = narrow_quat(state.orientation)?;
		let root = self
			.scene
			.nodes
			.iter_mut()
			.find(|node| node.id == LANDER_ROOT_NODE_ID)
			.ok_or_else(|| Error::internal("LunarLander3d scene missing lander root"))?;
		root.local_transform.set_position(position);
		root.local_transform.set_rotation(orientation);
		root.local_transform.set_scale(Vec3 {
			x: 1.0,
			y: 1.0,
			z: 1.0,
		});

		if let Some(plume) = self
			.scene
			.nodes
			.iter_mut()
			.find(|node| node.id == PLUME_NODE_ID)
		{
			plume.visible = state.main_throttle > 0.0 && state.fuel > 0.0;
		}
		Ok(())
	}
}

/// Controller mode active inside [`LunarLander3dLiveSource`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LunarControllerMode {
	/// Greedy argmax over a trained `CategoricalActorCritic` policy.
	Policy,
	/// Deterministic scripted descent PD controller.
	Scripted,
	/// Direct keyboard control via keys `1`..`8`.
	Manual,
}

impl LunarControllerMode {
	fn label(self) -> &'static str {
		match self {
			Self::Policy => "policy",
			Self::Scripted => "scripted",
			Self::Manual => "manual",
		}
	}
}

/// Interactive `oa::Viewer` live source rendering Lunar Lander 3D in Vulkan.
pub struct LunarLander3dLiveSource<'runtime> {
	runtime: &'runtime Runtime,
	policy: Option<&'runtime CategoricalActorCritic>,
	config: LunarLander3dConfig,
	environment: LunarScalarEnvironment,
	session: LunarLander3dRenderSession<'runtime>,
	current_texture: Option<Texture>,
	mode: LunarControllerMode,
	manual_action: LunarAction,
	episode_index: u64,
	paused: bool,
	step_requested: bool,
	reset_requested: bool,
	terrain_toggle_requested: bool,
	tracking_camera: bool,
	accumulated_ms: f32,
	terminal_hold_ms: f32,
	seeded_terrain: bool,
}

impl<'runtime> LunarLander3dLiveSource<'runtime> {
	/// Create a live 3D Lunar Lander viewer source borrowing `runtime`.
	pub fn new(
		runtime: &'runtime Runtime,
		policy: Option<&'runtime CategoricalActorCritic>,
		seeded_terrain: bool,
	) -> Result<Self> {
		let config = LunarLander3dConfig {
			safe_dwell_steps: 12,
			max_episode_steps: 1200,
			..LunarLander3dConfig::default()
		};
		let environment = make_environment(config, 0, seeded_terrain)?;
		let render_config = LunarLander3dRenderConfig::default();
		let session =
			LunarLander3dRenderSession::new(runtime, &config, environment.terrain(), render_config)?;
		let mode = if policy.is_some() {
			LunarControllerMode::Policy
		} else {
			LunarControllerMode::Scripted
		};
		let mut source = Self {
			runtime,
			policy,
			config,
			environment,
			session,
			current_texture: None,
			mode,
			manual_action: LunarAction::Coast,
			episode_index: 0,
			paused: false,
			step_requested: false,
			reset_requested: false,
			terrain_toggle_requested: false,
			tracking_camera: true,
			accumulated_ms: 0.0,
			terminal_hold_ms: 0.0,
			seeded_terrain,
		};
		source.produce_frame()?;
		Ok(source)
	}

	fn reset_episode(&mut self) -> Result<()> {
		self.episode_index = self.episode_index.wrapping_add(1);
		self.environment = make_environment(self.config, self.episode_index, self.seeded_terrain)?;
		self.accumulated_ms = 0.0;
		self.terminal_hold_ms = 0.0;
		self.manual_action = LunarAction::Coast;
		// Rebuild terrain mesh whenever terrain geometry changes (seeded or toggled).
		self.current_texture = None;
		let render_config = LunarLander3dRenderConfig::default();
		let next = LunarLander3dRenderSession::new(
			self.runtime,
			&self.config,
			self.environment.terrain(),
			render_config,
		)?;
		let old = std::mem::replace(&mut self.session, next);
		old.close()?;
		self.produce_frame()
	}

	fn select_action(&self) -> Result<u32> {
		match self.mode {
			LunarControllerMode::Policy => {
				if let Some(model) = self.policy {
					let obs = self.environment.observation();
					let input = Matrix::new_from_f32_on(self.runtime, [1, LUNAR_OBSERVATION_SIZE], &obs)?;
					let output = model.forward(&input)?;
					let logits = output.read_f32()?;
					let best = logits
						.iter()
						.take(8)
						.enumerate()
						.max_by(|(_, a), (_, b)| a.total_cmp(b))
						.map(|(idx, _)| idx as u32)
						.unwrap_or(0);
					Ok(best)
				} else {
					Ok(scripted_landing_action(&self.config, self.environment.state()) as u32)
				}
			}
			LunarControllerMode::Scripted => {
				Ok(scripted_landing_action(&self.config, self.environment.state()) as u32)
			}
			LunarControllerMode::Manual => Ok(self.manual_action as u32),
		}
	}

	fn produce_frame(&mut self) -> Result<()> {
		let (width, height) = self.session.extent();
		let camera = if self.tracking_camera {
			LunarLander3dRenderSession::tracking_camera(self.environment.state(), width, height)
		} else {
			LunarLander3dRenderSession::default_camera(width, height)
		};
		let rgba = self
			.session
			.render_rgba8(self.environment.state(), &camera)?;
		let texture = texture_from_rgba8_on(self.runtime, &rgba, width as usize, height as usize)?;
		self.current_texture = Some(texture);
		Ok(())
	}
}

impl ViewerLiveSource for LunarLander3dLiveSource<'_> {
	fn capabilities(&self) -> ViewerLiveCapabilities {
		ViewerLiveCapabilities {
			receives_events: true,
			..ViewerLiveCapabilities::default()
		}
	}

	fn open(&mut self, _runtime: &Runtime) -> Result<()> {
		println!(
			"LunarLander3d viewer: Space=pause · Right=step · R=reset · M=mode · T=terrain · C=camera · 1-8=thrust · Q/Esc=quit"
		);
		Ok(())
	}

	fn update(&mut self, delta_ms: f32) -> Result<()> {
		if self.terrain_toggle_requested {
			self.terrain_toggle_requested = false;
			self.seeded_terrain = !self.seeded_terrain;
			return self.reset_episode();
		}
		if self.reset_requested {
			self.reset_requested = false;
			return self.reset_episode();
		}
		let step_dt_ms = (self.config.policy_time_step * 1000.0) as f32;
		let mut stepped = false;
		if self.step_requested {
			self.step_requested = false;
			if !self.environment.state().terminated && !self.environment.state().truncated {
				let action = self.select_action()?;
				let _ = self.environment.step(action, false)?;
				stepped = true;
			}
		} else if !self.paused {
			let state = *self.environment.state();
			if state.terminated || state.truncated {
				self.terminal_hold_ms += delta_ms.clamp(0.0, LIVE_MAX_ACCUMULATED_MS);
				if self.terminal_hold_ms >= LIVE_TERMINAL_HOLD_MS {
					return self.reset_episode();
				}
			} else {
				self.accumulated_ms = (self.accumulated_ms + delta_ms.clamp(0.0, LIVE_MAX_ACCUMULATED_MS))
					.min(LIVE_MAX_ACCUMULATED_MS);
				while self.accumulated_ms >= step_dt_ms {
					self.accumulated_ms -= step_dt_ms;
					let action = self.select_action()?;
					let _ = self.environment.step(action, false)?;
					stepped = true;
					if self.environment.state().terminated || self.environment.state().truncated {
						break;
					}
				}
			}
		}
		if stepped {
			self.produce_frame()?;
		}
		Ok(())
	}

	fn canvas_texture(&self) -> Option<&Texture> {
		self.current_texture.as_ref()
	}

	fn render(&mut self, ui: &mut Ui<'_>, width: u32, height: u32) -> Result<()> {
		let state = self.environment.state();
		let screen = PixelRect::new(0, 0, width, height);
		let hud = PixelRect::new(16, 16, 360, 148);
		ui.rect_raw(hud, Color::new(0.05, 0.06, 0.09, 0.84), screen, 8.0);
		ui.rect_outline_raw(hud, Color::new(1.0, 1.0, 1.0, 0.14), 1, screen);

		let title_cfg = TextLayoutConfig {
			size: 15.0,
			..TextLayoutConfig::default()
		};
		let body_cfg = TextLayoutConfig {
			size: 12.5,
			..TextLayoutConfig::default()
		};
		let muted = Color::new(0.72, 0.76, 0.84, 1.0);
		let bright = Color::new(0.96, 0.97, 0.99, 1.0);
		let status_color = match state.end_reason {
			LunarEndReason::SafeLanding => Color::new(0.24, 0.84, 0.52, 1.0),
			LunarEndReason::None => Color::new(0.35, 0.65, 1.0, 1.0),
			_ => Color::new(1.0, 0.42, 0.42, 1.0),
		};

		let header = format!(
			"Lunar Lander 3D · {} · {}",
			self.mode.label(),
			if self.paused {
				"paused"
			} else {
				end_reason_label(state.end_reason)
			}
		);
		ui.text_at(&header, [28.0, 38.0], title_cfg, status_color, hud)?;

		let line1 = format!(
			"ep {}  step {:4}  alt {:5.2} m  vy {:+5.2} m/s",
			self.episode_index + 1,
			state.episode_step,
			state.position.y,
			state.linear_velocity.y,
		);
		ui.text_at(&line1, [28.0, 62.0], body_cfg, bright, hud)?;

		let line2 = format!(
			"action: {:11}  return: {:+7.2}  fuel: {:5.1}%",
			action_label(state.last_action),
			state.episode_return,
			(state.fuel / self.config.fuel_capacity * 100.0).clamp(0.0, 100.0),
		);
		ui.text_at(&line2, [28.0, 84.0], body_cfg, muted, hud)?;

		// Fuel bar.
		let bar_bg = PixelRect::new(28, 98, 336, 8);
		ui.rect_raw(bar_bg, Color::new(0.16, 0.18, 0.22, 1.0), hud, 4.0);
		let fuel_frac = (state.fuel / self.config.fuel_capacity).clamp(0.0, 1.0) as f32;
		let fuel_w = (336.0 * fuel_frac).round() as u32;
		if fuel_w > 0 {
			ui.rect_raw(
				PixelRect::new(28, 98, fuel_w, 8),
				Color::new(0.96, 0.64, 0.08, 1.0),
				hud,
				4.0,
			);
		}

		ui.text_at(
			"Space pause · R reset · M mode · T terrain · C cam · 1-8 thrust",
			[28.0, 134.0],
			TextLayoutConfig {
				size: 11.0,
				..TextLayoutConfig::default()
			},
			Color::new(0.55, 0.60, 0.68, 1.0),
			hud,
		)?;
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
			Key::T => self.terrain_toggle_requested = true,
			Key::C => {
				self.tracking_camera = !self.tracking_camera;
				self.produce_frame()?;
			}
			Key::M => {
				self.mode = match (self.mode, self.policy.is_some()) {
					(LunarControllerMode::Policy, _) => LunarControllerMode::Scripted,
					(LunarControllerMode::Scripted, _) => LunarControllerMode::Manual,
					(LunarControllerMode::Manual, true) => LunarControllerMode::Policy,
					(LunarControllerMode::Manual, false) => LunarControllerMode::Scripted,
				};
			}
			Key::Num1 => {
				self.mode = LunarControllerMode::Manual;
				self.manual_action = LunarAction::Coast;
			}
			Key::Num2 => {
				self.mode = LunarControllerMode::Manual;
				self.manual_action = LunarAction::MainEngine;
			}
			Key::Num3 => {
				self.mode = LunarControllerMode::Manual;
				self.manual_action = LunarAction::PitchPositive;
			}
			Key::Num4 => {
				self.mode = LunarControllerMode::Manual;
				self.manual_action = LunarAction::PitchNegative;
			}
			Key::Num5 => {
				self.mode = LunarControllerMode::Manual;
				self.manual_action = LunarAction::RollPositive;
			}
			Key::Num6 => {
				self.mode = LunarControllerMode::Manual;
				self.manual_action = LunarAction::RollNegative;
			}
			Key::Num7 => {
				self.mode = LunarControllerMode::Manual;
				self.manual_action = LunarAction::YawPositive;
			}
			Key::Num8 => {
				self.mode = LunarControllerMode::Manual;
				self.manual_action = LunarAction::YawNegative;
			}
			_ => {}
		}
		Ok(())
	}

	fn close(&mut self) -> Result<()> {
		self.current_texture = None;
		self.session.collect()?;
		Ok(())
	}
}

fn make_environment(
	config: LunarLander3dConfig,
	episode_index: u64,
	seeded_terrain: bool,
) -> Result<LunarScalarEnvironment> {
	let manifest = LunarEpisodeManifest::derive(
		LIVE_BASE_SEED,
		0,
		episode_index,
		config.contract_fingerprint(),
	);
	if seeded_terrain {
		LunarScalarEnvironment::seeded(config, manifest)
	} else {
		LunarScalarEnvironment::flat(config, manifest)
	}
}

/// Human-readable label for a [`LunarAction`].
pub const fn action_label(action: LunarAction) -> &'static str {
	match action {
		LunarAction::Coast => "coast",
		LunarAction::MainEngine => "main engine",
		LunarAction::PitchPositive => "pitch +",
		LunarAction::PitchNegative => "pitch -",
		LunarAction::RollPositive => "roll +",
		LunarAction::RollNegative => "roll -",
		LunarAction::YawPositive => "yaw +",
		LunarAction::YawNegative => "yaw -",
	}
}

/// Human-readable label for a [`LunarEndReason`].
pub const fn end_reason_label(reason: LunarEndReason) -> &'static str {
	match reason {
		LunarEndReason::None => "in flight",
		LunarEndReason::SafeLanding => "safe landing",
		LunarEndReason::BodyImpact => "body impact",
		LunarEndReason::HardFootImpact => "hard foot impact",
		LunarEndReason::OutOfBounds => "out of bounds",
		LunarEndReason::NumericalFailure => "numerical failure",
		LunarEndReason::TimeLimit => "time limit",
		LunarEndReason::ExternalStop => "external stop",
		LunarEndReason::InvalidAction => "invalid action",
	}
}

fn narrow_f32(value: f64) -> Result<f32> {
	let narrowed = value as f32;
	if !narrowed.is_finite() {
		return Err(Error::out_of_range(
			"LunarLander3d geometry value is not representable as FP32",
		));
	}
	Ok(narrowed)
}

fn narrow_vec3(value: DVec3) -> Result<Vec3> {
	Ok(Vec3 {
		x: narrow_f32(value.x)?,
		y: narrow_f32(value.y)?,
		z: narrow_f32(value.z)?,
	})
}

fn narrow_quat(value: DQuat) -> Result<Quat> {
	let q = Quat {
		x: narrow_f32(value.x)?,
		y: narrow_f32(value.y)?,
		z: narrow_f32(value.z)?,
		w: narrow_f32(value.w)?,
	};
	let len_sq = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
	if !len_sq.is_finite() || len_sq <= 1.0e-12 {
		return Err(Error::out_of_range(
			"LunarLander3d orientation is not representable as FP32 quaternion",
		));
	}
	let inv = len_sq.sqrt().recip();
	Ok(Quat {
		x: q.x * inv,
		y: q.y * inv,
		z: q.z * inv,
		w: q.w * inv,
	})
}

fn narrow_support(support: LunarSupportSphere) -> Result<(Vec3, f32)> {
	Ok((
		narrow_vec3(support.body_offset)?,
		narrow_f32(support.radius)?,
	))
}

fn colored_cube(color: Vec4) -> Result<MeshData> {
	let mut mesh = create_cube(2.0)?;
	for vertex in &mut mesh.vertices {
		vertex.color = color;
	}
	Ok(mesh)
}

fn append_part_node(
	scene: &mut Scene,
	next_node_id: &mut u64,
	name: &str,
	mesh: SceneMeshId,
	center: Vec3,
	half_extent: Vec3,
) {
	let id = SceneNodeId(*next_node_id);
	*next_node_id += 1;
	scene.nodes.push(SceneNode {
		id,
		name: name.to_owned(),
		parent: LANDER_ROOT_NODE_ID,
		mesh,
		material: None,
		local_transform: Transform::new(center, Quat::identity(), half_extent, Vec3::default()),
		visible: true,
	});
}

fn vec3_add(a: Vec3, b: Vec3) -> Vec3 {
	Vec3 {
		x: a.x + b.x,
		y: a.y + b.y,
		z: a.z + b.z,
	}
}

fn vec3_sub(a: Vec3, b: Vec3) -> Vec3 {
	Vec3 {
		x: a.x - b.x,
		y: a.y - b.y,
		z: a.z - b.z,
	}
}

fn vec3_cross(a: Vec3, b: Vec3) -> Vec3 {
	Vec3 {
		x: a.y * b.z - a.z * b.y,
		y: a.z * b.x - a.x * b.z,
		z: a.x * b.y - a.y * b.x,
	}
}

fn vec3_normalize(v: Vec3) -> Vec3 {
	let max_c = v.x.abs().max(v.y.abs()).max(v.z.abs());
	if !max_c.is_finite() || max_c <= 1.0e-6 {
		return Vec3 {
			x: 0.0,
			y: 1.0,
			z: 0.0,
		};
	}
	let sx = v.x / max_c;
	let sy = v.y / max_c;
	let sz = v.z / max_c;
	let len_sq = sx * sx + sy * sy + sz * sz;
	if !len_sq.is_finite() || len_sq <= 0.0 {
		return Vec3 {
			x: 0.0,
			y: 1.0,
			z: 0.0,
		};
	}
	let inv = len_sq.sqrt().recip();
	Vec3 {
		x: sx * inv,
		y: sy * inv,
		z: sz * inv,
	}
}

fn build_terrain_mesh(terrain: &LunarTerrain) -> Result<MeshData> {
	let config = terrain.config();
	let vertices_x = config.cells_x + 1;
	let vertices_z = config.cells_z + 1;
	let vertex_count = (vertices_x as usize) * (vertices_z as usize);
	if vertex_count != terrain.heights().len() {
		return Err(Error::invalid_argument(
			"LunarLander3d terrain height count does not match its grid",
		));
	}

	let mut positions = vec![Vec3::default(); vertex_count];
	let mut normal_sums = vec![Vec3::default(); vertex_count];
	for z in 0..vertices_z {
		for x in 0..vertices_x {
			let idx = (z * vertices_x + x) as usize;
			positions[idx] = Vec3 {
				x: narrow_f32(terrain.min_x() + f64::from(x) * config.cell_size)?,
				y: narrow_f32(terrain.heights()[idx])?,
				z: narrow_f32(terrain.min_z() + f64::from(z) * config.cell_size)?,
			};
		}
	}

	let mut mesh = MeshData::default();
	mesh
		.indices
		.reserve((config.cells_x as usize) * (config.cells_z as usize) * 6);
	for z in 0..config.cells_z {
		for x in 0..config.cells_x {
			let v00 = z * vertices_x + x;
			let v10 = v00 + 1;
			let v01 = v00 + vertices_x;
			let v11 = v01 + 1;
			let triangles = [v00, v11, v10, v00, v01, v11];
			mesh.indices.extend_from_slice(&triangles);
			for tri in 0..2 {
				let a = triangles[tri * 3] as usize;
				let b = triangles[tri * 3 + 1] as usize;
				let c = triangles[tri * 3 + 2] as usize;
				let normal = vec3_cross(
					vec3_sub(positions[b], positions[a]),
					vec3_sub(positions[c], positions[a]),
				);
				normal_sums[a] = vec3_add(normal_sums[a], normal);
				normal_sums[b] = vec3_add(normal_sums[b], normal);
				normal_sums[c] = vec3_add(normal_sums[c], normal);
			}
		}
	}

	mesh.vertices.reserve(vertex_count);
	for idx in 0..vertex_count {
		let height = positions[idx].y;
		let shade = (0.30 + height * 0.025).clamp(0.22, 0.38);
		mesh.vertices.push(MeshVertex {
			position: positions[idx],
			normal: vec3_normalize(normal_sums[idx]),
			uv: Vec2::default(),
			color: Vec4 {
				x: shade,
				y: shade * 0.96,
				z: shade * 0.90,
				w: 1.0,
			},
		});
	}

	let pad_color = Vec4 {
		x: 0.96,
		y: 0.64,
		z: 0.08,
		w: 1.0,
	};
	for z in 0..config.cells_z {
		for x in 0..config.cells_x {
			let center_x = terrain.min_x() + (f64::from(x) + 0.5) * config.cell_size;
			let center_z = terrain.min_z() + (f64::from(z) + 0.5) * config.cell_size;
			if !terrain.is_on_pad(center_x, center_z) {
				continue;
			}
			let v00 = z * vertices_x + x;
			let v10 = v00 + 1;
			let v01 = v00 + vertices_x;
			let v11 = v01 + 1;
			let triangles = [v00, v11, v10, v00, v01, v11];
			for tri in 0..2 {
				let mut a = positions[triangles[tri * 3] as usize];
				let mut b = positions[triangles[tri * 3 + 1] as usize];
				let mut c = positions[triangles[tri * 3 + 2] as usize];
				a.y += 0.025;
				b.y += 0.025;
				c.y += 0.025;
				let normal = vec3_normalize(vec3_cross(vec3_sub(b, a), vec3_sub(c, a)));
				let base = mesh.vertices.len() as u32;
				mesh.vertices.push(MeshVertex {
					position: a,
					normal,
					uv: Vec2::default(),
					color: pad_color,
				});
				mesh.vertices.push(MeshVertex {
					position: b,
					normal,
					uv: Vec2::default(),
					color: pad_color,
				});
				mesh.vertices.push(MeshVertex {
					position: c,
					normal,
					uv: Vec2::default(),
					color: pad_color,
				});
				mesh.indices.extend_from_slice(&[base, base + 1, base + 2]);
			}
		}
	}
	mesh.bounds_dirty = true;
	Ok(mesh)
}
