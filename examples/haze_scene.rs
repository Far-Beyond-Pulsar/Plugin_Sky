//! Distance haze (aerial perspective) over a scene that reaches 20 km, for the
//! render regression cases: rows of blocks at 1, 3, 8 and 20 km, each the same
//! size on screen, under one sun.
//!
//! `HELIO_HAZE=1` (default) is the air as it is, `HELIO_HAZE=0` the same sky with
//! no air in front of surfaces (the atmosphere's aerial perspective density 0,
//! which leaves the aerial volume empty), and `HELIO_SKY=0` no atmosphere at
//! all (nothing publishes a sky; the lit scene alone). Captured with
//! `HELIO_CAPTURE` (`helio_capture::SurfaceCapture`).

mod common;

use std::sync::Arc;

use common::{
    box_mesh, directional_light, flush_scene_db, make_material, new_scene_db_with_gpu_mirror,
    plane_mesh, scene_db_handle, spawn_light, spawn_material, spawn_mesh, spawn_object,
};
use glam::{Mat4, Vec3};
use helio::{Camera, Renderer, RendererBuilder, RendererConfig};
use helio_capture::SurfaceCapture;
use helio_pass_sky::host_rows::AtmosphereComponent;
use pulsar_scenedb::SceneDb;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{Window, WindowId};

/// The eye's height over the ground, in metres.
const EYE: f32 = 60.0;

fn main() {
    env_logger::init();
    EventLoop::new()
        .expect("event loop")
        .run_app(&mut App { state: None })
        .expect("run");
}

fn switch(name: &str) -> bool {
    std::env::var(name).map_or(true, |v| v != "0")
}

struct App {
    state: Option<AppState>,
}

struct AppState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    renderer: Renderer,
    scene_db: SceneDb,
    capture: SurfaceCapture,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let window = Arc::new(
            event_loop
                .create_window(
                    Window::default_attributes()
                        .with_title("Helio: distance haze")
                        .with_inner_size(winit::dpi::PhysicalSize::new(960u32, 640u32)),
                )
                .expect("window"),
        );
        let capture = SurfaceCapture::from_env();
        let size = window.inner_size();
        let mut graphics = pollster::block_on(helio::HelioGraphicsContext::new(
            window.clone(),
            size.width.max(1),
            size.height.max(1),
            helio::HelioGraphicsConfig {
                vr_support: false,
                application_name: "Distance haze".into(),
                surface_usage: capture.usage(),
                ..Default::default()
            },
        ))
        .expect("Helio graphics context");
        let device = graphics.device.clone();
        let queue = graphics.queue.clone();
        let config = RendererConfig::new(size.width, size.height, graphics.surface_config.format);
        let mut scene_db = new_scene_db_with_gpu_mirror(&device, &queue);
        // The sky alone: GI would add its own settling to the capture.
        let graph = helio_mesh_host::presets::with(
            helio_presets::Preset::Deferred,
            &helio_feature_api::FeatureSet::new().with(helio_pass_sky::SkyFeature),
        );
        let builder =
            RendererBuilder::new(config.clone(), scene_db_handle(&scene_db)).with_graph(graph);
        let mut renderer = graphics
            .build_renderer(builder, config)
            .expect("Helio renderer")
            .0;
        capture.configure(&mut renderer);
        let surface = graphics.surface;

        let world = &mut scene_db.world;
        let ground = spawn_material(
            world,
            make_material([0.15, 0.17, 0.12, 1.0], 0.9, 0.0, [0.0; 3], 0.0),
        );
        let dark = spawn_material(
            world,
            make_material([0.05, 0.05, 0.05, 1.0], 0.9, 0.0, [0.0; 3], 0.0),
        );
        let floor = spawn_mesh(world, plane_mesh([0.0; 3], 30_000.0));
        spawn_object(world, floor, ground, Mat4::IDENTITY, 45_000.0).expect("ground");
        let cube = spawn_mesh(world, box_mesh([0.0; 3], [0.5; 3]));
        // Each block fills the same angle, so its colour differs by the air
        // between alone; the four stand side by side on screen.
        for (column, distance) in [1000.0_f32, 3000.0, 8000.0, 20_000.0]
            .into_iter()
            .enumerate()
        {
            let side = distance * 0.09;
            let across = (column as f32 - 1.5) * distance * 0.17;
            let centre = Vec3::new(across, side * 0.5, -distance);
            spawn_object(
                world,
                cube,
                dark,
                Mat4::from_scale_rotation_translation(
                    Vec3::splat(side),
                    glam::Quat::IDENTITY,
                    centre,
                ),
                side * 0.87,
            )
            .expect("block");
        }
        let to_sun = Vec3::new(0.4, 0.6, 0.5).normalize();
        spawn_light(
            world,
            directional_light([-to_sun.x, -to_sun.y, -to_sun.z], [1.0, 0.95, 0.9], 0.35),
        );
        if switch("HELIO_SKY") {
            let mut sky = AtmosphereComponent::from(helio_pass_sky::AtmosphereRow::earth());
            sky.clouds_enabled = 0;
            sky.aerial_extra_density = if switch("HELIO_HAZE") { 0.0 } else { -1.0 };
            let entity = world.spawn();
            world.insert(entity, sky);
        }

        self.state = Some(AppState {
            window,
            surface,
            renderer,
            scene_db,
            capture,
        });
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(state) = &mut self.state else { return };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::RedrawRequested => {
                let size = state.window.inner_size();
                let camera = Camera::perspective_look_at(
                    Vec3::new(0.0, EYE, 0.0),
                    Vec3::new(0.0, EYE, -1.0),
                    Vec3::Y,
                    std::f32::consts::FRAC_PI_4,
                    size.width as f32 / size.height.max(1) as f32,
                    1.0,
                    60_000.0,
                );
                flush_scene_db(&state.scene_db, state.renderer.queue());
                if let Err(e) =
                    state
                        .capture
                        .render_window_frame(&mut state.renderer, &camera, &state.surface)
                {
                    log::error!("Render error: {e:?}");
                }
                state.window.request_redraw();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _: &ActiveEventLoop) {
        if let Some(s) = &self.state {
            s.window.request_redraw();
        }
    }
}
