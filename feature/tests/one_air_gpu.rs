//! The air in front of the lit scene (meshes and voxels alike: what wrote the
//! depth) and in front of a surface drawn later over it, as water is, which
//! takes the frame's aerial volume itself (`aerial_perspective_at`,
//! `aerial_transmittance_at`): the same at the same distance, so a shore has
//! no edge of haze. Skipped without a GPU.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use helio_core::graph::ports::{Buffer, Io, Port, PortDecl, Texture};
use helio_core::{PassContext, PortReads, RenderPass, Result as HelioResult};
use helio_frame_api::gbuffer::DEPTH;
use helio_frame_api::lighting::sky::{
    SKY_AERIAL, SKY_AERIAL_TRANSMITTANCE, SKY_FRAME, SKY_SNIPPET,
};
use helio_pass_sky::{AtmosphereCompositePass, AtmosphereRow};

mod common;
use common::{gpu, read, sun, Frames, View, TARGET};

const SIDE: u32 = 16;
const FOV: f32 = 1.0;

/// The scene's light before the air, the same for both.
const SCENE: [f32; 3] = [1.0, 0.5, 2.0];

/// A surface of that light at the scene's depth, with the air water gives it.
const SURFACE: &str = r#"//!use frame_sky
@group(0) @binding(0) var<storage, read> sky_frame: SkyFrame;
@group(0) @binding(1) var sky_aerial: texture_3d<f32>;
@group(0) @binding(2) var sky_aerial_transmittance: texture_3d<f32>;
@group(0) @binding(3) var depth: texture_depth_2d;
@group(0) @binding(4) var clamped: sampler;
@group(0) @binding(5) var<storage, read_write> out: array<vec4<f32>>;
@compute @workgroup_size(8, 8)
fn surface(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec2<f32>(textureDimensions(depth));
    let uv = (vec2<f32>(id.xy) + 0.5) / size;
    let d = textureLoad(depth, vec2<i32>(id.xy), 0);
    var seen = vec4<f32>(0.0);
    if d > 0.0 {
        let across = (uv * 2.0 - 1.0) * tan(0.5 * FOV);
        let km = 0.1 / d * length(vec3<f32>(across, 1.0)) * 0.001;
        let reach = sky_aerial_reach(sky_frame);
        let air = aerial_perspective_at(sky_aerial, clamped, uv, km, reach);
        let through = aerial_transmittance_at(sky_aerial_transmittance, clamped, uv, km, reach);
        seen = vec4<f32>(SCENE * through + air.rgb, km);
    }
    out[id.y * u32(size.x) + id.x] = seen;
}
"#;

struct Surface {
    decls: Vec<PortDecl>,
    frame: Port<Buffer>,
    aerial: Port<Texture>,
    transmittance: Port<Texture>,
    depth: Port<Texture>,
    pipeline: wgpu::ComputePipeline,
    sampler: wgpu::Sampler,
    out: wgpu::Buffer,
    frames: Arc<AtomicU32>,
}

impl RenderPass for Surface {
    fn name(&self) -> &'static str {
        "Surface over the scene"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if !ctx.written(self.frame) || !ctx.written(self.aerial) {
            return Ok(());
        }
        let frame = ctx.buffer(self.frame).clone();
        let aerial = ctx.view(self.aerial);
        let transmittance = ctx.view(self.transmittance);
        let depth = ctx.view(self.depth);
        let texture = wgpu::BindingResource::TextureView;
        let resources = [
            frame.as_entire_binding(),
            texture(&aerial),
            texture(&transmittance),
            texture(&depth),
            wgpu::BindingResource::Sampler(&self.sampler),
            self.out.as_entire_binding(),
        ];
        let entries: Vec<_> = (0..)
            .zip(resources)
            .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
            .collect();
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Surface over the scene"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut cmds = ctx.compute_cmds();
        let mut pass = cmds.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, Some(&group), &[]);
        pass.dispatch_workgroups(SIDE / 8, SIDE / 8, 1);
        self.frames.fetch_add(1, Ordering::Release);
        Ok(())
    }
}

/// How far the two are apart from `eye_m` metres over the ground, looking up
/// by `pitch` radians: the largest share of a channel, over how many pixels, and
/// the distances they lie at (km).
fn apart(eye_m: f32, pitch: f32) -> (f32, usize, [f32; 2]) {
    let gpu = gpu().expect("checked by the caller");
    let device = &gpu.device;
    let [r, g, b] = SCENE;
    let source =
        format!("{SURFACE}const FOV = {FOV:?};\nconst SCENE = vec3<f32>({r:?}, {g:?}, {b:?});\n");
    let module = helio_core::shader::module_with(device, "Surface", &source, &[SKY_SNIPPET]);
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Surface"),
        size: u64::from(SIDE * SIDE) * 16,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let frames_drawn = Arc::new(AtomicU32::new(0));
    let mut io = Io::default();
    let surface = Surface {
        frame: io.read("frame", SKY_FRAME),
        aerial: io.read("aerial", SKY_AERIAL),
        transmittance: io.read("transmittance", SKY_AERIAL_TRANSMITTANCE),
        depth: io.read("depth", DEPTH),
        decls: io.into_ports(),
        pipeline: device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Surface"),
            layout: None,
            module: &module,
            entry_point: Some("surface"),
            compilation_options: Default::default(),
            cache: None,
        }),
        sampler: device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        }),
        out: out.clone(),
        frames: frames_drawn.clone(),
    };
    let row = AtmosphereRow::earth();
    let view = View {
        side: SIDE,
        fov_y: FOV,
        pitch,
    };
    let suns = [sun(35.0, 40.0, [3.0; 3])];
    let mut frames = Frames::seeing(gpu, row, eye_m, view, &suns, |graph| {
        // As the sky's feature makes it: the air per channel.
        graph.add_pass(Box::new(AtmosphereCompositePass::new(device, TARGET, true)));
        graph.add_pass(Box::new(surface));
    })
    .over_ground(row.bottom_radius);
    frames.scene = SCENE;
    frames.until(|| frames_drawn.load(Ordering::Acquire) > 4);
    // The composite's own pipelines may come later: its picture holds still.
    let mut picture = frames.picture();
    let mut still = 0;
    while still < 4 {
        std::thread::sleep(std::time::Duration::from_millis(20));
        frames.frame(|_| ());
        let next = frames.picture();
        let drawn = next.iter().any(|p| p[..3] != SCENE);
        still = if drawn && next == picture {
            still + 1
        } else {
            0
        };
        picture = next;
    }
    let mut worst = 0.0f32;
    let mut far = [f32::MAX, 0.0f32];
    let mut pixels = 0;
    for (scene, surface) in picture.iter().zip(read(gpu, &out)) {
        let km = surface[3];
        if km <= 0.0 {
            continue;
        }
        pixels += 1;
        far = [far[0].min(km), far[1].max(km)];
        for c in 0..3 {
            worst = worst.max((scene[c] - surface[c]).abs() / scene[c].max(1e-3));
        }
    }
    (worst, pixels, far)
}

#[test]
fn the_scene_and_a_surface_over_it_have_the_same_air() {
    if gpu().is_none() {
        eprintln!("no GPU adapter; skipping");
        return;
    }
    for (eye_m, pitch) in [
        (2.0, -0.1),
        (300.0, -0.3),
        (10_000.0, -0.6),
        (60_000.0, -0.9),
    ] {
        let (worst, pixels, far) = apart(eye_m, pitch);
        println!("{eye_m} m up: {worst} apart over {pixels} pixels, {far:?} km away");
        assert!(
            pixels > SIDE as usize,
            "{pixels} pixels of ground from {eye_m} m"
        );
        assert!(worst < 0.01, "{eye_m} m up: {worst} of the scene apart");
    }
    for eye_m in [200_000.0, 400_000.0, 2_000_000.0] {
        let (worst, pixels, far) = apart(eye_m, -1.4);
        println!("SPACE {eye_m} m up: {worst} apart over {pixels} pixels, {far:?} km away");
    }
}
