//! The light under closed clouds: what a cloud lets through against paths
//! followed through it one by one, and the air under an overcast sky, which the
//! clouds dim and do not put out. Skipped without a GPU.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use helio_core::graph::ports::{Buffer, Io, Port, PortDecl, Texture};
use helio_core::{PassContext, PortReads, RenderPass, Result as HelioResult};
use helio_frame_api::lighting::sky::{SKY_AERIAL, SKY_FRAME, SKY_SNIPPET};
use helio_pass_sky::atmosphere::SKY_LAYERS_SNIPPET;
use helio_pass_sky::{AtmosphereRow, CloudLayer, PlanetWeather};

mod common;
use common::{gpu, read, sun, Frames};

/// For each albedo, depth and way in: what `cloud_lets_through` says and what
/// paths say.
const SLAB: &str = r#"//!use frame_sky
//!use sky_layers
@group(0) @binding(0) var<storage, read_write> out: array<vec4<f32>>;
// The snippet's functions name it; none that reads it runs here.
@group(0) @binding(1) var<storage, read> layers: SkyLayersFrame;
const PATHS: u32 = 2048u;
const LANES: u32 = 64u;
var<workgroup> let_through: array<f32, LANES>;

var<private> draws: u32;
fn draw() -> f32 {
    draws = draws * 747796405u + 2891336453u;
    let h = ((draws >> ((draws >> 28u) + 4u)) ^ draws) * 277803737u;
    return (f32(((h >> 22u) ^ h) >> 9u) + 0.5) / 8388608.0;
}

@compute @workgroup_size(LANES)
fn slab(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let albedo = array<f32, 3>(0.9999, 0.99, 0.9)[id.x];
    let depth = array<f32, 3>(2.0, 8.0, 25.0)[id.y];
    // 0: from all around.
    let mu_in = array<f32, 3>(0.0, 0.9, 0.4)[id.z];
    let g = CLOUD_DROPLETS_AHEAD;
    draws = (lane + LANES * (id.x + 3u * (id.y + 3u * id.z)) + 1u) * 2654435769u;
    var through = 0.0;
    for (var k = 0u; k < PATHS; k++) {
        var z = 0.0;
        var mu = select(mu_in, sqrt(draw()), mu_in == 0.0);
        var kept = 1.0;
        loop {
            z -= mu * log(draw());
            if z >= depth { through += kept; break; }
            if z <= 0.0 { break; }
            kept *= albedo;
            if kept < 0.05 {
                if draw() < 0.5 { break; }
                kept *= 2.0;
            }
            let s = (1.0 - g * g) / (1.0 - g + 2.0 * g * draw());
            let c = clamp((1.0 + g * g - s * s) / (2.0 * g), -1.0, 1.0);
            mu = clamp(mu * c + sqrt((1.0 - mu * mu) * (1.0 - c * c)) * cos(2.0 * SKY_PI * draw()), -1.0, 1.0);
        }
    }
    let_through[lane] = through / f32(PATHS);
    workgroupBarrier();
    if lane != 0u { return; }
    var sum = 0.0;
    for (var i = 0u; i < LANES; i++) { sum += let_through[i] / f32(LANES); }
    let all = vec3<f32>(albedo);
    let says = select(cloud_lets_sun_through(all, depth / max(mu_in, 0.1), mu_in), cloud_lets_through(all, depth), mu_in == 0.0).x;
    out[id.x + 3u * (id.y + 3u * id.z)] = vec4<f32>(says, sum, depth, mu_in);
}
"#;

#[test]
fn a_closed_cloud_lets_through_what_paths_do() {
    let Some(gpu) = gpu() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let device = &gpu.device;
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Slab"),
        size: 27 * 16,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let snippets = [SKY_SNIPPET, SKY_LAYERS_SNIPPET];
    let module = helio_core::shader::module_with(device, "Slab", SLAB, &snippets);
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("Slab"),
        layout: None,
        module: &module,
        entry_point: Some("slab"),
        compilation_options: Default::default(),
        cache: None,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Slab"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: out.as_entire_binding(),
        }],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, Some(&group), &[]);
        pass.dispatch_workgroups(3, 3, 3);
    }
    gpu.queue.submit([encoder.finish()]);
    for [says, paths, depth, mu] in read(gpu, &out) {
        println!("{depth} deep, sun {mu}: {says:.3}, paths {paths:.3}");
        assert!((says - paths).abs() < 0.1, "{depth} deep, sun {mu}");
        // Of the little that gets through a thick cloud, the share is right too.
        assert!(
            depth < 20.0 || paths < 0.01 || (says / paths - 1.0).abs() < 0.15,
            "{depth} deep, sun {mu}: {says} of {paths}"
        );
    }
}

/// Copies the aerial volume's light at some distance along the view's middle.
const COPY: &str = r#"
@group(0) @binding(0) var aerial: texture_3d<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<vec4<f32>>;
@compute @workgroup_size(1)
fn copy() {
    for (var i = 0u; i < 32u; i++) { out[i] = textureLoad(aerial, vec3<u32>(16u, 14u, i), 0); }
}
"#;

struct Copy {
    decls: Vec<PortDecl>,
    frame: Port<Buffer>,
    aerial: Port<Texture>,
    pipeline: wgpu::ComputePipeline,
    out: wgpu::Buffer,
    frames: Arc<AtomicU32>,
}

impl RenderPass for Copy {
    fn name(&self) -> &'static str {
        "Copy the air"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if !ctx.written(self.frame) || !ctx.written(self.aerial) {
            return Ok(());
        }
        let aerial = ctx.view(self.aerial);
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Copy the air"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&aerial),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.out.as_entire_binding(),
                },
            ],
        });
        let mut cmds = ctx.compute_cmds();
        let mut pass = cmds.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, Some(&group), &[]);
        pass.dispatch_workgroups(1, 1, 1);
        self.frames.fetch_add(1, Ordering::Release);
        Ok(())
    }
}

/// A slice some kilometres away, where the view is still under the clouds.
const UNDER_THE_CLOUDS: usize = 3;

/// The light that the air before the eye scatters to it, up to each slice.
fn air(row: AtmosphereRow) -> Vec<[f32; 4]> {
    let gpu = gpu().expect("checked by the caller");
    let device = &gpu.device;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Copy the air"),
        source: wgpu::ShaderSource::Wgsl(COPY.into()),
    });
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Copy the air"),
        size: 32 * 16,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let mut io = Io::default();
    let frames_drawn = Arc::new(AtomicU32::new(0));
    let copy = Copy {
        frame: io.read("frame", SKY_FRAME),
        aerial: io.read("aerial", SKY_AERIAL),
        decls: io.into_ports(),
        pipeline: device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Copy the air"),
            layout: None,
            module: &module,
            entry_point: Some("copy"),
            compilation_options: Default::default(),
            cache: None,
        }),
        out: out.clone(),
        frames: frames_drawn.clone(),
    };
    let mut frames = Frames::new(gpu, row, 2.0, &[sun(50.0, 40.0, [1.0; 3])], |graph| {
        graph.add_pass(Box::new(copy));
    });
    // The shadow of the clouds is the frame's before.
    frames.until(|| frames_drawn.load(Ordering::Acquire) > 8);
    read(gpu, &out)
}

#[test]
fn the_air_under_an_overcast_sky_is_dim_and_not_black() {
    if gpu().is_none() {
        eprintln!("no GPU adapter; skipping");
        return;
    }
    let clear = AtmosphereRow::earth();
    let light = |row| air(row)[UNDER_THE_CLOUDS][1];
    let clear_light = light(clear);
    let [thin, thick] = [15.0, 90.0].map(|extinction| {
        let closed = CloudLayer {
            coverage: 1.0,
            extinction,
            weather: PlanetWeather::calm(),
            ..CloudLayer::overcast()
        };
        light(clear.with_clouds(closed)) / clear_light
    });
    println!("under clouds, of the air's light under none: {thin:.3}, thicker {thick:.3}");
    // Light from every way down reaches air more than a high sun's does, so
    // under a thin cloud the air is about as bright as under none.
    assert!(thin < 1.25, "{thin}");
    assert!(thick > 0.1 && thick < 0.75 * thin, "{thick}, thin {thin}");
}
