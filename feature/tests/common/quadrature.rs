//! The clouds' own density summed along rays: what every way of drawing or
//! tracing them is held to.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use helio_core::graph::ports::{Buffer, Io, Port, PortDecl, Texture};
use helio_core::{PassContext, PortReads, RenderPass, Result as HelioResult};
use helio_frame_api::lighting::sky::SKY_FRAME;
use helio_frame_api::rays::stream;
use helio_pass_sky::atmosphere::{SKY_LAYERS, SKY_LAYERS_SNIPPET, SKY_SNIPPET};
use helio_pass_sky::clouds::{
    ATMOSPHERE_CLOUD_CHANGES, ATMOSPHERE_CLOUD_DETAIL, ATMOSPHERE_CLOUD_PLANET_WEATHER,
    ATMOSPHERE_CLOUD_SHAPE, ATMOSPHERE_CLOUD_WEATHER, CLOUDS_SNIPPET,
};
use helio_pass_sky::light_grid::{
    ATMOSPHERE_CLOUD_LIGHT, ATMOSPHERE_CLOUD_LIGHT_GRID, ATMOSPHERE_CLOUD_LIGHT_WEATHER,
};

/// Points a row sums.
const POINTS: u32 = 16;

/// The optical depth of each way (the first ray of its run): the layer's
/// density by quadrature, the cirrus' depth where the way crosses its sheet,
/// and the layer's by its distance (km).
const QUADRATURE: &str = r#"
@compute @workgroup_size(64)
fn quadrature(@builtin(global_invocation_id) id: vec3<u32>) {
    clouds = cloud_layer_params(sky_frame.params);
    let ray = rays[id.y * EACH];
    let o = from_planet(ray.origin);
    let reach = ray.t_max * 0.001;
    let part = reach / f32(ROWS * POINTS);
    var sum = 0.0;
    var far = 0.0;
    for (var i = 0u; i < POINTS; i++) {
        let t = (f32(id.x * POINTS + i) + 0.5) * part;
        let density = cloud_density(clouds, o + ray.dir * t, 0.0, true).density;
        sum += density;
        far += density * t;
    }
    var sheet = 0.0;
    if id.x == 0u && clouds.cirrus > 0.0 {
        let met = ray_sphere(o, ray.dir, clouds.cirrus_radius);
        for (var k = 0u; k < 2u; k++) {
            if met[k] <= 0.0 || met[k] >= reach { continue; }
            let x = o + ray.dir * met[k];
            sheet += cirrus_depth(clouds, x, 0.0) / abs(dot(normalize(x), ray.dir));
        }
    }
    depth[id.y * ROWS + id.x] = vec4<f32>(sum * part * clouds.extinction, sheet, far * part * clouds.extinction, 0.0);
}
"#;

/// The weather over each point: the origins of the rays, km from the planet's
/// centre.
const WEATHER: &str = r#"
@compute @workgroup_size(64)
fn quadrature(@builtin(global_invocation_id) id: vec3<u32>) {
    clouds = cloud_layer_params(sky_frame.params);
    let at = id.y * ROWS + id.x;
    // Of the deck that the ray says.
    let deck = cloud_deck_params(sky_frame.params, u32(rays[at].dir.x));
    let there = cloud_weather_at(deck, normalize(rays[at].origin) * deck.inner, 0.0);
    depth[at] = vec4<f32>(there.xy, there.w, 1.0);
}
"#;

/// What a kernel that lights the clouds reads besides.
const LIGHT_GRID: &str = "\
@group(0) @binding(15) var cloud_light: texture_3d<f32>;
@group(0) @binding(16) var<storage, read> cloud_light_grid: CloudLightGrid;
@group(0) @binding(17) var cloud_light_weather: texture_2d_array<f32>;
";

/// What of the sky the sum reads: its frame, its layers, what was done to the clouds,
/// where their light grid lies, their weather and noise, and the grid.
struct SkyPorts {
    buffers: [Port<Buffer>; 4],
    volumes: [Port<Texture>; 6],
}

impl SkyPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            buffers: [
                io.read(SKY_FRAME.name, SKY_FRAME),
                io.read(SKY_LAYERS.name, SKY_LAYERS),
                io.read(ATMOSPHERE_CLOUD_CHANGES.name, ATMOSPHERE_CLOUD_CHANGES),
                io.read(
                    ATMOSPHERE_CLOUD_LIGHT_GRID.name,
                    ATMOSPHERE_CLOUD_LIGHT_GRID,
                ),
            ],
            volumes: [
                ATMOSPHERE_CLOUD_PLANET_WEATHER,
                ATMOSPHERE_CLOUD_WEATHER,
                ATMOSPHERE_CLOUD_SHAPE,
                ATMOSPHERE_CLOUD_DETAIL,
                ATMOSPHERE_CLOUD_LIGHT,
                ATMOSPHERE_CLOUD_LIGHT_WEATHER,
            ]
            .map(|volume| io.read(volume.name, volume)),
        }
    }
}

/// Sums the density along each of its rays' ways, once the atmosphere has published it.
pub struct Quadrature {
    decls: Vec<PortDecl>,
    sky: SkyPorts,
    pipeline: wgpu::ComputePipeline,
    sampler: wgpu::Sampler,
    rays: Option<wgpu::Buffer>,
    groups: [u32; 2],
    /// Per way its rows: a part of its depths each.
    pub depth: wgpu::Buffer,
    /// Times it ran.
    pub ran: Arc<AtomicU32>,
    /// The bindings the kernel leaves out.
    pub unused: &'static [u32],
}

impl Quadrature {
    /// Along `ways` ways: every `each`th of `rays`, in `rows` rows (64 at least).
    pub fn new(
        device: &wgpu::Device,
        rays: &wgpu::Buffer,
        each: u32,
        ways: u32,
        rows: u32,
    ) -> Self {
        let kernel =
            format!("const EACH: u32 = {each}u;\nconst POINTS: u32 = {POINTS}u;\nconst ROWS: u32 = {rows}u;\n{QUADRATURE}");
        let cells = u64::from(rows) * u64::from(ways);
        Self::of(device, Some(rays), &kernel, &[], [rows / 64, ways], cells)
    }

    /// The weather over 64 times `ways` points instead, the rays' origins (km
    /// from the planet's centre).
    pub fn weather(device: &wgpu::Device, points: &wgpu::Buffer, ways: u32) -> Self {
        // The camera and the billows' noise.
        let unused = &[4, 9, 10, 15, 16, 17];
        Self {
            unused,
            ..Self::of(
                device,
                Some(points),
                &format!("const ROWS: u32 = 64u;\n{WEATHER}"),
                &[],
                [1, ways],
                64 * u64::from(ways),
            )
        }
    }

    /// Another `kernel` (its entry `quadrature`, built with `snippets` too)
    /// over the sky, dispatched in `groups`, that writes `cells` of `depth`.
    /// Without `rays` it is one that reads neither them nor the camera.
    pub fn of(
        device: &wgpu::Device,
        rays: Option<&wgpu::Buffer>,
        kernel: &str,
        snippets: &[helio_core::shader::ShaderSnippet],
        groups: [u32; 2],
        cells: u64,
    ) -> Self {
        let markers: String = snippets.iter().map(|s| format!("{}\n", s.marker)).collect();
        let source = format!(
            "{markers}{}\n@group(0) @binding(14) var<storage, read_write> depth: array<vec4<f32>>;\n\
             {}{kernel}",
            include_str!("../../src/shaders/cloud_rays.wgsl"),
            if snippets.is_empty() { "" } else { LIGHT_GRID },
        );
        let module = helio_core::shader::module_with(
            device,
            "Cloud quadrature",
            &source,
            &[
                snippets,
                &[
                    helio_frame_api::sampling::HASH_SNIPPET,
                    stream::SNIPPET,
                    helio_frame_api::gbuffer::SURFACE_SNIPPET,
                    stream::SURFACE_SNIPPET,
                    stream::MEDIUM_SNIPPET,
                    stream::MEDIUM_TRACK_SNIPPET,
                    SKY_SNIPPET,
                    SKY_LAYERS_SNIPPET,
                    CLOUDS_SNIPPET,
                ],
            ]
            .concat(),
        );
        let depth = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Cloud quadrature"),
            size: cells * 16,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut io = Io::default();
        Self {
            sky: SkyPorts::declare(&mut io),
            decls: io.into_ports(),
            pipeline: device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Cloud quadrature"),
                layout: None,
                module: &module,
                entry_point: Some("quadrature"),
                compilation_options: Default::default(),
                cache: None,
            }),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                address_mode_u: wgpu::AddressMode::Repeat,
                address_mode_v: wgpu::AddressMode::Repeat,
                address_mode_w: wgpu::AddressMode::Repeat,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                ..Default::default()
            }),
            rays: rays.cloned(),
            groups,
            depth,
            ran: Arc::new(AtomicU32::new(0)),
            unused: match (rays, snippets) {
                (Some(_), []) => &[15, 16, 17],
                (Some(_), _) => &[],
                (None, []) => &[4, 15, 16, 17],
                (None, _) => &[4],
            },
        }
    }
}

impl RenderPass for Quadrature {
    fn name(&self) -> &'static str {
        "CloudTestQuadrature"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if !ctx.written(self.sky.buffers[0]) {
            return Ok(());
        }
        let [frame, layers, changes, light_grid] = self.sky.buffers.map(|port| ctx.buffer(port));
        let [noise @ .., light, light_weather] = self.sky.volumes.map(|port| ctx.view(port));
        let mut entries = vec![
            (4, ctx.camera.as_entire_binding()),
            (5, frame.as_entire_binding()),
            (6, layers.as_entire_binding()),
            (11, wgpu::BindingResource::Sampler(&self.sampler)),
            (13, changes.as_entire_binding()),
            (14, self.depth.as_entire_binding()),
            (15, wgpu::BindingResource::TextureView(&light)),
            (16, light_grid.as_entire_binding()),
            (17, wgpu::BindingResource::TextureView(&light_weather)),
        ];
        if let Some(rays) = &self.rays {
            entries.push((1, rays.as_entire_binding()));
        }
        for (binding, view) in (7..).zip(&noise) {
            entries.push((binding, wgpu::BindingResource::TextureView(view)));
        }
        let entries: Vec<_> = entries
            .into_iter()
            .filter(|(binding, _)| !self.unused.contains(binding))
            .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
            .collect();
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("CloudTestQuadrature"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, Some(&group), &[]);
        pass.dispatch_workgroups(self.groups[0], self.groups[1], 1);
        self.ran.fetch_add(1, Ordering::Release);
        Ok(())
    }
}
