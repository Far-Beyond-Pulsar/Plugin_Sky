//! The light of the air against the same air path traced, from thin air to
//! air so deep that no sunlight crosses it unscattered: the sky the pass draws
//! (its sky view, as the composite samples it) for directions all around the
//! eye. Skipped without a GPU.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use helio_core::graph::ports::{Buffer, Contract, Io, Port, PortDecl, Texture};
use helio_core::{PassContext, PortReads, RenderPass, Result as HelioResult};
use helio_frame_api::lighting::sky::{SKY_FRAME, SKY_SNIPPET, SKY_VIEW};
use helio_pass_sky::atmosphere::{ATMOSPHERE_MULTI_SCATTERING, ATMOSPHERE_TRANSMITTANCE};
use helio_pass_sky::AtmosphereRow;

mod common;
use common::{gpu, read, sun, Frames};

/// Directions of the sphere, 64 to a group.
const GROUPS: u32 = 4;
/// Paths of a channel from each direction, in a frame and in all.
const PATHS: u32 = 16;
const FRAMES: u32 = 32;

/// Each direction's sky as the pass draws it, then path traced.
const PATHS_WGSL: &str = r#"//!use frame_sky
@group(0) @binding(0) var<storage, read> sky_frame: SkyFrame;
@group(0) @binding(1) var sky_view_lut: texture_2d<f32>;
@group(0) @binding(2) var transmittance_lut: texture_2d<f32>;
@group(0) @binding(3) var lut_sampler: sampler;
@group(0) @binding(4) var<storage, read_write> out: array<vec4<f32>>;

var<private> draws: u32;
fn hash(x: u32) -> u32 {
    var h = x * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return (h >> 22u) ^ h;
}
fn draw() -> f32 {
    draws = hash(draws);
    return f32(draws >> 8u) / 16777216.0;
}
fn turned(dir: vec3<f32>, cosine: f32) -> vec3<f32> {
    let side = normalize(cross(dir, select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(dir.y) > 0.9)));
    let a = 2.0 * SKY_PI * draw();
    return normalize(dir * cosine + (side * cos(a) + cross(dir, side) * sin(a)) * sqrt(max(1.0 - cosine * cosine, 0.0)));
}

// The light along `ray` from `o` of a sun of one unit, in channel `c`.
fn traced(o: vec3<f32>, ray: vec3<f32>, sun: vec3<f32>, c: u32) -> f32 {
    let p = sky_frame.params;
    let most = p.rayleigh_scattering[c] + p.mie_scattering[c] + p.mie_absorption[c] + p.ozone_absorption[c];
    var x = o;
    var d = ray;
    var kept = 1.0;
    var light = 0.0;
    for (var i = 0u; i < 100000u; i++) {
        // Air this high up is thinner than the ground's: longer steps.
        let r = length(x);
        let low = max(p.bottom_radius, r - 0.2 * min(p.rayleigh_scale_height, p.mie_scale_height));
        let m = medium_at(p, low - p.bottom_radius);
        let bound = min(max(m.extinction[c] + p.ozone_absorption[c], 1e-6), most);
        let ground = ray_sphere(x, d, low);
        let far = select(ray_sphere(x, d, p.top_radius).y, ground.x, ground.x > 0.0);
        let step = -log(1.0 - draw()) / bound;
        if step >= far {
            if ground.x <= 0.0 { break; }
            x += d * far;
            if low > p.bottom_radius {
                x *= (low - 1e-3) / length(x);
                continue;
            }
            // The ground, an even white of its albedo.
            let up = normalize(x);
            x = up * p.bottom_radius * 1.000001;
            kept *= p.ground_albedo[c];
            if kept <= 0.0 { break; }
            light += kept / SKY_PI * max(dot(up, sun), 0.0)
                * sky_sun_transmittance_lut(p, transmittance_lut, lut_sampler, p.bottom_radius, dot(up, sun))[c];
            d = normalize(up + turned(up, draw() * 1.9999 - 0.9999));
            continue;
        }
        x += d * step;
        let here = medium_at(p, length(x) - p.bottom_radius);
        if draw() * bound >= here.extinction[c] { continue; }
        kept *= here.scattering[c] / here.extinction[c];
        // The dim ones end by chance.
        if kept < 0.1 {
            if draw() > 0.5 { break; }
            kept *= 2.0;
        }
        let r_x = length(x);
        let lit = sky_sun_transmittance_lut(p, transmittance_lut, lut_sampler, r_x, dot(x / r_x, sun))[c];
        let mie = here.mie[c] / here.scattering[c];
        let to_sun = dot(d, sun);
        light += kept * lit * mix(phase_rayleigh(to_sun), phase_mie(to_sun, p.mie_g), mie);
        let g = p.mie_g;
        if draw() < mie && abs(g) > 1e-3 {
            // Drawn from Henyey-Greenstein, and weighed to Cornette-Shanks.
            let s = (1.0 - g * g) / (1.0 - g + 2.0 * g * draw());
            let cosine = clamp((1.0 + g * g - s * s) / (2.0 * g), -1.0, 1.0);
            let drawn = (1.0 - g * g) / (4.0 * SKY_PI * pow(1.0 + g * g - 2.0 * g * cosine, 1.5));
            kept *= phase_mie(cosine, g) / drawn;
            d = turned(d, cosine);
        } else {
            var cosine = draw() * 2.0 - 1.0;
            for (var k = 0u; k < 32u && draw() * 2.0 > 1.0 + cosine * cosine; k++) { cosine = draw() * 2.0 - 1.0; }
            d = turned(d, cosine);
        }
    }
    return light;
}

@compute @workgroup_size(64)
fn paths(@builtin(global_invocation_id) id: vec3<u32>) {
    // Not before the air's transmittance is there: all of it at the top.
    if textureLoad(transmittance_lut, vec2<u32>(0u, 63u), 0).r <= 0.0 { return; }
    let n = arrayLength(&out) / 2u;
    let z = 1.0 - (f32(id.x) + 0.5) * 2.0 / f32(n);
    let a = f32(id.x) * 2.39996323;
    let q = sqrt(max(1.0 - z * z, 0.0));
    let d = vec3<f32>(q * cos(a), z, q * sin(a));
    let o = sky_frame.eye.xyz;
    let angles = sky_view_direction_angles(sky_frame, d);
    let drawn = textureSampleLevel(sky_view_lut, lut_sampler,
        sky_view_uv(sky_frame.params, length(o), angles.x, angles.y), 0.0).rgb;
    out[2u * id.x] = vec4<f32>(drawn, 0.0);
    let had = out[2u * id.x + 1u];
    draws = hash(id.x ^ hash(u32(had.w)));
    let sun = sky_frame.directional_lights[0].xyz;
    var light = vec3<f32>(0.0);
    for (var c = 0u; c < 3u; c++) {
        for (var k = 0u; k < PATHS; k++) { light[c] += traced(o, d, sun, c); }
    }
    light *= sky_frame.directional_lights[1].xyz / f32(PATHS);
    out[2u * id.x + 1u] = vec4<f32>(mix(had.rgb, light, 1.0 / (had.w + 1.0)), had.w + 1.0);
}
"#;

/// The sky as the pass draws it, then marched for that very direction: down the
/// sun's side from `ABOVE` degrees over the horizon to as far under it.
const COLUMN_WGSL: &str = r#"//!use frame_sky
@group(0) @binding(0) var<storage, read> sky_frame: SkyFrame;
@group(0) @binding(1) var sky_view_lut: texture_2d<f32>;
@group(0) @binding(2) var transmittance_lut: texture_2d<f32>;
@group(0) @binding(3) var lut_sampler: sampler;
@group(0) @binding(4) var<storage, read_write> out: array<vec4<f32>>;
@group(0) @binding(5) var multi_scattering_lut: texture_2d<f32>;

@compute @workgroup_size(64)
fn paths(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = sky_frame.params;
    let o = sky_frame.eye.xyz;
    let r = length(o);
    let sun = sky_frame.directional_lights[0].xyz;
    let share = (f32(id.x) + 0.5) / f32(arrayLength(&out) / 2u);
    let zenith = horizon_zenith(p, r) + radians(ABOVE) * (2.0 * share - 1.0);
    let azimuth = 0.7;
    let d = sky_view_basis(o / r, sun)
        * vec3<f32>(sin(zenith) * cos(azimuth), cos(zenith), sin(zenith) * sin(azimuth));
    let drawn = textureSampleLevel(sky_view_lut, lut_sampler, sky_view_uv(p, r, zenith, azimuth), 0.0).rgb;
    let segment = sky_segment(p, o, d, true);
    let s = sky_integrate(p, sun, transmittance_lut, multi_scattering_lut, lut_sampler, o, d,
        segment.x, segment.y, 32.0, true);
    var marched = s.radiance;
    if segment.z > 0.5 {
        marched += s.transmittance * p.ground_albedo * sky_ground_light(p, transmittance_lut,
            multi_scattering_lut, lut_sampler, dot(normalize(o + d * segment.y), sun));
    }
    marched *= sky_frame.directional_lights[1].xyz;
    out[2u * id.x] = vec4<f32>(drawn, zenith);
    out[2u * id.x + 1u] = vec4<f32>(marched, out[2u * id.x + 1u].w + 1.0);
}
"#;

struct Paths {
    decls: Vec<PortDecl>,
    frame: Port<Buffer>,
    images: Vec<Port<Texture>>,
    pipeline: wgpu::ComputePipeline,
    sampler: wgpu::Sampler,
    out: wgpu::Buffer,
    ran: Arc<AtomicU32>,
}

impl RenderPass for Paths {
    fn name(&self) -> &'static str {
        "Air paths"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if !ctx.written(self.frame) || !ctx.written(self.images[0]) {
            return Ok(());
        }
        let frame = ctx.buffer(self.frame);
        let images: Vec<_> = self.images.iter().map(|&image| ctx.view(image)).collect();
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let mut entries = vec![
            entry(0, frame.as_entire_binding()),
            entry(3, wgpu::BindingResource::Sampler(&self.sampler)),
            entry(4, self.out.as_entire_binding()),
        ];
        for (view, binding) in images.iter().zip([1, 2, 5]) {
            entries.push(entry(binding, wgpu::BindingResource::TextureView(view)));
        }
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Air paths"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut cmds = ctx.compute_cmds();
        let mut pass = cmds.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, Some(&group), &[]);
        pass.dispatch_workgroups(GROUPS, 1, 1);
        self.ran.fetch_add(1, Ordering::Release);
        Ok(())
    }
}

/// For each direction of `kernel`: the sky that the pass draws, then what the
/// kernel makes of it over `rounds` frames.
fn directions(
    row: AtmosphereRow,
    eye_km: f32,
    elevation: f32,
    kernel: &str,
    also: &[Contract<Texture>],
    rounds: u32,
) -> Vec<[[f32; 4]; 2]> {
    let gpu = gpu().expect("checked by the caller");
    let device = &gpu.device;
    let module = helio_core::shader::module_with(device, "Air paths", kernel, &[SKY_SNIPPET]);
    let mut io = Io::default();
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Air paths"),
        size: u64::from(GROUPS) * 64 * 32,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let ran = Arc::new(AtomicU32::new(0));
    let paths = Paths {
        frame: io.read("frame", SKY_FRAME),
        images: [SKY_VIEW, ATMOSPHERE_TRANSMITTANCE]
            .iter()
            .chain(also)
            .map(|&image| io.read(image.name, image))
            .collect(),
        decls: io.into_ports(),
        pipeline: device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Air paths"),
            layout: None,
            module: &module,
            entry_point: Some("paths"),
            compilation_options: Default::default(),
            cache: None,
        }),
        sampler: device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        }),
        out: out.clone(),
        ran: ran.clone(),
    };
    let suns = [sun(elevation, 40.0, [1.0; 3])];
    let mut frames = Frames::new(gpu, row, eye_km * 1000.0, &suns, |graph| {
        graph.add_pass(Box::new(paths));
    });
    frames.until(|| ran.load(Ordering::Acquire) > 0);
    for _ in 1..rounds {
        frames.frame(|_| ());
    }
    let seen = read(gpu, &out);
    assert!(seen[1][3] >= rounds as f32 / 2.0, "the air was not ready");
    seen.chunks(2).map(|s| [s[0], s[1]]).collect()
}

/// The mean light over the sky and over the ground as the pass draws it, as a
/// share of the path traced one, for each channel; then how far a direction is off on
/// average, as a share of the mean.
fn drawn(row: AtmosphereRow, eye_km: f32, elevation: f32) -> ([[f32; 3]; 2], f32) {
    let kernel = format!("{PATHS_WGSL}const PATHS: u32 = {PATHS}u;");
    let seen = directions(row, eye_km, elevation, &kernel, &[], FRAMES);
    let shares = [&seen[..seen.len() / 2], &seen[seen.len() / 2..]].map(|half| {
        std::array::from_fn(|c| {
            half.iter().map(|s| s[0][c]).sum::<f32>() / half.iter().map(|s| s[1][c]).sum::<f32>()
        })
    });
    let sum = |of: &dyn Fn(&[[f32; 4]; 2], usize) -> f32| -> f32 {
        seen.iter()
            .map(|s| (0..3).map(|c| of(s, c)).sum::<f32>())
            .sum()
    };
    let off = sum(&|s, c| (s[0][c] - s[1][c]).abs()) / sum(&|s, c| s[1][c]);
    (shares, off)
}

#[test]
fn the_air_is_as_bright_as_path_traced() {
    if gpu().is_none() {
        eprintln!("no GPU adapter; skipping");
        return;
    }
    let earth = AtmosphereRow::earth();
    let rayleigh = |green: f32| [0.428 * green, green, 2.441 * green];
    // Air that scatters `green` per km at the ground.
    let deep = |green: f32| AtmosphereRow {
        rayleigh_scattering: rayleigh(green),
        rayleigh_scale_height: 11.0,
        mie_scattering: [0.0; 3],
        mie_absorption: [0.0; 3],
        ozone_absorption: [0.0; 3],
        ground_albedo: [0.2; 3],
        ..earth
    };
    // Haze that scatters forwards and takes the blue, as Titan's.
    let haze = AtmosphereRow {
        rayleigh_scattering: rayleigh(0.059),
        rayleigh_scale_height: 20.0,
        mie_scattering: [0.030, 0.028, 0.018],
        mie_scale_height: 40.0,
        mie_absorption: [0.002, 0.010, 0.032],
        mie_g: 0.65,
        ozone_absorption: [0.0; 3],
        ground_albedo: [0.14, 0.09, 0.05],
        bottom_radius: 2574.7,
        top_radius: 2974.7,
        ..earth
    };
    // As Saturn's: along its ground it is thousands of mean free paths thick.
    let giant = AtmosphereRow {
        rayleigh_scattering: rayleigh(0.044),
        rayleigh_scale_height: 95.0,
        mie_scattering: [0.150, 0.146, 0.130],
        mie_scale_height: 95.0,
        mie_absorption: [0.0003, 0.0025, 0.011],
        mie_g: 0.7,
        bottom_radius: 60_020.0,
        top_radius: 60_820.0,
        ..haze
    };
    // The most a channel's mean may be off, over the sky and over the ground.
    // The last air is 40 mean free paths deep in blue: nearly nothing is left there.
    for (name, row, eye, elevation, most) in [
        ("Earth", earth, 0.002, 50.0, 0.05),
        ("Earth, a low sun", earth, 0.002, 4.0, 0.07),
        ("Mars", AtmosphereRow::mars(), 0.002, 40.0, 0.1),
        ("haze", haze, 0.002, 40.0, 0.1),
        ("a giant's haze", giant, 100.0, 40.0, 0.2),
        ("deep", deep(0.4), 0.002, 50.0, 0.1),
        ("very deep, halfway up", deep(1.5), 20.0, 50.0, 0.05),
        ("very deep", deep(1.5), 0.002, 50.0, 0.2),
    ] {
        let (shares, off) = drawn(row, eye, elevation);
        let [sky, ground] = shares;
        println!(
            "{name}: sky {sky:.3?} of the paths', ground {ground:.3?}, a direction off by {off:.3}"
        );
        for share in shares.into_iter().flatten() {
            assert!(
                (share - 1.0).abs() < most,
                "{name}: {share} of the path traced light"
            );
        }
        // With the noise of the paths, which grows with the depth.
        assert!(off < 0.2, "{name}: a direction off by {off}");
    }
}

/// The light of the sky is kept in rows of a table and drawn in lines between
/// them: rows too far apart show as lines along the horizon.
#[test]
fn the_sky_has_no_lines_from_any_height() {
    if gpu().is_none() {
        eprintln!("no GPU adapter; skipping");
        return;
    }
    let kernel = format!("{COLUMN_WGSL}const ABOVE: f32 = 30.0;");
    let mut worst = 0.0_f32;
    for eye in [0.002, 1.0, 10.0, 25.0, 40.0, 60.0, 90.0, 99.0] {
        let row = AtmosphereRow::earth();
        let seen = directions(row, eye, 40.0, &kernel, &[ATMOSPHERE_MULTI_SCATTERING], 8);
        let most = seen.iter().map(|s| s[1][2]).fold(0.0, f32::max);
        // Where there is light, over the horizon and under it.
        let off = [&seen[..seen.len() / 2], &seen[seen.len() / 2..]].map(|half| {
            let lit = half.iter().filter(|s| s[1][2] > 0.02 * most);
            lit.map(|s| (s[0][2] / s[1][2] - 1.0).abs())
                .fold(0.0, f32::max)
        });
        println!("{eye} km up: off by {off:.4?}, over the horizon and under it");
        worst = worst.max(off[0].max(off[1]));
    }
    assert!(worst < 0.02, "{worst}");
}
