//!use helio_prelude
//!use frame_hash
//!use frame_ray_stream
//!use frame_surface
//!use frame_ray_surface
//!use frame_ray_medium
//!use frame_ray_medium_track
//!use frame_sky
//!use sky_layers
//!use atmosphere_clouds
// The clouds on the frame's ray streams: where a ray meets the layer or the
// cirrus over it (`frame_ray_medium`), at the noise's finest detail whatever
// the ray's width. The air itself is not met here.

@group(0) @binding(0) var<storage, read> header: RayStreamHeader;
@group(0) @binding(1) var<storage, read> rays: array<SceneRay>;
@group(0) @binding(2) var<storage, read_write> hits: array<SceneHit>;
@group(0) @binding(3) var<storage, read_write> surfaces: array<SceneSurface>;
@group(0) @binding(4) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(5) var<storage, read> sky_frame: SkyFrame;
@group(0) @binding(6) var<storage, read> layers: SkyLayersFrame;
@group(0) @binding(7) var cloud_planet_weather: texture_cube_array<f32>;
@group(0) @binding(8) var cloud_weather: texture_3d<f32>;
@group(0) @binding(9) var cloud_shape: texture_3d<f32>;
@group(0) @binding(10) var cloud_detail: texture_3d<f32>;
@group(0) @binding(11) var cloud_noise_sampler: sampler;
// x: this tracer's id.
@group(0) @binding(12) var<uniform> tracer: vec4<u32>;
@group(0) @binding(13) var<storage, read> cloud_changes: CloudChanges;

// The cirrus is a sheet with an optical depth: half the thickness it is
// given here (km), so light can scatter within it.
const CIRRUS_HALF: f32 = 0.05;
// The farthest a ray looks for clouds (km). Past the layer's horizon from
// high up; the walk's own steps end a grazing ray of thick weather sooner.
const CLOUD_RAY_REACH: f32 = 2000.0;

var<private> clouds: CloudLayerParams;
// Whether the cirrus is being walked (else the layer).
var<private> in_cirrus: bool;

// Frame metres to kilometres from the planet's centre.
fn from_planet(p: vec3<f32>) -> vec3<f32> {
    return sky_frame.eye.xyz + (p - cameras[0].position_near.xyz) * 0.001;
}

// Per km: the walk below is in km from the planet's centre.
fn medium_extinction(x: vec3<f32>) -> f32 {
    if in_cirrus { return cirrus_depth(clouds, x, 0.0) / (2.0 * CIRRUS_HALF); }
    return cloud_density(clouds, x, 0.0, true).density * clouds.extinction;
}

// Where `ray` (km) meets the medium between the spheres of radii `inner` and
// `outer`, before `end` (below 0: nowhere): down through the shell, then up
// through it again where the ray misses the ground.
fn shell_met(ray: SceneRay, inner: f32, outer: f32, end: f32, most: f32, seed: u32) -> f32 {
    let far = ray_sphere(ray.origin, ray.dir, outer);
    if far.y <= 0.0 { return -1.0; }
    if length(ray.origin) <= clouds.planet_radius && dot(ray.origin, ray.dir) < 0.0 { return -1.0; }
    let ground = ray_sphere(ray.origin, ray.dir, clouds.planet_radius);
    let stop = min(min(far.y, end), select(end, ground.x, ground.x > 0.0));
    let start = max(far.x, 0.0);
    let near = ray_sphere(ray.origin, ray.dir, inner);
    if near.y <= 0.0 { return medium_track(ray, start, stop, most, seed); }
    if near.x > start {
        let t = medium_track(ray, start, min(near.x, stop), most, seed);
        if t >= 0.0 { return t; }
    }
    return medium_track(ray, near.y, stop, most, frame_hash(seed));
}

// The nearest cloud `ray` meets before `end` metres, in metres (below 0:
// none). `clouds.albedo` is then that cloud's.
fn cloud_met(ray: SceneRay, end: f32) -> f32 {
    if !sky_has_clouds(sky_frame.planet) { return -1.0; }
    var km = ray;
    km.origin = from_planet(ray.origin);
    let seed = medium_seed(ray, tracer.x);
    var met = -1.0;
    var reach = min(end * 0.001, CLOUD_RAY_REACH);
    var albedo = vec3<f32>(1.0);
    in_cirrus = false;
    for (var k = 0u; k <= CLOUD_MORE_DECKS; k++) {
        if !cloud_deck_on(k) { continue; }
        clouds = cloud_deck_params(sky_frame.params, k);
        let t = shell_met(km, clouds.inner, clouds.outer, reach, clouds.extinction, frame_hash(seed + k));
        if t < 0.0 { continue; }
        met = t;
        reach = t;
        albedo = clouds.albedo;
    }
    clouds = cloud_layer_params(sky_frame.params);
    if clouds.cirrus > 0.0 {
        in_cirrus = true;
        let t = shell_met(km, clouds.cirrus_radius - CIRRUS_HALF, clouds.cirrus_radius + CIRRUS_HALF, reach,
            CLOUD_CIRRUS_DEPTH / (2.0 * CIRRUS_HALF), frame_hash(seed ^ 0xc1220u));
        if t >= 0.0 {
            met = t;
            albedo = clouds.albedo;
        }
    }
    clouds.albedo = albedo;
    return met * 1000.0;
}

@compute @workgroup_size(RAY_STREAM_GROUP)
fn trace_nearest(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = ray_stream_row(id);
    if row >= header.count { return; }
    let ray = rays[row];
    if ray.t_max <= 0.0 { return; }
    let t = cloud_met(ray, scene_hit_reach(ray, hits[row]));
    if t < 0.0 { return; }
    // One of the phase's two lobes, by its share.
    let forward = medium_unit(medium_seed(ray, tracer.x), 0xffffu) >= CLOUD_BACK_SHARE;
    hits[row] = scene_nearest(tracer.x, t, false, 0u, 0u, 0u);
    surfaces[row] = scene_medium_pack(SceneMedium(
        clouds.albedo,
        select(CLOUD_BACK, CLOUD_FORWARD, forward),
        vec3<f32>(0.0),
    ));
}

@compute @workgroup_size(RAY_STREAM_GROUP)
fn trace_occlusion(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = ray_stream_row(id);
    if row >= header.count { return; }
    let ray = rays[row];
    // Stopped already.
    if ray.t_max <= 0.0 || hits[row].t > 0.0 { return; }
    let t = cloud_met(ray, ray.t_max);
    if t >= 0.0 { hits[row] = scene_occlusion_at(hits[row], vec3<f32>(0.0), t); }
}
