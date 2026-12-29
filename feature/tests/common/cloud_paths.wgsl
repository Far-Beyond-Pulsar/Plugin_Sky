// Light walked through the clouds' own density: what their light networks are
// fitted to, and what the clouds a view shows are held to
// (`common::cloud_truth`). Appended to `cloud_rays.wgsl`, whose bindings and
// `from_planet` world it is in: km from the planet's centre.

// How far round the origin a path goes before it counts as out of the clouds
// (km): a low sun's light crosses the layer that far.
const TRUTH_FAR: f32 = 40.0;
const TRUTH_BOUNCES: u32 = 4096u;
// Bounces that all look for the sun; of the later ones every fourth does.
const TRUTH_SURE: u32 = 4u;

var<private> draws: u32;
// The decks of clouds light walks through, how many they are, the radii they lie
// between (km), and how much light the droplets of each keep.
var<private> truth_decks: array<CloudLayerParams, 4>;
var<private> truth_count: u32;
var<private> truth_span: vec2<f32>;
var<private> truth_keeps: array<vec4<f32>, 4>;
// The deck of the droplet a walk met last.
var<private> truth_met: u32;

// Light walks through every deck of the sky.
fn truth_sky() {
    truth_count = 0u;
    for (var k = 0u; k <= CLOUD_MORE_DECKS; k++) {
        if !cloud_deck_on(layers, k) { continue; }
        let deck = cloud_deck_params(sky_frame.params, layers, k);
        truth_decks[truth_count] = deck;
        truth_keeps[truth_count] = deck.albedo.xyzz;
        truth_count++;
    }
    truth_span = cloud_decks_span(sky_frame.params, layers);
}

fn draw() -> f32 {
    draws = frame_hash(draws);
    return frame_unit(frame_hash(draws ^ 0x5bd1e995u));
}

fn truth_turned(dir: vec3<f32>, cosine: f32) -> vec3<f32> {
    let side = normalize(cross(dir, select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(dir.y) > 0.9)));
    let a = 2.0 * SKY_PI * draw();
    return normalize(dir * cosine + (side * cos(a) + cross(dir, side) * sin(a)) * sqrt(max(1.0 - cosine * cosine, 0.0)));
}

// A way on from `dir`, by the droplets' phase function.
fn truth_scattered(dir: vec3<f32>) -> vec3<f32> {
    let g = select(CLOUD_FORWARD, CLOUD_BACK, draw() < CLOUD_BACK_SHARE);
    let s = (1.0 - g * g) / (1.0 - g + 2.0 * g * draw());
    return truth_turned(dir, clamp((1.0 + g * g - s * s) / (2.0 * g), -1.0, 1.0));
}

// Where a walk along `dir` meets a droplet, `far` km round the origin at most:
// xyz, and w 0; or how it leaves, w 1 to the sky, 2 to the ground.
fn truth_walk(from_p: vec3<f32>, dir: vec3<f32>, far: f32) -> vec4<f32> {
    var p = from_p;
    var most = 0.0;
    for (var k = 0u; k < truth_count; k++) { most += truth_decks[k].extinction; }
    for (var i = 0u; i < 65536u; i++) {
        let r = length(p);
        let rises = dot(p, dir) > 0.0;
        if r >= truth_span.y && rises { return vec4<f32>(p, 1.0); }
        if r <= truth_span.x && !rises { return vec4<f32>(p, 2.0); }
        if max(abs(p.x), abs(p.z)) > far { return vec4<f32>(p, select(2.0, 1.0, rises)); }
        p -= dir * (log(1.0 - draw()) / most);
        var left = draw() * most;
        for (var k = 0u; k < truth_count; k++) {
            left -= truth_decks[k].extinction * cloud_density(truth_decks[k], p, 0.0, true).density;
            if left < 0.0 {
                truth_met = k;
                return vec4<f32>(p, 0.0);
            }
        }
    }
    return vec4<f32>(p, 1.0);
}

// What reaches the eye along `view` from the droplets at `p`, per unit of the
// light each gets, by `paths` paths, for four albedos (`truth_keeps`).
struct TruthLight {
    // Of the sun's irradiance: how much of the paths' starts it reaches, and
    // what is scattered more than once.
    lit: f32,
    sun: vec4<f32>,
    // Of an even sky above and an even ground below.
    sky: vec4<f32>,
    ground: vec4<f32>,
}

fn truth_light(p: vec3<f32>, view: vec3<f32>, toward_sun: vec3<f32>, paths: u32) -> TruthLight {
    var got = TruthLight(0.0, vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    for (var path = 0u; path < paths; path++) {
        got.lit += f32(truth_walk(p, toward_sun, TRUTH_FAR).w == 1.0);
        var q = p;
        // Light goes the other way, and as likely.
        var dir = truth_scattered(view);
        var kept = vec4<f32>(1.0);
        for (var bounce = 0u; bounce < TRUTH_BOUNCES; bounce++) {
            let walked = truth_walk(q, dir, TRUTH_FAR);
            if walked.w == 1.0 { got.sky += kept; break; }
            if walked.w == 2.0 { got.ground += kept; break; }
            q = walked.xyz;
            kept *= truth_keeps[truth_met];
            let sure = bounce < TRUTH_SURE;
            if sure || draw() < 0.25 {
                if truth_walk(q, toward_sun, TRUTH_FAR).w == 1.0 {
                    got.sun += kept * cloud_phase(dot(dir, toward_sun), 1.0) * select(4.0, 1.0, sure);
                }
            }
            dir = truth_scattered(dir);
        }
    }
    let each = 1.0 / f32(paths);
    return TruthLight(got.lit * each, got.sun * each, got.sky * each, got.ground * each);
}
