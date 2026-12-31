//!use frame_sky
//!use sky_layers
// What the game says of its clouds (`helio_pass_sky::changes`), for the
// frame's sky: where the wind had carried them at some time, so everyone in a
// game sees the same clouds and it knows where they are, and what it took from
// them or added. Runs after `resolve`, which carries them on by the frame's
// clock from there.

// One row (`CloudStateRow`): a sky's own word, or one change of its clouds.
struct CloudStateRow {
    // The word: how far the wind had carried the clouds (km). A change: its
    // middle then, from the planet's centre (km).
    at: vec3<f32>,
    // A change's radius (km). The word: how far the game's weather is from its
    // map's earlier time to the later one.
    radius: f32,
    // A change's amount (`CloudChange`). The word: the planet's weather's
    // phase.
    amount: f32,
    // One-based row of the atmosphere (`SkyPlan::row`). 0: nothing.
    sky: u32,
    // The word: when it was said, never 0. A change: 0.
    epoch: u32,
    // A change: how much of a tower it is (`CloudChange`). Below 0 it is a hole
    // at its own height (`HOLE` in `changes.rs`), below `HOLE` one that goes on
    // to the next row's.
    tall: f32,
}

const HOLE: f32 = -1.0;

@group(0) @binding(0) var<storage, read> rows: array<CloudStateRow>;
@group(0) @binding(1) var<storage, read> plan: SkyPlan;
@group(0) @binding(2) var<storage, read_write> layers: SkyLayersFrame;
@group(0) @binding(3) var<storage, read_write> cloud_changes: CloudChanges;
@group(0) @binding(4) var<storage, read> frame: SkyFrame;

// Puts the clouds where the wind had carried them after `drift` km, their
// planet's weather at `phase`.
fn carried(drift: vec3<f32>, phase: f32) {
    let own = layers.params;
    layers.cloud_groups_offset = vec4<f32>(fract(-(CLOUD_TURN * (drift / max(own.cloud_weather_scale, 1e-3)))), fract(phase));
    let meso = drift / max(own.cloud_mesoscale_scale, 1e-3);
    layers.cloud_meso_offset = vec4<f32>(fract(-(CLOUD_MESO_TURN_A * meso)), layers.cloud_meso_offset.w);
    layers.cloud_meso_fine_offset = vec4<f32>(fract(-(CLOUD_MESO_TURN_B * (meso * CLOUD_MESO_RATIO))), 0.0);
    layers.cloud_shape_offset = vec4<f32>(fract(-(CLOUD_TURN * (drift / max(own.cloud_shape_scale, 1e-3)))), 0.0);
    layers.cloud_detail_offset = vec4<f32>(
        fract(-(CLOUD_TURN * (drift / (CLOUD_DETAIL_TILE * max(own.cloud_detail_scale, 1e-3))))), 0.0);
    for (var i = 0u; i < CLOUD_MORE_DECKS; i++) {
        let deck = own.cloud_decks[i];
        let blown = CLOUD_TURN * drift;
        layers.cloud_deck_shape_offsets[i] = vec4<f32>(fract(-blown / max(deck.shape_scale, 1e-3)), 0.0);
        layers.cloud_deck_detail_offsets[i] = vec4<f32>(
            fract(-blown / (CLOUD_DETAIL_TILE * max(cloud_deck_wisps(deck), 1e-3))), 0.0);
    }
}

@compute @workgroup_size(1)
fn cloud_changes_resolve() {
    cloud_changes.count = 0u;
    cloud_changes.holes = 0u;
    if plan.row == 0u { return; }
    let count = arrayLength(&rows);
    for (var i = 0u; i < count; i++) {
        let word = rows[i];
        if word.sky != plan.row || word.epoch == 0u { continue; }
        layers.cloud_meso_fine_offset.w = word.radius;
        if f32(word.epoch) != layers.cloud_since.w {
            carried(word.at, word.amount);
            layers.cloud_since = vec4<f32>(0.0, 0.0, 0.0, f32(word.epoch));
        }
        break;
    }
    // The layer's bottom, as `cloud_layer_params` has it.
    let shell = frame.params.bottom_radius + layers.params.cloud_bottom;
    var found = 0u;
    var low = vec3<f32>(1e9);
    var high = vec3<f32>(-1e9);
    var holes = 0u;
    var holes_low = vec3<f32>(1e9);
    var holes_high = vec3<f32>(-1e9);
    var narrowest = 1e9;
    for (var i = 0u; i < count && found + holes < MOST_CLOUD_CHANGES; i++) {
        let row = rows[i];
        if row.sky != plan.row || row.epoch != 0u || row.radius <= 0.0 { continue; }
        // The wind blows straight on and the layer is round.
        let place = row.at + layers.cloud_since.xyz;
        if row.tall < 0.0 {
            holes++;
            cloud_changes.list[MOST_CLOUD_CHANGES - holes] = CloudChange(place, 1.0 / (row.radius * row.radius),
                clamp(row.amount, -1.0, 0.0), select(0.0, 1.0, row.tall < HOLE));
            holes_low = min(holes_low, place - row.radius);
            holes_high = max(holes_high, place + row.radius);
            narrowest = min(narrowest, row.radius);
            continue;
        }
        let at = normalize(place) * shell;
        cloud_changes.list[found] = CloudChange(at, 1.0 / (row.radius * row.radius),
            clamp(row.amount, -1.0, 1.0), clamp(row.tall, 0.0, 1.0));
        low = min(low, at - row.radius);
        high = max(high, at + row.radius);
        found++;
    }
    let half = (high - low) * 0.5;
    cloud_changes.around = vec4<f32>((low + high) * 0.5, dot(half, half));
    cloud_changes.count = found;
    if holes == 0u { return; }
    // Nothing follows the last one.
    cloud_changes.list[MOST_CLOUD_CHANGES - holes].tall = 0.0;
    let holes_half = (holes_high - holes_low) * 0.5;
    cloud_changes.holes_around = vec4<f32>((holes_low + holes_high) * 0.5, dot(holes_half, holes_half));
    cloud_changes.narrowest = narrowest;
    cloud_changes.holes = holes;
}
