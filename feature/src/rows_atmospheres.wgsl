// Atmosphere rows' placement (`helio_scene_join::Placement`): a planet placed
// at its owner is centred on the owner's position. Every one says which
// coordinate space its owner is in.
const PLACEMENT_CENTER: u32 = 1u;
const SPACE_WORD: u32 = 115u; // `AtmosphereRow::space`
const TURN_WORD: u32 = 132u; // `AtmosphereRow::planet_turn`

// The quaternion of `object_rotation`: `Ry(yaw) * Rx(pitch) * Rz(roll)`.
fn turn_of(t: ObjectTransform) -> vec4<f32> {
    let half = vec3<f32>(t.rotation[0], t.rotation[1], t.rotation[2]) * (3.14159265358979 / 360.0);
    let s = sin(half);
    let c = cos(half);
    // Yaw, then pitch.
    let a = vec4<f32>(c.y * s.x, s.y * c.x, -s.y * s.x, c.y * c.x);
    return vec4<f32>(a.x * c.z + a.y * s.z, a.y * c.z - a.x * s.z, a.z * c.z + a.w * s.z, a.w * c.z - a.z * s.z);
}

// Planet centres are world anchors (an atmosphere row's `center`), which the
// pass rebases: the owner's world position is added to the row's own centre
// (words 0..2) when word 3 says so.
fn placement_write(row: u32, output: u32) {
    let source = source_base(row);
    if sources[source + 3u] == PLACEMENT_CENTER {
        let center = object_position(transforms[owners[row].owner_index]);
        rows_out[output] = bitcast<u32>(bitcast<f32>(sources[source]) + center.x);
        rows_out[output + 1u] = bitcast<u32>(bitcast<f32>(sources[source + 1u]) + center.y);
        rows_out[output + 2u] = bitcast<u32>(bitcast<f32>(sources[source + 2u]) + center.z);
        let turn = turn_of(transforms[owners[row].owner_index]);
        for (var k = 0u; k < 4u; k++) {
            rows_out[output + TURN_WORD + k] = bitcast<u32>(turn[k]);
        }
    }
    rows_out[output + SPACE_WORD] = owner_space(row);
}
