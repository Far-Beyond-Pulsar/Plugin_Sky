//! Regression coverage for the sky texture layer's place in the composite
//! shader, and for the lights the sky keeps honouring.

#![expect(clippy::disallowed_methods)]

use helio_pass_sky::sky_texture::{
    build_image, decode, direction_to_uv, file_path, file_source, rotation, source, MAX_WIDTH,
};
use helio_pass_sky::AtmosphereRow;
use std::path::{Path, PathBuf};

const COMPOSITE: &str = include_str!("../src/shaders/atmosphere_composite.wgsl");
const LAYERS: &str = include_str!("../src/shaders/sky_layers.wgsl");
const LUTS: &str = include_str!("../src/shaders/atmosphere_luts.wgsl");

fn body_of<'a>(source: &'a str, function: &str) -> &'a str {
    let start = source
        .find(function)
        .unwrap_or_else(|| panic!("{function} exists"));
    let rest = &source[start..];
    let end = rest[1..].find("\nfn ").map(|i| i + 1).unwrap_or(rest.len());
    &rest[..end]
}

#[test]
fn composite_layers_the_panorama_under_the_procedural_sky() {
    let texture = COMPOSITE
        .find("sky_texture_radiance(d, pixel_angle)")
        .unwrap();
    let disks = COMPOSITE
        .find("radiance += directional_disk_radiance(d, through)")
        .unwrap();
    let stars = COMPOSITE
        .find("radiance += night_radiance(layers.night_from_world * d, ")
        .unwrap();
    assert!(
        texture < disks && disks < stars,
        "panorama, then emitter disks, then stars"
    );
    assert!(
        COMPOSITE.contains("radiance += sky_texture_radiance"),
        "additive: it never replaces the atmosphere"
    );
    // The panorama and the procedural stars are separate switches.
    assert!(!body_of(LUTS, "fn resolve").contains("night_sky_enabled"));
    assert!(
        COMPOSITE.contains("layers.night.x"),
        "the panorama and the stars fade by the darkness `resolve` folded from every light"
    );
    assert!(!body_of(COMPOSITE, "fn sky_texture_radiance").contains("night_sky_enabled"));
    // It uses the wrapping sampler, not the clamped LUT sampler.
    assert!(body_of(COMPOSITE, "fn sky_texture_radiance").contains("sky_sampler"));
}

/// The density control thickens the air in front of surfaces and clouds, and
/// leaves the sky's own tables alone (Pulsar-Native#2260).
#[test]
fn aerial_perspective_density_scales_only_the_air_in_front() {
    for function in ["fn aerial_kernel", "fn sky_view_kernel", "fn sky_along"] {
        assert_eq!(
            body_of(LUTS, function).contains("sky_aerial_air"),
            function == "fn aerial_kernel",
            "{function}"
        );
    }
    assert!(body_of(COMPOSITE, "fn march_air").contains("if limit < NO_GEOMETRY"));
}

#[test]
fn composite_keeps_every_directional_light() {
    for function in [
        "fn march_air",
        "fn directional_disk_radiance",
        "fn emitter_disk_radiance",
    ] {
        assert!(
            body_of(COMPOSITE, function).contains("directional_light_count.x"),
            "{function} loops over all the lights"
        );
    }
    assert!(
        !COMPOSITE.contains("directional_lights[0]"),
        "no first-light-only lighting"
    );
    // The darkness every fade follows sums every light, once a frame.
    assert!(
        body_of(LUTS, "fn resolve").contains("daylight += dot(light.radiance.rgb, SKY_LUMINANCE)"),
        "the darkness counts every directional light"
    );
}

#[test]
fn the_wgsl_orientation_matches_the_rust_reference() {
    let wgsl = body_of(LAYERS, "fn sky_orientation");
    assert!(wgsl.contains("return ry * rx * rz;"));
    let sampled = body_of(COMPOSITE, "fn sky_texture_radiance");
    assert!(sampled.contains("layers.panorama_from_world * d"));
    assert!(sampled.contains("atan2(t.x, -t.z)"));
    assert!(sampled.contains("0.5 - asin(clamp(t.y, -1.0, 1.0))"));
}

fn close(a: [f32; 2], b: [f32; 2]) -> bool {
    (a[0] - b[0]).abs() < 1e-4 && (a[1] - b[1]).abs() < 1e-4
}

#[test]
fn equirect_mapping_covers_the_whole_sky() {
    let id = rotation(0.0, 0.0, 0.0);
    assert!(close(direction_to_uv(id, [0.0, 0.0, -1.0]), [0.5, 0.5]));
    // u is arbitrary at the poles; only the row matters there.
    assert!(direction_to_uv(id, [0.0, 1.0, 0.0])[1].abs() < 1e-4);
    assert!((direction_to_uv(id, [0.0, -1.0, 0.0])[1] - 1.0).abs() < 1e-4);
    assert!(close(direction_to_uv(id, [1.0, 0.0, 0.0]), [0.75, 0.5]));
    assert!(close(direction_to_uv(id, [-1.0, 0.0, 0.0]), [0.25, 0.5]));
}

#[test]
fn yaw_turns_the_panorama_about_the_vertical_axis() {
    let d = [0.0, 0.3, -1.0];
    let before = direction_to_uv(rotation(0.0, 0.0, 0.0), d);
    let after = direction_to_uv(rotation(std::f32::consts::FRAC_PI_2, 0.0, 0.0), d);
    assert!((before[1] - after[1]).abs() < 1e-5, "height is unchanged");
    let shift = (after[0] - before[0]).rem_euclid(1.0);
    assert!(
        (shift - 0.25).abs() < 1e-4 || (shift - 0.75).abs() < 1e-4,
        "a quarter turn moves u by a quarter: {shift}"
    );
}

#[test]
fn rotation_is_orthonormal() {
    let r = rotation(0.4, -0.7, 1.1);
    for a in 0..3 {
        for b in 0..3 {
            let dot: f32 = (0..3).map(|k| r[a][k] * r[b][k]).sum();
            assert!((dot - if a == b { 1.0 } else { 0.0 }).abs() < 1e-5);
        }
    }
}

/// The row's hash stops before `sky_yaw`. From there on are the words no table
/// is built from: how the night sky is turned, the shooting stars' style, the
/// constellation lines, and whether the clouds shade the sun
/// and what a ray that misses towards the ground returns. A sky turning every frame rebuilds no table. A
/// field a table is built from belongs before `sky_yaw`.
#[test]
fn a_turning_sky_is_outside_the_hash_that_rebuilds_the_tables() {
    use helio_pass_sky::atmosphere::HASHED_ROW_WORDS;
    let row = AtmosphereRow::earth();
    let turned = AtmosphereRow {
        sky_yaw: 1.0,
        sky_pitch: 2.0,
        sky_roll: 3.0,
        shooting_star_style: 1,
        shooting_star_flare: 4.0,
        shooting_star_trail: 5.0,
        shooting_star_afterglow: 6.0,
        shooting_star_heat: 7.0,
        constellation_lines_enabled: 1,
        constellation_brightness: 8.0,
        constellation_reach: 9.0,
        constellation_selectivity: 10.0,
        clouds_unshaded_sun: 1,
        miss_ground_black: 1,
        ..row
    };
    let hashed = |row: &AtmosphereRow| {
        bytemuck::cast_slice::<u8, u32>(bytemuck::bytes_of(row))[..HASHED_ROW_WORDS].to_vec()
    };
    assert_eq!(hashed(&row), hashed(&turned));
    assert_eq!(
        HASHED_ROW_WORDS * 4,
        std::mem::offset_of!(AtmosphereRow, sky_yaw)
    );
    // The table kernels read none of the unhashed words but the orientation,
    // which `resolve` turns into matrices every frame.
    for field in [
        "shooting_star_style",
        "shooting_star_flare",
        "shooting_star_trail",
        "shooting_star_afterglow",
        "shooting_star_heat",
        "constellation_",
    ] {
        assert!(!LUTS.contains(field), "a table kernel reads {field}");
    }
    assert!(body_of(LUTS, "fn resolve")
        .contains("row_hash(first, PLACE_WORDS, resolve_input.row_words.y)"));
}

#[test]
fn files_get_stable_distinct_codes() {
    let a = file_source(Path::new("sky_a.exr"));
    let b = file_source(Path::new("sky_b.hdr"));
    assert_ne!(a, b);
    assert_eq!(a, file_source(Path::new("sky_a.exr")));
    assert_ne!(a & source::FILE, 0);
    assert_eq!(file_path(a).unwrap(), PathBuf::from("sky_a.exr"));
    assert_eq!(file_source(Path::new("")), source::NONE);
    assert!(file_path(source::NONE).is_none());
}

#[test]
fn size_cap_and_mip_chain() {
    let image = build_image(
        2 * MAX_WIDTH,
        MAX_WIDTH,
        vec![0.5; (2 * MAX_WIDTH * MAX_WIDTH * 3) as usize],
    );
    assert_eq!((image.width, image.height), (MAX_WIDTH, MAX_WIDTH / 2));
    assert_eq!(image.mips.len(), 13);
    assert_eq!(image.mips[0].len() as u32, MAX_WIDTH * (MAX_WIDTH / 2) * 4);
    assert_eq!(half::f16::from_bits(image.mips[12][0]).to_f32(), 0.5);
}

/// Writes a small Radiance HDR panorama whose pixels are `value` into the
/// temp dir and returns its path.
fn write_hdr(name: &str, value: f32) -> PathBuf {
    use image::codecs::hdr::HdrEncoder;
    let (w, h) = (8usize, 4usize);
    let pixels = vec![image::Rgb([value, value * 0.5, value * 0.25]); w * h];
    let dir = std::env::temp_dir().join("pulsar_sky_tests");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{}_{name}.hdr", std::process::id()));
    let file = std::fs::File::create(&path).unwrap();
    HdrEncoder::new(std::io::BufWriter::new(file))
        .encode(&pixels, w, h)
        .unwrap();
    path
}

#[test]
fn a_project_hdr_decodes_as_linear_light_with_a_mip_chain() {
    let path = write_hdr("linear", 4.0);
    let image = decode(file_source(&path)).unwrap();
    assert_eq!((image.width, image.height), (8, 4));
    assert_eq!(image.mips.len(), 4);
    // HDR is scene-linear: no sRGB curve, values above 1 survive.
    let red = half::f16::from_bits(image.mips[0][0]).to_f32();
    assert!((red - 4.0).abs() < 0.1, "red was {red}");
    let _ = std::fs::remove_file(path);
}

#[test]
fn a_missing_file_is_an_error_not_a_panic() {
    assert!(decode(file_source(Path::new("definitely/not/here.hdr"))).is_err());
    assert!(decode(source::NONE).is_err());
}

#[test]
fn night_follows_light_brightness_not_a_horizon_test() {
    let resolve = body_of(LUTS, "fn resolve");
    // Brightness (luminance) of every light, weighted by elevation.
    assert!(resolve.contains("daylight += dot(light.radiance.rgb, SKY_LUMINANCE)"));
    assert!(resolve.contains("sky_darkness_of(daylight)"));
    assert!(!COMPOSITE.contains("sky_is_night"));
    // Stars and the texture share the same fade.
    let composite = body_of(COMPOSITE, "fn composite");
    assert!(composite.contains("let darkness = max(layers.night.x, "));
    for layer in ["night_radiance(", "sky_texture_radiance("] {
        let drawn = composite
            .lines()
            .find(|line| line.contains(layer))
            .expect(layer);
        assert!(drawn.contains("* darkness"), "{drawn}");
    }
}
