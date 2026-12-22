//! The cloud march's start jitter. A pattern made for neighbouring pixels,
//! read on the half-resolution pixels (every second one of the trace
//! lattice), lined up into regular stripes through the clouds
//! (Pulsar-Native#2259).

const TRACE: &str = include_str!("../src/shaders/cloud_trace.wgsl");

#[test]
fn the_march_is_jittered_by_blue_noise_on_the_trace_lattice() {
    assert!(
        TRACE.contains("let jitter = cloud_jitter(id.xy, params.frame);"),
        "jittered by trace texel, not by half-resolution pixel"
    );
    assert!(
        TRACE.contains(
            "return frame_sample1(texel, frame >> 2u, CLOUD_JITTER_DIMENSION + (frame & 3u));"
        ),
        "the frame's spatiotemporal blue noise, one sequence a pixel of the block"
    );
}
