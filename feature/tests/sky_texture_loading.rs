//! A panorama decodes on a worker and is taken by a later frame, so the cache
//! says it is loading until then.

use std::time::{Duration, Instant};

use helio_pass_sky::sky_texture::{source, SkyTextureCache};

mod common;

#[test]
fn a_panorama_being_decoded_asks_for_frames_until_it_is_taken() {
    let Some(gpu) = common::gpu() else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: sky texture loading");
        return;
    };
    let mut cache = SkyTextureCache::new(&gpu.device);
    assert!(!cache.loading());
    // A code no file has: the decode fails, which ends the load too.
    let code = 0x1234_5678;
    cache.view(&gpu.device, &gpu.queue, code);
    assert!(cache.loading());
    let started = Instant::now();
    while cache.loading() {
        assert!(started.elapsed() < Duration::from_secs(60), "never ended");
        std::thread::sleep(Duration::from_millis(5));
        cache.view(&gpu.device, &gpu.queue, code);
    }
    // Asking for one that already failed gives up the decode of another.
    cache.view(&gpu.device, &gpu.queue, code + 1);
    assert!(cache.loading());
    cache.view(&gpu.device, &gpu.queue, code);
    assert!(!cache.loading());
}
