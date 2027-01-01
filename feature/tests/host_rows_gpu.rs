//! The standalone hosts' atmosphere component mirrors whole rows: a field
//! without `#[gpu]` is left out of the packed record, and the passes then
//! reject the buffer and draw no sky. Needs a GPU adapter; skips without one.

use std::sync::Arc;

use helio_pass_sky::AtmosphereRow;
use helio_pass_sky::host_rows::AtmosphereComponent;
use pulsar_scenedb::gpu::{EngineGpuContext, SceneGpuConfig, SceneGpuStore};

#[test]
fn the_mirrored_atmosphere_row_is_as_large_as_the_contract_row() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        return;
    };
    let Ok((device, queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        ..Default::default()
    })) else {
        return;
    };
    let (device, queue) = (Arc::new(device), Arc::new(queue));
    let ctx = EngineGpuContext::new(device.clone(), queue);
    let store = SceneGpuStore::new(
        &ctx,
        SceneGpuConfig {
            classes: Vec::new(),
            tombstone_headroom: 0,
            max_cells_metadata: 0,
        },
    );
    AtmosphereComponent::register_gpu_columns_growable(&store, 4, &device);

    let id = AtmosphereComponent::packed_gpu_component_id();
    let rows = u64::from(store.growable_capacity_for_id(id).expect("registered"));
    let mut bytes = 0;
    store.with_growable_buffer_for_id(id, &mut |buffer| bytes = buffer.size());
    assert_eq!(bytes / rows, std::mem::size_of::<AtmosphereRow>() as u64);
}
