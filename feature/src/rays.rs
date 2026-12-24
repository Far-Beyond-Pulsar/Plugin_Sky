//! The clouds on the frame's ray streams (`helio_frame_api::rays::stream`):
//! one medium's tracer, for a consumer whose rays cross media (the reference
//! path tracer). It reads the density the trace marches
//! (`shaders/clouds_common.wgsl`) and nothing of how the trace lights it:
//! what the clouds' stand-in for multiple scattering is checked against. The
//! air between the clouds and the eye is not a medium of its own here.

use std::sync::Arc;

use helio_core::gpu_cache::GpuCache;
use helio_core::shader::DeferredCompute;
use helio_core::{PassContext, RenderPass, ResourceKey, Result as HelioResult};
use helio_frame_api::rays::stream::{self, RayClass, Stream, Tracer, TracerId};
use wgpu::util::DeviceExt;

use crate::atmosphere::{SKY_FRAME, SKY_LAYERS, SKY_LAYERS_SNIPPET, SKY_SNIPPET};
use crate::clouds::{
    ATMOSPHERE_CLOUD_DETAIL, ATMOSPHERE_CLOUD_PLANET_WEATHER, ATMOSPHERE_CLOUD_SHAPE,
    ATMOSPHERE_CLOUD_WEATHER, CLOUDS_SNIPPET,
};

/// What of the sky the tracer reads, published by the atmosphere's pass.
const SKY_READS: [&str; 6] = [
    SKY_FRAME,
    SKY_LAYERS,
    ATMOSPHERE_CLOUD_PLANET_WEATHER,
    ATMOSPHERE_CLOUD_WEATHER,
    ATMOSPHERE_CLOUD_SHAPE,
    ATMOSPHERE_CLOUD_DETAIL,
];

/// The clouds' tracer, for `RegisterRayTracer::medium_tracer`.
pub fn tracer() -> Tracer {
    Tracer {
        name: "clouds",
        supported: Arc::new(|_| true),
        trace: Arc::new(|build, stream, id| {
            let pass = CloudRaysPass::new(build.env.device, stream, id);
            build.graph.add_pass(Box::new(pass));
            Ok(())
        }),
        // The trace writes a meeting's row as it takes the ray.
        surface: Arc::new(|_, _, _| Ok(())),
    }
}

/// One stream's rays through the clouds.
pub struct CloudRaysPass {
    stream: Stream,
    trace: DeferredCompute,
    tracer: wgpu::Buffer,
    sampler: wgpu::Sampler,
    cache: GpuCache,
    reads: &'static [&'static str],
    writes: &'static [&'static str],
}

impl CloudRaysPass {
    pub fn new(device: &wgpu::Device, stream: &Stream, id: TracerId) -> Self {
        let module = helio_core::shader::module_with(
            device,
            "Cloud rays",
            helio_core::include_wgsl!("shaders/cloud_rays.wgsl"),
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
        );
        let mut writes = vec![stream.hits];
        writes.extend(stream.surfaces);
        let mut reads = vec![stream.header, stream.rays];
        reads.extend(&writes);
        Self {
            trace: helio_core::shader::create_compute_pipeline_deferred(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some("Cloud rays"),
                    layout: None,
                    module: &module,
                    entry_point: Some(match stream.class {
                        RayClass::Nearest => "trace_nearest",
                        RayClass::Occlusion => "trace_occlusion",
                    }),
                    compilation_options: Default::default(),
                    cache: None,
                },
            ),
            tracer: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Cloud rays"),
                contents: bytemuck::bytes_of(&[id.0, 0, 0, 0]),
                usage: wgpu::BufferUsages::UNIFORM,
            }),
            sampler: crate::clouds::noise_sampler(device),
            cache: GpuCache::new(),
            reads: helio_frame_api::static_names(&reads),
            writes: helio_frame_api::static_names(&writes),
            stream: *stream,
        }
    }
}

impl RenderPass for CloudRaysPass {
    fn name(&self) -> &'static str {
        "CloudRays"
    }

    fn reads(&self) -> &'static [&'static str] {
        self.reads
    }

    fn writes(&self) -> &'static [&'static str] {
        self.writes
    }

    fn declare_resources(&self, builder: &mut helio_core::graph::ResourceBuilder) {
        for key in SKY_READS {
            builder.read_optional(key);
        }
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.cache.end_frame();
        let registry = ctx.registry;
        if !registry
            .get::<bool>(ResourceKey::new("atmosphere_active"))
            .unwrap_or(false)
        {
            return Ok(());
        }
        let (Some(frame), Some(layers), Some(planet), Some(weather), Some(shape), Some(detail)) = (
            registry.get::<&wgpu::Buffer>(ResourceKey::new(SKY_FRAME)),
            registry.get::<&wgpu::Buffer>(ResourceKey::new(SKY_LAYERS)),
            registry.texture_binding(ATMOSPHERE_CLOUD_PLANET_WEATHER),
            registry.texture_binding(ATMOSPHERE_CLOUD_WEATHER),
            registry.texture_binding(ATMOSPHERE_CLOUD_SHAPE),
            registry.texture_binding(ATMOSPHERE_CLOUD_DETAIL),
        ) else {
            return Ok(());
        };
        let (Some(header), Some(rays), Some(hits)) = (
            registry.buffer_binding(self.stream.header),
            registry.buffer_binding(self.stream.rays),
            registry.buffer_binding(self.stream.hits),
        ) else {
            return Ok(());
        };
        let bind = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let view = wgpu::BindingResource::TextureView;
        let mut entries = vec![
            bind(0, header.as_entire_binding()),
            bind(1, rays.as_entire_binding()),
            bind(2, hits.as_entire_binding()),
            bind(4, ctx.camera.as_entire_binding()),
            bind(5, frame.as_entire_binding()),
            bind(6, layers.as_entire_binding()),
            bind(7, view(planet)),
            bind(8, view(weather)),
            bind(9, view(shape)),
            bind(10, view(detail)),
            bind(11, wgpu::BindingResource::Sampler(&self.sampler)),
            bind(12, self.tracer.as_entire_binding()),
        ];
        if let Some(surfaces) = self.stream.surfaces {
            let Some(surfaces) = registry.buffer_binding(surfaces) else {
                return Ok(());
            };
            entries.push(bind(3, surfaces.as_entire_binding()));
        }
        let group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("Cloud rays"),
                layout: &self.trace.get_bind_group_layout(0),
                entries: &entries,
            },
        );
        let header = header.clone();
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("CloudRays"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.trace);
        pass.set_bind_group(0, Some(&group), &[]);
        pass.dispatch_workgroups_indirect(&header, 0);
        Ok(())
    }
}
