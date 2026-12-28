//! The clouds on the frame's ray streams (`helio_frame_api::rays::stream`):
//! one medium's tracer, for a consumer whose rays cross media (the reference
//! path tracer). It reads the density the trace marches
//! (`shaders/clouds_common.wgsl`) and nothing of how the trace lights it:
//! what the clouds' stand-in for multiple scattering is checked against. The
//! air between the clouds and the eye is not a medium of its own here.

use std::sync::Arc;

use helio_core::gpu_cache::GpuCache;
use helio_core::graph::ports::{Buffer, Io, Opt, Port, PortDecl, Texture, Value};
use helio_core::shader::DeferredCompute;
use helio_core::{PassContext, PortReads, RenderPass, Result as HelioResult};
use helio_frame_api::rays::stream::{self, RayClass, Stream, StreamPorts, Tracer, TracerId};
use wgpu::util::DeviceExt;

use crate::atmosphere::{
    ATMOSPHERE_ACTIVE, SKY_FRAME, SKY_LAYERS, SKY_LAYERS_SNIPPET, SKY_SNIPPET,
};
use crate::clouds::{
    ATMOSPHERE_CLOUD_CHANGES, ATMOSPHERE_CLOUD_DETAIL, ATMOSPHERE_CLOUD_PLANET_WEATHER,
    ATMOSPHERE_CLOUD_SHAPE, ATMOSPHERE_CLOUD_WEATHER, CLOUDS_SNIPPET,
};

/// The stream, and what of the sky the tracer reads, published by the
/// atmosphere's pass.
struct CloudRaysPorts {
    stream: StreamPorts,
    active: Opt<Value<bool>>,
    frame: Port<Buffer>,
    layers: Port<Buffer>,
    /// The planet's weather, the clouds' and their noise: shape and detail.
    volumes: [Port<Texture>; 4],
    changes: Port<Buffer>,
}

impl CloudRaysPorts {
    fn declare(io: &mut Io, stream: &Stream) -> Self {
        Self {
            stream: stream.declare_tracer(io),
            active: io.maybe("atmosphere_active", ATMOSPHERE_ACTIVE),
            frame: io.read("sky_frame", SKY_FRAME),
            layers: io.read("sky_layers", SKY_LAYERS),
            volumes: [
                ATMOSPHERE_CLOUD_PLANET_WEATHER,
                ATMOSPHERE_CLOUD_WEATHER,
                ATMOSPHERE_CLOUD_SHAPE,
                ATMOSPHERE_CLOUD_DETAIL,
            ]
            .map(|volume| io.read(volume.name, volume)),
            changes: io.read(ATMOSPHERE_CLOUD_CHANGES.name, ATMOSPHERE_CLOUD_CHANGES),
        }
    }
}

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
        // A medium is met, not passed.
        way: stream::no_way(),
    }
}

/// One stream's rays through the clouds.
pub struct CloudRaysPass {
    decls: Vec<PortDecl>,
    io: CloudRaysPorts,
    trace: DeferredCompute,
    tracer: wgpu::Buffer,
    sampler: wgpu::Sampler,
    cache: GpuCache,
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
        let mut io = Io::default();
        Self {
            io: CloudRaysPorts::declare(&mut io, stream),
            decls: io.into_ports(),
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
        }
    }
}

impl RenderPass for CloudRaysPass {
    fn name(&self) -> &'static str {
        "CloudRays"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.cache.end_frame();
        let io = &self.io;
        if !ctx.try_value(io.active).is_some_and(|active| *active) {
            return Ok(());
        }
        let [header, rays, hits] =
            [io.stream.header, io.stream.rays, io.stream.hits].map(|port| ctx.buffer(port));
        // An occlusion stream has none.
        let surfaces = io.stream.surfaces.map(|port| ctx.buffer(port));
        let (frame, layers) = (ctx.buffer(io.frame), ctx.buffer(io.layers));
        let changes = ctx.buffer(io.changes);
        let [planet, weather, shape, detail] = &io.volumes.map(|port| ctx.view(port));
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
            bind(13, changes.as_entire_binding()),
        ];
        if let Some(surfaces) = &surfaces {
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
