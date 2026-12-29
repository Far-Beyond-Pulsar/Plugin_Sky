//! Where the wind carries the clouds: the atmosphere's pass runs in a render
//! graph on a real device, and what it keeps from frame to frame, how far the
//! clouds have drifted, is read back. Skipped without a GPU.

use helio_core::graph::ports::{Buffer, Io, Port, PortDecl};
use helio_core::{PassContext, PortReads, RenderPass, Result as HelioResult};
use helio_pass_sky::atmosphere::{SKY_LAYERS, SKY_LAYERS_PARAMS_BYTES};
use helio_pass_sky::AtmosphereRow;

mod common;
use common::{gpu, read, storage, sun, Frames};

const KEEP: &str = "
@group(0) @binding(0) var<storage, read> layers: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> kept: vec4<f32>;
@compute @workgroup_size(1)
fn keep() { kept = layers[AT]; }
";

/// Keeps how far the clouds' groups have drifted, as the atmosphere's pass
/// published it.
struct Keep {
    decls: Vec<PortDecl>,
    layers: Port<Buffer>,
    pipeline: wgpu::ComputePipeline,
    kept: wgpu::Buffer,
}

impl RenderPass for Keep {
    fn name(&self) -> &'static str {
        "Keep the sky's layers"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let layers = ctx.buffer(self.layers);
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: layers.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.kept.as_entire_binding(),
                },
            ],
        });
        let mut cmds = ctx.compute_cmds();
        let mut pass = cmds.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
        Ok(())
    }
}

/// How far some seconds of the level's wind (none: a level without) move
/// the clouds' groups along x and z, of a sky whose own wind blows along z.
fn drift(keeps_its_own: bool, wind: Option<f32>) -> Option<[f32; 2]> {
    let gpu = gpu()?;
    // Where they would be is kept while none are drawn too.
    let mut row = AtmosphereRow::earth();
    row.cloud_wind = [0.0, 0.0, 10.0];
    row.cloud_own_wind = u32::from(keeps_its_own);
    let kept = storage(gpu, "kept", &[0; 16]);
    let source = KEEP.replace("AT", &format!("{}u", SKY_LAYERS_PARAMS_BYTES / 16));
    let module = helio_core::shader::module_with(&gpu.device, "Keep", &source, &[]);
    let pipeline = wgpu::ComputePipelineDescriptor {
        label: Some("Keep"),
        layout: None,
        module: &module,
        entry_point: Some("keep"),
        compilation_options: Default::default(),
        cache: None,
    };
    let mut io = Io::default();
    let layers = io.read(SKY_LAYERS.name, SKY_LAYERS);
    let keep = Keep {
        layers,
        decls: io.into_ports(),
        pipeline: gpu.device.create_compute_pipeline(&pipeline),
        kept: kept.clone(),
    };
    let sun = sun(0.8, 0.0, [1.0; 3]);
    let mut frames = Frames::new(gpu, row, 2.0, &[sun], |graph| {
        graph.add_pass(Box::new(keep))
    });
    if let Some(speed) = wind {
        frames.blow([1.0, 0.0, 0.0], speed);
    }
    frames.every(1.0);
    for _ in 0..3 {
        frames.frame(|_| ());
    }
    let offset = read(gpu, &kept)[0];
    // It wraps at 1; their way is far shorter. Their noise is turned
    // (`CLOUD_TURN`), and their way in it with it.
    let turned = [0, 1, 2].map(|k| offset[k] - offset[k].round());
    let along = |row: [f32; 3]| (0..3).map(|k| row[k] * turned[k]).sum::<f32>();
    // To a millionth: a way along one of the world's axes has none along the other.
    let way = [along([0.64, -0.6, 0.48]), along([-0.6, 0.0, 0.8])];
    Some(way.map(|v| (v * 1.0e6).round() / 1.0e6))
}

#[test]
fn the_levels_wind_carries_the_clouds_that_have_none_of_their_own() {
    let Some(alone) = drift(false, None) else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    assert!(alone[0] == 0.0 && alone[1] != 0.0, "its own: {alone:?}");
    let keeps = drift(true, Some(5.0)).unwrap();
    assert!(keeps[0] == 0.0 && keeps[1] != 0.0, "its own: {keeps:?}");
    let blown = drift(false, Some(5.0)).unwrap();
    assert!(blown[0] != 0.0 && blown[1] == 0.0, "the level's: {blown:?}");
    assert_eq!(blown[0].signum(), alone[1].signum(), "the same way");
    assert_eq!(drift(false, Some(0.0)).unwrap(), [0.0; 2], "calm");
}
