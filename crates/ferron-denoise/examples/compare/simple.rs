//! The best known filter without a network, to compare with: C. Schied and others, "Spatiotemporal
//! Variance-Guided Filtering" (High Performance Graphics 2017).

use ferron_denoise::wgpu;
use ferron_gpu::GpuContext;
use ferron_photons::volume::LiveFilm;

const SOURCE: &str = include_str!("simple.wgsl");

/// Bytes of `Place`.
const PLACE: u32 = 48;

pub struct SimpleFilter {
    size: [u32; 2],
    gather: wgpu::ComputePipeline,
    guess: wgpu::ComputePipeline,
    smooth: Vec<wgpu::ComputePipeline>,
    finish: wgpu::ComputePipeline,
    /// The places of the picture before, and two to go back and forth.
    places: [wgpu::Buffer; 3],
    picture: wgpu::Texture,
}

impl SimpleFilter {
    pub fn new(gpu: &GpuContext, size: [u32; 2]) -> Self {
        let make = |step: u32, entry| {
            gpu.compute_pipeline(&format!("const STEP: i32 = {step};\n{SOURCE}"), entry)
        };
        let pixels = size[0] * size[1];
        Self {
            size,
            gather: make(1, "gather"),
            guess: make(1, "guess"),
            smooth: (0..5).map(|i| make(1 << i, "blur")).collect(),
            finish: make(1, "finish"),
            places: [0; 3].map(|_| gpu.storage_buffer("places", PLACE / 4 * pixels)),
            picture: gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("simple"),
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            }),
        }
    }

    /// Record the work for the next picture.
    pub fn encode(&self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, live: &LiveFilm) {
        let guides = live.guides();
        let views = [
            live.light(),
            guides.diffuse(),
            guides.specular(),
            guides.normal(),
            guides.motion(),
        ]
        .map(|texture| texture.create_view(&Default::default()));
        let picture = self.picture.create_view(&Default::default());
        let [before, a, b] = &self.places;
        let mut run = |pipeline: &wgpu::ComputePipeline, inputs: &[u32], buffers: &[(u32, _)]| {
            let textures = inputs.iter().map(|&which| wgpu::BindGroupEntry {
                binding: which,
                resource: wgpu::BindingResource::TextureView(
                    views.get(which as usize).unwrap_or(&picture),
                ),
            });
            let buffers = buffers
                .iter()
                .map(
                    |(binding, buffer): &(u32, &wgpu::Buffer)| wgpu::BindGroupEntry {
                        binding: *binding,
                        resource: buffer.as_entire_binding(),
                    },
                );
            let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("simple"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &textures.chain(buffers).collect::<Vec<_>>(),
            });
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(self.size[0].div_ceil(8), self.size[1].div_ceil(8), 1);
        };
        run(&self.gather, &[0, 1, 2, 3, 4], &[(5, before), (7, a)]);
        run(&self.guess, &[4], &[(6, a), (7, b)]);
        // What the first of these makes is where the next picture starts.
        run(&self.smooth[0], &[4], &[(6, b), (7, before)]);
        let (mut from, mut to) = (before, a);
        for smooth in &self.smooth[1..] {
            run(smooth, &[4], &[(6, from), (7, to)]);
            (from, to) = (to, if to == a { b } else { a });
        }
        run(&self.finish, &[1, 2, 4, 8], &[(6, from)]);
    }

    pub fn picture(&self) -> &wgpu::Texture {
        &self.picture
    }
}
