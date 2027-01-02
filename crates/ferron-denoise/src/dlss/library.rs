//! With NVIDIA's library.

use std::sync::{Arc, Mutex};

use bytemuck::{Pod, Zeroable};
use dlss_wgpu::ray_reconstruction::{
    DlssRayReconstruction, DlssRayReconstructionDepthMode, DlssRayReconstructionRenderParameters,
    DlssRayReconstructionRoughnessMode, DlssRayReconstructionSpecularGuide,
};
use dlss_wgpu::{DlssFeatureFlags, DlssPerfQualityMode, DlssSdk, FeatureSupport};
use ferron_gpu::{GpuContext, GpuError, plain_device};
use uuid::Uuid;

use super::{Colours, Quality};
use crate::Frame;

/// What NVIDIA's library knows this project by.
const PROJECT: Uuid = Uuid::from_u128(0xa788ca8f_68b6_4c82_931f_9780ed73cb7b);

const NVIDIA: u32 = 0x10de;

const SHADER: &str = concat!(
    include_str!("../shaders/light.wgsl"),
    include_str!("../shaders/dlss.wgsl")
);

/// Pixels on each side of a group in `shaders/dlss.wgsl`.
const SIDE: u32 = 8;

/// Pixels on each side of a tile there.
const TILE: u32 = 16;

/// And of a part of one.
const PART: u32 = 4;

/// `Settings` in `shaders/dlss.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Settings {
    there: [[f32; 4]; 3],
    back: [[f32; 4]; 3],
    surfaces: [[f32; 4]; 3],
    knows_noise: u32,
    _pad: [u32; 3],
}

const _: () = {
    assert!(size_of::<Settings>() == 160);
    assert!(std::mem::offset_of!(Settings, knows_noise) == 144);
};

/// A matrix by rows.
type Matrix = [[f32; 3]; 3];

/// From linear Rec. 709 to ACEScg and back, with white that stays white (the Bradford method).
const FROM_REC709: Matrix = [
    [0.6130974, 0.3395231, 0.0473795],
    [0.0701937, 0.9163539, 0.0134524],
    [0.0206156, 0.1095698, 0.8698146],
];
const TO_REC709: Matrix = [
    [1.705051, -0.6217921, -0.0832589],
    [-0.1302564, 1.1408047, -0.0105483],
    [-0.0240034, -0.128969, 1.1529723],
];

/// The same for X, Y and Z as parts of what they are for white light.
const FROM_XYZ: Matrix = [
    [1.5633145, -0.3248033, -0.2385112],
    [-0.6322358, 1.6153316, 0.0169042],
    [0.0111668, -0.0082844, 0.9971176],
];
const TO_XYZ: Matrix = [
    [0.6953833, 0.1406653, 0.1639514],
    [0.2722287, 0.6740818, 0.0536895],
    [-0.0055259, 0.0040252, 1.0015007],
];

/// The columns of a matrix, times a number.
fn columns(matrix: &Matrix, by: f32) -> [[f32; 4]; 3] {
    [0, 1, 2].map(|i| [matrix[0][i] * by, matrix[1][i] * by, matrix[2][i] * by, 0.0])
}

/// A `wgpu` instance that has what DLSS needs, on the way to a device.
pub struct Opening {
    instance: wgpu::Instance,
    support: FeatureSupport,
}

impl Opening {
    /// Make the instance. Without a driver by NVIDIA it is an ordinary one.
    pub fn new(descriptor: wgpu::InstanceDescriptor) -> Self {
        let mut support = FeatureSupport::default();
        match dlss_wgpu::create_instance(PROJECT, &descriptor, &mut support) {
            Ok(instance) => Self { instance, support },
            Err(error) => {
                log::info!("no DLSS: {error}");
                support.ray_reconstruction_supported = false;
                Self {
                    instance: wgpu::Instance::new(descriptor),
                    support,
                }
            }
        }
    }

    /// To make a surface with.
    pub fn instance(&self) -> &wgpu::Instance {
        &self.instance
    }

    /// Choose a graphics card and make a device. The second value is there if the card has DLSS.
    ///
    /// # Errors
    ///
    /// The same as for [`GpuContext::new_for_surface`].
    pub fn open(
        self,
        surface: Option<&wgpu::Surface<'_>>,
    ) -> Result<(GpuContext, Option<Dlss>), GpuError> {
        let mut support = self.support;
        let gpu = GpuContext::new_with_device(self.instance, surface, |adapter, descriptor| {
            support.ray_reconstruction_supported &= adapter.get_info().vendor == NVIDIA;
            if support.ray_reconstruction_supported {
                let limits = Some(descriptor.required_limits.clone());
                match dlss_wgpu::request_device(PROJECT, adapter, descriptor, &mut support, limits)
                {
                    Ok(made) => return Ok(made),
                    Err(error) => log::warn!("no DLSS: {error}"),
                }
                support.ray_reconstruction_supported = false;
            }
            plain_device(adapter, descriptor)
        })?;
        if !support.ray_reconstruction_supported {
            return Ok((gpu, None));
        }
        let dlss = match DlssSdk::new(PROJECT, gpu.device.clone()) {
            Ok(sdk) => Some(Dlss { sdk }),
            Err(error) => {
                log::warn!("no DLSS: {error}");
                // NVIDIA's library is at work by now, and nothing stops it. When the program ends,
                // it crashes if its device is gone.
                std::mem::forget(gpu.device.clone());
                None
            }
        };
        Ok((gpu, dlss))
    }
}

/// NVIDIA's library at work on a device. Clones share it. A program can only have one device with it at a time.
#[derive(Clone)]
pub struct Dlss {
    sdk: Arc<Mutex<DlssSdk>>,
}

fn mode(quality: Quality) -> DlssPerfQualityMode {
    match quality {
        Quality::Third => DlssPerfQualityMode::UltraPerformance,
        Quality::Half => DlssPerfQualityMode::Performance,
        Quality::More => DlssPerfQualityMode::Balanced,
        Quality::TwoThirds => DlssPerfQualityMode::Quality,
        Quality::All => DlssPerfQualityMode::Dlaa,
    }
}

/// Turns noisy pictures into clear ones with DLSS. It takes the same as a
/// [`Denoiser`](crate::Denoiser).
pub struct RayReconstruction {
    colours: Colours,
    dlss: DlssRayReconstruction,
    peak: wgpu::ComputePipeline,
    collect: wgpu::ComputePipeline,
    prepare: wgpu::ComputePipeline,
    finish: wgpu::ComputePipeline,
    settings: wgpu::Buffer,
    /// The light without sparks, and then with what tiles give back of them.
    even: wgpu::Texture,
    light: wgpu::Texture,
    diffuse: wgpu::Texture,
    specular: wgpu::Texture,
    /// How bright the brightest pixel of each tile is.
    peaks: wgpu::Texture,
    /// What each tile gives back, how often there is something to give, and what DLSS wants to know
    /// besides, of this picture and of the one before. They take turns.
    sparks: [wgpu::Texture; 2],
    often: [wgpu::Texture; 2],
    depth: [wgpu::Texture; 2],
    calm: [wgpu::Texture; 2],
    /// In place of what is from the picture before, if there is none.
    nothing: wgpu::Texture,
    made: wgpu::Texture,
    picture: wgpu::Texture,
    /// Whether the next picture has none before it.
    fresh: bool,
}

fn failed(error: dlss_wgpu::DlssError) -> GpuError {
    GpuError::Unsupported(format!("DLSS: {error}"))
}

impl RayReconstruction {
    /// Prepare for pictures of `output` pixels, made of light in these colours. This submits work of
    /// its own.
    ///
    /// # Errors
    ///
    /// If DLSS can't make pictures like that on this card.
    pub fn new(
        gpu: &GpuContext,
        dlss: &Dlss,
        colours: Colours,
        quality: Quality,
        output: [u32; 2],
    ) -> Result<Self, GpuError> {
        let dlss = DlssRayReconstruction::new(
            output,
            mode(quality),
            DlssFeatureFlags::HighDynamicRange | DlssFeatureFlags::LowResolutionMotionVectors,
            DlssRayReconstructionRoughnessMode::Packed,
            DlssRayReconstructionDepthMode::Linear,
            Arc::clone(&dlss.sdk),
            &gpu.device,
            &gpu.queue,
        )
        .map_err(failed)?;
        let input = dlss.render_resolution();
        let texture = |label, format, size: [u32; 2]| {
            gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        let half = wgpu::TextureFormat::Rgba16Float;
        let number = wgpu::TextureFormat::R32Float;
        let twice = |label, format, size| [(); 2].map(|()| texture(label, format, size));
        let new = Self {
            colours,
            dlss,
            peak: gpu.compute_pipeline(SHADER, "peak"),
            collect: gpu.compute_pipeline(SHADER, "collect"),
            prepare: gpu.compute_pipeline(SHADER, "prepare"),
            finish: gpu.compute_pipeline(SHADER, "finish"),
            settings: gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("dlss-settings"),
                size: size_of::<Settings>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            even: texture("dlss-even", half, input),
            light: texture("dlss-light", half, input),
            diffuse: texture("dlss-diffuse", half, input),
            specular: texture("dlss-specular", half, input),
            peaks: texture("dlss-peaks", number, input.map(|side| side.div_ceil(TILE))),
            // Each tile has two places, one below the other.
            sparks: twice(
                "dlss-sparks",
                wgpu::TextureFormat::Rgba32Float,
                [input[0].div_ceil(TILE), 2 * input[1].div_ceil(TILE)],
            ),
            often: twice(
                "dlss-often",
                wgpu::TextureFormat::Rgba32Float,
                input.map(|side| side.div_ceil(PART)),
            ),
            depth: twice("dlss-depth", number, input),
            calm: twice("dlss-calm", number, input),
            nothing: texture("dlss-nothing", half, [1, 1]),
            made: texture("dlss-made", half, output),
            picture: texture("dlss-picture", half, output),
            fresh: true,
        };
        // `wgpu` clears a texture when it first sees it in use. It doesn't see what DLSS does, so that
        // would be after the first picture, which would be lost.
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let view = |texture: &wgpu::Texture| texture.create_view(&Default::default());
        new.pass(
            gpu,
            &mut encoder,
            &new.finish,
            &[(1, &view(&new.picture)), (5, &view(&new.made))],
            output.map(|side| side.div_ceil(SIDE)),
        );
        gpu.queue.submit([encoder.finish()]);
        Ok(new)
    }

    /// Pixels that come in, and that go out.
    pub fn sizes(&self) -> [[u32; 2]; 2] {
        [
            self.dlss.render_resolution(),
            self.dlss.upscaled_resolution(),
        ]
    }

    /// Forget the pictures so far, after a cut to another camera or scene.
    pub fn cut(&mut self) {
        self.fresh = true;
    }

    /// The clear picture, `Rgba16Float` and linear like the light.
    pub fn picture(&self) -> &wgpu::Texture {
        &self.picture
    }

    /// Make the next picture. DLSS needs a submission of its own, so this submits what `encoder`
    /// has recorded so far, and leaves a new one in its place.
    ///
    /// # Errors
    ///
    /// If DLSS refuses. What was recorded is submitted then, too.
    pub fn run(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        frame: &Frame,
    ) -> Result<(), GpuError> {
        // Networks for pictures see light in red, green and blue. Those of ACEScg hold nearly all pure
        // colours, too, which Rec. 709 would cut off.
        let (there, back) = match self.colours {
            Colours::Rec709 => (&FROM_REC709, &TO_REC709),
            Colours::Xyz => (&FROM_XYZ, &TO_XYZ),
        };
        gpu.record_write(
            encoder,
            &self.settings,
            &[Settings {
                there: columns(there, frame.exposure),
                back: columns(back, frame.exposure.recip()),
                surfaces: columns(&FROM_REC709, 1.0),
                knows_noise: u32::from(frame.knows_noise),
                _pad: [0; 3],
            }],
        );
        for turns in [
            &mut self.sparks,
            &mut self.often,
            &mut self.depth,
            &mut self.calm,
        ] {
            turns.swap(0, 1);
        }
        let view = |texture: &wgpu::Texture| texture.create_view(&Default::default());
        let [even, light, diffuse, specular, made, picture] = [
            &self.even,
            &self.light,
            &self.diffuse,
            &self.specular,
            &self.made,
            &self.picture,
        ]
        .map(view);
        let [sparks, often, depth, calm] = [
            &self.sparks[0],
            &self.often[0],
            &self.depth[0],
            &self.calm[0],
        ]
        .map(view);
        let before = [
            &self.made,
            &self.sparks[1],
            &self.often[1],
            &self.depth[1],
            &self.calm[1],
        ];
        let [old_made, old_sparks, old_often, old_depth, old_calm] =
            before.map(|texture| view(if self.fresh { &self.nothing } else { texture }));
        let [input, output] = self.sizes();
        let peaks = view(&self.peaks);
        self.pass(
            gpu,
            encoder,
            &self.peak,
            &[(1, frame.light), (21, &peaks)],
            input.map(|side| side.div_ceil(TILE)),
        );
        self.pass(
            gpu,
            encoder,
            &self.collect,
            &[
                (1, frame.light),
                (2, frame.diffuse),
                (3, frame.specular),
                (4, frame.motion),
                (8, &depth),
                (10, &old_made),
                (11, &old_sparks),
                (14, &even),
                (15, &sparks),
                (18, &often),
                (19, &old_often),
                (22, &peaks),
            ],
            input.map(|side| side.div_ceil(TILE)),
        );
        self.pass(
            gpu,
            encoder,
            &self.prepare,
            &[
                (2, frame.diffuse),
                (3, frame.specular),
                (4, frame.motion),
                (5, &light),
                (6, &diffuse),
                (7, &specular),
                (9, &calm),
                (10, &old_made),
                (12, &old_depth),
                (13, &old_calm),
                (16, &even),
                (17, &sparks),
                (20, &often),
            ],
            input.map(|side| side.div_ceil(SIDE)),
        );
        let commands = self.dlss.render(
            DlssRayReconstructionRenderParameters {
                diffuse_albedo: &diffuse,
                specular_albedo: &specular,
                normals: frame.normal,
                roughness: None,
                color: &light,
                depth: &depth,
                motion_vectors: frame.motion,
                specular_guide: DlssRayReconstructionSpecularGuide::SpecularMotionVectors(
                    frame.mirrored_motion.unwrap_or(frame.motion),
                ),
                transparency_overlay: None,
                color_before_transparency: None,
                screen_space_subsurface_scattering_guide: None,
                depth_of_field_guide: None,
                responsivity_mask: Some(&calm),
                alpha: None,
                dlss_output_alpha: None,
                dlss_output: &made,
                reset: self.fresh,
                // The picture lies the other way than the light was gathered.
                jitter_offset: frame.jitter.map(|place| 0.5 - place),
                partial_texture_size: None,
                motion_vector_scale: None,
            },
            encoder,
            &gpu.adapter,
        );
        let next = gpu.device.create_command_encoder(&Default::default());
        let before = std::mem::replace(encoder, next).finish();
        let commands = match commands {
            Ok(commands) => commands,
            Err(error) => {
                gpu.queue.submit([before]);
                return Err(failed(error));
            }
        };
        gpu.queue.submit([before, commands]);
        self.fresh = false;
        self.pass(
            gpu,
            encoder,
            &self.finish,
            &[(1, &made), (5, &picture)],
            output.map(|side| side.div_ceil(SIDE)),
        );
        Ok(())
    }

    fn pass(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        textures: &[(u32, &wgpu::TextureView)],
        groups: [u32; 2],
    ) {
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: self.settings.as_entire_binding(),
        }];
        entries.extend(
            textures
                .iter()
                .map(|&(binding, view)| wgpu::BindGroupEntry {
                    binding,
                    resource: wgpu::BindingResource::TextureView(view),
                }),
        );
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dlss"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("dlss"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(groups[0], groups[1], 1);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Mutex, MutexGuard, PoisonError};

    use ferron_gpu::read_float_texture;

    use super::*;

    /// Two tests that use DLSS at the same time wait for each other for good.
    static ALONE: Mutex<()> = Mutex::new(());

    fn times(matrix: [[f32; 3]; 3], colour: [f32; 3]) -> [f32; 3] {
        matrix.map(|row| row.iter().zip(colour).map(|(a, b)| a * b).sum())
    }

    #[test]
    fn colours_come_back() {
        let near = |a: [f32; 3], b: [f32; 3]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5);
        for (there, back) in [(FROM_REC709, TO_REC709), (FROM_XYZ, TO_XYZ)] {
            assert!(near(times(there, [1.0; 3]), [1.0; 3]), "white stays white");
            for colour in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
                assert!(
                    near(times(back, times(there, colour)), colour),
                    "{colour:?}"
                );
            }
        }
    }

    /// The light of each pixel.
    type Light = fn([u32; 2]) -> [f32; 3];

    /// What DLSS gets after these pictures.
    fn show(gpu: &GpuContext, clear: &mut RayReconstruction, pictures: &[Light]) -> Vec<[f32; 4]> {
        for picture in pictures {
            next(gpu, clear, picture);
        }
        read_float_texture(gpu, &clear.light).expect("reads it")
    }

    /// Lets DLSS make one more picture, of a wall that rests.
    fn next(gpu: &GpuContext, clear: &mut RayReconstruction, light: impl Fn([u32; 2]) -> [f32; 3]) {
        let size = clear.sizes()[0];
        let extent = wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        };
        let texture = |pixel: &dyn Fn([u32; 2]) -> [f32; 3]| {
            let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let numbers: Vec<f32> = (0..size[0] * size[1])
                .flat_map(|index| {
                    let [red, green, blue] = pixel([index % size[0], index / size[0]]);
                    [red, green, blue, 1.0]
                })
                .collect();
            gpu.queue.write_texture(
                texture.as_image_copy(),
                bytemuck::cast_slice(&numbers),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(16 * size[0]),
                    rows_per_image: None,
                },
                extent,
            );
            texture.create_view(&Default::default())
        };
        let [diffuse, specular] = [texture(&|_| [0.3; 3]), texture(&|_| [0.0; 3])];
        let normal = texture(&|_| [0.0, 0.0, 1.0]);
        let motion = texture(&|_| [0.0, 0.0, 5.0]);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let frame = Frame {
            light: &texture(&light),
            knows_noise: false,
            diffuse: &diffuse,
            specular: &specular,
            normal: &normal,
            motion: &motion,
            mirrored_motion: None,
            jitter: [0.5; 2],
            exposure: 1.0,
        };
        clear
            .run(gpu, &mut encoder, &frame)
            .expect("DLSS makes a picture");
        gpu.queue.submit([encoder.finish()]);
    }

    /// The blue in what DLSS gets of a tile, as a part of its red, after these pictures.
    fn blue_of(gpu: &GpuContext, clear: &mut RayReconstruction, pictures: &[Light]) -> f32 {
        let size = clear.sizes()[0];
        let mut sum = [0.0; 3];
        for (index, pixel) in (0..).zip(show(gpu, clear, pictures)) {
            if [index % size[0] / TILE, index / size[0] / TILE] == [2, 2] {
                sum = [0, 1, 2].map(|i| sum[i] + pixel[i]);
            }
        }
        let [red, _, blue] = times(TO_REC709, sum);
        blue / red
    }

    fn start() -> (MutexGuard<'static, ()>, GpuContext, RayReconstruction) {
        start_in(Colours::Rec709)
    }

    fn start_in(colours: Colours) -> (MutexGuard<'static, ()>, GpuContext, RayReconstruction) {
        let alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
        let descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        let (gpu, dlss) = Opening::new(descriptor)
            .open(None)
            .expect("a graphics card");
        let dlss = dlss.expect("an RTX card, and DLSS_SDK is set");
        let clear = RayReconstruction::new(&gpu, &dlss, colours, Quality::Half, [256; 2])
            .expect("DLSS starts");
        (alone, gpu, clear)
    }

    /// What is too bright for DLSS gets darker, but keeps its colour, even where the picture before had
    /// less blue. And a single blue ray doesn't turn the tile around it blue.
    #[test]
    fn sparks_keep_their_colour_to_themselves() {
        let (_alone, gpu, mut clear) = start();
        let yellow: Light = |_| [0.2, 0.16, 0.02];
        // One pixel in 64 has most of the light, and so many times as much.
        let warm: Light = |[x, y]| {
            let light = if x % 8 == 3 && y % 8 == 3 { 52.0 } else { 0.2 };
            [0.2, 0.16, 0.1].map(|colour| colour * light)
        };
        let mut pictures = vec![yellow; 16];
        pictures.push(warm);
        let after = blue_of(&gpu, &mut clear, &pictures);
        println!("{after:.3} blue after a yellow picture, in light with 0.5");
        assert!((after - 0.5).abs() < 0.01, "{after}");

        let dim: Light = |_| [0.05, 0.04, 0.025];
        let spark: Light = |at| [0.05, 0.04, if at == [40, 40] { 30.0 } else { 0.025 }];
        let mut pictures = vec![dim; 24];
        pictures.extend([spark, dim]);
        clear.cut();
        let beside = blue_of(&gpu, &mut clear, &pictures);
        println!("{beside:.3} blue around a blue ray, in light with 0.5");
        assert!((beside - 0.5).abs() < 0.03, "{beside}");
    }

    /// A ray from a dark wall finds a lamp, right beside the next tile. That tile doesn't glow for some pictures, and
    /// neither does the pixel itself, even if the wall has just come into view, or other rays often find something, too.
    #[test]
    fn a_spark_on_a_dark_wall_leaves_no_glow() {
        // Of 64 pixels, MANY have more light than the others, in this column of 8.
        fn lit<const MANY: u32, const COLUMN: u32>([x, y]: [u32; 2]) -> [f32; 3] {
            let more = x % 8 == COLUMN && y % 8 < MANY;
            [if more { 0.1 } else { 0.005 }; 3]
        }
        fn spark<const MANY: u32>(at: [u32; 2]) -> [f32; 3] {
            if at == [47, 40] {
                [18.0; 3]
            } else {
                lit::<MANY, 0>(at)
            }
        }
        let (_alone, gpu, mut clear) = start();
        let still: [Light; 4] = [lit::<1, 3>; 4];
        let moving: [Light; 4] = [lit::<3, 1>, lit::<3, 4>, lit::<3, 2>, lit::<3, 5>];
        let cases: [(usize, [Light; 4], Light); 4] = [
            (2, [lit::<0, 0>; 4], spark::<0>),
            (24, [lit::<0, 0>; 4], spark::<0>),
            (24, still, spark::<1>),
            (40, moving, spark::<3>),
        ];
        for (known, walls, spark) in cases {
            clear.cut();
            let before: Vec<Light> = walls.into_iter().cycle().take(known).collect();
            show(&gpu, &mut clear, &before);
            let mut most = [0.0_f32; 2];
            for picture in [spark, walls[0], walls[1], walls[2]] {
                let wide = clear.sizes()[0][0];
                for (index, [red, ..]) in (0..).zip(show(&gpu, &mut clear, &[picture])) {
                    let at = [index % wide, index / wide];
                    if at == [47, 40] || picture(at)[0] < 0.01 {
                        let other = usize::from(at[0] >= 48);
                        most[other] = most[other].max(red);
                    }
                }
            }
            println!("{most:.4?} at most with a spark after {known} pictures of a wall with 0.005");
            // Up to 18 and 0.013 when new places had no limit, when it ended where others find something, and when the next
            // tile took all that its neighbour didn't want.
            assert!(most[0] < 1.0 && most[1] < 0.01, "{most:?} after {known}");
        }
    }

    /// A wall with this much light. This part of the pixels has as much again for all of them, others in every picture.
    fn sparkling(wall: f32, sparks: f32, lit: f64, picture: u32, [x, y]: [u32; 2]) -> [f32; 3] {
        let mut chance = (x ^ (y << 10) ^ (picture << 20)).wrapping_mul(0x9E37_79B1);
        for factor in [0x2C1B_3C6D, 0x297A_2D39] {
            chance = (chance ^ (chance >> 15)).wrapping_mul(factor);
        }
        let chance = f64::from(chance ^ (chance >> 16)) / f64::from(u32::MAX);
        [wall + if chance < lit {
            sparks / lit as f32
        } else {
            0.0
        }; 3]
    }

    /// How bright what DLSS gets is on average.
    fn mean(gpu: &GpuContext, clear: &RayReconstruction) -> f32 {
        let light = read_float_texture(gpu, &clear.light).expect("reads it");
        light.iter().map(|[red, ..]| red).sum::<f32>() / light.len() as f32
    }

    /// Few pixels have all of the light, and others in every picture. After a cut, that light is there at once, neither dark
    /// until the tiles know it nor too bright while they learn.
    #[test]
    fn rare_light_is_there_right_after_a_cut() {
        let (_alone, gpu, mut clear) = start();
        for lit in [0.02, 0.05] {
            clear.cut();
            let mut parts = Vec::new();
            for picture in 0..32_u32 {
                next(&gpu, &mut clear, |at| sparkling(0.0, 0.5, lit, picture, at));
                parts.push(mean(&gpu, &clear) / 0.5);
            }
            println!("{parts:.2?} of the light from {lit} of the pixels after a cut");
            // From 0.05 to 2.85 when the limit was there at once and light grew with the shares.
            assert!(
                parts.iter().all(|part| (0.55..1.2).contains(part)),
                "{parts:?}"
            );
            let late = parts[16..].iter().sum::<f32>() / 16.0;
            assert!((late - 1.0).abs() < 0.1, "{late}");
        }
    }

    /// A wet road gets half of its light from a neon sign, which one pixel in 800 finds, eighty times as bright as white. Many
    /// others find something dim. After a cut, the road is as bright as it should be, and doesn't take
    /// seconds for that.
    #[test]
    fn light_of_few_strong_rays_is_there_after_a_cut() {
        let (_alone, gpu, mut clear) = start();
        clear.cut();
        let mut parts = Vec::new();
        for picture in 0..12_u32 {
            let light = |at| {
                let strong = sparkling(0.01, 0.1, 0.00125, picture, at);
                let dim = sparkling(0.0, 0.1, 0.08, 1000 + picture, at);
                [0, 1, 2].map(|i| strong[i] + dim[i])
            };
            let size = clear.sizes()[0];
            let pixels = (0..size[0] * size[1]).map(|i| light([i % size[0], i / size[0]])[0]);
            let comes_in = pixels.sum::<f32>() / (size[0] * size[1]) as f32;
            next(&gpu, &mut clear, light);
            parts.push(mean(&gpu, &clear) / comes_in);
        }
        println!("{parts:.2?} of the light from few strong rays after a cut");
        let early = parts.iter().sum::<f32>() / parts.len() as f32;
        // 0.63 when it only counted what others in the same tile had.
        assert!((0.72..1.1).contains(&early), "{early}");
    }

    /// Few rays find the image of a lamp in dark lacquer, in two of three pictures one. While nothing moves, it doesn't go on
    /// and off. But when somebody switches off the lamp, it is soon gone.
    #[test]
    fn a_rare_image_of_a_lamp_stays_until_it_goes_out() {
        const WALL: f32 = 0.005;
        const LAMP: f32 = 27.0;
        let (_alone, gpu, mut clear) = start();
        clear.cut();
        let mut shown = Vec::new();
        for picture in 0..400_u32 {
            let lit = |[x, y]: [u32; 2]| {
                let is_there = (53..59).contains(&x) && (53..59).contains(&y) && picture < 320;
                is_there && sparkling(0.0, 1.0, 0.0185, picture, [x, y])[0] > 0.0
            };
            next(&gpu, &mut clear, |at| {
                [if lit(at) { LAMP } else { WALL }; 3]
            });
            let light = read_float_texture(&gpu, &clear.light).expect("reads it");
            let wide = clear.sizes()[0][0] as usize;
            let image = (53..59).flat_map(|y| (53..59).map(move |x| y * wide + x));
            shown.push(image.map(|i| light[i][0]).sum::<f32>() / 36.0);
        }
        // DLSS mixes about so many pictures.
        let parts: Vec<f32> = shown
            .chunks(16)
            .map(|some| some.iter().sum::<f32>() / 16.0 / (0.0185 * LAMP))
            .collect();
        println!("{parts:.2?} of the light of a lamp that goes out after the 20th");
        let on = &parts[6..20];
        let [least, most] = [f32::min, f32::max]
            .map(|of: fn(f32, f32) -> f32| on.iter().copied().reduce(of).expect("there are some"));
        assert!(least > 0.5 && most < 1.6, "from {least} to {most}");
        assert!(parts[23] < 0.1, "{}", parts[23]);
    }

    /// Glass sends each colour another way, so a ray through it has only one, and the purest blue has less than no red and
    /// green. Whatever part of it a tile keeps, it is no green light.
    #[test]
    fn a_blue_ray_makes_no_green_light() {
        const WALL: f32 = 0.05;
        // About 9 red, -12 green and 124 blue for DLSS.
        const BLUE: [f32; 3] = [24.0, 1.0, 124.0];
        let (_alone, gpu, mut clear) = start_in(Colours::Xyz);
        for lit in [0.01, 0.05, 0.1] {
            clear.cut();
            let mut most = 0.0_f32;
            for picture in 0..40_u32 {
                next(&gpu, &mut clear, |at| {
                    let is_lit = sparkling(0.0, 1.0, lit, picture, at)[0] > 0.0;
                    BLUE.map(|part| WALL + if is_lit { part } else { 0.0 })
                });
                let light = read_float_texture(&gpu, &clear.light).expect("reads it");
                let green = light.iter().map(|[_, green, ..]| green).sum::<f32>();
                most = most.max(green / light.len() as f32);
            }
            println!(
                "{most:.3} green at most on a wall with {WALL}, with blue rays in {lit} of the pixels"
            );
            assert!(most < 1.02 * WALL, "{most} with {lit}");
        }
    }

    /// What tiles give back fades, however long nothing moves.
    #[test]
    fn light_of_tiles_never_grows() {
        let (_alone, gpu, mut clear) = start();
        for picture in 0..600_u32 {
            next(&gpu, &mut clear, |at| {
                sparkling(0.05, 0.005, 0.0002, picture, at)
            });
            if picture % 50 == 49 {
                let light = mean(&gpu, &clear);
                println!("{light:.4} after {picture} pictures, of 0.055");
                assert!((0.045..0.06).contains(&light), "{light} after {picture}");
            }
        }
    }
}
