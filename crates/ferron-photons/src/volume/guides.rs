//! What a denoiser or an upscaler wants to know about a picture besides its light.

use bytemuck::{Pod, Zeroable};
use ferron_gpu::{GpuContext, GpuError, RANDOM};
use ferron_view::spectrum::{LAMBDA_MAX_NM, LAMBDA_MIN_NM, cie_1931_xyz};
use glam::{DVec3, Quat, Vec3};

use super::optics::Needs;
use super::scene::{Eye, MOST_THINGS, Matter, Thing};
use super::spectrum::{Metal, SAMPLES, Spectrum, develop};
use super::tracer::{Grids, SceneRows, SettingsRow, Tracer};

/// The wavelength whose way through glass counts, in nanometres.
const MIDDLE: f64 = 550.0;

/// `struct GuideThing` in `shaders/volume_guides.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GuideThing {
    turn: [f32; 4],
    place: Vec3,
    pad_a: u32,
    colour: [f32; 3],
    pad_b: u32,
    other: [f32; 3],
    pad_c: u32,
    absorb: [f32; 3],
    pad_d: u32,
}

/// `struct Guide` in `shaders/volume_guides.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GuideRow {
    eye: Vec3,
    pad_a: u32,
    ahead: Vec3,
    pad_b: u32,
    right: Vec3,
    pad_c: u32,
    up: Vec3,
    pad_d: u32,
    things: [GuideThing; MOST_THINGS],
}

const _: () = {
    assert!(size_of::<GuideThing>() == 80);
    assert!(std::mem::offset_of!(GuideRow, things) == 64);
};

/// Pictures of what is seen in each pixel, for programs that clean up or enlarge the noisy
/// pictures of a [`Tracer`], such as `ferron-denoise` or DLSS Ray Reconstruction.
///
/// They show the first surface that isn't smooth, as one sees it in clear mirrors and through
/// clear glass. At each surface of glass, that follows the stronger part of the light. If 16
/// smooth surfaces don't lead to another one, the first of them counts. Haze and smoke in front of
/// it count as a matte surface across the ray, as much as they cover. Where they stop more than
/// half of the light, the place is where that half is stopped, and it counts as one at rest. Near a
/// mass they are left out.
/// All four have the size of the film, with the first row at the top:
///
/// | Texture | Format | What |
/// | --- | --- | --- |
/// | [`diffuse`](Guides::diffuse) | `Rgba16Float` | Part of the light that a matte surface reflects, linear Rec. 709 |
/// | [`specular`](Guides::specular) | `Rgba16Float` | The same for metals and mirrors, at the angle at which one looks |
/// | [`normal`](Guides::normal) | `Rgba16Float` | Normal in the world, on the side that one sees, and the roughness from 0 to 1 in `w` |
/// | [`motion`](Guides::motion) | `Rgba32Float` | In `x` and `y` where the same place was in the picture before, minus where it is now, in pixels to the right and down. In `z` the depth: metres along the direction of the camera, or 1e30 for the sky. In `w` how much deeper the place was before |
///
/// Lamps and the sky have no colours. Mirrors and coloured glass on the way take their part of the
/// colours. Things in mirrors are as deep in them as the way of their light is long. Motion doesn't
/// contain the jitter ([`Tracer::set_jitter`]). It is exact for what one sees directly or in flat
/// mirrors that are at rest, and close to it behind flat glass. In curved mirrors and lenses, in
/// moving mirrors, near a mass and on waves it is only a guess.
///
/// [`LiveFilm`](super::LiveFilm) makes these together with the light that goes with them. The light
/// can also come from [`Tracer::encode_picture`], in linear units and without exposure, and
/// [`Tracer::next_frame`] keeps it to one pass, but then the colours of each pass are off.
pub struct Guides {
    /// What the shader knows.
    grids: Grids,
    needs: Needs,
    pipeline: wgpu::ComputePipeline,
    settings: wgpu::Buffer,
    scene: wgpu::Buffer,
    guide: wgpu::Buffer,
    size: [u32; 2],
    textures: [wgpu::Texture; 4],
    /// The camera and where all things were in the picture before.
    before: Option<(Eye, Vec<(Vec3, Quat)>)>,
}

const FORMATS: [(&str, wgpu::TextureFormat); 4] = [
    ("volume-diffuse", wgpu::TextureFormat::Rgba16Float),
    ("volume-specular", wgpu::TextureFormat::Rgba16Float),
    ("volume-normal", wgpu::TextureFormat::Rgba16Float),
    ("volume-motion", wgpu::TextureFormat::Rgba32Float),
];
/// Binding of the first texture.
const FIRST_TEXTURE: u32 = 8;
/// Binding of the cells of [`Matter::Gas`].
const GAS: u32 = 7;
/// Binding of the numbers of [`Shape::Level`](super::shape::Shape::Level).
const LEVELS: u32 = 12;

impl Guides {
    /// Limits that a device needs for this, besides those of the [`Tracer`].
    pub fn required_limits(width: u32, height: u32) -> wgpu::Limits {
        let defaults = wgpu::Limits::default();
        wgpu::Limits {
            max_texture_dimension_2d: defaults.max_texture_dimension_2d.max(width).max(height),
            ..defaults
        }
    }

    /// Prepare for a film of a size. It changes with the film later.
    ///
    /// # Errors
    ///
    /// If the device has lower limits than [`Guides::required_limits`].
    pub fn new(gpu: &GpuContext, width: u32, height: u32) -> Result<Self, GpuError> {
        Self::prepare(gpu, [width, height], Grids::None)
    }

    pub(super) fn prepare(
        gpu: &GpuContext,
        size: [u32; 2],
        grids: Grids,
    ) -> Result<Self, GpuError> {
        let size = size.map(|side| side.max(1));
        let textures = textures(gpu, size)?;
        let uniform = |label, size: usize| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Ok(Self {
            grids,
            needs: Needs::default(),
            pipeline: pipeline(
                gpu,
                grids,
                &Needs::default().first_lines(0),
                Needs::default(),
            ),
            settings: uniform("volume-guide-settings", size_of::<SettingsRow>()),
            scene: uniform("volume-guide-scene", size_of::<SceneRows>()),
            guide: uniform("volume-guide", size_of::<GuideRow>()),
            size,
            textures,
            before: None,
        })
    }

    /// Record the pictures for the scene and the camera that the tracer has now. The motion counts
    /// from the call before, so call this once for each frame. A thing is the same one if it has
    /// the same number in the scene.
    ///
    /// # Errors
    ///
    /// If the film has become larger than the device allows.
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        tracer: &mut Tracer,
    ) -> Result<(), GpuError> {
        let (size, jitter) = (tracer.size(), tracer.jitter());
        self.encode_at(gpu, encoder, tracer, size, jitter)
    }

    /// The same for pictures of another size than that of the film.
    pub(super) fn encode_at(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        tracer: &mut Tracer,
        size: [u32; 2],
        jitter: Option<[f32; 2]>,
    ) -> Result<(), GpuError> {
        if self.size != size {
            self.textures = textures(gpu, size)?;
            self.size = size;
        }
        let (first_lines, needs) = tracer.guide_needs();
        if (self.grids, self.needs) != (tracer.grids(), needs) {
            (self.grids, self.needs) = (tracer.grids(), needs);
            self.pipeline = pipeline(gpu, self.grids, &first_lines, needs);
        }
        let eye = tracer.eye();
        let count = tracer.things().count();
        let mut places = vec![(Vec3::ZERO, Quat::IDENTITY); count];
        for (index, thing) in tracer.things() {
            places[index] = (thing.place, thing.turn.normalize());
        }
        let (old_eye, old_places) = match &self.before {
            Some((eye, before)) if before.len() == count => (*eye, before),
            Some((eye, _)) => (*eye, &places),
            None => (eye, &places),
        };
        let [right, up] = old_eye.edges(self.size[0] as f32 / self.size[1] as f32);
        let mut row = GuideRow {
            eye: old_eye.place,
            ahead: old_eye.ahead.normalize(),
            right: right / right.length_squared(),
            up: up / up.length_squared(),
            ..GuideRow::zeroed()
        };
        for (row, (index, thing)) in row.things.iter_mut().zip(tracer.things()) {
            let (place, turn) = old_places[index];
            *row = guide_thing(thing, place, turn);
        }
        let (settings, scene, [tables, gas, levels]) = tracer.at_wavelength(gpu, encoder, MIDDLE);
        let settings = settings.with_size(size, jitter);
        gpu.record_write(encoder, &self.settings, &[settings]);
        gpu.record_write(encoder, &self.scene, &[scene]);
        gpu.record_write(encoder, &self.guide, &[row]);

        let views = self
            .textures
            .each_ref()
            .map(|texture| texture.create_view(&Default::default()));
        let buffers = [&self.settings, &self.scene, tables, &self.guide];
        let entries: Vec<_> = (0..)
            .zip(buffers.map(|buffer| buffer.as_entire_binding()))
            .chain([
                (GAS, gas.as_entire_binding()),
                (LEVELS, levels.as_entire_binding()),
            ])
            .chain((FIRST_TEXTURE..).zip(views.each_ref().map(wgpu::BindingResource::TextureView)))
            .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
            .collect();
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("volume-guides"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("volume-guides"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(self.size[0].div_ceil(8), self.size[1].div_ceil(8), 1);
        drop(pass);
        self.before = Some((eye, places));
        Ok(())
    }

    /// Forget the picture before, after a cut to another camera or scene. Nothing moves in the next
    /// pictures.
    pub fn cut(&mut self) {
        self.before = None;
    }

    /// Part of the light that matte surfaces reflect.
    pub fn diffuse(&self) -> &wgpu::Texture {
        &self.textures[0]
    }

    /// Part of the light that metals and mirrors reflect.
    pub fn specular(&self) -> &wgpu::Texture {
        &self.textures[1]
    }

    /// Normals and roughness.
    pub fn normal(&self) -> &wgpu::Texture {
        &self.textures[2]
    }

    /// Where the same places were in the picture before, and how deep they are in this one.
    pub fn motion(&self) -> &wgpu::Texture {
        &self.textures[3]
    }
}

fn pipeline(
    gpu: &GpuContext,
    grids: Grids,
    first_lines: &str,
    needs: Needs,
) -> wgpu::ComputePipeline {
    let source = [
        grids.first_line(),
        first_lines,
        &if needs.polar {
            film_shares()
        } else {
            String::new()
        },
        include_str!("../shaders/volume_scene.wgsl"),
        RANDOM,
        include_str!("../shaders/volume_matter.wgsl"),
        grids.stain(),
        &needs.shader(),
        include_str!("../shaders/volume_guides.wgsl"),
        if needs.polar {
            include_str!("../shaders/volume_guides_optics.wgsl")
        } else {
            include_str!("../shaders/volume_guides_optics_off.wgsl")
        },
    ];
    gpu.compute_pipeline(&source.concat(), "guides")
}

fn textures(gpu: &GpuContext, size: [u32; 2]) -> Result<[wgpu::Texture; 4], GpuError> {
    gpu.require_limits(&Guides::required_limits(size[0], size[1]))?;
    Ok(FORMATS.map(|(label, format)| {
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
    }))
}

fn guide_thing(thing: &Thing, place: Vec3, turn: Quat) -> GuideThing {
    let mut row = GuideThing {
        turn: turn.to_array(),
        place,
        ..GuideThing::zeroed()
    };
    match thing.matter {
        Matter::Matte { colour, squares } => {
            row.colour = colour;
            row.other = squares.map_or([0.0; 3], |(_, other)| other);
        }
        Matter::Metal { metal, .. } => row.colour = colour_of(metal),
        Matter::Mirror { colour, .. } => row.colour = colour,
        Matter::Glass { tint, depth, .. } => {
            row.absorb = tint.map(|part| -libm::logf(part.max(1e-4)) / depth.max(1e-6));
        }
        // The shader knows the colours on grids.
        Matter::Painted
        | Matter::Stained { .. }
        | Matter::Cloud(_)
        | Matter::Gas(_)
        | Matter::Lamp(_)
        | Matter::Optic(_) => {}
    }
    row
}

/// Wavelengths of the four numbers in the rows of the optics for the guides, and the steps around each,
/// `FILM_STEPS` in `shaders/volume_guides_optics.wgsl`.
pub(super) const FILM_LENGTHS: [f64; 4] = [450.0, 505.0, 565.0, 635.0];
const FILM_STEPS: [f64; 3] = [0.96, 1.0, 1.04];

/// `FILM_RGB` in the shader: how much light around each of these wavelengths counts in linear Rec. 709, if
/// white light has one of each colour.
fn film_shares() -> String {
    let lengths: Vec<f64> = (FILM_LENGTHS.iter())
        .flat_map(|length| FILM_STEPS.map(|step| length * step))
        .collect();
    let mut shares = vec![DVec3::ZERO; lengths.len()];
    let all = Spectrum([1.0; SAMPLES]).xyz();
    let to_rgb = develop(all);
    const STEPS: u32 = 4000;
    for step in 0..STEPS {
        let part = (f64::from(step) + 0.5) / f64::from(STEPS);
        let length = LAMBDA_MIN_NM + (LAMBDA_MAX_NM - LAMBDA_MIN_NM) * part;
        let nearest = (0..lengths.len())
            .min_by(|a, b| {
                (lengths[*a] - length)
                    .abs()
                    .total_cmp(&(lengths[*b] - length).abs())
            })
            .unwrap_or(0);
        shares[nearest] += DVec3::from_array(cie_1931_xyz(length));
    }
    let sum: DVec3 = shares.iter().sum();
    let shares: Vec<String> = (shares.iter())
        .map(|xyz| {
            let [r, g, b] = (to_rgb * (*xyz / sum * all)).to_array();
            format!("vec3({:?}, {:?}, {:?})", r as f32, g as f32, b as f32)
        })
        .collect();
    let count = lengths.len();
    format!(
        "const FILM_RGB = array<vec3<f32>, {count}>({});\n",
        shares.join(", ")
    )
}

/// The part of white light that a metal reflects straight back.
fn colour_of(metal: Metal) -> [f32; 3] {
    let [real, imaginary] = metal.index();
    let reflected = Spectrum(std::array::from_fn(|i| {
        let (n, k) = (real.0[i], imaginary.0[i]);
        ((n - 1.0) * (n - 1.0) + k * k) / ((n + 1.0) * (n + 1.0) + k * k)
    }));
    let white = Spectrum([1.0; SAMPLES]).xyz();
    let rgb = develop(white) * reflected.xyz();
    rgb.as_vec3().clamp(Vec3::ZERO, Vec3::ONE).to_array()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Gold and copper are yellow and red, and silver and aluminium nearly white.
    #[test]
    fn metals_have_their_colours() {
        for (metal, low, high) in [
            (Metal::Gold, [0.95, 0.65, 0.2], [1.0, 0.85, 0.45]),
            (Metal::Copper, [0.9, 0.55, 0.45], [1.0, 0.75, 0.65]),
            (Metal::Silver, [0.93, 0.92, 0.85], [1.0; 3]),
            (Metal::Aluminium, [0.88; 3], [0.95; 3]),
        ] {
            let colour = colour_of(metal);
            println!("{metal:?}: {colour:.3?}");
            for i in 0..3 {
                assert!((low[i]..=high[i]).contains(&colour[i]), "{metal:?}");
            }
        }
    }
}
