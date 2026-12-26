//! A world on the graphics card.

use std::collections::BTreeMap;

use bytemuck::{Pod, Zeroable};
use ferron_gpu::{Form, GpuContext, GpuError, Placed, Rays, Way};
use glam::{Affine3A, Mat3A, Vec3};
use wgpu::util::DeviceExt as _;

use crate::bands::{TO_XYZ, hues};
use crate::matter::{Matter, MatterRow};
use crate::picture::{Layers, NONE, SIZES};
use crate::world::{Changes, CornerRow, World};
use crate::{Bands, LightError, Thing, daylight};

/// Pixels on each side of the table in `shine.wgsl`.
const SHINE: u32 = 64;

/// Kinds of things for rays, as in `world.wgsl`.
const SOLID: u8 = 1;
const SHEET: u8 = 2;
const CLEAR: u8 = 4;

/// `World` in `world.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WorldRow {
    hues: [f32; 64],
    parts: [[f32; 4]; 64],
    sun: Bands,
    sun_towards: Vec3,
    sun_radius: f32,
    lamps: u32,
    sky_side: u32,
    sheets: u32,
    shiners: u32,
}

const _: () = assert!(size_of::<WorldRow>() == 1328);

/// `Thing` in `world.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Pod, Zeroable)]
struct ThingRow {
    place: [f32; 12],
    before: [f32; 12],
    first_corner: u32,
    first_face: u32,
    matter: u32,
    first_lamp: u32,
    shiner: u32,
    closed: u32,
    pad: [u32; 2],
}

const _: () = assert!(size_of::<ThingRow>() == 128);

/// `Lamp` in `lamps.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct LampRow {
    corner: Vec3,
    chance: f32,
    side: Vec3,
    keep: f32,
    other: Vec3,
    alias_to: u32,
    glow: Bands,
    normal: Vec3,
    beam: f32,
    thing: u32,
    part: u32,
    own_keep: f32,
    own_alias_to: u32,
}

const _: () = assert!(size_of::<LampRow>() == 96);

/// `Shiner` in `lamps.wgsl`: a thing that shines.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct ShinerRow {
    /// Lumens in each band, without what a picture takes away.
    pub light: Bands,
    pub middle: Vec3,
    pub radius: f32,
    pub first: u32,
    pub count: u32,
    pub thing: u32,
    pub area: f32,
    pub chance: f32,
    keep: f32,
    alias_to: u32,
    /// Whether it faces one direction.
    flat: u32,
    most: Bands,
    now: Bands,
    was: Bands,
    quick: u32,
    pad: [u32; 3],
}

const _: () = assert!(size_of::<ShinerRow>() == 128);

/// What a lamp or the Sun did in the last pictures.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Shone {
    light: Bands,
    /// Where it is, or the direction of the Sun.
    place: Affine3A,
    /// Pictures since something changed.
    calm: u32,
    /// Whether it moves or flickers, so that surfaces shouldn't remember its light for long.
    quick: bool,
}

/// Pictures without a change after which a lamp counts as one that rests.
const CALM: u32 = 30;

/// The light that something shines with now and in the picture before.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shines {
    /// The more of both in each band, and the parts of that which they are.
    pub most: Bands,
    pub now: Bands,
    pub was: Bands,
    /// The same as `quick` of `Shiner` in `lamps.wgsl`.
    pub quick: u32,
}

impl Shines {
    /// Whether surfaces have to change what they remember of lamps that rest.
    fn changes(&self) -> bool {
        let rests = |part: Bands, bit| {
            if self.quick & bit == 0 {
                part
            } else {
                Bands::NONE
            }
        };
        let (now, was) = (rests(self.now, 1), rests(self.was, 2));
        now.0.iter().zip(was.0).any(|(a, b)| (a - b).abs() > 1e-3)
    }
}

/// What has changed, as in `live.wgsl`.
const LAMPS_CHANGED: u32 = 1;
const SKY_CHANGED: u32 = 2;
const LAMP_GONE: u32 = 4;

fn lights(light: Bands) -> bool {
    light.0.iter().any(|b| *b > 0.0)
}

/// What is known of the pictures before.
#[derive(Default)]
struct Past {
    things: Vec<ThingRow>,
    /// Lamps by the number of their thing.
    shone: BTreeMap<u32, Shone>,
    sun: Option<Shone>,
    /// What lamps changed in this picture.
    changed: u32,
}

impl Past {
    /// Whether every lamp has been the same for so long that nothing is left to do.
    fn is_settled(&self) -> bool {
        self.shone
            .values()
            .all(|lamp| lamp.calm > CALM && lights(lamp.light))
    }

    fn shine_sun(&mut self, world: &World) -> Shines {
        let sun = world.sky.sun;
        let place = Affine3A::from_translation(sun.map_or(Vec3::ZERO, |sun| sun.towards));
        let (state, shines) = shines_now(self.sun, sun.map_or(Bands::NONE, |sun| sun.light), place);
        self.sun = Some(state);
        if shines.changes() {
            self.changed |= LAMPS_CHANGED;
        }
        shines
    }
}

/// Take in what a lamp does in this picture. Something new shone with nothing before.
fn shines_now(before: Option<Shone>, light: Bands, place: Affine3A) -> (Shone, Shines) {
    let old = before.unwrap_or(Shone {
        light: Bands::NONE,
        place,
        calm: CALM,
        quick: false,
    });
    // Something as slow as the Sun in the sky may be remembered.
    let moved = !old.place.abs_diff_eq(place, 2e-4);
    let changed = moved || old.light != light;
    let calm = if changed {
        0
    } else {
        old.calm.saturating_add(1)
    };
    let quick = if changed {
        old.quick || moved || old.calm < CALM
    } else {
        old.quick && calm < CALM
    };
    let most = Bands(std::array::from_fn(|i| light.0[i].max(old.light.0[i])));
    let part = |of: Bands| {
        Bands(std::array::from_fn(|i| {
            if most.0[i] > 0.0 {
                of.0[i] / most.0[i]
            } else {
                0.0
            }
        }))
    };
    (
        Shone {
            light,
            place,
            calm,
            quick,
        },
        Shines {
            most,
            now: part(light),
            was: part(old.light),
            quick: u32::from(quick) | u32::from(old.quick) << 1,
        },
    )
}

/// `Heaven` in `lamps.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HeavenRow {
    light: Bands,
    chance: f32,
    keep: f32,
    alias_to: u32,
    pad: u32,
}

const _: () = assert!(size_of::<HeavenRow>() == 32);

/// Three rows of a matrix.
fn rows(place: &Affine3A) -> [f32; 12] {
    let turn = Mat3A::transpose(&place.matrix3);
    let mut rows = [0.0; 12];
    for (i, row) in [turn.x_axis, turn.y_axis, turn.z_axis].iter().enumerate() {
        rows[4 * i..4 * i + 3].copy_from_slice(&row.to_array());
        rows[4 * i + 3] = place.translation[i];
    }
    rows
}

/// Where the corners and triangles of a shape are among those of all shapes.
#[derive(Clone, Copy)]
struct Part {
    first_corner: u32,
    first_face: u32,
    /// Whether the shape has an inside.
    closed: bool,
    middle: Vec3,
    radius: f32,
}

/// For each of many choices, the chance to stay with it when a number is drawn evenly, and the other
/// one that gets the rest (Walker 1974, Vose 1991).
fn alias_table(weights: &[f64]) -> Vec<(f32, u32)> {
    let sum: f64 = weights.iter().sum();
    let count = weights.len();
    let mut table = vec![(1.0, 0); count];
    if sum <= 0.0 {
        return table;
    }
    let mut parts: Vec<f64> = weights.iter().map(|w| w / sum * count as f64).collect();
    let (mut small, mut large): (Vec<usize>, Vec<usize>) =
        (0..count).partition(|i| parts[*i] < 1.0);
    while let (Some(few), Some(&many)) = (small.pop(), large.last()) {
        table[few] = (parts[few] as f32, many as u32);
        parts[many] -= 1.0 - parts[few];
        if parts[many] < 1.0 {
            large.pop();
            small.push(many);
        }
    }
    table
}

/// Buffers and textures of a [`World`], for the shaders of this crate.
///
/// It holds shapes and pictures once, however many things use them. [`Stage::update`] brings over what
/// has changed: places, materials, lamps and the sky are cheap. New shapes or pictures bring over all
/// of them, so add them while the game loads.
pub struct Stage {
    way: Way,
    rays: Rays,
    parts: Vec<Part>,
    pictures: Vec<[u32; 4]>,
    lamps: Vec<LampRow>,
    shiners: Vec<ShinerRow>,
    /// A ball around everything.
    ball: (Vec3, f32),
    /// Numbers that things can have before there has to be more room.
    room: usize,
    buffers: Buffers,
    views: [wgpu::TextureView; 2 * SIZES.len()],
    shine: wgpu::TextureView,
    samplers: [wgpu::Sampler; 2],
    layout: wgpu::BindGroupLayout,
    group: wgpu::BindGroup,
    rays_layout: wgpu::BindGroupLayout,
    rays_group: wgpu::BindGroup,
    /// Grows whenever bind groups or layouts are new.
    version: u32,
    /// Grows with each update.
    updates: u64,
    row: WorldRow,
    /// Whether places have to be written once more, because things came to rest.
    moved: bool,
    /// Whether the last change switched lamps or the sky, so that everything looks different.
    past: Past,
    sun_shines: Shines,
    /// Whether lamps at rest changed their light, the sky did, or a lamp is gone, as `cut` in
    /// `live.wgsl`.
    changed: u32,
    /// The mean luminance of the sky.
    sky_light: f32,
    bends: bool,
}

struct Buffers {
    world: wgpu::Buffer,
    things: wgpu::Buffer,
    corners: wgpu::Buffer,
    faces: wgpu::Buffer,
    matters: wgpu::Buffer,
    lamps: wgpu::Buffer,
    heavens: wgpu::Buffer,
    shiners: wgpu::Buffer,
}

fn storage(gpu: &GpuContext, label: &str, contents: &[u8], room: usize) -> wgpu::Buffer {
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (room.max(contents.len()).max(128) as u64).next_multiple_of(4),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: true,
    });
    buffer
        .slice(..contents.len() as u64)
        .get_mapped_range_mut()
        .expect("it was made mapped")
        .copy_from_slice(contents);
    buffer.unmap();
    buffer
}

impl Stage {
    /// What a device needs for this.
    pub fn required_limits() -> wgpu::Limits {
        wgpu::Limits {
            max_storage_buffers_per_shader_stage: 20,
            ..wgpu::Limits::default()
        }
    }

    /// Bring a world to the graphics card. `way` says how rays find things: [`Way::best`] takes the ray
    /// tracing hardware if the device was made with it.
    ///
    /// # Errors
    ///
    /// If the device has lower limits than [`Stage::required_limits`], there is nothing in the world, or
    /// it has more pictures than the device takes.
    pub fn new(gpu: &GpuContext, world: &mut World, way: Way) -> Result<Self, LightError> {
        Self::after(gpu, world, way, Past::default())
    }

    /// The same with what is known of the pictures before.
    fn after(
        gpu: &GpuContext,
        world: &mut World,
        way: Way,
        mut past: Past,
    ) -> Result<Self, LightError> {
        gpu.require_limits(&Self::required_limits())?;
        if world.meshes.is_empty() {
            return Err(LightError::Mesh("the world has no shapes".to_owned()));
        }
        let mut layers = Layers::default();
        let pictures: Vec<_> = world
            .matters
            .iter()
            .map(|matter| layers.of(matter, &world.pictures))
            .collect();
        let views = layers.textures(gpu, &world.pictures)?;

        let mut parts = vec![];
        let (mut corners, mut faces) = (vec![], vec![]);
        for mesh in &world.meshes {
            parts.push(Part {
                first_corner: corners.len() as u32,
                first_face: faces.len() as u32,
                closed: mesh.is_closed(),
                middle: mesh.middle(),
                radius: mesh.radius(),
            });
            corners.extend(CornerRow::of(mesh));
            faces.extend(mesh.faces.iter().flatten().copied());
        }
        let room = world.things.len().next_power_of_two().max(16);
        let points: Vec<Vec<[f32; 3]>> = world
            .meshes
            .iter()
            .map(|mesh| mesh.points.iter().map(|p| p.to_array()).collect())
            .collect();
        let forms: Vec<Form<'_>> = world
            .meshes
            .iter()
            .zip(&points)
            .map(|(mesh, corners)| Form::Triangles {
                corners,
                faces: &mesh.faces,
            })
            .collect();
        let rays = Rays::new(gpu, way, &forms, &placed(world, room))?;

        let device = &gpu.device;
        let (hues, at) = hues();
        let mut row = WorldRow {
            hues: at.map(|at| 1.0 / (at * at) - 1.0 / (0.5876 * 0.5876)),
            parts: hues,
            ..Zeroable::zeroed()
        };
        past.changed = 0;
        let sun_shines = past.shine_sun(world);
        let (things, lamps, shiners) = things_and_lamps(world, &parts, room, &mut past);
        fill_row(&mut row, world, &lamps, &shiners);
        let buffers = Buffers {
            world: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("light-world"),
                contents: bytemuck::bytes_of(&row),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            }),
            things: storage(gpu, "light-things", bytemuck::cast_slice(&things), 0),
            corners: storage(gpu, "light-corners", bytemuck::cast_slice(&corners), 0),
            faces: storage(gpu, "light-faces", bytemuck::cast_slice(&faces), 0),
            matters: storage(
                gpu,
                "light-matters",
                bytemuck::cast_slice(&matters(world, &pictures)),
                0,
            ),
            lamps: storage(gpu, "light-lamps", bytemuck::cast_slice(&lamps), 0),
            heavens: storage(
                gpu,
                "light-heavens",
                bytemuck::cast_slice(&heavens(world)),
                0,
            ),
            shiners: storage(gpu, "light-shiners", bytemuck::cast_slice(&shiners), 0),
        };
        let sampler = |label, address, mipmap_filter| {
            device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some(label),
                address_mode_u: address,
                address_mode_v: address,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter,
                ..Default::default()
            })
        };
        let samplers = [
            sampler(
                "light-pictures",
                wgpu::AddressMode::Repeat,
                wgpu::MipmapFilterMode::Linear,
            ),
            sampler(
                "light-table",
                wgpu::AddressMode::ClampToEdge,
                wgpu::MipmapFilterMode::Nearest,
            ),
        ];
        let shine = shine_table(gpu);
        let layout = layout(gpu);
        let group = group(gpu, &layout, &buffers, &views, &shine, &samplers);
        let rays_layout = rays.layout(gpu);
        let rays_group = rays.group(gpu, &rays_layout);
        world.changes = Changes::default();
        let mut stage = Self {
            ball: ball(world, &parts),
            shiners,
            way,
            rays,
            parts,
            pictures,
            lamps,
            room,
            buffers,
            views,
            shine,
            samplers,
            layout,
            group,
            rays_layout,
            rays_group,
            version: 0,
            updates: 0,
            row,
            moved: false,
            changed: past.changed,
            sun_shines,
            past,
            sky_light: f32::NAN,
            bends: bends(world),
        };
        stage.sky_is_close(world);
        Ok(stage)
    }

    /// Record what has changed in the world. Call it once for each picture, before anything that uses
    /// this, also if nothing has changed: things that came to rest have no motion from then on.
    ///
    /// # Errors
    ///
    /// The same as for [`Stage::new`].
    pub fn update(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        world: &mut World,
    ) -> Result<(), LightError> {
        let changes = std::mem::take(&mut world.changes);
        if changes.stock || world.things.len() > self.room {
            let (version, updates) = (self.version, self.updates);
            let past = std::mem::take(&mut self.past);
            *self = Self::after(gpu, world, self.way, past)?;
            self.version = version + 1;
            self.updates = updates + 1;
            return Ok(());
        }
        self.updates += 1;
        self.past.changed = 0;
        if changes.matters {
            self.bends = bends(world);
            let rows = matters(world, &self.pictures);
            gpu.record_write(encoder, &self.buffers.matters, &rows);
        }
        let mut new_group = false;
        if changes.sky {
            let rows = heavens(world);
            let bytes: &[u8] = bytemuck::cast_slice(&rows);
            if bytes.len() as u64 > self.buffers.heavens.size() {
                self.buffers.heavens = storage(gpu, "light-heavens", bytes, 0);
                new_group = true;
            } else {
                gpu.record_write(encoder, &self.buffers.heavens, &rows);
            }
        }
        let moves = changes.places || changes.things || changes.matters;
        let was_settled = self.past.is_settled();
        self.sun_shines = self.past.shine_sun(world);
        if moves || self.moved || !was_settled {
            let (things, lamps, shiners) =
                things_and_lamps(world, &self.parts, self.room, &mut self.past);
            gpu.record_write(encoder, &self.buffers.things, &things);
            if moves || !was_settled {
                let bytes: &[u8] = bytemuck::cast_slice(&lamps);
                if bytes.len() as u64 > self.buffers.lamps.size() {
                    self.buffers.lamps = storage(gpu, "light-lamps", bytes, 2 * bytes.len());
                    new_group = true;
                } else if !lamps.is_empty() {
                    gpu.record_write(encoder, &self.buffers.lamps, &lamps);
                }
                let bytes: &[u8] = bytemuck::cast_slice(&shiners);
                if bytes.len() as u64 > self.buffers.shiners.size() {
                    self.buffers.shiners = storage(gpu, "light-shiners", bytes, 2 * bytes.len());
                    new_group = true;
                } else if !shiners.is_empty() {
                    gpu.record_write(encoder, &self.buffers.shiners, &shiners);
                }
                (self.lamps, self.shiners) = (lamps, shiners);
            }
            if moves {
                self.ball = ball(world, &self.parts);
                self.rays.place(gpu, encoder, &placed(world, self.room))?;
            }
            self.moved = moves;
        }
        if moves || !was_settled || changes.sky {
            fill_row(&mut self.row, world, &self.lamps, &self.shiners);
            gpu.record_write(encoder, &self.buffers.world, &[self.row]);
        }
        self.changed = self.past.changed;
        if changes.sky && !self.sky_is_close(world) {
            self.changed |= SKY_CHANGED;
        }
        if new_group {
            self.group = group(
                gpu,
                &self.layout,
                &self.buffers,
                &self.views,
                &self.shine,
                &self.samplers,
            );
            self.version += 1;
        }
        Ok(())
    }

    /// WGSL to put in front of a shader that uses the world.
    pub(crate) fn source(&self) -> String {
        let row = |name: &str, row: [f64; 4]| {
            let [a, b, c, d] = row.map(|v| format!("{:?}", v as f32));
            format!("const {name} = vec4<f32>({a}, {b}, {c}, {d});\n")
        };
        // From X, Y and Z to linear Rec. 709.
        let colour = |[x, y, z]: [f64; 3]| {
            std::array::from_fn(|i| x * TO_XYZ[0][i] + y * TO_XYZ[1][i] + z * TO_XYZ[2][i])
        };
        self.rays.source(2)
            + Rays::NO_SHAPES
            + &row("SEEN_X", TO_XYZ[0])
            + &row("SEEN_Y", TO_XYZ[1])
            + &row("SEEN_Z", TO_XYZ[2])
            + &row("DAYLIGHT", Bands::of_light(daylight).0.map(f64::from))
            + &row("SEEN_RED", colour([3.2404542, -1.5371385, -0.4985314]))
            + &row("SEEN_GREEN", colour([-0.969266, 1.8760108, 0.041556]))
            + &row("SEEN_BLUE", colour([0.0556434, -0.2040259, 1.0572252]))
            + include_str!("shaders/common.wgsl")
            + include_str!("shaders/world.wgsl")
            + include_str!("shaders/matter.wgsl")
            + include_str!("shaders/lamps.wgsl")
    }

    /// Pipelines for shaders that begin with [`Stage::source`]. Their own bindings are in group 0.
    pub(crate) fn pipeline(
        &self,
        gpu: &GpuContext,
        own: &wgpu::BindGroupLayout,
        module: &wgpu::ShaderModule,
        entry: &str,
    ) -> wgpu::ComputePipeline {
        let layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entry),
                bind_group_layouts: &[Some(own), Some(&self.layout), Some(&self.rays_layout)],
                immediate_size: 0,
            });
        gpu.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
    }

    /// Bind the world for such a pipeline.
    pub(crate) fn bind(&self, pass: &mut wgpu::ComputePass<'_>) {
        pass.set_bind_group(1, &self.group, &[]);
        pass.set_bind_group(2, &self.rays_group, &[]);
    }

    /// How rays find things.
    pub fn way(&self) -> Way {
        self.way
    }

    /// Triangles that shine.
    pub fn lamps(&self) -> usize {
        self.lamps.len()
    }

    /// Things that shine.
    pub(crate) fn shiners(&self) -> &[ShinerRow] {
        &self.shiners
    }

    /// Whether the light of the sky is about as strong as when this was asked before.
    fn sky_is_close(&mut self, world: &World) -> bool {
        let sky = &world.sky;
        let mean = sky.pixels.iter().map(|p| p.luminance()).sum::<f32>() / sky.pixels.len() as f32;
        let old = std::mem::replace(&mut self.sky_light, mean);
        (old - mean).abs() <= 0.1 * old.max(mean)
    }

    /// What has changed since the last picture, as `cut` in `live.wgsl`.
    pub(crate) fn changed(&self) -> u32 {
        self.changed
    }

    /// Whether some lamps move or flicker.
    pub(crate) fn any_quick(&self) -> bool {
        self.sun_shines.quick != 0 || self.shiners.iter().any(|shiner| shiner.quick != 0)
    }

    /// The light of the Sun now and in the picture before.
    pub(crate) fn sun_shines(&self) -> &Shines {
        &self.sun_shines
    }

    /// The Sun, if there is one.
    pub(crate) fn sun(&self) -> Option<Vec3> {
        (self.row.sun_radius > 0.0 && self.sun_shines.most.luminance() > 0.0)
            .then_some(self.row.sun_towards)
    }

    /// The mean luminance of the sky.
    pub(crate) fn sky_light(&self) -> f32 {
        self.sky_light
    }

    /// Whether anything bends or mirrors light, so that it can come together.
    pub(crate) fn bends(&self) -> bool {
        self.bends
    }

    /// The middle and the radius of a ball around everything.
    pub(crate) fn ball(&self) -> (Vec3, f32) {
        self.ball
    }

    /// How often it was updated.
    pub(crate) fn updates(&self) -> u64 {
        self.updates
    }

    /// Changes whenever pipelines and bind groups of others have to be made again.
    pub(crate) fn version(&self) -> u32 {
        self.version
    }
}

/// Whether anything is clear or a smooth mirror.
fn bends(world: &World) -> bool {
    world.things.iter().flatten().any(|thing| {
        let matter = &world.matters[thing.matter.0 as usize];
        matter.clear > 0.0 || matter.rough < 0.3 && (matter.metal > 0.0 || matter.bend > 1.0)
    })
}

/// Which rays look for a thing made of this.
fn kinds(matter: &Matter) -> u8 {
    let clear = matter.clear > 0.0 && matter.metal < 1.0;
    if matter.cut > 0.0 || clear && matter.thin {
        SHEET
    } else if clear {
        CLEAR
    } else {
        SOLID
    }
}

fn placed(world: &World, room: usize) -> Vec<Placed> {
    let mut placed = vec![Placed::NOWHERE; room];
    for (slot, thing) in placed.iter_mut().zip(&world.things) {
        if let Some(thing) = thing {
            *slot = Placed {
                form: thing.mesh.0,
                place: rows(&thing.place),
                kinds: kinds(&world.matters[thing.matter.0 as usize]),
            };
        }
    }
    placed
}

fn matters(world: &World, pictures: &[[u32; 4]]) -> Vec<MatterRow> {
    world
        .matters
        .iter()
        .zip(pictures)
        .map(|(matter, pictures)| MatterRow::new(matter, *pictures))
        .collect()
}

/// The rows of all things and of all triangles that shine.
fn things_and_lamps(
    world: &World,
    parts: &[Part],
    room: usize,
    past: &mut Past,
) -> (Vec<ThingRow>, Vec<LampRow>, Vec<ShinerRow>) {
    let old = std::mem::take(&mut past.things);
    let before = std::mem::take(&mut past.shone);
    let mut shone = BTreeMap::new();
    let mut things = vec![ThingRow::zeroed(); room];
    let mut lamps = vec![];
    let mut weights = vec![];
    let mut shiners = vec![];
    for (number, thing) in world.things.iter().enumerate() {
        let Some(thing) = thing else { continue };
        let matter = &world.matters[thing.matter.0 as usize];
        let part = parts[thing.mesh.0 as usize];
        let place = rows(&thing.place);
        let known = before.get(&(number as u32)).copied();
        // One that was just switched off still counts, to take back what it brought.
        let shines = lights(matter.glow) || known.is_some_and(|shone| lights(shone.light));
        let row = ThingRow {
            place,
            // A thing that wasn't there has no motion.
            before: match old.get(number) {
                Some(old) if old.first_face == part.first_face && old.place != [0.0; 12] => {
                    old.place
                }
                _ => place,
            },
            first_corner: part.first_corner,
            first_face: part.first_face,
            matter: thing.matter.0,
            first_lamp: if shines { lamps.len() as u32 } else { NONE },
            shiner: if shines { shiners.len() as u32 } else { NONE },
            closed: part.closed.into(),
            pad: [0; 2],
        };
        things[number] = row;
        if shines {
            add_lamps(world, thing, number as u32, &mut lamps, &mut weights);
            let (state, shines) = shines_now(known, matter.glow, thing.place);
            shone.insert(number as u32, state);
            if shines.changes() {
                past.changed |= LAMPS_CHANGED;
            }
            shiners.push(shiner(
                &mut lamps,
                &row,
                number as u32,
                &shines,
                &part,
                thing,
                matter,
            ));
        }
    }
    if before
        .iter()
        .any(|(number, old)| !old.quick && lights(old.light) && !shone.contains_key(number))
    {
        past.changed |= LAMP_GONE;
    }
    past.shone = shone;
    past.things.clone_from(&things);
    let sum: f64 = weights.iter().sum();
    for ((lamp, weight), (keep, alias_to)) in
        lamps.iter_mut().zip(&weights).zip(alias_table(&weights))
    {
        let area = f64::from(lamp.side.cross(lamp.other).length()) / 2.0;
        lamp.chance = if *weight > 0.0 {
            (weight / sum / area) as f32
        } else {
            0.0
        };
        lamp.keep = keep;
        lamp.alias_to = alias_to;
    }
    let powers: Vec<f64> = shiners
        .iter()
        .map(|s| f64::from(s.light.luminance()).max(1e-20))
        .collect();
    let sum: f64 = powers.iter().sum();
    for ((shiner, power), (keep, alias_to)) in
        shiners.iter_mut().zip(&powers).zip(alias_table(&powers))
    {
        shiner.chance = (power / sum) as f32;
        (shiner.keep, shiner.alias_to) = (keep, alias_to);
    }
    (things, lamps, shiners)
}

/// The row of a thing whose lamps are the last ones. They also get the chances among themselves.
fn shiner(
    lamps: &mut [LampRow],
    row: &ThingRow,
    number: u32,
    shines: &Shines,
    part: &Part,
    thing: &Thing,
    matter: &Matter,
) -> ShinerRow {
    let own = &mut lamps[row.first_lamp as usize..];
    let mut across = Vec3::ZERO;
    let mut areas = vec![];
    for lamp in &*own {
        let area = lamp.side.cross(lamp.other).length() / 2.0;
        across += lamp.normal * area;
        areas.push(f64::from(area));
    }
    let area = areas.iter().sum::<f64>() as f32;
    for (lamp, (keep, alias_to)) in own.iter_mut().zip(alias_table(&areas)) {
        (lamp.own_keep, lamp.own_alias_to) = (keep, alias_to);
    }
    let (middle, radius) = placed_ball(part, thing);
    let sides = if matter.thin { 2.0 } else { 1.0 };
    ShinerRow {
        light: Matter {
            glow: shines.most,
            ..*matter
        }
        .power()
            * (area * sides),
        middle,
        radius,
        first: row.first_lamp,
        count: own.len() as u32,
        thing: number,
        area,
        flat: u32::from(across.length() > 0.99 * area),
        most: shines.most,
        now: shines.now,
        was: shines.was,
        quick: shines.quick,
        ..ShinerRow::zeroed()
    }
}

/// The ball around a shape, where the thing is.
fn placed_ball(part: &Part, thing: &Thing) -> (Vec3, f32) {
    let turn = &thing.place.matrix3;
    let longest = [turn.x_axis, turn.y_axis, turn.z_axis]
        .iter()
        .map(|axis| axis.length_squared())
        .sum::<f32>();
    let most = libm::sqrtf(longest).min(
        libm::sqrtf(3.0)
            * turn
                .x_axis
                .length()
                .max(turn.y_axis.length())
                .max(turn.z_axis.length()),
    );
    (
        thing.place.transform_point3(part.middle),
        part.radius * most,
    )
}

/// A ball around everything.
fn ball(world: &World, parts: &[Part]) -> (Vec3, f32) {
    let mut low = Vec3::INFINITY;
    let mut high = Vec3::NEG_INFINITY;
    for thing in world.things.iter().flatten() {
        let (middle, radius) = placed_ball(&parts[thing.mesh.0 as usize], thing);
        (low, high) = (low.min(middle - radius), high.max(middle + radius));
    }
    if low.x > high.x {
        return (Vec3::ZERO, 1.0);
    }
    ((low + high) / 2.0, low.distance(high) / 2.0)
}

fn add_lamps(
    world: &World,
    thing: &Thing,
    number: u32,
    lamps: &mut Vec<LampRow>,
    weights: &mut Vec<f64>,
) {
    let mesh = &world.meshes[thing.mesh.0 as usize];
    let matter = &world.matters[thing.matter.0 as usize];
    let power = f64::from(matter.power().luminance()).max(1e-20);
    let mirrored = if thing.place.matrix3.determinant() < 0.0 {
        -1.0
    } else {
        1.0
    };
    for (part, face) in (0..).zip(&mesh.faces) {
        let [a, b, c] = face.map(|i| thing.place.transform_point3(mesh.points[i as usize]));
        let across = (b - a).cross(c - a);
        lamps.push(LampRow {
            corner: a,
            side: b - a,
            other: c - a,
            glow: matter.glow,
            normal: across.normalize_or_zero() * mirrored,
            beam: matter.beam,
            thing: number,
            part,
            ..LampRow::zeroed()
        });
        weights.push(power * f64::from(across.length()) / 2.0);
    }
}

fn heavens(world: &World) -> Vec<HeavenRow> {
    let sky = &world.sky;
    // Every direction has some chance, because the light between two pixels isn't that of either.
    let bright: Vec<f64> = sky
        .pixels
        .iter()
        .map(|p| f64::from(p.luminance().max(0.0)))
        .collect();
    let mean = bright.iter().sum::<f64>() / bright.len() as f64;
    let weights: Vec<f64> = bright.iter().map(|b| b + 0.1 * mean).collect();
    let sum: f64 = weights.iter().sum();
    let solid = 4.0 * std::f64::consts::PI / weights.len() as f64;
    sky.pixels
        .iter()
        .zip(&weights)
        .zip(alias_table(&weights))
        .map(|((light, weight), (keep, alias_to))| HeavenRow {
            light: *light,
            chance: if sum > 0.0 {
                (weight / sum / solid) as f32
            } else {
                0.0
            },
            keep,
            alias_to,
            pad: 0,
        })
        .collect()
}

fn fill_row(row: &mut WorldRow, world: &World, lamps: &[LampRow], shiners: &[ShinerRow]) {
    let sun = world.sky.sun;
    row.sun = sun.map_or(Bands::NONE, |sun| sun.light);
    row.sun_towards = sun.map_or(Vec3::Y, |sun| sun.towards.normalize_or(Vec3::Y));
    row.sun_radius = sun.map_or(0.0, |sun| sun.radius.clamp(1e-3, 1.0));
    row.lamps = lamps.len() as u32;
    row.shiners = shiners.len() as u32;
    row.sky_side = world.sky.side;
    row.sheets = u32::from(
        world
            .things
            .iter()
            .flatten()
            .any(|thing| kinds(&world.matters[thing.matter.0 as usize]) == SHEET),
    );
}

fn layout(gpu: &GpuContext) -> wgpu::BindGroupLayout {
    let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty,
        count: None,
    };
    let buffer = |ty| wgpu::BindingType::Buffer {
        ty,
        has_dynamic_offset: false,
        min_binding_size: None,
    };
    let texture = |view_dimension| wgpu::BindingType::Texture {
        sample_type: wgpu::TextureSampleType::Float { filterable: true },
        view_dimension,
        multisampled: false,
    };
    let smooth = wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering);
    let mut entries = vec![entry(0, buffer(wgpu::BufferBindingType::Uniform))];
    entries.extend((1..=6).map(|binding| {
        entry(
            binding,
            buffer(wgpu::BufferBindingType::Storage { read_only: true }),
        )
    }));
    entries.push(entry(7, smooth));
    entries.extend(
        (8..8 + 2 * SIZES.len() as u32)
            .map(|binding| entry(binding, texture(wgpu::TextureViewDimension::D2Array))),
    );
    entries.push(entry(18, texture(wgpu::TextureViewDimension::D2)));
    entries.push(entry(19, smooth));
    entries.push(entry(
        20,
        buffer(wgpu::BufferBindingType::Storage { read_only: true }),
    ));
    gpu.device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("light-world"),
            entries: &entries,
        })
}

fn group(
    gpu: &GpuContext,
    layout: &wgpu::BindGroupLayout,
    buffers: &Buffers,
    views: &[wgpu::TextureView],
    shine: &wgpu::TextureView,
    samplers: &[wgpu::Sampler; 2],
) -> wgpu::BindGroup {
    let all = [
        &buffers.world,
        &buffers.things,
        &buffers.corners,
        &buffers.faces,
        &buffers.matters,
        &buffers.lamps,
        &buffers.heavens,
    ];
    let mut resources: Vec<_> = all.iter().map(|b| b.as_entire_binding()).collect();
    resources.push(wgpu::BindingResource::Sampler(&samplers[0]));
    resources.extend(views.iter().map(wgpu::BindingResource::TextureView));
    resources.push(wgpu::BindingResource::TextureView(shine));
    resources.push(wgpu::BindingResource::Sampler(&samplers[1]));
    resources.push(buffers.shiners.as_entire_binding());
    let entries: Vec<_> = (0..)
        .zip(resources)
        .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
        .collect();
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("light-world"),
        layout,
        entries: &entries,
    })
}

/// Make the table for `shine_at` in `matter.wgsl`.
fn shine_table(gpu: &GpuContext) -> wgpu::TextureView {
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("light-shine"),
        size: wgpu::Extent3d {
            width: SHINE,
            height: SHINE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());
    let pipeline = gpu.compute_pipeline(include_str!("shaders/shine.wgsl"), "shine");
    let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("light-shine"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(&view),
        }],
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let mut pass = encoder.begin_compute_pass(&Default::default());
    pass.set_pipeline(&pipeline);
    pass.set_bind_group(0, &bind, &[]);
    pass.dispatch_workgroups(SHINE / 8, SHINE / 8, 1);
    drop(pass);
    gpu.queue.submit(Some(encoder.finish()));
    view
}

impl From<GpuError> for LightError {
    fn from(error: GpuError) -> Self {
        Self::Gpu(error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::pack_direction;

    #[test]
    fn choices_have_the_chances_that_they_should() {
        let weights = [3.0, 0.0, 1.0, 0.25, 5.0, 0.75];
        let table = alias_table(&weights);
        let mut chances = [0.0; 6];
        for (i, (keep, other)) in table.iter().enumerate() {
            chances[i] += f64::from(*keep) / 6.0;
            chances[*other as usize] += f64::from(1.0 - keep) / 6.0;
        }
        for (chance, weight) in chances.iter().zip(weights) {
            assert!((chance - weight / 10.0).abs() < 1e-6, "{chances:?}");
        }
    }

    #[test]
    fn directions_fit_into_32_bits() {
        assert_eq!(pack_direction(Vec3::Z), 0);
        assert_eq!(rows(&Affine3A::from_translation(Vec3::X))[3], 1.0);
    }
}
