//! Draws a [`View`] on the graphics card.
//!
//! Each pixel gets one ray for each sample, which is met exactly by ellipsoids. Samples are added
//! up until the picture is smooth. The work can be cut into pieces, so that no submission takes
//! long. What comes out is linear light without tone mapping.

use bytemuck::{Pod, Zeroable};
use ferron_core::glam::DVec3;
use ferron_gpu::{GpuContext, GpuError, read_buffer};

use super::air::{self, Dust, Shadow, tables};
use super::bodies::{BODIES, RADII};
use super::view::{
    ALBEDO, MOST_BLOCKERS, RINGS, View, bare_part, bare_phase, glow_colour, is_bare, limb_rings,
    phase_light,
};
use crate::planets;
use crate::solar::{AU_KM, BODY_EARTH, BODY_EUROPA, BODY_IO, BODY_MOON, BODY_SUN};

/// Rings that the Sun's disc is cut into.
const SUN_RINGS: usize = 16;
/// Side of the square that one workgroup draws.
const GROUP: u32 = 8;
/// Bodies with a smaller radius are drawn as dots, in pixels.
const SMALLEST: f64 = 1.5;

/// GPU uniform block for `shaders/volume_bodies.wgsl` (`struct Frame`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct FrameRow {
    size: [u32; 4],
    count: [u32; 4],
    half: [f32; 4],
    shadow: [f32; 4],
}

/// `struct Blocker` of `shaders/volume_bodies.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
struct BlockerRow {
    place: [f32; 4],
    pole: [f32; 4],
    drift: [f32; 4],
}

/// `struct Body` of `shaders/volume_bodies.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
struct BodyRow {
    x: [f32; 4],
    y: [f32; 4],
    z: [f32; 4],
    place: [f32; 4],
    sun: [f32; 4],
    look: [f32; 4],
    bare: [f32; 4],
    glow: [f32; 4],
    glow_colour: [f32; 4],
    blockers: [BlockerRow; MOST_BLOCKERS],
    count: [u32; 4],
}

/// GPU uniform block for `shaders/volume_develop.wgsl` (`struct Develop`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct DevelopRow {
    size: [f32; 4],
    half: [f32; 4],
    sun: [f32; 4],
    glare: [f32; 4],
    earth: [f32; 4],
    ring: [f32; 4],
}

/// GPU uniform block for `shaders/volume_dots.wgsl` (`struct Dots`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct DotsRow {
    right: [f32; 4],
    up: [f32; 4],
    back: [f32; 4],
    half: [f32; 4],
    more: [f32; 4],
}

/// `struct Dot` of `shaders/volume_dots.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
struct DotRow {
    place: [f32; 4],
    light: [f32; 4],
}

// Layouts must match the WGSL structs byte for byte.
const _: () = {
    assert!(size_of::<FrameRow>() == 64);
    assert!(size_of::<BlockerRow>() == 48);
    assert!(size_of::<BodyRow>() == 304);
    assert!(std::mem::offset_of!(BodyRow, blockers) == 144);
    assert!(std::mem::offset_of!(BodyRow, count) == 288);
    assert!(size_of::<DevelopRow>() == 96);
    assert!(size_of::<DotsRow>() == 80);
    assert!(size_of::<DotRow>() == 32);
};

/// How a picture is taken.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Look {
    /// How much brighter stars and planets smaller than a pixel are than they should be. With 1
    /// they are as invisible next to a sunlit planet as they are on photographs.
    pub stars: f32,
    /// Glare around the Sun, against that in a human eye (Stiles and Holladay's formula). A good
    /// lens has a tenth of that.
    pub glare: f32,
    /// Draw the Sun's corona, which one sees when something covers the disc.
    pub corona: bool,
    /// Dust of volcanoes in the Earth's air.
    pub dust: Dust,
    /// Steps through the Earth's air, from 1 to 64.
    pub steps: u32,
}

impl Default for Look {
    fn default() -> Self {
        Self {
            stars: 1.0,
            glare: 0.05,
            corona: true,
            dust: Dust::default(),
            steps: 16,
        }
    }
}

/// What a call of [`Picture::encode`] recorded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Piece {
    /// How many pixels were drawn.
    pub pixels: u32,
    /// If a sample of the whole picture is finished with it.
    pub whole: bool,
}

/// Takes pictures of the solar system.
pub struct Picture {
    size: [u32; 2],
    draw: wgpu::ComputePipeline,
    develop: wgpu::RenderPipeline,
    dots: wgpu::RenderPipeline,
    film: wgpu::Buffer,
    frame: wgpu::Buffer,
    bodies: wgpu::Buffer,
    tables: wgpu::Buffer,
    star_count: u32,
    small: wgpu::Buffer,
    small_count: u32,
    develop_row: wgpu::Buffer,
    dots_row: wgpu::Buffer,
    pictures: wgpu::TextureView,
    sampler: wgpu::Sampler,
    bright: [f64; BODIES],
    target: wgpu::TextureView,
    texture: wgpu::Texture,
    groups: Groups,
    /// What has changed since the last piece.
    news: Option<News>,
    look: Look,
    /// The distances and the dust that the Earth's shadow in the tables is for.
    shadow: Option<([f64; 2], Dust, f64)>,
    shadow_light: Option<([f64; 2], Shadow)>,
    /// The dust that the table of light past the Earth is for.
    past: Option<Dust>,
    /// Whole samples, and rows of the next one that are finished.
    samples: u32,
    row: u32,
    half: [f32; 2],
    develop_as: DevelopRow,
    seed: u32,
}

struct Groups {
    draw: wgpu::BindGroup,
    develop: wgpu::BindGroup,
    stars: wgpu::BindGroup,
    small: wgpu::BindGroup,
}

/// Contents for the buffers.
struct News {
    bodies: [BodyRow; BODIES],
    dots: DotsRow,
    small: Vec<DotRow>,
    shadow: Option<Vec<[f32; 4]>>,
    past: Option<Vec<[f32; 4]>>,
}

/// First entries in the buffer of tables, and one after the last.
struct Places {
    through: usize,
    again: usize,
    sky: usize,
    shadow: usize,
    past: usize,
    sun: usize,
    rings: usize,
    end: usize,
}

const RING_ENTRIES: usize = 1655;

const PLACES: Places = {
    let again = air::THROUGH[0] * air::THROUGH[1];
    let sky = again + air::AGAIN[0] * air::AGAIN[1];
    let shadow = sky + air::SKY;
    let past = shadow + air::SHADOW;
    let sun = past + air::PAST;
    let rings = sun + SUN_RINGS;
    Places {
        through: 0,
        again,
        sky,
        shadow,
        past,
        sun,
        rings,
        end: rings + RING_ENTRIES,
    }
};

/// How the bodies of Saturn's rings spread light: a power of the angle from straight on (Dones,
/// Cuzzi and Showalter 1993, "Voyager photometry of Saturn's A ring").
const RING_POWER: f64 = 3.301;

/// What that power has to be multiplied with, so that no light is lost.
fn ring_phase() -> f64 {
    let steps = 2000;
    let sum: f64 = (0..steps)
        .map(|i| {
            let angle = std::f64::consts::PI * (f64::from(i) + 0.5) / f64::from(steps);
            libm::pow(angle, RING_POWER) * libm::sin(angle)
        })
        .sum();
    2.0 / (sum * std::f64::consts::PI / f64::from(steps))
}

/// Everything that the shader has to know from here.
fn constants() -> String {
    let places = PLACES;
    let rgb = |[r, g, b]: air::Rgb| format!("vec3<f32>({r:e}, {g:e}, {b:e})");
    let sun = RADII[BODY_SUN][0];
    let mut text = String::new();
    for (name, value) in [
        ("SUN_RADIUS", sun),
        ("SUN_LIGHT", (AU_KM / sun) * (AU_KM / sun)),
        ("GROUND", air::GROUND),
        ("TOP", air::TOP),
        ("MOLECULES_HEIGHT", air::MOLECULES_HEIGHT),
        ("HAZE", air::HAZE),
        ("HAZE_SWALLOWS", air::HAZE_SWALLOWS),
        ("HAZE_HEIGHT", air::HAZE_HEIGHT),
        ("SLOWS", air::SLOWS),
        ("RING_INNER", RINGS[0]),
        ("RING_OUTER", RINGS[1]),
        ("RING_POWER", RING_POWER),
        ("RING_PHASE", ring_phase()),
    ] {
        text += &format!("const {name}: f32 = {value:e};\n");
    }
    for (name, value) in [
        ("LIMB", air::LIMB),
        ("MOLECULES", air::MOLECULES),
        ("OZONE", air::OZONE),
    ] {
        text += &format!("const {name} = {};\n", rgb(value));
    }
    for (name, value) in [
        ("THROUGH_FIRST", places.through),
        ("THROUGH_WIDTH", air::THROUGH[0]),
        ("THROUGH_HEIGHT", air::THROUGH[1]),
        ("AGAIN_FIRST", places.again),
        ("AGAIN_WIDTH", air::AGAIN[0]),
        ("AGAIN_HEIGHT", air::AGAIN[1]),
        ("SKY_FIRST", places.sky),
        ("SKY", air::SKY),
        ("SHADOW_FIRST", places.shadow),
        ("SHADOW", air::SHADOW),
        ("PAST_FIRST", places.past),
        ("PAST", air::PAST),
        ("SUN_RINGS_FIRST", places.sun),
        ("SUN_RINGS", SUN_RINGS),
        ("RINGS_FIRST", places.rings),
        ("RINGS", RING_ENTRIES),
    ] {
        text += &format!("const {name}: u32 = {value}u;\n");
    }
    text
}

fn row([r, g, b]: air::Rgb, a: f64) -> [f32; 4] {
    [r as f32, g as f32, b as f32, a as f32]
}

/// How much of the light the bodies of Saturn's rings throw back, at a distance from its middle.
/// The parts differ in colour and brightness (Cuzzi and others 2009, "Ring Particle Composition
/// and Size Distribution"). These are estimates, set to look like Cassini's pictures.
fn ring_colour(radius: f64) -> air::Rgb {
    let inside = [0.30, 0.27, 0.24];
    let bright = [0.74, 0.65, 0.54];
    let gap = [0.42, 0.38, 0.34];
    let outside = [0.64, 0.58, 0.51];
    let steps = [
        (91_980.0, inside, bright),
        (117_580.0, bright, gap),
        (122_170.0, gap, outside),
    ];
    let mut colour = inside;
    for (edge, before, after) in steps {
        let part = ((radius - edge) / 600.0 + 0.5).clamp(0.0, 1.0);
        if part > 0.0 {
            colour = std::array::from_fn(|c| before[c] + (after[c] - before[c]) * part);
        }
    }
    colour
}

/// Optical depth of Saturn's rings from their inner to their outer edge.
pub(crate) fn ring_depths() -> Vec<f64> {
    include_str!("rings.txt")
        .lines()
        .filter(|line| !line.starts_with('#'))
        .flat_map(str::split_whitespace)
        .map(|word| word.parse::<f64>().expect("the file has numbers here") / 1000.0)
        .collect()
}

fn table_rows() -> Vec<[f32; 4]> {
    let tables = tables();
    let mut rows: Vec<[f32; 4]> = Vec::with_capacity(PLACES.end);
    rows.extend(tables.through.iter().map(|value| row(*value, 0.0)));
    rows.extend(tables.again.iter().map(|value| row(*value, 0.0)));
    // The light of the sky lands on matte ground.
    rows.extend(tables.sky.iter().map(|value| row(*value, 0.0)));
    // These two follow with the first view.
    rows.extend([[1.0; 4]; air::SHADOW + air::PAST]);
    rows.extend(
        limb_rings::<SUN_RINGS>()
            .iter()
            .map(|(radius, light)| row(*light, *radius)),
    );
    let depths = ring_depths();
    let step = (RINGS[1] - RINGS[0]) / (RING_ENTRIES - 1) as f64;
    rows.extend(
        depths
            .iter()
            .enumerate()
            .map(|(i, depth)| row(ring_colour(RINGS[0] + step * i as f64), *depth)),
    );
    debug_assert_eq!(rows.len(), PLACES.end);
    rows
}

/// The stars that one sees without a telescope.
fn star_rows() -> Vec<DotRow> {
    include_str!("stars.txt")
        .lines()
        .filter(|line| !line.starts_with('#'))
        .filter_map(|line| {
            let mut numbers = line.split(' ').map(|word| word.parse::<f64>().ok());
            let mut next = || numbers.next().flatten();
            let (ascension, declination, magnitude, colour) = (next()?, next()?, next()?, next()?);
            let (sin, cos) = libm::sincos((ascension / 1000.0).to_radians());
            let (up, wide) = libm::sincos((declination / 1000.0).to_radians());
            let place = super::bodies::from_equator(DVec3::new(cos * wide, sin * wide, up));
            let light = libm::pow(10.0, -0.4 * (magnitude / 100.0 + 26.74));
            let colour = star_colour(colour / 100.0).map(|part| part * light);
            Some(DotRow {
                place: row(place.to_array(), 0.0),
                light: row(colour, 0.0),
            })
        })
        .collect()
}

/// Colour of a star from its B-V, against the Sun as white: the temperature by Ballesteros (2012)
/// and the light of a black body at 640, 550 and 450 nm.
fn star_colour(difference: f64) -> air::Rgb {
    let x = 0.92 * difference;
    let kelvin = 4600.0 * (1.0 / (x + 1.7) + 1.0 / (x + 0.62));
    let glow = |metres: f64, kelvin: f64| 1.0 / libm::expm1(0.014_387_77 / (metres * kelvin));
    let colour = [640e-9, 550e-9, 450e-9].map(|metres| glow(metres, kelvin) / glow(metres, 5772.0));
    colour.map(|part| part / colour[1])
}

/// What to multiply the pictures with, so that each body is as bright as it was measured to be.
fn brightness() -> [f64; BODIES] {
    let images = planets::images();
    std::array::from_fn(|body| {
        let layer = &images.layers()[body];
        // 64 by 32 pixels say enough.
        let level = 5;
        let width = (layer.size().0 >> level) as usize;
        let rows = layer.mips()[level].as_chunks::<4>().0.chunks(width);
        let count = rows.len() as f64;
        let (mut sum, mut all) = (0.0, 0.0);
        for (j, row) in rows.enumerate() {
            let area = libm::sin(std::f64::consts::PI * (j as f64 + 0.5) / count);
            for (i, [r, g, b, _]) in row.iter().enumerate() {
                // What one sees best from the side is the equator, and of the Moon the near side.
                let area = if is_bare(body) {
                    area * area
                } else {
                    area * area * area
                };
                let area = if body == BODY_MOON {
                    let east = std::f64::consts::TAU * ((i as f64 + 0.5) / width as f64 - 0.5);
                    area * libm::cos(east).max(0.0)
                } else {
                    area
                };
                let [r, g, b] = [r, g, b].map(|part| linear(f64::from(*part) / 255.0));
                sum += area * (0.2126 * r + 0.7152 * g + 0.0722 * b);
                all += area;
            }
        }
        disc_brightness(body) * all / sum.max(1e-9)
    })
}

/// How bright a body is where the Sun is overhead and one looks straight down. A matte ball looks
/// two thirds as bright as that, and one of bare ground has no darker edge.
fn disc_brightness(body: usize) -> f64 {
    match body {
        // The air and the clouds over the sea are not in the picture of the Earth.
        BODY_EARTH => 0.30 * 1.5,
        _ if is_bare(body) => ALBEDO[body],
        _ => ALBEDO[body] * 1.5,
    }
}

fn linear(value: f64) -> f64 {
    if value <= 0.040_45 {
        value / 12.92
    } else {
        libm::pow((value + 0.055) / 1.055, 2.4)
    }
}

impl Picture {
    /// Format of the picture: linear light, 1 for a white matte surface that faces the Sun at the
    /// distance of the Earth. Alpha says how much of the empty sky is left.
    pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

    /// What a device has to offer for pictures up to a size.
    pub fn required_limits(width: u32, height: u32) -> wgpu::Limits {
        let basic = wgpu::Limits::default();
        let pixels = u64::from(width) * u64::from(height);
        wgpu::Limits {
            max_texture_dimension_2d: basic.max_texture_dimension_2d.max(width).max(height),
            max_storage_buffer_binding_size: basic.max_storage_buffer_binding_size.max(16 * pixels),
            max_buffer_size: basic.max_buffer_size.max(16 * pixels),
            ..basic
        }
    }

    /// Get ready for pictures of a size.
    ///
    /// # Errors
    ///
    /// If the device offers less than [`Picture::required_limits`].
    pub fn new(gpu: &GpuContext, width: u32, height: u32) -> Result<Self, GpuError> {
        gpu.require_limits(&Self::required_limits(width, height))?;
        let device = &gpu.device;
        let source = constants() + include_str!("../shaders/volume_bodies.wgsl");
        let draw = gpu.compute_pipeline(&source, "draw");
        let develop = render_pipeline(
            gpu,
            "volume-develop",
            include_str!("../shaders/volume_develop.wgsl"),
            ["cover", "show"],
            None,
        );
        // Light adds up, as much as what is in front lets through.
        let dots = render_pipeline(
            gpu,
            "volume-dots",
            include_str!("../shaders/volume_dots.wgsl"),
            ["spread", "glow"],
            Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::DstAlpha,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Zero,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
            }),
        );
        let uniform = |label, size: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let frame = uniform("volume-frame", size_of::<FrameRow>());
        let develop_row = uniform("volume-develop", size_of::<DevelopRow>());
        let dots_row = uniform("volume-dots", size_of::<DotsRow>());
        let filled = |label, contents: &[u8]| {
            use wgpu::util::DeviceExt;
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            })
        };
        let stars = star_rows();
        let star_count = stars.len() as u32;
        let stars = filled("volume-stars", bytemuck::cast_slice(&stars));
        let small = filled(
            "volume-small",
            bytemuck::cast_slice(&[DotRow::default(); BODIES]),
        );
        let bodies = filled(
            "volume-bodies",
            bytemuck::cast_slice(&[BodyRow::default(); BODIES]),
        );
        let tables = filled("volume-tables", bytemuck::cast_slice(&table_rows()));
        let (pictures, sampler) = upload(gpu);
        let film = film(gpu, [width, height]);
        let (texture, target) = target(gpu, [width, height]);
        let groups = Groups {
            draw: draw_group(
                gpu, &draw, &frame, &bodies, &tables, &film, &pictures, &sampler,
            ),
            develop: group(gpu, &develop, &develop_row, &film),
            stars: group(gpu, &dots, &dots_row, &stars),
            small: group(gpu, &dots, &dots_row, &small),
        };
        Ok(Self {
            size: [width, height],
            draw,
            develop,
            dots,
            film,
            frame,
            bodies,
            tables,
            star_count,
            small,
            small_count: 0,
            develop_row,
            dots_row,
            pictures,
            sampler,
            bright: brightness(),
            target,
            texture,
            groups,
            news: None,
            look: Look::default(),
            shadow: None,
            shadow_light: None,
            past: None,
            samples: 0,
            row: 0,
            half: [1.0; 2],
            develop_as: DevelopRow::zeroed(),
            seed: 0,
        })
    }

    /// Change the size of the picture. It starts again then, and has to be shown its view again.
    ///
    /// # Errors
    ///
    /// If the device offers less than [`Picture::required_limits`]. The size stays the same then.
    pub fn resize(&mut self, gpu: &GpuContext, width: u32, height: u32) -> Result<(), GpuError> {
        if self.size == [width, height] {
            return Ok(());
        }
        gpu.require_limits(&Self::required_limits(width, height))?;
        self.size = [width, height];
        self.film = film(gpu, self.size);
        (self.texture, self.target) = target(gpu, self.size);
        self.groups.draw = draw_group(
            gpu,
            &self.draw,
            &self.frame,
            &self.bodies,
            &self.tables,
            &self.film,
            &self.pictures,
            &self.sampler,
        );
        self.groups.develop = group(gpu, &self.develop, &self.develop_row, &self.film);
        self.restart();
        Ok(())
    }

    /// Width and height in pixels.
    pub fn size(&self) -> [u32; 2] {
        self.size
    }

    /// The same number gives the same picture.
    pub fn set_seed(&mut self, seed: u32) {
        self.seed = seed;
        self.restart();
    }

    /// Show something else, or in another way. The picture starts again.
    pub fn show(&mut self, view: &View, look: &Look) {
        let [width, height] = self.size.map(f64::from);
        let half = view.camera.half(width / height);
        self.half = [half.x as f32, half.y as f32];
        let pixel = 2.0 * half.y / height;
        let mut small = Vec::new();
        let bodies = std::array::from_fn(|body| {
            let seen = &view.bodies[body];
            let large = view.size_of(body) > SMALLEST * pixel;
            if !large {
                small.push(DotRow {
                    place: row(seen.away.normalize().to_array(), 0.0),
                    light: row(
                        [view.light_of(body); 3],
                        if body == BODY_SUN { 1.0 } else { 0.0 },
                    ),
                });
            }
            self.body_row(view, body, large)
        });
        let shadow = self.shadow_of_the_earth(view, look.dust);
        self.develop_as = self.glare(view, look);
        self.look = *look;
        let space = |axis: DVec3| row(axis.to_array(), 0.0);
        let past = (self.past != Some(look.dust)).then(|| {
            self.past = Some(look.dust);
            let table = air::past_table(look.dust);
            table.iter().map(|light| row(*light, 0.0)).collect()
        });
        // What the graphics card didn't get yet, unless it is outdated.
        let (old_shadow, old_past) = match self.news.take() {
            Some(news) => (news.shadow, news.past),
            None => (None, None),
        };
        self.news = Some(News {
            bodies,
            dots: DotsRow {
                right: space(view.camera.right),
                up: space(view.camera.up),
                back: space(-view.camera.ahead),
                half: [
                    self.half[0],
                    self.half[1],
                    1.0 / width as f32,
                    1.0 / height as f32,
                ],
                more: [look.stars, 0.0, 0.0, 0.0],
            },
            small,
            shadow: shadow.or(old_shadow),
            past: past.or(old_past),
        });
        self.restart();
    }

    /// Light of the Sun that lenses and eyes spread over the picture.
    fn glare(&self, view: &View, look: &Look) -> DevelopRow {
        let [width, height] = self.size.map(|size| size as f32);
        let axes = view.camera.axes();
        // 10 / θ² candelas per square metre for a lux, with θ in degrees.
        let degree = 1.0_f64.to_radians();
        let spread = 10.0 * degree * degree * std::f64::consts::PI * f64::from(look.glare);
        let direct = [view.sunlight * view.light_of(BODY_SUN) * spread; 3];
        let toward = |body: usize| {
            let place = (axes * view.bodies[body].away).normalize();
            row(place.to_array(), view.size_of(body))
        };
        // The Earth's air bends light to where the Earth covers the Sun.
        let ring = self.bent_to(view).map(|part| part * spread);
        DevelopRow {
            size: [width, height, 1.0, 0.0],
            half: [self.half[0], self.half[1], 0.0, 0.0],
            sun: toward(BODY_SUN),
            glare: row(direct, 0.0),
            earth: toward(BODY_EARTH),
            ring: row(ring, if ring[0] > 0.0 { 1.0 } else { 0.0 }),
        }
    }

    /// How much sunlight the Earth's air bends to the camera, if that is in its shadow close to
    /// the Moon.
    fn bent_to(&self, view: &View) -> air::Rgb {
        let Some((distances, shadow)) = &self.shadow_light else {
            return [0.0; 3];
        };
        let earth = view.bodies[BODY_EARTH].away;
        let sun = view.bodies[BODY_SUN].away;
        if view.sunlight > 0.0 || (earth.length() - distances[1]).abs() > 5000.0 {
            return [0.0; 3];
        }
        let along = sun.normalize();
        shadow.at((earth - along * earth.dot(along)).length())
    }

    fn body_row(&self, view: &View, body: usize, large: bool) -> BodyRow {
        let seen = &view.bodies[body];
        let axes = view.camera.axes() * seen.turn;
        let back = seen.turn.transpose();
        let [wide, tall] = RADII[body];
        let eye = back * -seen.away / DVec3::new(wide, wide, tall);
        let au = AU_KM / seen.sun.length().max(1.0);
        let phase = view.phase_of(body);
        let kind = match body {
            BODY_SUN => 0.0,
            _ if is_bare(body) => 2.0,
            _ => 1.0,
        };
        let mut blockers = [BlockerRow::default(); MOST_BLOCKERS];
        for (place, blocker) in blockers.iter_mut().zip(&seen.blockers) {
            let [wide, tall] = RADII[blocker.body];
            let pole = view.bodies[blocker.body].turn.z_axis;
            let air = blocker.body == BODY_EARTH && body == BODY_MOON;
            *place = BlockerRow {
                place: row((back * blocker.at).to_array(), wide),
                pole: row((back * pole).to_array(), wide / tall),
                drift: row(
                    (back * blocker.drift).to_array(),
                    if air { 1.0 } else { 0.0 },
                ),
            };
        }
        // The pictures of Io and Europa start at 0° and not at 180°. That of Io has no poles.
        let shift = if matches!(body, BODY_IO | BODY_EUROPA) {
            0.5
        } else {
            0.0
        };
        let good = if body == BODY_IO { 55.0_f64 } else { 90.0 };
        let (glow, glow_light) = match seen.glow {
            Some((from, at, light)) => (
                (back * at).normalize(),
                glow_colour(from).map(|part| part * light * au * au),
            ),
            None => (DVec3::Z, [0.0; 3]),
        };
        BodyRow {
            x: row(axes.x_axis.to_array(), wide),
            y: row(axes.y_axis.to_array(), wide),
            z: row(axes.z_axis.to_array(), tall),
            place: row(
                (view.camera.axes() * seen.away).to_array(),
                eye.length_squared() - 1.0,
            ),
            sun: row((back * seen.sun).to_array(), au * au),
            look: row([self.bright[body]; 3], kind),
            bare: [
                bare_part(phase) as f32,
                (phase_light(body, phase) / bare_phase(phase).max(1e-6)) as f32,
                shift,
                good.to_radians() as f32,
            ],
            glow: row(glow.to_array(), 0.0),
            glow_colour: row(glow_light, 0.0),
            blockers,
            count: [seen.blockers.len() as u32, u32::from(large), 0, 0],
        }
    }

    /// The table of the Earth's shadow, if the Moon is in it and the old one doesn't fit.
    fn shadow_of_the_earth(&mut self, view: &View, dust: Dust) -> Option<Vec<[f32; 4]>> {
        let moon = &view.bodies[BODY_MOON];
        let earth = moon
            .blockers
            .iter()
            .find(|blocker| blocker.body == BODY_EARTH)?;
        let distances = [(moon.sun - earth.at).length(), earth.at.length()];
        if let Some((for_distances, for_dust, _)) = self.shadow
            && for_dust == dust
            && (for_distances[1] - distances[1]).abs() < 1000.0
        {
            return None;
        }
        let shadow = Shadow::new(distances[0], distances[1], dust);
        self.shadow = Some((distances, dust, shadow.reach));
        Some(shadow.light.iter().map(|light| row(*light, 0.0)).collect())
    }

    /// Start the picture again.
    pub fn restart(&mut self) {
        self.samples = 0;
        self.row = 0;
    }

    /// Samples of each pixel so far.
    pub fn samples(&self) -> u32 {
        self.samples
    }

    /// Record the drawing of about so many pixels, and at most of what is left of this sample.
    /// Submit the commands before the next call if one submission shouldn't take longer.
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        pixels: u32,
    ) -> Piece {
        let [width, height] = self.size;
        if let Some(news) = self.news.take() {
            gpu.record_write(encoder, &self.bodies, &news.bodies);
            gpu.record_write(encoder, &self.dots_row, &[news.dots]);
            gpu.record_write(encoder, &self.small, &news.small);
            self.small_count = news.small.len() as u32;
            if let Some(shadow) = news.shadow {
                gpu.record_write_at(encoder, &self.tables, PLACES.shadow, &shadow);
            }
            if let Some(past) = news.past {
                gpu.record_write_at(encoder, &self.tables, PLACES.past, &past);
            }
        }
        let rows = (pixels / width / GROUP * GROUP)
            .max(GROUP)
            .min(height - self.row);
        gpu.record_write(
            encoder,
            &self.frame,
            &[FrameRow {
                size: [width, height, self.row, rows],
                count: [
                    self.samples,
                    self.look.steps.clamp(1, 64),
                    u32::from(self.look.corona),
                    self.seed,
                ],
                half: [
                    self.half[0],
                    self.half[1],
                    2.0 * self.half[1] / height as f32,
                    0.0,
                ],
                shadow: [
                    self.shadow.map_or(1.0, |(_, _, reach)| reach) as f32,
                    0.0,
                    0.0,
                    0.0,
                ],
            }],
        );
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("volume-bodies"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.draw);
            pass.set_bind_group(0, &self.groups.draw, &[]);
            pass.dispatch_workgroups(width.div_ceil(GROUP), rows.div_ceil(GROUP), 1);
        }
        self.row += rows;
        let whole = self.row >= height;
        if whole {
            self.row = 0;
            self.samples += 1;
        }
        Piece {
            pixels: rows * width,
            whole,
        }
    }

    /// Record the picture from all whole samples, with the stars, into [`Picture::view`]. Call it
    /// between samples, when the last piece was a whole one.
    pub fn encode_picture(&self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        let mut row = self.develop_as;
        row.size[2] = 1.0 / self.samples.max(1) as f32;
        gpu.record_write(encoder, &self.develop_row, &[row]);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("volume-develop"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.develop);
        pass.set_bind_group(0, &self.groups.develop, &[]);
        pass.draw(0..3, 0..1);
        pass.set_pipeline(&self.dots);
        pass.set_bind_group(0, &self.groups.stars, &[]);
        pass.draw(0..4, 0..self.star_count);
        pass.set_bind_group(0, &self.groups.small, &[]);
        pass.draw(0..4, 0..self.small_count);
    }

    /// The finished picture, in [`Picture::FORMAT`]. It changes with [`Picture::resize`].
    pub fn view(&self) -> &wgpu::TextureView {
        &self.target
    }

    /// The film: mean light of each pixel, and how much of the empty sky one sees there. Stars,
    /// small bodies and glare aren't in it.
    ///
    /// # Errors
    ///
    /// If the GPU can't be read.
    pub fn read(&self, gpu: &GpuContext) -> Result<Vec<[f32; 4]>, GpuError> {
        let [width, height] = self.size;
        let mut pixels: Vec<[f32; 4]> =
            read_buffer(gpu, &self.film, u64::from(width * height) as usize)?;
        let part = 1.0 / self.samples.max(1) as f32;
        for pixel in &mut pixels {
            *pixel = pixel.map(|value| value * part);
        }
        Ok(pixels)
    }
}

fn film(gpu: &GpuContext, [width, height]: [u32; 2]) -> wgpu::Buffer {
    gpu.storage_buffer("volume-film", width * height * 4)
}

fn target(gpu: &GpuContext, [width, height]: [u32; 2]) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("volume-picture"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: Picture::FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

#[expect(
    clippy::too_many_arguments,
    reason = "one for each thing the shader reads"
)]
fn draw_group(
    gpu: &GpuContext,
    pipeline: &wgpu::ComputePipeline,
    frame: &wgpu::Buffer,
    bodies: &wgpu::Buffer,
    tables: &wgpu::Buffer,
    film: &wgpu::Buffer,
    pictures: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    let buffer = |binding| wgpu::BindGroupEntry {
        binding,
        resource: [frame, bodies, tables, film][binding as usize].as_entire_binding(),
    };
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("volume-bodies"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            buffer(0),
            buffer(1),
            buffer(2),
            buffer(3),
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(pictures),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

/// A uniform and a list, which is all that the passes that draw need.
fn group(
    gpu: &GpuContext,
    pipeline: &wgpu::RenderPipeline,
    uniform: &wgpu::Buffer,
    list: &wgpu::Buffer,
) -> wgpu::BindGroup {
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("volume-picture"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: list.as_entire_binding(),
            },
        ],
    })
}

fn render_pipeline(
    gpu: &GpuContext,
    label: &str,
    source: &str,
    [vertex, fragment]: [&str; 2],
    blend: Option<wgpu::BlendState>,
) -> wgpu::RenderPipeline {
    let module = gpu
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
    gpu.device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some(vertex),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(fragment),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: Picture::FORMAT,
                    blend,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        })
}

/// The pictures of the bodies with their smaller copies.
fn upload(gpu: &GpuContext) -> (wgpu::TextureView, wgpu::Sampler) {
    let images = planets::images();
    let (width, height) = images.layers()[0].size();
    let levels = images.layers()[0].mips().len() as u32;
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("volume-pictures"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: BODIES as u32,
        },
        mip_level_count: levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (layer, image) in (0..).zip(images.layers()) {
        for (level, pixels) in (0..).zip(image.mips()) {
            let size = [width >> level, height >> level];
            gpu.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: level,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                pixels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4 * size[0]),
                    rows_per_image: None,
                },
                wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
            );
        }
    }
    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("volume-pictures"),
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    let sampler = gpu.device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("volume-pictures"),
        address_mode_u: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        ..Default::default()
    });
    (view, sampler)
}

#[cfg(test)]
mod tests;
