//! Following photons of visible light on the graphics card.
//!
//! [`Sparks`] turns the steps of fast particles into [`Source`]s of light, and [`Light`] follows every
//! photon of them: where it is absorbed, turned, thrown back or bent, and which sensor sees it when.

use bytemuck::{Pod, Zeroable};
use ferron_gpu::{Bounds, Form, GpuContext, Placed, RANDOM, Rays, Way, read_buffer, wgpu};

use crate::charged::Motion;
use crate::dice::{Dice, Vec3, length, unit};
use crate::matter::ALPHA;
use crate::optics::WAVELENGTHS;
use crate::{Body, Kind, Matter, Particle, RadiationError, Shape, Shower, Space, Step, Watcher};

/// `Source` in `light.wgsl`: where light starts.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Source {
    start: [f32; 3],
    time: f32,
    reach: [f32; 3],
    lasting: f32,
    beta: [f32; 2],
    /// The number of its first photon, and before [`Light::start`] how many it has.
    count: u32,
    medium: u32,
    kind: u32,
    wavelength: f32,
    spread: f32,
    _pad: u32,
}

const _: () = assert!(size_of::<Source>() == 64);

const CHERENKOV: u32 = 0;
const FLASH: u32 = 1;
const LAMP: u32 = 2;
const BEAM: u32 = 3;
const CASCADE: u32 = 4;

fn small(v: Vec3) -> [f32; 3] {
    v.map(|v| v as f32)
}

impl Source {
    fn plain(kind: u32, medium: usize, at: Vec3, time: f64, count: u32) -> Self {
        Self {
            start: small(at),
            time: time as f32,
            count,
            medium: medium as u32,
            kind,
            ..Zeroable::zeroed()
        }
    }

    /// The middle of the places where its light starts.
    pub fn middle(&self) -> Vec3 {
        std::array::from_fn(|i| f64::from(self.start[i]) + 0.5 * f64::from(self.reach[i]))
    }

    /// Where the particle that makes it flies to. Zero if it starts at one point.
    pub fn heading(&self) -> Vec3 {
        let way = self.reach.map(f64::from);
        if length(way) > 0.0 { unit(way) } else { way }
    }

    /// Cherenkov light of a particle that flies straight from one place to another. Its speed is a share
    /// of that of light, and [`cherenkov`] says how many photons there should be.
    pub fn track(medium: usize, from: Vec3, to: Vec3, time: f64, beta: f64, count: u32) -> Self {
        let reach: Vec3 = std::array::from_fn(|i| to[i] - from[i]);
        Self {
            reach: small(reach),
            lasting: (length(reach) / (beta * crate::LIGHT)) as f32,
            beta: [beta as f32; 2],
            ..Self::plain(CHERENKOV, medium, from, time, count)
        }
    }

    /// Photons of one wavelength \[nm\] that go from a point to all sides at once. `medium` is the
    /// number of the matter around it, and `time` is in ns.
    pub fn lamp(medium: usize, at: Vec3, time: f64, wavelength: f64, count: u32) -> Self {
        Self {
            wavelength: wavelength as f32,
            ..Self::plain(LAMP, medium, at, time, count)
        }
    }

    /// The same, but all of them go one way.
    pub fn beam(
        medium: usize,
        at: Vec3,
        along: Vec3,
        time: f64,
        wavelength: f64,
        count: u32,
    ) -> Self {
        Self {
            reach: small(along),
            wavelength: wavelength as f32,
            ..Self::plain(BEAM, medium, at, time, count)
        }
    }

    /// Cherenkov light of a shower that is too large to follow, from one point of it. Most of it goes
    /// about 41 degrees from the direction of the shower in ice and water, and some goes anywhere.
    pub fn cascade(medium: usize, at: Vec3, along: Vec3, time: f64, count: u32) -> Self {
        Self {
            reach: small(along),
            ..Self::plain(CASCADE, medium, at, time, count)
        }
    }

    pub fn count(&self) -> u32 {
        self.count
    }
}

/// How many photons of Cherenkov light a particle makes on a metre, by the formula of Frank and Tamm.
/// `beta` is its speed over that of light, and `band` has the wavelengths that count \[nm\].
pub fn cherenkov(matter: &Matter, charge: f64, beta: f64, band: [f64; 2]) -> f64 {
    Shine::new(matter, band).photons(charge, beta * beta)
}

/// Cherenkov light of one matter, ready for many particles.
#[derive(Clone, Debug)]
struct Shine {
    /// One over the square of the refractive index at even steps in one over the wavelength, the least
    /// first, and before each the sum of all that come before it.
    slowness: Vec<[f64; 2]>,
    /// Photons on a metre for a charge of 1, if the sine of the angle were 1 at one of the steps.
    each: f64,
}

impl Shine {
    fn new(matter: &Matter, band: [f64; 2]) -> Self {
        const STEPS: usize = 64;
        let (low, high) = (1.0 / band[1], 1.0 / band[0]);
        let mut slowness: Vec<[f64; 2]> = matter
            .optics
            .iter()
            .flat_map(|optics| {
                (0..STEPS).map(|i| {
                    let wave = low + (high - low) * (i as f64 + 0.5) / STEPS as f64;
                    let index = optics.at(1.0 / wave).index;
                    [0.0, 1.0 / (index * index)]
                })
            })
            .collect();
        slowness.sort_unstable_by(|a, b| a[1].total_cmp(&b[1]));
        let mut sum = 0.0;
        for [before, own] in &mut slowness {
            *before = sum;
            sum += *own;
        }
        // Photons for each nm of one over the wavelength in nm, and nm in a metre.
        let each = 2.0 * std::f64::consts::PI * ALPHA * (high - low) * 1e9 / STEPS as f64;
        Self { slowness, each }
    }

    /// Photons on a metre. The sum of `1 - 1 / (beta n)²` over all steps where that is above 0.
    fn photons(&self, charge: f64, beta2: f64) -> f64 {
        let shining = self.slowness.partition_point(|[_, own]| *own < beta2);
        let Some([before, last]) = shining.checked_sub(1).map(|i| self.slowness[i]) else {
            return 0.0;
        };
        self.each * charge * charge * (shining as f64 - (before + last) / beta2)
    }
}

/// The cosine of the angle of Cherenkov light at a wavelength \[nm\], if there is any.
pub fn cherenkov_cosine(matter: &Matter, beta: f64, wavelength: f64) -> Option<f64> {
    let speed = beta * matter.optics.as_ref()?.at(wavelength).index;
    (speed > 1.0).then(|| 1.0 / speed)
}

/// Watches particles, and collects the light that they make.
#[derive(Clone, Debug)]
pub struct Sparks<'a> {
    space: &'a Space,
    /// For each matter.
    shine: Vec<Shine>,
    dice: Dice,
    share: f64,
    pub sources: Vec<Source>,
    /// Photons that would have been made by Cherenkov light and by flashes, on average and without
    /// `share`.
    pub mean: [f64; 2],
}

impl<'a> Sparks<'a> {
    /// Light with wavelengths in `band` \[nm\]. Of every photon only a `share` is started: with sensors
    /// that see at most a fifth of them, four fifths needn't be followed. Tell [`LightSettings`] the
    /// same share.
    pub fn new(space: &'a Space, band: [f64; 2], share: f64, seed: u64) -> Self {
        let matters = space.matters.iter();
        Self {
            space,
            shine: matters.map(|matter| Shine::new(matter, band)).collect(),
            dice: Dice::new(seed, 0x5bac),
            share,
            sources: vec![],
            mean: [0.0; 2],
        }
    }

    pub fn space(&self) -> &'a Space {
        self.space
    }

    pub fn photons(&self) -> u64 {
        self.sources.iter().map(|s| u64::from(s.count)).sum()
    }
}

impl Watcher for Sparks<'_> {
    fn step(&mut self, step: &Step) {
        let medium = self.space.bodies[step.body as usize].matter;
        let matter = &self.space.matters[medium];
        if matter.optics.is_none() || step.kind == Kind::Photon && step.kept == 0.0 {
            return;
        }
        let reach: Vec3 = std::array::from_fn(|i| step.to[i] - step.from[i]);
        let source = |kind, count, beta: [f64; 2]| Source {
            reach: small(reach),
            lasting: (step.time[1] - step.time[0]) as f32,
            beta: beta.map(|v| v as f32),
            ..Source::plain(kind, medium, step.from, step.time[0], count)
        };
        let far = length(reach);
        if step.kind != Kind::Photon && far > 0.0 {
            let motions = step.energy.map(|energy| Motion::new(step.kind, energy));
            let beta = motions.map(|motion| motion.beta2.sqrt());
            let photons = |beta: f64| self.shine[medium].photons(motions[0].charge, beta * beta);
            let yields = beta.map(photons);
            let middle = photons(0.5 * (beta[0] + beta[1]));
            let mean = far * (yields[0] + 4.0 * middle + yields[1]) / 6.0;
            self.mean[0] += mean;
            let count = self.dice.count(mean * self.share);
            if count > 0 {
                self.sources.push(source(CHERENKOV, count, beta));
            }
        }
        if let Some(flash) = matter.flash
            && step.kept > 0.0
        {
            let mean = flash.photons * step.kept;
            self.mean[1] += mean;
            let count = self.dice.count(mean * self.share);
            if count > 0 {
                let mut source = source(FLASH, count, [0.0; 2]);
                if step.kind == Kind::Photon {
                    // It left its energy at the end of its way.
                    source.start = small(step.to);
                    source.reach = [0.0; 3];
                    source.time = step.time[1] as f32;
                    source.lasting = 0.0;
                }
                self.sources.push(source);
            }
        }
    }

    /// A shower that isn't followed still shines: as much as one of its energy does on average, from
    /// places on its axis, around the angle of Cherenkov light.
    fn shower(&mut self, shower: &Shower) {
        let medium = self.space.bodies[shower.body as usize].matter;
        let matter = &self.space.matters[medium];
        let Particle {
            at,
            along,
            energy,
            time,
            ..
        } = shower.start;
        let track = SHOWER_TRACK / matter.density * energy * 1e-3;
        let mean = track * self.shine[medium].photons(1.0, 1.0);
        self.mean[0] += mean;
        let count = self.dice.count(mean * self.share);
        let parts = count.clamp(1, 12);
        let shape = ShowerShape::new(energy);
        for part in 0..parts {
            let share = (f64::from(part) + self.dice.roll()) / f64::from(parts);
            let far = shape.depth(share) * matter.shower_length();
            let own = count / parts + u32::from(part < count % parts);
            if own > 0 {
                let place = std::array::from_fn(|i| at[i] + far * along[i]);
                let time = time + far / crate::LIGHT;
                self.sources
                    .push(Source::cascade(medium, place, along, time, own));
            }
        }
    }
}

/// Metres of a fast particle's track that shine as brightly as a shower, for each GeV and at 1 g/cm³,
/// and the shape of a shower along its way (Aartsen et al. 2013, appendix B).
const SHOWER_TRACK: f64 = 5.21 * 0.924;

/// How the light of a shower is spread along its way.
struct ShowerShape {
    /// How much there is up to the end of each step.
    sums: [f64; 200],
    /// How long a step is, in radiation lengths.
    step: f64,
}

impl ShowerShape {
    fn new(energy: f64) -> Self {
        let a = (2.03 + 0.604 * libm::log(energy * 1e-3)).max(1.05);
        let b = 0.633;
        let mut sums = [0.0; 200];
        let step = (3.0 * a / b + 10.0) / sums.len() as f64;
        let mut sum = 0.0;
        for (i, own) in sums.iter_mut().enumerate() {
            let at = (i as f64 + 0.5) * step;
            sum += libm::exp((a - 1.0) * libm::log(at) - b * at);
            *own = sum;
        }
        Self { sums, step }
    }

    /// Where a share of the light has started, in radiation lengths.
    fn depth(&self, share: f64) -> f64 {
        let wanted = share * self.sums[self.sums.len() - 1];
        let i = self.sums.partition_point(|sum| *sum < wanted);
        (i.min(self.sums.len() - 1) as f64 + 0.5) * self.step
    }
}

/// What a surface does with light.
#[derive(Clone, Debug, PartialEq)]
pub enum Finish {
    /// Let it through and throw it back, as the two sides say (Fresnel).
    Clear,
    /// Throw a share back to all sides like paper, and swallow the rest.
    Matte(f32),
    /// Throw a share back like a mirror, and swallow the rest.
    Mirror(f32),
    Sensor(Sensor),
}

/// A surface that sees photons.
#[derive(Clone, Debug, PartialEq)]
pub struct Sensor {
    /// The share that it sees, by wavelength \[nm\], with straight lines between the points and
    /// nothing outside.
    pub sees: Vec<[f64; 2]>,
    /// Of the others, the share that is thrown back like by a mirror.
    pub shine: f32,
    /// How exact its clock is: a standard deviation \[ns\].
    pub blur: f32,
}

impl Sensor {
    /// A large tube behind glass, like the ones of Super-Kamiokande: 22% at 390 nm, where it sees
    /// most, and 70% of what its cathode sets free arrives (Abe et al. 2011, Fukuda et al. 2003). The
    /// rest of the curve is drawn by hand after what such cathodes do.
    pub fn large_tube() -> Self {
        let curve = [
            [280.0, 0.0],
            [300.0, 0.02],
            [320.0, 0.09],
            [340.0, 0.165],
            [360.0, 0.205],
            [390.0, 0.22],
            [420.0, 0.21],
            [450.0, 0.185],
            [480.0, 0.155],
            [510.0, 0.115],
            [540.0, 0.07],
            [580.0, 0.035],
            [620.0, 0.015],
            [660.0, 0.003],
            [700.0, 0.0],
        ];
        Self {
            sees: curve.map(|[nm, share]| [nm, 0.7 * share]).to_vec(),
            shine: 0.2,
            blur: 2.1,
        }
    }

    /// A sensor of IceCube. It sees 10% of the light that meets it from its front at 400 nm (Aartsen et
    /// al. 2013). It looks only down, so half of that is taken here for light from any side. The rest
    /// of the curve is drawn by hand. [`ice_array`](crate::ice_array) says what `larger` is.
    pub fn ice_ball(larger: f64) -> Self {
        let curve = [
            [300.0, 0.0],
            [315.0, 0.01],
            [335.0, 0.06],
            [360.0, 0.11],
            [400.0, 0.1315],
            [440.0, 0.12],
            [480.0, 0.098],
            [520.0, 0.065],
            [560.0, 0.032],
            [600.0, 0.014],
            [650.0, 0.004],
            [690.0, 0.0],
        ];
        Self {
            sees: curve
                .map(|[nm, share]| [nm, 0.5 * 0.9 * 0.85 * share / (larger * larger)])
                .to_vec(),
            shine: 0.0,
            blur: 2.0,
        }
    }

    /// Sees every photon.
    pub fn perfect() -> Self {
        Self {
            sees: vec![[1.0, 1.0], [1e4, 1.0]],
            shine: 0.0,
            blur: 0.0,
        }
    }

    pub fn at(&self, nm: f64) -> f64 {
        let above = self.sees.partition_point(|p| p[0] <= nm);
        if above == 0 || above == self.sees.len() {
            return 0.0;
        }
        let ([x0, y0], [x1, y1]) = (self.sees[above - 1], self.sees[above]);
        y0 + (y1 - y0) * (nm - x0) / (x1 - x0)
    }
}

/// Something with a surface. The matter of its body is inside.
#[derive(Clone, Debug, PartialEq)]
pub struct Thing {
    pub body: Body,
    /// The matter around it, or nothing.
    pub outside: Option<usize>,
    /// Which of [`Scenery::finishes`].
    pub finish: usize,
}

/// Everything that light can meet.
#[derive(Clone, Debug)]
pub struct Scenery {
    pub matters: Vec<Matter>,
    /// They may lie inside each other or touch, but their surfaces mustn't cross.
    pub things: Vec<Thing>,
    pub finishes: Vec<Finish>,
    /// Whether everything stays in the plane z = 0.
    pub flat: bool,
}

/// How to go through the photons.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// Each from its start to its end.
    AtOnce,
    /// All of them for some events, and then those that still go on, packed together. Better if some
    /// photons live much longer than others (Galgoczi et al. 2026).
    Rounds { events: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightSettings {
    pub seed: u32,
    /// Wavelengths of Cherenkov light \[nm\].
    pub band: [f64; 2],
    /// The share of all photons that were started. Sensors see more of them instead.
    pub share: f64,
    /// Most things that can happen to a photon.
    pub events: u32,
    /// Bins of time for each sensor, when the first one begins, and how wide they are \[ns\].
    pub bins: u32,
    pub begin: f32,
    pub width: f32,
    /// How many photons have their way kept, spread over all of them, and how many corners each can
    /// have.
    pub ways: u32,
    pub corners: u32,
    /// Most photons that one submission follows.
    pub piece: u32,
    /// Keep the end of each photon of the last piece.
    pub ends: bool,
    pub order: Order,
}

impl Default for LightSettings {
    fn default() -> Self {
        Self {
            seed: 1,
            band: [300.0, 700.0],
            share: 1.0,
            events: 1000,
            bins: 0,
            begin: 0.0,
            width: 1.0,
            ways: 0,
            corners: 0,
            piece: 1 << 20,
            ends: false,
            order: Order::AtOnce,
        }
    }
}

/// `Settings` in `light.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuSettings {
    seed: u32,
    first: u32,
    count: u32,
    sources: u32,
    sensors: u32,
    bins: u32,
    begin: f32,
    width: f32,
    band: [f32; 2],
    nearest: f32,
    events: u32,
    every: u32,
    ways: u32,
    room: u32,
    round: u32,
    media: u32,
    finishes: u32,
    tables: u32,
    ends: u32,
    piece: u32,
    _pad: [u32; 3],
}

const _: () = assert!(size_of::<GpuSettings>() == 96);

/// The rows of a `Thing` in `light.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuThing {
    to_shape: [[f32; 4]; 3],
    inside: u32,
    outside: u32,
    finish: u32,
    sensor: u32,
    shape: u32,
    _pad: [u32; 3],
}

const _: () = assert!(size_of::<GpuThing>() == 80);

/// The row of a `Finish` in `light.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuFinish {
    kind: u32,
    shine: f32,
    curve: u32,
    blur: f32,
}

const _: () = assert!(size_of::<GpuFinish>() == 16);

/// The rows of a `Medium` in `light.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuMedium {
    wavelength: [f32; 2],
    times: [f32; 2],
    share: f32,
    index: f32,
    _pad: [f32; 2],
}

const _: () = assert!(size_of::<GpuMedium>() == 32);

/// `Photon` in `light.wgsl`.
const PHOTON_BYTES: u64 = 80;

const NOWHERE: u32 = u32::MAX;
/// Words before the first sensor in the tallies.
const HEAD: usize = 8;

/// What became of photons.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fate {
    /// Swallowed by matter.
    Absorbed,
    /// Swallowed by a surface.
    Stopped,
    /// A sensor saw it.
    Seen,
    /// It met a sensor that didn't see it.
    Missed,
    /// It went where there is nothing more.
    Left,
    /// More happened to it than [`LightSettings::events`].
    Tired,
}

impl Fate {
    pub const ALL: [Self; 6] = [
        Self::Absorbed,
        Self::Stopped,
        Self::Seen,
        Self::Missed,
        Self::Left,
        Self::Tired,
    ];
}

/// How a photon ended.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct End {
    pub fate: Fate,
    /// How often something happened to it.
    pub events: u32,
    pub sensor: Option<u32>,
    /// \[ns\]
    pub time: f32,
    /// \[nm\]
    pub wavelength: f32,
}

/// What all photons together did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tally {
    /// How many had each [`Fate`].
    pub fates: [u32; 6],
    /// How many each sensor saw.
    pub seen: Vec<u32>,
    /// When it saw the first \[ns\], or infinity.
    pub first: Vec<f32>,
    /// How many it saw in each bin of time, sensor by sensor.
    pub bins: Vec<u32>,
}

/// What a device needs for a number of photons at once and the ways of some, on top of
/// [`Rays::hardware_limits`] if it has ray tracing hardware.
pub fn required_limits(settings: &LightSettings, sensors: u32) -> wgpu::Limits {
    let ways = u64::from(settings.ways) * u64::from(settings.corners + 1) * 16;
    let photons = match settings.order {
        Order::AtOnce => 0,
        Order::Rounds { .. } => u64::from(settings.piece) * PHOTON_BYTES,
    };
    let kept = ways + u64::from(settings.piece) * if settings.ends { 16 } else { 0 };
    let bins = 4 * (u64::from(sensors) * u64::from(settings.bins + 2) + HEAD as u64);
    let largest = kept.max(photons).max(bins);
    let defaults = wgpu::Limits::default();
    wgpu::Limits {
        max_storage_buffer_binding_size: largest.max(defaults.max_storage_buffer_binding_size),
        max_buffer_size: largest.max(defaults.max_buffer_size),
        ..defaults
    }
}

struct Pass {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    scene: Option<wgpu::BindGroup>,
}

/// Follows photons through a [`Scenery`].
pub struct Light {
    settings: LightSettings,
    sensors: u32,
    nearest: f32,
    rays: Rays,
    /// One pass for all, or the first round and the two that take turns, each with its measuring.
    passes: Vec<Pass>,
    settings_buffer: wgpu::Buffer,
    sources: wgpu::Buffer,
    scene: wgpu::Buffer,
    /// Where media, finishes and tables begin in it.
    parts: [u32; 3],
    tallies: wgpu::Buffer,
    /// The ways, and then the ends.
    kept: wgpu::Buffer,
    /// The photons, and the size of the next round.
    rounds: Option<[wgpu::Buffer; 2]>,
    source: String,
    started: Vec<Source>,
    /// Which of the matters light can enter.
    clear: Vec<bool>,
    photons: u32,
    next: u32,
}

impl Light {
    /// # Errors
    ///
    /// If the scenery has a thing made of or in something that light can't enter, a sensor sees more
    /// than there is, a setting makes no sense, or the device can't do it.
    pub fn new(
        gpu: &GpuContext,
        way: Way,
        scenery: &Scenery,
        settings: LightSettings,
    ) -> Result<Self, RadiationError> {
        let wrong = |what| Err(RadiationError::Settings(what));
        let (first, last, waves) = WAVELENGTHS;
        if !(settings.band[0] >= first
            && settings.band[1] <= last
            && settings.band[0] < settings.band[1])
        {
            return wrong("the band must be within the tables, 250 to 750 nm");
        }
        if !(settings.share > 0.0 && settings.share <= 1.0)
            || settings.events == 0
            || settings.piece == 0
            || !(settings.width > 0.0 && settings.begin.is_finite())
            || (settings.ways > 0 && settings.corners < 2)
            || matches!(settings.order, Order::Rounds { events: 0 })
        {
            return wrong("a setting of the light is zero or not a number");
        }
        let mut tables = vec![];
        let mut media = vec![];
        for matter in &scenery.matters {
            let mut medium = GpuMedium::zeroed();
            match &matter.optics {
                Some(optics) => {
                    for row in &optics.rows {
                        medium.index = medium.index.max(row.index as f32);
                        tables.extend(
                            [
                                row.index,
                                row.group,
                                row.absorb,
                                row.rayleigh,
                                row.mie,
                                row.forward,
                                row.liu,
                                0.0,
                            ]
                            .map(|v| v as f32),
                        );
                    }
                }
                None => tables.extend(vec![0.0_f32; 8 * waves]),
            }
            if let Some(flash) = matter.flash {
                medium.wavelength = flash.wavelength.map(|v| v as f32);
                medium.times = flash.times.map(|v| v as f32);
                medium.share = flash.share as f32;
            }
            media.push(medium);
        }
        let mut finishes = vec![];
        for finish in &scenery.finishes {
            let (kind, shine, blur) = match finish {
                Finish::Clear => (0, 0.0, 0.0),
                Finish::Matte(shine) => (1, *shine, 0.0),
                Finish::Mirror(shine) => (2, *shine, 0.0),
                Finish::Sensor(sensor) => (3, sensor.shine, sensor.blur),
            };
            if !(0.0..=1.0).contains(&shine) || blur.is_nan() || blur < 0.0 {
                return wrong("a surface throws back more than it gets");
            }
            finishes.push(GpuFinish {
                kind,
                shine,
                curve: (tables.len() / 4) as u32,
                blur,
            });
            if let Finish::Sensor(sensor) = finish {
                for i in 0..waves {
                    let nm = first + (last - first) * i as f64 / (waves - 1) as f64;
                    let sees = sensor.at(nm) / settings.share;
                    if !(0.0..=1.0).contains(&sees) {
                        return wrong("a sensor sees more than the share of light that is started");
                    }
                    tables.push(sees as f32);
                }
                tables.resize(tables.len().next_multiple_of(4), 0.0);
            }
        }
        let mut things = vec![];
        let mut boxes = vec![];
        let mut sensors = 0;
        for thing in &scenery.things {
            let clear = |matter: usize| {
                scenery
                    .matters
                    .get(matter)
                    .is_some_and(|m| m.optics.is_some())
            };
            let Some(finish) = scenery.finishes.get(thing.finish) else {
                return wrong("a thing has a finish that isn't there");
            };
            if *finish == Finish::Clear && !clear(thing.body.matter)
                || thing.outside.is_some_and(|matter| !clear(matter))
            {
                return wrong("light would go into something that isn't clear");
            }
            let sensor = matches!(finish, Finish::Sensor(_));
            things.push(GpuThing {
                to_shape: thing.body.to_shape().map(|row| row.map(|v| v as f32)),
                inside: if clear(thing.body.matter) {
                    thing.body.matter as u32
                } else {
                    NOWHERE
                },
                outside: thing.outside.map_or(NOWHERE, |matter| matter as u32),
                finish: thing.finish as u32,
                sensor: if sensor { sensors } else { NOWHERE },
                shape: thing.body.shape as u32,
                _pad: [0; 3],
            });
            sensors += u32::from(sensor);
            boxes.push(bounds(&thing.body, scenery.flat));
        }
        gpu.require_limits(&required_limits(&settings, sensors))?;
        let rays = Rays::new(gpu, way, &[Form::Boxes(&boxes)], &[Placed::still(0)])?;
        let size = boxes
            .iter()
            .flat_map(|b| b.low.iter().chain(&b.high))
            .fold(0.0_f32, |a, v| a.max(v.abs()));

        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let mut words: Vec<[u32; 4]> = bytemuck::cast_slice(&things).to_vec();
        let mut parts = [0; 3];
        let others: [&[u8]; 3] = [
            bytemuck::cast_slice(&media),
            bytemuck::cast_slice(&finishes),
            bytemuck::cast_slice(&tables),
        ];
        for (part, bytes) in parts.iter_mut().zip(others) {
            *part = words.len() as u32;
            words.extend(
                bytes
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .map(|row| bytemuck::pod_read_unaligned::<[u32; 4]>(row)),
            );
        }
        let scene = gpu.storage_buffer("scene of light", 4 * words.len() as u32);
        gpu.record_write(&mut encoder, &scene, &words);
        gpu.queue.submit(Some(encoder.finish()));

        let settings_buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("light settings"),
            size: size_of::<GpuSettings>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let tallies = HEAD as u32 + sensors * (2 + settings.bins);
        let source = [
            rays.source(1),
            RANDOM.to_owned(),
            format!(
                "const FLAT = {};\nconst WAVES = {waves}u;\nconst FIRST_WAVE = f32({first});\n\
                 const WAVE_STEP = f32({});\n",
                scenery.flat,
                (last - first) / (waves - 1) as f64
            ),
            include_str!("shaders/light.wgsl").to_owned(),
        ]
        .concat();
        let rounds = matches!(settings.order, Order::Rounds { .. }).then(|| {
            let photons = u64::from(settings.piece) * PHOTON_BYTES / 4;
            let sizes = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("size of a round"),
                size: 16,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
                mapped_at_creation: false,
            });
            [gpu.storage_buffer("photons", photons as u32), sizes]
        });
        let ends = if settings.ends { settings.piece } else { 0 };
        let kept = settings.ways * (settings.corners + 1) + ends;
        let mut light = Self {
            sensors,
            nearest: (size * 2e-6).max(1e-6),
            rays,
            passes: vec![],
            settings_buffer,
            sources: gpu.storage_buffer("sources", 16),
            scene,
            parts,
            tallies: gpu.storage_buffer("tallies", tallies),
            kept: gpu.storage_buffer("kept photons", kept.max(1) * 4),
            rounds,
            source,
            started: vec![],
            clear: scenery
                .matters
                .iter()
                .map(|matter| matter.optics.is_some())
                .collect(),
            photons: 0,
            next: 0,
            settings,
        };
        light.prepare(gpu);
        Ok(light)
    }

    /// Make the pipelines, or only new groups if there are some already.
    fn prepare(&mut self, gpu: &GpuContext) {
        let names: &[&str] = match self.settings.order {
            Order::AtOnce => &["at_once"],
            Order::Rounds { .. } => &[
                "first_round",
                "measure_even",
                "even_round",
                "measure_odd",
                "odd_round",
            ],
        };
        let pipelines: Vec<wgpu::ComputePipeline> = if self.passes.is_empty() {
            names
                .iter()
                .map(|name| gpu.compute_pipeline(&self.source, name))
                .collect()
        } else {
            self.passes.drain(..).map(|pass| pass.pipeline).collect()
        };
        for (name, pipeline) in names.iter().zip(pipelines) {
            let measures = name.starts_with("measure");
            let mut buffers = vec![(3, &self.tallies)];
            if !measures {
                buffers.extend([
                    (0, &self.settings_buffer),
                    (2, &self.scene),
                    (4, &self.kept),
                ]);
            }
            // Only the first round starts photons.
            if ["at_once", "first_round"].contains(name) {
                buffers.push((1, &self.sources));
            }
            if let Some([photons, sizes]) = &self.rounds {
                buffers.push(if measures { (6, sizes) } else { (5, photons) });
            }
            let group = gpu.bind_group(&pipeline, &buffers);
            let scene = (!measures).then(|| self.rays.bind_group(gpu, &pipeline, 1));
            self.passes.push(Pass {
                pipeline,
                group,
                scene,
            });
        }
    }

    /// Forget everything, and get ready to follow the photons of some sources.
    ///
    /// # Errors
    ///
    /// If there are more than 2^32 photons, a source is in something that light can't enter, or the
    /// device has no room for the sources.
    pub fn start(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        sources: &[Source],
    ) -> Result<(), RadiationError> {
        let clear = |medium: u32| self.clear.get(medium as usize) == Some(&true);
        if !sources.iter().all(|source| clear(source.medium)) {
            return Err(RadiationError::Settings(
                "light starts in something that it can't enter",
            ));
        }
        let mut photons = 0_u32;
        self.started.clear();
        for source in sources.iter().filter(|source| source.count > 0) {
            self.started.push(Source {
                count: photons,
                ..*source
            });
            photons = photons
                .checked_add(source.count)
                .ok_or(RadiationError::Settings("there are too many photons"))?;
        }
        let bytes = size_of_val(self.started.as_slice()) as u64;
        if bytes > gpu.device.limits().max_storage_buffer_binding_size {
            return Err(RadiationError::Settings(
                "the device has no room for so many sources",
            ));
        }
        if bytes > self.sources.size() {
            let room = (bytes / 4).next_power_of_two() as u32;
            self.sources = gpu.storage_buffer("sources", room);
            self.prepare(gpu);
        }
        gpu.record_write(encoder, &self.sources, &self.started);
        self.photons = photons;
        self.next = 0;
        encoder.clear_buffer(&self.tallies, 0, None);
        encoder.clear_buffer(&self.kept, 0, None);
        let never = vec![[0_u32, f32::INFINITY.to_bits()]; self.sensors as usize];
        gpu.record_write_at(encoder, &self.tallies, HEAD / 2, &never);
        Ok(())
    }

    /// Record work for up to `most` photons, and say for how many. None are left if that is 0.
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        most: u32,
    ) -> u32 {
        let count = most.min(self.settings.piece).min(self.photons - self.next);
        if count == 0 {
            return 0;
        }
        let settings = self.settings;
        let round = match settings.order {
            Order::AtOnce => 0,
            Order::Rounds { events } => events,
        };
        // Every so many photons one has its way kept, so that all of them have a chance.
        let every = if settings.ways == 0 {
            0
        } else {
            self.photons.div_ceil(settings.ways)
        };
        gpu.record_write(
            encoder,
            &self.settings_buffer,
            &[GpuSettings {
                seed: settings.seed,
                first: self.next,
                count,
                sources: self.started.len() as u32,
                sensors: self.sensors,
                bins: settings.bins,
                begin: settings.begin,
                width: settings.width,
                band: settings.band.map(|v| v as f32),
                nearest: self.nearest,
                events: settings.events,
                every,
                ways: settings.ways,
                room: settings.corners,
                round,
                media: self.parts[0],
                finishes: self.parts[1],
                tables: self.parts[2],
                ends: self.first_end(),
                piece: if settings.ends { settings.piece } else { 0 },
                _pad: [0; 3],
            }],
        );
        encoder.clear_buffer(&self.tallies, 4 * Fate::ALL.len() as u64, Some(8));
        let groups = count.div_ceil(64);
        let across = groups.min(32_768);
        let mut run = |pass: &Pass, sizes: Option<&wgpu::Buffer>, plain: [u32; 2]| {
            let mut compute = encoder.begin_compute_pass(&Default::default());
            compute.set_pipeline(&pass.pipeline);
            compute.set_bind_group(0, &pass.group, &[]);
            if let Some(scene) = &pass.scene {
                compute.set_bind_group(1, scene, &[]);
            }
            match sizes {
                Some(sizes) => compute.dispatch_workgroups_indirect(sizes, 0),
                None => compute.dispatch_workgroups(plain[0], plain[1], 1),
            }
        };
        run(&self.passes[0], None, [across, groups.div_ceil(across)]);
        if let Some([_, sizes]) = &self.rounds {
            for i in 1..settings.events.div_ceil(round) as usize {
                let pair = 1 + 2 * ((i - 1) % 2);
                run(&self.passes[pair], None, [1, 1]);
                run(&self.passes[pair + 1], Some(sizes), [0, 0]);
            }
        }
        self.next += count;
        count
    }

    /// Follow all photons of some sources, and wait for it.
    ///
    /// # Errors
    ///
    /// The same as for [`Self::start`], and if the device is lost.
    pub fn follow(
        &mut self,
        gpu: &GpuContext,
        sources: &[Source],
    ) -> Result<Tally, RadiationError> {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        self.start(gpu, &mut encoder, sources)?;
        loop {
            let count = self.encode(gpu, &mut encoder, u32::MAX);
            gpu.queue.submit(Some(encoder.finish()));
            gpu.wait_idle()?;
            if count == 0 {
                return self.read(gpu);
            }
            encoder = gpu.device.create_command_encoder(&Default::default());
        }
    }

    /// How many photons there are, and how many of them were recorded.
    pub fn progress(&self) -> [u32; 2] {
        [self.photons, self.next]
    }

    pub fn sensors(&self) -> u32 {
        self.sensors
    }

    pub fn settings(&self) -> &LightSettings {
        &self.settings
    }

    /// Wait for the tallies.
    ///
    /// # Errors
    ///
    /// If the device is lost.
    pub fn read(&self, gpu: &GpuContext) -> Result<Tally, RadiationError> {
        let words: Vec<u32> = read_buffer(gpu, &self.tallies, (self.tallies.size() / 4) as usize)?;
        Ok(self.tally(&words))
    }

    /// Make sense of the contents of [`Self::tallies`].
    pub fn tally(&self, words: &[u32]) -> Tally {
        let sensors = self.sensors as usize;
        let own = &words[HEAD..HEAD + 2 * sensors];
        Tally {
            fates: std::array::from_fn(|i| words[i]),
            seen: own.iter().step_by(2).copied().collect(),
            first: own
                .iter()
                .skip(1)
                .step_by(2)
                .map(|bits| f32::from_bits(*bits))
                .collect(),
            bins: words[HEAD + 2 * sensors..].to_vec(),
        }
    }

    /// Wait for the ends of the photons of the last piece.
    ///
    /// # Errors
    ///
    /// If they aren't kept, or the device is lost.
    pub fn ends(&self, gpu: &GpuContext) -> Result<Vec<End>, RadiationError> {
        if !self.settings.ends {
            return Err(RadiationError::Settings("the ends of photons aren't kept"));
        }
        let count = match self.next % self.settings.piece {
            0 => self.settings.piece.min(self.next),
            rest => rest,
        };
        let first = self.first_end() as usize;
        let rows: Vec<[u32; 4]> = read_buffer(gpu, &self.kept, first + count as usize)?;
        Ok(rows[first..]
            .iter()
            .map(|&[what, sensor, time, wavelength]| End {
                fate: Fate::ALL[(what & 0xff).min(5) as usize],
                events: what >> 8,
                sensor: (sensor != NOWHERE).then_some(sensor),
                time: f32::from_bits(time),
                wavelength: f32::from_bits(wavelength),
            })
            .collect())
    }

    fn first_end(&self) -> u32 {
        self.settings.ways * (self.settings.corners + 1)
    }

    /// For each fate how many photons had it, in the first six of eight words. Then two for each sensor: how many
    /// photons it saw, and the bits of the time of the first. Then the bins of each sensor.
    pub fn tallies(&self) -> &wgpu::Buffer {
        &self.tallies
    }

    /// The kept ways, each with [`LightSettings::corners`] + 1 rows of four floats: the number of
    /// corners, the wavelength, the number of the fate and the sensor or -1, and then the corners with
    /// their times.
    pub fn ways(&self) -> &wgpu::Buffer {
        &self.kept
    }
}

/// The box around a body.
fn bounds(body: &Body, flat: bool) -> Bounds {
    let (axes, size, at) = (body.axes(), body.size(), body.center());
    let reach: Vec3 = std::array::from_fn(|i| match body.shape {
        Shape::Ball => (0..3)
            .map(|a| (axes[a][i] * size[a]) * (axes[a][i] * size[a]))
            .sum::<f64>()
            .sqrt(),
        Shape::Block => (0..3).map(|a| (axes[a][i] * size[a]).abs()).sum(),
        Shape::Tube => {
            let round: f64 = (0..2)
                .map(|a| (axes[a][i] * size[a]) * (axes[a][i] * size[a]))
                .sum::<f64>()
                .sqrt();
            round + (axes[2][i] * size[2]).abs()
        }
    });
    let mut low = small(std::array::from_fn(|i| at[i] - reach[i]));
    let mut high = small(std::array::from_fn(|i| at[i] + reach[i]));
    if flat {
        (low[2], high[2]) = (-1.0, 1.0);
    }
    Bounds { low, high }
}
