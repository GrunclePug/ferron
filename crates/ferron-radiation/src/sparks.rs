//! Where fast particles make light, and how much.

use crate::charged::Motion;
use crate::dice::{Dice, Vec3, length, unit};
use crate::matter::ALPHA;
use crate::{Kind, Matter, Particle, Shower, Space, Step, Watcher};

/// `Source` in `light.wgsl`: where light starts.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "gpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct Source {
    start: [f32; 3],
    time: f32,
    reach: [f32; 3],
    lasting: f32,
    beta: [f32; 2],
    /// How many photons it has. While they are followed, the number of the first one.
    pub(crate) count: u32,
    pub(crate) medium: u32,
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

pub(crate) fn small(v: Vec3) -> [f32; 3] {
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
            reach: [0.0; 3],
            lasting: 0.0,
            beta: [0.0; 2],
            wavelength: 0.0,
            spread: 0.0,
            _pad: 0,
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
pub(crate) struct Shine {
    /// One over the square of the refractive index at even steps in one over the wavelength, the least
    /// first, and before each the sum of all that come before it.
    slowness: Vec<[f64; 2]>,
    /// Photons on a metre for a charge of 1, if the sine of the angle were 1 at one of the steps.
    each: f64,
}

impl Shine {
    pub(crate) fn new(matter: &Matter, band: [f64; 2]) -> Self {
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
    pub(crate) fn photons(&self, charge: f64, beta2: f64) -> f64 {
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
    (speed > 1.0).then_some(1.0 / speed)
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
    /// that see at most a fifth of them, four fifths needn't be followed. Tell `LightSettings` the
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
