//! PET: a ring of crystals that sees pairs of photons from a tracer, and the picture that comes of them.

use std::fmt::Write as _;
use std::sync::Arc;

use anyhow::Result;
use egui::{Painter, Pos2, Rect, Vec2};
use ferron_core::glam::{Mat4, Vec3 as Place};
use ferron_gpu::{GpuContext, Later, wgpu};
use ferron_radiation::{
    PARTS, Pair, Pet, PetPicture, PetPictureSettings, PetSettings, PetTally, Ring, Tracer, Uptake,
    Vec3,
};
use ferron_view::camera::{Camera, Picture};
use ferron_view::films::{Film, FilmRenderer, Tone};
use ferron_view::flights::{
    Disc, FlightRenderer, FlightStyle, LIGHT, Part, SensorColours, Sensors, Track,
};
use ferron_view::scans::{Cut, Panel, ScanBuffers, ScanRenderer, ScanStyle};
use ferron_view::tracers::{TracerRenderer, TracerStyle};

use super::coming::Coming;
use super::phantoms::{Made, Phantom};
use super::plot::title;
use super::{Choices, Facts, Show, many, slowed, small, stored};
use crate::studio::simulation::{Canvas, Target};
use crate::studio::view::View;
use crate::studio::widgets::{checkbox, chip, exact_slider, section_label, short};

/// What a scan is of, and how its list of pairs becomes a picture.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Wish {
    pub phantom: Phantom,
    pub tracer: Tracer,
    /// Where the most is \[kBq/ml\].
    pub amount: f64,
    /// Seconds of the scan in a second.
    pub quick: f64,
    /// Whether the picture uses the times of the photons.
    pub times: bool,
    /// Whether it expects photons that were turned on their way.
    pub correct: bool,
    /// What it takes for granted that the crystals can't tell apart \[mm\].
    pub fine: f64,
    /// Whether some pairs are drawn.
    pub pairs: bool,
}

/// Pairs in a whole scan.
const ROOM: u32 = 1 << 23;

/// Decays in one frame, at most.
const TOGETHER: f64 = 3e6;

/// Steps of a picture while pairs still come in, and when all are there. Flat ones are quick to make, and
/// have thinner things in them, which need more.
const STEPS: [u32; 2] = [16, 40];
const FLAT_STEPS: [u32; 2] = [48, 160];

/// Pairs to draw, how long after each other they start, and how long they stay \[ns\].
const DRAWN: usize = 96;
const GAP: f32 = 0.16;
const STAY: f32 = 0.8;

/// How far apart the numbers are that make the skin \[m\], and what they are at the skin.
const SKIN: f64 = 3e-3;
const SKIN_LEVEL: f32 = 0.05;

/// The scan starts again if one of these changes.
type Key = (Phantom, &'static str, [u64; 2], u32);
/// The picture starts again if one of these changes.
type How = (u32, bool, bool, u64);

/// What is really there.
struct Known {
    /// The kind of each cell that is well within one.
    kinds: Vec<Option<u8>>,
    /// The share of the most in each cell.
    shares: Vec<f32>,
    /// Numbers that are above [`SKIN_LEVEL`] within the outside.
    skin: Vec<f32>,
    skin_cells: [u32; 3],
}

/// Buffers with [`Known`].
struct Real {
    known: Known,
    shares: wgpu::Buffer,
    skin: wgpu::Buffer,
}

/// The picture that pairs make, step by step.
struct Work {
    how: How,
    picture: PetPicture,
    settings: PetPictureSettings,
    /// Whether it doesn't know yet how well cells are seen.
    preparing: bool,
    /// The last one that was finished, and how many decays it is made of.
    shown: wgpu::Buffer,
    decays: Option<u64>,
    /// Whether it is the best one that this scan can make.
    last: bool,
    finished: bool,
    later: Later<f32>,
    known: Coming<How, Known>,
    real: Option<Real>,
    /// Of each kind: how much a cell has, and how much that is different between cells \[kBq/ml\].
    found: Vec<Option<[f64; 2]>>,
}

struct Stage {
    key: Key,
    made: Arc<Made>,
    ring: Ring,
    uptake: Uptake,
    pet: Pet,
    /// Decays with a positron in a second.
    rate: f64,
    /// What a cell with 1 has \[kBq/ml\] is up to the picture, and it needs this \[Bq\].
    activity: f64,
    later: Later<u32>,
    tally: PetTally,
    over: bool,
    pairs: Coming<Key, Vec<Pair>>,
    drawn: Vec<Pair>,
    work: Work,
    scans: ScanRenderer,
    tracers: TracerRenderer,
    flights: FlightRenderer,
    films: FilmRenderer,
    light: FilmRenderer,
    /// Crystals that face the eye, and which modules these are in.
    discs: Option<(Vec<bool>, wgpu::Buffer, u32)>,
}

/// A ring of crystals around something with a tracer in it.
pub struct Scan {
    flat: bool,
    stage: Option<Stage>,
    /// Seconds that weren't scanned yet.
    due: f64,
    /// Of the pairs that are drawn \[ns\].
    clock: f64,
}

impl Scan {
    pub fn new(flat: bool) -> Self {
        Self {
            flat,
            stage: None,
            due: 0.0,
            clock: 0.0,
        }
    }

    fn ring(&self) -> Ring {
        let ring = Ring::for_people();
        if self.flat { ring.flat() } else { ring }
    }

    fn picture_settings(&self, now: &Choices) -> PetPictureSettings {
        let [x, y, z] = now.pet.phantom.size();
        let high = if self.flat { y } else { z };
        let cell = high / f64::from(now.cells);
        let count = |long: f64| libm::ceil(long / cell - 1e-6) as u32;
        let cells = [count(x), count(y), if self.flat { 1 } else { count(z) }];
        let many: u32 = cells.iter().product();
        PetPictureSettings {
            cells,
            cell,
            times: now.pet.times,
            correct: now.pet.correct,
            fine: now.pet.fine * 1e-3,
            decays: (many * 48).clamp(1 << 22, 1 << 26),
        }
    }

    fn work(&self, gpu: &GpuContext, now: &Choices, made: &Made, how: How) -> Result<Work> {
        let settings = self.picture_settings(now);
        let picture = PetPicture::new(gpu, &self.ring(), &made.space, settings, now.seed)?;
        let many = settings.cells.iter().product();
        Ok(Work {
            how,
            picture,
            settings,
            preparing: true,
            shown: gpu.storage_buffer("shown pet picture", many),
            decays: None,
            last: false,
            finished: false,
            later: Later::new(),
            known: Coming::new(),
            real: None,
            found: vec![None; made.kinds.len()],
        })
    }

    fn make(&self, target: &Target<'_>, now: &Choices, key: Key, how: How) -> Result<Stage> {
        let gpu = target.gpu;
        let made = now.pet.phantom.make(self.flat)?;
        let amounts = made.own.iter().map(|kind| made.kinds[*kind].1);
        let uptake = Uptake {
            tracer: now.pet.tracer,
            amounts: amounts.map(|share| 1e3 * now.pet.amount * share).collect(),
        };
        let ring = self.ring();
        let settings = PetSettings {
            room: ROOM,
            seed: now.seed,
        };
        let pet = Pet::new(gpu, &ring, &made.space, &uptake, settings)?;
        let activity = uptake.activity(&made.space, ring.size[1]);
        Ok(Stage {
            key,
            work: self.work(gpu, now, &made, how)?,
            made: Arc::new(made),
            ring,
            pet,
            rate: activity * uptake.tracer.positrons,
            uptake,
            activity,
            later: Later::new(),
            tally: PetTally::default(),
            over: false,
            pairs: Coming::new(),
            drawn: vec![],
            scans: ScanRenderer::new(gpu, LIGHT),
            tracers: TracerRenderer::new(gpu, LIGHT),
            flights: FlightRenderer::new(gpu, target.format),
            films: FilmRenderer::new(gpu, target.format),
            light: FilmRenderer::new(gpu, LIGHT),
            discs: None,
        })
    }

    /// Where the two small pictures are, for slices that are so many cells wide and high.
    fn places(canvas: &Canvas, size: [u32; 2]) -> [Rect; 2] {
        let high = 0.30 * canvas.height as f32;
        let wide = high * size[0] as f32 / size[1] as f32;
        [0.0, 1.0].map(|above| {
            let at = Pos2::new(22.0, 78.0 + above * (high + 22.0));
            Rect::from_min_size(at, Vec2::new(wide, high))
        })
    }
}

/// A slice of cells across an axis: its first cell, how far it is to the next one and to the next row,
/// and how many there are. Up is up, and the front is up if it is seen from above. Numbers wrap around.
fn slice([nx, ny, nz]: [u32; 3], axis: usize, at: f64) -> (u32, [u32; 2], [u32; 2]) {
    let layer = nx * ny;
    let place = |n: u32| ((at * f64::from(n)) as u32).min(n - 1);
    let back = layer.wrapping_neg();
    match axis {
        0 => (layer * (nz - 1) + place(nx), [nx, back], [ny, nz]),
        1 => (layer * (nz - 1) + place(ny) * nx, [1, back], [nx, nz]),
        _ => (
            layer * place(nz) + nx * (ny - 1),
            [1, nx.wrapping_neg()],
            [nx, ny],
        ),
    }
}

/// Go through cells around the middle on all threads.
fn cells<T: Send>([nx, ny, nz]: [u32; 3], cell: f64, one: impl Fn(Vec3) -> T + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get() as u32);
    let rows = ny * nz;
    let part = rows.div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        let one = &one;
        let workers: Vec<_> = (0..rows.div_ceil(part))
            .map(|i| {
                scope.spawn(move || {
                    let own = (i * part)..((i + 1) * part).min(rows);
                    own.flat_map(|row| (0..nx).map(move |x| [x, row % ny, row / ny]))
                        .map(|at| {
                            let half = [nx, ny, nz].map(|n| 0.5 * f64::from(n - 1));
                            one(std::array::from_fn(|k| (f64::from(at[k]) - half[k]) * cell))
                        })
                        .collect::<Vec<T>>()
                })
            })
            .collect();
        let mut all = vec![];
        for worker in workers {
            match worker.join() {
                Ok(own) => all.extend(own),
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
        all
    })
}

fn known(made: &Made, settings: &PetPictureSettings) -> Known {
    let kinds = cells(settings.cells, settings.cell, |place| {
        made.kind(place).and_then(|kind| u8::try_from(kind).ok())
    });
    let shares = cells(settings.cells, settings.cell, |place| {
        let body = made.space.body_at(place);
        body.map_or(0.0, |body| made.kinds[made.own[body]].1 as f32)
    });
    // One more on each side, where nothing is.
    let skin_cells = std::array::from_fn(|i| {
        let long = f64::from(settings.cells[i]) * settings.cell;
        if made.space.flat && i == 2 {
            1
        } else {
            libm::ceil(long / SKIN) as u32 + 2
        }
    });
    let skin = cells(skin_cells, SKIN, |place| {
        (SKIN_LEVEL + made.within(place) as f32).max(0.0)
    });
    Known {
        kinds,
        shares,
        skin,
        skin_cells,
    }
}

/// Pairs of which both photons are seen.
fn some_pairs(ring: &Ring, made: &Made, uptake: &Uptake, seed: u32) -> Result<Vec<Pair>> {
    let mut pairs = vec![];
    let batch = if made.space.flat { 512 } else { 8192 };
    for i in 0..64 {
        let own = ring.pairs(&made.space, uptake, i * batch, batch, u64::from(seed))?;
        pairs.extend(own.into_iter().filter(|pair| pair.guess(ring).is_some()));
        if pairs.len() >= DRAWN {
            break;
        }
    }
    pairs.truncate(DRAWN);
    Ok(pairs)
}

impl Work {
    /// Record what the picture needs next.
    fn go_on(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, scan: Scanned<'_>) {
        if self.preparing {
            self.preparing = self.picture.prepare(gpu, encoder);
            if !self.preparing {
                self.picture.restart(gpu, encoder);
            }
            return;
        }
        if self.finished || scan.pet.decays() == 0 {
            return;
        }
        if self.picture.steps() == 0 {
            self.last = scan.over;
        }
        let part = self.picture.steps() % PARTS;
        self.picture
            .step(gpu, encoder, scan.pet, part, scan.ring.time);
        let steps = if scan.ring.modules[1] == 1 {
            FLAT_STEPS
        } else {
            STEPS
        };
        if self.picture.steps() < steps[usize::from(self.last)] {
            return;
        }
        let picture = self.picture.picture();
        encoder.copy_buffer_to_buffer(picture, 0, &self.shown, 0, picture.size());
        self.decays = Some(scan.pet.decays());
        let many = self.settings.cells.iter().map(|v| *v as usize).product();
        self.later.encode(gpu, encoder, &self.shown, 0, many);
        self.finished = self.last;
        if !self.finished {
            self.picture.restart(gpu, encoder);
        }
    }

    /// How much of the tracer the cells of each kind have.
    fn compare(&mut self, values: &[f32], unit: f64) {
        let Some(real) = &self.real else {
            return;
        };
        let mut sums = vec![[0.0; 3]; self.found.len()];
        for (kind, value) in real.known.kinds.iter().zip(values) {
            if let Some(kind) = kind {
                let value = f64::from(*value) * unit;
                let sum = &mut sums[usize::from(*kind)];
                for (sum, more) in sum.iter_mut().zip([1.0, value, value * value]) {
                    *sum += more;
                }
            }
        }
        for (found, [count, sum, square]) in self.found.iter_mut().zip(sums) {
            *found = (count >= 8.0).then(|| {
                let mean = sum / count;
                [mean, (square / count - mean * mean).max(0.0).sqrt()]
            });
        }
    }
}

/// What a picture is made from.
#[derive(Clone, Copy)]
struct Scanned<'a> {
    pet: &'a Pet,
    ring: &'a Ring,
    over: bool,
}

impl Stage {
    /// What other threads and the graphics card found since the last time.
    fn hear(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        now: &Choices,
        patient: bool,
    ) -> Result<()> {
        if self.work.real.is_none() {
            let (made, settings) = (self.made.clone(), self.work.settings);
            let find = move || Ok(known(&made, &settings));
            if let Some(known) = self.work.known.take(self.work.how, patient, find)? {
                let buffer = |encoder: &mut wgpu::CommandEncoder, name, values: &[f32]| {
                    let buffer = gpu.storage_buffer(name, values.len() as u32);
                    gpu.record_write(encoder, &buffer, values);
                    buffer
                };
                self.work.real = Some(Real {
                    shares: buffer(encoder, "real shares", &known.shares),
                    skin: buffer(encoder, "skin", &known.skin),
                    known,
                });
            }
        }
        if self.drawn.is_empty() && now.pet.pairs {
            let (ring, made) = (self.ring.clone(), self.made.clone());
            let (uptake, seed) = (self.uptake.clone(), now.seed);
            let find = move || some_pairs(&ring, &made, &uptake, seed);
            if let Some(pairs) = self.pairs.take(self.key, patient, find)? {
                self.drawn = pairs;
            }
        }
        if let Some(words) = self.later.take(gpu, patient)? {
            self.tally = PetTally::read(&words);
            self.over = self.tally.pairs >= self.pet.settings().room;
        }
        if let Some(values) = self.work.later.take(gpu, patient)? {
            let unit = self.unit();
            self.work.compare(&values, unit);
        }
        Ok(())
    }

    /// The scan goes on for `due` seconds, and so does the picture.
    fn scan(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, due: f64, clock: f64) {
        let more = (due * self.rate).min(TOGETHER) as u32;
        if more > 0 && !self.over {
            self.pet.encode(gpu, encoder, more, clock as f32);
            self.later.encode(gpu, encoder, self.pet.tally(), 0, 4);
        }
        let before = self.work.decays;
        let scan = Scanned {
            pet: &self.pet,
            ring: &self.ring,
            over: self.over,
        };
        // Flat pictures have few cells.
        for _ in 0..if self.made.space.flat { 4 } else { 1 } {
            self.work.go_on(gpu, encoder, scan);
        }
        if self.work.decays != before || self.work.finished {
            let cells = self.work.settings.cells;
            self.tracers.load(gpu, encoder, &self.work.shown, cells);
        }
    }

    /// What a cell with 1 in the picture has \[kBq/ml\].
    fn unit(&self) -> f64 {
        let thick = self.made.space.flat.then_some(self.ring.size[1]);
        1e-3 * self.work.picture.unit(self.activity, thick)
    }

    /// The crystals that look at the eye. Others would only be in the way.
    fn facing(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, eye: Option<Vec3>) {
        let [around, _] = self.ring.circles();
        let modules: Vec<bool> = (0..self.ring.modules[0])
            .map(|module| {
                let [(place, normal), (other, _)] = [0, 1].map(|end| {
                    self.ring
                        .place((module + end) * self.ring.crystals[0] - end)
                });
                let middle: Vec3 = std::array::from_fn(|i| 0.5 * (place[i] + other[i]));
                eye.is_none_or(|eye| {
                    (0..3)
                        .map(|i| normal[i] * (eye[i] - middle[i]))
                        .sum::<f64>()
                        > 0.0
                })
            })
            .collect();
        if self.discs.as_ref().is_some_and(|discs| discs.0 == modules) {
            return;
        }
        let radius = 0.5 * self.ring.size[0] as f32;
        let discs: Vec<Disc> = (0..self.ring.count())
            .filter(|crystal| modules[(crystal % around / self.ring.crystals[0]) as usize])
            .map(|number| {
                let (place, normal) = self.ring.place(number);
                Disc {
                    place: small(place),
                    radius: if eye.is_some() { radius } else { 1.6 * radius },
                    normal: if eye.is_some() {
                        small(normal)
                    } else {
                        [0.0; 3]
                    },
                    number,
                }
            })
            .collect();
        let count = discs.len() as u32;
        self.discs = Some((modules, stored(gpu, encoder, &discs), count));
    }
}

/// A line from one place to another that gets brighter.
fn line(from: Place, to: Place, width: f32, colours: [Place; 2]) -> Track {
    Track {
        from_colour: colours[0].to_array(),
        ..Track::still(from.to_array(), to.to_array(), width, colours[1].to_array())
    }
}

/// The pairs as they are after some time \[ns\]: photons with a tail, and the line between two crystals
/// that all of it comes down to.
fn flying(pairs: &[Pair], ring: &Ring, clock: f64) -> Vec<Track> {
    const TAIL: f32 = 0.45;
    const STRAIGHT: Place = Place::new(0.30, 0.85, 1.5);
    const TURNED: Place = Place::new(1.5, 0.28, 0.10);
    let mut tracks = vec![];
    let vector = |v: Vec3| Place::from(small(v));
    let length = (GAP * pairs.len() as f32).max(1e-6);
    let clock = libm::fmod(clock, f64::from(length)) as f32;
    for (i, pair) in pairs.iter().enumerate() {
        let start = GAP * i as f32;
        // The last ones go on while the first ones start again.
        let time = if clock >= start {
            clock - start
        } else {
            clock + length - start
        };
        let last = pair.ways.iter().filter_map(|way| way.last());
        let end = last.map(|(_, time)| *time as f32).fold(0.0, f32::max);
        if time > end + STAY {
            continue;
        }
        let colour = if pair.turned.contains(&true) {
            TURNED
        } else {
            STRAIGHT
        };
        // The positron, a few times as wide as it is.
        let flash = libm::expf(-time / 0.25);
        let decay = vector(pair.decay);
        tracks.push(line(
            decay,
            vector(pair.end),
            7.0,
            [Place::splat(2.0 * flash); 2],
        ));
        for way in &pair.ways {
            for corners in way.windows(2) {
                let [(a, from), (b, to)] = [corners[0], corners[1]];
                let [from, to] = [from as f32, to as f32];
                let (first, second) = (from.max(time - TAIL), to.min(time));
                if second <= first {
                    continue;
                }
                let at = |t: f32| vector(a).lerp(vector(b), (t - from) / (to - from).max(1e-9));
                let bright = [first, second].map(|t| {
                    let part = 1.0 - (time - t) / TAIL;
                    colour * part * part
                });
                tracks.push(line(at(first), at(second), 2.2, bright));
            }
            if let Some((place, stop)) = way.last() {
                let after = time - *stop as f32;
                if after >= 0.0 {
                    let place = vector(*place);
                    let flash = colour * 2.2 * libm::expf(-after / 0.2);
                    tracks.push(line(place, place + Place::splat(1e-5), 4.0, [flash; 2]));
                }
            }
        }
        if time > end
            && let Some([a, guess, b]) = pair.guess(ring)
        {
            let left = 1.0 - (time - end) / STAY;
            let [a, guess, b] = [a, guess, b].map(vector);
            tracks.push(line(a, b, 1.0, [colour * 0.35 * left; 2]));
            // Where the times say it was.
            let blur = (b - a).normalize() * 0.5 * 0.0322;
            tracks.push(line(
                guess - blur,
                guess + blur,
                3.0,
                [colour * 0.8 * left; 2],
            ));
        }
    }
    tracks
}

/// Circles at both ends of the ring.
fn ends(ring: &Ring) -> Vec<Track> {
    let mut lines = vec![];
    let colour = [0.03, 0.045, 0.075];
    let on = |i: u32, radius: f64, z: f64| {
        let angle = f64::from(i) * std::f64::consts::TAU / 152.0;
        let (sin, cos) = libm::sincos(angle);
        small([radius * cos, radius * sin, z])
    };
    for radius in [ring.radius, ring.radius + ring.size[2]] {
        for z in [-ring.half_length(), ring.half_length()] {
            for i in 0..152 {
                let [a, b] = [i, i + 1].map(|i| on(i, radius, z));
                lines.push(Track::still(a, b, 1.0, colour));
            }
        }
    }
    lines
}

/// The outside of a flat thing.
fn outline(made: &Made) -> Vec<Track> {
    let edge = |i: u32| {
        let (sin, cos) = libm::sincos(f64::from(i) * std::f64::consts::TAU / 180.0);
        let (mut low, mut high) = (0.0, 0.2);
        for _ in 0..24 {
            let middle = 0.5 * (low + high);
            if made.within([middle * cos, middle * sin, 0.0]) > 0.0 {
                low = middle;
            } else {
                high = middle;
            }
        }
        small([low * cos, low * sin, 0.0])
    };
    (0..180)
        .map(|i| Track::still(edge(i), edge(i + 1), 1.2, [0.16, 0.11, 0.09]))
        .collect()
}

impl Show for Scan {
    fn restart(&mut self) {
        self.due = 0.0;
        self.clock = 0.0;
        if let Some(stage) = &mut self.stage {
            // Another scan begins with the next picture.
            stage.key.3 = stage.key.3.wrapping_add(1);
        }
    }

    fn step(&mut self, now: &mut Choices, dt: f64) {
        self.due += dt * now.pet.quick;
        self.clock += dt * now.speed;
    }

    fn paint(&self, now: &Choices, painter: &Painter, canvas: &Canvas, _view: &View) {
        let Some(stage) = &self.stage else {
            return;
        };
        let axis = if self.flat { 2 } else { now.cut.unwrap_or(2) };
        let (.., size) = slice(stage.work.settings.cells, axis, 0.5);
        let [found, real] = Self::places(canvas, size);
        title(painter, found, "A slice, as the scan found it");
        title(painter, real, "What is really there");
    }

    fn controls(&mut self, now: &mut Choices, ui: &mut egui::Ui) {
        section_label(ui, "THING");
        ui.horizontal_wrapped(|ui| {
            for (phantom, label) in Phantom::ALL {
                if chip(ui, label, now.pet.phantom == phantom) {
                    now.pet.phantom = phantom;
                }
            }
        });
        section_label(ui, "TRACER");
        ui.horizontal_wrapped(|ui| {
            for (tracer, label) in [
                (Tracer::FLUORINE, "F-18"),
                (Tracer::CARBON, "C-11"),
                (Tracer::OXYGEN, "O-15"),
                (Tracer::GALLIUM, "Ga-68"),
            ] {
                if chip(ui, label, now.pet.tracer == tracer) {
                    now.pet.tracer = tracer;
                }
            }
        });
        let amount = |v: f64| format!("{} kBq/ml", short(v));
        exact_slider(
            ui,
            "The Most",
            &mut now.pet.amount,
            1.0..=200.0,
            true,
            amount,
        );
        section_label(ui, "SCAN");
        let quick = |v: f64| format!("{} times", short(v));
        exact_slider(
            ui,
            "Runs Faster",
            &mut now.pet.quick,
            0.1..=100.0,
            true,
            quick,
        );
        checkbox(ui, &mut now.pet.pairs, "Draw Some Pairs");
        if now.pet.pairs {
            let speed = |v: f64| format!("{} ns/s", short(v));
            exact_slider(ui, "Their Speed", &mut now.speed, 0.05..=10.0, true, speed);
        }
        section_label(ui, "PICTURE");
        checkbox(ui, &mut now.pet.times, "Use the Times of Photons");
        checkbox(ui, &mut now.pet.correct, "Expect Turned Photons");
        let fine = |v: f64| format!("{v:.1} mm");
        exact_slider(
            ui,
            "Not Finer Than",
            &mut now.pet.fine,
            0.0..=10.0,
            false,
            fine,
        );
        if self.flat {
            return;
        }
        ui.horizontal_wrapped(|ui| {
            let cuts = [
                (None, "Whole"),
                (Some(1), "Front"),
                (Some(0), "Side"),
                (Some(2), "Top"),
            ];
            for (cut, label) in cuts {
                if chip(ui, label, now.cut == cut) {
                    now.cut = cut;
                }
            }
        });
        let part = |v: f64| format!("{:.0}%", v * 100.0);
        exact_slider(ui, "Slice", &mut now.cut_at, 0.0..=1.0, false, part);
    }

    fn facts(&self, now: &Choices) -> Facts {
        let Some(stage) = &self.stage else {
            return vec![];
        };
        let tally = &stage.tally;
        let seconds = stage.pet.decays() as f64 / stage.rate;
        let share = f64::from(tally.turned) / f64::from(tally.pairs.max(1));
        let mut facts = vec![
            ("In All", format!("{:.1} MBq", stage.activity * 1e-6)),
            ("Scanned For", format!("{seconds:.1} s")),
            ("Decays", many(stage.pet.decays() as f64)),
            ("Pairs of Photons", many(f64::from(tally.pairs))),
            ("Turned on Their Way", format!("{:.0}%", 100.0 * share)),
        ];
        for ((name, share), found) in stage.made.kinds.iter().zip(&stage.work.found) {
            if let Some([mean, _]) = found
                && *name != "Air"
            {
                let real = share * now.pet.amount;
                facts.push((name, format!("{mean:.1}, really {real:.1} kBq/ml")));
            }
        }
        let cell = stage.work.settings.cell * 1e3;
        facts.push(("A Cell Is Wide", format!("{cell:.1} mm")));
        facts
    }

    fn note(&self, now: &Choices) -> String {
        let crystals = many(f64::from(self.ring().count()));
        let thing = match now.pet.phantom {
            Phantom::Head => "The head is made of balls and tubes: it is nobody's.",
            Phantom::Rods => "Each rod is as far from the next as it is thick.",
        };
        format!(
            "Real: each decay, how far its positron gets, photons that are turned or swallowed on \
             their way, {crystals} crystals, and a picture that knows nothing but the list of pairs \
             and what is in the way. For the eye: colours, skin like glass, and a few of the pairs, \
             {}. {thing}",
            slowed(now.speed)
        )
    }

    fn draw(
        &mut self,
        now: &Choices,
        target: Target<'_>,
        canvas: &Canvas,
        view: &View,
        moving: bool,
    ) -> Result<()> {
        let pet = &now.pet;
        let amount = [pet.amount, f64::from(now.seed)].map(f64::to_bits);
        let how = (now.cells, pet.times, pet.correct, pet.fine.to_bits());
        let key = (pet.phantom, pet.tracer.name, amount, 0);
        if self.stage.as_ref().is_none_or(|stage| stage.key != key) {
            self.stage = Some(self.make(&target, now, key, how)?);
            self.due = 0.0;
        } else if let Some(stage) = &self.stage
            && stage.work.how != how
        {
            // The list of pairs is still the same.
            let work = self.work(target.gpu, now, &stage.made, how)?;
            if let Some(stage) = &mut self.stage {
                stage.work = work;
            }
        }
        let flat = self.flat;
        let Some(stage) = &mut self.stage else {
            return Ok(());
        };
        let Target {
            gpu,
            encoder,
            view: picture,
            patient,
            ..
        } = target;

        stage.hear(gpu, encoder, now, patient)?;
        if moving {
            stage.scan(gpu, encoder, self.due, self.clock);
            self.due = 0.0;
        }

        let [width, height] = [canvas.width, canvas.height];
        let whole = |view| Picture {
            view,
            width,
            height,
        };
        // The scanner has z up, and the picture y. Flat things stay as they are.
        let place = if flat {
            Mat4::IDENTITY
        } else {
            Mat4::from_cols_array_2d(&[
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ])
        };
        let eye = matches!(view.camera, Camera::Orbit { .. }).then(|| {
            let eye = (view.camera.view() * place).inverse();
            eye.transform_point3(Place::ZERO).to_array().map(f64::from)
        });
        stage.facing(gpu, encoder, eye);
        let light = stage.flights.light(gpu, [width, height]);
        let cells = stage.work.settings.cells;
        let cell = stage.work.settings.cell;
        let most = (1.15 * pet.amount / stage.unit()) as f32;
        let real = stage.work.real.as_ref();
        let cut = now.cut.map(|axis| Cut {
            axis,
            at: ((now.cut_at - 0.5) * f64::from(cells[axis]) * cell) as f32,
            // The front of a thing is at the highest y.
            above: true,
        });
        if flat {
            let half = [0, 1].map(|i| 0.5 * f64::from(cells[i]) * cell);
            let corners = [[-half[0], half[1]], [half[0], -half[1]]]
                .map(|[x, y]| view.on_canvas(canvas, Place::new(x as f32, y as f32, 0.0)));
            let mut films = vec![];
            if let ([Some(a), Some(b)], Some(_)) = (corners, stage.work.decays) {
                let (first, steps, size) = slice(cells, 2, 0.0);
                films.push(film(
                    canvas,
                    Rect::from_min_max(a, b),
                    (&stage.work.shown, first, steps, size),
                    most,
                ));
            }
            let ground = Some([0.0, 0.0, 0.0]);
            stage
                .light
                .encode(gpu, encoder, whole(&light), ground, &films);
        } else {
            let skin = ScanStyle {
                levels: [SKIN_LEVEL, 1e9],
                colours: [[0.42, 0.55, 0.80], [0.0; 3]],
                cover: 0.26,
                cut,
                windows: [[0.0, 1e9], [0.0, 1.0]],
            };
            // Before the outside is known, there is nothing to see.
            let ground = Some([0.0, 0.0, 0.0]);
            stage.light.encode(gpu, encoder, whole(&light), ground, &[]);
            if let Some(real) = real {
                stage.scans.encode(
                    gpu,
                    encoder,
                    whole(&light),
                    (&view.camera, place),
                    &skin,
                    ScanBuffers {
                        values: &real.skin,
                        cells: real.known.skin_cells,
                        cell: SKIN as f32,
                    },
                    // There is no panel.
                    Panel {
                        values: &real.skin,
                        first: 0,
                        size: [1, 1],
                        center: Place::splat(1e6),
                        right: Place::X,
                        down: Place::Y,
                    },
                );
            }
        }

        // The mean of what crystals saw.
        let seen = 2.0 * stage.tally.pairs as f32 + stage.tally.second_lost as f32;
        let seen = seen / stage.ring.count() as f32;
        let style = FlightStyle {
            time: self.clock as f32,
            tail: 0.01,
            width: 1.0,
            bright: 1.0,
            colours: SensorColours::Share,
            times: [0.0, 1.0],
            most: (1.5 * seen).max(4.0),
            halo: 0.0,
            dark: 0.012,
            grow: 0.0,
        };
        let part = |tracks, sensors| Part {
            camera: &view.camera,
            place,
            corner: [0.0; 2],
            size: [1.0; 2],
            tracks,
            ways: None,
            sensors,
            style,
        };
        let mut lines = ends(&stage.ring);
        if flat {
            lines.extend(outline(&stage.made));
        }
        let sensors = stage.discs.as_ref().map(|(_, discs, count)| Sensors {
            discs,
            count: *count,
            tallies: stage.pet.crystals(),
            first: 0,
        });
        // First the ring, then what is in front of it, then what flies through both.
        let ring = part(&lines, sensors);
        stage
            .flights
            .encode_over(gpu, encoder, whole(picture), 1.0, &[ring]);
        if !flat && stage.work.decays.is_some() {
            stage.tracers.encode(
                gpu,
                encoder,
                whole(&light),
                (&view.camera, place),
                cell as f32,
                &TracerStyle {
                    most,
                    dense: 260.0,
                    bright: 1.1,
                    cut,
                },
            );
        }
        let tracks = if pet.pairs {
            flying(&stage.drawn, &stage.ring, self.clock)
        } else {
            vec![]
        };
        let pairs = part(&tracks, None);
        stage
            .flights
            .encode_over(gpu, encoder, whole(picture), 1.0, &[pairs]);

        let axis = if flat { 2 } else { now.cut.unwrap_or(2) };
        let (first, steps, size) = slice(cells, axis, if flat { 0.0 } else { now.cut_at });
        let [upper, lower] = Self::places(canvas, size);
        let mut films = vec![];
        if stage.work.decays.is_some() {
            let own = (&stage.work.shown, first, steps, size);
            films.push(film(canvas, upper, own, most));
        }
        if let Some(real) = real {
            films.push(film(
                canvas,
                lower,
                (&real.shares, first, steps, size),
                1.15,
            ));
        }
        stage
            .films
            .encode(gpu, encoder, whole(picture), None, &films);
        Ok(())
    }

    fn dump(&self, out: &mut String) {
        if let Some(stage) = &self.stage {
            // Writing to a String cannot fail.
            let _ = writeln!(out, "tally: {:?}", stage.tally);
            let _ = writeln!(out, "steps: {}", stage.work.picture.steps());
        }
    }
}

/// A slice in hot colours: its numbers, the first one, the steps to the next one and the next row, and
/// how many there are.
fn film<'a>(
    canvas: &Canvas,
    place: Rect,
    (values, first, steps, size): (&'a wgpu::Buffer, u32, [u32; 2], [u32; 2]),
    most: f32,
) -> Film<'a> {
    let [width, height] = [canvas.width, canvas.height].map(|v| v as f32);
    Film {
        values,
        first,
        steps,
        size,
        corner: [place.min.x / width, place.min.y / height],
        span: [place.width() / width, place.height() / height],
        tone: Tone::Hot,
        window: [0.0, most],
    }
}
