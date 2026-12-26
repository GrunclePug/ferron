//! Electrons and gamma rays that multiply in a block of crystals.

use std::fmt::Write as _;
use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::thread;

use anyhow::Result;
use egui::{Align2, Color32, FontId, Painter, Pos2, Shape, Stroke};
use ferron_core::glam::{DVec3, Mat4, Vec3};
use ferron_gpu::{GpuContext, wgpu};
use ferron_radiation::{Body, Cuts, Flight, Kind, Ledger, Matter, Particle, Space, Step, Watcher};
use ferron_view::camera::{Camera, Picture};
use ferron_view::fields::Scale;
use ferron_view::flights::{FlightRenderer, FlightStyle, LIGHT, Part, SensorColours, Track};
use ferron_view::ramps::{RAMP, Ramp};
use ferron_view::volumes::{VolumeBuffers, VolumeRenderer, VolumeStyle};

use super::plot::Plot;
use super::{Choices, Facts, Show, colour, energy, many, name, slowed, small};
use crate::studio::simulation::{Canvas, Target};
use crate::studio::view::{Hand, View};
use crate::studio::widgets::{checkbox, chip, exact_slider, section_label, short};

/// Crystals in a row, and their size \[m\]: those in the barrel of the calorimeter of CMS.
const ROW: usize = 7;
const WIDE: f64 = 0.022;
const LONG: f64 = 0.23;

/// Most pieces of tracks in the picture.
const TRACKS: usize = 150_000;

/// How large the cells are that glow \[m\], and how many there are along the picture's axes.
const CELL: f64 = 0.0025;
const CELLS: [usize; 3] = [92, 62, 62];

/// Slabs of the diagram.
const SLABS: usize = 46;

const HOLD: f64 = 3.0;

/// What the block can be made of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Block {
    LeadTungstate,
    SodiumIodide,
    Iron,
    Lead,
}

impl Block {
    const ALL: [(Self, &'static str); 4] = [
        (Self::LeadTungstate, "Lead Tungstate"),
        (Self::SodiumIodide, "Sodium Iodide"),
        (Self::Iron, "Iron"),
        (Self::Lead, "Lead"),
    ];

    fn matter(self) -> Matter {
        match self {
            Self::LeadTungstate => Matter::lead_tungstate(),
            Self::SodiumIodide => Matter::sodium_iodide(),
            Self::Iron => Matter::iron(),
            Self::Lead => Matter::lead(),
        }
    }
}

/// What became of one particle.
struct Event {
    tracks: Vec<Track>,
    /// When energy stayed in which cell \[ns, MeV\], from the first to the last.
    left: Vec<(f32, u32, f32)>,
    /// Energy in each crystal, and by depth \[MeV\].
    crystals: Vec<f64>,
    slabs: Vec<f64>,
    /// Within Molière's radius of the axis \[MeV\].
    inside: f64,
    ledger: Ledger,
    particles: u64,
    /// \[ns\]
    end: f64,
}

struct Seen {
    event: Event,
    start: DVec3,
    along: DVec3,
    radius: f64,
    last: u32,
}

impl Watcher for Seen {
    fn step(&mut self, step: &Step) {
        let event = &mut self.event;
        if step.track != self.last || event.particles == 0 {
            event.particles += 1;
            self.last = step.track;
        }
        if step.body == 1 && step.kept > 0.0 {
            // Energy stays all along a step.
            let middle = 0.5 * (DVec3::from(step.from) + DVec3::from(step.to));
            let cell = |v: f64| ((v / WIDE + 0.5 * ROW as f64).max(0.0) as usize).min(ROW - 1);
            event.crystals[cell(middle.y) + ROW * cell(middle.z)] += step.kept;
            // Several places along a step, so that it doesn't look like a row of dots.
            let half = 0.5 * WIDE * ROW as f64;
            let [from, to] = [step.from, step.to].map(DVec3::from);
            let parts = libm::ceil((to - from).length() / CELL).clamp(1.0, 1e3);
            for i in 0..parts as usize {
                let part = (i as f64 + 0.5) / parts;
                let at = from.lerp(to, part);
                let place = [at.x, at.z + half, half - at.y].map(|v| (v / CELL).max(0.0) as usize);
                let [x, y, z] = [0, 1, 2].map(|axis| place[axis].min(CELLS[axis] - 1));
                let time = step.time[0] + part * (step.time[1] - step.time[0]);
                let cell = (x + CELLS[0] * (y + CELLS[1] * z)) as u32;
                event
                    .left
                    .push((time as f32, cell, (step.kept / parts) as f32));
            }
            let slab = (middle.x / LONG * SLABS as f64).max(0.0) as usize;
            event.slabs[slab.min(SLABS - 1)] += step.kept;
            let from_start = middle - self.start;
            let away = from_start - self.along * from_start.dot(self.along);
            if away.length() < self.radius {
                event.inside += step.kept;
            }
        }
        let photon = step.kind == Kind::Photon;
        let weak = step.energy[0] < if photon { 2.0 } else { 0.6 };
        if (weak && step.parent != step.track) || event.tracks.len() >= TRACKS {
            return;
        }
        let strength = if photon { 0.11 } else { 0.16 };
        let own = colour(step.kind).map(|v| v * strength);
        event.end = event.end.max(step.time[1].min(2.0));
        event.tracks.push(Track {
            from: small(step.from),
            width: if photon { 1.0 } else { 1.3 },
            to: small(step.to),
            from_time: step.time[0] as f32,
            from_colour: own,
            to_time: step.time[1] as f32,
            to_colour: own,
            _pad: 0.0,
        });
    }
}

impl Event {
    fn new(now: &Choices) -> Result<Self> {
        let matter = now.block.matter();
        let radius = moliere(&matter);
        let half = 0.5 * WIDE * ROW as f64;
        let nothing = Matter::new("almost nothing", 1e-12, &[(1, 1.0)], 0.0)?;
        let space = Space::new(
            vec![nothing, matter],
            vec![
                Body::block(0, [1.0; 3]),
                Body::block(1, [0.5 * LONG, half, half]).at([0.5 * LONG, 0.0, 0.0]),
            ],
        )?;
        let cuts = Cuts {
            charged: 0.5,
            photon: 0.05,
            hit: 1.0,
            light: 0.5,
            ..Cuts::default()
        };
        let mut seen = Seen {
            event: Self {
                tracks: vec![],
                left: vec![],
                crystals: vec![0.0; ROW * ROW],
                slabs: vec![0.0; SLABS],
                inside: 0.0,
                ledger: Ledger::default(),
                particles: 0,
                end: 0.0,
            },
            start: DVec3::from(now.start),
            along: DVec3::from(now.along).normalize(),
            radius,
            last: 0,
        };
        let particle = Particle {
            kind: now.particle,
            at: now.start,
            along: now.along,
            energy: now.energy,
            time: 0.0,
        };
        let seeds = [u64::from(now.seed), 0];
        let ledger = Flight::run(&space, cuts, &[particle], seeds, &mut seen)?;
        seen.event.ledger = ledger;
        seen.event.left.sort_by(|a, b| a.0.total_cmp(&b.0));
        Ok(seen.event)
    }
}

/// 90% of the energy of a shower is that close to its axis \[m\].
fn moliere(matter: &Matter) -> f64 {
    21.2 / matter.critical_energy() * matter.shower_length()
}

/// The mean energy that showers leave in each metre at a depth in it, by the formula of Longo and
/// Sestili with the constants of the Particle Data Group \[MeV/m\].
struct Formula {
    energy: f64,
    long: f64,
    a: f64,
    /// Depth where it is highest, in radiation lengths.
    deepest: f64,
}

const B: f64 = 0.5;

impl Formula {
    fn new(now: &Choices) -> Option<Self> {
        let more = match now.particle {
            Kind::Electron | Kind::Positron => -0.5,
            Kind::Photon => 0.5,
            _ => return None,
        };
        let matter = now.block.matter();
        let deepest = (libm::log(now.energy / matter.critical_energy()) + more).max(0.1);
        Some(Self {
            energy: now.energy,
            long: matter.shower_length(),
            a: 1.0 + B * deepest,
            deepest,
        })
    }

    fn at(&self, depth: f64) -> f64 {
        let t = B * depth / self.long;
        let shape = libm::exp((self.a - 1.0) * libm::log(t.max(1e-9)) - t - libm::lgamma(self.a));
        self.energy * B * shape / self.long
    }
}

/// Showers in crystals.
pub struct Shower {
    event: Option<Event>,
    /// The next one, on its way in another thread.
    coming: Option<Receiver<Result<Event>>>,
    stage: Option<Stage>,
    /// How much energy is in each cell by now, and how much of the event that is.
    glow: Vec<f32>,
    glowing: usize,
    /// Sums over all events since something was changed.
    sums: Vec<f64>,
    events: u32,
    made: Option<Choices>,
    time: f64,
    held: f64,
}

impl Shower {
    pub fn new() -> Self {
        Self {
            event: None,
            coming: None,
            stage: None,
            glow: vec![0.0; CELLS.iter().product()],
            glowing: 0,
            sums: vec![0.0; SLABS],
            events: 0,
            made: None,
            time: 0.0,
            held: 0.0,
        }
    }
}

/// What draws it.
struct Stage {
    renderer: FlightRenderer,
    volume: VolumeRenderer,
    /// Energy in each cell, and nothing that stands in them.
    values: wgpu::Buffer,
    cells: wgpu::Buffer,
}

impl Stage {
    fn new(gpu: &GpuContext, format: wgpu::TextureFormat) -> Self {
        let cells = CELLS.iter().product::<usize>() as u32;
        Self {
            renderer: FlightRenderer::new(gpu, format),
            volume: VolumeRenderer::new(gpu, LIGHT),
            values: gpu.storage_buffer("glow of crystals", cells),
            cells: gpu.storage_buffer("nothing in crystals", cells),
        }
    }
}

/// The part of a particle's energy in one cell that glows the brightest.
const GLOW: f64 = 4e-3;

/// The light of lead tungstate, from nothing to the brightest.
fn blue() -> Ramp {
    std::array::from_fn(|i| {
        let at = (i as f32 + 0.5) / RAMP as f32;
        [0.10 + 0.9 * at * at, 0.26 + 0.9 * at * at, 0.95 + 0.75 * at]
    })
}

/// Everything that makes showers differ, apart from chance.
fn same(a: &Choices, b: &Choices) -> bool {
    (a.particle, a.energy, a.block, a.start, a.along)
        == (b.particle, b.energy, b.block, b.start, b.along)
}

impl Show for Shower {
    fn restart(&mut self) {
        self.event = None;
        self.coming = None;
        self.time = 0.0;
        self.held = 0.0;
        self.glow.fill(0.0);
        self.glowing = 0;
    }

    fn step(&mut self, now: &mut Choices, dt: f64) {
        let Some(event) = &self.event else {
            return;
        };
        self.time = (self.time + dt * now.speed).min(event.end);
        if self.time >= event.end {
            self.held += dt;
        }
        if self.held > HOLD && now.again {
            now.seed = now.seed.wrapping_add(1);
            self.restart();
        }
    }

    /// Aim at the place on the front that was clicked.
    fn aim(&mut self, now: &mut Choices, [_, to]: [Hand; 2]) -> bool {
        let (at, along) = (to.at.as_dvec3(), to.along.as_dvec3());
        let far = -at.x / along.x;
        let place = at + along * far;
        let half = 0.5 * WIDE * ROW as f64;
        if !far.is_finite() || far < 0.0 || place.y.abs() > half || place.z.abs() > half {
            return false;
        }
        now.start = [now.start[0], place.y, place.z];
        true
    }

    fn paint(&self, now: &Choices, painter: &Painter, canvas: &Canvas, view: &View) {
        let grey = Color32::from_rgba_unmultiplied(190, 202, 222, 170);
        let font = FontId::proportional(11.0);
        if let Some(at) = view.on_canvas(canvas, Vec3::from(small(now.start))) {
            let text = format!(
                "{} of {}\n{:.2} ns",
                name(now.particle),
                energy(now.energy),
                self.time
            );
            painter.text(at, Align2::RIGHT_CENTER, text, font, grey);
        }
        let Some(event) = &self.event else {
            return;
        };
        self.paint_columns(event, painter, canvas, view);

        let slab = LONG / SLABS as f64;
        let mean: Vec<f64> = self
            .sums
            .iter()
            .map(|sum| sum / f64::from(self.events.max(1)) / slab)
            .collect();
        let formula = Formula::new(now);
        let own: Vec<f64> = event.slabs.iter().map(|kept| kept / slab).collect();
        let highest = |v: &[f64]| v.iter().copied().fold(0.0, f64::max);
        let top = formula
            .as_ref()
            .map_or(highest(&own), |f| f.at(f.deepest * f.long));
        let plot = Plot::new(
            [canvas.width, canvas.height],
            0,
            [0.0, LONG],
            1.5 * top.max(highest(&mean)),
        );
        let places = [0.0, 0.1, 0.2].map(|x| (x, format!("{:.0} cm", x * 100.0)));
        plot.frame(
            painter,
            "Energy left by depth: this shower, their mean, the formula",
            &places,
        );
        plot.columns(painter, &own, Color32::from_rgb(50, 96, 160));
        let steps = |i: usize| (i as f64 + 0.5) * slab;
        let white = Color32::from_rgb(235, 240, 250);
        plot.curve(
            painter,
            mean.iter().enumerate().map(|(i, v)| [steps(i), *v]),
            white,
        );
        if let Some(formula) = formula {
            let orange = Color32::from_rgb(255, 170, 80);
            plot.curve(
                painter,
                (0..SLABS).map(|i| [steps(i), formula.at(steps(i))]),
                orange,
            );
        }
    }

    fn controls(&mut self, now: &mut Choices, ui: &mut egui::Ui) {
        let before = *now;
        section_label(ui, "PARTICLE");
        ui.horizontal_wrapped(|ui| {
            for kind in [Kind::Electron, Kind::Photon, Kind::Muon] {
                if chip(ui, name(kind), now.particle == kind) {
                    now.particle = kind;
                }
            }
        });
        exact_slider(ui, "Energy", &mut now.energy, 100.0..=5e4, true, energy);
        section_label(ui, "BLOCK");
        ui.horizontal_wrapped(|ui| {
            for (block, label) in Block::ALL {
                if chip(ui, label, now.block == block) {
                    now.block = block;
                }
            }
        });
        if *now != before {
            self.restart();
        }
        section_label(ui, "VIEW");
        exact_slider(ui, "Time (ns/s)", &mut now.speed, 0.05..=5.0, true, short);
        checkbox(ui, &mut now.again, "Go On by Itself");
    }

    fn facts(&self, now: &Choices) -> Facts {
        let Some(event) = &self.event else {
            return vec![];
        };
        let matter = now.block.matter();
        let mut facts: Facts = vec![("Tracks", many(event.particles as f64))];
        let kept: f64 = event.crystals.iter().sum();
        facts.push((
            "Stays in the block",
            format!("{:.1}%", 100.0 * kept / now.energy),
        ));
        let most = event.crystals.iter().copied().fold(0.0, f64::max);
        facts.push((
            "In one crystal",
            format!("{:.0}%", 100.0 * most / kept.max(1e-9)),
        ));
        if let Some(formula) = Formula::new(now) {
            // Molière's radius holds 90% of a long shower.
            let radius = moliere(&matter) * 1e3;
            let inside = 100.0 * event.inside / kept.max(1e-9);
            facts.push(("Molière's radius", format!("{radius:.0} mm")));
            facts.push(("Within it (90% by rule)", format!("{inside:.0}%")));
            facts.push(("Radiation length", format!("{:.1} mm", formula.long * 1e3)));
            facts.push(("Most at, mean", format!("{:.1} cm", 100.0 * self.deepest())));
            let deepest = 100.0 * formula.deepest * formula.long;
            facts.push(("ln(E/Ec) ± 0.5", format!("{deepest:.1} cm")));
        }
        facts.push(("Showers so far", format!("{}", self.events)));
        let off = event.ledger.off().abs() / event.ledger.started;
        facts.push(("Energy missing", format!("{off:.0e}")));
        facts
    }

    fn note(&self, now: &Choices) -> String {
        format!(
            "Real: every track above 0.6 MeV, and gammas (green) above 2 MeV. For the eye: {}, colours \
             (electrons blue, positrons red), glow where energy stays, columns for how much of it each crystal has.",
            slowed(now.speed)
        )
    }

    fn draw(
        &mut self,
        now: &Choices,
        target: Target<'_>,
        canvas: &Canvas,
        view: &View,
        _moving: bool,
    ) -> Result<()> {
        if self.event.is_none() {
            let coming = match self.coming.take() {
                Some(coming) => coming,
                None => {
                    let (sender, receiver) = channel();
                    let now = *now;
                    // It ends with this one shower, and nobody may be there to take it.
                    thread::spawn(move || {
                        let _ = sender.send(Event::new(&now));
                    });
                    receiver
                }
            };
            let event = if target.patient {
                Some(coming.recv()??)
            } else {
                match coming.try_recv() {
                    Ok(event) => Some(event?),
                    Err(TryRecvError::Empty) => {
                        self.coming = Some(coming);
                        None
                    }
                    Err(TryRecvError::Disconnected) => None,
                }
            };
            if let Some(event) = event {
                if !self.made.is_some_and(|before| same(&before, now)) {
                    self.sums = vec![0.0; SLABS];
                    self.events = 0;
                    self.made = Some(*now);
                }
                for (sum, own) in self.sums.iter_mut().zip(&event.slabs) {
                    *sum += own;
                }
                self.events += 1;
                self.event = Some(event);
            }
        }
        let wires = wires();
        let mut tracks = wires;
        if let Some(event) = &self.event {
            tracks.extend(&event.tracks);
        }
        // Many thin lines on top of each other shouldn't be all white.
        let dim = (1e4 / now.energy).clamp(0.35, 2.5) as f32;
        let part = Part {
            camera: &view.camera,
            place: Mat4::IDENTITY,
            corner: [0.0; 2],
            size: [1.0; 2],
            tracks: &tracks,
            ways: None,
            sensors: None,
            style: FlightStyle {
                time: self.time as f32,
                tail: 1.0,
                width: 1.0,
                bright: dim,
                colours: SensorColours::Count,
                times: [0.0, 1.0],
                most: 1.0,
                halo: 0.0,
                dark: 0.0,
                grow: 0.0,
            },
        };
        let Target { gpu, encoder, .. } = target;
        let stage = self
            .stage
            .get_or_insert_with(|| Stage::new(gpu, target.format));
        if let Some(event) = &self.event {
            while let Some((_, cell, kept)) = event
                .left
                .get(self.glowing)
                .filter(|left| left.0 <= self.time as f32)
            {
                self.glow[*cell as usize] += kept;
                self.glowing += 1;
            }
        }
        gpu.record_write(encoder, &stage.values, &self.glow);
        let light = stage.renderer.light(gpu, [canvas.width, canvas.height]);
        let behind = Picture {
            view: &light,
            width: canvas.width,
            height: canvas.height,
        };
        let half = 0.5 * CELL * CELLS[1] as f64;
        // The grid starts at the origin there.
        let mut camera = view.camera;
        if let Camera::Orbit { target, .. } = &mut camera {
            *target += Vec3::new(0.0, half as f32, half as f32);
        }
        let glow = VolumeStyle {
            scale: Scale::Power((now.energy * GLOW) as f32),
            ramp: &blue(),
            density: 260.0,
            sheets: [None; 3],
            looks: &[],
            by_value: false,
            background: [0.0; 3],
        };
        let values = VolumeBuffers {
            values: &stage.values,
            first: 0,
            cells: &stage.cells,
            size: CELLS.map(|n| n as u32),
            spacing: CELL as f32,
        };
        stage
            .volume
            .encode(gpu, encoder, behind, &camera, &glow, values);
        let picture = Picture {
            view: target.view,
            width: canvas.width,
            height: canvas.height,
        };
        stage
            .renderer
            .encode_over(gpu, encoder, picture, 1.0, &[part]);
        Ok(())
    }

    fn dump(&self, out: &mut String) {
        // Writing to a String cannot fail.
        let _ = writeln!(out, "time: {:.4} ns", self.time);
        if let Some(event) = &self.event {
            let _ = writeln!(out, "steps drawn: {}", event.tracks.len());
        }
    }
}

impl Shower {
    /// Where the mean of all showers has its highest place \[m\].
    fn deepest(&self) -> f64 {
        let most = self.sums.iter().copied().fold(0.0, f64::max);
        let (mut sum, mut all) = (0.0, 0.0);
        for (i, value) in self.sums.iter().enumerate() {
            if *value > 0.8 * most {
                sum += (i as f64 + 0.5) * (value - 0.8 * most);
                all += value - 0.8 * most;
            }
        }
        sum / f64::max(all, 1e-30) * LONG / SLABS as f64
    }

    /// How much energy is in each crystal, as columns that stand on their backs.
    fn paint_columns(&self, event: &Event, painter: &Painter, canvas: &Canvas, view: &View) {
        let most = event.crystals.iter().copied().fold(1e-9, f64::max);
        let half = 0.5 * ROW as f64;
        // They grow while the shower arrives there.
        let grown = (self.time / event.end.max(1e-9)).clamp(0.0, 1.0);
        let eye = view.camera.view().inverse().transform_point3(Vec3::ZERO);
        let mut order: Vec<usize> = (0..ROW * ROW).collect();
        let place = |i: usize| {
            let [y, z] = [i % ROW, i / ROW].map(|k| (k as f64 - half) * WIDE);
            [y, z]
        };
        let away = |i: usize| {
            let [y, z] = place(i);
            (Vec3::new(LONG as f32, y as f32, z as f32) - eye).length()
        };
        order.sort_by(|a, b| away(*b).total_cmp(&away(*a)));
        for i in order {
            let high = event.crystals[i] / most * grown * 0.075;
            if high < 4e-4 {
                continue;
            }
            let [y, z] = place(i);
            let (x, wide) = (LONG + 0.004, WIDE * 0.92);
            let corner = |k: usize| {
                let at = [
                    x + if k & 4 == 0 { 0.0 } else { high },
                    y + if k & 1 == 0 { 0.0 } else { wide },
                    z + if k & 2 == 0 { 0.0 } else { wide },
                ];
                view.on_canvas(canvas, Vec3::from(small(at)))
            };
            let corners: Option<Vec<Pos2>> = (0..8).map(corner).collect();
            let Some(c) = corners else {
                continue;
            };
            let part = (event.crystals[i] / most) as f32;
            let hot = |shade: f32| {
                let rgb = [
                    0.25 + 0.75 * part.sqrt(),
                    0.25 + 0.55 * part,
                    0.45 - 0.25 * part,
                ];
                let [r, g, b] = rgb.map(|v| (255.0 * v * shade) as u8);
                Color32::from_rgb(r, g, b)
            };
            // The sides that look at the eye, by the way around their corners.
            let sides = [
                ([4, 5, 7, 6], 1.0),
                ([0, 4, 6, 2], 0.6),
                ([1, 3, 7, 5], 0.6),
                ([2, 6, 7, 3], 0.8),
                ([0, 1, 5, 4], 0.45),
                ([0, 2, 3, 1], 0.4),
            ];
            for (side, shade) in sides {
                let p = side.map(|k: usize| c[k]);
                let area = (p[1] - p[0]).x * (p[2] - p[0]).y - (p[1] - p[0]).y * (p[2] - p[0]).x;
                if area < 0.0 {
                    let shape = Shape::convex_polygon(p.to_vec(), hot(shade), Stroke::NONE);
                    painter.add(shape);
                }
            }
        }
    }
}

/// The edges of the crystals on the front and the back, and those along the corners of the block.
fn wires() -> Vec<Track> {
    let half = 0.5 * WIDE * ROW as f64;
    let mut lines = vec![];
    let mut line = |a: [f64; 3], b: [f64; 3], bright: f32| {
        let grey = [0.5, 0.65, 1.0].map(|v| v * bright);
        lines.push(Track::still(small(a), small(b), 1.0, grey));
    };
    for i in 0..=ROW {
        let v = i as f64 * WIDE - half;
        for (x, bright) in [(0.0, 0.07), (LONG, 0.05)] {
            line([x, v, -half], [x, v, half], bright);
            line([x, -half, v], [x, half, v], bright);
        }
    }
    for (y, z) in [(-half, -half), (-half, half), (half, -half), (half, half)] {
        line([0.0, y, z], [LONG, y, z], 0.1);
    }
    lines
}
