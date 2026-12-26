//! A burst of neutrons in water. All of them are followed while it is shown, on a clock that gets faster:
//! they slow down within microseconds, and are caught within a millisecond.

use std::f64::consts::{LN_10, TAU};
use std::fmt::Write as _;

use anyhow::Result;
use egui::{Color32, FontId, Painter, Pos2, Rect};
use ferron_core::glam::{DVec3, Mat4, Vec3};
use ferron_radiation::{
    Body, Crowd, Dice, Follower, Hop, Matter, Met, Neutron, Neutrons, One, Space, as_warm_as_water,
};
use ferron_view::camera::Picture;
use ferron_view::flights::{FlightRenderer, FlightStyle, Part, SensorColours, Track};

use super::plot::Plot;
use super::{Choices, Facts, Show, energy, many, small};
use crate::studio::simulation::{Canvas, Target};
use crate::studio::view::{Hand, View};
use crate::studio::widgets::{checkbox, chip, exact_slider, labeled_slider, section_label, short};

/// Of the tank, and half of its height \[m\]. Few get that far.
const TANK: [f64; 2] = [1.0, 1.0];
/// Circles around the start that show how far it is \[cm\].
const CIRCLES: [u32; 3] = [10, 20, 30];
/// Where the sheet of boron carbide is, and half of its size \[m\].
const SHEET: f64 = 0.07;
const SHEET_HALF: [f64; 3] = [0.002, 0.11, 0.11];

/// When the clock begins and ends \[ns\], as powers of ten.
const CLOCK: [f64; 2] = [0.0, 6.2];
/// Seconds that the last picture stays.
const HOLD: f64 = 2.0;
/// How much of all time that passed one sees of a flying neutron, and of the light where one is caught.
const TAIL: f64 = 0.05;
const FLASH: f64 = 0.06;
/// The energies of the diagram, as powers of ten \[MeV\], and how many columns each has.
const ENERGIES: [i32; 2] = [-9, 1];
const COLUMNS: usize = 6;
/// Moments at which the neutrons that are left are counted.
const COUNTS: usize = 62;
/// The energy at which indium catches neutrons \[MeV\], where their way until then can be measured.
const INDIUM: f64 = 1.46e-6;

/// What burst, and in what.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Wish {
    /// How many neutrons there are at first.
    pub count: u32,
    /// Boron in the water, in millionths of its mass.
    pub boron: f64,
    pub sheet: bool,
    /// Whether all of the ways of a few neutrons are shown, and the gamma rays from where one is caught.
    pub ways: bool,
    pub rays: bool,
    /// Whether all fly the same way.
    pub beam: bool,
}

/// Where a neutron was caught.
#[derive(Clone, Copy)]
struct Flash {
    at: [f32; 3],
    /// Where the gamma ray first hits something, or leaves the tank.
    ray: [f32; 3],
    time: f64,
    boron: bool,
}

/// What happens to neutrons.
struct Seen {
    seed: u64,
    number: u64,
    /// The ways of neutrons with a smaller number are kept.
    ways: u64,
    lines: Vec<Track>,
    flashes: Vec<Flash>,
    hits: u64,
    /// Caught by hydrogen and by boron, lost otherwise, and gone from the tank.
    ends: [u64; 4],
    /// Length of ways close to the energy of indium, and the sum of squares of distances there.
    indium: [f64; 2],
    /// Metres until a gamma ray of 2.22 and of 0.48 MeV hits something.
    free: [f64; 2],
    flat: bool,
}

impl Follower for Seen {
    fn turn_to(&mut self, number: u64) {
        self.number = number;
    }

    fn hop(&mut self, hop: &Hop) {
        if (hop.energy[0] / INDIUM - 1.0).abs() < 0.1 {
            let [from, to] = [hop.from, hop.to].map(DVec3::from);
            let long = from.distance(to);
            let square = (0.5 * (from + to)).length_squared() + long * long / 12.0;
            self.indium[0] += long;
            self.indium[1] += long * square;
        }
        if self.number < self.ways {
            self.lines.push(line(hop));
        }
        let end = match hop.met {
            Met::Border => return,
            Met::Bounce(_) | Met::Excited(_) => {
                self.hits += 1;
                return;
            }
            Met::Caught(1) => 0,
            Met::Broken(5) => 1,
            Met::Left => 3,
            _ => 2,
        };
        self.ends[end] += 1;
        if let (Some((_, often)), 0 | 1) = (hop.met.ray(), end) {
            let mut dice = Dice::new(self.seed, (1 << 40) + self.number);
            let way = dice.direction(self.flat);
            let room = tank().crossed(hop.to, way).map_or(0.0, |[_, out]| out);
            let far = if dice.roll() < often {
                (dice.far() * self.free[end]).min(room)
            } else {
                0.0
            };
            self.flashes.push(Flash {
                at: small(hop.to),
                ray: small((DVec3::from(hop.to) + DVec3::from(way) * far).to_array()),
                time: hop.time[1],
                boron: end == 1,
            });
        }
    }
}

fn tank() -> Body {
    Body::tube(0, TANK[0], TANK[1])
}

/// Linear sRGB by energy \[MeV\], like something that cools down: white for fast ones, and red for those
/// that are as warm as the water.
fn heat(energy: f64) -> [f32; 3] {
    const STOPS: [(f64, [f32; 3]); 7] = [
        (-8.0, [0.62, 0.012, 0.02]),
        (-7.2, [0.95, 0.045, 0.012]),
        (-6.0, [1.0, 0.20, 0.012]),
        (-4.0, [1.0, 0.52, 0.06]),
        (-2.0, [0.95, 0.88, 0.45]),
        (-0.7, [0.66, 0.85, 1.0]),
        (0.7, [0.42, 0.62, 1.0]),
    ];
    let place = libm::log10(energy.max(1e-12));
    let above = STOPS
        .iter()
        .position(|stop| stop.0 > place)
        .unwrap_or(STOPS.len() - 1)
        .max(1);
    let ((a, low), (b, high)) = (STOPS[above - 1], STOPS[above]);
    let share = ((place - a) / (b - a)).clamp(0.0, 1.0) as f32;
    std::array::from_fn(|i| low[i] + (high[i] - low[i]) * share)
}

/// How many neutrons leave their ways behind.
fn few(flat: bool) -> u64 {
    if flat { 18 } else { 14 }
}

/// A piece of a way that stays.
fn line(hop: &Hop) -> Track {
    let colour = heat(hop.energy[0]).map(|v| 0.34 * v);
    Track {
        from: small(hop.from),
        width: 1.1,
        to: small(hop.to),
        from_time: hop.time[0] as f32,
        from_colour: colour,
        to_time: hop.time[1] as f32,
        to_colour: colour,
        _pad: 0.0,
    }
}

/// One burst.
struct Run {
    neutrons: Neutrons,
    crowd: Crowd,
    count: u64,
    lines: Vec<Track>,
    flashes: Vec<Flash>,
    hits: u64,
    ends: [u64; 4],
    indium: [f64; 2],
    free: [f64; 2],
    /// The share that was left at some moments, equally far from each other on the clock.
    left: Vec<f64>,
    /// How long one lives in the water without a sheet \[ns\].
    life: f64,
    /// How many have each energy, and the energy that half of those that are left don't have \[MeV\].
    columns: Vec<f64>,
    middle: Option<f64>,
    /// The root of the mean square distance from the start \[m\].
    far: f64,
}

impl Run {
    fn new(now: &Choices, flat: bool) -> Result<Self> {
        let wish = now.burst;
        let (hydrogen, oxygen) = (2.0 * 1.008, 15.999);
        let mut parts = vec![(1, hydrogen), (8, oxygen)];
        if wish.boron > 0.0 {
            parts.push((5, 1e-6 * wish.boron * (hydrogen + oxygen)));
        }
        let water = Matter::new("water", 0.9982, &parts, 79.7)?;
        let free = [2.223, 0.478].map(|e| 1.0 / water.photon_rates(e).iter().sum::<f64>());
        let carbide = Matter::new("boron carbide", 2.5, &[(5, 0.783), (6, 0.217)], 0.0)?;
        let mut bodies = vec![tank()];
        if wish.sheet {
            bodies.push(Body::block(1, SHEET_HALF).at([SHEET, 0.0, 0.0]));
        }
        let space = Space::new(vec![water, carbide], bodies)?;
        let space = if flat { space.flat() } else { space };
        let neutrons = Neutrons::new(&space)?;
        let source = |_: u64, dice: &mut Dice| Neutron {
            energy: if now.energy > 0.0 {
                now.energy
            } else {
                Neutron::fission(dice)
            },
            at: now.start,
            along: if wish.beam {
                now.along
            } else {
                dice.direction(flat)
            },
            time: 0.0,
        };
        let count = u64::from(wish.count);
        let crowd = Crowd::new(&neutrons, source, count, u64::from(now.seed));
        const WARM: f64 = 0.0253e-6;
        Ok(Self {
            life: 1.0 / (neutrons.lost(0, WARM) * Neutron::speed(WARM)),
            crowd,
            neutrons,
            count,
            lines: vec![],
            flashes: vec![],
            hits: 0,
            ends: [0; 4],
            indium: [0.0; 2],
            free,
            left: vec![],
            columns: vec![],
            middle: None,
            far: 0.0,
        })
    }

    /// Let time pass until some moment \[ns\].
    fn pass(&mut self, now: &Choices, flat: bool, time: f64) {
        let ways = few(flat);
        let follower = || Seen {
            seed: u64::from(now.seed),
            number: 0,
            ways,
            lines: vec![],
            flashes: vec![],
            hits: 0,
            ends: [0; 4],
            indium: [0.0; 2],
            free: self.free,
            flat,
        };
        for seen in self.crowd.pass(&self.neutrons, time, follower) {
            self.lines.extend(seen.lines);
            self.flashes.extend(seen.flashes);
            self.hits += seen.hits;
            for (own, more) in self.ends.iter_mut().zip(seen.ends) {
                *own += more;
            }
            for (own, more) in self.indium.iter_mut().zip(seen.indium) {
                *own += more;
            }
        }
        self.flashes
            .retain(|flash| flash.time > (1.0 - FLASH) * time);
        let place = (libm::log10(time) - CLOCK[0]) / (CLOCK[1] - CLOCK[0]) * COUNTS as f64;
        let left = self.crowd.ones.len() as f64 / self.count as f64;
        while self.left.len() < (place as usize).min(COUNTS) {
            self.left.push(left);
        }
        self.look(now.start);
    }

    /// Look at those that are left.
    fn look(&mut self, start: [f64; 3]) {
        let time = self.crowd.time;
        let mut energies: Vec<f64> = self.crowd.ones.iter().map(One::energy).collect();
        self.columns = vec![0.0; (ENERGIES[1] - ENERGIES[0]) as usize * COLUMNS];
        for energy in &energies {
            let place = (libm::log10(*energy) - f64::from(ENERGIES[0])) * COLUMNS as f64;
            if let Some(own) = self.columns.get_mut(place.max(0.0) as usize) {
                *own += 1.0;
            }
        }
        let count = energies.len();
        self.middle =
            (count > 0).then(|| *energies.select_nth_unstable_by(count / 2, f64::total_cmp).1);
        let start = DVec3::from(start);
        let square = |one: &One| DVec3::from(one.at(time)).distance_squared(start);
        let sum: f64 = self.crowd.ones.iter().map(square).sum();
        self.far = (sum / count.max(1) as f64).sqrt();
    }
}

/// Bursts, one after the other.
pub struct Burst {
    flat: bool,
    run: Option<Run>,
    renderer: Option<FlightRenderer>,
    /// The power of ten of the time since the burst \[ns\].
    clock: f64,
    held: f64,
}

impl Burst {
    pub fn new(flat: bool) -> Self {
        Self {
            flat,
            run: None,
            renderer: None,
            clock: CLOCK[0],
            held: 0.0,
        }
    }

    fn time(&self) -> f64 {
        libm::exp(LN_10 * self.clock)
    }

    /// The axis of the tank is up in the picture.
    fn place(&self) -> Mat4 {
        if self.flat {
            Mat4::IDENTITY
        } else {
            Mat4::from_rotation_x(-std::f32::consts::FRAC_PI_2)
        }
    }

    fn seen(&self, at: [f64; 3]) -> Vec3 {
        self.place().transform_point3(small(at).into())
    }

    /// What they do now, for the user.
    fn state(&self) -> &'static str {
        match self.run.as_ref().and_then(|run| run.middle) {
            None => "all gone",
            Some(energy) if energy > 0.2 => "flying apart",
            Some(energy) if energy > 4.5e-8 => "slowing down",
            Some(_) => "as warm as the water",
        }
    }
}

/// A name for a place in the picture.
fn label(painter: &Painter, at: Option<Pos2>, text: &str) {
    if let Some(at) = at {
        let grey = Color32::from_rgb(196, 206, 224);
        let text = painter.layout_no_wrap(text.to_owned(), FontId::proportional(10.5), grey);
        let place = Rect::from_center_size(at, text.size());
        let dark = Color32::from_rgba_unmultiplied(8, 10, 16, 170);
        painter.rect_filled(place.expand2(egui::Vec2::new(4.0, 1.0)), 3.0, dark);
        painter.galley(place.min, text, grey);
    }
}

/// A time \[ns\] for the user.
fn moment(time: f64) -> String {
    match time {
        t if t < 1e3 => format!("{t:.1} ns"),
        t if t < 1e6 => format!("{:.2} µs", t * 1e-3),
        t => format!("{:.2} ms", t * 1e-6),
    }
}

impl Show for Burst {
    fn restart(&mut self) {
        self.run = None;
        self.clock = CLOCK[0];
        self.held = 0.0;
    }

    fn step(&mut self, now: &mut Choices, dt: f64) {
        if self.run.is_none() || dt == 0.0 {
            return;
        }
        self.clock = (self.clock + dt * now.speed).min(CLOCK[1]);
        let time = self.time();
        if let Some(run) = &mut self.run {
            run.pass(now, self.flat, time);
        }
        if self.clock >= CLOCK[1] {
            self.held += dt;
        }
        if self.held > HOLD && now.again {
            now.seed = now.seed.wrapping_add(1);
            self.restart();
        }
    }

    fn aim(&mut self, now: &mut Choices, [from, to]: [Hand; 2]) -> bool {
        let (from, to) = (from.at.as_dvec3(), to.at.as_dvec3());
        let along = to - from;
        if !self.flat || along.length() < 0.004 || from.length() > 0.9 * TANK[0] {
            return false;
        }
        now.start = [from.x, from.y, 0.0];
        now.along = [along.x, along.y, 0.0];
        now.burst.beam = true;
        true
    }

    fn paint(&self, now: &Choices, painter: &Painter, canvas: &Canvas, view: &View) {
        let Some(run) = &self.run else {
            return;
        };
        let size = [canvas.width, canvas.height];
        let across = ENERGIES.map(f64::from);
        let columns = &run.columns;
        let whole = columns.iter().sum::<f64>();
        // How many there would be if all were as warm as the water.
        let step = LN_10 / COLUMNS as f64;
        let warm = |place: f64| {
            let energy = libm::exp(LN_10 * place);
            whole * as_warm_as_water(energy) * energy * step
        };
        let top = columns.iter().fold(0.19 * whole, |a, b| a.max(*b)) * 1.05;
        let plot = Plot::new(size, 0, across, top.max(1.0));
        let names = [(-9, "1 meV"), (-6, "1 eV"), (-3, "1 keV"), (0, "1 MeV")];
        plot.frame(
            painter,
            "How many have which energy, and Maxwell's curve",
            &names.map(|(place, name)| (f64::from(place), name.to_owned())),
        );
        plot.coloured(painter, columns, |place| {
            let [r, g, b] = heat(libm::exp(LN_10 * place));
            let bright = |v: f32| (255.0 * libm::powf(v.max(0.0), 0.45)) as u8;
            Color32::from_rgb(bright(r), bright(g), bright(b))
        });
        if self.clock > 3.0 {
            let places = (0..=80).map(|i| f64::from(ENERGIES[0]) + f64::from(i) * 0.045);
            let grey = Color32::from_rgb(200, 210, 226);
            plot.curve(painter, places.map(|x| [x, warm(x)]), grey);
        }

        let plot = Plot::new(size, 1, CLOCK, 1.0);
        let names = [(0, "1 ns"), (3, "1 µs"), (6, "1 ms")];
        let left = many(run.crowd.ones.len() as f64);
        plot.frame(
            painter,
            &format!("{left} left after {}", moment(run.crowd.time)),
            &names.map(|(place, name)| (f64::from(place), name.to_owned())),
        );
        let mut counts = run.left.clone();
        counts.resize(COUNTS, 0.0);
        plot.columns(painter, &counts, Color32::from_rgb(196, 92, 58));
        let times = (0..=80).map(|i| CLOCK[0] + (CLOCK[1] - CLOCK[0]) * f64::from(i) / 80.0);
        let gone = times.map(|x| [x, libm::exp(-libm::exp(LN_10 * x) / run.life)]);
        plot.curve(painter, gone, Color32::from_rgb(200, 210, 226));

        if now.burst.sheet {
            let high = SHEET_HALF[1] + 0.008;
            let top = if self.flat {
                [SHEET, high, 0.0]
            } else {
                [SHEET, 0.0, high]
            };
            let at = view.on_canvas(canvas, self.seen(top));
            label(painter, at, "4 mm of boron carbide");
        }
        for far in CIRCLES {
            let mut at = now.start;
            at[usize::from(self.flat)] -= 0.01 * f64::from(far);
            let at = view.on_canvas(canvas, self.seen(at));
            label(painter, at, &format!("{far} cm"));
        }
    }

    fn controls(&mut self, now: &mut Choices, ui: &mut egui::Ui) {
        let before = *now;
        section_label(ui, "NEUTRONS");
        ui.horizontal_wrapped(|ui| {
            for (name, energy) in [("Fission", 0.0), ("Fusion", 2.45), ("24 keV", 0.024)] {
                if chip(ui, name, now.energy == energy) {
                    now.energy = energy;
                }
            }
        });
        labeled_slider(ui, "How Many", &mut now.burst.count, 1000..=200_000, true);
        if now.burst.beam && ui.button("From the middle").clicked() {
            now.start = [0.0; 3];
            now.burst.beam = false;
        }
        section_label(ui, "WATER");
        let ppm = |value: f64| format!("{value:.0}");
        exact_slider(
            ui,
            "Boron (ppm)",
            &mut now.burst.boron,
            0.0..=5000.0,
            false,
            ppm,
        );
        checkbox(ui, &mut now.burst.sheet, "Sheet of Boron Carbide");
        if *now != before {
            self.restart();
        }
        section_label(ui, "VIEW");
        exact_slider(
            ui,
            "Tenfold a second",
            &mut now.speed,
            0.05..=2.0,
            true,
            short,
        );
        checkbox(ui, &mut now.burst.ways, "Ways of a Few");
        checkbox(ui, &mut now.burst.rays, "Gamma Rays");
        checkbox(ui, &mut now.again, "Go On by Itself");
    }

    fn facts(&self, now: &Choices) -> Facts {
        let Some(run) = &self.run else {
            return vec![];
        };
        let count = run.count as f64;
        let share = |part: u64| format!("{:.1}%", 100.0 * part as f64 / count);
        let mut facts = vec![
            ("Since the burst", moment(run.crowd.time)),
            ("They are", self.state().to_owned()),
            ("Left", many(run.crowd.ones.len() as f64)),
        ];
        if let Some(middle) = run.middle {
            facts.push(("Half have less than", tiny(middle)));
            facts.push(("Far from the start", format!("{:.1} cm", 100.0 * run.far)));
        }
        facts.push(("Hits for each", format!("{:.1}", run.hits as f64 / count)));
        facts.push(("Caught by hydrogen", share(run.ends[0])));
        if now.burst.boron > 0.0 || now.burst.sheet {
            facts.push(("Caught by boron", share(run.ends[1])));
        }
        facts.push(("Life in this water", moment(run.life)));
        if run.indium[0] > 0.0 && !now.burst.beam && self.clock > 4.5 {
            let age = 1e4 * run.indium[1] / run.indium[0] / 6.0;
            facts.push(("Age at 1.46 eV", format!("{age:.1} cm²")));
            if now.energy == 0.0 && now.burst.boron == 0.0 && !now.burst.sheet {
                facts.push(("Measured in 1960", "27.3 ± 0.9 cm²".to_owned()));
            }
        }
        facts
    }

    fn note(&self, now: &Choices) -> String {
        let clock = short(now.speed);
        format!(
            "Real: ways, energies, times, where each is caught. For the eye: the clock (tenfold {clock} times a \
             second), and colours: fast ones are white, slow ones red, gamma rays from hydrogen green, from \
             boron violet."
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
        if self.run.is_none() {
            let mut run = Run::new(now, self.flat)?;
            run.pass(now, self.flat, self.time());
            self.run = Some(run);
        }
        let Some(run) = &self.run else {
            return Ok(());
        };
        let time = run.crowd.time;
        let mut tracks = outlines(now, self.flat);
        // Many of them are as bright together as a few.
        let bright = (0.26 * (30_000.0 / run.count as f64).sqrt()).clamp(0.1, 1.0) as f32;
        tracks.extend(run.crowd.ones.iter().map(|one| {
            let colour = heat(one.energy()).map(|v| v * bright);
            let from = one.at(time - TAIL * time);
            Track::still(small(from), small(one.at(time)), 1.7, colour)
        }));
        for flash in &run.flashes {
            let fade = (1.0 - (time - flash.time) / (FLASH * time)).clamp(0.0, 1.0) as f32;
            let colour = if flash.boron {
                [0.62, 0.22, 1.0]
            } else {
                [0.18, 1.0, 0.42]
            };
            let lit = colour.map(|v| 1.5 * v * fade * fade);
            tracks.push(Track::still(flash.at, flash.at, 1.2 + 1.3 * fade, lit));
            if now.burst.rays {
                let ray = colour.map(|v| 0.10 * v * fade * fade);
                tracks.push(Track::still(flash.at, flash.ray, 1.0, ray));
            }
        }
        if now.burst.ways {
            tracks.extend(&run.lines);
            let few = few(self.flat);
            tracks.extend(
                run.crowd
                    .ones
                    .iter()
                    .take_while(|one| one.number < few)
                    .map(|one| line(&one.hop)),
            );
        }
        let part = Part {
            camera: &view.camera,
            place: self.place(),
            corner: [0.0; 2],
            size: [1.0; 2],
            tracks: &tracks,
            ways: None,
            sensors: None,
            style: FlightStyle {
                time: time as f32,
                tail: 1.0,
                width: 1.0,
                bright: 1.0,
                colours: SensorColours::Time,
                times: [0.0, 1.0],
                most: 1.0,
                halo: 0.0,
                dark: 0.0,
                grow: 0.0,
            },
        };
        let renderer = self
            .renderer
            .get_or_insert_with(|| FlightRenderer::new(target.gpu, target.format));
        let picture = Picture {
            view: target.view,
            width: canvas.width,
            height: canvas.height,
        };
        renderer.encode(target.gpu, target.encoder, picture, 1.0, &[part]);
        Ok(())
    }

    fn dump(&self, out: &mut String) {
        // Writing to a String cannot fail.
        let _ = writeln!(out, "time: {:.6} ns", self.time());
        if let Some(run) = &self.run {
            let _ = writeln!(out, "hits: {}, ends: {:?}", run.hits, run.ends);
            let _ = writeln!(out, "pieces of ways: {}", run.lines.len());
            for one in run.crowd.ones.iter().take(3) {
                let _ = writeln!(out, "{}: {:.9?} m", one.number, one.at(run.crowd.time));
            }
        }
    }
}

/// An energy \[MeV\] for the user, down to those of slow neutrons.
fn tiny(value: f64) -> String {
    if value < 1e-7 {
        format!("{:.1} meV", value * 1e9)
    } else {
        energy(value)
    }
}

/// Circles around the start, and the sheet.
fn outlines(now: &Choices, flat: bool) -> Vec<Track> {
    const PIECES: u32 = 96;
    let grey = [0.035, 0.05, 0.075];
    let [x, y, z] = now.start;
    let round = |far: u32| {
        (0..PIECES).map(move |i| {
            let [a, b] = [i, i + 1].map(|i| {
                let (sin, cos) = libm::sincos(TAU * f64::from(i) / f64::from(PIECES));
                let far = 0.01 * f64::from(far);
                small([x + far * cos, y + far * sin, z])
            });
            Track::still(a, b, 1.0, grey)
        })
    };
    let mut lines: Vec<Track> = CIRCLES.into_iter().flat_map(round).collect();
    if now.burst.sheet {
        let [x, y, z] = SHEET_HALF;
        let grey = [0.16, 0.19, 0.25];
        for side in [-1.0, 1.0] {
            let x = SHEET + side * x;
            let z = if flat { 0.0 } else { z };
            let corners = [[x, -y, -z], [x, y, -z], [x, y, z], [x, -y, z]].map(small);
            for i in 0..if flat { 1 } else { 4 } {
                lines.push(Track::still(corners[i], corners[(i + 1) % 4], 1.0, grey));
            }
        }
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::studio::radiation::scenes::PLAIN;

    /// The burst ends as it should, without any picture.
    #[test]
    fn a_burst_cools_down_and_is_caught() {
        for flat in [false, true] {
            let mut now = PLAIN;
            now.burst.count = 4000;
            now.energy = 0.0;
            let mut run = Run::new(&now, flat).unwrap();
            run.pass(&now, flat, 1.0);
            // Fast ones break some oxygen.
            println!("{} left after 1 ns", run.crowd.ones.len());
            assert!(run.crowd.ones.len() > 3950);
            assert!(run.middle.unwrap() > 1.0);
            run.pass(&now, flat, 5e4);
            let middle = run.middle.unwrap();
            println!("flat {flat}: half have less than {}", tiny(middle));
            assert!((2.0e-8..3.5e-8).contains(&middle));
            run.pass(&now, flat, 3e6);
            let ends: u64 = run.ends.iter().sum();
            println!("{:?} of 4000, {} hits", run.ends, run.hits);
            assert_eq!(ends + run.crowd.ones.len() as u64, 4000);
            assert!(run.ends[0] > 3800 && run.crowd.ones.len() < 5);
        }
    }

    #[test]
    fn colours_go_from_white_to_red() {
        let [fast, slow] = [2.0, 0.025e-6].map(heat);
        assert!(fast[2] > 0.9 && slow[0] > 0.6 && slow[2] < 0.05);
        assert_eq!(heat(0.0), heat(1e-9));
    }
}
