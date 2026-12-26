//! How a slice comes out of rows of shadows, with discs that can be moved.

use std::fmt::Write as _;

use anyhow::Result;
use egui::{Color32, FontId, Painter, Pos2, Rect, Shape, Stroke};
use ferron_core::glam::Vec3;
use ferron_gpu::{Later, wgpu};
use ferron_radiation::{Body, Channel, Kernel, Matter, Scanner, ScannerSettings, Space};
use ferron_view::camera::Picture;
use ferron_view::films::{Film, FilmRenderer, Tone};

use super::film::{dose, times};
use super::plot::{Plot, fitted, left_side, title};
use super::scanner::{FAR, rates, scanner_controls, scanner_light};
use super::{Choices, Facts, Show, many};
use crate::studio::simulation::{Canvas, Target};
use crate::studio::view::{Hand, View};

/// Pictures on a turn, and the most in one frame.
const TURN: u32 = 720;
const TOGETHER: u32 = 16;

/// From side to side \[m\], of the slice and of the round plate that the discs are in.
const WIDE: f64 = 0.24;
const PLATE: f64 = 0.1;

/// A disc in the plate.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Disc {
    matter: usize,
    at: [f64; 2],
    radius: f64,
}

/// Water is around them.
const DISCS: [Disc; 6] = [
    disc(2, [0.055, 0.0], 0.018),
    disc(3, [0.017, 0.052], 0.018),
    disc(4, [-0.044, 0.032], 0.012),
    disc(5, [-0.044, -0.032], 0.018),
    disc(6, [0.017, -0.052], 0.018),
    disc(2, [0.0, 0.0], 0.006),
];

const fn disc(matter: usize, at: [f64; 2], radius: f64) -> Disc {
    Disc { matter, at, radius }
}

/// Names of the matters, short enough for a disc.
const NAMES: [&str; 7] = ["Air", "Water", "Bone", "Fat", "Aluminium", "Tissue", "Air"];

type Key = ([u64; 3], u32, Kernel, [bool; 3], [Disc; 6]);

struct Stage {
    key: Key,
    scanner: Scanner,
    films: FilmRenderer,
    /// Every row of shadows so far, one below the other.
    rows: wgpu::Buffer,
    later: Later<f32>,
    /// The slice, and how many pictures it is made of.
    slice: Option<(u32, Vec<f32>)>,
    /// What came with the slice that is on its way.
    asked: u32,
    rates: Vec<f64>,
    photons: f64,
}

/// A slice of water with discs of other things in it.
pub struct Slice {
    discs: [Disc; 6],
    stage: Option<Stage>,
    /// How far around it is, up to 1.
    turned: f64,
}

impl Slice {
    pub fn new() -> Self {
        Self {
            discs: DISCS,
            stage: None,
            turned: 0.0,
        }
    }

    fn space(&self) -> Result<Space> {
        let matters = vec![
            Matter::air(0.001_205),
            Matter::water(),
            Matter::bone(),
            Matter::fat(),
            Matter::aluminium(),
            Matter::soft_tissue(),
            Matter::air(0.001_205),
        ];
        let mut bodies = vec![Body::ball(0, 3.0), Body::tube(1, PLATE, 0.1)];
        for disc in &self.discs {
            let [x, y] = disc.at;
            bodies.push(Body::tube(disc.matter, disc.radius, 0.1).at([x, y, 0.0]));
        }
        Ok(Space::new(matters, bodies)?.flat())
    }

    fn make(&self, now: &Choices, target: &Target<'_>, key: Key) -> Result<Stage> {
        let gpu = target.gpu;
        let space = self.space()?;
        let one = scanner_light(now)?;
        let cell = WIDE / f64::from(now.cells);
        let larger = (FAR[0] + FAR[1]) / FAR[0];
        let panel = [1.12 * 2.0 * PLATE * larger, 1e-3];
        let columns = (panel[0] / (cell * larger)) as u32;
        // As high as wide.
        let pixel = panel[0] / f64::from(columns);
        let photons = now.dose * 1e-6 / dose(&one) * pixel * pixel;
        let settings = ScannerSettings {
            distances: FAR,
            panel,
            pixels: [columns, 1],
            turn: TURN,
            views: TOGETHER,
            cells: [now.cells, now.cells, 1],
            cell,
            kernel: now.kernel,
            water: now.water,
            samples: 1,
            spot: 0.0,
            noise: now.noise,
            seed: now.seed,
        };
        Ok(Stage {
            key,
            scanner: Scanner::new(
                gpu,
                &space,
                &times(&one, photons),
                &Channel::plate(),
                settings,
            )?,
            films: FilmRenderer::new(gpu, target.format),
            rows: gpu.storage_buffer("rows of shadows", columns * TURN),
            later: Later::new(),
            slice: None,
            asked: 0,
            rates: rates(&space, &one),
            photons,
        })
    }

    /// The mean and the spread of the cells well within a circle, for a whole turn.
    fn mean(&self, [x, y]: [f64; 2], radius: f64) -> Option<[f64; 2]> {
        let stage = self.stage.as_ref()?;
        let (done, slice) = stage.slice.as_ref()?;
        let settings = stage.scanner.settings();
        let count = settings.cells[0] as usize;
        let place = |i: usize| (i as f64 - 0.5 * (count as f64 - 1.0)) * settings.cell;
        let own = slice.iter().enumerate().filter(|(i, _)| {
            let [a, b] = [place(i % count) - x, place(i / count) - y];
            a * a + b * b < radius * radius
        });
        let (mut sum, mut square, mut all) = (0.0, 0.0, 0.0);
        for (_, v) in own {
            let v = f64::from(*v) * f64::from(TURN) / f64::from(*done);
            sum += v;
            square += v * v;
            all += 1.0;
        }
        let mean = sum / f64::max(all, 1.0);
        let spread = (square / f64::max(all, 1.0) - mean * mean).max(0.0).sqrt();
        (all > 0.0).then_some([mean, spread])
    }

    fn on_canvas(view: &View, canvas: &Canvas, [x, y]: [f64; 2]) -> Option<Pos2> {
        view.on_canvas(canvas, Vec3::new(x as f32, y as f32, 0.0))
    }
}

impl Show for Slice {
    fn restart(&mut self) {
        self.turned = 0.0;
        if let Some(stage) = &mut self.stage {
            // Another scan begins with the next picture.
            stage.key.1 = 0;
        }
    }

    fn step(&mut self, now: &mut Choices, dt: f64) {
        self.turned = (self.turned + dt / now.turn).min(1.0);
    }

    /// Take a disc somewhere else in the plate.
    fn aim(&mut self, _now: &mut Choices, [from, to]: [Hand; 2]) -> bool {
        let [from, to] = [from, to].map(|hand| [hand.at.x, hand.at.y].map(f64::from));
        let away = |a: [f64; 2], b: [f64; 2]| libm::hypot(a[0] - b[0], a[1] - b[1]);
        let taken = self
            .discs
            .iter_mut()
            .rev()
            .find(|d| away(d.at, from) < d.radius);
        let Some(disc) = taken else {
            return false;
        };
        let at = [0, 1].map(|i| disc.at[i] + to[i] - from[i]);
        let far = away(at, [0.0; 2]);
        let most = PLATE - disc.radius - 0.002;
        let back = if far > most { most / far } else { 1.0 };
        disc.at = at.map(|v| v * back);
        self.turned = 0.0;
        // It is another scan without another seed.
        false
    }

    fn paint(&self, _now: &Choices, painter: &Painter, canvas: &Canvas, view: &View) {
        let Some(stage) = &self.stage else {
            return;
        };
        let settings = stage.scanner.settings();
        let size = [canvas.width, canvas.height];
        let columns = settings.pixels[0];
        let rows = fitted(left_side(size, 0), [columns as f32, 0.55 * columns as f32]);
        title(
            painter,
            rows,
            "One row of shadows for each angle, from top to bottom",
        );

        // The tube and the panel, as they stand now.
        let done = stage.scanner.done().max(1);
        let beam = stage.scanner.view(done - 1);
        let flat = |v: [f64; 3]| Self::on_canvas(view, canvas, [v[0], v[1]]);
        let ends = [-0.5, 0.5].map(|x| flat(beam.pixel([1, 1], [x, 0.0])));
        if let (Some(tube), [Some(a), Some(b)]) = (flat(beam.source), ends)
            && done < TURN
        {
            let faint = Color32::from_rgba_unmultiplied(110, 160, 255, 14);
            painter.add(Shape::convex_polygon(vec![tube, a, b], faint, Stroke::NONE));
            let line = Stroke::new(1.0, Color32::from_rgba_unmultiplied(120, 170, 255, 80));
            painter.line_segment([tube, a], line);
            painter.line_segment([tube, b], line);
            painter.line_segment([a, b], Stroke::new(4.0, Color32::from_rgb(120, 140, 175)));
            painter.circle_filled(tube, 6.0, Color32::from_rgb(255, 185, 90));
        }

        // What was measured in each disc.
        let font = FontId::proportional(10.5);
        let whole = stage.slice.as_ref().is_some_and(|slice| slice.0 == TURN);
        for disc in self.discs.iter().filter(|_| whole) {
            let below = [disc.at[0], disc.at[1] - disc.radius - 0.002];
            if disc.radius < 0.01 {
                continue;
            }
            if let (Some([mean, _]), Some(at)) = (
                self.mean(disc.at, 0.6 * disc.radius),
                Self::on_canvas(view, canvas, below),
            ) {
                let real = stage.rates[disc.matter];
                let text = format!("{} {mean:.1}\nreally {real:.1}", NAMES[disc.matter]);
                let white = Color32::from_rgb(236, 240, 248);
                let layout = painter.layout_no_wrap(text, font.clone(), white);
                let ground = Rect::from_min_size(
                    Pos2::new(at.x - 0.5 * layout.size().x, at.y + 2.0),
                    layout.size(),
                );
                let dark = Color32::from_rgba_unmultiplied(8, 10, 16, 150);
                painter.rect_filled(ground.expand(3.0), 3.0, dark);
                painter.galley(ground.min, layout, white);
            }
        }

        // The numbers along the middle.
        if let Some((done, slice)) = &stage.slice {
            let count = settings.cells[0] as usize;
            let end = 0.5 * WIDE;
            let top = 1.25 * stage.rates[2];
            let plot = Plot::new(size, 1, [-end, end], top);
            let places = [-0.1, 0.0, 0.1].map(|x| (x, format!("{:.0} cm", x * 100.0)));
            let name = "What a metre stops, along the middle: measured, and really (orange)";
            plot.frame(painter, name, &places);
            let place = |i: usize| (i as f64 - 0.5 * (count as f64 - 1.0)) * settings.cell;
            let more = f64::from(TURN) / f64::from(*done);
            let row = &slice[count / 2 * count..][..count];
            let blue = Color32::from_rgb(110, 165, 245);
            let values = row.iter().enumerate();
            let values = values.map(|(i, v)| [place(i), f64::from(*v).max(0.0) * more]);
            plot.curve(painter, values, blue);
            let real = |x: f64| {
                let inside = |d: &&Disc| libm::hypot(d.at[0] - x, d.at[1]) < d.radius;
                match self.discs.iter().rev().find(inside) {
                    Some(disc) => stage.rates[disc.matter],
                    None if x.abs() < PLATE => stage.rates[1],
                    None => 0.0,
                }
            };
            let orange = Color32::from_rgb(255, 170, 80);
            let steps = (0..count).map(|i| [place(i), real(place(i))]);
            plot.curve(painter, steps, orange);
        }
    }

    fn controls(&mut self, now: &mut Choices, ui: &mut egui::Ui) {
        scanner_controls(now, ui);
        if ui.button("Discs Back").clicked() {
            self.discs = DISCS;
        }
    }

    fn facts(&self, _now: &Choices) -> Facts {
        let Some(stage) = &self.stage else {
            return vec![];
        };
        let settings = stage.scanner.settings();
        let done = stage.scanner.done();
        let mut facts = vec![
            ("Rows of shadows", format!("{done} of {TURN}")),
            ("Photons on an open pixel", many(stage.photons)),
        ];
        let water = stage.rates[1];
        // Between the discs, near the middle and near the edge.
        if let (Some([middle, noise]), Some([edge, _])) = (
            self.mean([0.0, 0.017], 0.008),
            self.mean([0.0, -0.091], 0.005),
        ) && done == TURN
        {
            facts.push(("Water near the middle", format!("{middle:.2} 1/m")));
            facts.push(("Water near the edge", format!("{edge:.2} 1/m")));
            facts.push(("Really", format!("{water:.2} 1/m")));
            facts.push(("Noise", format!("{:.1}%", 100.0 * noise / water)));
        }
        facts.push(("A cell is wide", format!("{:.2} mm", settings.cell * 1e3)));
        facts
    }

    fn note(&self, now: &Choices) -> String {
        let light = match (now.all_energies, now.water) {
            (false, _) => "light of one energy, as in few machines",
            (true, true) => {
                "a tube with all its energies, taken for what water makes of them, so bone and \
                 aluminium come out low"
            }
            (true, false) => {
                "a tube with all its energies. Its soft light is gone in the middle, which looks \
                 too thin"
            }
        };
        format!(
            "Real: rows of shadows, the noise of photons, {light}, and the sharpening that makes a \
             slice from shadows (Ramachandran and Lakshminarayanan 1971). For the eye: grey, and a \
             machine that turns slowly."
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
        let key = (
            [now.energy, now.dose, f64::from(now.seed)].map(f64::to_bits),
            now.cells,
            now.kernel,
            [now.noise, now.water, now.all_energies],
            self.discs,
        );
        if self.stage.as_ref().is_none_or(|stage| stage.key != key) {
            self.stage = Some(self.make(now, &target, key)?);
            self.turned = 0.0;
        }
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
        let wanted = (libm::ceil(self.turned * f64::from(TURN)) as u32).clamp(1, TURN);
        let before = stage.scanner.done();
        let columns = stage.scanner.settings().pixels[0];
        if wanted > before && moving {
            let count = stage.scanner.encode(gpu, encoder, wanted - before);
            let row = u64::from(columns) * 4;
            encoder.copy_buffer_to_buffer(
                stage.scanner.xrays().picture(),
                0,
                &stage.rows,
                u64::from(before) * row,
                u64::from(count) * row,
            );
        }
        let done = stage.scanner.done().max(1);
        let cells = stage.scanner.settings().cells[0];
        if let Some(slice) = stage.later.take(gpu, patient)? {
            stage.slice = Some((stage.asked, slice));
        }
        if stage.slice.as_ref().is_none_or(|slice| slice.0 != done) {
            let all = (cells * cells) as usize;
            let volume = stage.scanner.volume();
            if stage.later.encode(gpu, encoder, volume, 0, all) {
                stage.asked = done;
            }
        }

        let part = done as f32 / TURN as f32;
        let size = [canvas.width, canvas.height];
        let whole = size.map(|v| v as f32);
        let half = 0.5 * WIDE;
        let corners = [[-half, half], [half, -half]].map(|at| Self::on_canvas(view, canvas, at));
        let mut films = vec![];
        let film = |place: Rect| {
            let corner = [place.min.x / whole[0], place.min.y / whole[1]];
            (
                corner,
                [place.width() / whole[0], place.height() / whole[1]],
            )
        };
        if let [Some(a), Some(b)] = corners {
            let (corner, span) = film(Rect::from_min_max(a, b));
            films.push(Film {
                values: stage.scanner.volume(),
                // y goes up, so begin with the last row. Numbers wrap around.
                first: cells * (cells - 1),
                steps: [1, cells.wrapping_neg()],
                size: [cells; 2],
                corner,
                span,
                tone: Tone::Value,
                window: [8.0 * part, 60.0 * part],
            });
        }
        let place = fitted(left_side(size, 0), [columns as f32, 0.55 * columns as f32]);
        // As many rows as there are.
        let (corner, [across, down]) = film(place);
        films.push(Film {
            values: &stage.rows,
            first: 0,
            steps: [1, columns],
            size: [columns, done],
            corner,
            span: [across, down * part],
            tone: Tone::Light,
            window: [0.0, 5.5],
        });
        stage.films.encode(
            gpu,
            encoder,
            Picture {
                view: picture,
                width: canvas.width,
                height: canvas.height,
            },
            Some([0.0035, 0.004, 0.0055]),
            &films,
        );
        Ok(())
    }

    fn dump(&self, out: &mut String) {
        for disc in &self.discs {
            // Writing to a String cannot fail.
            let _ = write!(
                out,
                "{} at {:.4} {:.4}",
                NAMES[disc.matter], disc.at[0], disc.at[1]
            );
            if let Some([mean, _]) = self.mean(disc.at, 0.6 * disc.radius) {
                let _ = write!(out, ": {mean:.1} 1/m");
            }
            let _ = writeln!(out);
        }
    }
}
