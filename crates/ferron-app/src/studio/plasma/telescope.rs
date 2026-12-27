//! Radio pictures of the gas around a hole while it moves, as at Sgr A*.

use anyhow::{Context, Result};
use egui::{Align2, Color32, FontId, Painter, Pos2, Rect, Stroke, Vec2};
use ferron_blackhole::cells::{CellGrid, Plasma as Worth};
use ferron_blackhole::gas::Radio;
use ferron_blackhole::gas_tracer::{CellSource, Eye, GasKind, GasTracer, GasView, Kind, Source};
use ferron_blackhole::radio_screen::{Drawing, Lines, RadioScreen};
use ferron_blackhole::rays::Kerr;
use ferron_blackhole::sources::SGR_A;
use ferron_blackhole::telescope::{Picture, Summary};
use ferron_gpu::{GpuContext, Later};
use ferron_plasma::{CellWriter, Plasma, World};

use super::Choices;
use super::scenes::{BEAM, DENSITY, TILT};
use crate::studio::simulation::{Canvas, Target};

/// The most pixels of a side of the large picture, which gets stretched where there is more room.
const LARGE: u32 = 640;
/// Pixels of a side of the small picture that is measured.
const SMALL: u32 = 96;
/// Width of the picture in millionths of a second of arc.
const FIELD: f64 = 170.0;
/// The Event Horizon Telescope saw Sgr A* at this frequency.
const FREQUENCY: f64 = 230e9;

/// Gas that all of its light sees at the same time: light from the far side would need gas from
/// before.
const KIND: Kind = Kind {
    gas: GasKind::Cells,
    polarised: true,
    faraday: true,
    blobs: false,
    frozen: true,
    fine: false,
};

/// What the small picture has in it.
#[derive(Debug, Clone, Copy)]
pub struct Seen {
    pub summary: Summary,
    /// All light in Jy.
    pub light: f64,
    /// Diameter of the ring in millionths of a second of arc.
    pub ring: f64,
    /// The most light in a pixel through the beam, and the most that swings along a line.
    most: f64,
    longest: f64,
}

/// What shows gas as a telescope sees it.
pub struct Telescope {
    writer: CellWriter,
    cells: wgpu::Buffer,
    grid: CellGrid,
    spin: f64,
    /// For the picture, and for the numbers.
    tracers: Option<[GasTracer; 2]>,
    screen: Option<RadioScreen>,
    small: Later<[f32; 4]>,
    /// What the light of the small picture on its way was made for.
    asked: Option<(f64, f64)>,
    /// What the pictures were made for.
    drawn: Option<(f64, Choices)>,
    pub seen: Option<Seen>,
    /// The light by the time.
    pub light: Vec<[f64; 2]>,
}

/// Where the picture goes, and where the gas is next to it, in pixels: the side, and their upper
/// left corners.
pub fn places(canvas: &Canvas) -> (u32, [[u32; 2]; 2]) {
    // The panel covers the right side of a wide canvas.
    let wide = canvas.width >= 900;
    let free = canvas.width - if wide { 306 } else { 0 };
    let gap = if wide { 14 } else { 4 };
    let around = if wide { 150 } else { 8 };
    let side = (free.saturating_sub(3 * gap) / 2)
        .min(canvas.height.saturating_sub(around))
        .max(16);
    let left = free.saturating_sub(2 * side + gap) / 2;
    let top = canvas.height.saturating_sub(side) / 2;
    (side, [[left, top], [left + side + gap, top]])
}

impl Telescope {
    pub fn new(gpu: &GpuContext, plasma: &Plasma) -> Self {
        let World::Hole(hole) = plasma.settings().world else {
            unreachable!("only scenes with a hole have a telescope");
        };
        let grid = CellGrid {
            inner: hole.inner,
            outer: hole.outer,
            counts: hole.cells,
            squeeze: hole.squeeze,
        };
        // 32 bytes for each cell.
        let cells = gpu.storage_buffer("plasma cells", 8 * grid.len() as u32);
        Self {
            writer: CellWriter::new(gpu, plasma, &cells),
            cells,
            grid,
            spin: hole.spin,
            tracers: None,
            screen: None,
            small: Later::new(),
            asked: None,
            drawn: None,
            seen: None,
            light: vec![],
        }
    }

    fn view<'a>(&'a self, now: &Choices, times: &'a [f64]) -> GasView<'a> {
        GasView {
            kerr: Kerr { spin: self.spin },
            eye: Eye::Afar {
                theta: f64::from(now.knobs[TILT]).to_radians(),
                phi: 0.0,
                width: FIELD / SGR_A.unit(),
                time: times[0],
                roll: 0.0,
            },
            gas: Source::Cells(CellSource {
                grid: self.grid,
                plasma: Worth {
                    density: 1e-17 * f64::from(now.knobs[DENSITY]),
                    ratios: [1.0, 40.0],
                    most_magnetic: 1.0,
                },
                buffer: &self.cells,
                times,
            }),
            blobs: &[],
            radio: Radio {
                suns: SGR_A.suns,
                frequency: FREQUENCY,
                faraday: true,
            },
            reach: self.grid.outer.min(50.0),
            fineness: 1.0,
        }
    }

    /// Take the numbers that have come back.
    pub fn listen(&mut self, gpu: &GpuContext, patient: bool) -> Result<()> {
        let Some(light) = self.small.take(gpu, patient)? else {
            return Ok(());
        };
        let Some((time, beam)) = self.asked.take() else {
            return Ok(());
        };
        let picture = Picture {
            pixels: SMALL as usize,
            light: light.iter().map(|all| all.map(f64::from)).collect(),
        };
        let pixel = FIELD / f64::from(SMALL);
        // Of a pixel on the sky, in sr.
        let size = libm::pow((pixel * 1e-6 / 3600.0).to_radians(), 2.0);
        let summary = picture.summary();
        let blurred = if beam > 0.0 {
            picture.blurred(beam / pixel)
        } else {
            picture.clone()
        };
        let most = |of: fn(&[f64; 4]) -> f64| blurred.light.iter().map(of).fold(0.0, f64::max);
        let light = summary.total * size / 1e-23;
        self.seen = Some(Seen {
            summary,
            light,
            ring: picture.ring()[0] * pixel,
            most: most(|all| all[0]),
            longest: most(|all| libm::hypot(all[1], all[2])),
        });
        if self.light.last().is_none_or(|last| last[0] < time) {
            self.light.push([time, light]);
        }
        Ok(())
    }

    /// Draw the gas as it is now next to the picture that is already there.
    pub fn draw(
        &mut self,
        target: Target<'_>,
        canvas: &Canvas,
        plasma: &mut Plasma,
        time: f64,
        now: &Choices,
    ) -> Result<()> {
        let (gpu, encoder) = (target.gpu, target.encoder);
        let (room, [corner, _]) = places(canvas);
        let side = room.min(LARGE);
        if self.tracers.is_none() {
            let new = |side| GasTracer::new(gpu, side, side, KIND).context("set up the telescope");
            self.tracers = Some([new(side)?, new(SMALL)?]);
        }
        let mut tracers = self.tracers.take().expect("made above if missing");
        let fits = tracers[0].size() == [side; 2];
        tracers[0].resize(gpu, side, side)?;
        if self.drawn != Some((time, *now)) || !fits {
            self.writer.encode(gpu, encoder, plasma, 0);
            let times = [time];
            let view = self.view(now, &times);
            for tracer in &mut tracers {
                tracer.encode(gpu, encoder, &view, [None, None])?;
            }
            let pixels = (SMALL * SMALL) as usize;
            let light = tracers[1].light();
            if self.small.encode(gpu, encoder, light, 0, pixels) {
                self.asked = Some((time, f64::from(now.knobs[BEAM])));
            }
            self.drawn = Some((time, *now));
        }
        let screen = self
            .screen
            .get_or_insert_with(|| RadioScreen::new(gpu, target.format));
        let [most, longest] = self
            .seen
            .map_or([1.0; 2], |seen| [seen.most.max(1e-30), seen.longest]);
        let drawing = Drawing {
            size: [side; 2],
            at: corner,
            screen: [room; 2],
            clear: false,
            // Streaks make some places brighter.
            white: 1.25 * most,
            power: 1.0,
            beam: f64::from(now.knobs[BEAM]) * f64::from(side) / FIELD,
            lines: Lines::Streaks,
            apart: f64::from(side) / 26.0,
            longest,
        };
        screen.encode(gpu, encoder, tracers[0].light(), target.view, &drawing);
        self.tracers = Some(tracers);
        Ok(())
    }

    /// Write over the picture.
    pub fn label(&self, painter: &Painter, canvas: &Canvas, now: &Choices) {
        let ppp = painter.pixels_per_point();
        let (side, [[x, y], _]) = places(canvas);
        let corner = Pos2::new(x as f32, y as f32) / ppp;
        let square = Rect::from_min_size(corner, Vec2::splat(side as f32 / ppp));
        let edge = Stroke::new(1.0, Color32::from_rgb(26, 31, 41));
        painter.rect_stroke(square, 0.0, edge, egui::StrokeKind::Outside);
        let colour = Color32::from_rgb(196, 206, 222);
        let beam = now.knobs[BEAM];
        let text = if beam > 0.0 {
            format!("At 230 GHz, through a beam of {beam:.0} µas")
        } else {
            "At 230 GHz, sharp".to_owned()
        };
        let font = FontId::proportional(12.0);
        let at = square.min + Vec2::new(12.0, 10.0);
        painter.text(at, Align2::LEFT_TOP, text, font, colour);
        // A bar for the scale.
        let from = square.left_bottom() + Vec2::new(14.0, -14.0);
        let long = (20.0 / FIELD) as f32 * square.width();
        let white = Color32::from_rgb(220, 226, 236);
        let to = from + Vec2::new(long, 0.0);
        painter.line_segment([from, to], Stroke::new(2.0, white));
        let font = FontId::proportional(10.5);
        let above = from + Vec2::new(0.0, -5.0);
        painter.text(above, Align2::LEFT_BOTTOM, "20 µas", font, white);
    }
}
