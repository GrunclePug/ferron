//! A screen at the end of a flat world: dots that particles made on it, and how many there were
//! along it.

use egui::Color32;
use ferron_core::glam::Vec3;

use super::{KNOWN, MEASURED, Mark, Plot};

/// How many dots show.
const DOTS: usize = 6000;
/// Parts of the screen that are counted on their own.
pub const BINS: usize = 124;

/// What is behind the screen: the background.
const BEHIND: Color32 = Color32::from_rgb(18, 22, 31);

const DOT: Color32 = Color32::from_rgb(205, 232, 255);

/// The dots on a screen, and their number for each part of it.
pub struct Strip {
    /// The lowest and the highest place along the screen.
    ends: [f64; 2],
    /// The last dots: where along the screen, and across it from 0 to 1.
    dots: Vec<[f32; 2]>,
    next: usize,
    pub bins: Vec<u64>,
    pub count: u64,
}

impl Strip {
    pub fn new(ends: [f64; 2]) -> Self {
        Self {
            ends,
            dots: vec![],
            next: 0,
            bins: vec![0; BINS],
            count: 0,
        }
    }

    pub fn clear(&mut self) {
        *self = Self::new(self.ends);
    }

    /// Which part a place is in.
    pub fn bin(&self, at: f64) -> Option<usize> {
        let [low, high] = self.ends;
        let part = (at - low) / (high - low);
        (0.0..1.0)
            .contains(&part)
            .then_some((part * BINS as f64) as usize)
    }

    /// The middle of a part.
    pub fn place(&self, bin: usize) -> f64 {
        let [low, high] = self.ends;
        low + (high - low) * (bin as f64 + 0.5) / BINS as f64
    }

    /// One more dot.
    pub fn add(&mut self, at: f64, across: f32) {
        self.count += 1;
        if let Some(bin) = self.bin(at) {
            self.bins[bin] += 1;
        }
        let dot = [at as f32, across];
        if self.dots.len() < DOTS {
            self.dots.push(dot);
        } else {
            self.dots[self.next] = dot;
            self.next = (self.next + 1) % DOTS;
        }
    }

    /// The screen at `x` from below, with the chances for all parts next to it.
    pub fn marks(&self, x: f32, chances: &[f64]) -> Vec<Mark> {
        let [low, high] = self.ends.map(|end| end as f32);
        // Everything is as wide as fits to its height.
        let unit = 0.129 * (high - low);
        let white = Color32::from_rgb(226, 234, 246);
        let mut marks = vec![];
        // The wave ends at the screen, even if the grid doesn't.
        let ends = [low - 40.0 * unit, high + 40.0 * unit];
        let [from, to] = [0, 1].map(|i| Vec3::new(x + 40.0 * unit * i as f32, ends[i], 0.0));
        marks.push(Mark::Sheet(from, to, BEHIND));
        for x in [x, x + unit] {
            let line = [low, high].map(|y| Vec3::new(x, y, 0.0)).to_vec();
            marks.push(Mark::Line(line, 1.0, Color32::from_gray(90)));
        }
        let dots = self.dots.iter();
        let dots = dots.map(|[y, across]| Vec3::new(x + unit * (0.05 + 0.9 * across), *y, 0.0));
        marks.push(Mark::Dots(dots.collect(), 1.1, DOT));
        // How many came, beside how many should have.
        let most = chances.iter().copied().fold(1e-12, f64::max);
        let curve = |part: &dyn Fn(usize) -> f64| {
            let point = |bin: usize| {
                let along = 1.1 + (1.5 * part(bin) / most) as f32;
                Vec3::new(x + unit * along, self.place(bin) as f32, 0.0)
            };
            (0..BINS).map(point).collect()
        };
        if self.count >= 1500 {
            let of = self.count as f64;
            let counted = curve(&|bin| self.bins[bin] as f64 / of);
            marks.push(Mark::Line(counted, 1.0, MEASURED));
        }
        if !chances.is_empty() {
            marks.push(Mark::Line(curve(&|bin| chances[bin]), 1.5, KNOWN));
        }
        for (at, text) in [(0.5, "Screen"), (1.9, "Dots and chances")] {
            let below = Vec3::new(x + at * unit, low - 0.03 * (high - low), 0.0);
            marks.push(Mark::Label(below, text.to_owned(), white));
        }
        marks
    }

    /// Bars for the dots, and a curve for the chances. `size` is by what to divide what is in a
    /// part, if they aren't all as large.
    pub fn plot(&self, title: &str, chances: &[f64], size: impl Fn(f64) -> f64) -> Plot {
        let line = |value: &dyn Fn(usize) -> f64| -> Vec<[f32; 2]> {
            let point = |bin: usize| {
                let at = self.place(bin);
                [at as f32, (value(bin) / size(at)) as f32]
            };
            (0..BINS).map(point).collect()
        };
        let of = self.count.max(1) as f64;
        let bars = line(&|bin| self.bins[bin] as f64 / of);
        let mut plot = Plot {
            title: title.to_owned(),
            bars: (bars, (self.place(1) - self.place(0)) as f32),
            ..Plot::default()
        };
        if !chances.is_empty() {
            let curve = line(&|bin| chances[bin]);
            let top = curve.iter().map(|[_, y]| *y).fold(0.0, f32::max);
            plot.curves.push((curve, KNOWN));
            plot.range = Some([0.0, 1.35 * top.max(1e-9)]);
        }
        plot
    }
}
