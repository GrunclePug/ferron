//! What was measured while gas moved.

use egui::Color32;
use ferron_plasma::{Fall, Progress, State, Totals};

/// Most points that are kept of a curve. When there are more, neighbours are joined.
const MOST: usize = 1200;

/// What to make of a row of cells.
pub type Follow = fn(&[State<f32>]) -> f64;

/// Curves for the panel, some in each box, with a title for each.
pub type Plots = Vec<(&'static str, Vec<Curve>)>;

/// A curve for the panel.
#[derive(Debug, Clone, PartialEq)]
pub struct Curve {
    pub name: &'static str,
    pub points: Vec<[f32; 2]>,
    pub colour: Color32,
}

/// The numbers of a run through its time.
#[derive(Debug, Clone)]
pub struct Story {
    progress: Progress,
    /// What there was at the start.
    pub first: Totals,
    /// What there was, and when.
    pub samples: Vec<(f64, Totals)>,
    /// What fell into the hole.
    pub falls: Vec<Fall>,
    /// The number that the scene follows along a row of cells, by the time.
    pub followed: Vec<[f64; 2]>,
}

/// Two falls as one.
fn joined(a: &Fall, b: &Fall) -> Fall {
    let step = a.step + b.step;
    let mean = |of: fn(&Fall) -> f64| (of(a) * a.step + of(b) * b.step) / step;
    Fall {
        time: b.time,
        step,
        mass: mean(|fall| fall.mass),
        energy: mean(|fall| fall.energy),
        momentum: mean(|fall| fall.momentum),
        field: mean(|fall| fall.field),
    }
}

/// Every second one of them, if there are many.
fn thin<T: Copy>(points: &mut Vec<T>) {
    if points.len() > MOST {
        let last = points.len() - 1;
        let mut index = 0;
        points.retain(|_| {
            index += 1;
            // The newest one stays.
            (last + 1 - index).is_multiple_of(2)
        });
    }
}

impl Story {
    pub fn new(progress: Progress, first: Totals) -> Self {
        Self {
            progress,
            first,
            samples: vec![(progress.time, first)],
            falls: vec![],
            followed: vec![],
        }
    }

    /// How much time has passed.
    pub fn time(&self) -> f64 {
        self.progress.time
    }

    /// How long the last step was.
    pub fn step(&self) -> f64 {
        self.progress.step
    }

    pub fn add(&mut self, progress: Progress, totals: Totals, followed: Option<f64>) {
        // Nothing new while it stands still.
        if progress.time > self.progress.time {
            self.samples.push((progress.time, totals));
            thin(&mut self.samples);
            if let Some(followed) = followed {
                self.followed.push([progress.time, followed]);
                thin(&mut self.followed);
            }
        }
        self.progress = progress;
    }

    /// Add those that are new, from a list that goes a while back.
    pub fn add_falls(&mut self, falls: &[Fall]) {
        let last = self.falls.last().map_or(0.0, |fall| fall.time);
        self.falls
            .extend(falls.iter().filter(|fall| fall.time > last));
        while self.falls.len() > MOST {
            self.falls = self
                .falls
                .chunks(2)
                .map(|pair| match pair {
                    [a, b] => joined(a, b),
                    _ => pair[0],
                })
                .collect();
        }
    }

    pub fn last(&self) -> Totals {
        self.samples.last().map_or(self.first, |(_, last)| *last)
    }

    /// The mean of what fell in during the last `long`.
    pub fn fall(&self, long: f64) -> Option<Fall> {
        let from = self.falls.last()?.time - long;
        let some = self.falls.iter().filter(|fall| fall.time > from);
        some.copied().reduce(|a, b| joined(&a, &b))
    }

    /// How fast the followed number has changed during the last `long`: the slope of the line that
    /// fits best.
    pub fn slope(&self, long: f64) -> Option<f64> {
        let from = self.followed.last()?[0] - long;
        slope(self.followed.iter().copied().filter(|at| at[0] > from))
    }

    pub fn curve(&self, of: impl Fn(&Totals) -> f64) -> Vec<[f32; 2]> {
        let points = self.samples.iter();
        points
            .map(|(time, totals)| [*time as f32, of(totals) as f32])
            .collect()
    }

    pub fn fallen(&self, of: impl Fn(&Fall) -> f64) -> Vec<[f32; 2]> {
        let points = self.falls.iter();
        points
            .map(|fall| [fall.time as f32, of(fall) as f32])
            .collect()
    }
}

/// The slope of the line that fits points best.
pub fn slope(points: impl Iterator<Item = [f64; 2]> + Clone) -> Option<f64> {
    let count = points.clone().count();
    if count < 3 {
        return None;
    }
    let mean = |axis: usize| points.clone().map(|at| at[axis]).sum::<f64>() / count as f64;
    let [x, y] = [mean(0), mean(1)];
    let (mut up, mut across) = (0.0, 0.0);
    for at in points {
        up += (at[0] - x) * (at[1] - y);
        across += (at[0] - x) * (at[0] - x);
    }
    (across > 0.0).then_some(up / across)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fall(time: f64, step: f64, mass: f64) -> Fall {
        Fall {
            time,
            step,
            mass,
            ..Fall::default()
        }
    }

    fn story() -> Story {
        let start = Progress {
            time: 0.0,
            step: 0.1,
            steps: 0,
        };
        Story::new(start, Totals::default())
    }

    /// Joining what fell in keeps how much it was.
    #[test]
    fn falls_are_joined() {
        let mut story = story();
        let falls: Vec<_> = (1..=5000)
            .map(|n| fall(f64::from(n) * 0.5, 0.5, f64::from(n % 7)))
            .collect();
        for part in [0..3000, 1500..4500, 4000..5000] {
            story.add_falls(&falls[part]);
        }
        let all = |falls: &[Fall]| falls.iter().map(|fall| fall.mass * fall.step).sum::<f64>();
        assert!(story.falls.len() <= MOST);
        assert!((all(&story.falls) / all(&falls) - 1.0).abs() < 1e-12);
        let whole = story.fall(1e9).expect("there are some");
        assert!((whole.step - 2500.0).abs() < 1e-9 && whole.time == 2500.0);
    }

    #[test]
    fn slopes() {
        let mut story = story();
        for n in 1..3000 {
            let time = f64::from(n) * 0.1;
            let now = Progress {
                time,
                step: 0.1,
                steps: n,
            };
            // The same time again changes nothing.
            for _ in 0..2 {
                story.add(now, Totals::default(), Some(2.0 - 0.3 * time));
            }
        }
        assert!(story.followed.len() <= MOST && story.samples.len() <= MOST);
        let last = story.followed.last().map_or(0.0, |at| at[0]);
        assert!((last - 299.9).abs() < 1e-9);
        let slope = story.slope(20.0).expect("there are enough");
        assert!((slope + 0.3).abs() < 1e-9);
    }
}
