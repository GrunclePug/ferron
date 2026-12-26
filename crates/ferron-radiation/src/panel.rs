//! Panels that X-rays fall on, and what arrives there.

use crate::dice::{Dice, Vec3, cross, dot, length, unit};
use crate::{
    Body, Cuts, Kind, Matter, Particle, RadiationError, Space, Spectrum, Step, Watcher, histories,
};

/// Where the X-rays come from, and the flat panel that they fall on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    pub source: Vec3,
    /// The middle of the panel.
    pub center: Vec3,
    /// From one side of the panel to the other, and from its top to its bottom \[m\].
    pub right: Vec3,
    pub down: Vec3,
}

impl View {
    /// A panel square to the middle ray, `size` wide and high.
    pub fn new(source: Vec3, center: Vec3, up: Vec3, size: [f64; 2]) -> Self {
        let along = unit(std::array::from_fn(|i| center[i] - source[i]));
        let right = unit(cross(along, up));
        let down = cross(along, right);
        Self {
            source,
            center,
            right: right.map(|v| v * size[0]),
            down: down.map(|v| v * size[1]),
        }
    }

    /// The scanner's view from an angle around z \[rad\]: how far the source and the panel are from the
    /// axis, and the size of the panel.
    pub fn around(angle: f64, [source, panel]: [f64; 2], size: [f64; 2]) -> Self {
        let (sin, cos) = libm::sincos(angle);
        Self {
            source: [source * cos, source * sin, 0.0],
            center: [-panel * cos, -panel * sin, 0.0],
            right: [-size[0] * sin, size[0] * cos, 0.0],
            down: [0.0, 0.0, -size[1]],
        }
    }

    /// The middle of a pixel, if there are `pixels`.
    pub fn pixel(&self, pixels: [u32; 2], [x, y]: [f64; 2]) -> Vec3 {
        let a = (x + 0.5) / f64::from(pixels[0]) - 0.5;
        let b = (y + 0.5) / f64::from(pixels[1]) - 0.5;
        std::array::from_fn(|i| self.center[i] + a * self.right[i] + b * self.down[i])
    }
}

/// What a panel makes of the photons that arrive.
#[derive(Clone, Debug)]
pub struct Channel {
    /// What stops them, and how thick it is \[m\].
    pub matter: Matter,
    pub thickness: f64,
    /// What they go through first, such as another channel and a filter.
    pub front: Vec<(Matter, f64)>,
    /// Count the photons with energies between these \[MeV\]. Without this, energies are added up.
    pub counts: Option<[f64; 2]>,
}

impl Channel {
    /// Half a millimetre of caesium iodide, as in the panels of hospitals.
    pub fn plate() -> Self {
        Self {
            matter: Matter::caesium_iodide(),
            thickness: 0.5e-3,
            front: vec![],
            counts: None,
        }
    }

    /// The two of a machine that tells light things from heavy ones: a thin one, then copper, and then
    /// a thick one for what gets through.
    pub fn pair() -> [Self; 2] {
        let thin = Self {
            thickness: 0.3e-3,
            ..Self::plate()
        };
        let thick = Self {
            thickness: 4e-3,
            front: vec![
                (thin.matter.clone(), thin.thickness),
                (Matter::copper(), 0.6e-3),
            ],
            ..Self::plate()
        };
        [thin, thick]
    }

    /// The signal of a photon, on average.
    pub fn signal(&self, energy: f64) -> f64 {
        self.weight(energy) * self.stopped(energy)
    }

    /// The signal of a photon that is stopped.
    pub fn weight(&self, energy: f64) -> f64 {
        match self.counts {
            Some([low, high]) if energy < low || energy >= high => 0.0,
            Some(_) => 1.0,
            None => energy,
        }
    }

    /// The share of the photons that it stops.
    pub fn stopped(&self, energy: f64) -> f64 {
        let all = |matter: &Matter| matter.photon_rates(energy).iter().sum::<f64>();
        let before: f64 = self.front.iter().map(|(matter, t)| all(matter) * t).sum();
        let stopped = 1.0 - libm::exp(-all(&self.matter) * self.thickness);
        libm::exp(-before) * stopped
    }
}

/// The light that isn't stopped or let through, but turned: for each channel a coarse map of it over
/// the signal of the open beam.
#[derive(Clone, Debug, PartialEq)]
pub struct Scatter {
    pub cells: [u32; 2],
    pub maps: Vec<Vec<f32>>,
}

impl Scatter {
    pub fn none(channels: usize) -> Self {
        Self {
            cells: [1, 1],
            maps: vec![vec![0.0]; channels],
        }
    }
}

struct Turned<'a> {
    view: &'a View,
    panel: u32,
    cells: [u32; 2],
    channels: &'a [Channel],
    /// Which way the photon went at first.
    first: Vec3,
    maps: Vec<Vec<f64>>,
}

impl Watcher for Turned<'_> {
    fn step(&mut self, step: &Step) {
        if step.kind != Kind::Photon {
            return;
        }
        let way: Vec3 = std::array::from_fn(|i| step.to[i] - step.from[i]);
        if step.track == 0 && step.from == self.view.source {
            self.first = unit(way);
        }
        // What was set free later comes from something that was hit.
        let turned = step.track != 0 || dot(unit(way), self.first) < 1.0 - 1e-12;
        if step.body == self.panel {
            let away: Vec3 = std::array::from_fn(|i| step.from[i] - self.view.center[i]);
            let normal = unit(cross(self.view.right, self.view.down));
            let place = [self.view.right, self.view.down]
                .map(|side| dot(away, side) / dot(side, side) + 0.5);
            let front = dot(away, normal).abs() < 1e-6 && dot(way, normal) > 0.0;
            if turned && front && place.iter().all(|v| (0.0..1.0).contains(v)) {
                let cell = (place[1] * f64::from(self.cells[1])) as usize * self.cells[0] as usize
                    + (place[0] * f64::from(self.cells[0])) as usize;
                for (map, channel) in self.maps.iter_mut().zip(self.channels) {
                    map[cell] += channel.signal(step.energy[0]);
                }
            }
        }
    }
}

/// Follow photons one by one through a space, and add up those that something turned before they got
/// to the panel. The first body has to be around the panel too.
///
/// # Errors
///
/// If the spectrum is empty or a photon has too little energy.
pub fn scatter(
    space: &Space,
    view: &View,
    spectrum: &Spectrum,
    channels: &[Channel],
    cells: [u32; 2],
    photons: u64,
    seed: u64,
) -> Result<Scatter, RadiationError> {
    let mut space = space.clone();
    let normal = unit(cross(view.right, view.down));
    let thick = 1e-3;
    let size = [length(view.right), length(view.down)];
    // A thin body of the matter of the first one shows where the panel is.
    let half = [0.5 * size[0], 0.5 * size[1], 0.5 * thick];
    let panel = Body::block(space.bodies[0].matter, half)
        .facing(view.right, view.down)
        .at(std::array::from_fn(|i| {
            view.center[i] + 0.5 * thick * normal[i]
        }));
    space.bodies.push(panel);
    let index = space.bodies.len() as u32 - 1;
    let mut sums: Vec<f64> = vec![];
    let bins: Vec<(f64, f64)> = spectrum.bins().filter(|(e, _)| *e > 0.005).collect();
    for (_, photons) in &bins {
        sums.push(sums.last().unwrap_or(&0.0) + photons);
    }
    let Some(&whole) = sums.last() else {
        return Err(RadiationError::Settings("there is no light"));
    };
    let away = |place: Vec3| -> f64 {
        let way: Vec3 = std::array::from_fn(|i| place[i] - view.source[i]);
        let far = length(way);
        dot(way, normal) / (far * far * far)
    };
    let most = away(view.center);
    let source = |_, dice: &mut Dice| {
        // Evenly over the solid angle: pixels far from the middle get less.
        let along = loop {
            let place = view.pixel([1, 1], [dice.roll() - 0.5, dice.roll() - 0.5]);
            if dice.roll() * most <= away(place) {
                break std::array::from_fn(|i| place[i] - view.source[i]);
            }
        };
        let wanted = dice.roll() * whole;
        let bin = sums
            .partition_point(|sum| *sum <= wanted)
            .min(bins.len() - 1);
        vec![Particle {
            kind: Kind::Photon,
            at: view.source,
            along,
            energy: bins[bin].0,
            time: 0.0,
        }]
    };
    let count = (cells[0] * cells[1]) as usize;
    let watcher = |_| Turned {
        view,
        panel: index,
        cells,
        channels,
        first: [0.0; 3],
        maps: vec![vec![0.0; count]; channels.len()],
    };
    let cuts = Cuts {
        // Electrons stay where they are set free.
        charged: 1.0,
        photon: 0.005,
        ..Default::default()
    };
    let mut maps = vec![vec![0.0; count]; channels.len()];
    for (own, _) in histories(&space, cuts, source, watcher, photons, 1000, seed)? {
        for (map, own) in maps.iter_mut().zip(own.maps) {
            for (sum, own) in map.iter_mut().zip(own) {
                *sum += own;
            }
        }
    }
    // What a cell in the middle of the open beam would get.
    let share: f64 = {
        let steps = 40;
        let sum: f64 = (0..steps * steps)
            .map(|i| {
                let place =
                    [i % steps, i / steps].map(|v| (f64::from(v) + 0.5) / f64::from(steps) - 0.5);
                away(view.pixel([1, 1], place)) / most
            })
            .sum();
        1.0 / (sum / f64::from(steps * steps) * count as f64)
    };
    let maps = maps
        .iter()
        .zip(channels)
        .map(|(map, channel)| {
            let open: f64 = bins
                .iter()
                .map(|(energy, n)| n / whole * channel.signal(*energy))
                .sum();
            let scale = 1.0 / (open * photons as f64 * share);
            map.iter().map(|v| (v * scale) as f32).collect()
        })
        .collect();
    Ok(Scatter { cells, maps })
}

/// What thick water makes of light, turned around: from -ln of the share of the signal that arrives to
/// what water would do with light of its mean energy only. The answer is how large the first is for
/// each step, and the second at each.
pub fn water_curve(spectrum: &Spectrum, channel: &Channel, count: usize) -> (f64, Vec<f64>) {
    let water = Matter::water();
    let parts: Vec<(f64, f64)> = spectrum
        .bins()
        .filter(|(e, _)| *e > 1e-3)
        .map(|(e, n)| (water.photon_rates(e).iter().sum(), n * channel.signal(e)))
        .collect();
    let open: f64 = parts.iter().map(|(_, s)| s).sum();
    let mean = parts.iter().map(|(rate, s)| rate * s).sum::<f64>() / open;
    let line = |thick: f64| {
        let left: f64 = parts
            .iter()
            .map(|(rate, s)| s * libm::exp(-rate * thick))
            .sum();
        -libm::log(left / open)
    };
    // Up to a share of e^-12.
    let step = 12.0 / (count - 1) as f64;
    let values = (0..count)
        .map(|i| {
            let wanted = step * i as f64;
            let (mut low, mut high) = (0.0, 4.0 * wanted / mean + 1e-3);
            for _ in 0..50 {
                let middle = 0.5 * (low + high);
                if line(middle) < wanted {
                    low = middle;
                } else {
                    high = middle;
                }
            }
            mean * 0.5 * (low + high)
        })
        .collect();
    (step, values)
}
