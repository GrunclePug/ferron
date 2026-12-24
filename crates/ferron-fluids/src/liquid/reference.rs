//! One step of a liquid on the CPU, written as plainly as possible in `f64`: every particle looks at
//! every other one, and the pressures are found by going through all of them until nothing changes.
//! The tests compare the GPU with this.

use ferron_core::Dim;
use ferron_core::glam::DVec3;

use super::kernel::{self, REACH, Skin};
use super::settings::{LiquidSettings, widen};
use super::{Fill, Solid};

/// A sample of a solid that doesn't move.
struct Sample {
    place: DVec3,
    volume: f64,
    cosine: f64,
    grip: f64,
}

pub struct Reference<D: Dim> {
    settings: LiquidSettings<D>,
    pub positions: Vec<DVec3>,
    pub velocities: Vec<DVec3>,
    kinds: Vec<usize>,
    samples: Vec<Sample>,
    volume: f64,
    reach: f64,
    norm: f64,
}

/// The three rows of a matrix.
type Rows = [DVec3; 3];

/// The solution of `m * x = f` for a symmetric matrix.
fn solve(m: &Rows, f: DVec3) -> DVec3 {
    let across = m[1].cross(m[2]);
    DVec3::new(
        f.dot(across),
        m[0].dot(f.cross(m[2])),
        m[0].dot(m[1].cross(f)),
    ) / m[0].dot(across)
}

/// Add the stress along a surface, from the gradient across it.
fn along(gradient: DVec3, factor: f64, stress: &mut Rows) {
    let jump = gradient.length();
    if jump > 0.0 {
        for axis in 0..3 {
            stress[axis] -= gradient * (gradient[axis] * factor / jump);
            stress[axis][axis] += jump * factor;
        }
    }
}

fn apply(m: &Rows, v: DVec3) -> DVec3 {
    DVec3::new(m[0].dot(v), m[1].dot(v), m[2].dot(v))
}

impl<D: Dim> Reference<D> {
    pub fn new(settings: &LiquidSettings<D>, fill: &Fill<D>, solid: &Solid<D>) -> Self {
        let wide = |list: &[D::Vec]| -> Vec<DVec3> {
            list.iter().map(|v| widen::<D>(*v).as_dvec3()).collect()
        };
        let volumes = solid.volumes(settings.spacing);
        let reach = f64::from(settings.spacing * REACH);
        Self {
            positions: wide(&fill.positions),
            velocities: wide(&fill.velocities),
            kinds: fill.kinds.iter().map(|kind| *kind as usize).collect(),
            samples: wide(&solid.samples)
                .into_iter()
                .zip(volumes)
                .map(|(place, volume)| Sample {
                    place,
                    volume: f64::from(volume),
                    cosine: libm::cos(f64::from(solid.contact_angle)),
                    grip: f64::from(solid.grip),
                })
                .collect(),
            volume: f64::from(settings.particle_volume()),
            reach,
            norm: kernel::norm::<D>() / libm::pow(reach, D::AXES as f64),
            settings: settings.clone(),
        }
    }

    fn weight(&self, x: DVec3) -> f64 {
        self.norm * kernel::weight(x.length() / self.reach)
    }

    fn slope(&self, x: DVec3) -> DVec3 {
        let q = x.length() / self.reach;
        if q == 0.0 || q >= 1.0 {
            return DVec3::ZERO;
        }
        x * (self.norm * kernel::weight_slope(q) / (q * self.reach * self.reach))
    }

    fn hold_slope(&self, x: DVec3) -> DVec3 {
        let q = x.length() / self.reach;
        if q >= 1.0 {
            return DVec3::ZERO;
        }
        x * (-q * q * q * (1.0 - q * q) / (self.reach * self.reach))
    }

    fn viscous(&self, x: DVec3, difference: DVec3, a: f64, b: f64) -> DVec3 {
        let spacing = f64::from(self.settings.spacing);
        let q = x.length() / self.reach;
        if q >= 1.0 || a + b == 0.0 {
            return DVec3::ZERO;
        }
        let friction = kernel::friction::<D>() * libm::pow(spacing, -1.0 - D::AXES as f64);
        let soft = x.length_squared() + kernel::SOFTENING * spacing * spacing;
        let shape = (1.0 - q * q) / (x.length() * soft);
        x * (-friction * 2.0 * a * b / (a + b) * shape * difference.dot(x))
    }

    fn density(&self, kind: usize) -> f64 {
        f64::from(self.settings.liquids[kind].density)
    }

    fn tension(&self, kind: usize) -> f64 {
        f64::from(self.settings.liquids[kind].tension)
    }

    /// All other particles, with the way from them to particle `i`.
    fn others(&self, i: usize) -> impl Iterator<Item = (usize, DVec3)> + '_ {
        let place = self.positions[i];
        (0..self.positions.len())
            .filter(move |j| *j != i)
            .map(move |j| (j, place - self.positions[j]))
            .filter(|(_, x)| x.length() < self.reach)
    }

    fn walls(&self, i: usize) -> impl Iterator<Item = (&Sample, DVec3)> + '_ {
        let place = self.positions[i];
        self.samples
            .iter()
            .map(move |sample| (sample, place - sample.place))
            .filter(|(_, x)| x.length() < self.reach)
    }

    fn densities(&self) -> Vec<f64> {
        (0..self.positions.len())
            .map(|i| {
                let wet: f64 = self.others(i).map(|(_, x)| self.weight(x)).sum();
                let dry: f64 = self.walls(i).map(|(s, x)| s.volume * self.weight(x)).sum();
                (self.weight(DVec3::ZERO) + wet) * self.volume + dry
            })
            .collect()
    }

    fn liking(&self, own: usize, other: usize) -> f64 {
        if own == other {
            return 1.0;
        }
        let ratio = self.tension(other) / self.tension(own);
        1.0 - libm::sqrt((1.0 - ratio).max(0.0))
    }

    /// How the velocity changes around each particle, the stress there, and how strongly it holds on
    /// to others.
    fn around(&self) -> Vec<(Rows, Rows, f64)> {
        let skin = Skin::new::<D>(f64::from(self.settings.spacing));
        let hold = |x: DVec3| kernel::hold(x.length() / self.reach);
        (0..self.positions.len())
            .map(|i| {
                let own = self.kinds[i];
                let tension = self.tension(own);
                let mut full = kernel::hold(0.0);
                let mut gradient = DVec3::ZERO;
                let mut spread = [DVec3::ZERO; 3];
                let mut mixed = [DVec3::ZERO; 3];
                for (j, x) in self.others(i) {
                    gradient += self.slope(x) * (self.tension(self.kinds[j]) * self.volume);
                    full += hold(x) * self.liking(own, self.kinds[j]);
                    let share = self.weight(x) * self.volume;
                    let to = x / self.reach;
                    let difference = self.velocities[i] - self.velocities[j];
                    for axis in 0..3 {
                        spread[axis] += to * (to[axis] * share);
                        mixed[axis] += to * (difference[axis] * share);
                    }
                }
                let (mut solid, mut stick, mut close) = (DVec3::ZERO, 0.0, 0.0);
                for (sample, x) in self.walls(i) {
                    let share = hold(x) * sample.volume / self.volume;
                    solid += self.slope(x) * sample.volume;
                    stick += share * sample.cosine;
                    close += share;
                }
                full += close;
                let mut stress = [DVec3::ZERO; 3];
                along((gradient + solid * tension) * skin.stress, 1.0, &mut stress);
                if close > 1e-6 {
                    along(solid * skin.stress * tension, -stick / close, &mut stress);
                }
                let mut strain = [DVec3::ZERO; 3];
                for (axis, row) in spread.iter_mut().enumerate() {
                    row[axis] += if axis < D::AXES { 0.002 } else { 1.0 };
                }
                for axis in 0..3 {
                    strain[axis] = solve(&spread, mixed[axis]) / self.reach;
                }
                let pull = skin.clasp * tension * (skin.whole - full).max(0.0);
                (strain, stress, pull)
            })
            .collect()
    }

    /// The velocities after everything but pressure and strong viscosity.
    fn driven(&self) -> Vec<DVec3> {
        let around = self.around();
        let step = f64::from(self.settings.time_step);
        let gravity = widen::<D>(self.settings.gravity).as_dvec3();
        let settling = f64::from(self.settings.settling);
        let skin = Skin::new::<D>(f64::from(self.settings.spacing));
        let thin = !self.settings.thick();
        (0..self.positions.len())
            .map(|i| {
                let own = self.kinds[i];
                let (strain, stress, pull) = &around[i];
                let mut force = DVec3::ZERO;
                for (j, x) in self.others(i) {
                    let other = self.kinds[j];
                    let (strain_there, stress_there, pull_there) = &around[j];
                    let slope = self.slope(x) * self.volume;
                    force += apply(stress, slope) + apply(stress_there, slope);
                    force += self.hold_slope(x)
                        * (pull * self.liking(own, other) + pull_there * self.liking(other, own));
                    let difference = self.velocities[i] - self.velocities[j];
                    let explained = (apply(strain, x) + apply(strain_there, x)) * 0.5;
                    let (a, b) = (self.density(own), self.density(other));
                    force += self.viscous(x, difference - explained, a * settling, b * settling)
                        * self.volume;
                    if thin {
                        force += self.rub(i, j, x, &self.velocities);
                    }
                }
                for (sample, x) in self.walls(i) {
                    let stick = skin.stick * self.tension(own) * sample.cosine.max(0.0);
                    force += apply(stress, self.slope(x)) * sample.volume;
                    force += self.hold_slope(x) * ((pull + stick) * sample.volume / self.volume);
                    if thin {
                        force += self.scrape(i, sample, x, &self.velocities);
                    }
                }
                self.velocities[i] + (gravity + force / self.density(own)) * step
            })
            .collect()
    }

    /// Viscosity between two particles, and between one and a sample.
    fn rub(&self, i: usize, j: usize, x: DVec3, speeds: &[DVec3]) -> DVec3 {
        let thickness = |i: usize| f64::from(self.settings.liquids[self.kinds[i]].viscosity);
        self.viscous(x, speeds[i] - speeds[j], thickness(i), thickness(j)) * self.volume
    }

    fn scrape(&self, i: usize, sample: &Sample, x: DVec3, speeds: &[DVec3]) -> DVec3 {
        let thickness = f64::from(self.settings.liquids[self.kinds[i]].viscosity) * sample.grip;
        self.viscous(x, speeds[i], thickness, thickness) * (2.0 * sample.volume)
    }

    /// The velocities for which strong viscosity is right at the end of the step.
    fn thickened(&self, start: &[DVec3]) -> Vec<DVec3> {
        let step = f64::from(self.settings.time_step);
        let mut speeds = start.to_vec();
        let force = |i: usize, speeds: &[DVec3]| -> DVec3 {
            let wet = self.others(i).map(|(j, x)| self.rub(i, j, x, speeds));
            let dry = self.walls(i).map(|(s, x)| self.scrape(i, s, x, speeds));
            wet.chain(dry).sum()
        };
        // At least as much as the force on a particle grows with its own speed.
        let stiffness: Vec<f64> = (0..start.len())
            .map(|i| {
                let mut single = vec![DVec3::ZERO; start.len()];
                let along = [DVec3::X, DVec3::Y, DVec3::Z].map(|axis| {
                    single[i] = axis;
                    -force(i, &single).dot(axis)
                });
                along.iter().sum()
            })
            .collect();
        for _ in 0..5000 {
            let mut most = 0.0_f64;
            for i in 0..speeds.len() {
                let density = self.density(self.kinds[i]);
                let off = (start[i] - speeds[i]) * density + force(i, &speeds) * step;
                let change = off / (density + stiffness[i] * step);
                speeds[i] += change;
                most = most.max(change.length());
            }
            if most < 1e-12 {
                break;
            }
        }
        speeds
    }

    fn rate(&self, i: usize, speeds: &[DVec3]) -> f64 {
        let wet: f64 = self
            .others(i)
            .map(|(j, x)| self.slope(x).dot(speeds[i] - speeds[j]) * self.volume)
            .sum();
        let dry: f64 = self
            .walls(i)
            .map(|(sample, x)| self.slope(x).dot(speeds[i]) * sample.volume)
            .sum();
        wet + dry
    }

    /// What the velocities have to undo: how much denser they make each particle in a step, apart
    /// from the gaps that may close.
    fn growth(&self, i: usize, densities: &[f64], speeds: &[DVec3]) -> f64 {
        let step = f64::from(self.settings.time_step);
        let mut matrix = [DVec3::ZERO; 3];
        let mut change = [DVec3::ZERO; 3];
        let mut add = |x: DVec3, difference: DVec3, volume: f64| {
            let slope = self.slope(x) * volume;
            for axis in 0..3 {
                matrix[axis] -= slope * x[axis];
                change[axis] += slope * difference[axis] * step;
            }
        };
        let mut shares = self.weight(DVec3::ZERO);
        let mut full = shares * densities[i];
        for (j, x) in self.others(i) {
            add(x, speeds[i] - speeds[j], self.volume);
            shares += self.weight(x);
            full += self.weight(x) * densities[j];
        }
        for (sample, x) in self.walls(i) {
            add(x, speeds[i], sample.volume);
        }
        if D::AXES == 2 {
            matrix[2].z = 1.0;
        }
        let whole = matrix[0].dot(matrix[1].cross(matrix[2])).min(densities[i]);
        let inside = ((whole - 0.6) * 10.0).clamp(0.0, 1.0);
        let mut growth = change[0].x + change[1].y + change[2].z;
        if inside > 0.0 {
            let [a, b, c] = change.map(|row| -solve(&matrix, row));
            let straight = a.x + b.y + c.z;
            let volume = (DVec3::X + a).dot((DVec3::Y + b).cross(DVec3::Z + c));
            let squares = (volume - 1.0 - straight).clamp(-0.02, 0.02);
            growth += inside * (-straight - squares - growth);
        }
        let gap = 1.0 - full / shares;
        let give = if gap > 0.0 {
            gap * (20.0 * gap).min(1.0)
        } else {
            let gravity = widen::<D>(self.settings.gravity).as_dvec3().length();
            let fall = gravity * step * step / f64::from(self.settings.spacing);
            5.0 * fall * (20.0 * gap).max(-1.0)
        };
        growth - give
    }

    /// What these pressures do to the velocities in a step.
    fn pressed(&self, i: usize, pressures: &[f64]) -> DVec3 {
        let mut sum = DVec3::ZERO;
        for (j, x) in self.others(i) {
            sum += self.slope(x) * (self.volume * (pressures[i] + pressures[j]));
        }
        for (sample, x) in self.walls(i) {
            sum += self.slope(x) * (sample.volume * pressures[i]);
        }
        sum * (-f64::from(self.settings.time_step) / self.density(self.kinds[i]))
    }

    /// The changes of the velocities that bring these errors to 0 where there is pressure, and
    /// below it where there is none.
    fn pushed(&self, errors: &[f64]) -> Vec<DVec3> {
        let count = errors.len();
        let step = f64::from(self.settings.time_step);
        // What a pressure of 1 at each particle does to all errors.
        let columns: Vec<Vec<f64>> = (0..count)
            .map(|j| {
                let mut single = vec![0.0; count];
                single[j] = 1.0;
                let change: Vec<_> = (0..count).map(|i| self.pressed(i, &single)).collect();
                (0..count).map(|i| self.rate(i, &change) * step).collect()
            })
            .collect();
        let mut pressures = vec![0.0_f64; count];
        let mut left = errors.to_vec();
        for _ in 0..20_000 {
            let mut most = 0.0_f64;
            for i in 0..count {
                if columns[i][i] == 0.0 {
                    continue;
                }
                let next = (pressures[i] - left[i] / columns[i][i]).max(0.0);
                let change = next - pressures[i];
                pressures[i] = next;
                for (left, part) in left.iter_mut().zip(&columns[i]) {
                    *left += part * change;
                }
                most = most.max((change * columns[i][i]).abs());
            }
            if most < 1e-13 {
                break;
            }
        }
        (0..count).map(|i| self.pressed(i, &pressures)).collect()
    }

    pub fn step(&mut self) {
        let step = f64::from(self.settings.time_step);
        let spacing = f64::from(self.settings.spacing);
        let densities = self.densities();
        let mut speeds = self.driven();
        if self.settings.thick() {
            speeds = self.thickened(&speeds);
        }
        let count = speeds.len();
        let errors: Vec<f64> = (0..count)
            .map(|i| self.growth(i, &densities, &speeds))
            .collect();
        for (speed, change) in speeds.iter_mut().zip(self.pushed(&errors)) {
            *speed += change;
        }
        let errors: Vec<f64> = (0..count)
            .map(|i| densities[i] - 1.0 + self.rate(i, &speeds) * step)
            .collect();
        let mut shifts = self.pushed(&errors);
        for (i, shift) in shifts.iter_mut().enumerate() {
            *shift = shift.clamp_length_max(0.1 * spacing / step);
            // Stay outside of the solid.
            let mut closeness = -kernel::sheet::<D>(0.5);
            let mut steep = DVec3::ZERO;
            for (sample, x) in self.walls(i) {
                closeness += self.weight(x) * sample.volume;
                steep += self.slope(x) * sample.volume;
            }
            let slant = steep.length();
            if slant * self.reach < 1e-2 {
                continue;
            }
            let growth = steep.dot(speeds[i]) * step;
            let off = growth.min(closeness + growth).max(0.0) / (step * slant * slant);
            speeds[i] -= steep * off;
            let inwards = steep.dot(speeds[i] + *shift) * step / slant;
            let back = (closeness / slant).min(0.25 * spacing) + inwards;
            *shift -= steep * (back.max(0.0) / (slant * step));
        }
        for (place, (speed, shift)) in self.positions.iter_mut().zip(speeds.iter().zip(&shifts)) {
            *place += (*speed + *shift) * step;
        }
        self.velocities = speeds;
    }
}

#[cfg(test)]
mod tests {
    use ferron_core::{D2, D3, Rng};
    use ferron_gpu::{GpuContext, read_buffer};

    use super::super::{Liquid, Pressure, Substance};
    use super::*;

    /// Run a few steps on both, starting from a splash of two liquids in a tank. Returns how far
    /// apart the places end up, in distances between particles, and the velocities, as a part of
    /// the highest one.
    fn compare<D: Dim>(liquids: Vec<Substance>, cells: u32) -> [f64; 2] {
        let spacing = 0.01;
        let corner = D::vec(|_| 0.0);
        let size = D::vec(|_| (cells + 3) as f32 * spacing);
        let mut settings = LiquidSettings::<D>::new(corner, size, spacing, liquids);
        settings.pressure = Pressure::DivergenceFree {
            tolerance: 1e-7,
            most: 400,
        };
        let mut rng = Rng::new(9, 0);
        let mut fill = Fill::<D>::default();
        let kinds = settings.liquids.len() as u32;
        fill.shape(spacing, corner, D::vec(|_| cells as f32 * spacing), |_| {
            Some(rng.below(kinds))
        });
        for (place, velocity) in fill.positions.iter_mut().zip(&mut fill.velocities) {
            *place = *place + D::vec(|_| (rng.next_f32() - 0.5) * 0.3 * spacing);
            *velocity = D::vec(|_| rng.next_f32() - 0.5);
        }
        let mut tank = Solid::tank(corner, size, spacing);
        tank.contact_angle = 1.0;
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        let mut liquid = Liquid::new(&gpu, settings.clone(), &fill, std::slice::from_ref(&tank))
            .expect("valid settings");
        let mut plain = Reference::new(&settings, &fill, &tank);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        liquid.encode(&gpu, &mut encoder, 3);
        gpu.queue.submit(Some(encoder.finish()));
        for _ in 0..3 {
            plain.step();
        }

        let count = fill.len();
        let labels: Vec<u32> = read_buffer(&gpu, liquid.labels(), count).expect("readable");
        let read = |buffer| -> Vec<f32> {
            read_buffer(&gpu, buffer, count * D::AXES).expect("the buffer can be read")
        };
        let farthest = |ours: Vec<f32>, theirs: &[DVec3]| {
            labels
                .iter()
                .enumerate()
                .map(|(i, label)| {
                    let exact = theirs[(label >> 8) as usize];
                    let off = (0..D::AXES)
                        .map(|axis| f64::from(ours[i * D::AXES + axis]) - exact[axis])
                        .map(|off| off * off);
                    libm::sqrt(off.sum())
                })
                .fold(0.0, f64::max)
        };
        let fastest = plain
            .velocities
            .iter()
            .map(|v| v.length())
            .fold(0.0, f64::max);
        let off = [
            farthest(read(liquid.positions()), &plain.positions) / f64::from(spacing),
            farthest(read(liquid.velocities()), &plain.velocities) / fastest,
        ];
        println!(
            "{}D, {count} particles, {} viscosity: places differ by up to {:.1e} spacings, \
             velocities by {:.1e}",
            D::AXES,
            if settings.thick() {
                "implicit"
            } else {
                "explicit"
            },
            off[0],
            off[1]
        );
        off
    }

    #[test]
    fn the_gpu_does_the_same_as_a_plain_version() {
        let thin = vec![Substance::WATER, Substance::OIL];
        let thick = vec![Substance::WATER, Substance::HONEY];
        for off in [
            compare::<D2>(thin.clone(), 8),
            compare::<D2>(thick, 6),
            compare::<D3>(thin, 5),
        ] {
            assert!(off[0] < 1e-3 && off[1] < 1e-3, "{off:?}");
        }
    }
}
