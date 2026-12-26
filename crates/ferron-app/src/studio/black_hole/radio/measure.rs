//! Numbers from small pictures: what a telescope would measure.

use anyhow::{Context, Result};
use ferron_blackhole::gas_tracer::{GasTracer, GasView, Kind};
use ferron_blackhole::telescope::{Picture, Summary};
use ferron_gpu::{GpuContext, read_buffer};

/// Pixels of a side for the numbers of one picture, and for those of each moment of a flare.
const SIDE: u32 = 160;
const SMALL: u32 = 80;

/// Moments in one light curve.
pub const MOMENTS: usize = 72;

/// What one picture has in it.
#[derive(Debug, Clone, Copy)]
pub struct Seen {
    pub summary: Summary,
    /// All light in Jy.
    pub light: f64,
    /// Diameter of the ring in millionths of a second of arc.
    pub ring: f64,
    /// The most light in a pixel, and the most that swings along a line.
    pub most: f64,
    pub longest: f64,
}

/// All light at one moment.
#[derive(Debug, Clone, Copy, Default)]
pub struct Moment {
    pub light: f64,
    /// `Q` and `U` over it.
    pub swing: [f64; 2],
    /// Where its middle is, to the right and up, in millionths of a second of arc.
    pub place: [f64; 2],
}

/// The light of a flare through its orbits, with what was the brightest pixel.
#[derive(Debug, Clone, Default)]
pub struct Curve {
    pub moments: Vec<Moment>,
    pub most: f64,
}

/// Follows the light of small pictures.
#[derive(Default)]
pub struct Lab {
    /// One for each kind of gas that was asked for.
    tracers: Vec<GasTracer>,
}

impl Lab {
    fn tracer(&mut self, gpu: &GpuContext, kind: Kind, side: u32) -> Result<&mut GasTracer> {
        let index = self.tracers.iter().position(|made| made.kind() == kind);
        let index = match index {
            Some(index) => index,
            None => {
                let made = GasTracer::new(gpu, side, side, kind).context("set up the gas")?;
                self.tracers.push(made);
                self.tracers.len() - 1
            }
        };
        let tracer = &mut self.tracers[index];
        tracer.resize(gpu, side, side)?;
        Ok(tracer)
    }

    /// What is in a picture that is `width` millionths of a second of arc wide: sharp, and through
    /// a beam.
    pub fn look(
        &mut self,
        gpu: &GpuContext,
        kind: Kind,
        view: &GasView<'_>,
        width: f64,
        beam: f64,
    ) -> Result<[Seen; 2]> {
        let tracer = self.tracer(gpu, kind, SIDE)?;
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        tracer.encode(gpu, &mut encoder, view, [None, None])?;
        gpu.queue.submit([encoder.finish()]);
        let light: Vec<[f32; 4]> = read_buffer(gpu, tracer.light(), (SIDE * SIDE) as usize)?;
        let picture = Picture {
            pixels: SIDE as usize,
            light: light.iter().map(|all| all.map(f64::from)).collect(),
        };
        let pixel = width / f64::from(SIDE);
        // Of a pixel on the sky, in sr.
        let size = libm::pow((pixel * 1e-6 / 3600.0).to_radians(), 2.0);
        let blurred = picture.blurred(beam / pixel);
        Ok([picture, blurred].map(|picture| {
            let summary = picture.summary();
            let most = |of: fn(&[f64; 4]) -> f64| picture.light.iter().map(of).fold(0.0, f64::max);
            Seen {
                summary,
                light: summary.total * size / 1e-23,
                ring: picture.ring()[0] * pixel,
                most: most(|all| all[0]),
                longest: most(|all| libm::hypot(all[1], all[2])),
            }
        }))
    }

    /// The light at [`MOMENTS`] moments, for a picture that is `width` wide. `at` encodes one.
    pub fn curve(
        &mut self,
        gpu: &GpuContext,
        kind: Kind,
        width: f64,
        view: impl Fn(usize, &mut dyn FnMut(&GasView<'_>) -> Result<()>) -> Result<()>,
    ) -> Result<Curve> {
        let tracer = self.tracer(gpu, kind, SMALL)?;
        let pixels = (SMALL * SMALL) as usize;
        let all = gpu.storage_buffer("flare-light", (4 * pixels * MOMENTS) as u32);
        let bytes = (16 * pixels) as u64;
        // A few at a time, so that no work for the graphics card takes long.
        for part in 0..MOMENTS.div_ceil(12) {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            for moment in (12 * part..MOMENTS).take(12) {
                view(moment, &mut |view| {
                    tracer.encode(gpu, &mut encoder, view, [None, None])?;
                    let to = bytes * moment as u64;
                    encoder.copy_buffer_to_buffer(tracer.light(), 0, &all, to, bytes);
                    Ok(())
                })?;
            }
            gpu.queue.submit([encoder.finish()]);
        }
        let light: Vec<[f32; 4]> = read_buffer(gpu, &all, pixels * MOMENTS)?;
        let pixel = width / f64::from(SMALL);
        let middle = 0.5 * f64::from(SMALL - 1);
        let moments = light.chunks(pixels).map(|picture| {
            let mut sum = [0.0; 5];
            for (index, light) in picture.iter().enumerate() {
                let light = light.map(f64::from);
                let (x, y) = (index as u32 % SMALL, index as u32 / SMALL);
                sum[0] += light[0];
                sum[1] += light[1];
                sum[2] += light[2];
                sum[3] += light[0] * (f64::from(x) - middle);
                sum[4] += light[0] * (middle - f64::from(y));
            }
            let [light, q, u, right, up] = sum;
            let of = 1.0 / light.max(f64::MIN_POSITIVE);
            Moment {
                light,
                swing: [q * of, u * of],
                place: [right * of * pixel, up * of * pixel],
            }
        });
        Ok(Curve {
            moments: moments.collect(),
            most: light
                .iter()
                .map(|all| f64::from(all[0]))
                .fold(0.0, f64::max),
        })
    }
}

impl Curve {
    /// How often the polarisation goes around zero.
    pub fn turns(&self) -> f64 {
        let all = self.moments.iter().map(|moment| moment.swing);
        let next = all.clone().cycle().skip(1);
        let turned = all
            .zip(next)
            .map(|([aq, au], [bq, bu])| libm::atan2(aq * bu - au * bq, aq * bq + au * bu));
        turned.sum::<f64>() / std::f64::consts::TAU
    }

    /// The middle of its way on the sky, and how far away from that it is on average.
    pub fn track(&self) -> ([f64; 2], f64) {
        let share = 1.0 / self.moments.len().max(1) as f64;
        let mut middle = [0.0; 2];
        for moment in &self.moments {
            middle[0] += moment.place[0] * share;
            middle[1] += moment.place[1] * share;
        }
        let away = self
            .moments
            .iter()
            .map(|moment| libm::hypot(moment.place[0] - middle[0], moment.place[1] - middle[1]));
        (middle, away.sum::<f64>() * share)
    }

    /// The most light over the least.
    pub fn contrast(&self) -> f64 {
        let all = self.moments.iter().map(|moment| moment.light);
        all.clone().fold(0.0, f64::max) / all.fold(f64::MAX, f64::min)
    }

    /// The state at a part of the whole time, between two moments.
    pub fn at(&self, part: f64) -> Moment {
        let count = self.moments.len();
        if count == 0 {
            return Moment::default();
        }
        let place = part.rem_euclid(1.0) * count as f64;
        let share = place - libm::floor(place);
        let [one, two] = [0, 1].map(|next| self.moments[(place as usize + next) % count]);
        let mix = |a: f64, b: f64| a + (b - a) * share;
        Moment {
            light: mix(one.light, two.light),
            swing: [0, 1].map(|axis| mix(one.swing[axis], two.swing[axis])),
            place: [0, 1].map(|axis| mix(one.place[axis], two.place[axis])),
        }
    }
}
