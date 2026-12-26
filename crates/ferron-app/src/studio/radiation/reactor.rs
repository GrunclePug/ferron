//! The blue glow of a reactor in a pool.

use std::fmt::Write as _;
use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::thread;

use anyhow::Result;
use ferron_gpu::Pace;
use ferron_radiation::{Eye, Glow, Ledger, Pool, PoolRenderer, Pulse, gammas_a_second};
use ferron_view::agx::AgxPresentPass;
use ferron_view::spectrum::{cie_1931_xyz, xyz_to_rec709_soft};

use super::{Choices, Facts, Show, many};
use crate::studio::simulation::{Canvas, Target};
use crate::studio::view::{Hand, View};
use crate::studio::widgets::{chip, exact_slider, labeled_slider, section_label, short};

/// Gamma rays that are followed at a time, and how often in all. The picture changes whenever there
/// are twice as many.
const TOGETHER: u64 = 40_000;
const TIMES: u64 = 32;

/// Rays through each pixel after which nothing changes any more.
const ENOUGH: u32 = 1024;

/// The power that a brightness of 1 is for \[W\].
const USUAL: f64 = 250e3;

/// Of the picture for that power, for a pleasant look: 1 over the luminance \[m²/cd\].
const BRIGHT: f64 = 0.12;

/// Seconds between the start of a pulse and its highest power, and after which it is over, both in
/// widths of the pulse.
const PULSE: [f64; 2] = [2.2, 6.0];

/// The light of some gamma rays.
struct Batch {
    density: Vec<f32>,
    photons: f64,
    gammas: u64,
    /// Energy that is missing, and all of it \[MeV\].
    energy: [f64; 2],
}

/// Follow gamma rays in a thread. It ends when nobody listens any more, or when it is done.
fn follow(pool: Pool, seed: u64) -> Receiver<Result<Batch>> {
    let (sender, receiver) = channel();
    thread::spawn(move || {
        let mut glow = Glow::new(pool);
        let mut ledger = Ledger::default();
        for time in 1..=TIMES {
            let own = pool
                .space()
                .and_then(|space| glow.follow(&space, TOGETHER, seed));
            let batch = own.map(|own| {
                ledger.add(&own);
                Batch {
                    density: if time.is_power_of_two() {
                        glow.density()
                    } else {
                        vec![]
                    },
                    photons: glow.photons,
                    gammas: glow.gammas,
                    energy: [ledger.off(), ledger.started],
                }
            });
            let failed = batch.is_err();
            if (time.is_power_of_two() || failed) && sender.send(batch.map_err(Into::into)).is_err()
                || failed
            {
                return;
            }
        }
    });
    receiver
}

struct Stage {
    renderer: PoolRenderer,
    present: AgxPresentPass,
    pace: Pace,
}

/// A reactor that runs steadily, or for a moment with a thousand times the power.
pub struct Reactor {
    pool: Pool,
    source: Option<Receiver<Result<Batch>>>,
    batch: Option<Batch>,
    stage: Option<Stage>,
    /// Seconds since a pulse began, slowed down.
    time: f64,
}

impl Reactor {
    pub fn new() -> Self {
        Self {
            pool: Pool::triga(),
            source: None,
            batch: None,
            stage: None,
            time: 0.0,
        }
    }

    fn pulse(&self, now: &Choices) -> Option<Pulse> {
        (now.pulse > 0.0).then(|| Pulse::new(now.pulse, self.pool.fuel()))
    }

    /// \[W\]
    fn power(&self, now: &Choices) -> f64 {
        match self.pulse(now) {
            Some(pulse) => pulse.at(self.time - PULSE[0] * pulse.width()),
            None => now.power,
        }
    }
}

impl Show for Reactor {
    fn restart(&mut self) {
        self.time = 0.0;
    }

    fn step(&mut self, now: &mut Choices, dt: f64) {
        if let Some(pulse) = self.pulse(now) {
            self.time += dt * now.speed * 1e-9;
            if self.time > PULSE[1] * pulse.width() && now.again {
                self.time = 0.0;
            }
        }
    }

    fn aim(&mut self, now: &mut Choices, _hands: [Hand; 2]) -> bool {
        if now.pulse == 0.0 {
            now.pulse = 1.0;
        }
        self.time = 0.0;
        false
    }

    fn controls(&mut self, now: &mut Choices, ui: &mut egui::Ui) {
        section_label(ui, "REACTOR");
        ui.horizontal_wrapped(|ui| {
            if chip(ui, "Steady", now.pulse == 0.0) {
                now.pulse = 0.0;
            }
            if chip(ui, "Pulse", now.pulse > 0.0) {
                now.pulse = now.pulse.max(1.0);
                self.time = 0.0;
            }
        });
        if now.pulse > 0.0 {
            labeled_slider(ui, "Reactivity ($)", &mut now.pulse, 0.3..=2.0, false);
            let mut slow = now.speed * 1e-6;
            exact_slider(ui, "Time (ms/s)", &mut slow, 1.0..=100.0, true, short);
            now.speed = slow * 1e6;
        } else {
            exact_slider(ui, "Power", &mut now.power, 1e3..=1e6, true, watts);
        }
        section_label(ui, "VIEW");
        labeled_slider(ui, "Exposure", &mut now.exposure, 0.05..=50.0, true);
    }

    fn facts(&self, now: &Choices) -> Facts {
        let mut facts: Facts = vec![("Power", watts(self.power(now)))];
        if let Some(pulse) = self.pulse(now) {
            facts.push(("Highest", watts(pulse.most)));
            facts.push(("Half of it for", format!("{:.1} ms", pulse.width() * 1e3)));
            facts.push(("All its energy", format!("{:.1} MJ", pulse.energy() * 1e-6)));
        }
        if let (Some(batch), Some(stage)) = (&self.batch, &self.stage) {
            let each = batch.photons / batch.gammas as f64;
            let photons = gammas_a_second(self.power(now)) * each;
            facts.push((
                "Gammas a second",
                format!("{:.1e}", gammas_a_second(self.power(now))),
            ));
            facts.push(("Light for each, 380-730 nm", format!("{each:.2} photons")));
            let lumens = stage.renderer.lumens(photons);
            facts.push(("All the light", format!("{} lm", many(lumens))));
            facts.push(("Gammas followed", many(batch.gammas as f64)));
            facts.push(("Rays for each pixel", format!("{}", stage.renderer.rays())));
            let off = batch.energy[0].abs() / batch.energy[1].max(1e-300);
            facts.push(("Energy missing", format!("{off:.0e}")));
        }
        facts
    }

    fn note(&self, now: &Choices) -> String {
        let time = if now.pulse > 0.0 {
            format!("slowed down {:.0} times, ", 1e9 / now.speed)
        } else {
            String::new()
        };
        format!(
            "Real: where light starts, its colours in water, brightness by power. Only gammas of the \
             fissions themselves shine here; those of the fuel's waste would add to it. For the eye: \
             {time}exposure, near wall cut away.",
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
        let Target {
            gpu,
            encoder,
            view: picture,
            format,
            patient,
            ..
        } = target;
        let stage = match &mut self.stage {
            Some(stage) => stage,
            None => self.stage.insert(Stage {
                renderer: PoolRenderer::new(gpu, self.pool, cie_1931_xyz, xyz_to_rec709_soft)?,
                present: AgxPresentPass::new(gpu, format),
                pace: Pace::new(gpu, 11.0, 1, 200, 1000),
            }),
        };
        if self.batch.is_none() && self.source.is_none() {
            self.source = Some(follow(self.pool, u64::from(now.seed)));
        }
        if let Some(source) = &self.source {
            let batch = if patient {
                // The same number each time.
                let mut last = source.recv()??;
                while last.gammas < 2 * TOGETHER {
                    last = source.recv()??;
                }
                Some(last)
            } else {
                match source.try_recv() {
                    Ok(batch) => Some(batch?),
                    Err(TryRecvError::Empty) => None,
                    Err(TryRecvError::Disconnected) => {
                        self.source = None;
                        None
                    }
                }
            };
            if let Some(batch) = batch {
                stage.renderer.light(gpu, encoder, &batch.density);
                self.batch = Some(batch);
                if patient {
                    self.source = None;
                }
            }
        }

        let back = view.camera.view().inverse();
        let [right, up, ahead, at] = [
            back.x_axis.truncate(),
            back.y_axis.truncate(),
            -back.z_axis.truncate(),
            back.w_axis.truncate(),
        ];
        let half = match view.camera {
            ferron_view::camera::Camera::Orbit { fov, .. } => libm::tanf(0.5 * fov),
            ferron_view::camera::Camera::Flat { .. } => 0.4,
        };
        // Physics has z up.
        let turned = |v: ferron_core::glam::Vec3| [v.x, -v.z, v.y];
        let eye = Eye {
            at: turned(at),
            ahead: turned(ahead),
            right: turned(right * half * canvas.aspect() as f32),
            up: turned(up * half),
        };
        let size = [canvas.width, canvas.height];
        let thousands = (size[0] * size[1]).div_ceil(1000);
        let rays = if !moving || stage.renderer.rays() >= ENOUGH {
            0
        } else if patient {
            4
        } else {
            (stage.pace.size(0) / thousands).clamp(1, 16)
        };
        stage.pace.start(encoder);
        let light = stage.renderer.encode(gpu, encoder, eye, size, rays);
        let light = light.create_view(&Default::default());
        stage.pace.stop(encoder, 0, (rays * thousands).max(1));

        let power = match now.pulse {
            pulse if pulse > 0.0 => {
                let most = Pulse::new(pulse, self.pool.fuel()).most;
                // The camera is set for its highest power.
                8.0 * self.power(now) / most
            }
            _ => now.power / USUAL,
        };
        let stage = self.stage.as_ref().expect("it was just made");
        let each = stage.renderer.lumens(gammas_a_second(USUAL)) * BRIGHT;
        let exposure = each * power * f64::from(now.exposure);
        let light = stage.present.create_bind_group(gpu, &light);
        let present = &stage.present;
        present.encode(gpu, encoder, &light, picture, exposure as f32, None);
        Ok(())
    }

    fn dump(&self, out: &mut String) {
        // Writing to a String cannot fail.
        let _ = writeln!(out, "time: {:.6} s", self.time);
        if let Some(batch) = &self.batch {
            let _ = writeln!(out, "photons: {:.6}", batch.photons);
        }
    }
}

/// A power \[W\] for the user.
fn watts(value: f64) -> String {
    let (value, unit) = match value {
        v if v < 1e3 => (v, "W"),
        v if v < 1e6 => (v * 1e-3, "kW"),
        v => (v * 1e-6, "MW"),
    };
    format!("{} {unit}", short(value))
}
