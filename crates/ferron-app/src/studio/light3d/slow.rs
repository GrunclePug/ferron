//! Light in slow motion: what the user can choose, and the film that keeps every moment.

use anyhow::Result;
use ferron_denoise::{Denoiser, Frame};
use ferron_gpu::GpuContext;
use ferron_photons::volume::clock::{Clock, LIGHT_SPEED, Moment, Pulse, Watch};
use ferron_photons::volume::presets::Slow;
use ferron_photons::volume::scene::Eye;
use ferron_photons::volume::tracer::{Developer, Look, TraceSettings, Tracer};
use ferron_photons::volume::{Grids, Guides, Pacer, SlowFilm};

use crate::studio::simulation::Target;
use crate::studio::widgets::{checkbox, chip, exact_slider, labeled_slider, short};

/// Moments that a film keeps.
const SLICES: u32 = 160;
/// Most memory that it may take, and what each slice of a pixel takes, in bytes: one number in each
/// of three buffers.
const MEMORY: u64 = 1_250_000_000;
const EACH: u64 = 12;
/// A piece of work for the graphics card may take this many milliseconds.
const PIECE: f64 = 6.0;

/// A film is this many times smaller than the canvas while things move.
const COARSE: u32 = 3;

/// Passes before a film takes the place of pictures that show a single path for each pixel, and those
/// before it needs no help from a denoiser. Until then, more and more of its own light is mixed in.
pub const ENOUGH: u32 = 8;
const CLEAN: u32 = 4096;

/// What to show of the light.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// All lamps flash.
    Flash,
    /// All lamps go on.
    On,
    /// Colours tell when most light arrives.
    Arrival,
}

/// What the user can change about time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Choices {
    pub on: bool,
    pub playing: bool,
    pub kind: Kind,
    pub watch: Watch,
    /// Seconds since the flash.
    pub now: f64,
    /// From when to when light is kept, in seconds.
    pub time: [f64; 2],
    pub flash: f64,
    /// How long it takes to see all of that, in seconds.
    pub lasts: f32,
    pub brighter: f32,
    pub still: f32,
}

impl Choices {
    /// What a scene starts with. Those that are about time show it at once.
    pub fn of(slow: Slow, on: bool) -> Self {
        Self {
            on,
            playing: true,
            kind: Kind::Flash,
            watch: Watch::There,
            now: slow.time[0],
            time: slow.time,
            flash: slow.flash,
            lasts: 12.0,
            brighter: slow.brighter,
            still: slow.still,
        }
    }

    /// Stop at a moment.
    pub fn stop_at(&mut self, now: f64) {
        (self.on, self.playing) = (true, false);
        self.now = now.clamp(self.time[0], self.time[1]);
    }

    /// Whether time goes on in the picture.
    pub fn runs(&self) -> bool {
        self.on && self.playing && self.kind != Kind::Arrival
    }

    /// Let time go on, and start over at the end.
    pub fn step(&mut self, dt: f32) {
        if self.runs() {
            let [start, end] = self.time;
            self.now += f64::from(dt / self.lasts) * (end - start);
            if self.now > end {
                self.now = start;
            }
        }
    }

    /// One slice on or back.
    pub fn nudge(&mut self, on: bool) {
        let [start, end] = self.time;
        let step = (end - start) / f64::from(SLICES);
        self.stop_at(self.now + if on { step } else { -step });
    }

    /// How time is cut, for a scene with an exposure.
    pub fn clock(&self, exposure: f32) -> Clock {
        let [start, end] = self.time;
        Clock {
            watch: self.watch,
            start,
            step: (end - start) / f64::from(SLICES),
            white: 1.0 / exposure.max(1e-6),
        }
    }

    pub fn moment(&self) -> Moment {
        Moment {
            now: self.now,
            pulse: match self.kind {
                Kind::Flash => Pulse::Flash(self.flash),
                Kind::On | Kind::Arrival => Pulse::On,
            },
            still: self.still,
        }
    }

    /// The same look, but brighter, because a moment has little light.
    pub fn look(&self, look: Look) -> Look {
        let brighter = match self.kind {
            Kind::Flash => self.brighter,
            Kind::On | Kind::Arrival => 1.0,
        };
        Look {
            exposure: look.exposure * brighter,
            ..look
        }
    }

    /// The controls.
    pub fn show(&mut self, ui: &mut egui::Ui) {
        checkbox(ui, &mut self.on, "Slow motion");
        if !self.on {
            return;
        }
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::Vec2::splat(2.5);
            ui.spacing_mut().button_padding = egui::Vec2::new(5.0, 2.2);
            for (kind, name) in [
                (Kind::Flash, "Flash"),
                (Kind::On, "Lamps go on"),
                (Kind::Arrival, "When it arrives"),
            ] {
                if chip(ui, name, self.kind == kind) {
                    self.kind = kind;
                }
            }
        });
        if self.kind != Kind::Arrival {
            checkbox(ui, &mut self.playing, "Let time go on");
            let [start, end] = self.time;
            if slider(ui, "Time", &mut self.now, [start, end], false) {
                self.playing = false;
            }
            labeled_slider(ui, "Seconds for all", &mut self.lasts, 2.0..=60.0, true);
        }
        if self.kind == Kind::Flash {
            let whole = self.time[1] - self.time[0];
            let lengths = [whole / f64::from(SLICES), 0.25 * whole];
            slider(ui, "Length of the flash", &mut self.flash, lengths, true);
            exact_slider(ui, "Brighter", &mut self.brighter, 0.5..=500.0, true, short);
        }
        if self.kind != Kind::Arrival {
            exact_slider(
                ui,
                "Still picture",
                &mut self.still,
                0.0..=0.2,
                false,
                short,
            );
        }
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::Vec2::splat(2.5);
            ui.spacing_mut().button_padding = egui::Vec2::new(5.0, 2.2);
            for (watch, name) in [
                (Watch::There, "Where light is"),
                (Watch::Eye, "When it gets here"),
            ] {
                if chip(ui, name, self.watch == watch) {
                    self.watch = watch;
                }
            }
        });
    }

    /// What is known about this moment.
    pub fn facts(&self) -> Vec<(&'static str, String)> {
        let mut rows = vec![];
        if self.kind != Kind::Arrival {
            rows.push(("Since the flash", written(self.now)));
            let way = self.now * LIGHT_SPEED;
            rows.push(("Light in a vacuum has gone", format!("{} m", short(way))));
        }
        if self.kind == Kind::Flash {
            let long = self.flash * LIGHT_SPEED;
            rows.push(("Length of the flash", format!("{} m", short(long))));
        }
        rows
    }
}

/// A slider for a short time in seconds. It works in nanoseconds, because sliders take everything
/// below a millionth for zero.
fn slider(ui: &mut egui::Ui, label: &str, time: &mut f64, range: [f64; 2], log: bool) -> bool {
    let [low, high] = range.map(|end| end * 1e9);
    let mut value = *time * 1e9;
    let write = |value: f64| written(value * 1e-9);
    let changed = exact_slider(ui, label, &mut value, low..=high, log, write);
    if changed {
        *time = value * 1e-9;
    }
    changed
}

/// A short time with its unit.
pub fn written(seconds: f64) -> String {
    match seconds.abs() {
        size if size < 1e-9 => format!("{:.0} ps", seconds * 1e12),
        size if size < 1e-7 => format!("{:.2} ns", seconds * 1e9),
        size if size < 1e-6 => format!("{:.1} ns", seconds * 1e9),
        size if size < 1e-3 => format!("{:.2} µs", seconds * 1e6),
        _ => format!("{seconds:.3} s"),
    }
}

/// What a [`Film`] should show.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Wanted {
    pub canvas: [u32; 2],
    pub eye: Eye,
    pub settings: TraceSettings,
    pub clock: Clock,
    /// Counts the changes to the world.
    pub changes: u32,
}

/// The film of all moments, on the graphics card.
pub struct Film {
    film: SlowFilm,
    pacer: Pacer,
    /// Makes moments clear. It forgets each one, because light is somewhere else in the next.
    denoiser: Denoiser,
    guides: Guides,
    /// What it shows, and whether as a small one because something moves.
    shows: Option<Wanted>,
    small: bool,
}

/// The largest size with the sides of the canvas that fits into the memory, if a buffer can have
/// `largest` bytes.
fn fitting(canvas: [u32; 2], largest: u64) -> [u32; 2] {
    let most = MEMORY.min(largest * 3) / (EACH * u64::from(SLICES));
    let pixels = u64::from(canvas[0]) * u64::from(canvas[1]);
    if pixels <= most {
        return canvas;
    }
    let part = libm::sqrt(most as f64 / pixels as f64);
    canvas.map(|side| ((f64::from(side) * part) as u32).max(1))
}

fn lamp_paths([width, height]: [u32; 2]) -> u32 {
    (width * height / 2)
        .clamp(1 << 13, 1 << 18)
        .next_multiple_of(64)
}

impl Film {
    pub fn new(gpu: &GpuContext) -> Result<Self> {
        Ok(Self {
            film: SlowFilm::new(gpu, [16; 2], 64, SLICES, Grids::None)?,
            pacer: Pacer::new(gpu, PIECE),
            denoiser: Denoiser::new(gpu, [16; 2], [16; 2])?,
            guides: Guides::new(gpu, 16, 16)?,
            shows: None,
            small: true,
        })
    }

    /// Whole passes of what is wanted at its full size.
    pub fn passes(&self, wanted: &Wanted) -> u32 {
        if self.shows == Some(*wanted) && !self.small {
            self.film.film().passes()
        } else {
            0
        }
    }

    /// Follow some light. The film is `small` if things move. `set` shows a tracer the scene.
    pub fn go_on(
        &mut self,
        target: &mut Target<'_>,
        wanted: Wanted,
        small: bool,
        set: impl FnOnce(&mut Tracer),
    ) -> Result<()> {
        let gpu = target.gpu;
        let old = self.shows != Some(wanted) || self.small != small;
        // A small film goes on to the end of its pass, so that there is something to see.
        if old && (!self.small || self.film.film().is_whole()) {
            let limits = gpu.device.limits();
            let mut size = fitting(wanted.canvas, limits.max_storage_buffer_binding_size);
            if small {
                size = size.map(|side| side.div_ceil(COARSE));
            }
            self.film.resize(gpu, size, lamp_paths(size))?;
            self.film.set_clock(wanted.clock);
            let tracer = self.film.tracer();
            if self
                .shows
                .is_none_or(|shows| shows.changes != wanted.changes)
            {
                set(tracer);
                self.pacer.slow_down();
            }
            tracer.set_eye(wanted.eye);
            tracer.set_settings(wanted.settings);
            (self.shows, self.small) = (Some(wanted), small);
        }
        if self.film.film().passes() >= super::ENOUGH {
            return Ok(());
        }
        if target.patient {
            self.pacer.pass(gpu, self.film.tracer())?;
        } else {
            self.pacer.encode(gpu, target.encoder, self.film.tracer());
        }
        Ok(())
    }

    /// Show what the user wants to see, as it is on the film if that is `raw`.
    pub fn show(
        &mut self,
        target: &mut Target<'_>,
        developer: &mut Developer,
        choices: &Choices,
        look: &Look,
        raw: bool,
        canvas: [u32; 2],
    ) -> Result<()> {
        let gpu = target.gpu;
        let mut share = 1.0;
        if choices.kind == Kind::Arrival {
            self.film.encode_arrival(gpu, target.encoder, look);
        } else {
            let moment = choices.moment();
            self.film.encode_moment(gpu, target.encoder, &moment, look);
            let passes = self.film.film().passes();
            if !raw && (1..CLEAN).contains(&passes) {
                // Little at first, because a film has bright specks for a long time.
                let part = passes as f32 / CLEAN as f32;
                share = part * part;
                self.clean(target, look)?;
            }
        }
        let clear = self.denoiser.picture().create_view(&Default::default());
        developer.encode_slow(
            gpu,
            target.encoder,
            &self.film,
            (share < 1.0).then_some((&clear, share)),
            look,
            target.view,
            canvas,
        );
        Ok(())
    }

    /// Make the last moment clear.
    fn clean(&mut self, target: &mut Target<'_>, look: &Look) -> Result<()> {
        let gpu = target.gpu;
        let size = self.film.film().size();
        if self.denoiser.sizes() != [size; 2] {
            self.denoiser.resize(gpu, size, size)?;
        }
        self.guides
            .encode(gpu, target.encoder, self.film.tracer())?;
        let view = |texture: &wgpu::Texture| texture.create_view(&Default::default());
        let frame = Frame {
            light: &view(self.film.light()),
            knows_noise: false,
            diffuse: &view(self.guides.diffuse()),
            specular: &view(self.guides.specular()),
            normal: &view(self.guides.normal()),
            motion: &view(self.guides.motion()),
            mirrored_motion: None,
            jitter: [0.5; 2],
            exposure: look.exposure,
        };
        self.denoiser.cut();
        self.denoiser.encode(gpu, target.encoder, &frame);
        Ok(())
    }

    pub fn film(&self) -> &Tracer {
        self.film.film()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_film_fits_into_the_memory() {
        let large = 2047 << 20;
        assert_eq!(fitting([640, 360], large), [640, 360]);
        for canvas in [[1920, 1080], [2560, 1440], [3840, 2160]] {
            let [width, height] = fitting(canvas, large).map(u64::from);
            assert!(width * height * EACH * u64::from(SLICES) <= MEMORY);
            assert!(width * height > 640_000, "{width} x {height}");
            // The least that a device has to offer.
            let [width, height] = fitting(canvas, 128 << 20).map(u64::from);
            assert!(width * height * 4 * u64::from(SLICES) <= 128 << 20);
            assert!(width * height > 200_000, "{width} x {height}");
        }
    }

    #[test]
    fn time_goes_on_and_starts_over() {
        let slow = Slow::over([0.0, 6.0], 0.1, 5.0);
        let mut choices = Choices::of(slow, true);
        choices.step(6.0);
        assert!((choices.now * LIGHT_SPEED - 3.0).abs() < 1e-6);
        choices.step(6.1);
        assert_eq!(choices.now, 0.0);
        choices.stop_at(1.0);
        assert_eq!(choices.now, slow.time[1]);
        choices.step(1.0);
        choices.nudge(true);
        assert_eq!(choices.now, slow.time[1]);
        choices.nudge(false);
        assert!(choices.now < slow.time[1]);
        assert_eq!(written(3.2e-12), "3 ps");
        assert_eq!(written(1.234e-8), "12.34 ns");
    }
}
