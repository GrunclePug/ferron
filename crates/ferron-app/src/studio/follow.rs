//! Pictures of light that is followed through the scene of a tab, whatever moves in it.
//!
//! While things move, each frame gets a clear picture made of few paths of light. At rest there are
//! some more of those, and then a film goes on under them, which slowly takes over. The film is
//! all there is as long as the denoiser gets ready, or if nobody wants it. Then it is small while
//! things move, so that it is quick.

use anyhow::{Context, Result};
use ferron_gpu::GpuContext;
use ferron_photons::volume::Pacer;
use ferron_photons::volume::scene::{Eye, Scene};
use ferron_photons::volume::tracer::{Developer, Look, Method, TraceSettings, Tracer};

use super::clear::{Budget, ClearLater, Shot, lamp_paths};
use super::simulation::Target;
use super::widgets::{checkbox, chip};

/// A simulation gets about the other half of a frame, if there are 60 in a second.
const BUDGET: Budget = Budget {
    light: 3.5,
    network: 5.5,
};

/// Passes of the film for each frame.
const PASSES: u32 = 8;

/// After this many nothing changes that could be seen.
const ENOUGH: u32 = 4096;

/// Milliseconds that the graphics card may take for a piece of a pass, and for a frame of the film.
const PIECE: f64 = 8.0;
const FRAME: [f64; 2] = [5.0, 14.0];

/// The small film has this many times fewer pixels along each side: at first, and at most.
const COARSE: [u32; 2] = [2, 6];

/// What there is to see in a frame.
pub struct Shown<'a> {
    /// A scene that isn't the one from the frame before counts as one that has moved.
    pub scene: &'a Scene,
    /// Gives a tracer the buffers that it reads, such as the cells of a gas. Called for each picture
    /// that starts, after the scene is set.
    pub hand_over: &'a dyn Fn(&GpuContext, &mut Tracer) -> Result<()>,
    pub eye: Eye,
    pub settings: TraceSettings,
    pub look: Look,
    /// Whether something in the buffers has changed since the last call.
    pub moved: bool,
}

/// Follows light for one scene at a time. A tab needs one of these for all of its scenes, and
/// calls [`Follower::cut`] when it shows another one.
pub struct Follower {
    /// Whether to show light as it comes, without ray reconstruction.
    pub raw: bool,
    /// Whether scenes can have surfaces on a grid.
    levels: bool,
    clear: ClearLater,
    /// The scene that the clear pictures are of. None after a cut.
    seen: Option<Scene>,
    /// Created by the first frame.
    bench: Option<Bench>,
}

/// The film, and what both kinds of pictures need.
struct Bench {
    pacer: Pacer,
    developer: Developer,
    film: Film,
}

/// Light that gathers pass by pass.
struct Film {
    tracer: Tracer,
    /// The scene that it is of. None after a cut.
    seen: Option<Scene>,
    /// How many times it is smaller than the canvas along each side while things move.
    coarse: u32,
    /// Whether something has moved since it started.
    old: bool,
    /// How often it has started since the last cut.
    starts: u32,
}

impl Default for Follower {
    fn default() -> Self {
        Self::new(false)
    }
}

impl Follower {
    pub fn new(raw: bool) -> Self {
        Self::prepare(raw, false)
    }

    /// For scenes that can have a [`ferron_photons::volume::shape::Shape::Level`].
    pub fn with_levels(raw: bool) -> Self {
        Self::prepare(raw, true)
    }

    fn prepare(raw: bool, levels: bool) -> Self {
        Self {
            raw,
            levels,
            clear: ClearLater::new(BUDGET, levels),
            seen: None,
            bench: None,
        }
    }

    /// The next frame shows something else than the one before.
    pub fn cut(&mut self) {
        self.seen = None;
        if let Some(Bench { pacer, film, .. }) = &mut self.bench {
            // Light may take longer there.
            pacer.slow_down();
            film.seen = None;
            film.starts = 0;
        }
    }

    /// Follow light for a frame, and draw it. What the target has recorded so far is done before
    /// that.
    pub fn draw(
        &mut self,
        target: &mut Target<'_>,
        canvas: [u32; 2],
        shown: &Shown<'_>,
    ) -> Result<()> {
        let gpu = target.gpu;
        // Light is followed in submissions of its own, and may read what a simulation has just
        // recorded.
        let next = gpu.device.create_command_encoder(&Default::default());
        let before = std::mem::replace(target.encoder, next);
        gpu.queue.submit(Some(before.finish()));

        if self.bench.is_none() {
            let tracer = if self.levels {
                Tracer::with_levels(gpu, 1, 1, 64)?
            } else {
                Tracer::new(gpu, 1, 1, 64)?
            };
            self.bench = Some(Bench {
                pacer: Pacer::new(gpu, PIECE),
                developer: Developer::new(gpu, target.format),
                film: Film {
                    tracer,
                    seen: None,
                    coarse: COARSE[0],
                    old: true,
                    starts: 0,
                },
            });
        }
        let done = self.reconstruct(target, canvas, shown)?;
        let clear = self.clear.view().filter(|_| !self.raw);
        let Some(Bench {
            pacer,
            developer,
            film,
        }) = &mut self.bench
        else {
            return Ok(());
        };
        film.old |= shown.moved || film.seen.as_ref() != Some(shown.scene);
        if done {
            // With clear pictures before it, the film doesn't have to be quick.
            film.expose(target, pacer, canvas, shown, clear.is_none())?;
        }
        match clear {
            Some(clear) => {
                let film = done.then_some(&film.tracer);
                clear.show(target, developer, film, &shown.look, canvas);
            }
            None => developer.encode(
                gpu,
                target.encoder,
                &film.tracer,
                &shown.look,
                target.view,
                canvas,
            ),
        }
        Ok(())
    }

    /// Make a clear picture. Returns whether there is time for the film, because there are no clear
    /// pictures or more of them would show nothing new.
    fn reconstruct(
        &mut self,
        target: &mut Target<'_>,
        canvas: [u32; 2],
        shown: &Shown<'_>,
    ) -> Result<bool> {
        let Some(Bench { pacer, .. }) = self.bench.as_mut().filter(|_| !self.raw) else {
            return Ok(true);
        };
        let clear = match self.clear.get(target.gpu, target.patient) {
            Ok(Some(clear)) => clear,
            Ok(None) => return Ok(true),
            Err(error) => {
                log::error!("No ray reconstruction: {error:#}");
                self.raw = true;
                return Ok(true);
            }
        };
        let new = self.seen.is_none();
        let other = self.seen.as_ref() != Some(shown.scene);
        let moving = shown.moved || other || !clear.shows(canvas, shown.eye, shown.settings);
        if !moving && clear.is_done() {
            return Ok(true);
        }
        if new {
            clear.cut();
        }
        let shot = Shot {
            canvas,
            moving,
            patient: target.patient,
            lamps: has_lamps(shown.settings),
        };
        let tracer = clear.begin(target.gpu, shot)?;
        if other {
            tracer.set_scene(shown.scene).context("build the scene")?;
            self.seen = Some(shown.scene.clone());
        }
        (shown.hand_over)(target.gpu, tracer)?;
        tracer.set_eye(shown.eye);
        tracer.set_settings(shown.settings);
        clear.go_on(target, pacer, &shown.look, f64::INFINITY)?;
        Ok(false)
    }

    /// The switch for ray reconstruction.
    pub fn switch(&mut self, ui: &mut egui::Ui) {
        let mut clear = !self.raw;
        checkbox(ui, &mut clear, "Ray reconstruction");
        self.raw = !clear;
    }

    /// Let the user choose between this and a quick picture, for a tab that can draw both.
    pub fn choose(&mut self, ui: &mut egui::Ui, followed: &mut bool) {
        ui.horizontal(|ui| {
            if chip(ui, "Followed light", *followed) {
                *followed = true;
            }
            if chip(ui, "Quick", !*followed) {
                *followed = false;
            }
        });
        if *followed {
            self.switch(ui);
        }
    }

    /// Sizes of the pictures and passes of the film, as names and values.
    pub fn facts(&self) -> Vec<(&'static str, String)> {
        let mut facts = vec![];
        let size = |[width, height]: [u32; 2]| format!("{width} x {height}");
        if let Some(clear) = self.clear.view().filter(|_| !self.raw) {
            let [input, output] = clear.sizes().map(size);
            facts.push(("Followed", input));
            facts.push(("Made clear", output));
        }
        if let Some(Bench { film, .. }) = &self.bench {
            if facts.is_empty() {
                facts.push(("Followed", size(film.tracer.size())));
            }
            // An old one is still there, but nobody sees it.
            let passes = if film.old { 0 } else { film.tracer.passes() };
            facts.push(("Passes", passes.to_string()));
        }
        facts
    }
}

/// Whether paths start at the lamps as well.
fn has_lamps(settings: TraceSettings) -> bool {
    matches!(settings.method, Method::Joined(_))
}

impl Film {
    /// Follow some light. With `hurry`, the film is small while things move.
    fn expose(
        &mut self,
        target: &Target<'_>,
        pacer: &mut Pacer,
        canvas: [u32; 2],
        shown: &Shown<'_>,
        hurry: bool,
    ) -> Result<()> {
        let tracer = &mut self.tracer;
        let old = std::mem::take(&mut self.old) || !tracer.shows(shown.eye, shown.settings);
        // At rest it gets every pixel, and becomes clearer.
        let coarse = if old && hurry { self.coarse } else { 1 };
        let [width, height] = canvas.map(|side| side.div_ceil(coarse));
        if old || tracer.size() != [width, height] {
            let paths = if has_lamps(shown.settings) {
                lamp_paths([width, height])
            } else {
                64
            };
            tracer.resize(target.gpu, width, height, paths)?;
            if self.seen.as_ref() != Some(shown.scene) {
                tracer.set_scene(shown.scene).context("build the scene")?;
                self.seen = Some(shown.scene.clone());
            }
            (shown.hand_over)(target.gpu, tracer)?;
            tracer.set_eye(shown.eye);
            tracer.set_settings(shown.settings);
            self.starts += 1;
            tracer.next_frame(self.starts * PASSES);
        }
        let (mut time, mut passes) = (0.0, 0);
        while passes < PASSES
            && tracer.passes() < ENOUGH
            && (old || target.patient || time < FRAME[1])
        {
            time += pacer.pass(target.gpu, tracer)?;
            passes += 1;
        }
        if old && hurry && !target.patient {
            // As many pixels as there is time for.
            self.coarse = match time {
                time if time > FRAME[1] => (self.coarse + 1).min(COARSE[1]),
                time if time < FRAME[0] => (self.coarse - 1).max(1),
                _ => self.coarse,
            };
        }
        Ok(())
    }
}
