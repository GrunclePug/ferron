//! Ray reconstruction: a clear picture from the few paths of light that there is time for.
//!
//! On RTX cards that is the work of NVIDIA's DLSS, if the studio was built with it. Everywhere else,
//! and if one wants to, it is that of the network in `ferron-denoise`.

use std::cmp::Ordering;
use std::thread::{self, JoinHandle};

use anyhow::{Context, Result, anyhow};
use ferron_denoise::dlss::{Colours, Dlss, Quality, RayReconstruction};
use ferron_denoise::{Denoiser, Frame};
use ferron_gpu::{GpuContext, Pace};
use ferron_photons::volume::clock::{Clock, Moment};
use ferron_photons::volume::tracer::{Clear, Developer, Look, TraceSettings, Tracer};
use ferron_photons::volume::{Grids, LiveFilm, Pacer, scene::Eye};

use super::simulation::Target;
use super::widgets::{checkbox, chip};

/// Milliseconds that a picture may take while things move.
#[derive(Debug, Clone, Copy)]
pub struct Budget {
    /// To follow light.
    pub light: f64,
    /// To make a picture of it clear.
    pub network: f64,
}

impl Default for Budget {
    /// For a scene that needs the graphics card for nothing else.
    fn default() -> Self {
        Self {
            light: 8.0,
            network: 12.0,
        }
    }
}

/// Pixels of the first clear picture, before anything is known about the speed.
const FIRST: u32 = 1 << 18;

/// Sides of pictures are this many parts of the side of the canvas, at least and at most.
const PARTS: std::ops::RangeInclusive<u32> = 2..=8;
const WHOLE: u32 = *PARTS.end();

/// Pictures of something that rests before nothing more is gained. DLSS remembers more of them.
const RESTING: u32 = 16;
const RESTING_DLSS: u32 = 64;

/// DLSS forgets all pictures if it gets a different number of pixels. So that many pictures in a
/// row have to be too slow before there are fewer pixels, or quick enough for more.
const TOO_SLOW: u32 = 12;
const QUICK_ENOUGH: u32 = 60;

/// After this many passes at rest, a film is as close to the right picture as a clear picture is. That
/// goes from 250 to 1,000 in the scenes of `make denoise-compare`.
const EVEN: f32 = 512.0;

/// What a picture is for.
#[derive(Debug, Clone, Copy)]
pub struct Shot {
    /// Pixels of the canvas.
    pub canvas: [u32; 2],
    /// Whether things move, so that the picture has to be quick.
    pub moving: bool,
    /// Whether every run has to do the same, however fast the graphics card is.
    pub patient: bool,
    /// Whether light is followed from the lamps as well.
    pub lamps: bool,
}

/// A [`ClearView`] that another thread makes, because that takes a second.
#[derive(Default)]
pub struct ClearLater {
    budget: Budget,
    /// What scenes can have on a grid.
    grids: Grids,
    /// Whether the pictures are of single moments of light on its way.
    moments: bool,
    /// Whether to do it without DLSS, and whether there is a choice.
    own: bool,
    has_dlss: bool,
    view: Option<ClearView>,
    thread: Option<JoinHandle<Result<ClearView>>>,
}

impl ClearLater {
    pub fn new(budget: Budget, grids: Grids) -> Self {
        Self {
            budget,
            grids,
            moments: false,
            own: false,
            has_dlss: false,
            view: None,
            thread: None,
        }
    }

    /// Whether pictures show single moments of light on its way, see [`ClearView::set_moment`].
    pub fn set_moments(&mut self, moments: bool) {
        self.moments = moments;
    }

    /// The view if it is there. The first call starts to make it. If the target is patient, it
    /// waits.
    pub fn get(&mut self, target: &Target<'_>) -> Result<Option<&mut ClearView>> {
        self.has_dlss = target.dlss.is_some();
        let dlss = target.dlss.filter(|_| !self.own);
        // There is a new choice.
        if self
            .view
            .as_ref()
            .is_some_and(|view| view.has_dlss() != dlss.is_some() || view.moments != self.moments)
        {
            self.view = None;
        }
        if self.view.is_none() {
            let thread = self.thread.take().unwrap_or_else(|| {
                let (gpu, dlss) = (target.gpu.clone(), dlss.cloned());
                let (budget, grids, moments) = (self.budget, self.grids, self.moments);
                thread::spawn(move || ClearView::new(&gpu, dlss, budget, grids, moments))
            });
            if !target.patient && !thread.is_finished() {
                self.thread = Some(thread);
                return Ok(None);
            }
            let made = thread.join().map_err(|_| anyhow!("the thread stopped"))?;
            self.view = Some(made?);
        }
        Ok(self.view.as_mut())
    }

    /// The view if there is something to see in it.
    pub fn view(&self) -> Option<&ClearView> {
        self.view.as_ref().filter(|view| view.shown.is_some())
    }

    /// The switch for clear pictures, and what makes them if there is a choice.
    pub fn switch(&mut self, ui: &mut egui::Ui, raw: &mut bool) {
        let mut clear = !*raw;
        checkbox(ui, &mut clear, "Ray reconstruction");
        *raw = !clear;
        if clear && self.has_dlss {
            ui.horizontal(|ui| {
                if chip(ui, "NVIDIA DLSS", !self.own) {
                    self.own = false;
                }
                if chip(ui, "ferron's network", self.own) {
                    self.own = true;
                }
            });
        }
    }
}

impl Drop for ClearLater {
    /// The driver must not be busy when the program ends.
    fn drop(&mut self) {
        if let Some(thread) = self.thread.take() {
            // If it failed, nobody wants to know any more.
            let _ = thread.join();
        }
    }
}

/// What makes pictures clear.
enum Cleaner {
    Network(Box<Network>),
    Dlss(Box<Nvidia>),
}

/// Our own network. It can work with any number of pixels.
struct Network {
    denoiser: Denoiser,
    /// How large pictures are, in parts of the canvas: the live ones while things move, and the
    /// clear ones.
    detail: u32,
    share: u32,
}

/// DLSS always fills the whole canvas, from one of five sizes.
struct Nvidia {
    dlss: Dlss,
    /// Made for the first picture, because it depends on the size.
    made: Option<RayReconstruction>,
    /// The one that `made` is for.
    quality: Quality,
    /// The one that the last pictures had time for, and how many those were.
    fitting: (Quality, u32),
}

/// Follows one path from the eye for each pixel, and makes a clear picture of them with the help of
/// those before.
pub struct ClearView {
    budget: Budget,
    moments: bool,
    live: LiveFilm,
    cleaner: Cleaner,
    pace: Pace,
    shot: Shot,
    /// Milliseconds that the picture has taken so far.
    took: f64,
    /// Pictures since something moved.
    resting: u32,
    /// The last picture.
    shown: Option<wgpu::Texture>,
}

/// Parts of a canvas, as an even number of pixels.
fn part_of(canvas: [u32; 2], parts: u32) -> [u32; 2] {
    canvas.map(|side| (side * parts).div_ceil(WHOLE).max(2).next_multiple_of(2))
}

fn pixels([width, height]: [u32; 2]) -> u32 {
    width * height
}

/// Paths from the lamps for a live picture: with fewer, patterns of light are too noisy, and more cost
/// more time than they are worth.
pub fn lamp_paths(size: [u32; 2]) -> u32 {
    pixels(size).clamp(1 << 14, 1 << 18).next_multiple_of(64)
}

/// How many parts of the canvas the next live pictures get, after one took `took` milliseconds and
/// has `light`.
fn next_detail(detail: u32, took: f64, light: f64) -> u32 {
    let fits = |parts: u32| took * f64::from(parts * parts) / f64::from(detail * detail);
    let mut next = detail;
    // Not up and down all the time.
    while next < WHOLE && fits(next + 1) < 0.9 * light {
        next += 1;
    }
    while next > *PARTS.start() && fits(next) > 1.25 * light {
        next -= 1;
    }
    next
}

/// How many parts of the canvas the next clear pictures get, if there is time for `fitting` pixels.
fn next_share(share: u32, canvas: [u32; 2], fitting: f64) -> u32 {
    let size = |parts| f64::from(pixels(part_of(canvas, parts)));
    let mut next = share;
    while next < WHOLE && size(next + 1) < 0.85 * fitting {
        next += 1;
    }
    while next > *PARTS.start() && size(next) > 1.25 * fitting {
        next -= 1;
    }
    next
}

/// The most pixels that light has time for with DLSS, after a picture took `took` milliseconds of
/// light. Pictures from less than half the size are much worse, so those are only for when half would
/// take more than what our own network and light need together. More than half gains little, so it
/// has to fit into the time for light.
fn fitting_quality(quality: Quality, took: f64, budget: Budget) -> Quality {
    let pixels = |quality: Quality| quality.part() * quality.part();
    let mut best = Quality::Third;
    for other in Quality::ALL {
        let time = if other > Quality::Half {
            budget.light
        } else {
            // DLSS needs a small part of the time of our network.
            budget.light + 0.75 * budget.network
        };
        // Not up and down all the time.
        let slack = match other.cmp(&quality) {
            Ordering::Less => 1.0,
            Ordering::Equal => 1.25,
            Ordering::Greater => 0.8,
        };
        if took * pixels(other) / pixels(quality) <= slack * time {
            best = other;
        }
    }
    best
}

impl Network {
    fn new(gpu: &GpuContext) -> Result<Self> {
        let small = [2; 2];
        Ok(Self {
            denoiser: Denoiser::new(gpu, small, small)?,
            detail: 3,
            share: *PARTS.start(),
        })
    }

    /// Get ready for a picture if there is time to clean `fitting` pixels. Returns the pixels that
    /// have to come in.
    fn begin(&mut self, gpu: &GpuContext, shot: Shot, fitting: f64) -> Result<[u32; 2]> {
        if shot.patient {
            (self.detail, self.share) = (WHOLE / 2, WHOLE);
        } else {
            self.share = next_share(self.share, shot.canvas, fitting);
        }
        let output = part_of(shot.canvas, self.share);
        let input = if shot.moving {
            let wanted = part_of(shot.canvas, self.detail);
            [0, 1].map(|i| {
                let least = output[i].div_ceil(3).next_multiple_of(2);
                wanted[i].clamp(least, output[i])
            })
        } else {
            output
        };
        if self.denoiser.sizes() != [input, output] {
            self.denoiser.resize(gpu, input, output)?;
        }
        Ok(input)
    }
}

impl Nvidia {
    fn new(dlss: Dlss) -> Self {
        Self {
            dlss,
            made: None,
            quality: Quality::Half,
            fitting: (Quality::Half, 0),
        }
    }

    /// The same as [`Network::begin`].
    fn begin(&mut self, gpu: &GpuContext, shot: Shot) -> Result<[u32; 2]> {
        let (fitting, pictures) = self.fitting;
        let enough = if fitting < self.quality {
            TOO_SLOW
        } else {
            QUICK_ENOUGH
        };
        let next = match shot.patient {
            true => Quality::Half,
            false if fitting != self.quality && pictures >= enough => fitting,
            false => self.quality,
        };
        if let Some(made) = &self.made
            && next == self.quality
            && made.sizes()[1] == shot.canvas
        {
            return Ok(made.sizes()[0]);
        }
        // The old one needs much memory.
        self.made = None;
        (self.quality, self.fitting) = (next, (next, 0));
        let made = RayReconstruction::new(gpu, &self.dlss, Colours::Xyz, next, shot.canvas)?;
        Ok(self.made.insert(made).sizes()[0])
    }

    /// Remember that light took so many milliseconds.
    fn learn(&mut self, took: f64, budget: Budget) {
        let fitting = fitting_quality(self.quality, took, budget);
        let (before, pictures) = self.fitting;
        self.fitting = (fitting, if fitting == before { pictures + 1 } else { 1 });
    }
}

impl ClearView {
    fn new(
        gpu: &GpuContext,
        dlss: Option<Dlss>,
        budget: Budget,
        grids: Grids,
        moments: bool,
    ) -> Result<Self> {
        let small = [2; 2];
        Ok(Self {
            budget,
            moments,
            live: if moments {
                LiveFilm::of_moments(gpu, small, 64, grids)?
            } else {
                LiveFilm::with_grids(gpu, small, 64, grids)?
            },
            cleaner: match dlss {
                Some(dlss) => Cleaner::Dlss(Box::new(Nvidia::new(dlss))),
                None => Cleaner::Network(Box::new(Network::new(gpu)?)),
            },
            pace: Pace::new(gpu, budget.network, 1, FIRST, u32::MAX),
            shot: Shot {
                canvas: small,
                moving: false,
                patient: false,
                lamps: false,
            },
            took: 0.0,
            resting: 0,
            shown: None,
        })
    }

    /// Whether DLSS makes the pictures.
    pub fn has_dlss(&self) -> bool {
        matches!(self.cleaner, Cleaner::Dlss(_))
    }

    /// Whether the pictures show what this eye sees with these settings on this canvas.
    pub fn shows(&self, canvas: [u32; 2], eye: Eye, settings: TraceSettings) -> bool {
        self.shot.canvas == canvas && self.live.shows(eye, settings)
    }

    /// Whether the last picture is done. When things rest, there is no need to wait for that.
    pub fn is_whole(&self) -> bool {
        self.live.is_whole()
    }

    /// Whether more pictures of something that rests would show nothing new.
    pub fn is_done(&self) -> bool {
        self.resting
            >= match self.cleaner {
                Cleaner::Network(_) => RESTING,
                Cleaner::Dlss(_) => RESTING_DLSS,
            }
    }

    /// Whether the picture that is in the works is one of something that moves.
    pub fn moves(&self) -> bool {
        self.shot.moving
    }

    /// Forget the pictures so far, after a cut to another scene.
    pub fn cut(&mut self) {
        self.live.cut();
        match &mut self.cleaner {
            Cleaner::Network(network) => network.denoiser.cut(),
            Cleaner::Dlss(nvidia) => {
                if let Some(made) = &mut nvidia.made {
                    made.cut();
                }
            }
        }
        self.shown = None;
    }

    /// Begin a picture. The scene, the eye and the settings of the tracer may change now.
    pub fn begin(&mut self, gpu: &GpuContext, shot: Shot) -> Result<&mut Tracer> {
        // Nothing else needs the graphics card while things rest.
        let more = if shot.moving {
            1.0
        } else {
            Budget::default().network / self.budget.network
        };
        let fitting = more * f64::from(self.pace.size(0));
        let input = match &mut self.cleaner {
            Cleaner::Network(network) => network.begin(gpu, shot, fitting)?,
            Cleaner::Dlss(nvidia) => nvidia.begin(gpu, shot)?,
        };
        let paths = if shot.lamps { lamp_paths(input) } else { 64 };
        self.live.resize(gpu, input, paths)?;
        if shot.moving {
            self.resting = 0;
        }
        self.shot = shot;
        self.took = 0.0;
        Ok(self.live.tracer())
    }

    /// What moment the picture shows that has just begun, if it is one of light on its way.
    pub fn set_moment(&mut self, clock: Clock, moment: Moment) {
        self.live.set_moment(clock, moment);
    }

    /// Go on with the picture for about `limit` milliseconds, and make it clear once it is whole.
    pub fn go_on(
        &mut self,
        target: &mut Target<'_>,
        pacer: &mut Pacer,
        look: &Look,
        limit: f64,
    ) -> Result<()> {
        let gpu = target.gpu;
        let until = self.took + limit;
        loop {
            let (whole, time) = self.live.piece(gpu, pacer, look)?;
            self.took += time;
            if whole {
                break;
            }
            // Without a clock, all pieces are done at once.
            if self.took >= until && !self.shot.patient {
                return Ok(());
            }
        }
        if self.shot.moving && !self.shot.patient && self.took > 0.0 {
            match &mut self.cleaner {
                Cleaner::Network(network) => {
                    network.detail = next_detail(network.detail, self.took, self.budget.light);
                }
                Cleaner::Dlss(nvidia) => nvidia.learn(self.took, self.budget),
            }
        }
        self.resting += u32::from(!self.shot.moving);

        let guides = self.live.guides();
        let view = |texture: &wgpu::Texture| texture.create_view(&Default::default());
        let frame = Frame {
            light: &view(self.live.light()),
            diffuse: &view(guides.diffuse()),
            specular: &view(guides.specular()),
            normal: &view(guides.normal()),
            motion: &view(guides.motion()),
            jitter: self.live.jitter(),
            exposure: look.exposure,
        };
        self.pace.start(target.encoder);
        let output = pixels(self.sizes()[1]);
        self.shown = Some(match &mut self.cleaner {
            Cleaner::Network(network) => {
                let denoiser = &mut network.denoiser;
                denoiser.encode(gpu, target.encoder, &frame);
                self.pace.stop(target.encoder, 0, output);
                denoiser.picture().clone()
            }
            Cleaner::Dlss(nvidia) => {
                let made = nvidia
                    .made
                    .as_mut()
                    .context("a picture has to begin first")?;
                made.run(gpu, target.encoder, &frame)?;
                self.pace.stop(target.encoder, 0, output);
                // Right away, so that nothing else counts as a part of it.
                let next = gpu.device.create_command_encoder(&Default::default());
                let done = std::mem::replace(target.encoder, next);
                gpu.queue.submit(Some(done.finish()));
                made.picture().clone()
            }
        });
        Ok(())
    }

    /// Show the last picture. If there is a film of the same, it counts more with each pass, so that
    /// the picture ends up exactly right.
    pub fn show(
        &self,
        target: &mut Target<'_>,
        developer: &mut Developer,
        film: Option<&Tracer>,
        look: &Look,
        canvas: [u32; 2],
    ) {
        let Some(shown) = &self.shown else {
            return;
        };
        let clear = Clear {
            picture: &shown.create_view(&Default::default()),
            live: &self.live,
            film: film.filter(|film| film.passes() > 0).map(|film| {
                let passes = film.passes() as f32;
                (film, passes / (passes + EVEN))
            }),
        };
        developer.encode_clear(
            target.gpu,
            target.encoder,
            &clear,
            look,
            target.view,
            canvas,
        );
    }

    /// Pixels of the last live picture and of the clear one.
    pub fn sizes(&self) -> [[u32; 2]; 2] {
        match &self.cleaner {
            Cleaner::Network(network) => network.denoiser.sizes(),
            Cleaner::Dlss(nvidia) => {
                let made = nvidia.made.as_ref();
                made.map_or([[1; 2]; 2], RayReconstruction::sizes)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_follow_the_time() {
        for (detail, took, next) in [
            // Just right, and nearly so.
            (4, 8.0, 4),
            (4, 9.9, 4),
            (4, 5.0, 4),
            // Time for (5 / 4)² = 1.56 times as many pixels.
            (4, 4.5, 5),
            (4, 0.1, 8),
            (4, 40.0, 2),
            (2, 400.0, 2),
        ] {
            assert_eq!(next_detail(detail, took, 8.0), next, "{detail} {took}");
        }
        let budget = Budget {
            light: 4.0,
            network: 8.0,
        };
        for (quality, took, next) in [
            (Quality::Half, 8.0, Quality::Half),
            (Quality::Half, 12.4, Quality::Half),
            (Quality::Half, 12.6, Quality::Third),
            // Two thirds are 1.8 times as many pixels, and all of them 4 times.
            (Quality::Half, 2.3, Quality::More),
            (Quality::Half, 1.7, Quality::TwoThirds),
            (Quality::Half, 0.7, Quality::All),
            (Quality::All, 4.9, Quality::All),
            (Quality::All, 5.1, Quality::TwoThirds),
            (Quality::All, 20.0, Quality::Half),
            (Quality::All, 50.0, Quality::Third),
            (Quality::Third, 3.0, Quality::Half),
            (Quality::Third, 100.0, Quality::Third),
        ] {
            let fitting = fitting_quality(quality, took, budget);
            assert_eq!(fitting, next, "{quality:?} {took}");
        }
        const CANVAS: [u32; 2] = [2560, 1440];
        let whole = pixels(CANVAS);
        for (share, fitting, next) in [
            (2, whole, 7),
            (8, whole, 8),
            (2, 2 * whole, 8),
            (8, whole / 2, 6),
            (6, whole / 2, 6),
            (8, 0, 2),
        ] {
            assert_eq!(
                next_share(share, CANVAS, f64::from(fitting)),
                next,
                "{share} {fitting}"
            );
        }
        assert_eq!(part_of([1281, 721], 8), [1282, 722]);
        assert_eq!(part_of([1, 1], 2), [2, 2]);
    }
}
