//! Ray reconstruction: a clear picture from the few paths of light that there is time for.

use std::thread::{self, JoinHandle};

use anyhow::{Result, anyhow};
use ferron_denoise::{Denoiser, Frame};
use ferron_gpu::{GpuContext, Pace};
use ferron_photons::volume::tracer::{Clear, Developer, Look, TraceSettings, Tracer};
use ferron_photons::volume::{LiveFilm, Pacer, scene::Eye};

use super::simulation::Target;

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

/// Pictures of something that rests before nothing more is gained.
const RESTING: u32 = 16;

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
    /// Whether scenes can have surfaces on a grid.
    levels: bool,
    view: Option<ClearView>,
    thread: Option<JoinHandle<Result<ClearView>>>,
}

impl ClearLater {
    pub fn new(budget: Budget, levels: bool) -> Self {
        Self {
            budget,
            levels,
            view: None,
            thread: None,
        }
    }

    /// The view if it is there. The first call starts to make it, and with `patient` it waits.
    pub fn get(&mut self, gpu: &GpuContext, patient: bool) -> Result<Option<&mut ClearView>> {
        if self.view.is_none() {
            let thread = self.thread.take().unwrap_or_else(|| {
                let (gpu, budget, levels) = (gpu.clone(), self.budget, self.levels);
                thread::spawn(move || ClearView::new(&gpu, budget, levels))
            });
            if !patient && !thread.is_finished() {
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
        self.view.as_ref().filter(|view| view.ready)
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

/// Follows one path from the eye for each pixel, and makes a clear picture of them with the help of
/// those before.
pub struct ClearView {
    budget: Budget,
    live: LiveFilm,
    denoiser: Denoiser,
    pace: Pace,
    /// How large pictures are, in parts of the canvas: the live ones while things move, and the
    /// clear ones.
    detail: u32,
    share: u32,
    shot: Shot,
    /// Milliseconds that the picture has taken so far.
    took: f64,
    /// Pictures since something moved.
    resting: u32,
    /// Whether there is a picture to show.
    ready: bool,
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

impl ClearView {
    pub fn new(gpu: &GpuContext, budget: Budget, levels: bool) -> Result<Self> {
        let small = [2; 2];
        let live = if levels {
            LiveFilm::with_levels(gpu, small, 64)?
        } else {
            LiveFilm::new(gpu, small, 64)?
        };
        Ok(Self {
            budget,
            live,
            denoiser: Denoiser::new(gpu, small, small)?,
            pace: Pace::new(gpu, budget.network, 1, FIRST, u32::MAX),
            detail: 3,
            share: *PARTS.start(),
            shot: Shot {
                canvas: small,
                moving: false,
                patient: false,
                lamps: false,
            },
            took: 0.0,
            resting: 0,
            ready: false,
        })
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
        self.resting >= RESTING
    }

    /// Whether the picture that is in the works is one of something that moves.
    pub fn moves(&self) -> bool {
        self.shot.moving
    }

    /// Forget the pictures so far, after a cut to another scene.
    pub fn cut(&mut self) {
        self.live.cut();
        self.denoiser.cut();
        self.ready = false;
    }

    /// Begin a picture. The scene, the eye and the settings of the tracer may change now.
    pub fn begin(&mut self, gpu: &GpuContext, shot: Shot) -> Result<&mut Tracer> {
        if shot.patient {
            (self.detail, self.share) = (WHOLE / 2, WHOLE);
        } else {
            let fitting = f64::from(self.pace.size(0));
            // Nothing else needs the graphics card while things rest.
            let more = if shot.moving {
                1.0
            } else {
                Budget::default().network / self.budget.network
            };
            self.share = next_share(self.share, shot.canvas, more * fitting);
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
        let paths = if shot.lamps { lamp_paths(input) } else { 64 };
        self.live.resize(gpu, input, paths)?;
        if self.denoiser.sizes() != [input, output] {
            self.denoiser.resize(gpu, input, output)?;
        }
        if shot.moving {
            self.resting = 0;
        }
        self.shot = shot;
        self.took = 0.0;
        Ok(self.live.tracer())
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
            self.detail = next_detail(self.detail, self.took, self.budget.light);
        }
        self.resting += u32::from(!self.shot.moving);

        let guides = self.live.guides();
        let view = |texture: &wgpu::Texture| texture.create_view(&Default::default());
        self.pace.start(target.encoder);
        self.denoiser.encode(
            gpu,
            target.encoder,
            &Frame {
                light: &view(self.live.light()),
                diffuse: &view(guides.diffuse()),
                specular: &view(guides.specular()),
                normal: &view(guides.normal()),
                motion: &view(guides.motion()),
                jitter: self.live.jitter(),
                exposure: look.exposure,
            },
        );
        let [_, output] = self.denoiser.sizes();
        self.pace.stop(target.encoder, 0, pixels(output));
        self.ready = true;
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
        let clear = Clear {
            picture: &self.denoiser.picture().create_view(&Default::default()),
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
        self.denoiser.sizes()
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
