//! Clear pictures from the few paths of light that there is time for, by the tracer of `ferron-photons`.

use anyhow::Result;
use ferron_denoise::Frame;
use ferron_denoise::dlss::Dlss;
use ferron_gpu::GpuContext;
use ferron_photons::volume::clock::{Clock, Moment};
use ferron_photons::volume::tracer::{Clear, Developer, Look, TraceSettings, Tracer};
use ferron_photons::volume::{Grids, LiveFilm, Pacer, scene::Eye};

use super::cleaner::{Budget, Choice, Cleaner, Shot, pixels};
use super::simulation::Target;
use super::worker::Worker;

/// Pictures of something that rests before nothing more is gained. DLSS remembers more of them.
const RESTING: u32 = 16;
const RESTING_DLSS: u32 = 64;

/// After this many passes at rest, a film is as close to the right picture as a clear picture is. That
/// goes from 250 to 1,000 in the scenes of `make denoise-compare`.
const EVEN: f32 = 512.0;

/// A [`ClearView`] that another thread makes, because that takes a second.
#[derive(Default)]
pub struct ClearLater {
    budget: Budget,
    /// What scenes can have on a grid.
    grids: Grids,
    /// Whether the pictures are of single moments of light on its way.
    moments: bool,
    choice: Choice,
    view: Option<ClearView>,
    worker: Worker<ClearView>,
}

impl ClearLater {
    pub fn new(budget: Budget, grids: Grids) -> Self {
        Self {
            budget,
            grids,
            moments: false,
            choice: Choice::default(),
            view: None,
            worker: Worker::default(),
        }
    }

    /// Whether pictures show single moments of light on its way, see [`ClearView::set_moment`].
    pub fn set_moments(&mut self, moments: bool) {
        self.moments = moments;
    }

    /// The view if it is there. The first call starts to make it. If the target is patient, it
    /// waits.
    pub fn get(&mut self, target: &Target<'_>) -> Result<Option<&mut ClearView>> {
        let dlss = self.choice.pick(target);
        // There is a new choice.
        if self
            .view
            .as_ref()
            .is_some_and(|view| view.has_dlss() != dlss.is_some() || view.moments != self.moments)
        {
            self.view = None;
        }
        if self.view.is_none() {
            if !self.worker.is_busy() {
                let (gpu, dlss) = (target.gpu.clone(), dlss.cloned());
                let (budget, grids, moments) = (self.budget, self.grids, self.moments);
                self.worker =
                    Worker::new(move || ClearView::new(&gpu, dlss, budget, grids, moments));
            }
            self.view = self.worker.take(target.patient)?;
        }
        Ok(self.view.as_mut())
    }

    /// The view if there is something to see in it.
    pub fn view(&self) -> Option<&ClearView> {
        self.view.as_ref().filter(|view| view.shown.is_some())
    }

    /// The switch for clear pictures, and what makes them if there is a choice.
    pub fn switch(&mut self, ui: &mut egui::Ui, raw: &mut bool) {
        self.choice.switch(ui, raw);
    }
}

/// Follows one path from the eye for each pixel, and makes a clear picture of them with the help of
/// those before.
pub struct ClearView {
    moments: bool,
    live: LiveFilm,
    cleaner: Cleaner,
    shot: Shot,
    /// Milliseconds that the picture has taken so far.
    took: f64,
    /// Pictures since something moved.
    resting: u32,
    /// The last picture.
    shown: Option<wgpu::Texture>,
}

/// Paths from the lamps for a live picture: with fewer, patterns of light are too noisy, and more cost
/// more time than they are worth.
pub fn lamp_paths(size: [u32; 2]) -> u32 {
    pixels(size).clamp(1 << 14, 1 << 18).next_multiple_of(64)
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
            moments,
            live: if moments {
                LiveFilm::of_moments(gpu, small, 64, grids)?
            } else {
                LiveFilm::with_grids(gpu, small, 64, grids)?
            },
            cleaner: Cleaner::new(gpu, dlss, budget)?,
            shot: Shot {
                canvas: small,
                moving: false,
                patient: false,
            },
            took: 0.0,
            resting: 0,
            shown: None,
        })
    }

    /// Whether DLSS makes the pictures.
    pub fn has_dlss(&self) -> bool {
        self.cleaner.has_dlss()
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
            >= if self.has_dlss() {
                RESTING_DLSS
            } else {
                RESTING
            }
    }

    /// Whether the picture that is in the works is one of something that moves.
    pub fn moves(&self) -> bool {
        self.shot.moving
    }

    /// Forget the pictures so far, after a cut to another scene.
    pub fn cut(&mut self) {
        self.live.cut();
        self.cleaner.cut();
        self.shown = None;
    }

    /// Begin a picture. The scene, the eye and the settings of the tracer may change now. `lamps` says
    /// whether light is followed from the lamps as well.
    pub fn begin(&mut self, gpu: &GpuContext, shot: Shot, lamps: bool) -> Result<&mut Tracer> {
        let input = self.cleaner.begin(gpu, shot)?;
        let paths = if lamps { lamp_paths(input) } else { 64 };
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
            self.cleaner.learn(self.took);
        }
        self.resting += u32::from(!self.shot.moving);

        let guides = self.live.guides();
        let view = |texture: &wgpu::Texture| texture.create_view(&Default::default());
        let frame = Frame {
            light: &view(self.live.light()),
            knows_noise: false,
            diffuse: &view(guides.diffuse()),
            specular: &view(guides.specular()),
            normal: &view(guides.normal()),
            motion: &view(guides.motion()),
            mirrored_motion: None,
            jitter: self.live.jitter(),
            exposure: look.exposure,
        };
        self.shown = Some(self.cleaner.encode(gpu, target.encoder, &frame)?);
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
        self.cleaner.sizes()
    }
}
