//! Pictures of a visit: photons, a denoiser, and an eye that gets used to the light.

use std::time::Instant;

use anyhow::Result;
use ferron_denoise::dlss::Dlss;
use ferron_denoise::{Frame, halton};
use ferron_gpu::{GpuContext, Pace};
use ferron_light::{Effort, Eye, Live, Look, News, Reference, Sight, SightKind, Stage, Way};

use super::super::cleaner::{Budget, Choice, Cleaner, Shot};
use super::super::simulation::{Canvas, Target};
use super::super::worker::Worker;
use super::fire::Flames;
use super::visit::Visit;

/// Milliseconds for a picture. A game at 60 pictures per second has 16.7 for everything. DLSS and the eye need 2 to 4
/// of them at 2560x1440, so light from half the size may take up to 13.7.
const BUDGET: Budget = Budget {
    light: 9.0,
    network: 7.0,
    half: 11.0,
};

/// Paths of the exact tracer in one go, at first and most without a clock.
const FIRST: u32 = 1 << 14;
const BLIND: u32 = 1 << 18;

/// How the picture is made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    /// By photons, as a game does.
    Live,
    /// By the exact tracer, while everything stands still.
    Exact,
}

/// The picture that is exactly right in the end.
struct Exact {
    film: Reference,
    pace: Pace,
    eye: Eye,
    changes: u64,
    row: u32,
}

/// What the graphics card needs for a visit.
pub struct Show {
    stage: Stage,
    flames: Flames,
    live: Live,
    cleaner: Option<Cleaner>,
    new_cleaner: Worker<Cleaner>,
    sight: Option<Sight>,
    exact: Option<Exact>,
    /// Pictures so far, for the places in the pixels.
    count: u32,
    /// The last picture, and what comes from the graphics card about it.
    picture: Option<wgpu::Texture>,
    /// Whether a denoiser has made it.
    is_cleaned: bool,
    news: News,
    white: f32,
    drawn: Option<Instant>,
    is_exact: bool,
    /// Whether light keeps its number of pixels, however long it takes.
    pub holds_size: bool,
}

impl Show {
    /// Bring a visit to the graphics card.
    pub fn new(gpu: &GpuContext, dlss: Option<Dlss>, visit: &mut Visit) -> Result<Self> {
        let mut flames = Flames::default();
        visit.follow_fire(flames.make(gpu, visit.camp(), true)?);
        let mut stage = Stage::new(gpu, &mut visit.place.world, Way::best(gpu))?;
        // A fire that burns already is in the first shaders.
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        flames.follow(gpu, &mut encoder, &mut stage, visit.camp())?;
        gpu.queue.submit(Some(encoder.finish()));
        let mut effort = Effort::default();
        if stage.way() == Way::Hardware {
            // The house has so many leaves that the usual number of cells would mean to forget and find
            // them again all the time.
            effort.cells = 1 << 21;
        }
        let mut live = Live::new(gpu, &stage, [2; 2], effort)?;
        live.measure(gpu);
        Ok(Self {
            stage,
            flames,
            live,
            cleaner: Some(Cleaner::new(gpu, dlss, BUDGET)?),
            new_cleaner: Worker::default(),
            sight: None,
            exact: None,
            count: 0,
            picture: None,
            is_cleaned: false,
            news: News::default(),
            white: visit.place.white,
            drawn: None,
            is_exact: false,
            holds_size: false,
        })
    }

    /// Begin again after a jump.
    pub fn cut(&mut self) {
        if let Some(cleaner) = &mut self.cleaner {
            cleaner.cut();
        }
        if let Some(sight) = &mut self.sight {
            sight.cut();
        }
    }

    /// Draw the next picture.
    pub fn draw(
        &mut self,
        target: &mut Target<'_>,
        canvas: &Canvas,
        visit: &mut Visit,
        kind: SightKind,
        choice: Option<&mut Choice>,
        way: Method,
    ) -> Result<()> {
        let gpu = target.gpu;
        let eye = visit.person.eye();
        let size = [canvas.width, canvas.height];
        visit.follow_fire(self.flames.make(gpu, visit.camp(), target.patient)?);
        let (stage, encoder) = (&mut self.stage, &mut *target.encoder);
        stage.update(gpu, encoder, &mut visit.place.world)?;
        if (self.flames).follow(gpu, encoder, stage, visit.camp())? {
            visit.changes += 1;
        }
        let sight = self
            .sight
            .get_or_insert_with(|| Sight::new(gpu, kind, target.format));
        sight.set_kind(kind);
        if let Some(white) = sight.white(gpu, target.patient)? {
            self.white = white;
        }
        self.is_exact = way == Method::Exact;
        let picture = match way {
            Method::Exact => {
                self.is_cleaned = false;
                self.expose(target, size, eye, visit.changes)?
            }
            Method::Live => {
                self.exact = None;
                self.is_cleaned = true;
                self.follow(target, size, eye, choice)?
            }
        };
        self.picture = Some(picture);
        let dt = self.drawn.replace(canvas.now).map_or(0.0, |before| {
            canvas.now.duration_since(before).as_secs_f32()
        });
        self.show(target, canvas, eye, dt.min(0.1));
        Ok(())
    }

    /// Let the eye see the last picture.
    pub fn show(&mut self, target: &mut Target<'_>, canvas: &Canvas, eye: Eye, dt: f32) {
        if let (Some(sight), Some(picture)) = (&mut self.sight, &self.picture) {
            sight.encode(
                target.gpu,
                target.encoder,
                Look {
                    light: picture,
                    uncut: self.is_cleaned.then(|| self.live.light()),
                    motion: self.is_cleaned.then(|| self.live.motion()),
                    mirrored_motion: self.is_cleaned.then(|| self.live.mirrored_motion()),
                    matte: Some(self.live.diffuse()),
                    fov: eye.fov,
                    dt,
                },
                (target.view, [canvas.width, canvas.height]),
            );
        }
    }

    /// Send photons, and make the picture clear if there is a `choice` of what does that.
    fn follow(
        &mut self,
        target: &mut Target<'_>,
        canvas: [u32; 2],
        eye: Eye,
        choice: Option<&mut Choice>,
    ) -> Result<wgpu::Texture> {
        let gpu = target.gpu;
        let exposure = 1.0 / self.white.max(1e-9);
        let jitter = halton(self.count);
        self.count = self.count.wrapping_add(1);
        let mut news = self.live.news(gpu, target.patient)?.clone();
        if target.patient {
            // Pictures that have to be the same each time show no clock.
            for (_, time) in &mut news.times {
                *time = 0.0;
            }
        }
        if news != self.news {
            self.news = news;
            let took = self.light_time();
            if let Some(cleaner) = self.cleaner.as_mut().filter(|_| took > 0.0) {
                cleaner.learn(took);
            }
        }
        if let Some(cleaner) = self.new_cleaner.take(target.patient)? {
            self.cleaner = Some(cleaner);
        }
        let is_clear = choice.is_some();
        if let Some(choice) = choice {
            let dlss = choice.pick(target);
            let is_same = |cleaner: &Cleaner| cleaner.has_dlss() == dlss.is_some();
            if !self.cleaner.as_ref().is_some_and(is_same) && !self.new_cleaner.is_busy() {
                let (gpu, dlss) = (gpu.clone(), dlss.cloned());
                self.new_cleaner = Worker::new(move || Cleaner::new(&gpu, dlss, BUDGET));
            }
        }
        let shot = Shot {
            canvas,
            moving: true,
            patient: target.patient || self.holds_size,
        };
        let input = match &mut self.cleaner {
            Some(cleaner) => cleaner.begin(gpu, shot)?,
            None => canvas.map(|side| side.div_ceil(2)),
        };
        self.live.resize(gpu, input)?;
        self.live.set_waits(target.patient);
        self.live
            .encode(gpu, target.encoder, &self.stage, eye, jitter, exposure)?;
        let Some(cleaner) = self.cleaner.as_mut().filter(|_| is_clear) else {
            self.is_cleaned = false;
            return Ok(self.live.light().clone());
        };
        let view = |texture: &wgpu::Texture| texture.create_view(&Default::default());
        let frame = Frame {
            light: &view(self.live.light()),
            knows_noise: true,
            diffuse: &view(self.live.diffuse()),
            specular: &view(self.live.specular()),
            normal: &view(self.live.normal()),
            motion: &view(self.live.motion()),
            mirrored_motion: Some(&view(self.live.mirrored_motion())),
            jitter,
            exposure,
        };
        cleaner.encode(gpu, target.encoder, &frame)
    }

    /// Go on with the exact picture for a few milliseconds.
    fn expose(
        &mut self,
        target: &mut Target<'_>,
        size: [u32; 2],
        eye: Eye,
        changes: u64,
    ) -> Result<wgpu::Texture> {
        let gpu = target.gpu;
        let is_new = (self.exact.as_ref()).is_none_or(|exact| exact.film.size() != size);
        if is_new {
            self.exact = Some(Exact {
                film: Reference::new(gpu, &self.stage, size, eye, 1)?,
                pace: Pace::new(gpu, 14.0, 1, FIRST, BLIND),
                eye,
                changes,
                row: 0,
            });
        }
        let Some(exact) = &mut self.exact else {
            anyhow::bail!("there is no film");
        };
        let is_same = exact.eye == eye && exact.changes == changes;
        if !is_same {
            exact.film.restart(target.encoder, eye);
            (exact.eye, exact.changes, exact.row) = (eye, changes, 0);
        }
        if !is_same || is_new {
            // The eye wants to know the colours of what there is to see.
            self.live
                .resize(gpu, size.map(|side| side.div_ceil(2).max(2)))?;
            let exposure = 1.0 / self.white.max(1e-9);
            self.live
                .encode(gpu, target.encoder, &self.stage, eye, [0.0; 2], exposure)?;
        }
        let [width, height] = size;
        // Someone who waits gets a whole pass each time.
        let rows = if target.patient {
            height
        } else {
            (exact.pace.size(0) / width).max(8).next_multiple_of(8)
        };
        let last = (exact.row + rows).min(height);
        exact.pace.start(target.encoder);
        exact
            .film
            .encode_rows(gpu, target.encoder, &self.stage, exact.row..last);
        exact
            .pace
            .stop(target.encoder, 0, (last - exact.row) * width);
        exact.row = if last == height { 0 } else { last };
        Ok(exact.film.develop(gpu, target.encoder, &self.stage).clone())
    }

    /// Milliseconds that the light of a recent picture took.
    pub fn light_time(&self) -> f64 {
        self.news.times.iter().map(|(_, time)| time).sum()
    }

    /// What is known about the last picture, for the panel.
    pub fn facts(&self) -> Vec<(&'static str, String)> {
        let pixels = |[w, h]: [u32; 2]| format!("{w} x {h}");
        let mut rows = vec![("Looks white", format!("{:.0} cd/m²", self.white))];
        if self.is_exact {
            let passes = self.exact.as_ref().map_or(0, |exact| exact.film.passes());
            rows.push(("Paths per pixel", passes.to_string()));
            return rows;
        }
        if self.live.is_making() {
            rows.push(("New shaders", "being made".into()));
        }
        rows.push(("Light", format!("{:.1} ms", self.light_time())));
        rows.push(("Pixels of light", pixels(self.live.size())));
        rows.push(("Cells", self.news.cells.to_string()));
        rows.push(("Photons", Effort::default().photons.to_string()));
        rows.push((
            "Rays",
            match self.stage.way() {
                Way::Hardware => "hardware".into(),
                Way::Tree => "tree".into(),
                Way::Plain => "each triangle".into(),
            },
        ));
        rows
    }

    /// Milliseconds of each step of the light.
    pub fn times(&self) -> &[(&'static str, f64)] {
        &self.news.times
    }
}
