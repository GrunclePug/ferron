//! What makes clear pictures from noisy ones: DLSS or the network in `ferron-denoise`, and how many pixels
//! there is time for.

use std::cmp::Ordering;

use anyhow::{Context, Result};
use ferron_denoise::dlss::{Colours, Dlss, Quality, RayReconstruction};
use ferron_denoise::{Denoiser, Frame};
use ferron_gpu::{GpuContext, Pace};

use super::simulation::Target;
use super::widgets::{checkbox, chip};

/// Milliseconds that a picture may take while things move.
#[derive(Debug, Clone, Copy)]
pub struct Budget {
    /// To follow light.
    pub light: f64,
    /// To make a picture of it clear.
    pub network: f64,
    /// To follow light for half the size of the canvas with DLSS, which needs less time than our own network. If light
    /// takes a quarter more than this, it is followed for even fewer pixels.
    pub half: f64,
}

impl Default for Budget {
    /// For a scene that needs the graphics card for nothing else.
    fn default() -> Self {
        Self {
            light: 8.0,
            network: 12.0,
            half: 17.0,
        }
    }
}

/// Pixels of the first clear picture, before anything is known about the speed.
const FIRST: u32 = 1 << 18;

/// Sides of pictures are this many parts of the side of the canvas, at least and at most.
const PARTS: std::ops::RangeInclusive<u32> = 2..=8;
const WHOLE: u32 = *PARTS.end();

/// DLSS forgets all pictures if it gets a different number of pixels. So that many pictures in a
/// row have to be too slow before there are fewer pixels, or quick enough for more.
const TOO_SLOW: u32 = 12;
const QUICK_ENOUGH: u32 = 60;

/// What a picture is for.
#[derive(Debug, Clone, Copy)]
pub struct Shot {
    /// Pixels of the canvas.
    pub canvas: [u32; 2],
    /// Whether things move, so that the picture has to be quick.
    pub moving: bool,
    /// Whether every run has to do the same, however fast the graphics card is.
    pub patient: bool,
}

/// Whether DLSS makes pictures clear, where it is there, or our own network.
#[derive(Debug, Clone, Copy, Default)]
pub struct Choice {
    own: bool,
    has_dlss: bool,
}

impl Choice {
    /// DLSS if it is there and wanted.
    pub fn pick<'a>(&mut self, target: &Target<'a>) -> Option<&'a Dlss> {
        self.has_dlss = target.dlss.is_some();
        target.dlss.filter(|_| !self.own)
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

/// Makes pictures clear, and says how many pixels the noisy ones should have.
pub struct Cleaner {
    budget: Budget,
    kind: Kind,
    pace: Pace,
}

impl Cleaner {
    /// Without DLSS, it is our own network.
    pub fn new(gpu: &GpuContext, dlss: Option<Dlss>, budget: Budget) -> Result<Self> {
        Ok(Self {
            budget,
            kind: match dlss {
                Some(dlss) => Kind::Dlss(Box::new(Nvidia::new(dlss))),
                None => Kind::Network(Box::new(Network::new(gpu)?)),
            },
            pace: Pace::new(gpu, budget.network, 1, FIRST, u32::MAX),
        })
    }

    /// Whether DLSS makes the pictures.
    pub fn has_dlss(&self) -> bool {
        matches!(self.kind, Kind::Dlss(_))
    }

    /// Forget the pictures so far, after a cut to another scene.
    pub fn cut(&mut self) {
        match &mut self.kind {
            Kind::Network(network) => network.denoiser.cut(),
            Kind::Dlss(nvidia) => {
                if let Some(made) = &mut nvidia.made {
                    made.cut();
                }
            }
        }
    }

    /// Get ready for a picture. Returns the pixels that have to come in.
    pub fn begin(&mut self, gpu: &GpuContext, shot: Shot) -> Result<[u32; 2]> {
        // Nothing else needs the graphics card while things rest.
        let more = if shot.moving {
            1.0
        } else {
            Budget::default().network / self.budget.network
        };
        let fitting = more * f64::from(self.pace.size(0));
        match &mut self.kind {
            Kind::Network(network) => network.begin(gpu, shot, fitting),
            Kind::Dlss(nvidia) => nvidia.begin(gpu, shot),
        }
    }

    /// Remember that the light of a picture that moves took so many milliseconds.
    pub fn learn(&mut self, took: f64) {
        match &mut self.kind {
            Kind::Network(network) => {
                network.detail = next_detail(network.detail, took, self.budget.light);
            }
            Kind::Dlss(nvidia) => nvidia.learn(took, self.budget),
        }
    }

    /// Record how a picture gets clear, after a call of [`Self::begin`] for it.
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        frame: &Frame<'_>,
    ) -> Result<wgpu::Texture> {
        self.pace.start(encoder);
        let output = pixels(self.sizes()[1]);
        Ok(match &mut self.kind {
            Kind::Network(network) => {
                let denoiser = &mut network.denoiser;
                denoiser.encode(gpu, encoder, frame);
                self.pace.stop(encoder, 0, output);
                denoiser.picture().clone()
            }
            Kind::Dlss(nvidia) => {
                let made = nvidia
                    .made
                    .as_mut()
                    .context("a picture has to begin first")?;
                made.run(gpu, encoder, frame)?;
                self.pace.stop(encoder, 0, output);
                // Right away, so that nothing else counts as a part of it.
                let next = gpu.device.create_command_encoder(&Default::default());
                let done = std::mem::replace(encoder, next);
                gpu.queue.submit(Some(done.finish()));
                made.picture().clone()
            }
        })
    }

    /// Pixels of the pictures that come in and of the clear ones.
    pub fn sizes(&self) -> [[u32; 2]; 2] {
        match &self.kind {
            Kind::Network(network) => network.denoiser.sizes(),
            Kind::Dlss(nvidia) => {
                let made = nvidia.made.as_ref();
                made.map_or([[1; 2]; 2], RayReconstruction::sizes)
            }
        }
    }
}

/// What makes pictures clear.
enum Kind {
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

/// Parts of a canvas, as an even number of pixels.
fn part_of(canvas: [u32; 2], parts: u32) -> [u32; 2] {
    canvas.map(|side| (side * parts).div_ceil(WHOLE).max(2).next_multiple_of(2))
}

pub fn pixels([width, height]: [u32; 2]) -> u32 {
    width * height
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
/// take much too long. More than half gains little, so it has to fit into the time for light.
fn fitting_quality(quality: Quality, took: f64, budget: Budget) -> Quality {
    let pixels = |quality: Quality| quality.part() * quality.part();
    let mut best = Quality::Third;
    for other in Quality::ALL {
        let time = if other > Quality::Half {
            budget.light
        } else {
            budget.half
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
            half: 10.0,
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
