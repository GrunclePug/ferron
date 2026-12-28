//! How long each step of `Live` takes in whole places, and how much noise its light has.

use ferron_denoise::halton;
use ferron_gpu::{GpuContext, read_float_texture};
use ferron_light::glam::Vec3;
use ferron_light::{Effort, Eye, Haze, Live, Stage, Way};

use super::Failed;
use super::walks::{chosen, number};

/// Pictures before the first one that counts.
const FIRST: u32 = 60;
/// Pictures that say how much noise there is.
const SAMPLES: u32 = 24;

/// What some pictures were like.
struct Pace {
    /// Milliseconds of each step.
    steps: Vec<(&'static str, f64)>,
    /// The same of all steps, in the middle picture and in the one that was slower than 19 of 20.
    all: [f64; 2],
    /// The mean luminance.
    light: f64,
    /// How far single pixels are from their mean, where white is 1 and brighter ones approach 2.
    noise: f64,
    cells: u32,
}

fn middle(mut list: Vec<f64>, part: f64) -> f64 {
    list.sort_by(f64::total_cmp);
    list[((list.len() - 1) as f64 * part) as usize]
}

/// Someone who walks sideways as fast as people do, and looks around.
fn walked(eye: Eye, picture: u32) -> Eye {
    let time = picture as f32 / 60.0;
    let turn = 0.8 * libm::sinf(1.5 * time);
    let (sin, cos) = (libm::sinf(turn), libm::cosf(turn));
    let ahead = Vec3::new(
        cos * eye.ahead.x + sin * eye.ahead.z,
        eye.ahead.y,
        cos * eye.ahead.z - sin * eye.ahead.x,
    );
    let aside = eye.ahead.cross(Vec3::Y).normalize_or_zero();
    Eye {
        at: eye.at + 0.4 * libm::sinf(3.0 * time) * aside,
        ahead,
        ..eye
    }
}

fn run(
    gpu: &GpuContext,
    stage: &Stage,
    eye: Eye,
    white: f32,
    pictures: u32,
) -> Result<Pace, Failed> {
    let size = [number("WIDE", 1280), number("HIGH", 720)];
    let walks = number("WALK", 0) == 1;
    let effort = Effort {
        cells: 1 << 21,
        ..Effort::default()
    };
    let mut live = Live::new(gpu, stage, size, effort)?;
    live.measure(gpu);
    let draw = |live: &mut Live, picture: u32| -> Result<Vec<(&'static str, f64)>, Failed> {
        let eye = if walks { walked(eye, picture) } else { eye };
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        live.encode(gpu, &mut encoder, stage, eye, halton(picture), 1.0 / white)?;
        gpu.queue.submit(Some(encoder.finish()));
        gpu.wait_idle()?;
        Ok(live.times(gpu)?)
    };
    let mut times: Vec<Vec<(&'static str, f64)>> = vec![];
    for picture in 0..FIRST + pictures {
        let steps = draw(&mut live, picture)?;
        if picture >= FIRST {
            times.push(steps);
        }
    }
    let mut samples = vec![];
    if !walks {
        for picture in 0..SAMPLES {
            draw(&mut live, FIRST + pictures + picture)?;
            samples.push(read_float_texture(gpu, live.light())?);
        }
    }
    let (mut light, mut noise) = (0.0, 0.0);
    let count = samples.len() as f64;
    let pixels = (size[0] * size[1]) as usize;
    for i in (0..pixels).filter(|_| !samples.is_empty()) {
        let mut sums = [0.0; 3];
        for sample in &samples {
            let own = f64::from(sample[i][1]);
            let shown = 2.0 * own / (own + f64::from(white));
            sums = [sums[0] + own, sums[1] + shown, sums[2] + shown * shown];
        }
        light += sums[0] / count / pixels as f64;
        let mean = sums[1] / count;
        noise += (sums[2] / count - mean * mean).max(0.0).sqrt() / pixels as f64;
    }
    let all: Vec<f64> = times
        .iter()
        .map(|steps| steps.iter().map(|(_, time)| time).sum())
        .collect();
    let steps = (0..times[0].len())
        .map(|i| {
            let one = times.iter().map(|steps| steps[i].1).collect();
            (times[0][i].0, middle(one, 0.5))
        })
        .collect();
    Ok(Pace {
        steps,
        all: [middle(all.clone(), 0.5), middle(all, 0.95)],
        light,
        noise,
        cells: live.cells(gpu)?,
    })
}

/// Prints a table with a row for each view.
pub fn print(gpu: &GpuContext, pictures: u32, names: &[String]) -> Result<(), Failed> {
    let (name, make, chosen) = chosen(names)?;
    let is_named = |name: &str| chosen.iter().any(|n| n == name);
    let mut place = make(1)?;
    // How far one can see in fog, in metres.
    let sight = number("FOG", 0);
    if sight > 0 {
        let fog = Haze::fog(sight as f32).up_to(20.0, 20.0);
        place.world.set_haze(Some(fog));
    }
    let stage = Stage::new(gpu, &mut place.world, Way::best(gpu))?;
    let some = place.views.iter().any(|(view, _)| is_named(view));
    let mut is_first = true;
    for (view, eye) in &place.views {
        if some && !is_named(view) {
            continue;
        }
        let pace = run(gpu, &stage, *eye, place.white, pictures)?;
        if is_first {
            is_first = false;
            print!("| View | All steps | Slow ones |");
            for (step, _) in &pace.steps {
                print!(" {step} |");
            }
            println!(" Cells | Light in cd/m² | Noise |");
            println!("| --- |{}", " ---: |".repeat(pace.steps.len() + 5));
        }
        print!(
            "| {name}: {view} | {:.2} | {:.2} |",
            pace.all[0], pace.all[1]
        );
        for (_, time) in &pace.steps {
            print!(" {time:.2} |");
        }
        println!(" {} | {:.4} | {:.4} |", pace.cells, pace.light, pace.noise);
    }
    Ok(())
}
