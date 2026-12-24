//! How long pictures of the solar system take, and how fast one gets to a date.
//! `make space-bench` runs it.

use std::time::Instant;

use ferron_gpu::{GpuContext, Pace};
use ferron_space::volume::eclipses::{Of, next_eclipse};
use ferron_space::volume::presets::presets;
use ferron_space::volume::{Almanac, Date, Moment, Picture, View};

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let software = std::env::args().any(|word| word == "--software");
    let gpu = GpuContext::new_headless(software)?;
    println!("{} | {WIDTH}x{HEIGHT}", gpu.adapter_info.name);
    let mut picture = Picture::new(&gpu, WIDTH, HEIGHT)?;
    let mut pace = Pace::new(&gpu, 6.0, 1, 1 << 14, 1 << 16);
    let mut almanac = Almanac::new();
    println!("| scene | ms a sample | longest piece | ms for the date | ms for the view |");
    println!("|---|---|---|---|---|");
    for preset in presets() {
        let start = clock();
        almanac.go_to(Moment::from(preset.date))?;
        let date = milliseconds(start);
        let camera = preset.stand.camera(&almanac, preset.gaze, preset.field);
        let start = clock();
        const VIEWS: u32 = 50;
        let mut view = View::new(&almanac, camera);
        for _ in 1..VIEWS {
            view = std::hint::black_box(View::new(&almanac, camera));
        }
        let each = milliseconds(start) / f64::from(VIEWS);
        picture.show(&view, &preset.look);
        pace.slow_down();
        // The fastest quarter, because other programs use the graphics card as well.
        let (mut times, mut longest) = (Vec::new(), 0.0_f64);
        let samples = if software { 1 } else { 40 };
        while picture.samples() < samples {
            let mut time = 0.0;
            loop {
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                pace.start(&mut encoder);
                let piece = picture.encode(&gpu, &mut encoder, pace.size(0));
                pace.stop(&mut encoder, 0, piece.pixels);
                gpu.queue.submit(Some(encoder.finish()));
                let took = pace.wait(&gpu)?;
                longest = longest.max(took);
                time += took;
                if piece.whole {
                    break;
                }
            }
            times.push(time);
        }
        times.sort_by(f64::total_cmp);
        let fast = &times[..times.len().div_ceil(4)];
        println!(
            "| {} | {:.2} | {:.2} | {date:.1} | {each:.3} |",
            preset.slug,
            fast.iter().sum::<f64>() / fast.len() as f64,
            longest,
        );
    }

    let start = clock();
    let mut after = Moment::from("2026-01-01".parse::<Date>()?);
    almanac.go_to(after)?;
    const COUNT: u32 = 10;
    for _ in 0..COUNT {
        after = next_eclipse(&mut almanac, Of::Sun, after, false)?.greatest;
    }
    println!(
        "next eclipse of the Sun: {:.0} ms each",
        milliseconds(start) / f64::from(COUNT)
    );
    Ok(())
}

#[expect(clippy::disallowed_methods, reason = "a benchmark measures time")]
fn clock() -> Instant {
    Instant::now()
}

#[expect(clippy::disallowed_methods, reason = "a benchmark measures time")]
fn milliseconds(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}
