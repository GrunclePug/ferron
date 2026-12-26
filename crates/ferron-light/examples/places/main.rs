//! Pictures of what the feature `craft` makes.
//!
//!     places surfaces <folder> <passes> <names ...>
//!
//! writes every surface on a board, and prints how much light it reflects and how long it took. With
//! `CLOSE=1`, one picture for each from a distance of 30 cm.
//!
//!     places things <folder> <passes> <names ...>
//!
//! shows its shapes.

mod film;
mod samples;
mod things;

use std::path::PathBuf;

use ferron_gpu::GpuContext;
use ferron_light::Way;

type Failed = Box<dyn std::error::Error>;

#[expect(clippy::disallowed_methods, reason = "measuring time is the point")]
fn now() -> std::time::Instant {
    std::time::Instant::now()
}

/// Milliseconds.
#[expect(clippy::disallowed_methods, reason = "measuring time is the point")]
fn since(start: std::time::Instant) -> f64 {
    1000.0 * start.elapsed().as_secs_f64()
}

fn main() -> Result<(), Failed> {
    env_logger::init();
    let mut args = std::env::args().skip(1);
    let what = args.next().ok_or("what should be on the pictures?")?;
    let folder = PathBuf::from(args.next().ok_or("where should the pictures go?")?);
    let passes: u32 = args.next().map_or(Ok(256), |a| a.parse())?;
    let names: Vec<String> = args.collect();
    std::fs::create_dir_all(&folder)?;
    let gpu = GpuContext::new_headless_with_rays().or_else(|_| GpuContext::new_headless(false))?;
    println!("{} with {:?}", gpu.adapter_info.name, Way::best(&gpu));
    match what.as_str() {
        "surfaces" => samples::write(&gpu, &folder, passes, &names)?,
        "things" => things::write(&gpu, &folder, passes, &names)?,
        other => return Err(format!("there is no {other}").into()),
    }
    Ok(())
}
