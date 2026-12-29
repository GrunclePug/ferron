//! Pictures of what the feature `craft` makes.
//!
//!     places surfaces <folder> <passes> <names ...>
//!
//! writes every surface on a board, and prints how much light it reflects and how long it took. With
//! `CLOSE=1`, one picture for each from a distance of 30 cm.
//!
//!     places flat <folder> 0 <names ...>
//!
//! writes their colours without any light.
//!
//!     places things <folder> <passes> <names ...>
//!
//! shows its shapes.
//!
//!     places walks <folder> <passes> <place> <views ...>
//!
//! shows whole places from many points, with the exact tracer or, with `LIVE=1`, as a game does. With
//! `EYE=x,y,z,x,y,z,fov`, from another point. The places are `day`, `evening` and `night` for the house,
//! `street`, and `hall`, `hall-evening` and `hall-night`.
//!
//!     places compare <folder> <passes> <place> <views ...>
//!
//! prints how much `Live` differs from the exact tracer there, and how long its pictures take.
//!
//!     places speed <folder> <pictures> <place> <views ...>
//!
//! prints how long each step of the light takes, on the clock of the graphics card, and how much noise a single
//! picture has. With `WALK=1`, for someone who walks and looks around. `WIDE` and `HIGH` are the pixels.
//!
//! For the last two, `FOG=60` fills the place with fog that a person sees 60 m through.

mod compare;
mod film;
mod samples;
mod speed;
mod things;
mod walks;

use std::path::PathBuf;

use ferron_denoise::dlss::Opening;
use ferron_denoise::wgpu;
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
    if what == "flat" {
        return samples::flat(&folder, &names);
    }
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::VULKAN;
    let (gpu, dlss) = Opening::new(descriptor).open(None)?;
    println!("{} with {:?}", gpu.adapter_info.name, Way::best(&gpu));
    match what.as_str() {
        "surfaces" => samples::write(&gpu, &folder, passes, &names)?,
        "compare" => compare::print(&gpu, passes, &names)?,
        "speed" => speed::print(&gpu, passes, &names)?,
        "things" => things::write(&gpu, &folder, passes, &names)?,
        "walks" => walks::write(&gpu, dlss.as_ref(), &folder, passes, &names)?,
        other => return Err(format!("there is no {other}").into()),
    }
    Ok(())
}
