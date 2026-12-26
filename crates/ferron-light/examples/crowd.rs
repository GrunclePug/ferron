//! Measures how long a world with many things takes to follow what moves. `make light-crowd` runs it.
//!
//!     crowd <things> <moving things> <lamps> <tree or hardware>
//!
//! It prints milliseconds on the processor for [`Stage::update`], and for a picture until the graphics
//! card is done.

use std::time::{Duration, Instant};

use ferron_gpu::GpuContext;
use ferron_light::{Bands, Effort, Eye, Live, Matter, Mesh, Stage, Thing, Way, World};
use glam::{Affine3A, Quat, Vec3};

type Failed = Box<dyn std::error::Error>;

#[expect(
    clippy::disallowed_methods,
    reason = "a benchmark has to look at the clock"
)]
fn now() -> Instant {
    Instant::now()
}

/// Things stand in rows, and the first ones go around in small circles.
fn place(number: usize, side: usize, picture: u32) -> Affine3A {
    let turn = picture as f32 * 0.05 + number as f32;
    let (sin, cos) = libm::sincosf(turn);
    let at = Vec3::new(
        (number % side) as f32 * 2.0 + 0.4 * cos,
        0.5,
        (number / side) as f32 * 2.0 + 0.4 * sin,
    );
    Affine3A::from_rotation_translation(Quat::from_rotation_y(turn), at)
}

fn middle(mut times: Vec<Duration>) -> f64 {
    times.sort_unstable();
    times[times.len() / 2].as_secs_f64() * 1e3
}

fn main() -> Result<(), Failed> {
    let given: Vec<String> = std::env::args().skip(1).collect();
    let [things, moving, lamps, way] = given.as_slice() else {
        return Err("crowd <things> <moving things> <lamps> <tree or hardware>".into());
    };
    let (things, moving, lamps): (usize, usize, usize) =
        (things.parse()?, moving.parse()?, lamps.parse()?);
    let gpu = GpuContext::new_headless_with_rays()?;
    let way = match way.as_str() {
        "tree" => Way::Tree,
        "hardware" => Way::Hardware,
        other => return Err(format!("there is no way named {other}").into()),
    };

    let side = libm::sqrt(things as f64) as usize + 1;
    let mut world = World::new();
    let size = side as f32;
    world.add(
        Mesh::block(Vec3::new(2.0 * size + 4.0, 0.2, 2.0 * size + 4.0), 1.0),
        Matter::default(),
        Affine3A::from_translation(Vec3::new(size, -0.1, size)),
    )?;
    let forms = [Mesh::block(Vec3::splat(0.8), 1.0), Mesh::ball(0.5, 24)];
    let forms = [
        world.add_mesh(forms[0].clone())?,
        world.add_mesh(forms[1].clone())?,
    ];
    let plain = world.add_matter(Matter::default());
    let shining = world.add_matter(Matter {
        glow: Bands([3000.0; 4]),
        ..Matter::default()
    });
    let mut numbers = vec![];
    for i in 0..things {
        // Lamps are spread over all, so that some of them move.
        let shines = lamps > 0 && i % (things / lamps).max(1) == 0;
        numbers.push(world.add_thing(Thing {
            mesh: forms[i % 2],
            matter: if shines { shining } else { plain },
            place: place(i, side, 0),
        }));
    }
    let start = now();
    let mut stage = Stage::new(&gpu, &mut world, way)?;
    let made = now() - start;
    let size = [1920, 1080];
    let mut live = Live::new(&gpu, &stage, size, Effort::default())?;
    let eye = Eye::towards(Vec3::new(5.0, 6.0, -8.0), Vec3::new(20.0, 0.0, 20.0));
    let (mut updates, mut pictures) = (vec![], vec![]);
    for picture in 1..80_u32 {
        let begin = now();
        for (i, number) in numbers.iter().enumerate().take(moving) {
            world.move_thing(*number, place(i, side, picture));
        }
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        stage.update(&gpu, &mut encoder, &mut world)?;
        let updated = now();
        live.encode(&gpu, &mut encoder, &stage, eye, [0.0; 2], 1.0)?;
        gpu.queue.submit(Some(encoder.finish()));
        gpu.wait_idle()?;
        if picture >= 20 {
            updates.push(updated - begin);
            pictures.push(now() - updated);
        }
    }
    println!(
        "{things} things, {moving} moving, {} triangles shine: made in {:.0} ms, update {:.2} ms, rest of the picture {:.2} ms",
        stage.lamps(),
        made.as_secs_f64() * 1e3,
        middle(updates),
        middle(pictures),
    );
    Ok(())
}
