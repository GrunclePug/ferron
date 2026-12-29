//! The light of a game in fog and smoke, against the exact tracer. It prints a table with the light of whole
//! pictures, as a part of what is right.
//!
//!     make light-haze

use ferron_gpu::{GpuContext, read_float_texture};
use ferron_light::glam::{Affine3A, Vec2, Vec3};
use ferron_light::{
    Bands, Effort, Eye, Haze, HazeKind, Live, Matter, Mesh, Reference, Sky, Stage, Sun, Way, World,
};

type Problem = Box<dyn std::error::Error>;

/// What light comes from, and whether there are walls around the eye.
struct Place {
    name: &'static str,
    room: bool,
    sky: bool,
    sun: bool,
    lamp: bool,
    glass: bool,
}

const OPEN: Place = Place {
    name: "In the open, light of the sky",
    room: false,
    sky: true,
    sun: false,
    lamp: false,
    glass: false,
};
const ROOM: Place = Place {
    name: "A room with a small window, light of the sky",
    room: true,
    ..OPEN
};
const PLACES: [Place; 6] = [
    OPEN,
    Place {
        name: "In the open, only the Sun",
        sky: false,
        sun: true,
        ..OPEN
    },
    ROOM,
    Place {
        name: "The room, only the Sun",
        sky: false,
        sun: true,
        ..ROOM
    },
    Place {
        name: "The room, a lamp",
        sky: false,
        lamp: true,
        ..ROOM
    },
    Place {
        name: "The room, the Sun through a glass ball",
        sky: false,
        sun: true,
        glass: true,
        ..ROOM
    },
];

/// Of the live light, and of the exact tracer.
const SIZE: [u32; 2] = [480, 300];
const EXACT: [u32; 2] = [240, 150];
/// Pictures until the light has come to rest, and those that count.
const FIRST: u32 = 150;
const FRAMES: u32 = 250;

fn main() -> Result<(), Problem> {
    let gpu = GpuContext::new_headless(false)?;
    println!(
        "{}, {}",
        gpu.adapter_info.name, gpu.adapter_info.driver_info
    );
    let hazes = [
        ("Fog, 15 m", Haze::fog(15.0)),
        ("Fog, 60 m", Haze::fog(60.0)),
        ("Fog, 1 km", Haze::fog(1000.0)),
        (
            "Smoke, 60 m",
            Haze::of(HazeKind::City, 60.0).up_to(20.0, 20.0),
        ),
    ];
    let row = |cells: [String; 5]| println!("| {} |", cells.join(" | "));
    row(["Light".into()]
        .into_iter()
        .chain(hazes.map(|(name, _)| name.to_owned()))
        .collect::<Vec<_>>()
        .try_into()
        .expect("four of them"));
    row(["---", "---:", "---:", "---:", "---:"].map(str::to_owned));
    for place in &PLACES {
        let mut cells = vec![place.name.to_owned()];
        for (_, haze) in hazes {
            cells.push(format!("{:.3}", compare(&gpu, place, haze)?));
        }
        row(cells.try_into().expect("four of them"));
    }
    Ok(())
}

/// The light in the picture of a game over what there should be.
fn compare(gpu: &GpuContext, place: &Place, haze: Haze) -> Result<f64, Problem> {
    let (mut world, eye) = build(place)?;
    // Real fog takes a little light away for good, and lies on the ground.
    world.set_haze(Some(Haze {
        takes: haze.takes + Bands([0.004; 4]),
        bottom: world.lowest(),
        ..haze
    }));
    let stage = Stage::new(gpu, &mut world, Way::best(gpu))?;
    let mut live = Live::new(gpu, &stage, SIZE, Effort::default())?;
    let mut seen = 0.0;
    for frame in 0..FIRST + FRAMES {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let jitter = [0.754_877_7, 0.569_840_3].map(|v| v * frame as f32);
        let jitter = jitter.map(|v| v - libm::floorf(v));
        live.encode(gpu, &mut encoder, &stage, eye, jitter, 0.01)?;
        gpu.queue.submit(Some(encoder.finish()));
        if frame >= FIRST {
            let light = read_float_texture(gpu, live.light())?;
            seen += mean(light.iter().map(|pixel| f64::from(pixel[1]))) / f64::from(FRAMES);
        }
    }
    let mut picture = Reference::new(gpu, &stage, EXACT, eye, 1)?;
    // Few paths from the eye find the way out of a room.
    picture.run(gpu, &stage, if place.room { 12_000 } else { 1_000 })?;
    let right = picture.read(gpu)?;
    Ok(seen / mean(right.iter().map(|pixel| f64::from(pixel.luminance()))))
}

fn mean(values: impl ExactSizeIterator<Item = f64>) -> f64 {
    let count = values.len() as f64;
    values.sum::<f64>() / count
}

fn build(place: &Place) -> Result<(World, Eye), Problem> {
    let mut world = World::new();
    let mut sky = Sky::even(if place.sky {
        Bands([1000.0; 4])
    } else {
        Bands::NONE
    });
    sky.sun = place.sun.then_some(Sun {
        towards: Vec3::new(-1.0, 0.7, 0.1),
        light: Bands([5000.0; 4]),
        radius: 0.01,
    });
    world.set_sky(sky);
    let mut add = |mesh: Mesh, matter: Matter, at: [f32; 3]| {
        world.add(mesh, matter, Affine3A::from_translation(at.into()))
    };
    if !place.room {
        let grey = Matter::matte(Bands([0.4; 4]));
        add(Mesh::floor(Vec2::splat(200.0), 1.0), grey, [0.0; 3])?;
        add(Mesh::ball(0.2, 48), grey, [0.0, 0.5, 0.0])?;
        let wall = Mesh::block(Vec3::new(0.2, 1.0, 1.5), 1.0);
        add(wall, grey, [0.6, 0.5, 0.0])?;
        let eye = Eye {
            fov: 0.7,
            ..Eye::towards(Vec3::new(0.3, 1.2, 1.8), Vec3::new(0.2, 0.4, 0.0))
        };
        return Ok((world, eye));
    }
    // Four by five metres and three high, with a hole of one metre in a wall.
    let wall = Matter::matte(Bands([0.6; 4]));
    for (size, at) in [
        ([4.0, 0.2, 5.0], [0.0, -0.1, 0.0]),
        ([4.0, 0.2, 5.0], [0.0, 3.1, 0.0]),
        ([4.0, 3.4, 0.2], [0.0, 1.5, 2.6]),
        ([4.0, 3.4, 0.2], [0.0, 1.5, -2.6]),
        ([0.2, 3.4, 5.0], [2.1, 1.5, 0.0]),
        ([0.2, 1.2, 5.0], [-2.1, 0.4, 0.0]),
        ([0.2, 1.2, 5.0], [-2.1, 2.6, 0.0]),
        ([0.2, 1.0, 2.0], [-2.1, 1.5, 1.5]),
        ([0.2, 1.0, 2.0], [-2.1, 1.5, -1.5]),
    ] {
        add(Mesh::block(size.into(), 1.0), wall, at)?;
    }
    if place.lamp {
        let bulb = Mesh::ball(0.1, 24);
        let light = Matter::lamp(Bands::of_heat(2700.0), 800.0, bulb.area());
        add(bulb, light, [0.5, 2.0, -0.5])?;
    }
    if place.glass {
        add(Mesh::ball(0.3, 96), Matter::glass(), [-0.8, 1.0, 0.0])?;
    }
    let eye = Eye::towards(Vec3::new(0.8, 1.6, 2.3), Vec3::new(-0.3, 1.2, -1.0));
    Ok((world, eye))
}
