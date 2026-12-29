//! The sky at full detail: against the map, on the graphics card, and how long it takes.

use ferron_gpu::{GpuContext, GpuTimers, Way, read_buffer};
use glam::Affine3A;

use super::*;
use crate::layout::{Kind, layout};
use crate::{Matter, Mesh, Stage, World};

fn moment(days: f64) -> Moment {
    let place = Place {
        north: 47.5,
        east: 11.0,
    };
    // Midnight in universal time on the 6th of October 2025.
    Moment::at(&place, 1_759_708_800.0 + days * 86_400.0)
}

/// Skies of all kinds, with names.
fn skies(air: &Air) -> Vec<(&'static str, Sky)> {
    let few = Clouds::default();
    let high = Clouds {
        cover: 0.6,
        depth: 1.5,
        height: 7000.0,
        size: 6000.0,
        ..few
    };
    let grey = Clouds {
        cover: 0.95,
        depth: 18.0,
        ..few
    };
    vec![
        ("noon", air.sky(&moment(0.47), 0.0)),
        ("low Sun", air.sky(&Moment::sun_at(0.07, 1.0), 0.0)),
        ("dusk", air.sky(&Moment::sun_at(-0.09, 1.0), 0.0)),
        ("full Moon", air.sky(&moment(0.95), 0.0)),
        ("stars", air.sky(&Moment::sun_at(-0.7, 1.0), 0.0)),
        ("on a mountain", air.sky(&moment(0.47), 1500.0)),
        ("clouds", air.sky_with(&moment(0.5), 0.0, Some(&few))),
        ("grey", air.sky_with(&moment(0.5), 0.0, Some(&grey))),
        (
            "red clouds",
            air.sky_with(&Moment::sun_at(-0.01, 1.0), 0.0, Some(&high)),
        ),
        (
            "clouds at night",
            air.sky_with(&moment(0.95), 0.0, Some(&few)),
        ),
    ]
}

fn air() -> Air {
    Air::new(AirKind {
        heights: vec![0.0, 3000.0],
        ..AirKind::default()
    })
}

/// Light right around the Sun that counts as light of the Sun is all of what the map doesn't have, and it is as far from
/// the Sun as what one sees.
#[test]
fn light_around_the_sun_is_light_of_the_sun() {
    let air = air();
    let thin = Clouds {
        cover: 1.0,
        depth: 1.5,
        ..Clouds::default()
    };
    let mut skies = skies(&air);
    // The one of `tests/skies.rs`.
    skies.push((
        "thin",
        air.sky_with(&Moment::sun_at(0.6, 1.0), 0.0, Some(&thin)),
    ));
    for (name, sky) in skies {
        let fine = sky.fine.as_ref().expect("it comes from the air");
        let Some((aureole, sun)) = sky.aureole.zip(sky.sun) else {
            println!("{name}: none");
            assert!(["dusk", "stars", "red clouds"].contains(&name), "{name}");
            continue;
        };
        let (x, y) = sun.towards.any_orthonormal_pair();
        // Many more directions than it was made from, and how much light each quarter of its rings has.
        let (mut all, mut quarters) = (Bands::NONE, [0.0; 4]);
        const OUT: usize = 240;
        const AROUND: usize = 60;
        for i in 0..OUT * AROUND {
            let angle = aureole.reach * ((i / AROUND) as f32 + 0.5) / OUT as f32;
            let (sin, cos) = libm::sincosf(angle);
            let (up, side) = libm::sincosf(2.0 * PI * (i % AROUND) as f32 / AROUND as f32);
            let towards = sun.towards * cos + (x * side + y * up) * sin;
            let solid = sin * aureole.reach / OUT as f32 * 2.0 * PI / AROUND as f32;
            let light = fine.glare(towards, aureole.reach) * solid;
            all += light;
            let ring = aureole.rings.partition_point(|edge| *edge < 1.0 - cos);
            quarters[(ring / 4).min(3)] += light.luminance();
        }
        let whole = aureole.light.luminance() / all.luminance() - 1.0;
        let quarters = quarters.map(|part| part / all.luminance());
        println!(
            "{name}: {:.1} lx, {:.1} % of all light of the Sun, {:+.2} % off, quarters {quarters:.3?}",
            aureole.light.luminance(),
            100.0 * aureole.share(sun.light),
            100.0 * whole
        );
        assert!(whole.abs() < 0.03, "{name}");
        assert!(
            quarters.iter().all(|part| (part - 0.25).abs() < 0.02),
            "{name}"
        );
    }
}

/// A pixel of the map is the mean of what one sees there, but for the light right around the Sun.
#[test]
fn the_map_is_the_mean_of_what_one_sees() {
    let air = air();
    for (name, sky) in skies(&air) {
        let fine = sky.fine.as_ref().expect("it comes from the air");
        const PARTS: u32 = 12;
        let side = sky.side;
        let (mut off, mut map_sum, mut fine_sum, mut count) = (0.0, 0.0, 0.0, 0);
        let mut worst = 0.0_f32;
        // Every third pixel is enough.
        for i in (0..side * side).step_by(3) {
            let mut mean = Bands::NONE;
            for part in 0..PARTS * PARTS {
                let place = |i: u32, part: u32| {
                    (i as f32 + (part as f32 + 0.5) / PARTS as f32) / side as f32
                };
                let towards =
                    Sky::direction(place(i % side, part % PARTS), place(i / side, part / PARTS));
                // Half as wide as the looks are apart. Stars are in both as a glow.
                let mut light = fine.light(towards, 0.008);
                if let Some(aureole) = sky.aureole {
                    light += fine.glare(towards, aureole.reach) * -1.0;
                }
                mean += light * (1.0 / (PARTS * PARTS) as f32);
            }
            let (found, want) = (sky.pixels[i as usize].luminance(), mean.luminance());
            let part = (found / want - 1.0).abs();
            off += part;
            worst = worst.max(part);
            map_sum += found;
            fine_sum += want;
            count += 1;
        }
        let whole = (map_sum / fine_sum - 1.0) * 100.0;
        let off = off / count as f32 * 100.0;
        println!(
            "{name}: {whole:+.2} % in all, {off:.2} % for a pixel, at most {:.0} %",
            worst * 100.0
        );
        let (all, each) = match name {
            // A pixel gets the light of its stars from the middle of it.
            "stars" => (0.5, 3.0),
            "grey" | "clouds" | "red clouds" | "clouds at night" => (2.0, 9.0),
            _ => (0.5, 1.0),
        };
        assert!(whole.abs() < all && off < each, "{name}");
    }
}

/// Runs a shader over a picture of directions around the sky.
struct Looks {
    gpu: GpuContext,
    stage: Stage,
    world: World,
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    settings: wgpu::Buffer,
    out: wgpu::Buffer,
}

const WIDE: u32 = 1920;
const HIGH: u32 = 1080;

const SHADER: &str = "
struct Settings { width: u32, height: u32, wide: f32, kind: u32 }
@group(2) @binding(0) var<uniform> settings: Settings;
@group(2) @binding(1) var<storage, read_write> out: array<vec4<f32>>;

@compute @workgroup_size(8, 8)
fn look(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= settings.width || id.y >= settings.height { return; }
    let at = (vec2<f32>(id.xy) + 0.5) / vec2(f32(settings.width), f32(settings.height));
    var along = sky_direction(at);
    if settings.kind > 0u {
        // A camera that sees 70° of the sky.
        along = normalize(vec3(2.8 * at.x - 1.4, 0.1 + 1.2 * (1.0 - at.y), 1.0));
    }
    var light = Light(0.0);
    if settings.kind < 2u {
        light = sky_fine(vec3(0.0), along, settings.wide, settings.wide, 0.0, true) + sun_seen(vec3(0.0), along);
    } else if settings.kind == 2u {
        light = sky_light(along);
    } else if settings.kind == 3u {
        light = vec4(along, 1.0);
    } else if settings.kind == 5u {
        // Even the few that choose the light around it are spread evenly (Roberts 2018).
        let number = id.y * settings.width + id.x;
        let dice = (f32(number) + 0.5) / f32(settings.width * settings.height);
        let beam = from_bright_sun(vec3(0.0), vec2(dice, f32(number * 2654435769u) * 0x1p-32));
        light = vec4(beam.light.y, 1.0 / beam.chance, apart(beam.along, world.sun_towards), 0.0);
    } else {
        light = Light(sun_passes(vec3(20000.0 * at.x - 10000.0, 0.0, 20000.0 * at.y - 10000.0)));
    }
    out[id.y * settings.width + id.x] = light;
}
";

impl Looks {
    fn new(gpu: GpuContext, size: [u32; 2]) -> Self {
        let mut world = World::new();
        world
            .add(Mesh::ball(1.0, 8), Matter::default(), Affine3A::IDENTITY)
            .expect("a ball is fine");
        let way = Way::best(&gpu);
        let stage = Stage::new(&gpu, &mut world, way).expect("the world is fine");
        let own = layout(&gpu, "looks", &[(0, Kind::Uniform), (1, Kind::Write)]);
        let shader = gpu.shader("looks", &(stage.source() + SHADER));
        let pipeline = stage.layouts().pipeline(&gpu, &own, &shader, "look");
        let settings = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("looks"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let out = gpu.storage_buffer("looks", size[0] * size[1] * 4);
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("looks"),
            layout: &own,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: settings.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: out.as_entire_binding(),
                },
            ],
        });
        Self {
            gpu,
            stage,
            world,
            pipeline,
            group,
            settings,
            out,
        }
    }

    /// Returns milliseconds, if the card says.
    fn run(&mut self, sky: &Sky, size: [u32; 2], wide: f32, kind: u32) -> Option<f32> {
        let gpu = &self.gpu;
        self.world.set_sky(sky.clone());
        let timers = GpuTimers::with_passes(gpu, 1);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        self.stage
            .update(gpu, &mut encoder, &mut self.world)
            .expect("it fits");
        let settings = [size[0], size[1], wide.to_bits(), kind];
        gpu.record_write(&mut encoder, &self.settings, &settings);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("looks"),
            timestamp_writes: timers.as_ref().map(|timers| timers.compute_writes(0)),
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(2, &self.group, &[]);
        self.stage.bind(&mut pass);
        pass.dispatch_workgroups(size[0].div_ceil(8), size[1].div_ceil(8), 1);
        drop(pass);
        if let Some(timers) = &timers {
            timers.resolve(&mut encoder, 2);
        }
        gpu.queue.submit(Some(encoder.finish()));
        gpu.wait_idle().expect("the device works");
        timers.map(|timers| timers.read_pass_ms(gpu, 1).expect("the device works")[0] as f32)
    }
}

/// The shader and the processor agree in every direction.
#[test]
fn the_card_sees_the_same_sky() {
    let air = air();
    let size = [96, 96];
    let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
    let mut looks = Looks::new(gpu, size);
    for (name, sky) in skies(&air) {
        for wide in [0.0008, 0.02] {
            looks.run(
                &Sky {
                    sun: None,
                    ..sky.clone()
                },
                size,
                wide,
                0,
            );
            let found: Vec<Bands> =
                read_buffer(&looks.gpu, &looks.out, (size[0] * size[1]) as usize)
                    .expect("it works");
            let fine = sky.fine.as_ref().expect("it comes from the air");
            let mean = found.iter().map(|p| p.luminance()).sum::<f32>() / found.len() as f32;
            let (mut off, mut worst) = (0.0, (0.0_f32, Vec3::ZERO));
            for (i, found) in found.iter().enumerate() {
                let place = |i: usize, side: u32| (i as f32 + 0.5) / side as f32;
                let towards = Sky::direction(
                    place(i % size[0] as usize, size[0]),
                    place(i / size[0] as usize, size[1]),
                );
                let want = fine.light(towards, wide).luminance();
                let part = (found.luminance() - want).abs() / want.max(0.05 * mean);
                off += part / (size[0] * size[1]) as f32;
                if part > worst.0 {
                    worst = (part, towards);
                }
            }
            println!("{name}, {wide} wide: {off:.6} off, at most {worst:?}");
            assert!(off < 2e-3, "{name}");
        }
    }
}

/// The chance to choose a direction of the Sun and the light around it is what the shader says, and all of them together
/// bring all of the light.
#[test]
fn directions_of_the_sun_have_the_right_chance() {
    let air = air();
    let size = [1024, 1024];
    let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
    let mut looks = Looks::new(gpu, size);
    for (name, sky) in skies(&air) {
        let Some(sun) = sky.sunlight() else {
            continue;
        };
        looks.run(&sky, size, 0.0, 5);
        let found: Vec<Bands> =
            read_buffer(&looks.gpu, &looks.out, (size[0] * size[1]) as usize).expect("it works");
        let mean =
            |of: &dyn Fn(&Bands) -> f64| found.iter().map(of).sum::<f64>() / found.len() as f64;
        let light = mean(&|row| f64::from(row.0[0])) / f64::from(sun.light.0[1]);
        // One over the chance has the size of the place where they are as its mean.
        let edge = sky.aureole.map_or(0.0, |aureole| aureole.rings[15]);
        let edge = edge.max(1.0 - libm::cosf(sun.radius));
        let place =
            mean(&|row| f64::from(row.0[1])) / (2.0 * std::f64::consts::PI * f64::from(edge));
        let far = found.iter().map(|row| row.0[2]).fold(0.0, f32::max);
        println!(
            "{name}: {light:.4} of the light, {place:.4} of the place, up to {far} for {edge}"
        );
        assert!(
            (light - 1.0).abs() < 0.01 && (place - 1.0).abs() < 0.02,
            "{name}"
        );
        assert!(far < 1.01 * edge + 1e-6, "{name}");
    }
}

fn heaps() -> Clouds {
    Clouds {
        depth: 20.0,
        tall: 700.0,
        ..Clouds::default()
    }
}

/// Clouds with a depth: as bright as flat ones that let as much light through, the same for the light on things as for
/// the eye, and with shadows on the land. They follow the wind in small steps as if made at once.
#[test]
fn clouds_with_a_depth_belong_to_the_sky() {
    let air = air();
    let size = [96, 96];
    let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
    let mut looks = Looks::new(gpu, size);
    let mut seen = |sky: &Sky, wide: f32, kind: u32| -> Vec<Bands> {
        looks.run(sky, size, wide, kind);
        read_buffer(&looks.gpu, &looks.out, (size[0] * size[1]) as usize).expect("it works")
    };
    let mean =
        |light: &[Bands]| light.iter().map(|p| p.luminance()).sum::<f32>() / light.len() as f32;
    // Without the disc of the Sun.
    let sky_of = |clouds: &Clouds| {
        let sky = air.sky_with(&moment(0.5), 0.0, Some(clouds));
        Sky { sun: None, ..sky }
    };
    let grey = Clouds {
        cover: 1.0,
        depth: 20.0,
        ..Clouds::default()
    };
    let flat = mean(&seen(&sky_of(&grey), 0.02, 0));
    let tall = Clouds {
        tall: 400.0,
        ..grey
    };
    let deep = mean(&seen(&sky_of(&tall), 0.02, 0));
    println!("grey: {deep} cd/m², and {flat} as a flat layer");
    assert!((deep / flat - 1.0).abs() < 0.25);

    let sky = sky_of(&heaps());
    let (eye, map) = (seen(&sky, 0.02, 1), seen(&sky, 0.02, 2));
    println!(
        "heaps: {} cd/m² for the eye, {} for light",
        mean(&eye),
        mean(&map)
    );
    assert!((mean(&map) / mean(&eye) - 1.0).abs() < 0.08);
    let land = seen(&sky, 0.02, 4);
    let lit = mean(&land);
    let full = land.iter().filter(|light| light.0[0] > 0.9).count();
    println!(
        "{lit:.3} of the sunlight gets to the land, {full} places of {} have all",
        land.len()
    );
    assert!((0.3..0.8).contains(&lit) && full > land.len() / 5);

    // Two pictures later, 40 m further to the east.
    let blown = |metres: f32| {
        sky_of(&Clouds {
            drift: glam::Vec2::new(metres, 0.0),
            ..heaps()
        })
    };
    const FRAMES: u32 = 110;
    let mut followed = vec![];
    for i in 1..=FRAMES {
        followed = seen(&blown(40.0 * i as f32 / FRAMES as f32), 0.02, 1);
    }
    // Another sky in between lets it begin anew.
    seen(&sky_of(&Clouds::default()), 0.02, 0);
    let at_once = seen(&blown(40.0), 0.02, 1);
    let off = |a: &[Bands], b: &[Bands]| {
        let sum: f32 = a
            .iter()
            .zip(b)
            .map(|(a, b)| (a.luminance() - b.luminance()).abs())
            .sum();
        sum / a.len() as f32 / mean(a)
    };
    let (steps, stood) = (off(&at_once, &followed), off(&at_once, &eye));
    println!("{steps:.4} off after steps, {stood:.4} without any");
    assert!(steps < 0.1 && steps < 0.4 * stood);
}

/// How long the graphics card takes for a picture that is nothing but sky.
#[test]
#[ignore = "it measures, on the graphics card"]
fn report_speed() {
    let air = air();
    let gpu = GpuContext::new_headless(false).expect("there is a graphics card");
    println!("{}", gpu.adapter_info.name);
    let mut looks = Looks::new(gpu, [WIDE, HIGH]);
    let mut skies = skies(&air);
    skies.push(("heaps", air.sky_with(&moment(0.5), 0.0, Some(&heaps()))));
    for (name, sky) in skies {
        let mut line = format!("{name}:");
        for (what, kind) in [("nothing", 3), ("the map", 2), ("everything", 1)] {
            let mut times: Vec<f32> = (0..60)
                .filter_map(|_| looks.run(&sky, [WIDE, HIGH], 0.0008, kind))
                .collect();
            times.sort_by(f32::total_cmp);
            line += &format!(" {what} {:.3} ms,", times[times.len() / 2]);
        }
        println!("{line}");
    }
}

/// Pictures of the Sun and the Moon as in a telescope, to look at.
#[test]
#[ignore = "it writes pictures"]
fn draw_discs() {
    let folder = std::path::PathBuf::from(std::env::var("PICTURES").expect("PICTURES is a folder"));
    let air = Air::new(AirKind::default());
    let days = [0.47, 0.95, 3.0, 5.1, 9.2];
    let mut skies: Vec<(String, Sky)> = days
        .iter()
        .map(|days| (format!("day-{days}"), air.sky(&moment(*days), 0.0)))
        .collect();
    for over in [0.3_f32, -0.4, -0.75] {
        skies.push((
            format!("sun-{over}"),
            air.sky(&Moment::sun_at(over.to_radians(), 1.0), 0.0),
        ));
    }
    for (name, sky) in skies {
        let fine = sky.fine.as_ref().expect("it comes from the air");
        const SIDE: usize = 400;
        let lamps = [sky.sun.map(|sun| (sun, fine.lamp)), fine.other];
        for (which, (sun, face)) in lamps
            .into_iter()
            .enumerate()
            .filter_map(|(i, l)| Some((i, l?)))
        {
            let disc = face::disc(sun.towards);
            let share = 2.0 * PI * (1.0 - libm::cosf(sun.radius));
            let place = |i: usize| ((i as f32 + 0.5) / SIDE as f32 - 0.5) * 2.4;
            let pixels: Vec<Bands> = (0..SIDE * SIDE)
                .map(|i| {
                    let at = glam::Vec2::new(place(i % SIDE), -place(i / SIDE));
                    let towards = (sun.towards + disc * at.extend(0.0) * sun.radius).normalize();
                    let mut light = fine.light(towards, 1e-4);
                    if which == 0 {
                        light +=
                            sun.light * Bands(face.at(at, &super::face::plains())) * (1.0 / share);
                    }
                    light
                })
                .collect();
            let most = pixels.iter().map(|p| p.luminance()).fold(0.0, f32::max);
            println!(
                "{name} {which}: {:.3} lux, up to {most:.3e} cd/m²",
                sun.light.luminance()
            );
            let bytes: Vec<u8> = pixels
                .iter()
                .flat_map(|light| {
                    let [x, y, z] = light.to_xyz().map(|v| v / most);
                    let colour = [
                        3.2404542 * x - 1.5371385 * y - 0.4985314 * z,
                        -0.969266 * x + 1.8760108 * y + 0.041556 * z,
                        0.0556434 * x - 0.2040259 * y + 1.0572252 * z,
                    ];
                    let [r, g, b] = colour.map(|v| crate::bands::to_srgb(v.clamp(0.0, 1.0)));
                    [r, g, b, 255]
                })
                .collect();
            let path = folder.join(format!("{name}-{which}.png"));
            ferron_view::image::write_rgba8_png(&path, SIDE as u32, SIDE as u32, &bytes)
                .expect("the folder is there");
        }
    }
}
