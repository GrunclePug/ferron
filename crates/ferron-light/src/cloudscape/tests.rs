//! Clouds with a depth against random walks, which take no shortcuts.

use ferron_gpu::{GpuTimers, read_buffer};

use super::*;
use crate::air::{Air, AirKind, Clouds, Moment};

/// The random walks.
struct Exact {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    walk: wgpu::Buffer,
    sums: wgpu::Buffer,
}

const SIDE: u32 = 48;

impl Exact {
    fn new(gpu: &GpuContext, scape: &Cloudscape, drops: &Drops) -> Self {
        // What share of the light goes on within an angle.
        let (mut angles, mut sum) = (vec![], 0.0);
        const FINE: usize = 400_000;
        let mut next = 0;
        for i in 0..FINE {
            let part = (i as f64 + 0.5) / FINE as f64;
            let angle = PI * part * part;
            while next < 4096 && sum >= next as f64 / 4095.0 {
                angles.push(angle as f32);
                next += 1;
            }
            let ring = 2.0 * PI * libm::sin(angle) * 2.0 * PI * part / FINE as f64;
            sum += f64::from(drops.glow_550.at(libm::cos(angle) as f32)) * ring;
        }
        assert!((sum - 1.0).abs() < 1e-3, "drops lose no light");
        angles.resize(4096, PI as f32);
        let device = &gpu.device;
        let buffer = |bytes: u64, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("walks"),
                size: bytes,
                usage: usage | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let walk = buffer(16, wgpu::BufferUsages::UNIFORM);
        let table = buffer(4096 * 4, wgpu::BufferUsages::STORAGE);
        let sums = buffer(u64::from(SIDE * SIDE) * 16, wgpu::BufferUsages::STORAGE);
        gpu.queue
            .write_buffer(&table, 0, bytemuck::cast_slice(&angles));
        let common = include_str!("../shaders/common.wgsl");
        // Only what doesn't need the colours of a stage.
        let from = common.find("const PI").expect("it is there");
        let to = common
            .find("// How bright light looks")
            .expect("it is there");
        let some = &common[from..to];
        let from = common.find("fn frame(").expect("it is there");
        let to = common.find("// A direction around").expect("it is there");
        // Without the number that both have.
        let sizes = scape.detail.source();
        let sizes = sizes.split_once('\n').expect("it has lines").1.to_owned();
        let source = [
            some,
            &common[from..to],
            &sizes,
            include_str!("../shaders/clouds_field.wgsl"),
            include_str!("../shaders/clouds_exact.wgsl"),
        ]
        .concat();
        let module = crate::layout::module(gpu, "walks", source);
        let stores = &scape.stores;
        let pass = Pass::new(
            gpu,
            &module,
            "walks",
            &[vec![
                (0, stores.cloud.as_entire_binding()),
                (1, wgpu::BindingResource::Sampler(&stores.clamped)),
                (2, wgpu::BindingResource::Sampler(&stores.repeated)),
                (3, wgpu::BindingResource::TextureView(&stores.lumps)),
                (4, wgpu::BindingResource::TextureView(&stores.plan)),
                (9, stores.drops.as_entire_binding()),
                (20, walk.as_entire_binding()),
                (21, sums.as_entire_binding()),
                (22, table.as_entire_binding()),
            ]],
        );
        let Pass {
            pipeline,
            mut groups,
        } = pass;
        Self {
            pipeline,
            group: groups.remove(0),
            walk,
            sums,
        }
    }

    /// For each direction: light for each lux of the Sun with its error, the part from above, and what is left of a
    /// light behind the clouds.
    fn run(&self, gpu: &GpuContext, times: u32, walks: u32) -> Vec<[f32; 4]> {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&self.sums, 0, None);
        gpu.queue.submit(Some(encoder.finish()));
        for seed in 0..times {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            gpu.record_write(&mut encoder, &self.walk, &[SIDE, seed + 1, walks, 4000]);
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.group, &[]);
            pass.dispatch_workgroups(SIDE / 4, SIDE / 4, 1);
            drop(pass);
            gpu.queue.submit(Some(encoder.finish()));
            gpu.wait_idle().expect("the device works");
        }
        let n = (times * walks) as f32;
        let sums: Vec<[f32; 4]> =
            read_buffer(gpu, &self.sums, (SIDE * SIDE) as usize).expect("it works");
        sums.into_iter()
            .map(|[sun, up, none, squares]| {
                let mean = sun / n;
                let error = ((squares / n - mean * mean).max(0.0) / n).sqrt();
                [mean, error, up / n, none / n]
            })
            .collect()
    }
}

fn half(bits: u32) -> f32 {
    let (sign, power, rest) = (bits >> 15 & 1, bits >> 10 & 31, bits & 1023);
    let size = if power == 0 {
        rest as f32 * libm::exp2f(-24.0)
    } else {
        (1024 + rest) as f32 * libm::exp2f(power as f32 - 25.0)
    };
    if sign == 1 { -size } else { size }
}

/// The picture of the sky as means over the directions of the walks.
fn shown(gpu: &GpuContext, scape: &Cloudscape) -> Vec<[f32; 4]> {
    let side = scape.detail.dome as usize;
    let shades = (scape.detail.sun * scape.detail.sun) as usize;
    let from = HEAD / 8 + scape.shown[1] * scape.detail.picture() as usize + shades;
    let all: Vec<[u32; 2]> =
        read_buffer(gpu, &scape.stores.shown, from + side * side).expect("it works");
    let all = &all[from..];
    let step = side / SIDE as usize;
    (0..(SIDE * SIDE) as usize)
        .map(|i| {
            // The four pixels around the middle.
            let (x, y) = (i % SIDE as usize, i / SIDE as usize);
            let mut sum = [0.0; 4];
            for part in 0..4 {
                let at = (y * step + step / 2 - part / 2) * side + x * step + step / 2 - part % 2;
                let [a, b] = all[at];
                for (sum, value) in sum
                    .iter_mut()
                    .zip([a & 0xffff, a >> 16, b & 0xffff, b >> 16])
                {
                    *sum += half(value) / 4.0;
                }
            }
            sum
        })
        .collect()
}

fn layer(clouds: &Clouds, up: f32) -> (Air, Layer) {
    let air = Air::new(AirKind {
        side: 9,
        ..AirKind::default()
    });
    let sky = air.sky_with(&Moment::sun_at(up, 1.0), 0.0, Some(clouds));
    let layer = sky
        .fine
        .and_then(|fine| fine.layer)
        .expect("there are clouds");
    (air, layer)
}

/// The same as in `clouds_field.wgsl`.
fn dome_direction(x: f32, y: f32) -> Vec3 {
    let (x, y) = (2.0 * x - 1.0, 2.0 * y - 1.0);
    // The upper half is a square that stands on a corner on the whole map.
    crate::Sky::direction(0.25 * (x + y) + 0.5, 0.25 * (x - y) + 0.5)
}

fn card() -> GpuContext {
    GpuContext::new_headless_with_rays()
        .or_else(|_| GpuContext::new_headless(false))
        .expect("there is a graphics card")
}

/// The numbers of a picture from the walks and from the fast way, for some skies.
#[test]
#[ignore = "it takes long, on the graphics card"]
fn report_walks() {
    let folder = std::env::var("PICTURES").ok();
    let gpu = card();
    println!("{}", gpu.adapter_info.name);
    let heaps = Clouds {
        cover: 0.4,
        depth: 20.0,
        tall: 600.0,
        ..Clouds::default()
    };
    let grey = Clouds {
        cover: 1.0,
        depth: 16.0,
        size: 6000.0,
        tall: 300.0,
        ..heaps
    };
    let thin = Clouds {
        depth: 4.0,
        ..heaps
    };
    let only = std::env::var("SKY").unwrap_or_default();
    for (name, clouds, up) in [
        ("heaps, high Sun", heaps, 0.9),
        ("heaps, low Sun", heaps, 0.25),
        ("heaps, evening Sun", heaps, 0.105),
        ("grey, high Sun", grey, 0.9),
        ("thin heaps", thin, 0.6),
        ("grey from below", grey, -0.6_f32),
        ("heaps from below", heaps, -0.6),
    ] {
        if !name.contains(&only) {
            continue;
        }
        let (air, mut layer) = layer(&clouds, up.abs());
        layer.source.y = up;
        let fixed = air.fixed();
        // With a Sun as wide as 9°, the walks have much less noise.
        let bends = Bends::new(&fixed.slab.drops, &fixed.slab.spread(0.08));
        let mut scape = Cloudscape::new(&gpu, &bends, 9);
        let row = CloudRow::new(&layer, &bends, scape.detail);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        scape.whole(&gpu, &mut encoder, &row, 200);
        gpu.queue.submit(Some(encoder.finish()));
        gpu.wait_idle().expect("the device works");
        let fast = shown(&gpu, &scape);
        let exact = Exact::new(&gpu, &scape, &fixed.slab.drops).run(&gpu, 100, 64);
        // Close to the Sun, everything depends on the light that goes nearly straight on.
        for (zone, near) in [("far from the Sun", false), ("within 20° of it", true)] {
            let mut offs = [vec![], vec![], vec![]];
            let mut sums = [[0.0; 3]; 2];
            for (i, (fast, exact)) in fast.iter().zip(&exact).enumerate() {
                let place = |i: u32| (i as f32 + 0.5) / SIDE as f32;
                let along = dome_direction(place(i as u32 % SIDE), place(i as u32 / SIDE));
                if along.y < 0.05 || (along.dot(row.sun) > 0.94) != near {
                    continue;
                }
                let one = [fast[0], fast[1] + fast[2], fast[2]];
                let two = [exact[0], exact[2], exact[3]];
                for k in 0..3 {
                    sums[0][k] += one[k];
                    sums[1][k] += two[k];
                }
                // Only where clouds are.
                if exact[3] < 0.5 {
                    offs[0].push((one[0] / two[0] - 1.0).abs());
                    offs[1].push(exact[1] / exact[0]);
                    offs[2].push((one[1] / two[1] - 1.0).abs());
                }
            }
            let count = offs[0].len();
            if count == 0 {
                continue;
            }
            println!("{name}, {zone}: {count} directions");
            for (which, what) in ["the Sun", "the sky", "not met"].into_iter().enumerate() {
                println!(
                    "  {what}: {:.4} of {:.4}, {:+.1} %",
                    sums[0][which] / count as f32,
                    sums[1][which] / count as f32,
                    (sums[0][which] / sums[1][which] - 1.0) * 100.0
                );
            }
            for (offs, what) in offs.iter_mut().zip(["the Sun", "noise in it", "the sky"]) {
                offs.sort_by(f32::total_cmp);
                let at = |part: f32| offs[(part * (count - 1) as f32) as usize] * 100.0;
                println!(
                    "  {what}: off by {:.1}, {:.1}, {:.1} %",
                    at(0.5),
                    at(0.9),
                    at(0.99)
                );
            }
        }
        // Where it is off: by the height over the horizon, and by the angle to the Sun.
        for (what, by_sun) in [("height", false), ("angle to the Sun", true)] {
            let mut bins = [[0.0; 3]; 8];
            for (i, (fast, exact)) in fast.iter().zip(&exact).enumerate() {
                let place = |i: u32| (i as f32 + 0.5) / SIDE as f32;
                let along = dome_direction(place(i as u32 % SIDE), place(i as u32 / SIDE));
                if along.y < 0.05 {
                    continue;
                }
                let part = if by_sun {
                    0.5 - 0.5 * along.dot(row.sun)
                } else {
                    along.y
                };
                let bin = &mut bins[(part * 8.0) as usize];
                bin[0] += fast[0];
                bin[1] += exact[0];
                bin[2] += 1.0;
            }
            let line: Vec<String> = bins
                .iter()
                .map(|[a, b, n]| format!("{:.3} {:+.0}%", b / n, (a / b - 1.0) * 100.0))
                .collect();
            println!("  by {what}: {}", line.join(", "));
        }
        if let Some(folder) = &folder {
            let gray = |value: f32| {
                let v = crate::bands::to_srgb((value / (1.0 + value)).clamp(0.0, 1.0));
                [v, v, v, 255]
            };
            let mut bytes = vec![];
            for y in 0..SIDE as usize {
                for picture in 0..4 {
                    for x in 0..SIDE as usize {
                        let i = y * SIDE as usize + x;
                        bytes.extend(gray(match picture {
                            0 => fast[i][0] * 20.0,
                            1 => exact[i][0] * 20.0,
                            2 => fast[i][1] + fast[i][2],
                            _ => exact[i][2],
                        }));
                    }
                }
            }
            let path =
                std::path::Path::new(folder).join(format!("{}.png", name.replace([' ', ','], "-")));
            ferron_view::image::write_rgba8_png(&path, SIDE * 4, SIDE, &bytes)
                .expect("the folder is there");
        }
    }
}

/// What one sees of an even sheet of clouds on average, for directions with cosines in four ranges: as shown, by random
/// walks if they are asked for, and from the tables of the flat layer, which come from adding and doubling. First light
/// of the Sun, for each lux, and then light of an even sky of 1.
fn sheet(gpu: &GpuContext, depth: f32, up: f32, walks: u32) -> [[[f32; 3]; 2]; 4] {
    let clouds = Clouds {
        cover: 1.0,
        depth,
        tall: 400.0,
        ..Clouds::default()
    };
    let (air, mut layer) = layer(&clouds, up.abs());
    layer.source.y = up;
    // Nothing of the noise is left.
    layer.edge = -1e5;
    layer.mean = 1e5;
    let fixed = air.fixed();
    let spread = fixed.slab.spread(0.08);
    let bends = Bends::new(&fixed.slab.drops, &spread);
    let mut scape = Cloudscape::new(gpu, &bends, 9);
    let row = CloudRow::new(&layer, &bends, scape.detail);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    scape.whole(
        gpu,
        &mut encoder,
        &row,
        if depth > 20.0 { 600 } else { 200 },
    );
    gpu.queue.submit(Some(encoder.finish()));
    let fast = shown(gpu, &scape);
    let exact = if walks > 0 {
        Exact::new(gpu, &scape, &fixed.slab.drops).run(gpu, walks, 64)
    } else {
        vec![[0.0; 4]; fast.len()]
    };
    let mut sums = [[[0.0; 3]; 2]; 4];
    for (i, (fast, exact)) in fast.iter().zip(&exact).enumerate() {
        let place = |i: u32| (i as f32 + 0.5) / SIDE as f32;
        let along = dome_direction(place(i as u32 % SIDE), place(i as u32 / SIDE));
        if !(0.2..1.0).contains(&along.y) || along.dot(row.sun) > 0.94 {
            continue;
        }
        let seen = fixed.slab.seen(depth, along.y, row.sun.y.abs());
        let sun = if up > 0.0 {
            let once = fixed.slab.once(depth, along.y, row.sun.y);
            seen.through + once * spread.at(along.dot(row.sun))
        } else {
            seen.returns
        };
        let sum = &mut sums[((along.y - 0.2) / 0.2) as usize];
        for (sum, light) in sum.iter_mut().zip([
            [fast[0], exact[0], sun],
            [fast[1] + fast[2], exact[2], seen.from_above + seen.behind],
        ]) {
            for (sum, light) in sum.iter_mut().zip(light) {
                *sum += light;
            }
        }
    }
    sums
}

/// Even sheets have a known answer. Without a graphics card there are only eight layers of cells.
#[test]
fn even_sheets_are_as_bright_as_they_should_be() {
    let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
    for (depth, up) in [(4.0, -0.6), (16.0, 0.6), (16.0, -0.6)] {
        for [sun, sky] in sheet(&gpu, depth, up, 0) {
            let off = [sun, sky].map(|[fast, _, table]| fast / table - 1.0);
            println!("{depth} deep, Sun at {up}: {off:+.3?} off");
            assert!(off[0].abs() < 0.2 && off[1].abs() < 0.08);
        }
    }
}

#[test]
#[ignore = "it takes long, on the graphics card"]
fn report_sheets() {
    let gpu = card();
    for depth in [1.0, 4.0, 16.0, 64.0] {
        for up in [0.6, 0.2, -0.6] {
            println!("{depth} deep, Sun at {up}");
            for (i, rows) in sheet(&gpu, depth, up, 32).into_iter().enumerate() {
                let [sun, sky] = rows.map(|[fast, walks, table]| {
                    let [fast, walks] = [fast, walks].map(|v| (v / table - 1.0) * 100.0);
                    format!("fast {fast:+.1}%, walks {walks:+.1}% of the table")
                });
                println!("  from {:.1}: Sun {sun}; sky {sky}", 0.2 + 0.2 * i as f32);
            }
        }
    }
}

/// How long the graphics card takes for each step.
#[test]
#[ignore = "it measures, on the graphics card"]
fn report_cost() {
    let gpu = card();
    let heaps = Clouds {
        depth: 20.0,
        tall: 600.0,
        ..Clouds::default()
    };
    let grey = Clouds {
        cover: 0.95,
        ..heaps
    };
    for (name, clouds, up) in [
        ("heaps", heaps, 0.9),
        ("heaps, low Sun", heaps, 0.15),
        ("grey", grey, 0.9),
    ] {
        let (air, layer) = layer(&clouds, up);
        let fixed = air.fixed();
        let mut scape = Cloudscape::new(&gpu, &fixed.bends, 9);
        let row = CloudRow::new(&layer, &fixed.bends, scape.detail);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        scape.whole(&gpu, &mut encoder, &row, 60);
        gpu.queue.submit(Some(encoder.finish()));
        let steps: Vec<Step> = Step::all(GATHERS).collect();
        let mut all = vec![vec![]; steps.len()];
        for _ in 0..8 {
            for (step, all) in steps.iter().zip(&mut all) {
                let timers = GpuTimers::with_passes(&gpu, 1).expect("the card has timers");
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                let writes = Some(timers.compute_writes(0));
                scape.run(&gpu, &mut encoder, &row, 0, *step, writes);
                timers.resolve(&mut encoder, 2);
                gpu.queue.submit(Some(encoder.finish()));
                gpu.wait_idle().expect("the device works");
                all.push(timers.read_pass_ms(&gpu, 1).expect("the device works")[0]);
            }
        }
        let medians = all.iter_mut().map(|times| {
            times.sort_by(f64::total_cmp);
            times[times.len() / 2]
        });
        // What is done in each frame.
        let (mut frames, mut kinds) = (vec![0.0], [0.0; 6]);
        for (step, time) in steps.iter().zip(medians) {
            let kind = match step {
                Step::Plan => 0,
                Step::Sunshine(_) => 1,
                Step::Cells(_) => 2,
                Step::Gather(_) => 3,
                Step::Shade => 4,
                Step::See(_) => 5,
            };
            kinds[kind] += time;
            *frames.last_mut().expect("there is one") += time;
            if !step.is_quick() {
                frames.push(0.0);
            }
        }
        frames.pop();
        let whole: f64 = frames.iter().sum();
        let most = frames.iter().copied().fold(0.0, f64::max);
        let mut line = format!(
            "{name}: {:.2} ms in a frame, at most {most:.2}, {} frames;",
            whole / frames.len() as f64,
            frames.len()
        );
        for (what, time) in ["plan", "sunshine", "cells", "light", "shadows", "picture"]
            .iter()
            .zip(kinds)
        {
            line += &format!(" {what} {time:.2}");
        }
        println!("{line}");
    }
}

/// How often light has to be gathered until it stays the same.
#[test]
#[ignore = "it measures, on the graphics card"]
fn report_settling() {
    let gpu = card();
    let heaps = Clouds {
        depth: 20.0,
        tall: 700.0,
        ..Clouds::default()
    };
    let towers = Clouds {
        depth: 60.0,
        tall: 2200.0,
        size: 5000.0,
        ..heaps
    };
    let grey = Clouds {
        cover: 0.95,
        ..heaps
    };
    for (name, clouds) in [("heaps", heaps), ("towers", towers), ("grey", grey)] {
        let (air, layer) = layer(&clouds, 0.6);
        let bends = &air.fixed().bends;
        let sums = [12, 24, 48, 96, 192, 768].map(|gathers| {
            let mut scape = Cloudscape::new(&gpu, bends, 9);
            let row = CloudRow::new(&layer, bends, scape.detail);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            scape.whole(&gpu, &mut encoder, &row, gathers);
            gpu.queue.submit(Some(encoder.finish()));
            let light = shown(&gpu, &scape);
            (gathers, light.iter().map(|light| light[0]).sum::<f32>())
        });
        let all = sums[5].1;
        let line = sums.map(|(gathers, sum)| format!("{gathers}: {:.1}%", 100.0 * sum / all));
        println!("{name}: {}", line.join(", "));
    }
}
