//! All ways to find what a ray meets give the same answers.

use bytemuck::{Pod, Zeroable};
use ferron_core::Rng;
use ferron_core::glam::Vec3;
use ferron_gpu::{Bounds, Doubts, Form, GpuContext, Placed, Rays, Way, read_buffer};

const RAYS: u32 = 4096;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct Met {
    distance: f32,
    placed: u32,
    part: u32,
    blocked: u32,
    across: [f32; 2],
    _pad: [f32; 2],
}

/// Balls that fill their boxes, and rays that are given.
const SHADER: &str = "
@group(0) @binding(0) var<storage, read> balls: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> rays: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> mets: array<Met4>;

struct Met4 { distance: f32, placed: u32, part: u32, blocked: u32, across: vec2<f32>, pad: vec2<f32> }

fn meet(placed: u32, part: u32, start: vec3<f32>, along: vec3<f32>, nearest: f32, furthest: f32) -> f32 {
    let ball = balls[part];
    let to = start - ball.xyz;
    let a = dot(along, along);
    let middle = -dot(to, along) / a;
    // From the point next to the middle of the ball, so that nothing large cancels.
    let off = to + middle * along;
    let d = (ball.w * ball.w - dot(off, off)) / a;
    if d < 0.0 { return -1.0; }
    let near = middle - sqrt(d);
    let far = middle + sqrt(d);
    if near >= nearest && near <= furthest { return near; }
    if far >= nearest && far <= furthest { return far; }
    return -1.0;
}

@compute @workgroup_size(64) fn search(@builtin(global_invocation_id) id: vec3<u32>) {
    // Without boxes, nothing asks for `meet`.
    _ = &balls;
    let start = rays[2u * id.x];
    let along = rays[2u * id.x + 1u].xyz;
    // Every third ray looks for one kind only.
    let kinds = select(0xffu, 2u, id.x % 3u == 1u);
    let met = first_met_of(kinds, start.xyz, along, 0.001, start.w);
    let blocked = anything_met_of(kinds, start.xyz, along, 0.001, start.w);
    mets[id.x] = Met4(met.distance, met.placed, met.part, u32(blocked), met.across, vec2(0.0));
}
";

struct Scene {
    balls: Vec<[f32; 4]>,
    corners: Vec<[f32; 3]>,
    faces: Vec<[u32; 3]>,
    placed: Vec<Placed>,
}

fn random_vec(rng: &mut Rng, size: f32) -> Vec3 {
    let mut part = || (rng.next_f32() * 2.0 - 1.0) * size;
    Vec3::new(part(), part(), part())
}

impl Scene {
    /// Balls as form 0 and triangles as form 1, if there are any.
    fn new(balls: u32, triangles: u32, copies: u32) -> Self {
        let mut rng = Rng::new(3, u64::from(balls + triangles + copies));
        let balls = (0..balls)
            .map(|_| {
                random_vec(&mut rng, 10.0)
                    .extend(0.1 + rng.next_f32() * 0.4)
                    .to_array()
            })
            .collect::<Vec<_>>();
        let mut corners = vec![];
        for _ in 0..triangles {
            let middle = random_vec(&mut rng, 10.0);
            corners.extend((0..3).map(|_| (middle + random_vec(&mut rng, 0.8)).to_array()));
        }
        let faces = (0..triangles)
            .map(|i| [3 * i, 3 * i + 1, 3 * i + 2])
            .collect();
        let forms = u32::from(!balls.is_empty()) + u32::from(triangles > 0);
        let placed = if copies == forms {
            (0..forms).map(Placed::still).collect()
        } else {
            (0..copies)
                .map(|i| Self::place(&mut rng, i % forms))
                .collect()
        };
        Self {
            balls,
            corners,
            faces,
            placed,
        }
    }

    /// A form turned, stretched and moved in some way.
    fn place(rng: &mut Rng, form: u32) -> Placed {
        let x = random_vec(rng, 1.0).normalize() * (0.2 + 0.2 * rng.next_f32());
        let y = x.cross(random_vec(rng, 1.0)).normalize() * 0.3;
        let z = x.cross(y).normalize() * 0.4;
        let at = random_vec(rng, 9.0);
        let mut place = [0.0; 12];
        for row in 0..3 {
            place[4 * row..4 * row + 4].copy_from_slice(&[x[row], y[row], z[row], at[row]]);
        }
        // Some are of one kind, and some aren't there at all.
        let kinds = [0xff, 1, 2, 0][rng.below(4) as usize];
        Placed { form, place, kinds }
    }

    fn boxes(&self) -> Vec<Bounds> {
        self.balls
            .iter()
            .map(|&[x, y, z, r]| Bounds {
                low: [x - r, y - r, z - r],
                high: [x + r, y + r, z + r],
            })
            .collect()
    }

    fn forms<'a>(&'a self, boxes: &'a [Bounds]) -> Vec<Form<'a>> {
        let mut forms = vec![];
        if !boxes.is_empty() {
            forms.push(Form::Boxes(boxes));
        }
        if !self.faces.is_empty() {
            forms.push(Form::Triangles {
                corners: &self.corners,
                faces: &self.faces,
            });
        }
        forms
    }

    fn rays(&self, gpu: &GpuContext, way: Way) -> Rays {
        Rays::new(gpu, way, &self.forms(&self.boxes()), &self.placed).expect("the scene is fine")
    }

    /// What `RAYS` random rays meet, with the scene that `rays` holds and our balls.
    fn search(&self, gpu: &GpuContext, rays: &Rays) -> Vec<Met> {
        let pipeline = gpu.compute_pipeline(&(rays.source(1) + SHADER), "search");
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let write = |label, data: &[[f32; 4]], encoder: &mut _| {
            let buffer = gpu.storage_buffer(label, 4 * data.len().max(1) as u32);
            gpu.record_write(encoder, &buffer, data);
            buffer
        };
        let balls = write("balls", &self.balls, &mut encoder);
        let lines = write("rays", &lines(), &mut encoder);
        let mets = gpu.storage_buffer("mets", 8 * RAYS);
        let group = gpu.bind_group(&pipeline, &[(0, &balls), (1, &lines), (2, &mets)]);
        let scene = rays.bind_group(gpu, &pipeline, 1);
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.set_bind_group(1, &scene, &[]);
        pass.dispatch_workgroups(RAYS / 64, 1, 1);
        drop(pass);
        gpu.queue.submit(Some(encoder.finish()));
        read_buffer(gpu, &mets, RAYS as usize).expect("the device works")
    }
}

/// Where each ray starts, how far it goes, and its direction. Some go along an axis.
fn lines() -> Vec<[f32; 4]> {
    let mut rng = Rng::new(9, 9);
    (0..RAYS)
        .flat_map(|i| {
            let start = random_vec(&mut rng, 12.0).extend(if i % 5 == 0 { 3.0 } else { 100.0 });
            let along = match i % 7 {
                0 => Vec3::X,
                1 => -Vec3::Z,
                _ => random_vec(&mut rng, 1.0),
            };
            [start.to_array(), along.extend(0.0).to_array()]
        })
        .collect()
}

fn scenes() -> [(&'static str, Scene); 5] {
    [
        ("balls", Scene::new(2000, 0, 1)),
        ("triangles", Scene::new(0, 1500, 1)),
        ("copies of balls", Scene::new(60, 0, 110)),
        ("copies of both", Scene::new(40, 50, 160)),
        ("a few of each", Scene::new(300, 300, 8)),
    ]
}

/// Compare a way with trying everything. Triangles that the hardware meets may round otherwise.
fn compare(gpu: &GpuContext, way: Way, name: &str, scene: &Scene) {
    let plain = scene.search(gpu, &scene.rays(gpu, Way::Plain));
    for (i, met) in plain
        .iter()
        .enumerate()
        .filter(|(_, met)| met.distance >= 0.0)
    {
        let wanted = if i % 3 == 1 { 2 } else { 0xff };
        assert!(scene.placed[met.placed as usize].kinds & wanted != 0);
    }
    let found = scene.search(gpu, &scene.rays(gpu, way));
    agree(way, name, &plain, &found);
}

fn agree(way: Way, name: &str, plain: &[Met], found: &[Met]) {
    let hits = plain.iter().filter(|met| met.distance >= 0.0).count();
    let mut furthest = 0.0_f32;
    let mut others = 0;
    for (a, b) in plain.iter().zip(found) {
        assert_eq!(b.blocked == 1, b.distance >= 0.0, "{name}: {b:?}");
        if (a.placed, a.part, a.distance < 0.0) == (b.placed, b.part, b.distance < 0.0) {
            furthest = furthest.max((a.distance - b.distance).abs());
        } else {
            others += 1;
        }
    }
    println!(
        "{way:?}, {name}: {hits} of {RAYS} met something, {others} something else, distances within {furthest:e}"
    );
    assert!(
        hits > RAYS as usize / 40,
        "{name}: only {hits} rays meet something"
    );
    if way == Way::Tree {
        assert_eq!(plain, found, "{name}");
    } else {
        // A ray through the edge of a triangle can go either way.
        assert!(
            others <= 2 && furthest < 2e-4,
            "{name}: {others}, {furthest:e}"
        );
    }
}

/// Move everything, and compare with a scene that began like that.
fn compare_moved(gpu: &GpuContext, way: Way) {
    let mut scene = Scene::new(40, 50, 160);
    let mut rays = scene.rays(gpu, way);
    let mut rng = Rng::new(5, 5);
    for ball in &mut scene.balls {
        for part in &mut ball[..3] {
            *part += rng.next_f32();
        }
    }
    for corner in &mut scene.corners {
        *corner = (Vec3::from(*corner) * 0.9 + random_vec(&mut rng, 0.2)).to_array();
    }
    for (i, placed) in (0..).zip(&mut scene.placed) {
        *placed = Scene::place(&mut rng, i % 2);
    }
    let boxes = scene.boxes();
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    for (i, form) in scene.forms(&boxes).iter().enumerate() {
        rays.refit(gpu, &mut encoder, i, form)
            .expect("it has the same parts");
    }
    rays.place(gpu, &mut encoder, &scene.placed)
        .expect("there are as many");
    gpu.queue.submit(Some(encoder.finish()));
    let plain = scene.search(gpu, &scene.rays(gpu, Way::Plain));
    agree(way, "moved", &plain, &scene.search(gpu, &rays));
}

/// Begin with some copies, add more forms and copies, and compare with a scene that had all of them.
fn compare_grown(gpu: &GpuContext, way: Way) {
    let scene = Scene::new(40, 50, 160);
    let boxes = scene.boxes();
    let forms = scene.forms(&boxes);
    // The later copies are of the forms that come later, which look the same.
    let placed: Vec<Placed> = (0..)
        .zip(&scene.placed)
        .map(|(i, copy)| Placed {
            form: copy.form + if i < 20 { 0 } else { 2 },
            ..*copy
        })
        .collect();
    let mut rays = Rays::new(gpu, way, &forms, &placed[..20]).expect("the scene is fine");
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    rays.add(gpu, &mut encoder, &forms)
        .expect("there is enough room");
    rays.grow(gpu, &mut encoder, placed.len())
        .expect("there is enough room");
    // One by one, as things come into a world.
    for number in (20..placed.len()).rev() {
        rays.update(gpu, &mut encoder, &[], &[(number as u32, placed[number])])
            .expect("the form is there");
    }
    gpu.queue.submit(Some(encoder.finish()));
    let plain = scene.search(gpu, &scene.rays(gpu, Way::Plain));
    agree(way, "grown", &plain, &scene.search(gpu, &rays));
}

#[test]
fn a_tree_finds_what_trying_everything_finds() {
    let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
    for (name, scene) in scenes() {
        compare(&gpu, Way::Tree, name, &scene);
    }
    compare_moved(&gpu, Way::Tree);
    compare_grown(&gpu, Way::Tree);
    compare_grown(&gpu, Way::Plain);
}

/// The plain way on the graphics card against the same in `f64` on the processor.
#[test]
fn balls_are_where_they_should_be() {
    let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
    let scene = Scene::new(2000, 0, 1);
    let found = scene.search(&gpu, &scene.rays(&gpu, Way::Plain));
    let mut furthest = 0.0_f64;
    for (met, ray) in found.iter().zip(lines().as_chunks::<2>().0) {
        let start = Vec3::from_slice(&ray[0]).as_dvec3();
        let along = Vec3::from_slice(&ray[1]).as_dvec3();
        let roots = scene.balls.iter().enumerate().flat_map(|(i, ball)| {
            let to = start - Vec3::from_slice(ball).as_dvec3();
            let (a, b) = (along.length_squared(), to.dot(along));
            let radius = f64::from(ball[3]);
            let d = b * b - a * (to.length_squared() - radius * radius);
            [-1.0, 1.0].map(|side| (i as u32, (-b + side * d.sqrt()) / a))
        });
        let best = roots
            .filter(|(_, t)| *t >= 0.001 && *t <= f64::from(ray[0][3]))
            .min_by(|a, b| a.1.total_cmp(&b.1));
        match best {
            None => assert!(met.distance < 0.0, "{met:?}"),
            Some((part, distance)) => {
                assert_eq!(met.part, part);
                furthest = furthest.max((f64::from(met.distance) - distance).abs());
            }
        }
    }
    println!("distances within {furthest:e}");
    assert!(furthest < 2e-4, "{furthest:e}");
}

#[test]
fn wrong_scenes_are_refused() {
    let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
    let good = [Bounds {
        low: [0.0; 3],
        high: [1.0; 3],
    }];
    let broken = [Bounds {
        low: [0.0; 3],
        high: [f32::NAN; 3],
    }];
    let still = [Placed::still(0)];
    let new = |form, placed: &[Placed]| Rays::new(&gpu, Way::Tree, &[form], placed);
    assert!(new(Form::Boxes(&good), &still).is_ok());
    assert!(new(Form::Boxes(&broken), &still).is_err());
    assert!(new(Form::Boxes(&[]), &still).is_err());
    assert!(new(Form::Boxes(&good), &[]).is_err());
    assert!(new(Form::Boxes(&good), &[Placed::still(1)]).is_err());
    let flat = Placed {
        place: [0.0; 12],
        ..still[0]
    };
    assert!(new(Form::Boxes(&good), &[flat]).is_err());
    let faces = Form::Triangles {
        corners: &[[0.0; 3]; 3],
        faces: &[[0, 1, 3]],
    };
    assert!(new(faces, &still).is_err());
    // This device was made without ray queries.
    assert!(Rays::new(&gpu, Way::Hardware, &[Form::Boxes(&good)], &still).is_err());
    let mut rays = new(Form::Boxes(&good), &still).expect("it is fine");
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let two = [good[0]; 2];
    assert!(
        rays.refit(&gpu, &mut encoder, 0, &Form::Boxes(&two))
            .is_err()
    );
    assert!(
        rays.refit(&gpu, &mut encoder, 1, &Form::Boxes(&good))
            .is_err()
    );
    assert!(rays.place(&gpu, &mut encoder, &[still[0]; 2]).is_err());
    let moved = Placed {
        place: [1.0, 0.0, 0.0, 5.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        ..still[0]
    };
    assert!(rays.place(&gpu, &mut encoder, &[moved]).is_err());
    assert!(rays.place(&gpu, &mut encoder, &still).is_ok());
}

/// The hardware of the graphics card, which lavapipe plays here.
#[test]
fn the_hardware_finds_what_trying_everything_finds() {
    let gpu = GpuContext::new_headless_with_rays(true).expect("lavapipe has ray queries");
    assert_eq!(Way::best(&gpu), Way::Hardware);
    for (name, scene) in scenes() {
        compare(&gpu, Way::Hardware, name, &scene);
    }
    compare_moved(&gpu, Way::Hardware);
    compare_grown(&gpu, Way::Hardware);
}

/// Rays whose numbers come straight from a buffer.
const ANY_RAYS: &str = "
@group(0) @binding(0) var<storage, read> rays: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> mets: array<vec2<f32>>;

@compute @workgroup_size(1) fn search(@builtin(global_invocation_id) id: vec3<u32>) {
    let start = rays[2u * id.x];
    let along = rays[2u * id.x + 1u];
    let met = first_met(start.xyz, along.xyz, start.w, along.w);
    let blocked = anything_met(start.xyz, along.xyz, start.w, along.w);
    mets[id.x] = vec2(met.distance, f32(u32(blocked)));
}
";

/// `wgpu` doesn't watch rays among triangles, so they have to keep the rules of the hardware by themselves.
fn broken_rays_meet_nothing(gpu: &GpuContext) {
    let corners = [[-9.0, -9.0, -2.0], [9.0, -9.0, -2.0], [0.0, 9.0, -2.0]];
    let form = Form::Triangles {
        corners: &corners,
        faces: &[[0, 1, 2]],
    };
    let rays =
        Rays::new(gpu, Way::Hardware, &[form], &[Placed::still(0)]).expect("the scene is fine");
    let source = rays.source(1) + ANY_RAYS;
    assert_eq!(Doubts::about(&source), Doubts::default());

    // Where it starts and its nearest distance, its direction and its furthest one.
    let good = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 100.0];
    let mut lines = vec![(good, true)];
    let (nan, infinite) = (f32::NAN, f32::INFINITY);
    for i in 0..7 {
        for broken in [nan, -nan, infinite, -infinite] {
            let mut line = good;
            line[i] = broken;
            lines.push((line, false));
        }
    }
    for (nearest, furthest, meets) in [
        (0.0, infinite, true),
        (0.0, nan, false),
        (0.0, -infinite, false),
        (-1.0, 100.0, false),
        (3.0, 1.0, false),
        (infinite, infinite, false),
        (0.0, 1.0, false),
    ] {
        let mut line = good;
        (line[3], line[7]) = (nearest, furthest);
        lines.push((line, meets));
    }

    let pipeline = gpu.compute_pipeline(&source, "search");
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let numbers: Vec<_> = lines.iter().map(|(line, _)| *line).collect();
    let given = gpu.storage_buffer("rays", 8 * lines.len() as u32);
    gpu.record_write(&mut encoder, &given, &numbers);
    let mets = gpu.storage_buffer("mets", 2 * lines.len() as u32);
    let group = gpu.bind_group(&pipeline, &[(0, &given), (1, &mets)]);
    let scene = rays.bind_group(gpu, &pipeline, 1);
    let mut pass = encoder.begin_compute_pass(&Default::default());
    pass.set_pipeline(&pipeline);
    pass.set_bind_group(0, &group, &[]);
    pass.set_bind_group(1, &scene, &[]);
    pass.dispatch_workgroups(lines.len() as u32, 1, 1);
    drop(pass);
    gpu.queue.submit(Some(encoder.finish()));
    let mets: Vec<[f32; 2]> = read_buffer(gpu, &mets, lines.len()).expect("the device works");
    for ((line, meets), met) in lines.iter().zip(mets) {
        let want = if *meets { [2.0, 1.0] } else { [-1.0, 0.0] };
        assert_eq!(met, want, "{line:?}");
    }
}

#[test]
fn broken_rays_meet_nothing_with_the_hardware() {
    let gpu = GpuContext::new_headless_with_rays(true).expect("lavapipe has ray queries");
    broken_rays_meet_nothing(&gpu);
}

#[test]
#[ignore = "needs a card that traces rays"]
fn broken_rays_meet_nothing_on_a_card() {
    let gpu = GpuContext::new_headless_with_rays(false).expect("the card has ray queries");
    broken_rays_meet_nothing(&gpu);
}
