// The Vicsek model. Every particle takes the mean direction of all particles within the radius,
// itself included, with some noise, and then moves on at a speed that never changes.

struct Vicsek {
    radius: f32,
    speed: f32,       // way in one step
    noise: f32,       // from 0 to 1
    vectorial: u32,   // whether noise is added to the neighbours' directions, or to their mean
    seed: u32,
    step: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(1) var<uniform> vicsek: Vicsek;

const TAU: f32 = 6.283185307179586;

// A random direction around `axis`, spread evenly over a cap that covers the fraction `share` of
// all directions.
fn around(axis: Vec, share: f32, random: vec2<f32>) -> Vec {
    var a: vec3<f32>;
    for (var i = 0u; i < DIM; i++) {
        a[i] = axis[i];
    }
    var turned: vec3<f32>;
    if DIM == 2u {
        let angle = TAU * share * (random.x - 0.5);
        turned = cos(angle) * a + sin(angle) * vec3(-a.y, a.x, 0.0);
    } else {
        // On a sphere, bands of the same height have the same area.
        let depth = 2.0 * share * random.x;
        let angle = TAU * random.y;
        // Two directions at right angles to the axis and each other (Duff et al. 2017).
        let side = select(-1.0, 1.0, a.z >= 0.0);
        let s = -1.0 / (side + a.z);
        let t = a.x * a.y * s;
        let u = vec3(1.0 + side * a.x * a.x * s, side * t, -side * a.x);
        let v = vec3(t, side + a.y * a.y * s, -a.y);
        turned = (1.0 - depth) * a
            + sqrt(depth * (2.0 - depth)) * (cos(angle) * u + sin(angle) * v);
    }
    var result: Vec;
    for (var i = 0u; i < DIM; i++) {
        result[i] = turned[i];
    }
    return normalize(result);
}

@compute @workgroup_size(256)
fn interact(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= particle_count() {
        return;
    }
    let p = position_of(near[i]);
    let label = near[i].w;

    var sum: Vec;
    var neighbours = 0u;
    let home = grid_coord(grid, p);
    for (var k = 0u; k < RANGES; k++) {
        let cells = grid_range(grid, home, k);
        for (var j = starts[cells.first]; j < starts[cells.end]; j++) {
            let offset = grid_offset(grid, p, position_of(near[j]));
            if dot(offset, offset) < vicsek.radius * vicsek.radius {
                sum += speed_of(j);
                neighbours++;
            }
        }
    }

    // All have the same speed. It may be the one from before the rules changed.
    let speed = length(speed_of(i));
    if speed > 0.0 {
        sum /= speed;
    }

    let random = fraction(random_at(vec2(vicsek.seed, label >> 8u), vec2(vicsek.step, 0u)));
    var first: Vec;
    first[0] = 1.0;
    let anywhere = around(first, 1.0, random);
    if vicsek.vectorial == 1u {
        sum += anywhere * vicsek.noise * f32(neighbours);
    }
    var direction = anywhere;
    let total = length(sum);
    if total > 0.0 {
        direction = sum / total;
        if vicsek.vectorial == 0u {
            direction = around(direction, vicsek.noise, random);
        }
    }

    store(i, moved(Motion(p, direction * vicsek.speed), 1.0));
    labels[i] = label;
}
