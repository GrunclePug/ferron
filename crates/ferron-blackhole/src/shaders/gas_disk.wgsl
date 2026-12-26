// A thin disk with a soft surface, for eyes: `SoftDisk` in gas.rs. gas[0] is its height, outer
// edge, depth and roughness, gas[1] the last stable orbit, and the time since the clouds of now
// began, their number, and how long they last. Its temperatures are in a table.

/// How much light is taken for each unit of length, and the temperature in kelvin.
struct Cloud {
    take: f32,
    kelvin: f32,
    velocity: vec4<f32>,
};

fn smooth01(x: f32) -> f32 {
    let y = clamp(x, 0.0, 1.0);
    return y * y * (3.0 - 2.0 * y);
}

/// The area under a bell curve further out than `x` sigmas on both sides: Abramowitz and Stegun
/// 7.1.26.
fn outside_of(x: f32) -> f32 {
    let y = abs(x) / sqrt(2.0);
    let t = 1.0 / (1.0 + 0.3275911 * y);
    let sum = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741
        + t * (-1.453152027 + t * 1.061405429))));
    return sum * exp(-y * y);
}

fn hash(at: vec3<i32>, seed: u32) -> f32 {
    var x = bitcast<vec3<u32>>(at) * vec3<u32>(0x8da6b343u, 0xd8163841u, 0xcb1ab31fu);
    var y = x.x ^ x.y ^ x.z ^ (seed * 0x9e3779b9u);
    y = (y ^ (y >> 15u)) * 0x2c1b3c6du;
    y = (y ^ (y >> 12u)) * 0x297a2d39u;
    y = y ^ (y >> 15u);
    return f32(y >> 8u) / 16777216.0;
}

/// Smooth noise from -1 to 1 that comes around after `period` along the second axis.
fn noise(at: vec3<f32>, period: i32, seed: u32) -> f32 {
    let low = vec3<i32>(floor(at));
    let part = at - floor(at);
    let t = part * part * (3.0 - 2.0 * part);
    var sum = 0.0;
    for (var corner = 0; corner < 8; corner++) {
        let up = vec3<i32>(corner & 1, (corner >> 1u) & 1, (corner >> 2u) & 1);
        let share = select(1.0 - t, t, up == vec3<i32>(1));
        var cell = low + up;
        cell.y = ((cell.y % period) + period) % period;
        sum += share.x * share.y * share.z * hash(cell, seed);
    }
    return 2.0 * sum - 1.0;
}

/// Clouds that go around with the gas, so they are drawn out to streaks. New ones fade in before
/// the old ones are wound up too far.
fn clouds(place: Place, height: f32) -> f32 {
    let around = atan2(place.direction.y, place.direction.x) / (2.0 * PI);
    let speed = turning(max(place.radius, s.gas[1].x)) / (2.0 * PI);
    let lasts = s.gas[1].w;
    var sum = 0.0;
    for (var turn = 0; turn < 2; turn++) {
        let time = (place.time - s.view.x + s.gas[1].y) / lasts + 0.5 * f32(turn);
        let age = time - floor(time);
        let seed = u32(i32(s.gas[1].z) + i32(floor(time)) + 4096) * 2u + u32(turn);
        let at = around - speed * (age - 0.5) * lasts;
        let radial = log(place.radius);
        var one = 0.0;
        var size = 1.0;
        var share = 0.5;
        for (var octave = 0u; octave < 4u; octave++) {
            let period = i32(10.0 * size);
            let where_to = vec3<f32>(9.0 * radial * size, at * f32(period), height * 0.8 * size);
            one += share * noise(where_to, period, seed * 8u + octave);
            size *= 2.0;
            share *= 0.6;
        }
        sum += one * sin(PI * age);
    }
    return sum;
}

fn cloud_at(place: Place) -> Cloud {
    let r = place.radius;
    let height = place.direction.z / s.gas[0].x;
    let last = s.gas[1].x;
    var cloud: Cloud;
    if abs(height) > 4.5 || r > s.gas[0].y {
        return cloud;
    }
    let inside = smooth01((r / last - 0.75) / 0.35);
    let outside = 1.0 - smooth01((r / s.gas[0].y - 0.75) / 0.25);
    var cover = exp(-0.5 * height * height) * inside * outside;
    var warm = 1.0;
    if ROUGH && cover > 3e-3 {
        // Clouds take long to compute, and hardly show where there is little gas.
        let rough = s.gas[0].w * clouds(place, height) * smoothstep(3e-3, 3e-2, cover);
        cover *= exp(3.5 * rough);
        warm = exp(0.35 * rough);
    }
    cloud.take = s.gas[0].z * cover / (s.gas[0].x * r * sqrt(2.0 * PI));
    let above = 0.5 * s.gas[0].z * outside_of(height);
    cloud.kelvin = row(FIRST_WARM, ROWS_WARM, log(r / s.hole.y) / log(s.gas[0].y / s.hole.y)).x
        * warm * pow(0.75 * (above + 2.0 / 3.0), 0.25);
    if r > last {
        let along = vec4<f32>(1.0, 0.0, 0.0, turning(r) * place.wide);
        cloud.velocity = along / sqrt(-dot(lowered(place, along), along));
    } else {
        cloud.velocity = sinking(place, 0.0, last);
    }
    return cloud;
}

fn stride_at(ray: Ray) -> f32 {
    let z = abs(ray.n.z);
    let height = s.gas[0].x;
    return clamp(0.4 * (z - 3.0 * height), 0.4 * height, 0.3);
}
