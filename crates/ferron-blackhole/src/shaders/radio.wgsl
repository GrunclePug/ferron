// Radio light of gas, with polarisation, from the eye backwards.

@group(0) @binding(2) var<storage, read_write> light_out: array<vec4<f32>>;

/// What the gas does to light at one place, for each unit of length, with the axes of the gas:
/// as in synchrotron.rs, where the fits are. `x` is I, `y` is Q and `z` is V.
struct Medium {
    emission: vec3<f32>,
    absorption: vec3<f32>,
    // Conversion and rotation.
    turning: vec2<f32>,
};

fn medium_of(density: f32, heat: f32, field: f32, frequency: f32, cos: f32) -> Medium {
    var medium: Medium;
    let wide = sqrt(max(1.0 - cos * cos, 1e-8));
    let critical = field * wide * heat * heat;
    // With so little heat there is no light, and the fits have no meaning.
    if density <= 0.0 || critical <= 0.0 || heat < 0.01 {
        return medium;
    }
    let x = s.light.x * frequency / critical;
    let third = exp2(log2(x) / 3.0);
    let one = 1.0 / third;
    let fade = exp(-1.8899 * third);
    let lines = s.light.y * density * frequency / (heat * heat) * fade;
    medium.emission = lines * vec3<f32>(
        2.5651 * (1.0 + one * (1.92 + 0.9977 * one)),
        2.5651 * (1.0 + one * (0.932 + 0.4998 * one)),
        // 2 / (3 √3) over 1 / (2 √3)
        4.0 / 3.0 * cos / (wide * heat)
            * one * (2.0377 + 0.02955 * sqrt(one) + one * (3.423 + 1.8138 * one)),
    );
    let quantum = s.light.z * frequency / heat;
    let black = s.light.w * frequency * frequency * frequency
        / select(exp(quantum) - 1.0, quantum * (1.0 + 0.5 * quantum), quantum < 0.01);
    medium.absorption = medium.emission / black;
    if FARADAY {
        let warmth = row(FIRST_HEAT, ROWS_HEAT, (log(heat) - LOWEST_HEAT) / RANGE_HEAT);
        let slow = row(FIRST_FARADAY, ROWS_FARADAY, (log(x) - LOWEST_X) / RANGE_X);
        let turns = s.turn.x * density * field / (frequency * frequency);
        medium.turning = turns * vec2<f32>(
            s.turn.y * field / frequency * wide * wide * slow.x * (warmth.w + 6.0 * heat),
            2.0 * cos * (warmth.x - warmth.y * slow.y + warmth.z * slow.z),
        );
    }
    return medium;
}

/// Light that got through so far, `sum`, and what the gas behind still counts: the columns belong
/// to `I`, `Q`, `U` and `V` there, and the rows to those at the eye.
struct Gathered {
    sum: vec4<f32>,
    left: mat4x4<f32>,
};

/// (1 - e^(-k h)) / k
fn grown(rate: f32, step: f32) -> f32 {
    let depth = rate * step;
    return step * select((1.0 - exp(-depth)) / depth, 1.0 - 0.5 * depth, abs(depth) < 1e-3);
}

/// Turn `Q`, `U` and `V` of the gas behind by `angle` around `axis`, which has no `U`.
fn spun(left: mat4x4<f32>, axis: vec2<f32>, angle: f32) -> mat4x4<f32> {
    let c = cos(angle);
    let d = sin(angle);
    let along = (left[1] * axis.x + left[3] * axis.y) * (1.0 - c);
    return mat4x4<f32>(
        left[0],
        left[1] * c + left[2] * (axis.y * d) + along * axis.x,
        left[2] * c + (left[3] * axis.x - left[1] * axis.y) * d,
        left[3] * c - left[2] * (axis.x * d) + along * axis.y,
    );
}

/// One more piece of gas behind all others. `twice` is the cosine and sine of twice the angle on
/// the picture from north to where the axis of the gas points.
fn behind(before: Gathered, medium: Medium, twice: vec2<f32>, step: f32) -> Gathered {
    var after = before;
    if !POLARISED {
        let passed = before.left[0].x;
        after.sum.x += passed * medium.emission.x * grown(medium.absorption.x, step);
        after.left[0].x = passed * exp(-medium.absorption.x * step);
        return after;
    }
    // To the axes of the gas.
    var left = before.left;
    left[1] = before.left[1] * twice.x + before.left[2] * twice.y;
    left[2] = before.left[2] * twice.x - before.left[1] * twice.y;
    let speed = length(medium.turning);
    let angle = 0.5 * speed * step;
    let axis = medium.turning / max(speed, 1e-30);
    if FARADAY && angle > 1e-5 {
        left = spun(left, axis, angle);
    }
    // Light along the axis of absorption, light against it, and the rest.
    let strength = length(medium.absorption.yz);
    let way = select(vec2<f32>(1.0, 0.0), medium.absorption.yz / strength, strength > 0.0);
    let rate = medium.absorption.x;
    let along = dot(way, medium.emission.yz);
    let plus = (medium.emission.x + along) * grown(rate + strength, step);
    let minus = (medium.emission.x - along) * grown(rate - strength, step);
    let rest = (medium.emission.yz - way * along) * grown(rate, step);
    let lines = way * (0.5 * (plus - minus)) + rest;
    after.sum += left * vec4<f32>(0.5 * (plus + minus), lines.x, 0.0, lines.y);

    let same = left[1] * way.x + left[3] * way.y;
    let faded = exp(-rate * step);
    let first = (left[0] + same) * (0.5 * exp(-(rate + strength) * step));
    let second = (left[0] - same) * (0.5 * exp(-(rate - strength) * step));
    left[0] = first + second;
    left[1] = (left[1] - same * way.x) * faded + (first - second) * way.x;
    left[2] = left[2] * faded;
    left[3] = (left[3] - same * way.y) * faded + (first - second) * way.y;
    if FARADAY && angle > 1e-5 {
        left = spun(left, axis, angle);
    }
    after.left = left;
    after.left[1] = left[1] * twice.x - left[2] * twice.y;
    after.left[2] = left[2] * twice.x + left[1] * twice.y;
    return after;
}

/// The gas at a point of the ray.
fn meet(before: Gathered, ray: Ray, north: vec2<f32>, step: f32) -> Gathered {
    var place = place_of(ray);
    if FROZEN {
        place.time = s.steps.w;
    }
    let matter = matter_at(place);
    var hot = vec2<f32>(0.0);
    if BLOBS {
        hot = blobs_at(place);
    }
    if matter.density + hot.x <= 0.0 {
        return before;
    }
    let flow = inflow(ray);
    let momentum = momentum_of(ray, flow);
    let frequency = -dot(momentum, matter.velocity);
    let along = dot(momentum, matter.field) / frequency;
    let size = sqrt(max(dot(lowered(place, matter.field), matter.field), 0.0));
    if size < 1e-12 {
        return before;
    }
    let cos = clamp(along / size, -1.0, 1.0);
    var medium = medium_of(matter.density, matter.heat, size, frequency, cos);
    if BLOBS && hot.x > 1e-6 * matter.density {
        let more = medium_of(hot.x, hot.y / hot.x, size, frequency, cos);
        medium.emission += more.emission;
        medium.absorption += more.absorption;
        medium.turning += more.turning;
    }
    var twice = vec2<f32>(1.0, 0.0);
    if POLARISED {
        // Light swings across the field, so this is half a turn off.
        let across = (matter.field + matter.velocity * along) / size;
        let turn = times(carried(ray, flow, across), vec2<f32>(north.x, -north.y));
        twice = vec2<f32>(turn.y * turn.y - turn.x * turn.x, 2.0 * turn.x * turn.y)
            / max(dot(turn, turn), 1e-30);
    }
    medium.emission /= frequency * frequency;
    medium.absorption *= frequency;
    medium.turning *= frequency;
    let length = step * sigma_at(place.radius, ray.n.z);
    return behind(before, medium, twice, length);
}

/// All blobs at a place: how many electrons, and that times their temperature.
fn blobs_at(place: Place) -> vec2<f32> {
    var sum = vec2<f32>(0.0);
    for (var index = 0u; index < min(s.size.w, 4u); index++) {
        // Radius, phase now, size and shear, and then density and heat.
        let blob = s.blobs[2u * index];
        let more = s.blobs[2u * index + 1u];
        if abs(place.radius - blob.x) > 5.0 * blob.z {
            continue;
        }
        let own = turning(blob.x);
        let there = turning(max(place.radius, more.z));
        let old = turned(place.direction, -(own + blob.w * (there - own)) * (place.time - s.view.x)
            - blob.w * (there - own) * more.w) * place.radius;
        let apart = old - vec3<f32>(cos(blob.y), sin(blob.y), 0.0) * blob.x;
        let density = more.x * exp(-0.5 * dot(apart, apart) / (blob.z * blob.z));
        sum += vec2<f32>(density, density * more.y);
    }
    return sum;
}

/// If the last ray went into the hole and not past it.
var<private> inside: bool;

fn gather(begin: Start) -> vec4<f32> {
    inside = false;
    var ray = begin.ray;
    var light: Gathered;
    light.left = mat4x4<f32>(
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    );
    let edge = s.hole.w;
    let deepest = 0.999 / s.hole.y;
    if ray.v < edge {
        if ray.v_rate <= 0.0 {
            return light.sum;
        }
        ray = advance(ray, (edge - ray.v) / ray.v_rate).end;
    }
    for (var count = 0u; count < s.size.z; count++) {
        var part = stride_at(ray);
        if BLOBS {
            part = min(part, blob_stride(ray));
        }
        var step = min(
            s.steps.x / bend(ray),
            s.steps.y * part / (abs(ray.v_rate) / ray.v + length(ray.n_rate)),
        );
        if ray.outwards {
            // Clocks run ever slower towards the horizon.
            step = min(step, max(0.5 * (1.0 / s.hole.y - ray.v), 0.002) / abs(ray.v_rate));
        }
        let way = advance(ray, step);
        ray = way.end;
        if ray.v < edge && ray.v_rate < 0.0 {
            break;
        }
        if ray.outwards && ray.v > deepest || is_dark(ray) {
            inside = true;
            break;
        }
        light = meet(light, way.middle, begin.north, step);
        if light.left[0].x < s.steps.z {
            break;
        }
    }
    return light.sum;
}

/// Steps that don't miss a blob.
fn blob_stride(ray: Ray) -> f32 {
    var part = 1.0;
    for (var index = 0u; index < min(s.size.w, 4u); index++) {
        let blob = s.blobs[2u * index];
        if abs(1.0 / ray.v - blob.x) < 5.0 * blob.z {
            part = min(part, 0.4 * blob.z * ray.v);
        }
    }
    return part;
}

/// The ray through a point of the picture, in pixels from its upper left corner.
fn light_through(point: vec2<f32>) -> vec4<f32> {
    return gather(start((point - s.view.zw) * vec2<f32>(1.0, -1.0)));
}

@compute @workgroup_size(8, 8)
fn radio(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= s.size.xy) {
        return;
    }
    var light = light_through(vec2<f32>(id.xy) + 0.5);
    if FINE && inside {
        // For `fell`. There is no light below zero, so this can be told apart.
        light.x = -max(light.x, 1e-30);
    }
    light_out[id.y * s.size.x + id.x] = light;
}

fn plain(light: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(abs(light.x), light.yzw);
}

fn fell(light: vec4<f32>) -> bool {
    return light.x < 0.0;
}

/// If a pixel is far from the middle between those on both sides of it: see refine.wgsl.
fn differs(own: vec4<f32>, one: vec4<f32>, other: vec4<f32>) -> bool {
    let light = abs(vec3<f32>(own.x, one.x, other.x));
    return abs(2.0 * light.x - light.y - light.z) > 0.12 * (light.x + light.y + light.z);
}

fn first(index: u32) -> vec4<f32> {
    return light_out[index];
}
