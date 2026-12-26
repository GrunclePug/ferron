// Paths of light around a spinning black hole, as in rays.rs, where everything is explained.

struct Place {
    time: f32,
    radius: f32,
    direction: vec3<f32>,
    // sin θ
    wide: f32,
};

struct Ray {
    // The same all the way: E, L, C and K.
    energy: f32,
    spin: f32,
    total: f32,
    k: f32,
    // One over the radius, the direction, and how fast both change on the way back.
    v: f32,
    v_rate: f32,
    n: vec3<f32>,
    n_rate: vec3<f32>,
    outwards: bool,
    time: f32,
    around: f32,
};

fn compass_east(n: vec3<f32>) -> vec3<f32> {
    let wide = length(n.xy);
    return select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(-n.y, n.x, 0.0) / wide, wide > 1e-6);
}

fn sigma_at(radius: f32, z: f32) -> f32 {
    return radius * radius + s.hole.x * s.hole.x * z * z;
}

fn delta_at(radius: f32) -> f32 {
    return (radius - s.hole.y) * (radius - s.hole.z);
}

/// A vector with its index up, as one with its index down.
fn lowered(place: Place, f: vec4<f32>) -> vec4<f32> {
    let sigma = sigma_at(place.radius, place.direction.z);
    let pull = 2.0 * place.radius / sigma;
    let turn = s.hole.x * place.wide;
    // g = the flat part of these coordinates, and the pull along the light that falls in.
    let along = pull * (f.x + f.y - turn * f.w);
    return vec4<f32>(
        along - f.x,
        along + f.y - turn * f.w,
        sigma * f.z,
        sigma * f.w + turn * (turn * f.w - f.y) - turn * along,
    );
}

/// `∫ 2r/Δ dr` and `∫ a/Δ dr`.
fn twist(radius: f32) -> vec2<f32> {
    let gap = s.hole.y - s.hole.z;
    let outer = log(max(abs(radius - s.hole.y), 1e-30));
    let inner = log(max(abs(radius - s.hole.z), 1e-30));
    return vec2<f32>(
        2.0 * (s.hole.y * outer - s.hole.z * inner),
        s.hole.x * (outer - inner),
    ) / gap;
}

fn lead_at(ray: Ray, v: f32) -> f32 {
    let a = s.hole.x;
    return ray.energy + a * (a * ray.energy - ray.spin) * v * v;
}

fn v_pull(ray: Ray, v: f32) -> f32 {
    let a = s.hole.x;
    let swing = a * ray.energy;
    let carter = ray.total - ray.spin * ray.spin;
    return v * (swing * swing - ray.total + v * (3.0 * ray.k - v * 2.0 * a * a * carter));
}

fn n_pull(ray: Ray, n: vec3<f32>) -> vec3<f32> {
    let swing = s.hole.x * ray.energy;
    let pull = swing * swing * n.z;
    return vec3<f32>(0.0, 0.0, pull) - n * (ray.total + 2.0 * pull * n.z);
}

/// How fast `time` and `around` change on the way back.
fn sums(ray: Ray, v: f32, v_rate: f32, z: f32) -> vec2<f32> {
    let a = s.hole.x;
    let share = ray.k / (lead_at(ray, v) + select(-v_rate, v_rate, ray.outwards));
    return -vec2<f32>(
        (1.0 + a * a * v * v) * share + a * (ray.spin - a * ray.energy * (1.0 - z * z)),
        a * (share * v * v - ray.energy),
    );
}

/// The ray after a step, and the one in the middle of it.
struct Way {
    end: Ray,
    middle: Ray,
};

fn advance(ray: Ray, step: f32) -> Way {
    let half = 0.5 * step;
    let v1 = v_pull(ray, ray.v);
    let n1 = n_pull(ray, ray.n);
    var middle = ray;
    middle.v = ray.v + half * (ray.v_rate + 0.5 * half * v1);
    middle.n = ray.n + (ray.n_rate + n1 * (0.5 * half)) * half;
    let v2 = v_pull(ray, middle.v);
    let n2 = n_pull(ray, middle.n);
    let v3 = v_pull(ray, ray.v + step * (ray.v_rate + half * v2));
    let n3 = n_pull(ray, ray.n + (ray.n_rate + n2 * half) * step);
    middle.v_rate = ray.v_rate + 0.5 * half * (v1 + v2);
    middle.n_rate = ray.n_rate + (n1 + n2) * (0.5 * half);
    let sixth = step / 6.0;
    var end = ray;
    end.v = ray.v + step * (ray.v_rate + sixth * (v1 + 2.0 * v2));
    end.n = ray.n + (ray.n_rate + (n1 + n2 * 2.0) * sixth) * step;
    end.v_rate = ray.v_rate + sixth * (v1 + 4.0 * v2 + v3);
    end.n_rate = ray.n_rate + (n1 + n2 * 4.0 + n3) * sixth;
    if TURNS {
        let first = sums(ray, ray.v, ray.v_rate, ray.n.z);
        let second = sums(ray, middle.v, middle.v_rate, middle.n.z);
        let third = sums(ray, end.v, end.v_rate, end.n.z);
        let all = sixth * (first + 4.0 * second + third);
        let part = step / 24.0 * (5.0 * first + 8.0 * second - third);
        end.time += all.x;
        end.around += all.y;
        middle.time += part.x;
        middle.around += part.y;
        // Count in the coordinates that go along with the light.
        let outwards = end.v_rate > 0.0;
        if outwards != ray.outwards && end.v > 0.0 && end.v * s.hole.y < 1.0 {
            let more = twist(1.0 / end.v);
            let change = 2.0 * vec2<f32>(1.0 / end.v + more.x, more.y);
            end.time += select(change.x, -change.x, outwards);
            end.around += select(change.y, -change.y, outwards);
            end.outwards = outwards;
        }
    } else {
        end.outwards = end.v_rate > 0.0;
    }
    return Way(end, middle);
}

fn turned(n: vec3<f32>, angle: f32) -> vec3<f32> {
    let c = cos(angle);
    let d = sin(angle);
    return vec3<f32>(c * n.x - d * n.y, d * n.x + c * n.y, n.z);
}

fn place_of(ray: Ray) -> Place {
    let radius = 1.0 / ray.v;
    var direction = ray.n;
    var time = 0.0;
    if TURNS {
        time = ray.time - radius;
        var turn = ray.around;
        if ray.outwards {
            let more = twist(radius);
            time += 2.0 * (radius + more.x);
            turn += 2.0 * more.y;
        }
        direction = turned(ray.n, turn);
    }
    return Place(time, radius, direction, length(ray.n.xy));
}

/// `(E(r²+a²) - aL + r') / Δ`.
fn inflow(ray: Ray) -> f32 {
    let lead = lead_at(ray, ray.v);
    if ray.v_rate > 0.0 {
        return (lead + ray.v_rate) / ((1.0 - s.hole.y * ray.v) * (1.0 - s.hole.z * ray.v));
    }
    return ray.k * ray.v * ray.v / (lead - ray.v_rate);
}

/// The momentum with its index down, the way the light goes: time, radius, south, east.
fn momentum_of(ray: Ray, flow: f32) -> vec4<f32> {
    let east = compass_east(ray.n);
    return vec4<f32>(
        -ray.energy,
        flow - ray.energy,
        -dot(ray.n_rate, cross(east, ray.n)),
        -dot(ray.n_rate, east),
    );
}

fn is_dark(ray: Ray) -> bool {
    let v = 1.0 / s.hole.y;
    if ray.v < v {
        return lead_at(ray, ray.v) <= 0.0;
    }
    return ray.v_rate > 0.0 || lead_at(ray, v) <= 0.0;
}

/// About how fast the path turns, for steps that are short enough.
fn bend(ray: Ray) -> f32 {
    let swing = s.hole.x * ray.energy;
    return sqrt(abs(ray.total) + swing * swing + 6.0 * abs(ray.k * ray.v) + ray.energy * ray.energy);
}

/// The step that ends at `v = 0`.
fn last_step(ray: Ray) -> f32 {
    var step = -ray.v / ray.v_rate;
    for (var round = 0; round < 2; round++) {
        let end = advance(ray, step).end;
        step -= end.v / end.v_rate;
    }
    return step;
}

fn times(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

/// The constant of Walker and Penrose for a direction of polarisation with its index up.
fn carried(ray: Ray, flow: f32, f: vec4<f32>) -> vec2<f32> {
    let a = s.hole.x;
    let r = 1.0 / ray.v;
    let wide = max(length(ray.n.xy), 1e-6);
    let sigma = sigma_at(r, ray.n.z);
    let turn = a * wide;
    let south = cross(compass_east(ray.n), ray.n);
    let k_radius = ray.v_rate * r * r / sigma;
    let k_south = -dot(ray.n_rate, south) / sigma;
    let k_time = (lead_at(ray, ray.v) * r * r + (2.0 * r - turn * turn) * flow) / sigma;
    let k_east = ray.spin / wide - turn * ray.energy;
    let along = k_time * f.y - k_radius * (f.x - turn * f.w);
    let across = k_east * f.z - k_south * ((r * r + a * a) * f.w - turn * (f.x + f.y));
    return times(vec2<f32>(r, -a * ray.n.z), vec2<f32>(along, -across));
}

/// The ray that arrives at a point of the picture, in pixels from its middle to the right and up.
/// The constant for the way up on the picture comes with it.
struct Start {
    ray: Ray,
    north: vec2<f32>,
};

fn start(at: vec2<f32>) -> Start {
    let a = s.hole.x;
    let n = s.eye.xyz;
    let east = compass_east(n);
    let south = cross(east, n);
    let wide = length(n.xy);
    var ray: Ray;
    ray.n = n;
    ray.v = s.eye.w;
    if ray.v == 0.0 {
        let offset = (s.right.xyz * at.x + s.up.xyz * at.y) * s.view.y;
        ray.energy = 1.0;
        ray.spin = -dot(offset, east) * wide;
        ray.total = dot(offset, offset) - a * a * n.z * n.z;
        ray.k = ray.total - 2.0 * a * ray.spin + a * a;
        ray.v_rate = 1.0;
        ray.n_rate = offset;
        ray.outwards = true;
        ray.time = s.view.x;
        ray.around = 0.0;
        // As in Ray::carried_from_afar.
        let up = s.up.xyz;
        let along = a * wide * dot(up, east) + dot(up, offset);
        let across = (ray.spin / max(wide, 1e-6) - a * wide) * dot(up, south)
            + dot(offset, south) * dot(up, east);
        return Start(ray, vec2<f32>(along, -across));
    }
    let to = normalize(vec3<f32>(at * s.view.y, 1.0));
    let k = s.velocity - s.right * to.x - s.up * to.y - s.ahead * to.z;
    let r = 1.0 / ray.v;
    let place = Place(0.0, r, n, wide);
    let rate = south * k.z + east * k.w;
    ray.energy = -k.x;
    ray.spin = k.w * wide;
    ray.total = dot(rate, rate) - a * a * ray.energy * ray.energy * n.z * n.z;
    let swing = a * ray.energy;
    ray.k = ray.total + swing * (swing - 2.0 * ray.spin);
    // Σ k^r
    let outward = 2.0 * r * k.x + delta_at(r) * k.y + a * wide * k.w;
    ray.v_rate = outward * ray.v * ray.v;
    ray.n_rate = -rate;
    ray.outwards = outward > 0.0 && r > s.hole.y;
    ray.time = s.view.x + r;
    ray.around = 0.0;
    if ray.outwards {
        let more = twist(r);
        ray.time -= 2.0 * (r + more.x);
        ray.around -= 2.0 * more.y;
    }
    // The way up with its index up again. The inverse metric, for the velocity as well.
    let up = raised(place, s.up);
    let velocity = raised(place, s.velocity);
    let across = up - velocity * (dot(k, up) / dot(k, velocity));
    return Start(ray, carried(ray, inflow(ray), across));
}

/// A vector with its index down, as one with its index up.
fn raised(place: Place, f: vec4<f32>) -> vec4<f32> {
    let sigma = sigma_at(place.radius, place.direction.z);
    let pull = 2.0 * place.radius / sigma;
    let turn = s.hole.x * place.wide / sigma;
    return vec4<f32>(
        -f.x + pull * (f.y - f.x),
        pull * f.x + delta_at(place.radius) / sigma * f.y + turn * f.w,
        f.z / sigma,
        turn * f.y + f.w / sigma,
    );
}
