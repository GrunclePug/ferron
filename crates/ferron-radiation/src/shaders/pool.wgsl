// Follows light from a camera back to where it started in the water around the rods of a reactor.
//
// Each ray goes from one thing that it meets to the next. On the way it collects light that starts in the
// water, as much as is left of it after the whole way to the camera. The tables with the colours know
// what water does to each wavelength.

struct Settings {
    right: vec3<f32>,
    seed: u32,
    up: vec3<f32>,
    first: u32,             // rays through a pixel before these
    ahead: vec3<f32>,
    rays: u32,
    eye: vec3<f32>,
    bounces: u32,
    size: vec2<u32>,
    colour_step: f32,
    rods: u32,
    pool: vec4<f32>,        // radius, floor, surface, refractive index
    rod: vec4<f32>,         // radius, half length
    plate: vec4<f32>,       // radius, distance from the middle, half thickness
    fine: vec2<f32>,        // half width and half height of the grid between the rods
    fine_cells: vec2<u32>,
    coarse: vec2<f32>,      // width of a ring, and half the height of all layers
    coarse_cells: vec2<u32>,
    albedo: vec4<f32>,      // of rods, plates, walls and floor
}

@group(0) @binding(0) var<uniform> settings: Settings;
@group(0) @binding(1) var<uniform> rods: array<vec4<f32>, 128>;
@group(0) @binding(2) var<uniform> colours: array<vec4<f32>, 256>;
// Photons from a cubic metre: cells between the rods, and then rings and layers around them.
@group(0) @binding(3) var<storage, read> glow: array<f32>;
@group(0) @binding(4) var<storage, read_write> sums: array<vec4<f32>>;
@group(0) @binding(5) var picture: texture_storage_2d<rgba16float, write>;

const PI = 3.14159265358979;
const FAR = 1e9;

var<private> key: vec2<u32>;
var<private> counter: vec2<u32>;

fn dice() -> vec2<f32> {
    counter.y++;
    return fraction(random_at(key, counter));
}

struct Hit {
    far: f32,
    normal: vec3<f32>,
    albedo: f32,
    water: bool,            // the surface of the water
}

// ---- What there is ----

// The nearest place outside of an upright cylinder.
fn meet_tube(start: vec3<f32>, along: vec3<f32>, middle: vec3<f32>, radius: f32, half: f32,
             albedo: f32, hit: ptr<function, Hit>) {
    let from_middle = start - middle;
    let a = dot(along.xy, along.xy);
    let b = dot(from_middle.xy, along.xy);
    let c = dot(from_middle.xy, from_middle.xy) - radius * radius;
    let d = b * b - a * c;
    if d <= 0.0 && c > 0.0 {
        return;
    }
    if a > 1e-12 && c > 0.0 {
        let t = (-b - sqrt(d)) / a;
        if t > 1e-5 && t < (*hit).far && abs(from_middle.z + t * along.z) <= half {
            (*hit).far = t;
            (*hit).normal = vec3((from_middle.xy + t * along.xy) / radius, 0.0);
            (*hit).albedo = albedo;
            (*hit).water = false;
        }
    }
    let side = -sign(along.z);
    let t = (side * half - from_middle.z) / along.z;
    if t > 1e-5 && t < (*hit).far {
        let at = from_middle.xy + t * along.xy;
        if dot(at, at) <= radius * radius {
            (*hit).far = t;
            (*hit).normal = vec3(0.0, 0.0, side);
            (*hit).albedo = albedo;
            (*hit).water = false;
        }
    }
}

fn meet(start: vec3<f32>, along: vec3<f32>) -> Hit {
    let radius = settings.pool.x;
    var hit = Hit(FAR, vec3(0.0, 0.0, 1.0), 0.0, false);
    // The wall, from inside.
    let a = max(dot(along.xy, along.xy), 1e-12);
    let b = dot(start.xy, along.xy);
    let c = dot(start.xy, start.xy) - radius * radius;
    let t = (-b + sqrt(max(b * b - a * c, 0.0))) / a;
    hit.far = max(t, 0.0);
    hit.normal = vec3(-(start.xy + t * along.xy) / radius, 0.0);
    hit.albedo = settings.albedo.z;
    // The floor, or the surface.
    let level = select(settings.pool.y, settings.pool.z, along.z > 0.0);
    let up = (level - start.z) / along.z;
    if abs(along.z) > 1e-9 && up < hit.far {
        hit.far = max(up, 0.0);
        hit.normal = vec3(0.0, 0.0, -sign(along.z));
        hit.albedo = settings.albedo.w;
        hit.water = along.z > 0.0;
    }
    // A cylinder around all rods saves most of the work.
    let wide = settings.plate.x + 0.02;
    let closest = -b / a;
    let past = start.xy + closest * along.xy;
    let near = select(dot(past, past), dot(start.xy, start.xy), closest < 0.0);
    if near < wide * wide {
        let half = settings.rod.y;
        for (var i = 0u; i < settings.rods; i++) {
            let at = rods[i].xy;
            // Rods whose circle the ray doesn't touch.
            let away = at - start.xy;
            let cross = away.x * along.y - away.y * along.x;
            if cross * cross > settings.rod.x * settings.rod.x * a {
                continue;
            }
            meet_tube(start, along, vec3(at, 0.0), settings.rod.x, half, settings.albedo.x, &hit);
            // A knob on top to lift it by, and on three of them a rod that goes up to the motors.
            let long = (i == 8u || i == 12u || i == 16u);
            let height = select(0.025, 0.5 * (settings.pool.z - half), long);
            meet_tube(start, along, vec3(at, half + height), select(0.007, 0.011, long), height,
                settings.albedo.x, &hit);
        }
        for (var i = 0u; i < 2u; i++) {
            let side = 2.0 * f32(i) - 1.0;
            meet_tube(start, along, vec3(0.0, 0.0, side * settings.plate.y), settings.plate.x,
                settings.plate.z, settings.albedo.y, &hit);
        }
    }
    return hit;
}

// ---- Light in the water ----

// A random place nearby gives on average what a smooth curve through the cells would.
fn glow_at(at: vec3<f32>) -> f32 {
    let some = vec3(dice(), dice().x) - 0.5;
    let half = vec3(settings.fine.xx, settings.fine.y);
    // Around the rods it looks the same from all sides, and rings know better how bright it is.
    if dot(at.xy, at.xy) < settings.plate.x * settings.plate.x && abs(at.z) < settings.rod.y {
        let cells = vec3(settings.fine_cells.xx, settings.fine_cells.y);
        let place = (at + half) / (2.0 * half) * vec3<f32>(cells) + some;
        let cell = clamp(vec3<i32>(floor(place)), vec3(0), vec3<i32>(cells) - 1);
        return glow[u32(cell.x) + cells.x * (u32(cell.y) + cells.x * u32(cell.z))];
    }
    let cells = settings.coarse_cells;
    let place = vec2(length(at.xy) / settings.coarse.x,
        (at.z + settings.coarse.y) / (2.0 * settings.coarse.y) * f32(cells.y)) + some.xy;
    if place.y < 0.0 || place.y >= f32(cells.y) {
        return 0.0;
    }
    let ring = min(u32(max(place.x, 0.0)), cells.x - 1u);
    return glow[settings.fine_cells.x * settings.fine_cells.x * settings.fine_cells.y
        + ring + cells.x * u32(place.y)];
}

fn colour_after(far: f32) -> vec3<f32> {
    let at = min(far / settings.colour_step, 254.99);
    let low = u32(at);
    return mix(colours[low].rgb, colours[low + 1u].rgb, at - f32(low));
}

// The light that starts on a way of a length `far`, after `before` metres that are still to go.
fn collect(start: vec3<f32>, along: vec3<f32>, far: f32, before: f32) -> vec3<f32> {
    var sum = vec3(0.0);
    // Where light starts at all.
    let reach = settings.coarse.y;
    var begin = 0.0;
    var end = far;
    if abs(along.z) > 1e-9 {
        let a = (-reach - start.z) / along.z;
        let b = (reach - start.z) / along.z;
        begin = max(begin, min(a, b));
        end = min(end, max(a, b));
    } else if abs(start.z) > reach {
        return sum;
    }
    if end <= begin {
        return sum;
    }
    // Most of it starts near the core: steps are as long as it is far from there.
    const STEPS = 20;
    let closest = clamp(-dot(start, along), begin, end);
    let wide = 0.15;
    let low = atan((begin - closest) / wide);
    let high = atan((end - closest) / wide);
    let shift = dice().x;
    for (var i = 0; i < STEPS; i++) {
        let angle = mix(low, high, (f32(i) + shift) / f32(STEPS));
        let slope = tan(angle);
        let t = closest + wide * slope;
        let step = wide * (1.0 + slope * slope) * (high - low) / f32(STEPS);
        sum += glow_at(start + t * along) * step * colour_after(before + t);
    }
    return sum / (4.0 * PI);
}

// What a flat surface throws back, for light that comes from a side with the index `from_index`.
fn fresnel(cos_in: f32, from_index: f32, to_index: f32) -> f32 {
    let sin_out = from_index / to_index * sqrt(max(1.0 - cos_in * cos_in, 0.0));
    if sin_out >= 1.0 {
        return 1.0;
    }
    let cos_out = sqrt(1.0 - sin_out * sin_out);
    let s = (from_index * cos_in - to_index * cos_out) / (from_index * cos_in + to_index * cos_out);
    let p = (from_index * cos_out - to_index * cos_in) / (from_index * cos_out + to_index * cos_in);
    return 0.5 * (s * s + p * p);
}

fn light_from(eye: vec3<f32>, looking: vec3<f32>) -> vec3<f32> {
    var at = eye;
    var along = looking;
    var share = 1.0;
    let radius = settings.pool.x;
    // From outside, the near wall is cut away.
    let outside = dot(at.xy, at.xy) > radius * radius || at.z > settings.pool.z || at.z < settings.pool.y;
    if outside {
        let a = max(dot(along.xy, along.xy), 1e-12);
        let b = dot(at.xy, along.xy);
        let c = dot(at.xy, at.xy) - radius * radius;
        let d = b * b - a * c;
        if d <= 0.0 {
            return vec3(0.0);
        }
        var enter = max((-b - sqrt(d)) / a, 0.0);
        let leave = (-b + sqrt(d)) / a;
        let low = (settings.pool.y - at.z) / along.z;
        let high = (settings.pool.z - at.z) / along.z;
        let level = max(enter, min(low, high));
        if level >= min(leave, max(low, high)) {
            return vec3(0.0);
        }
        let through = level > enter && along.z < 0.0;
        at += along * (level + 1e-4);
        if through {
            let index = settings.pool.w;
            share = 1.0 - fresnel(-along.z, 1.0, index);
            along = refract(along, vec3(0.0, 0.0, 1.0), 1.0 / index);
        }
    }
    var sum = vec3(0.0);
    var before = 0.0;
    for (var i = 0u; i < settings.bounces + 1u; i++) {
        let hit = meet(at, along);
        sum += share * collect(at, along, hit.far, before);
        before += hit.far;
        at += along * hit.far;
        if hit.water {
            // What gets out is gone.
            share *= fresnel(along.z, settings.pool.w, 1.0);
            along.z = -along.z;
            at.z -= 1e-4;
        } else {
            share *= hit.albedo;
            let some = dice();
            let angle = 2.0 * PI * some.x;
            let out = sqrt(some.y);
            let other = select(vec3(0.0, 0.0, 1.0), vec3(1.0, 0.0, 0.0), abs(hit.normal.z) > 0.9);
            let x = normalize(cross(other, hit.normal));
            let y = cross(hit.normal, x);
            along = normalize(out * cos(angle) * x + out * sin(angle) * y
                + sqrt(1.0 - some.y) * hit.normal);
            at += hit.normal * 1e-4;
        }
        if share < 0.002 {
            break;
        }
    }
    return sum;
}

@compute @workgroup_size(8, 8)
fn look(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= settings.size) {
        return;
    }
    let pixel = id.x + settings.size.x * id.y;
    var sum = vec4(0.0);
    if settings.first > 0u {
        sum = sums[pixel];
    }
    key = vec2(settings.seed, pixel);
    for (var ray = settings.first; ray < settings.first + settings.rays; ray++) {
        counter = vec2(ray, 0u);
        let at = (vec2<f32>(id.xy) + dice()) / vec2<f32>(settings.size) * 2.0 - 1.0;
        let along = normalize(settings.ahead + at.x * settings.right - at.y * settings.up);
        sum += vec4(light_from(settings.eye, along), 1.0);
    }
    sums[pixel] = sum;
    textureStore(picture, id.xy, vec4(sum.rgb / sum.w, 1.0));
}
