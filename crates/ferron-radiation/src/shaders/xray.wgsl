// X-ray pictures: how much matter each ray goes through, and what that leaves of the light.
//
// Before this come `ferron_gpu::RANDOM`, and WIDE and HIGH: the pixels that a workgroup takes.

struct Settings {
    width: u32,
    height: u32,
    views: u32,
    bodies: u32,
    matters: u32,
    bins: u32,          // of energy
    channels: u32,
    seed: u32,
    first: u32,         // number of the first view, for random numbers
    samples: u32,       // rays for each pixel
    spot: f32,          // how wide the source is [m]
    noise: f32,         // 1 with noise, 0 without
    scatter: vec2<u32>, // cells of the map of scattered light
    _pad: vec2<u32>,
}

struct View {
    start: vec3<f32>,
    _a: f32,
    corner: vec3<f32>,  // of the first pixel
    _b: f32,
    right: vec3<f32>,   // to the next pixel
    _c: f32,
    down: vec3<f32>,
    _d: f32,
}

struct Body {
    x: vec4<f32>,       // rows of the matrix from space to the plain shape
    y: vec4<f32>,
    z: vec4<f32>,
    center: vec3<f32>,
    reach: f32,         // nothing of it is further from there
    shape: u32,
    matter: u32,
    _pad: vec2<u32>,
}

@group(0) @binding(0) var<uniform> settings: Settings;
@group(0) @binding(1) var<storage, read> views: array<View>;
@group(0) @binding(2) var<storage, read> bodies: array<Body>;
// What each matter stops in each bin on a metre. Then for each channel and bin the share of the open
// beam's signal, and its square over the number of photons in an open pixel.
@group(0) @binding(3) var<storage, read> tables: array<f32>;
// Scattered light over the open beam: channel, row, column.
@group(0) @binding(4) var<storage, read> scatter: array<f32>;
// The share of the open beam that arrives: view, channel, row, column.
@group(0) @binding(5) var<storage, read_write> picture: array<f32>;

const BALL = 0u;
const BLOCK = 1u;
const MOST_HITS = 64u;
const MOST_MATTERS = 16u;

// A bit for each body that the rays of these 64 pixels may touch.
var<workgroup> close: array<atomic<u32>, 256>;

// Where a line is within a distance of 1 from the middle. The first is larger if it never is.
fn round_part(start: vec3<f32>, along: vec3<f32>) -> vec2<f32> {
    let a = dot(along, along);
    if a < 1e-30 {
        return select(vec2(1.0, -1.0), vec2(-1e30, 1e30), dot(start, start) <= 1.0);
    }
    let middle = -dot(start, along) / a;
    let off = start + middle * along;
    let d = (1.0 - dot(off, off)) / a;
    if d < 0.0 {
        return vec2(1.0, -1.0);
    }
    let half = sqrt(d);
    return vec2(middle - half, middle + half);
}

fn span_of(body: Body, start: vec3<f32>, along: vec3<f32>) -> vec2<f32> {
    let place = vec4(start, 1.0);
    let p = vec3(dot(body.x, place), dot(body.y, place), dot(body.z, place));
    let d = vec3(dot(body.x.xyz, along), dot(body.y.xyz, along), dot(body.z.xyz, along));
    if body.shape == BALL {
        return round_part(p, d);
    }
    let slope = 1.0 / select(d, vec3(1e-30), abs(d) < vec3(1e-30));
    let a = (-1.0 - p) * slope;
    let b = (1.0 - p) * slope;
    let low = min(a, b);
    let high = max(a, b);
    var span = vec2(max(low.x, low.y), min(high.x, high.y));
    if body.shape != BLOCK {
        span = round_part(vec3(p.xy, 0.0), vec3(d.xy, 0.0));
    }
    return vec2(max(span.x, low.z), min(span.y, high.z));
}

// Add up how much of each matter is between two points. Where bodies overlap, the later one counts.
fn through(start: vec3<f32>, end: vec3<f32>, sums: ptr<function, array<f32, MOST_MATTERS>>) {
    let along = end - start;
    var spans: array<vec2<f32>, MOST_HITS>;
    var matters: array<u32, MOST_HITS>;
    var hits = 0u;
    for (var word = 0u; word < (settings.bodies + 31u) / 32u; word++) {
        // The first bit is the first body, so later ones still count.
        var bits = atomicLoad(&close[word]);
        for (var bit = 0u; bit < 32u && bits != 0u && hits < MOST_HITS; bit++) {
            let i = 32u * word + firstTrailingBit(bits);
            bits &= bits - 1u;
            let span = clamp(span_of(bodies[i], start, along), vec2(0.0), vec2(1.0));
            if span.y > span.x {
                spans[hits] = span;
                matters[hits] = bodies[i].matter;
                hits++;
            } else if i == 0u {
                return;
            }
        }
    }
    let far = length(along);
    let end_of_all = spans[0].y;
    var at = spans[0].x;
    for (var i = 0u; i < 4u * MOST_HITS && at < end_of_all; i++) {
        var top = 0u;
        for (var hit = hits - 1u; hit > 0u; hit--) {
            if spans[hit].x <= at && at < spans[hit].y {
                top = hit;
                break;
            }
        }
        var next = min(spans[top].y, end_of_all);
        for (var hit = top + 1u; hit < hits; hit++) {
            if spans[hit].x > at {
                next = min(next, spans[hit].x);
            }
        }
        (*sums)[matters[top]] += (next - at) * far;
        at = next;
    }
}

fn scatter_at(channel: u32, place: vec2<f32>) -> f32 {
    let cells = settings.scatter;
    let at = clamp(place * vec2<f32>(cells) - 0.5, vec2(0.0), vec2<f32>(cells - 1u));
    let low = vec2<u32>(at);
    let high = min(low + 1u, cells - 1u);
    let t = at - vec2<f32>(low);
    let begin = channel * cells.x * cells.y;
    let above = mix(scatter[begin + low.y * cells.x + low.x], scatter[begin + low.y * cells.x + high.x], t.x);
    let below = mix(scatter[begin + high.y * cells.x + low.x], scatter[begin + high.y * cells.x + high.x], t.x);
    return mix(above, below, t.y);
}

// Whether a body may be in the way from the source to the pixels of a workgroup.
fn may_touch(body: Body, view: View, tile: vec2<u32>) -> bool {
    let size = vec2<f32>(vec2(WIDE, HIGH));
    let middle = vec2<f32>(tile) * size + 0.5 * (size - 1.0);
    let axis = view.corner + middle.x * view.right + middle.y * view.down - view.start;
    // Half a pixel more on each side, because rays can go anywhere in one.
    let wide = 0.5 * (size.x * length(view.right) + size.y * length(view.down));
    let long = length(axis);
    let there = body.center - view.start;
    let along = dot(there, axis) / long;
    let off = length(there - along * axis / long);
    // The rays are as wide as the source at first and as the pixels at the end.
    let part = clamp((along + body.reach) / long, 0.0, 1.0);
    return off <= 1.0001 * (body.reach + 0.5 * settings.spot + wide * part) + 1e-6
        && along >= -body.reach - settings.spot && along <= long + body.reach + wide;
}

@compute @workgroup_size(WIDE, HIGH)
fn expose(@builtin(global_invocation_id) id: vec3<u32>, @builtin(workgroup_id) tile: vec3<u32>,
    @builtin(local_invocation_index) own: u32) {
    let view = views[id.z];
    for (var i = own; i < min(settings.bodies, 1u << 24u); i += 64u) {
        if i == 0u || may_touch(bodies[i], view, tile.xy) {
            atomicOr(&close[i / 32u], 1u << (i % 32u));
        }
    }
    workgroupBarrier();
    if id.x >= settings.width || id.y >= settings.height || id.z >= settings.views {
        return;
    }
    let pixel = id.x + id.y * settings.width;
    var arrived: array<f32, 4>;
    var spread: array<f32, 4>;
    let across = normalize(view.right);
    let upright = normalize(cross(across, view.corner - view.start));
    for (var i = 0u; i < settings.samples; i++) {
        var place = vec2<f32>(id.xy);
        var start = view.start;
        if settings.samples > 1u {
            let dice = random_at(vec2(pixel, settings.seed), vec2(4u * i + 1u, settings.first + id.z));
            let more = random_at(vec2(pixel, settings.seed), vec2(4u * i + 2u, settings.first + id.z));
            place += fraction(dice) - 0.5;
            // A round source.
            let d = fraction(more);
            let r = 0.5 * settings.spot * sqrt(d.x);
            start += r * (cos(6.283185307 * d.y) * across + sin(6.283185307 * d.y) * upright);
        }
        var sums: array<f32, MOST_MATTERS>;
        through(start, view.corner + place.x * view.right + place.y * view.down, &sums);
        for (var bin = 0u; bin < settings.bins; bin++) {
            var stopped = 0.0;
            for (var matter = 0u; matter < settings.matters; matter++) {
                stopped += sums[matter] * tables[matter * settings.bins + bin];
            }
            let left = exp(-stopped);
            let begin = settings.matters * settings.bins + 2u * bin;
            for (var channel = 0u; channel < settings.channels; channel++) {
                let row = begin + 2u * channel * settings.bins;
                arrived[channel] += left * tables[row];
                spread[channel] += left * tables[row + 1u];
            }
        }
    }
    let whole = 1.0 / f32(settings.samples);
    let place = (vec2<f32>(id.xy) + 0.5) / vec2(f32(settings.width), f32(settings.height));
    // A pixel far from the middle gets less of the open beam.
    let end = view.corner + f32(id.x) * view.right + f32(id.y) * view.down;
    let away = end - view.start;
    let far = dot(away, away);
    let middle = view.corner + 0.5 * f32(settings.width - 1u) * view.right
        + 0.5 * f32(settings.height - 1u) * view.down - view.start;
    let slant = dot(middle, away) / (length(middle) * sqrt(far));
    let share = slant * dot(middle, middle) / far;
    for (var channel = 0u; channel < settings.channels; channel++) {
        var signal = arrived[channel] * whole;
        var noise = spread[channel] * whole / share;
        let turned = scatter_at(channel, place);
        noise *= 1.0 + turned / max(signal, 1e-20);
        signal += turned;
        if settings.noise > 0.0 {
            let d = fraction(random_at(vec2(pixel, settings.seed), vec2(4u * channel, settings.first + id.z)));
            signal += sqrt(max(noise, 0.0)) * sqrt(-2.0 * log(1.0 - d.x)) * cos(6.283185307 * d.y);
        }
        picture[((id.z * settings.channels + channel) * settings.height + id.y) * settings.width + id.x] = signal;
    }
}
