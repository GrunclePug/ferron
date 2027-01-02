// What someone sees who has got used to the light.

struct Sight {
    size: vec2<u32>,        // pixels of the light
    canvas: vec2<u32>,      // and of the picture
    seconds: vec2<f32>,     // to get used to more and to less light
    dt: f32,
    white: f32,             // the luminance that looks white, or 0 to get used to what there is
    tint: vec4<f32>,        // X, Y and Z of what looks white, and whether that is given
    day: vec4<f32>,         // the same for the white of a screen
    night: f32,             // whether colours fade in the dark
    fresh: u32,
    frame: u32,
    levels: u32,
    glare: array<vec4<f32>, 2>, // for each level
}

// What the eye is used to.
struct Used {
    white: f32,             // the luminance in cd/m² that looks white
    mean: f32,              // the usual luminance
    old_white: f32,         // `white` for the picture before
    moves: f32,             // whether the eye moves: 0 or 1
    tint: vec4<f32>,
}

@group(0) @binding(0) var<uniform> sight: Sight;
@group(0) @binding(1) var light: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> counts: array<atomic<u32>, COUNTS>;
@group(0) @binding(3) var<storage, read_write> used: Used;
@group(0) @binding(4) var smooth_sampler: sampler;
@group(0) @binding(5) var into: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var wider: texture_2d<f32>;
@group(0) @binding(7) var matte: texture_2d<f32>;   // the colour of matte surfaces, and 1 if they rest, or all white
@group(0) @binding(8) var uncut: texture_2d<f32>;   // the light before a denoiser, or something dark
@group(0) @binding(9) var motion: texture_2d<f32>;  // where each of its pixels was in the picture before, or one pixel
@group(0) @binding(10) var old: texture_2d<f32>;    // the finest level of the glare in the picture before
@group(0) @binding(11) var mirrored: texture_2d<f32>; // as `motion`, of what a pane mirrors, and how much that is
// The part of the finest level that panes mirror, which moves another way than the rest, and that of the picture before.
@group(0) @binding(12) var into_mirrored: texture_storage_2d<rgba16float, write>;
@group(0) @binding(13) var old_mirrored: texture_2d<f32>;
// The part of it that a denoiser has cut off, and for how many seconds that is the mean, and those of the picture before.
@group(0) @binding(14) var into_cut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(15) var old_cut: texture_2d<f32>;

// Bins go from 2^-20 cd/m², which is the darkest night, to 2^32, which is more than the Sun.
const BINS = 128u;
// All of them, the colour of the light, how many pixels say something about that, and how many move although what they show
// rests.
const COUNTS = BINS + 4u;
// So many of those mean that the eye moves. One of four pixels is counted.
const SOME = 4u;
const STILL = 0.05;         // pixels from one picture to the next
const DARKEST = -20.0;
const WIDE = 52.0 / f32(BINS);
// How much brighter than white the light is that a screen shows as its brightest.
const SHOWN = 8.0;
const TO_RGB = mat3x3<f32>(3.2404542, -0.969266, 0.0556434, -1.5371385, 1.8760108, -0.2040259, -0.4985314,
    0.041556, 1.0572252);

// The most that denoisers hold, in cd/m².
const HELD = 65504.0;
// From which part of that on a denoised pixel is one that was cut. That is 20 times what looks white, within these bounds.
// Lamps smaller than a pixel aren't as bright as they are. Nor is a white wall in the Sun, which has half of it.
const NEARLY = vec2(0.05, 0.8);
const LAMPS = 20.0;
// About as many seconds as an eye sums light in the dark (Bloch's law).
const SUMMED = 0.1;
// The same for the wires in bulbs, where nothing moves and a denoiser says that the lamp is still there. A wire is thinner
// than a pixel, so each picture finds it in none of them or in up to three.
const RESTING = 1.0;
// The glare holds numbers of 16 bits, and what is far brighter than white has to fit.
const GLARE = 256.0;

fn is_still(step: vec2<f32>) -> bool {
    return all(abs(step) < vec2(STILL));
}

// X, Y and Z of a pixel, which has them as parts of those of white.
fn seen(v: vec4<f32>) -> vec3<f32> {
    // Neither numbers that aren't any nor endless ones, which comparisons don't let through.
    return select(vec3(0.0), min(v.xyz, vec3(1e10)), v.xyz > vec3(0.0)) * vec3(0.95047, 1.0, 1.08883);
}

// What a group of threads has counted. If all threads added to the same few numbers of the buffer, they would wait for
// each other for most of a millisecond.
var<workgroup> own_counts: array<atomic<u32>, COUNTS>;

@compute @workgroup_size(16, 16)
fn count(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) thread: u32) {
    count_pixel(id.xy * 2u + 1u);
    workgroupBarrier();
    if thread < COUNTS {
        let own = atomicLoad(&own_counts[thread]);
        if own > 0u {
            atomicAdd(&counts[thread], own);
        }
    }
}

fn count_pixel(p: vec2<u32>) {
    if any(p >= sight.size) {
        return;
    }
    let xyz = seen(textureLoad(light, p, 0));
    // The middle of the picture counts four times as much as its edges.
    let away = (vec2<f32>(p) / vec2<f32>(sight.size) - 0.5) * vec2(2.0, 2.0);
    let weight = 32.0 + 96.0 * exp(-3.0 * dot(away, away));
    // The two nearest bins share it.
    let bin = clamp((log2(max(xyz.y, 1e-9)) - DARKEST) / WIDE - 0.5, 0.0, f32(BINS) - 1.001);
    let upper = u32(weight * fract(bin));
    atomicAdd(&own_counts[u32(bin)], u32(weight) - min(upper, u32(weight)));
    atomicAdd(&own_counts[u32(bin) + 1u], upper);
    // The colour of the light is that of what falls on surfaces and not of what they do to it. Lamps, the
    // sky and the dark say little.
    let part = xyz.y / used.white;
    let size = textureDimensions(matte);
    let surface = textureLoad(matte, min(p * size / sight.size, size - 1u), 0);
    let own = surface.xyz;
    let places = textureDimensions(motion);
    if all(places > vec2(1u)) && surface.w > 0.5 && !is_still(textureLoad(motion, min(p * places / sight.size, places - 1u), 0).xy) {
        atomicAdd(&own_counts[BINS + 3u], 1u);
    }
    if min(own.x, min(own.y, own.z)) > 0.03 && (sight.fresh == 1u || (part > 0.01 && part < 2.0)) {
        let to_xyz = mat3x3(0.4124564, 0.2126729, 0.0193339, 0.3575761, 0.7151522, 0.119192, 0.1804375,
            0.072175, 0.9503041);
        let falls = to_xyz * (max(TO_RGB * xyz, vec3(0.0)) / own);
        let colour = min(falls.xz / max(falls.y, 1e-9), vec2(4.0));
        atomicAdd(&own_counts[BINS], u32(colour.x * 64.0 + 0.5));
        atomicAdd(&own_counts[BINS + 1u], u32(colour.y * 64.0 + 0.5));
        atomicAdd(&own_counts[BINS + 2u], 1u);
    }
}

@compute @workgroup_size(1)
fn adapt() {
    var all = 0.0;
    for (var i = 0u; i < BINS; i++) {
        all += f32(atomicLoad(&counts[i]));
    }
    // The mean of the logarithm without the darkest and the brightest tenth.
    var sum = 0.0;
    var weights = 0.0;
    var before = 0.0;
    for (var i = 0u; i < BINS; i++) {
        let here = f32(atomicLoad(&counts[i]));
        let counted = max(min(before + here, 0.9 * all) - max(before, 0.1 * all), 0.0);
        sum += counted * (DARKEST + (f32(i) + 0.5) * WIDE);
        weights += counted;
        before += here;
    }
    let mean = exp2(sum / max(weights, 1e-6));
    // Where everything is as bright as middle grey, white is five to six times as bright. The dark stays a
    // bit darker and the Sun a bit brighter, as they do for our eyes.
    var white = mean * pow(1000.0 / max(mean, 1e-4), 0.09) / 0.18;
    var tint = select(used.tint.xyz, sight.day.xyz, sight.fresh == 1u);
    let some = f32(atomicLoad(&counts[BINS + 2u]));
    used.moves = select(0.0, 1.0, atomicLoad(&counts[BINS + 3u]) >= SOME);
    if some > 0.0 {
        let seen = vec3(f32(atomicLoad(&counts[BINS])), 64.0 * some, f32(atomicLoad(&counts[BINS + 1u])))
            / (64.0 * some);
        // Nobody gets used to a colour all the way, and less so in dim light (the degree of adaptation of
        // CIECAM02 for a dim room).
        tint = mix(sight.day.xyz, seen, 0.9 * (1.0 - exp(-(mean + 42.0) / 92.0) / 3.6));
    }
    for (var i = 0u; i < COUNTS; i++) {
        atomicStore(&counts[i], 0u);
    }
    if sight.white > 0.0 {
        white = sight.white;
    }
    if sight.tint.w > 0.0 {
        tint = sight.tint.xyz;
    }
    used.old_white = used.white;
    if sight.fresh == 1u {
        used.white = white;
        used.mean = mean;
        used.tint = vec4(tint, 0.0);
        return;
    }
    let slow = select(sight.seconds.y, sight.seconds.x, white > used.white);
    let part = 1.0 - exp(-sight.dt / max(slow, 1e-3));
    used.white *= pow(white / used.white, select(part, 1.0, sight.white > 0.0));
    used.mean *= pow(mean / used.mean, part);
    used.tint = mix(used.tint, vec4(tint, 0.0), select(part, 1.0, sight.tint.w > 0.0));
}

// Light that is brighter than what a screen can show, from the picture. All other light spreads in the
// eyes of those who look at the screen. What a denoiser has cut off comes from the light before it.
//
// Only lamps and what mirrors them are that bright. But by day, a ray that found the Sun by chance can bring as much to a
// single pixel, too. The denoiser knows that this is noise, and its picture is dark there. So light comes from before it
// only where its picture is about as bright as it can be. Without that, all of those rays were white dots.
@compute @workgroup_size(8, 8)
fn begin(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(into);
    if any(id.xy >= size) {
        return;
    }
    let last = vec2<i32>(sight.size) - 1;
    let from_here = vec2<i32>(id.xy * sight.size / size);
    let to = max(vec2<i32>((id.xy + 1u) * sight.size / size), from_here + 1);
    var sum = vec3(0.0);
    var brightest = 0.0;
    var count = 0.0;
    for (var y = from_here.y; y < to.y; y++) {
        for (var x = from_here.x; x < to.x; x++) {
            let here = textureLoad(light, min(vec2(x, y), last), 0);
            brightest = max(brightest, max(max(here.x, here.y), here.z));
            let xyz = seen(here) / used.white;
            sum += xyz * max(1.0 - SHOWN / max(xyz.y, 1e-6), 0.0);
            count += 1.0;
        }
    }
    sum /= count;
    let all = textureDimensions(uncut);
    let first = min(id.xy * all / size, all - 1u);
    let end = min(max((id.xy + 1u) * all / size, first + 1u), all);
    var more = vec3(0.0);
    for (var y = first.y; y < end.y; y++) {
        for (var x = first.x; x < end.x; x++) {
            let xyz = seen(textureLoad(uncut, vec2(x, y), 0));
            more += xyz * max(1.0 - HELD / max(max(xyz.x, xyz.y), max(xyz.z, 1.0)), 0.0);
        }
    }
    let area = (end - first).x * (end - first).y;
    let is_lamp = smoothstep(0.75, 1.0, brightest / (HELD * clamp(LAMPS * used.white / HELD, NEARLY.x, NEARLY.y)));
    more *= is_lamp / (f32(area) * used.white);
    let glow = usual((vec2<f32>(id.xy) + 0.5) / vec2<f32>(size), sum / GLARE, more / GLARE, is_lamp > 0.0);
    let most = max(max(glow.all.x, glow.all.y), max(glow.all.z, 1e-9));
    textureStore(into, id.xy, vec4(glow.all.xyz * min(6e4 / most, 1.0), glow.all.w));
    textureStore(into_mirrored, id.xy, vec4(glow.mirrored * min(6e4 / most, 1.0), 0.0));
    textureStore(into_cut, id.xy, vec4(glow.cut.xyz * min(6e4 / most, 1.0), glow.cut.w));
}

// What is up to two pixels away.
struct Around {
    step: vec2<f32>,    // to where the nearest place was in the picture before
    image: vec2<f32>,   // and to where what a pane there mirrors was
    part: f32,          // which part of the light that is
    now: f32,           // its depth
    before: f32,        // the smallest depth in the picture before
    rest: bool,         // whether nothing there moves by itself
}

// A denoiser blurs the edge of a lamp by about a pixel, so that some of its light seems to come from what is behind it.
fn look_around(place: vec2<f32>) -> Around {
    let pixels = vec2<i32>(textureDimensions(motion));
    let ratio = vec2<f32>(textureDimensions(matte)) / vec2<f32>(pixels);
    let middle = vec2<i32>(place * vec2<f32>(pixels));
    let knows_images = all(textureDimensions(mirrored) == textureDimensions(motion));
    var around = Around(vec2(0.0), vec2(0.0), 0.0, 6e4, 6e4, true);
    for (var i = 0; i < 9; i++) {
        let p = clamp(middle + 2 * vec2(i % 3, i / 3) - 2, vec2(0), pixels - 1);
        let moved = textureLoad(motion, p, 0);
        let image = select(vec4(moved.xy, 0.0, 0.0), textureLoad(mirrored, p, 0), knows_images);
        let is_nearer = moved.z < around.now;
        if is_nearer {
            around.step = moved.xy;
            around.now = moved.z;
        }
        // Where no look has found what the pane mirrors this time, its glow goes on as it was.
        if image.z > around.part || (is_nearer && around.part == 0.0) {
            around.image = image.xy;
            around.part = image.z;
        }
        around.before = min(around.before, moved.z + moved.w);
        around.rest &= textureLoad(matte, vec2<i32>((vec2<f32>(p) + 0.5) * ratio), 0).w > 0.5;
    }
    return around;
}

// Where the same thing was in the picture before, if it was so many pixels from here, and 1 if it was there.
fn place_before(place: vec2<f32>, step: vec2<f32>, depth: f32, is_lamp: bool) -> vec3<f32> {
    let from_there = place + step / vec2<f32>(textureDimensions(motion));
    if any(from_there < vec2(0.0)) || any(from_there >= vec2(1.0)) {
        return vec3(0.0);
    }
    // What comes out from behind a lamp doesn't glow like that. A new texture holds nothing but zeros. But a bulb is so small
    // that the looks of some pictures pass beside it, and then the depth is that of what is behind it. So where a denoiser
    // still shows a lamp, or the eye rests, the depth is no reason to forget the glow. It doesn't help that the place itself
    // rests, because what is far away does that while one walks, and a lamp in front of it left its glow behind.
    let was = textureLoad(old, vec2<u32>(from_there * vec2<f32>(textureDimensions(old))), 0).w;
    let is_there = is_lamp || used.moves == 0.0 || abs(was - depth) <= 0.1 * depth;
    return vec3(from_there, select(0.0, 1.0, was != 0.0 && is_there));
}

struct Glow {
    all: vec4<f32>,
    mirrored: vec3<f32>,
    cut: vec4<f32>,
}

// Curved mirrors and glass show a lamp in much less than a pixel, and only few looks meet it: all of its light in one
// picture and nothing in the next ones. The mean of the last ones is as bright, but doesn't flash. The last part of
// `all` is for the next picture: how deep the place is, plus 1, or 0 if something there moves by itself.
//
// The image of a lamp glides over a pane, and its glow would stay behind on the glass as a trail. But a lamp behind the
// pane doesn't move like that. So what panes mirror has a mean of its own.
//
// So has what a denoiser has cut off, `more`. That is most of the light of a bulb, and the mean of a tenth of a second still
// went up and down by a sixth. Where nothing moves, it can be of a longer time, because the denoiser tells when the lamp has
// gone out. Nothing tells that of other light, such as that of a neon sign that flickers, but the denoiser makes that calm.
fn usual(place: vec2<f32>, sum: vec3<f32>, more: vec3<f32>, is_lamp: bool) -> Glow {
    if all(textureDimensions(motion) == vec2(1u)) {
        return Glow(vec4(sum + more, 0.0), vec3(0.0), vec4(0.0));
    }
    let around = look_around(place);
    // Something that moves by itself takes its glow with it.
    if !around.rest {
        return Glow(vec4(sum + more, 0.0), vec3(0.0), vec4(more, 0.0));
    }
    var image = sum * around.part;
    if sight.fresh == 1u {
        return Glow(vec4(sum + more, 1.0 + around.now), image, vec4(more, 0.0));
    }
    var rest = sum - image;
    var cut = vec4(more, 0.0);
    // Without time, this is the same picture once more.
    let is_same = sight.dt <= 0.0;
    let depth = 1.0 + select(around.before, around.now, is_same);
    let lasts = exp(-sight.dt / SUMMED);
    let white = used.old_white / used.white;
    let before = place_before(place, select(around.step, vec2(0.0), is_same), depth, is_lamp);
    let there = place_before(place, select(around.image, vec2(0.0), is_same), depth, is_lamp);
    if before.z == 1.0 {
        let all = textureSampleLevel(old, smooth_sampler, before.xy, 0.0).xyz;
        let other = textureSampleLevel(old_mirrored, smooth_sampler, before.xy, 0.0).xyz
            + textureSampleLevel(old_cut, smooth_sampler, before.xy, 0.0).xyz;
        rest = mix(rest, max(all - other, vec3(0.0)) * white, lasts);
    }
    if there.z == 1.0 {
        image = mix(image, textureSampleLevel(old_mirrored, smooth_sampler, there.xy, 0.0).xyz * white, lasts);
    }
    let lamp = select(before, there, around.part > 0.5);
    if lamp.z == 1.0 {
        let still = used.moves == 0.0 && is_still(around.step) && is_still(around.image);
        let was = textureLoad(old_cut, vec2<u32>(lamp.xy * vec2<f32>(textureDimensions(old_cut))), 0).w;
        cut.w = select(0.25 * was, min(was + sight.dt, RESTING), is_lamp && still);
        let mean = textureSampleLevel(old_cut, smooth_sampler, lamp.xy, 0.0).xyz * white;
        cut = vec4(mix(more, mean, exp(-sight.dt / max(cut.w, SUMMED))), cut.w);
    }
    return Glow(vec4(rest + image + cut.xyz, 1.0 + around.now), image, cut);
}

// Half as many pixels in both directions.
@compute @workgroup_size(8, 8)
fn shrink(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec2<f32>(textureDimensions(into));
    let at = (vec2<f32>(id.xy) + 0.5) / size;
    if any(at >= vec2(1.0)) {
        return;
    }
    let step = 1.0 / vec2<f32>(textureDimensions(wider));
    var sum = vec4(0.0);
    for (var i = 0u; i < 4u; i++) {
        let side = vec2(f32(i & 1u), f32(i >> 1u)) * 2.0 - 1.0;
        sum += textureSampleLevel(wider, smooth_sampler, at + side * step, 0.0);
    }
    textureStore(into, id.xy, 0.25 * sum);
}

// All levels but the finest, on the grid of the second one. They are so smooth that this looks the same as each of
// them on its own in every pixel of the screen, which took half a millisecond.
@compute @workgroup_size(8, 8)
fn join(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(into);
    if any(id.xy >= size) {
        return;
    }
    let place = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(size);
    var sum = vec3(0.0);
    for (var i = 1u; i < sight.levels; i++) {
        sum += sight.glare[i / 4u][i % 4u] * soft(wider, place, i);
    }
    textureStore(into, id.xy, vec4(sum, 0.0));
}

struct Corner {
    @builtin(position) at: vec4<f32>,
    @location(0) place: vec2<f32>,
}

@vertex
fn cover(@builtin(vertex_index) i: u32) -> Corner {
    let p = vec2(f32(i & 1u), f32(i >> 1u)) * 4.0 - 1.0;
    return Corner(vec4(p, 0.0, 1.0), vec2(0.5 + 0.5 * p.x, 0.5 - 0.5 * p.y));
}

@group(1) @binding(0) var<storage, read> is_used: Used;
@group(1) @binding(1) var spread: texture_2d<f32>;
@group(1) @binding(2) var joined: texture_2d<f32>;

fn light_at(place: vec2<f32>) -> vec3<f32> {
    if all(sight.size == sight.canvas) {
        return seen(textureLoad(light, vec2<u32>(place * vec2<f32>(sight.size)), 0));
    }
    let at = place * vec2<f32>(sight.size) - 0.5;
    let low = floor(at);
    let share = at - low;
    let last = vec2<i32>(sight.size) - 1;
    var sum = vec3(0.0);
    for (var i = 0; i < 4; i++) {
        let side = vec2(i & 1, i >> 1u);
        let weight = select(1.0 - share, share, side == vec2(1));
        let p = clamp(vec2<i32>(low) + side, vec2(0), last);
        sum += weight.x * weight.y * seen(textureLoad(light, p, 0));
    }
    return sum;
}

// A smooth look at a level of the glare (a cubic B-spline from four looks).
fn soft(glow: texture_2d<f32>, place: vec2<f32>, level: u32) -> vec3<f32> {
    let size = vec2<f32>(textureDimensions(glow, level));
    let at = place * size - 0.5;
    let low = floor(at);
    let t = at - low;
    let w0 = (1.0 - t) * (1.0 - t) * (1.0 - t) / 6.0;
    let w1 = (4.0 - 6.0 * t * t + 3.0 * t * t * t) / 6.0;
    let w3 = t * t * t / 6.0;
    let w2 = 1.0 - w0 - w1 - w3;
    let a = (low - 0.5 + w1 / (w0 + w1)) / size;
    let b = (low + 1.5 + w3 / (w2 + w3)) / size;
    let g = w0 + w1;
    let l = f32(level);
    return g.y * (g.x * textureSampleLevel(glow, smooth_sampler, vec2(a.x, a.y), l)
        + (1.0 - g.x) * textureSampleLevel(glow, smooth_sampler, vec2(b.x, a.y), l)).xyz
        + (1.0 - g.y) * (g.x * textureSampleLevel(glow, smooth_sampler, vec2(a.x, b.y), l)
        + (1.0 - g.x) * textureSampleLevel(glow, smooth_sampler, vec2(b.x, b.y), l)).xyz;
}

// Light with the colour that the eye is used to becomes the white of a screen (von Kries, with the
// primaries of Bradford).
fn as_white(xyz: vec3<f32>) -> vec3<f32> {
    let cones = mat3x3(0.8951, -0.7502, 0.0389, 0.2664, 1.7135, -0.0685, -0.1614, 0.0367, 1.0296);
    let back = mat3x3(0.9869929, 0.4323053, -0.0085287, -0.1470543, 0.5183603, 0.0400428, 0.1599627,
        0.0492912, 0.9684867);
    return back * ((cones * xyz) * (cones * sight.day.xyz) / (cones * is_used.tint.xyz));
}

// Below about 5 cd/m², the rods of the eye see more and more, and below 0.005 cd/m² nothing else does (CIE
// 191:2010). They see blue as brighter and no colours. A lamp at night is bright enough for its own colour.
fn at_night(xyz: vec3<f32>) -> vec3<f32> {
    let bright = max(max(is_used.mean, xyz.y * is_used.white), 1e-9);
    let cones = saturate(0.3334 * log2(bright) / log2(10.0) + 0.767);
    if sight.night == 0.0 || cones >= 1.0 {
        return xyz;
    }
    let rods = max(xyz.y * (1.33 * (1.0 + (xyz.y + xyz.z) / max(xyz.x, 1e-9)) - 1.68), 0.0);
    // What a white surface gives is as bright for both, and looks a bit blue.
    let blue = vec3(1.0, 1.0, 2.0);
    return mix(rods / 2.575 * blue, xyz, max(cones, 0.0));
}

// The curve of film by Troy Sobotka (AgX), as in `ferron-view`.
fn as_film(rgb: vec3<f32>) -> vec3<f32> {
    let into_film = mat3x3(0.842479062253094, 0.0423282422610123, 0.0423756549057051, 0.0784335999999992,
        0.878468636469772, 0.0784336, 0.0792237451477643, 0.0791661274605434, 0.879142973793104);
    let back = mat3x3(1.19687900512017, -0.0528968517574562, -0.0529716355144438, -0.0980208811401368,
        1.15190312990417, -0.0980434501171241, -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
    var v = into_film * max(rgb, vec3(1e-10));
    let x = saturate((log2(v) + 12.47393) / 16.5);
    let x2 = x * x;
    let x4 = x2 * x2;
    v = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
    v = saturate(back * v);
    let grey = dot(v, vec3(0.2126, 0.7152, 0.0722));
    v = saturate(mix(vec3(grey), pow(v, vec3(1.28)), 1.32));
    return pow(v, vec3(2.2));
}

@fragment
fn show(in: Corner) -> @location(0) vec4<f32> {
    var xyz = light_at(in.place) / is_used.white;
    xyz += sight.glare[0][0] * soft(spread, in.place, 0u) + soft(joined, in.place, 0u);
    xyz = at_night(as_white(xyz));
    var rgb = as_film(TO_RGB * xyz);
    // Half a step of the screen of noise, so that even skies have no stripes.
    let p = in.at.xy + 5.588238 * f32(sight.frame % 64u);
    let noise = fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))) - 0.5;
    rgb = pow(max(pow(rgb, vec3(1.0 / 2.2)) + noise / 255.0, vec3(0.0)), vec3(2.2));
    return vec4(rgb, 1.0);
}
