// Puts everything that is known about a pixel together, and the first two layers of the network. After
// Open Image Denoise 3 by Intel, Apache License 2.0.

@group(0) @binding(0) var<uniform> settings: Settings;
@group(0) @binding(1) var light: texture_2d<f32>;
@group(0) @binding(2) var diffuse: texture_2d<f32>;
@group(0) @binding(3) var specular: texture_2d<f32>;
// Roughness in w.
@group(0) @binding(4) var normal: texture_2d<f32>;
@group(0) @binding(5) var motion: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> surfaces: array<vec4<f32>>;
// The picture before, and what the network remembers in w.
@group(0) @binding(7) var<storage, read> history: array<vec4<u32>>;
// The same, where it is now.
@group(0) @binding(8) var<storage, read_write> moved_history: array<vec4<u32>>;
@group(0) @binding(9) var<uniform> layers: Layers;
@group(0) @binding(10) var<storage, read_write> features: array<u32>;

// In vectors of four numbers. The last two that come in are always zero.
const INPUTS: u32 = 7;
const HIDDEN: u32 = 16;
const OUTPUTS: u32 = 8;

// A column of each matrix belongs to one that comes in, and a row to one that goes out.
struct Layers {
    first: array<mat4x4<f32>, INPUTS * HIDDEN>,
    second: array<mat4x4<f32>, HIDDEN * OUTPUTS>,
    first_bias: array<vec4<f32>, HIDDEN>,
    second_bias: array<vec4<f32>, OUTPUTS>,
}

// Even steps for the eye, over the whole range of light [Aydin et al. 2008].
fn even_steps(light: vec3<f32>) -> vec3<f32> {
    let dark = 1.41283765e+03 * light;
    let middle = 1.64593172 * pow(max(light, vec3(1.57945760e-06)), vec3(4.31384981e-01)) - 2.94139609e-03;
    let bright = 1.92653254e-01 * log(max(light, vec3(3.22087631e-02)) + 6.26026094e-03) + 9.98620152e-01;
    let all = select(select(bright, middle, light <= vec3(3.22087631e-02)), dark, light <= vec3(1.57945760e-06));
    // The same of the brightest light, 65504.
    return all / 3.135119;
}

// The old picture and memory at a place between its pixels.
struct Old {
    light: vec3<f32>,
    memory: vec4<f32>,
}

fn old_at(place: vec2<i32>) -> Old {
    let inside = clamp(place, vec2(0), vec2<i32>(settings.output) - 1);
    let there = history[u32(inside.y) * settings.output.x + u32(inside.x)];
    // Nothing is known beyond the edge.
    let found = select(vec4(0u), there, all(place == inside));
    return Old(bitcast<vec3<f32>>(found.xyz), unpack4x8unorm(found.w));
}

fn old_between(at: vec2<f32>) -> Old {
    let corner = floor(at);
    let first = vec2<i32>(corner);
    let across = catmull_rom(at.x - corner.x);
    let down = catmull_rom(at.y - corner.y);
    var sum = Old(vec3(0.0), vec4(0.0));
    //# for y in 0..4
    //# for x in 0..4
    let tap_$y$x = old_at(first + vec2($x, $y) - 1);
    sum.light += across[$x] * down[$y] * tap_$y$x.light;
    sum.memory += across[$x] * down[$y] * tap_$y$x.memory;
    //# end
    //# end
    // The curve must not go beyond the four closest.
    let low = min(min(tap_11.light, tap_12.light), min(tap_21.light, tap_22.light));
    let high = max(max(tap_11.light, tap_12.light), max(tap_21.light, tap_22.light));
    let least = min(min(tap_11.memory, tap_12.memory), min(tap_21.memory, tap_22.memory));
    let most = max(max(tap_11.memory, tap_12.memory), max(tap_21.memory, tap_22.memory));
    return Old(clamp(sum.light, low, high), clamp(sum.memory, least, most));
}

// Everything that is known about a pixel of the picture that goes out.
fn gather(pixel: vec2<u32>) -> array<vec4<f32>, INPUTS> {
    let at = input_place(pixel);
    let corner = floor(at);
    let from_pixel = clamp(vec2<i32>(corner), vec2(0), vec2<i32>(settings.input) - 1);
    let surface = surfaces[u32(from_pixel.y) * settings.input.x + u32(from_pixel.x)];
    let own_motion = textureLoad(motion, from_pixel, 0).xy * settings.before / settings.step;
    let speed = length(own_motion);
    let normal_here = textureLoad(normal, from_pixel, 0);
    let old = old_between(vec2<f32>(pixel) + surface.xy / settings.step);
    moved_history[pixel.y * settings.output.x + pixel.x] =
        vec4(bitcast<vec3<u32>>(old.light), pack4x8unorm(old.memory));

    let now = even_steps(clean(textureLoad(light, from_pixel, 0).rgb) * settings.exposure);
    let matte = textureLoad(diffuse, from_pixel, 0).rgb;
    let shiny = textureLoad(specular, from_pixel, 0).rgb;
    let part = at - corner;
    let before = even_steps(old.light * settings.exposure);
    return array(
        vec4(now, matte.x),
        vec4(matte.yz, shiny.xy),
        vec4(shiny.z, normal_here.xyz),
        vec4(normal_here.w, surface.zw, part.x),
        vec4(part.y, min(speed, 1.0), min(speed / 64.0, 1.0), before.x),
        vec4(before.yz, old.memory.xy),
        vec4(old.memory.zw, 0.0, 0.0),
    );
}

// What a group made, for each of its pixels, with four outputs in a word. Each run does the layers for
// one pixel: for four, they would be more instructions than graphics cards keep at hand.
var<workgroup> found: array<array<u32, OUTPUTS>, SIDE * SIDE>;

@compute @workgroup_size(SIDE, SIDE)
fn embed(
    @builtin(global_invocation_id) pixel: vec3<u32>,
    @builtin(local_invocation_id) own: vec3<u32>,
    @builtin(local_invocation_index) index: u32,
) {
    var known = array<vec4<f32>, INPUTS>();
    if all(pixel.xy < settings.output) {
        known = gather(pixel.xy);
    }
    //# for h in 0..HIDDEN
    var sum_$h = layers.first_bias[$h];
    //# for i in 0..INPUTS
    sum_$h += layers.first[$(INPUTS*h+i)] * known[$i];
    //# end
    let hidden_$h = max(sum_$h, vec4(0.0));
    //# end
    //# for o in 0..OUTPUTS
    var made_$o = layers.second_bias[$o];
    //# for h in 0..HIDDEN
    made_$o += layers.second[$(HIDDEN*o+h)] * hidden_$h;
    //# end
    found[index][$o] = pack4xU8(vec4<u32>(round(clamp(made_$o, vec4(0.0), vec4(255.0)))));
    //# end
    workgroupBarrier();

    // Four pixels next to each other become one with four times the features. Each of them writes a
    // quarter of these.
    let size = settings.padded / 2;
    let four = pixel.xy / 2;
    if any(four >= size) {
        return;
    }
    let first = own.y / 2 * 2 * SIDE + own.x / 2 * 2;
    let corner = own.y % 2 * 2 + own.x % 2;
    let here = 4 * in_plane(size, four) + four.x % 4;
    //# for t in 0..2
    {
        let which = corner * 2 + $t;
        let a = unpack4xU8(found[first][which]);
        let b = unpack4xU8(found[first + 1][which]);
        let c = unpack4xU8(found[first + SIDE][which]);
        let d = unpack4xU8(found[first + SIDE + 1][which]);
        //# for i in 0..4
        features[here + (4 * which + $i) * 4 * plane(size)] = pack4xU8(vec4(a[$i], b[$i], c[$i], d[$i]));
        //# end
    }
    //# end
}
