// Makes the picture from the light that came in, with the weights that the network found. After Open
// Image Denoise 3 by Intel, Apache License 2.0. Before this come the constants
//
// LEVEL      0 for the whole picture, 1 for half of it, and so on
@group(0) @binding(0) var<uniform> settings: Settings;
@group(0) @binding(1) var<storage, read> features: array<u32>;
@group(0) @binding(2) var<storage, read> source: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> target_: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> coarse: array<vec4<f32>>;
@group(0) @binding(5) var light: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> moved_history: array<vec4<u32>>;
@group(0) @binding(7) var<storage, read_write> history: array<vec4<u32>>;
@group(0) @binding(8) var picture: texture_storage_2d<rgba16float, write>;

// Where each kind of feature starts.
const FILTER: u32 = 0;
const UPSAMPLE: u32 = 9;
const BLEND: u32 = 13;
const MEMORY: u32 = 14;
const MEMORY_BLEND: u32 = 18;
const GATE: u32 = 19;
const RESAMPLE: u32 = 20;
const LIGHT_BLEND: u32 = 29;

// A word holds the same feature of four pixels next to each other.
fn feature(pixel: vec2<u32>, number: u32) -> f32 {
    let size = settings.padded >> vec2(LEVEL + 1);
    let four = pixel / 2;
    let word = features[4 * (number * plane(size) + in_plane(size, four)) + four.x % 4];
    let code = (word >> (8 * ((pixel.y & 1) * 2 + (pixel.x & 1)))) & 0xff;
    let exponent = (code >> 4) & 7;
    let mantissa = code & 15;
    let value = f32(select(mantissa, (16 + mantissa) << (max(exponent, 1) - 1), exponent > 0)) / 32.0;
    return select(value, -value, code >= 128);
}

fn part(pixel: vec2<u32>, number: u32) -> f32 {
    return 1.0 / (1.0 + exp(-feature(pixel, number)));
}

// The nine weights of a filter, which add up to one.
fn weights(pixel: vec2<u32>, first: u32) -> array<f32, 9> {
    //# for i in 0..9
    let logit_$i = feature(pixel, first + $i);
    //# end
    var most = logit_0;
    //# for i in 1..9
    most = max(most, logit_$i);
    //# end
    var sum = 0.0;
    //# for i in 0..9
    let part_$i = exp(logit_$i - most);
    sum += part_$i;
    //# end
    return array(part_0 / sum, part_1 / sum, part_2 / sum, part_3 / sum, part_4 / sum, part_5 / sum,
        part_6 / sum, part_7 / sum, part_8 / sum);
}

// The light that came in, at the size of the picture that goes out, with some of the old picture.
@compute @workgroup_size(SIDE, SIDE)
fn gather_light(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= settings.padded) {
        return;
    }
    // Outside the picture, its last pixel goes on.
    let pixel = min(id.xy, settings.output - 1);
    let middle = vec2<i32>(floor(input_place(pixel)));
    let own = weights(pixel, RESAMPLE);
    var sum = vec3(0.0);
    let last = vec2<i32>(settings.input) - 1;
    //# for y in 0..3
    //# for x in 0..3
    sum += own[$(3*y+x)]
        * clean(textureLoad(light, clamp(middle + vec2($x, $y) - 1, vec2(0), last), 0).rgb);
    //# end
    //# end
    let old = moved_history[pixel.y * settings.output.x + pixel.x];
    let keep = part(pixel, GATE) * settings.keep * settings.before;
    let mixed = mix(sum, bitcast<vec3<f32>>(old.xyz), part(pixel, LIGHT_BLEND) * keep);
    target_[id.y * settings.padded.x + id.x] = vec4(mixed, 1.0);
}

@compute @workgroup_size(SIDE, SIDE)
fn average(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = settings.padded >> vec2(LEVEL);
    if any(id.xy >= size) {
        return;
    }
    let first = 2 * id.y * 2 * size.x + 2 * id.x;
    let below = first + 2 * size.x;
    target_[id.y * size.x + id.x] =
        0.25 * (source[first] + source[first + 1] + source[below] + source[below + 1]);
}

fn filtered(pixel: vec2<u32>, size: vec2<u32>) -> vec3<f32> {
    let own = weights(pixel, FILTER);
    var sum = vec3(0.0);
    // Rows and columns, no further than the edge.
    let rows = vec3(max(pixel.y, 1) - 1, pixel.y, min(pixel.y + 1, size.y - 1)) * size.x;
    let columns = vec3(max(pixel.x, 1) - 1, pixel.x, min(pixel.x + 1, size.x - 1));
    //# for y in 0..3
    //# for x in 0..3
    sum += own[$(3*y+x)] * source[rows[$y] + columns[$x]].rgb;
    //# end
    //# end
    return sum;
}

fn mixed_with_coarse(pixel: vec2<u32>, size: vec2<u32>) -> vec3<f32> {
    let fine = filtered(pixel, size);
    let small = vec2<i32>(size / 2);
    // Rounds down, also at the edge.
    let first = (vec2<i32>(pixel) + 1) / 2 - 1;
    var own = vec4(feature(pixel, UPSAMPLE), feature(pixel, UPSAMPLE + 1), feature(pixel, UPSAMPLE + 2),
        feature(pixel, UPSAMPLE + 3));
    own = exp(own - max(max(own.x, own.y), max(own.z, own.w)));
    own /= own.x + own.y + own.z + own.w;
    var sum = vec3(0.0);
    let rows = clamp(vec2(first.y, first.y + 1), vec2(0), vec2(small.y - 1)) * small.x;
    let columns = clamp(vec2(first.x, first.x + 1), vec2(0), vec2(small.x - 1));
    //# for y in 0..2
    //# for x in 0..2
    sum += own[$(2*y+x)] * coarse[rows[$y] + columns[$x]].rgb;
    //# end
    //# end
    return mix(fine, sum, part(pixel, BLEND));
}

@compute @workgroup_size(SIDE, SIDE)
fn filter_coarsest(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = settings.padded >> vec2(LEVEL);
    if all(id.xy < size) {
        target_[id.y * size.x + id.x] = vec4(filtered(id.xy, size), 1.0);
    }
}

@compute @workgroup_size(SIDE, SIDE)
fn filter_middle(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = settings.padded >> vec2(LEVEL);
    if all(id.xy < size) {
        target_[id.y * size.x + id.x] = vec4(mixed_with_coarse(id.xy, size), 1.0);
    }
}

@compute @workgroup_size(SIDE, SIDE)
fn finish(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= settings.output) {
        return;
    }
    let pixel = id.xy;
    let index = pixel.y * settings.output.x + pixel.x;
    let found = max(mixed_with_coarse(pixel, settings.padded), vec3(0.0));
    let memory = vec4(part(pixel, MEMORY), part(pixel, MEMORY + 1), part(pixel, MEMORY + 2),
        part(pixel, MEMORY + 3));
    let keep = part(pixel, MEMORY_BLEND) * part(pixel, GATE) * settings.keep * settings.before;
    let kept = mix(memory, unpack4x8unorm(moved_history[index].w), keep);
    history[index] = vec4(bitcast<vec3<u32>>(found), pack4x8unorm(kept));
    textureStore(picture, pixel, vec4(found, 1.0));
}
