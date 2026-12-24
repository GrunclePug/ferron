// A layer of the network. All numbers are bytes: signed for the weights, and from 0 to 255 for what goes
// through. Before this come the constants
//
// LEVEL      size of the pictures: half of the whole one, a quarter, and so on
// WIDE       1 for one pixel, 3 for the 3 x 3 around it
// BORDER     pixels that it sees on each side: 0 or 1
// INPUTS     words of four features that come in for each pixel
// OUTPUTS    the same for what goes out, an even number
// WEIGHTS    where the weights start
// SCALES     where the scales start
// RESIDUAL   how much of an earlier layer counts as well, if ADDS
// DEEP       runs in a group that make other outputs for the same pixels
// LOGITS     whether the output is small floating point numbers with a sign, for a filter

@group(0) @binding(0) var<uniform> settings: Settings;
@group(0) @binding(1) var<storage, read> source: array<vec4<u32>>;
// The same as single words.
@group(0) @binding(2) var<storage, read> source_words: array<u32>;
@group(0) @binding(3) var<storage, read_write> target_: array<vec4<u32>>;
// For each eight outputs, each word that comes in and each pixel: a word for each of the outputs.
@group(0) @binding(4) var<storage, read> weights: array<vec4<u32>>;
// For each four outputs: their scales, their biases, and what to add because the input counts from -128.
@group(0) @binding(5) var<storage, read> scales: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> earlier: array<vec4<u32>>;

// Each run makes eight outputs for eight pixels in a row, so that no weight and no feature is loaded
// for only one product.
const ROW: u32 = 8;
// Counted from -128, a byte from 0 to 255 is a signed one.
const NOTHING: u32 = 0x80808080;

fn products(weight: vec4<u32>, four: u32) -> vec4<i32> {
    return vec4(dot4I8Packed(weight.x, four), dot4I8Packed(weight.y, four),
        dot4I8Packed(weight.z, four), dot4I8Packed(weight.w, four));
}

// Small floating point numbers: a sign, three bits of exponent and four of mantissa, in steps of 1/32.
fn small_floats(values: vec4<f32>) -> u32 {
    let size = min(abs(values), vec4(1984.0));
    let shift = firstLeadingBit(vec4<u32>(size) | vec4(16u)) - 4;
    let code = (shift << vec4(4u)) + vec4<u32>(round(size / vec4<f32>(vec4(1u) << shift)));
    return pack4xU8(select(code, code + 128, values < vec4(0.0)));
}

fn bytes(values: vec4<f32>) -> u32 {
    return pack4xU8(vec4<u32>(round(clamp(values, vec4(0.0), vec4(255.0)))));
}

@compute @workgroup_size(2, 4, DEEP)
fn convolve(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = settings.padded >> vec2(LEVEL + 1);
    let left = id.x * ROW;
    if left >= size.x || id.y >= size.y || id.z >= OUTPUTS / 2 {
        return;
    }
    let row = plane_row(size);
    let plane = plane(size);
    let here = in_plane(size, vec2(left, id.y));
    //# for h in 0..2
    //# for i in 0..ROW
    var sum_$h$i = vec4(0i);
    //# end
    //# end
    for (var word = 0u; word < INPUTS; word++) {
        let first = WEIGHTS + (id.z * INPUTS + word) * WIDE * WIDE * 2;
        let top = here + word * plane - BORDER * row;
        //# for y in 0..WIDE
        {
            let at = top + $y * row;
            //# for n in 0..BORDER
            let four_0 = source_words[4 * at - 1] ^ NOTHING;
            let four_9 = source_words[4 * at + 8] ^ NOTHING;
            //# end
            //# for v in 0..2
            let vector_$v = source[at + $v] ^ vec4(NOTHING);
            //# for i in 0..4
            let four_$(BORDER+4*v+i) = vector_$v[$i];
            //# end
            //# end
            //# for x in 0..WIDE
            //# for h in 0..2
            let weight_$x$h = weights[first + $(2*WIDE*y+2*x+h)];
            //# for i in 0..ROW
            sum_$h$i += products(weight_$x$h, four_$(i+x));
            //# end
            //# end
            //# end
        }
        //# end
    }
    //# for h in 0..2
    {
        let word = id.z * 2 + $h;
        let scale = bitcast<vec4<f32>>(scales[SCALES + 3 * word]);
        let bias = bitcast<vec4<f32>>(scales[SCALES + 3 * word + 1]);
        let missing = bitcast<vec4<i32>>(scales[SCALES + 3 * word + 2]);
        //# for v in 0..2
        {
            let at = here + word * plane + $v;
            var made: vec4<u32>;
            //# for i in 0..4
            let value_$i = vec4<f32>(sum_$h$(4*v+i) + missing) * scale + bias;
            //# end
            if LOGITS {
                made = vec4(small_floats(value_0), small_floats(value_1), small_floats(value_2),
                    small_floats(value_3));
            } else if ADDS {
                let more = earlier[at];
                made = vec4(bytes(value_0 + vec4<f32>(unpack4xU8(more.x)) * RESIDUAL),
                    bytes(value_1 + vec4<f32>(unpack4xU8(more.y)) * RESIDUAL),
                    bytes(value_2 + vec4<f32>(unpack4xU8(more.z)) * RESIDUAL),
                    bytes(value_3 + vec4<f32>(unpack4xU8(more.w)) * RESIDUAL));
            } else {
                made = vec4(bytes(value_0), bytes(value_1), bytes(value_2), bytes(value_3));
            }
            // The border stays empty.
            let column = left + $(4*v) + vec4(0u, 1, 2, 3);
            target_[at] = select(vec4(0u), made, column < vec4(size.x));
        }
        //# end
    }
    //# end
}
