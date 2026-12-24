// The filter of Schied and others, "Spatiotemporal Variance-Guided Filtering" (2017), in short.

struct Place {
    // What a white surface would send here, and how much that varies.
    colour: vec4<f32>,
    // Mean brightness and its square, and the number of pictures in them.
    moments: vec4<f32>,
    normal: vec3<f32>,
    depth: f32,
}

@group(0) @binding(0) var light: texture_2d<f32>;
@group(0) @binding(1) var diffuse: texture_2d<f32>;
@group(0) @binding(2) var specular: texture_2d<f32>;
@group(0) @binding(3) var normals: texture_2d<f32>;
@group(0) @binding(4) var motions: texture_2d<f32>;
@group(0) @binding(5) var<storage, read> before: array<Place>;
@group(0) @binding(6) var<storage, read> source: array<Place>;
@group(0) @binding(7) var<storage, read_write> places: array<Place>;
@group(0) @binding(8) var picture: texture_storage_2d<rgba16float, write>;

const NEWEST = 0.1;
const SAME_BRIGHTNESS = 4.0;
const SAME_NORMAL = 128.0;
const SAME_DEPTH = 1.0;

fn size() -> vec2<i32> {
    return vec2<i32>(textureDimensions(motions));
}

fn index(at: vec2<i32>) -> u32 {
    return u32(at.y * size().x + at.x);
}

fn is_inside(at: vec2<i32>) -> bool {
    return all(at >= vec2(0)) && all(at < size());
}

// Parts of white in X, Y and Z from linear Rec. 709, and back.
const TO_XYZ = mat3x3<f32>(
    0.4339, 0.2126, 0.0178, 0.3762, 0.7152, 0.1094, 0.1899, 0.0722, 0.8728,
);
const TO_RGB = mat3x3<f32>(
    3.0804, -0.9212, 0.0529, -1.5374, 1.8760, -0.2040, -0.5430, 0.0453, 1.1511,
);

fn brightness(colour: vec3<f32>) -> f32 {
    return dot(colour, vec3(0.2126, 0.7152, 0.0722));
}

// The part of the light that the surface sends back.
fn surface(at: vec2<i32>) -> vec3<f32> {
    let colour = textureLoad(diffuse, at, 0).rgb + textureLoad(specular, at, 0).rgb;
    // Lamps and the sky have none.
    return select(max(colour, vec3(0.01)), vec3(1.0), all(colour == vec3(0.0)));
}

// Take over what the picture before knew about the same places.
@compute @workgroup_size(8, 8)
fn gather(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = vec2<i32>(id.xy);
    if !is_inside(at) {
        return;
    }
    let motion = textureLoad(motions, at, 0);
    let normal = textureLoad(normals, at, 0).xyz;
    let colour = TO_RGB * textureLoad(light, at, 0).xyz / surface(at);
    let bright = brightness(colour);

    let then = vec2<f32>(at) + motion.xy;
    let base = vec2<i32>(floor(then));
    let part = then - floor(then);
    var old = vec4(0.0);
    var moments = vec4(0.0);
    var sum = 0.0;
    for (var i = 0; i < 4; i++) {
        let corner = vec2(i & 1, i >> 1);
        let there = base + corner;
        if !is_inside(there) {
            continue;
        }
        let place = before[index(there)];
        let depth = motion.z + motion.w;
        if abs(place.depth - depth) > 0.05 * depth || dot(place.normal, normal) < 0.9 * dot(normal, normal) {
            continue;
        }
        let shares = mix(1.0 - part, part, vec2<f32>(corner));
        let share = shares.x * shares.y * f32(place.moments.z > 0.0);
        old += share * place.colour;
        moments += share * place.moments;
        sum += share;
    }
    var count = 0.0;
    if sum > 0.01 {
        old /= sum;
        moments /= sum;
        count = moments.z;
    }
    let fresh = max(NEWEST, 1.0 / (count + 1.0));
    let mean = mix(moments.xy, vec2(bright, bright * bright), fresh);
    places[index(at)] = Place(
        vec4(mix(old.rgb, colour, fresh), max(mean.y - mean.x * mean.x, 0.0)),
        vec4(mean, count + 1.0, 0.0),
        normal,
        motion.z,
    );
}

// How steep the depth is there.
fn slope(at: vec2<i32>, depth: f32) -> vec2<f32> {
    let right = source[index(min(at + vec2(1, 0), size() - 1))].depth - depth;
    let left = depth - source[index(max(at - vec2(1, 0), vec2(0)))].depth;
    let down = source[index(min(at + vec2(0, 1), size() - 1))].depth - depth;
    let up = depth - source[index(max(at - vec2(0, 1), vec2(0)))].depth;
    return vec2(
        select(left, right, abs(right) < abs(left)),
        select(up, down, abs(down) < abs(up)),
    );
}

fn likeness(here: Place, there: Place, away: vec2<f32>, steep: vec2<f32>) -> f32 {
    let depth = abs(here.depth - there.depth) / (SAME_DEPTH * abs(dot(steep, away)) + 1e-3 * here.depth);
    // Both are zero in the sky.
    let normal = select(pow(max(dot(here.normal, there.normal), 0.0), SAME_NORMAL), 1.0, here.depth > 1e29);
    return normal * exp(-depth);
}

// Where few pictures are known, the pixels around tell how much the light varies.
@compute @workgroup_size(8, 8)
fn guess(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = vec2<i32>(id.xy);
    if !is_inside(at) {
        return;
    }
    var here = source[index(at)];
    if here.moments.z < 4.0 {
        let steep = slope(at, here.depth);
        var colour = vec3(0.0);
        var moments = vec2(0.0);
        var sum = 0.0;
        for (var y = -3; y <= 3; y++) {
            for (var x = -3; x <= 3; x++) {
                let away = vec2(x, y);
                if !is_inside(at + away) {
                    continue;
                }
                let there = source[index(at + away)];
                let share = likeness(here, there, vec2<f32>(away), steep);
                colour += share * there.colour.rgb;
                moments += share * there.moments.xy;
                sum += share;
            }
        }
        moments /= sum;
        let varies = max(moments.y - moments.x * moments.x, 0.0) * 4.0 / here.moments.z;
        here.colour = vec4(colour / sum, varies);
    }
    places[index(at)] = here;
}

// Average over 5 x 5 pixels that lie `STEP` apart and are alike.
@compute @workgroup_size(8, 8)
fn blur(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = vec2<i32>(id.xy);
    if !is_inside(at) {
        return;
    }
    let here = source[index(at)];
    let steep = slope(at, here.depth);
    var near = 0.0;
    var near_sum = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            if is_inside(at + vec2(x, y)) {
                let share = f32((2 - abs(x)) * (2 - abs(y)));
                near += share * source[index(at + vec2(x, y))].colour.w;
                near_sum += share;
            }
        }
    }
    let spread = SAME_BRIGHTNESS * sqrt(near / near_sum) + 1e-4;
    let bright = brightness(here.colour.rgb);
    var shares = array(3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0);
    var colour = vec3(0.0);
    var varies = 0.0;
    var sum = 0.0;
    for (var y = -2; y <= 2; y++) {
        for (var x = -2; x <= 2; x++) {
            let away = STEP * vec2(x, y);
            if !is_inside(at + away) {
                continue;
            }
            let there = source[index(at + away)];
            let share = shares[abs(x)] * shares[abs(y)]
                * likeness(here, there, vec2<f32>(away), steep)
                * exp(-abs(brightness(there.colour.rgb) - bright) / spread);
            colour += share * there.colour.rgb;
            varies += share * share * there.colour.w;
            sum += share;
        }
    }
    var out = here;
    out.colour = vec4(colour / sum, varies / (sum * sum));
    places[index(at)] = out;
}

@compute @workgroup_size(8, 8)
fn finish(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = vec2<i32>(id.xy);
    if is_inside(at) {
        let colour = TO_XYZ * (source[index(at)].colour.rgb * surface(at));
        textureStore(picture, at, vec4(colour, 1.0));
    }
}
