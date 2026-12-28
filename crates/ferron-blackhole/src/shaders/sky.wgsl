// The sky behind a black hole: stars that are points, and the Milky Way. sky.rs explains both.

struct SkySettings {
    // Pixels, and nothing.
    size: vec4<u32>,
    // How bright stars and the Milky Way are, how much light a count of the sums is worth, and the
    // size of the image of a star in pixels.
    bright: vec4<f32>,
    // The mean light of all stars together from one sterad.
    more: vec4<f32>,
    // From the directions of the hole to those of the sky.
    x_axis: vec4<f32>,
    y_axis: vec4<f32>,
    z_axis: vec4<f32>,
};

@group(0) @binding(0) var<uniform> sky: SkySettings;
@group(0) @binding(1) var<storage, read> tables: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> glow: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> ways: array<vec4<f32>>;
// Direction and light of each star, and its temperature.
@group(0) @binding(4) var<storage, read> stars: array<array<vec4<f32>, 2>>;
// Where the stars of each bucket begin in `list`.
@group(0) @binding(5) var<storage, read> buckets: array<u32>;
@group(0) @binding(6) var<storage, read> list: array<u32>;
@group(0) @binding(7) var<storage, read_write> sums: array<atomic<u32>>;
@group(0) @binding(8) var picture: texture_storage_2d<rgba16float, write>;

/// The logarithms of red, green and blue of a black body.
fn black_body(kelvin: f32) -> vec3<f32> {
    let at = clamp((log(kelvin) - LOWEST_KELVIN) / RANGE_KELVIN, 0.0, 1.0) * f32(ROWS_BLACK - 1u);
    let index = min(u32(at), ROWS_BLACK - 2u);
    let low = tables[FIRST_BLACK + index].rgb;
    return low + (tables[FIRST_BLACK + index + 1u].rgb - low) * (at - f32(index));
}

/// The bucket for a direction: a face of a cube, and a square on it.
fn bucket_of(way: vec3<f32>) -> u32 {
    let size = abs(way);
    var face = 0u;
    var on = way.yz / size.x;
    if size.y >= size.x && size.y >= size.z {
        face = 2u;
        on = way.zx / size.y;
    } else if size.z >= size.x {
        face = 4u;
        on = way.xy / size.z;
    }
    if (face == 0u && way.x < 0.0) || (face == 2u && way.y < 0.0) || (face == 4u && way.z < 0.0) {
        face += 1u;
    }
    let count = BUCKETS;
    let cell = min(vec2<u32>((on * 0.5 + 0.5) * f32(count)), vec2<u32>(count - 1u));
    return (face * count + cell.y) * count + cell.x;
}

/// Add light to a pixel. Whole numbers give the same sum in any order.
fn add(index: u32, light: vec3<f32>) {
    let counts = vec3<u32>(clamp(light / sky.bright.z, vec3<f32>(0.0), vec3<f32>(1e9)) + 0.5);
    atomicAdd(&sums[3u * index], counts.r);
    atomicAdd(&sums[3u * index + 1u], counts.g);
    atomicAdd(&sums[3u * index + 2u], counts.b);
}

/// Add the image of a star whose middle is at `at`, in pixels.
fn splat(at: vec2<f32>, light: vec3<f32>) {
    let sigma = sky.bright.w;
    let reach = i32(ceil(3.0 * sigma));
    let middle = vec2<i32>(floor(at));
    // The weights add up to one for any place of the middle.
    var all = vec2<f32>(0.0);
    for (var step = -reach; step < reach + 1; step++) {
        let off = vec2<f32>(middle + step) + 0.5 - at;
        all += exp(-0.5 * off * off / (sigma * sigma));
    }
    for (var y = -reach; y < reach + 1; y++) {
        for (var x = -reach; x < reach + 1; x++) {
            let pixel = middle + vec2<i32>(x, y);
            if any(pixel < vec2<i32>(0)) || any(pixel >= vec2<i32>(sky.size.xy)) {
                continue;
            }
            let off = vec2<f32>(pixel) + 0.5 - at;
            let weight = exp(-0.5 * dot(off, off) / (sigma * sigma)) / (all.x * all.y);
            add(u32(pixel.y) * sky.size.x + u32(pixel.x), light * weight);
        }
    }
}

/// Twice the area between the star and two rays. Both triangles at an edge have to call it with the
/// same ray first: then a star never falls between them, or belongs to both.
fn area_of(star: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> f32 {
    return dot(star, cross(a, b));
}

/// Look for stars between four rays that are next to each other. A star is seen where the rays
/// around it end around it on the sky. Its light grows with the area on the picture over the area
/// on the sky, and none is lost.
@compute @workgroup_size(8, 8)
fn find_stars(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy + 1u >= sky.size.xy) {
        return;
    }
    let first = id.y * sky.size.x + id.x;
    let index = array<u32, 4>(first, first + 1u, first + sky.size.x, first + sky.size.x + 1u);
    var corners: array<vec3<f32>, 4>;
    var middle = vec3<f32>(0.0);
    var redder = 0.0;
    var passed = 0.0;
    for (var corner = 0; corner < 4; corner++) {
        let way = ways[index[corner]];
        if way.w == 0.0 {
            return;
        }
        corners[corner] = turned_to_sky(way.xyz);
        middle += 0.25 * corners[corner];
        redder += 0.25 * way.w;
        passed += 0.25 * glow[index[corner]].a;
    }
    if passed < 1e-3 {
        return;
    }
    var reach = 0.0;
    for (var corner = 0; corner < 4; corner++) {
        reach = max(reach, distance(corners[corner], middle));
    }
    if reach > LARGEST {
        // So much of the sky is in here that only the mean light of all stars is left.
        let shift = exp(black_body(5500.0 / redder) - black_body(5500.0));
        add(first, shift * sky.more.x * passed * sky.bright.x);
        return;
    }
    // A bucket has all stars that are this close to it.
    let bucket = bucket_of(middle);
    for (var entry = buckets[bucket]; entry < buckets[bucket + 1u]; entry++) {
        let star = stars[list[entry]];
        let to = star[0].xyz;
        if distance(to, middle) > 1.01 * reach {
            continue;
        }
        let a = corners[0] - to;
        let b = corners[1] - to;
        let c = corners[2] - to;
        let d = corners[3] - to;
        let ab = area_of(to, a, b);
        let ac = area_of(to, a, c);
        let bc = area_of(to, b, c);
        let bd = area_of(to, b, d);
        let cd = area_of(to, c, d);
        // Two triangles with the same diagonal.
        for (var half = 0; half < 2; half++) {
            var area = ab + bc - ac;
            var sides = vec3<bool>(ab >= 0.0, bc >= 0.0, !(ac >= 0.0));
            var at = vec2<f32>(-ac, ab);
            if half == 1 {
                area = bd - cd - bc;
                sides = vec3<bool>(bd >= 0.0, !(cd >= 0.0), !(bc >= 0.0));
                at = vec2<f32>(-cd - bc, bd - bc);
            }
            if area == 0.0 || any(sides != vec3<bool>(area > 0.0)) {
                continue;
            }
            // Brightness as if it filled the sky, times the part of it that a star fills.
            let colour = exp(black_body(star[1].x / redder) - star[1].y);
            let light = star[0].w * passed * sky.bright.x / max(abs(area), 1e-11);
            splat(vec2<f32>(id.xy) + 0.5 + at / area, colour * light);
        }
    }
}

fn turned_to_sky(way: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(way, sky.x_axis.xyz),
        dot(way, sky.y_axis.xyz),
        dot(way, sky.z_axis.xyz),
    );
}

fn hash(at: vec3<i32>) -> f32 {
    var x = bitcast<vec3<u32>>(at) * vec3<u32>(0x8da6b343u, 0xd8163841u, 0xcb1ab31fu);
    var y = x.x ^ x.y ^ x.z;
    y = (y ^ (y >> 15u)) * 0x2c1b3c6du;
    y = (y ^ (y >> 12u)) * 0x297a2d39u;
    y = y ^ (y >> 15u);
    return f32(y >> 8u) / 16777216.0;
}

fn noise(at: vec3<f32>) -> f32 {
    let low = vec3<i32>(floor(at));
    let part = at - floor(at);
    let t = part * part * (3.0 - 2.0 * part);
    var sum = 0.0;
    for (var corner = 0; corner < 8; corner++) {
        let up = vec3<i32>(corner & 1, (corner >> 1u) & 1, (corner >> 2u) & 1);
        let share = select(1.0 - t, t, up == vec3<i32>(1));
        sum += share.x * share.y * share.z * hash(low + up);
    }
    return 2.0 * sum - 1.0;
}

/// Noise in several sizes. What is smaller than `blur` on the sky is left out.
fn rough(at: vec3<f32>, blur: f32) -> f32 {
    var sum = 0.0;
    var size = 5.0;
    var share = 0.5;
    for (var octave = 0; octave < 6; octave++) {
        sum += share * noise(at * size + 17.0 * f32(octave)) * clamp(1.5 - blur * size, 0.0, 1.0);
        size *= 2.03;
        share *= 0.62;
    }
    return sum;
}

/// The Milky Way by formula, in the light of stars of magnitude 0 for each sterad. `x` points to
/// its middle and `z` to its north. The brightness is about what is measured (170 in the middle, and
/// 10 far from it), the clouds are noise, and none of them is where one is in the sky.
fn milky_way(way: vec3<f32>, blur: f32) -> vec3<f32> {
    let along = atan2(way.y, way.x);
    let up = asin(clamp(way.z, -1.0, 1.0));
    let patches = rough(way, blur);
    let wide = 1.0 + 1.6 * exp(-0.5 * along * along / 0.7);
    let layer = 9.0 + 42.0 * wide * exp(-abs(up) / (0.13 * (1.0 + 0.5 * patches)));
    let bulge = 150.0 * exp(-sqrt(along * along / 0.05 + up * up / 0.014 + 0.05));
    // Dust lies thinner than the stars, and is torn to pieces.
    let dust = 2.6 * exp(-abs(up + 0.03 * patches) / 0.045)
        * smoothstep(-0.35, 0.5, rough(way.yzx + 3.0, blur) + 0.25) * (0.35 + 0.65 * wide / 2.6);
    let red = vec3<f32>(0.7, 1.0, 1.35);
    return (layer * vec3<f32>(0.95, 0.97, 1.05) + bulge * vec3<f32>(1.15, 0.97, 0.72))
        * exp(-dust * red) * (1.0 + 0.5 * patches);
}

/// Gas, stars and the Milky Way together.
@compute @workgroup_size(8, 8)
fn compose(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= sky.size.xy) {
        return;
    }
    let index = id.y * sky.size.x + id.x;
    let gas = glow[index];
    let way = ways[index];
    var light = gas.rgb;
    if way.w > 0.0 && gas.a > 0.0 && sky.bright.y > 0.0 {
        // How far apart rays are on the sky here.
        let beside = ways[index + select(1u, 0u, id.x + 1u >= sky.size.x)];
        let below = ways[index + select(sky.size.x, 0u, id.y + 1u >= sky.size.y)];
        let blur = max(distance(way.xyz, beside.xyz), distance(way.xyz, below.xyz));
        // Starlight as of a black body of 5500 K, and what the shift makes of it.
        let shift = exp(black_body(5500.0 / way.w) - black_body(5500.0));
        light += gas.a * sky.bright.y * shift * milky_way(turned_to_sky(way.xyz), min(blur, 1.0));
    }
    light += sky.bright.z * vec3<f32>(
        f32(atomicLoad(&sums[3u * index])),
        f32(atomicLoad(&sums[3u * index + 1u])),
        f32(atomicLoad(&sums[3u * index + 2u])),
    );
    textureStore(picture, id.xy, vec4<f32>(min(light, vec3<f32>(6e4)), 1.0));
}
