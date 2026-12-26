// Where crystals of ice send the light of the Sun, for `volume/optics/ice.rs`.
//
// `fill` follows rays through crystals that lie in the air by chance, and counts where they leave, for
// some bands of colours. `add_rows` and `add_bands` add up the counts, and `share_out` turns them into the
// light for each steradian at the four wavelengths of a pass.

struct Ice {
    // Towards the Sun, and the radius of its disc in radians.
    sun: vec4<f32>,
    // Wavelengths of the pass in nanometres.
    lengths: vec4<f32>,
    // For each kind of crystals: the share of those up to here, how they fall, half their length over
    // the distance of a side from the middle, and how much they swing in radians.
    kinds: array<vec4<f32>, 3>,
    // Index of ice at 380 nm and each 50 nm further.
    index: array<vec4<f32>, 3>,
    // Number of the first crystal of this pass.
    first: u32,
    // First row of the table.
    row: u32,
    _pad: vec2<u32>,
}

const ACROSS: u32 = 720u;
const DOWN: u32 = 720u;
const BANDS: u32 = 8u;
const BAND_NM: f32 = 50.0;
// What a count is of the light of a crystal.
const COUNTS: f32 = 64.0;
// Crystals that one invocation follows.
const EACH: u32 = 16u;
const PI: f32 = 3.14159265;

const TUMBLING: u32 = 0u;
const PLATES: u32 = 1u;
const COLUMNS: u32 = 2u;

@group(0) @binding(0) var<uniform> ice: Ice;
@group(0) @binding(1) var<storage, read_write> counts: array<atomic<u32>>;
// For each band, all rows, and then one number for each band.
@group(0) @binding(2) var<storage, read_write> sums: array<f32>;
@group(0) @binding(3) var<storage, read_write> tables: array<vec4<f32>>;

// Numbers that fill ten dimensions evenly (Roberts 2018): multiples of the powers of the root of
// x^11 = x + 1.
fn evenly(number: u32, at: u32) -> f32 {
    var steps = array(
        0xefa239abu, 0xe0504e7bu, 0xd1f91e9du, 0xc48ca287u, 0xb7fbd901u,
        0xac38b669u, 0xa13614fbu, 0x96e7a621u, 0x8d41e4afu, 0x843a0803u,
    );
    return f32((0x80000000u + number * steps[at]) >> 8u) * 0x1p-24;
}

struct Crystal {
    // Its axes in the world. The last one is that of the prism, the first one is across a side.
    axes: mat3x3<f32>,
    // Half its length. Its sides are at a distance of 1 from the middle.
    half: f32,
}

// Angle that is spread like a bell with this width.
fn bell(width: f32, chance: vec2<f32>) -> vec2<f32> {
    return width * sqrt(-2.0 * log(max(1.0 - chance.x, 1e-7))) * vec2(cos(2.0 * PI * chance.y), sin(2.0 * PI * chance.y));
}

fn a_crystal(number: u32) -> Crystal {
    let which = evenly(number, 0u);
    var kind = 2u;
    for (var i = 0u; i < 2u; i++) {
        if which < ice.kinds[i].x {
            kind = i;
            break;
        }
    }
    let row = ice.kinds[kind];
    let fall = u32(row.y);
    let chance = vec2(evenly(number, 1u), evenly(number, 2u));
    let turn = 2.0 * PI * evenly(number, 3u);
    let around = vec3(cos(2.0 * PI * chance.x), 0.0, sin(2.0 * PI * chance.x));
    var axis: vec3<f32>;
    var roll = turn;
    if fall == TUMBLING {
        let up = 1.0 - 2.0 * chance.y;
        axis = around * sqrt(max(1.0 - up * up, 0.0)) + vec3(0.0, up, 0.0);
    } else if fall == PLATES {
        let swing = bell(row.w, chance);
        let angle = length(swing);
        axis = vec3(0.0, cos(angle), 0.0) + vec3(swing.x, 0.0, swing.y) * (sin(angle) / max(angle, 1e-9));
    } else {
        // Two swings that are independent of each other.
        let swing = bell(row.w, vec2(chance.y, evenly(number, 3u)));
        axis = around * cos(swing.x) + vec3(0.0, sin(swing.x), 0.0);
        roll = select(swing.y, 2.0 * PI * evenly(number, 9u), fall == COLUMNS);
    }
    var side = vec3(0.0, 1.0, 0.0) - axis.y * axis;
    if dot(side, side) < 1e-6 {
        side = vec3(1.0, 0.0, 0.0) - axis.x * axis;
    }
    side = normalize(side);
    let other = cross(axis, side);
    let c = cos(roll);
    let s = sin(roll);
    return Crystal(mat3x3(side * c + other * s, other * c - side * s, axis), row.z);
}

fn side_normal(side: u32) -> vec3<f32> {
    let angle = f32(side) * PI / 3.0;
    return vec3(cos(angle), sin(angle), 0.0);
}

// Part of light without polarisation that a face reflects. `ratio` is the index in front over the one
// behind.
fn reflected(cosine: f32, ratio: f32) -> f32 {
    let square = 1.0 - ratio * ratio * (1.0 - cosine * cosine);
    if square <= 0.0 {
        return 1.0;
    }
    let behind = sqrt(square);
    let s = (ratio * cosine - behind) / (ratio * cosine + behind);
    let p = (cosine - ratio * behind) / (cosine + ratio * behind);
    return 0.5 * (s * s + p * p);
}

fn ice_index(length: f32) -> f32 {
    let place = clamp((length - 380.0) / 50.0, 0.0, 8.999);
    let i = u32(place);
    let next = i + 1u;
    return mix(ice.index[i / 4u][i % 4u], ice.index[next / 4u][next % 4u], fract(place));
}

// Horizontal direction of the light of the Sun.
fn level_axis() -> vec3<f32> {
    let flat = vec3(-ice.sun.x, 0.0, -ice.sun.z);
    let square = dot(flat, flat);
    return select(vec3(0.0, 0.0, -1.0), flat / sqrt(max(square, 1e-12)), square > 1e-10);
}

// Count light that leaves in a direction in the world.
fn count_light(way: vec3<f32>, band: u32, light: f32) {
    let axis = level_axis();
    let turned = atan2(abs(way.z * axis.x - way.x * axis.z), way.x * axis.x + way.z * axis.z) / PI;
    let height = atan2(way.y, length(way.xz)) / PI + 0.5;
    let x = min(u32(turned * f32(ACROSS)), ACROSS - 1u);
    let y = min(u32(height * f32(DOWN)), DOWN - 1u);
    // Rounded by something as good as chance, so that small parts count too.
    let chance = f32((bitcast<u32>(light) * 0x9E3779B9u) >> 8u) * 0x1p-24;
    atomicAdd(&counts[(band * DOWN + y) * ACROSS + x], u32(light * COUNTS + chance));
}

fn follow(number: u32) {
    let crystal = a_crystal(number);
    // Within the disc of the Sun.
    let radius = ice.sun.w * sqrt(evenly(number, 4u));
    let turn = 2.0 * PI * evenly(number, 5u);
    let beside = normalize(cross(ice.sun.xyz, select(vec3(0.0, 1.0, 0.0), vec3(1.0, 0.0, 0.0), abs(ice.sun.y) > 0.9)));
    let above = cross(ice.sun.xyz, beside);
    let start = normalize(radius * (cos(turn) * beside + sin(turn) * above) - ice.sun.xyz);
    let along = start * crystal.axes;

    let place = evenly(number, 6u) * f32(BANDS);
    let band = min(u32(place), BANDS - 1u);
    let index = ice_index(380.0 + BAND_NM * place);

    // The faces that the light sees, by the area that they show it.
    const EDGE: f32 = 1.1547005;
    const END: f32 = 3.4641016;
    let side = 2.0 * EDGE * crystal.half;
    var shown: array<f32, 7>;
    var area = END * abs(along.z);
    shown[0] = area;
    for (var i = 0u; i < 6u; i++) {
        area += side * max(-dot(side_normal(i), along), 0.0);
        shown[i + 1u] = area;
    }
    // Over the mean for crystals that lie in all ways, which is a quarter of the surface.
    var light = area / (0.5 * END + 1.5 * side);
    let chosen = evenly(number, 7u) * area;
    let across = evenly(number, 8u);
    // A place on that face. The chance for the face has more digits than it needs, so what is left of it
    // is as good as a new one.
    var normal: vec3<f32>;
    var at: vec3<f32>;
    if chosen < shown[0] {
        normal = vec3(0.0, 0.0, -sign(along.z));
        // One of three rhombs that make up a hexagon.
        let part = min(3.0 * chosen / shown[0], 2.99999);
        let first = (floor(part) * 2.0 + 0.5) * PI / 3.0;
        let second = first + 2.0 * PI / 3.0;
        at = EDGE * (fract(part) * vec3(cos(first), sin(first), 0.0) + across * vec3(cos(second), sin(second), 0.0));
        at.z = normal.z * crystal.half;
    } else {
        var i = 0u;
        while i < 5u && chosen >= shown[i + 1u] {
            i++;
        }
        normal = side_normal(i);
        let part = clamp((chosen - shown[i]) / max(shown[i + 1u] - shown[i], 1e-9), 0.0, 1.0);
        at = normal + EDGE * (part - 0.5) * vec3(-normal.y, normal.x, 0.0);
        at.z = crystal.half * (2.0 * across - 1.0);
    }

    let cosine = min(-dot(normal, along), 1.0);
    if cosine <= 0.0 {
        return;
    }
    let back = reflected(cosine, 1.0 / index);
    count_light(crystal.axes * (along + 2.0 * cosine * normal), band, light * back);
    light *= 1.0 - back;
    let bend = 1.0 / index;
    var way = bend * along + (bend * cosine - sqrt(1.0 - bend * bend * (1.0 - cosine * cosine))) * normal;
    for (var meeting = 0u; meeting < 16u && light > 1e-3; meeting++) {
        // The first face on the way.
        let ends = crystal.half * sign(way.z);
        var near = select((ends - at.z) / way.z, 1e9, abs(way.z) < 1e-7);
        normal = vec3(0.0, 0.0, sign(way.z));
        for (var i = 0u; i < 6u; i++) {
            let face = side_normal(i);
            let toward = dot(face, way);
            if toward > 1e-7 {
                let distance = (1.0 - dot(face, at)) / toward;
                if distance < near {
                    near = distance;
                    normal = face;
                }
            }
        }
        at += max(near, 0.0) * way;
        let cosine = clamp(dot(normal, way), 0.0, 1.0);
        let back = reflected(cosine, index);
        if back < 1.0 {
            let out = index * way + (sqrt(max(1.0 - index * index * (1.0 - cosine * cosine), 0.0)) - index * cosine) * normal;
            // Light that goes on the way it came wasn't turned at all.
            let off = out - along;
            if dot(off, off) > 1e-6 {
                count_light(crystal.axes * normalize(out), band, light * (1.0 - back));
            }
        }
        light *= back;
        way = normalize(way - 2.0 * cosine * normal);
    }
}

@compute @workgroup_size(64)
fn fill(@builtin(global_invocation_id) id: vec3<u32>) {
    for (var i = 0u; i < EACH; i++) {
        follow(ice.first + id.x * EACH + i);
    }
}

@compute @workgroup_size(64)
fn add_rows(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= BANDS * DOWN {
        return;
    }
    var sum = 0.0;
    for (var x = 0u; x < ACROSS; x++) {
        sum += f32(atomicLoad(&counts[id.x * ACROSS + x]));
    }
    sums[id.x] = sum;
}

@compute @workgroup_size(8)
fn add_bands(@builtin(global_invocation_id) id: vec3<u32>) {
    var sum = 0.0;
    for (var y = 0u; y < DOWN; y++) {
        sum += sums[id.x * DOWN + y];
    }
    sums[BANDS * DOWN + id.x] = sum;
}

@compute @workgroup_size(8, 8)
fn share_out(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= ACROSS || id.y >= DOWN {
        return;
    }
    let step = PI / f32(DOWN);
    let height = (f32(id.y) + 0.5) * step - 0.5 * PI;
    // Near straight up and down, the cells get narrow and hold little light, so take some together.
    let wide = min(i32(0.5 / max(cos(height), 1e-4)), i32(ACROSS) - 1);
    let size = 2.0 * PI / f32(ACROSS) * 2.0 * cos(height) * sin(0.5 * step) * f32(2 * wide + 1);
    let place = clamp((ice.lengths - 380.0) / BAND_NM - 0.5, vec4(0.0), vec4(f32(BANDS) - 1.001));
    var light = vec4(0.0);
    for (var i = 0u; i < 4u; i++) {
        let band = u32(place[i]);
        var parts = vec2(0.0);
        for (var side = 0u; side < 2u; side++) {
            var sum = 0.0;
            for (var j = -wide; j <= wide; j++) {
                // The other half is a mirror image.
                var x = i32(id.x) + j;
                x = select(x, -1 - x, x < 0);
                x = select(x, 2 * i32(ACROSS) - 1 - x, x >= i32(ACROSS));
                sum += f32(atomicLoad(&counts[((band + side) * DOWN + id.y) * ACROSS + u32(x)]));
            }
            parts[side] = sum / max(sums[BANDS * DOWN + band + side], 1.0);
        }
        light[i] = mix(parts.x, parts.y, fract(place[i])) / size;
    }
    tables[ice.row + id.y * ACROSS + id.x] = light;
}
