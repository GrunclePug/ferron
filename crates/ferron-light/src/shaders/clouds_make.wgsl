// Clouds with a depth, step by step: a block of small lumps, a plan of the clouds from above, how much sunlight gets to
// each place, light that is scattered often, and at the end a picture of half the sky.

@group(0) @binding(5) var sunshine: texture_2d_array<f32>;
@group(0) @binding(6) var cells: texture_3d<f32>;
@group(0) @binding(7) var often_sun: texture_3d<f32>;
@group(0) @binding(8) var often_sky: texture_3d<f32>;
@group(0) @binding(15) var often_sun_a: texture_3d<f32>;
@group(0) @binding(16) var often_sun_b: texture_3d<f32>;
@group(0) @binding(17) var out_sun_a: texture_storage_3d<rgba16float, write>;
@group(0) @binding(18) var out_sun_b: texture_storage_3d<rgba16float, write>;
@group(0) @binding(10) var out_lumps: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(11) var out_flat: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(12) var out_first: texture_storage_3d<rgba16float, write>;
@group(0) @binding(13) var out_second: texture_storage_3d<rgba16float, write>;
@group(0) @binding(14) var<storage, read_write> shown: array<vec2<u32>>;

// Lumps in space that repeat after `period` (Perlin 2002).
fn lump_3d(at: vec3<f32>, period: i32) -> f32 {
    let low = floor(at);
    let part = at - low;
    let soft = part * part * part * (part * (part * 6.0 - 15.0) + 10.0);
    var sum = 0.0;
    for (var i = 0; i < 8; i++) {
        let step = vec3(i & 1, (i >> 1u) & 1, i >> 2u);
        let corner = vec3<u32>((vec3<i32>(low) + step) % period);
        var mixed = corner.x * 0x8da6b343u ^ corner.y * 0xd8163841u ^ corner.z * 0xcb1ab31fu ^ u32(period) * 0x9e3779b9u;
        mixed = (mixed ^ (mixed >> 15u)) * 0x85ebca6bu;
        mixed = (mixed ^ (mixed >> 13u)) * 0xc2b2ae35u;
        mixed ^= mixed >> 16u;
        // One of twelve slopes, towards the middles of the edges of a cube.
        let which = mixed % 12u;
        let ends = vec2(select(-1.0, 1.0, (which & 1u) == 1u), select(-1.0, 1.0, (which & 2u) == 2u));
        var slope = vec3(ends, 0.0);
        if which >= 8u {
            slope = slope.zxy;
        } else if which >= 4u {
            slope = slope.xzy;
        }
        let share = select(1.0 - soft, soft, step == vec3(1));
        sum += share.x * share.y * share.z * dot(slope, part - vec3<f32>(step));
    }
    return sum;
}

// Round towards the outside, with sharp folds between them, as heaps of clouds are.
@compute @workgroup_size(4, 4, 4)
fn make_lumps(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = (vec3<f32>(id) + 0.5) / 128.0;
    var four: vec4<f32>;
    for (var i = 0u; i < 4u; i++) {
        let period = 4 << i;
        // The mean of its size is 0.26.
        four[i] = 0.5 + 0.9 * (abs(lump_3d(at * f32(period), period)) - 0.26);
    }
    textureStore(out_lumps, id, four);
}

fn noise_over(q: vec2<f32>) -> f32 {
    var place = (q + cloud.shift) / cloud.size;
    var age = cloud.age;
    var high = 3.7087;
    var sum = 0.0;
    for (var octave = 0u; octave < 3u; octave++) {
        sum += lumps(place, age, octave) * high;
        high *= 0.6;
        place = vec2(1.6 * place.x + 1.2 * place.y, 1.6 * place.y - 1.2 * place.x);
        age *= 1.6;
    }
    return sum;
}

// Near two of its edges the coarse plan becomes what is beyond the other ones, so that it can repeat.
@compute @workgroup_size(8, 8)
fn make_plan(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = (vec2<f32>(id.xy) + 0.5) / f32(PLAN_SIDE) - 0.5;
    let q = at * period() * select(0.5, 1.0, id.z == 1u);
    var sum = noise_over(q);
    if id.z == 1u {
        const BAND = 0.08;
        let part = clamp((at - 0.5) / BAND + 1.0, vec2(0.0), vec2(1.0));
        if any(part > vec2(0.0)) {
            let next = noise_over(q - vec2(period(), 0.0));
            // Even noise stays as high as it is.
            let along = vec2(1.0 - part.x, part.x) / length(vec2(1.0 - part.x, part.x));
            let across = vec2(1.0 - part.y, part.y) / length(vec2(1.0 - part.y, part.y));
            let here = dot(along, vec2(sum, next));
            let there = dot(along, vec2(noise_over(q - vec2(0.0, period())), noise_over(q - period())));
            sum = dot(across, vec2(here, there));
        }
    }
    textureStore(out_flat, id.xy, id.z, vec4((sum - cloud.edge) / cloud.mean, 0.0, 0.0, 0.0));
}

const LAYERS = 11u;
const SLICES = 33u;

// How deep the clouds are between the Sun and a place. The grid is slanted: a column of it goes along the light. Each
// pixel of a texture has four slices, the last of which is the first of the next one. The coarse half repeats.
@compute @workgroup_size(8, 8)
fn make_sunshine(@builtin(global_invocation_id) group_id: vec3<u32>) {
    // The first row has the level in its lowest digit.
    let id = group_id + vec3(0u, cloud.first_row & 0xfffffffeu, cloud.first_row & 1u);
    let coarse = id.z == 1u;
    let reach = select(cloud.sun_reach, 0.5 * period(), coarse);
    let foot = ((vec2<f32>(id.xy) + 0.5) / f32(SUN_SIDE) * 2.0 - 1.0) * reach
        + select(cloud.sun_middle, vec2(0.0), coarse);
    let slant = cloud.sun.xz / cloud.sun.y;
    let high = cloud.top / f32(SLICES);
    let far = high / abs(cloud.sun.y);
    let fine = max(reach / f32(SUN_SIDE), 0.25 * far);
    let steps = clamp(ceil(far / (0.8 * cloud.cell)), 1.0, 5.0);
    var depths: array<f32, 34>;
    let down = cloud.sun.y > 0.0;
    var depth = 0.0;
    depths[select(0u, SLICES, down)] = 0.0;
    for (var i = 0u; i < SLICES; i++) {
        let slice = select(i, SLICES - 1u - i, down);
        for (var part = 0u; part < u32(steps); part++) {
            let j = f32(part) + 0.5;
            let h = (f32(slice) + j / steps) * high;
            depth += thickness_at(foot + slant * h, h, fine) * far / steps;
        }
        depths[select(slice + 1u, slice, down)] = depth;
    }
    for (var i = 0u; i < LAYERS; i++) {
        let four = vec4(depths[3u * i], depths[3u * i + 1u], depths[3u * i + 2u], depths[3u * i + 3u]);
        textureStore(out_flat, id.xy, i + id.z * LAYERS, four);
    }
}

// The same number for a place: how deep the clouds are between it and the Sun.
fn depth_to_sun(q: vec2<f32>, h: f32) -> f32 {
    if h >= cloud.top && cloud.sun.y > 0.0 || h <= 0.0 && cloud.sun.y < 0.0 {
        return 0.0;
    }
    let foot = q - cloud.sun.xz / cloud.sun.y * h;
    var at = (foot - cloud.sun_middle) / cloud.sun_reach;
    var level = 0u;
    if any(abs(at) > vec2(0.99)) {
        at = foot / (0.5 * period());
        level = 1u;
    }
    let slice = clamp(h / cloud.top, 0.0, 0.99999) * f32(LAYERS);
    // One sample for both levels: with one in each branch, NVIDIA's driver 620.85 mixes up the parts of `four` below.
    let four = textureSampleLevel(sunshine, repeated, 0.5 * at + 0.5, u32(slice) + level * LAYERS, 0.0);
    let part = fract(slice) * 3.0;
    let i = u32(part);
    return mix(four[i], four[i + 1u], fract(part));
}

// The same for the eye. Under a low Sun it is far from one slice to the next, and the edge of a cloud between them would
// be smeared over it. So then this goes to the next slice in steps that begin small.
fn depth_seen_to_sun(q: vec2<f32>, h: f32, fine: f32) -> f32 {
    let high = cloud.top / f32(SLICES);
    if high < 100.0 * abs(cloud.sun.y) {
        return depth_to_sun(q, h);
    }
    let slice = h / high;
    let next = select(floor(slice), ceil(slice), cloud.sun.y > 0.0);
    let far = abs(next - slice) * high / abs(cloud.sun.y);
    let there = q + far * cloud.sun.xz;
    var depth = depth_to_sun(there, next * high);
    if goes_aside() * depth > 6.0 {
        return depth;
    }
    let steps = clamp(ceil(sqrt(far / 10.0)), 1.0, 7.0);
    var from_there = 0.0;
    for (var part = 0u; part < u32(steps); part++) {
        let i = f32(part + 1u);
        let end = far * (i / steps) * (i / steps);
        let half = vec3(q.x, h, q.y) + 0.5 * (from_there + end) * cloud.sun;
        depth += thickness_at(half.xz, half.y, max(fine, 0.3 * (end - from_there))) * (end - from_there);
        from_there = end;
    }
    return depth;
}

// The place on a grid for light, where the coarse one is on top of the fine one. `HIGH` is how many layers each has.
fn on_grid(q: vec2<f32>, h: f32) -> vec3<f32> {
    var at = q / (cloud.cell * CELLS);
    var level = 0.0;
    if any(abs(at) > vec2(0.49)) {
        // It repeats, as all else does.
        at = fract(at / COARSER + 0.5) - 0.5;
        level = HIGH;
    }
    return vec3(at + 0.5, (clamp(h / cloud.top * HIGH, 0.5, HIGH - 0.5) + level) / (2.0 * HIGH));
}

// The middle of a cell.
fn cell_middle(id: vec3<u32>) -> vec3<f32> {
    let coarse = id.z >= u32(HIGH);
    let size = cloud.cell * select(1.0, COARSER, coarse);
    let layer = f32(id.z) - select(0.0, HIGH, coarse);
    let q = (vec2<f32>(id.xy) + 0.5 - 0.5 * CELLS) * size;
    return vec3(q.x, (layer + 0.5) / HIGH * cloud.top, q.y);
}

// How much light goes on, in each direction that isn't nearly straight on, for each metre: this times what follows.
fn goes_aside() -> f32 {
    return 1.0 - cloud.ahead;
}

// Sunlight that is left at a place, in the sense of the grids.
fn left_of_sun(at: vec3<f32>) -> f32 {
    return exp(-goes_aside() * depth_to_sun(at.xz, at.y));
}

// For each cell the mean of how much it takes in a metre, and the mean of that times the sunlight that gets there. The
// second is what goes into a short stretch along the light less what comes out of it, so nothing gets lost where the
// light changes within a cell. The third is the mean of the sunlight, for cells without a cloud.
@compute @workgroup_size(4, 4, 4)
fn make_cells(@builtin(global_invocation_id) group_id: vec3<u32>) {
    let id = group_id + vec3(0u, 0u, cloud.first_row);
    let middle = cell_middle(id);
    let size = vec3(1.0, 0.0, 1.0) * cloud.cell * select(1.0, COARSER, id.z >= u32(HIGH))
        + vec3(0.0, cloud.top / HIGH, 0.0);
    const N = 4;
    let stretch = 0.5 / f32(N) / max(length(cloud.sun.xz) / size.x, abs(cloud.sun.y) / size.y);
    var takes = 0.0;
    var lit = 0.0;
    var left = 0.0;
    for (var i = 0; i < N * N * N; i++) {
        let part = (vec3<f32>(vec3(i % N, i / N % N, i / (N * N))) + 0.5) / f32(N) - 0.5;
        let at = middle + part * size;
        takes += thickness_at(at.xz, at.y, size.x / f32(N));
        let before = left_of_sun(at + stretch * cloud.sun);
        let after = left_of_sun(at - stretch * cloud.sun);
        lit += before - after;
        left += 0.5 * (before + after);
    }
    lit = max(lit, 0.0) / (2.0 * stretch * goes_aside());
    textureStore(out_first, id, vec4(takes, lit, left, 0.0) / f32(N * N * N));
}

// 24 directions whose means are right for everything up to the seventh order (Hardin and Sloane 1996).
fn even_direction(i: u32) -> vec3<f32> {
    const A = vec3(0.866246818107820591, 0.422518653761111529, 0.266635401516704720);
    // Turned pairs of signs belong to turned axes.
    let axis = i / 8u;
    let signs = vec3(f32(i & 1u), f32((i >> 1u) & 1u), f32((i >> 2u) & 1u)) * 2.0 - 1.0;
    var v = A;
    if signs.x * signs.y * signs.z > 0.0 {
        v = v.yxz;
    }
    if axis == 1u {
        v = v.yzx;
    } else if axis == 2u {
        v = v.zxy;
    }
    return v * signs;
}

fn turned(v: vec3<f32>, which: u32) -> vec3<f32> {
    let a = 0.37 * f32(which);
    let b = 0.61 * f32(which);
    let u = vec3(v.x * cos(a) - v.y * sin(a), v.x * sin(a) + v.y * cos(a), v.z);
    return vec3(u.x, u.y * cos(b) - u.z * sin(b), u.y * sin(b) + u.z * cos(b));
}

// Light from all directions at a place: the sum of it, the sum of directions with their light, and the sums of products
// of their parts, less those of even light. These are the first three orders of spherical harmonics.
struct Around {
    first: vec4<f32>,
    squares: vec3<f32>,
    products: vec3<f32>,
}

fn add_ray(all: ptr<function, Around>, along: vec3<f32>, light: f32) {
    (*all).first += light * vec4(along, 1.0);
    (*all).squares += light * (along * along - 1.0 / 3.0);
    (*all).products += light * along.xxy * along.yzz;
}

fn sunlight_around(there: vec3<f32>) -> Around {
    return Around(
        textureSampleLevel(often_sun, repeated, there, 0.0),
        textureSampleLevel(often_sun_a, repeated, there, 0.0).xyz,
        textureSampleLevel(often_sun_b, repeated, there, 0.0).xyz,
    );
}

// How much of it drops send in a direction, for each steradian. Of light from the sky, the first two orders are enough.
fn sent_first(first: vec4<f32>, along: vec3<f32>) -> f32 {
    return first.w + 3.0 * cloud.lean.x * dot(first.xyz, along);
}

fn sent(all: Around, along: vec3<f32>) -> f32 {
    let second = dot(all.squares, along * along) + 2.0 * dot(all.products, along.xxy * along.yzz);
    return max(sent_first(all.first, along) + 7.5 * cloud.lean.y * second, 0.0) / (4.0 * PI);
}

fn sent_sky(first: vec4<f32>, along: vec3<f32>) -> f32 {
    return max(sent_first(first, along), 0.0) / (4.0 * PI);
}

// What a place on the grids sends towards a direction, once for the Sun and once for the sky, and how much light it takes
// in a metre.
struct Source {
    sun: Around,
    sky: vec4<f32>,
    takes: f32,
}

fn source_at(there: vec3<f32>) -> Source {
    let cell = textureSampleLevel(cells, repeated, there, 0.0);
    var sun = sunlight_around(there);
    add_ray(&sun, -cloud.sun, select(cell.z, min(cell.y / cell.x, 1.0), cell.x > 1e-7));
    return Source(sun, textureSampleLevel(often_sky, repeated, there, 0.0), cell.x);
}

fn sends(source: Source, along: vec3<f32>) -> vec2<f32> {
    return vec2(sent(source.sun, along), sent_sky(source.sky, along));
}

// How far light gets on a way with a depth, for that which doesn't get to its end: the mean, and the mean of the square.
fn gets_to(depth: f32) -> vec2<f32> {
    if depth < 0.2 {
        return vec2(0.5 - depth / 12.0, 1.0 / 3.0 - depth / 12.0);
    }
    let more = 1.0 / (exp(depth) - 1.0);
    return vec2(1.0 / depth - more, 2.0 / (depth * depth) - (1.0 + 2.0 / depth) * more);
}

// Light that was scattered often, once for each lux of the Sun, and once for a sky with a luminance of 1 above the clouds
// and nothing below. Each time adds one more order of scattering. In between, the light changes little, so every other
// cell is enough.
@compute @workgroup_size(4, 4, 4)
fn gather(@builtin(global_invocation_id) group_id: vec3<u32>) {
    let id = group_id + vec3(0u, 0u, cloud.first_row);
    let place = vec3<i32>(id);
    let old_sun = textureLoad(often_sun, place, 0);
    let old_sky = textureLoad(often_sky, place, 0);
    if ((id.x + id.y + id.z + cloud.turn) & 1u) == 1u {
        textureStore(out_first, id, old_sun);
        textureStore(out_second, id, old_sky);
        textureStore(out_sun_a, id, textureLoad(often_sun_a, place, 0));
        textureStore(out_sun_b, id, textureLoad(often_sun_b, place, 0));
        return;
    }
    let from_here = cell_middle(id);
    let wide = cloud.cell * select(1.0, COARSER, id.z >= u32(HIGH));
    // Cells that no cloud needs.
    let size = 1.5 / vec3(CELLS, CELLS, 2.0 * HIGH);
    let here = on_grid(from_here.xz, from_here.y);
    var any = 0.0;
    for (var i = 0u; i < 8u; i++) {
        let corner = vec3(f32(i & 1u), f32((i >> 1u) & 1u), f32(i >> 2u)) * 2.0 - 1.0;
        any += textureSampleLevel(cells, repeated, here + corner * size * 0.5, 0.0).x;
    }
    if any <= 0.0 {
        textureStore(out_first, id, vec4(0.0));
        textureStore(out_second, id, vec4(0.0));
        textureStore(out_sun_a, id, vec4(0.0));
        textureStore(out_sun_b, id, vec4(0.0));
        return;
    }
    let middle = source_at(here);
    var sun: Around;
    var sky = vec4(0.0);
    const DIRECTIONS = 48u;
    for (var i = 0u; i < DIRECTIONS; i++) {
        let along = turned(even_direction(i % 24u), i / 24u);
        // Cells are often flat, so rays that go up need shorter steps.
        let reach = 1.0 / max(length(along.xz) / wide, abs(along.y) * HIGH / cloud.top);
        var step = 0.6 * reach;
        // In deep clouds, light doesn't get out of its cell. Between two cells, a straight line would let it get too
        // far, so this is a parabola through three of them.
        let next = from_here + reach * along;
        let last = from_here - reach * along;
        let ahead = source_at(on_grid(next.xz, next.y));
        let depth = goes_aside() * mix(middle.takes, ahead.takes, 0.3) * step;
        let at_middle = sends(middle, -along);
        let at_next = sends(ahead, -along);
        let at_last = sends(source_at(on_grid(last.xz, last.y)), -along);
        let far = gets_to(depth) * vec2(0.6, 0.36);
        var left = exp(-depth);
        var light = (1.0 - left) * max(
            at_middle + 0.5 * far.x * (at_next - at_last) + 0.5 * far.y * (at_next + at_last - 2.0 * at_middle),
            vec2(0.0),
        );
        var t = step;
        for (var j = 0u; j < 17u; j++) {
            step *= 1.2;
            let at = from_here + along * (t + 0.5 * step);
            if at.y <= 0.0 || at.y >= cloud.top {
                break;
            }
            let source = source_at(on_grid(at.xz, at.y));
            if source.takes > 1e-7 {
                let passes = exp(-goes_aside() * source.takes * step);
                let more = sends(source, -along);
                light += left * (1.0 - passes) * more;
                left *= passes;
                if left < 0.02 {
                    // What is left comes from about here, too. Without it, each order would lose some light, and in
                    // deep clouds there are many.
                    light += left * more;
                    left = 0.0;
                    break;
                }
            }
            t += step;
        }
        if along.y > 0.0 {
            light.y += left;
        }
        light *= 4.0 * PI / f32(DIRECTIONS);
        add_ray(&sun, -along, light.x);
        sky += vec4(-along, 1.0) * light.y;
    }
    textureStore(out_first, id, sun.first);
    textureStore(out_second, id, sky);
    textureStore(out_sun_a, id, vec4(sun.squares, 0.0));
    textureStore(out_sun_b, id, vec4(sun.products, 0.0));
}

// Light that was scattered at most by small angles, but for one time: what is left of it after a depth, for each lux of
// the Sun. The part that was scattered only once is exact.
struct Folded {
    once: f32,
    row: f32,
}

fn folded(angle: f32) -> Folded {
    return Folded(glow_of(angle), min(sqrt(max(angle / PI, 0.0)) * (FOLD_ANGLES - 1.0), FOLD_ANGLES - 1.001));
}

fn glow_after(folded: Folded, depth: f32) -> f32 {
    let at = min(log(1.0 + depth) / log(1.0 + DEEPEST) * (FOLDS - 1.0), FOLDS - 1.001);
    let first = u32(ANGLES) + u32(at) * u32(FOLD_ANGLES) + u32(folded.row);
    let next = first + u32(FOLD_ANGLES);
    let more = mix(
        mix(drops[first], drops[first + 1u], fract(folded.row)),
        mix(drops[next], drops[next + 1u], fract(folded.row)),
        fract(at),
    );
    return max(folded.once * exp(-depth) + more * exp(-goes_aside() * depth), 0.0);
}

// Where the numbers of a picture begin: first its map of shadows, then half the sky.
fn picture_at() -> u32 {
    return cloud.slot * (SUN_SIDE * SUN_SIDE + DOME_SIDE * DOME_SIDE);
}

// How much sunlight gets below the clouds, for the fine and the coarse half of the map.
@compute @workgroup_size(8, 8)
fn make_shade(@builtin(global_invocation_id) id: vec3<u32>) {
    let fine = textureLoad(sunshine, id.xy, 0, 0).x;
    let coarse = textureLoad(sunshine, id.xy, LAYERS, 0).x;
    shown[picture_at() + id.y * SUN_SIDE + id.x] = vec2(pack2x16float(exp(-vec2(fine, coarse))), 0u);
}

// What one sees from the ground. For each lux of the Sun, for a sky with a luminance of 1 above the clouds, what is left
// of a wide light behind them, and how far away it is on average, where the bottom of the clouds is at 1.
fn march(along: vec3<f32>, wide: f32) -> vec4<f32> {
    if along.y <= 0.0 {
        return vec4(0.0, 0.0, 1.0, 1.0);
    }
    let start = reaches(along.y, 0.0);
    var t = start;
    let end = min(reaches(along.y, cloud.top), t + 200.0 * cloud.size);
    let fold = folded(angle_from(along, cloud.sun));
    // No cloud is closer than this for each unit that the plan is below its edge.
    let safe = min(0.045 * cloud.mean * cloud.size, 0.3 * cloud.tall);
    var depth = 0.0;
    // Light from the grids, and its weight.
    var even = vec3(0.0);
    var smeared = 1.0;
    var folds = 0.0;
    var far = 0.0;
    var step = 0.0;
    for (var i = 0u; i < 320u; i++) {
        if t >= end {
            break;
        }
        let fine = t * wide;
        let least = max(6.0, 2.0 * fine);
        let low = height_on(along.y, t);
        let over = plan_at(along.xz * t);
        let room = -inside(over, low) - roughness(low);
        if room > 0.0 {
            t += max(room * safe, least);
            continue;
        }
        // Inside, steps are as long as the light doesn't change much.
        let half = t + 0.5 * least;
        let some = thickness_at(along.xz * half, height_on(along.y, half), fine);
        if some <= 0.0 {
            t += least;
            continue;
        }
        step = clamp(0.25 / (goes_aside() * some), least, 8.0 * least);
        let middle = t + 0.5 * step;
        let q = along.xz * middle;
        let h = height_on(along.y, middle);
        var more = some;
        if step > least {
            more = 0.5 * (some + thickness_at(q, h, fine));
        }
        more *= step;
        folds += glow_after(fold, depth + 0.5 * more + depth_seen_to_sun(q, h, fine)) * more;
        // On the grids the edge of a cloud is a slope as wide as a cell, and its light comes from inside of it. So the
        // cloud on the grids says from how deep, and the one here how much of it covers what is behind.
        let there = on_grid(q, h);
        let passes = exp(-goes_aside() * textureSampleLevel(cells, repeated, there, 0.0).x * step);
        even += smeared * (1.0 - passes) * vec3(
            sent(sunlight_around(there), -along),
            sent_sky(textureSampleLevel(often_sky, repeated, there, 0.0), -along),
            1.0,
        );
        smeared *= passes;
        far += (exp(-goes_aside() * depth) - exp(-goes_aside() * (depth + more))) * middle;
        depth += more;
        t += step;
        if goes_aside() * depth > 6.0 {
            break;
        }
    }
    let left = exp(-goes_aside() * depth);
    let from_grids = even.xy / max(even.z, 1e-6) * (1.0 - left);
    let away = select(far / ((1.0 - left) * start), 1.0 + 0.3 * cloud.tall / cloud.high, left > 0.999);
    return vec4(from_grids.x + folds, from_grids.y, left, away);
}

@compute @workgroup_size(8, 8)
fn see(@builtin(global_invocation_id) id: vec3<u32>) {
    let pixel = vec2(id.x, id.y + cloud.first_row);
    if any(pixel >= vec2(DOME_SIDE)) {
        return;
    }
    let along = dome_direction((vec2<f32>(pixel) + 0.5) / f32(DOME_SIDE));
    let seen = march(along, sqrt(2.0 * PI) / f32(DOME_SIDE));
    let at = picture_at() + SUN_SIDE * SUN_SIDE + pixel.y * DOME_SIDE + pixel.x;
    shown[at] = vec2(pack2x16float(seen.xy), pack2x16float(seen.zw));
}
