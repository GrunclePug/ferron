// What a ray meets, and what it is made of. Group 1 has the world.

struct World {
    // One over the square of 64 wavelengths in micrometres, less that at which `bend` was measured.
    hues: array<vec4<f32>, 16>,
    // What is left of each band at these wavelengths.
    parts: array<vec4<f32>, 64>,
    // The Sun: its light on a surface that faces it, its direction, and its radius in radians.
    sun: vec4<f32>,
    sun_towards: vec3<f32>,
    sun_radius: f32,
    depths: u32,        // whether anything takes light from what goes through it, like water
    sky_side: u32,      // pixels on each side of the sky
    sheets: u32,        // whether there are sheets that light can go through on its way to a lamp
    shiners: u32,       // things that shine
    // The parts of light that fog takes away on a metre, and that it sends elsewhere.
    haze: vec4<f32>,
    haze_keeps: vec4<f32>,
    // Where it sends light: the mean cosines of both lobes, `alpha` of the second one, and its part.
    haze_lobes: vec4<f32>,
    haze_top: f32,      // up to there, it is the same everywhere
    haze_fade: f32,     // above, there is less by a factor of e for each time so many metres
    hazy: u32,          // whether there is fog or smoke
    everywhere: u32,    // whether there is fog
    // The same if light that nearly goes straight on counts as if it did.
    haze_soft: vec4<f32>,
    haze_soft_keeps: vec4<f32>,
    haze_soft_lobes: vec4<f32>,
    haze_soft_means: vec4<f32>,     // of the first three polynomials of Legendre of the cosine
    haze_soft_rest: vec4<f32>,      // and of all others: see `Split::rest`
    haze_ground: vec4<f32>,         // how bright the ground at the horizon is under it, over how the sky has it
    haze_bottom: f32,               // below that height, there is none
    pad_a: u32,
    pad_b: u32,
    pad_c: u32,
    // The same for smoke whose cells have 1. It is on a grid: rows of the matrix from the world to its cells, how many
    // there are along each side, and about how much is in the thickest ones, or 0 if there is no smoke.
    // First if light that nearly goes straight on counts as if it did, and then exactly.
    smoke_out: array<vec4<f32>, 2>,
    smoke_keeps: array<vec4<f32>, 2>,
    smoke_lobes: array<vec4<f32>, 2>,
    smoke_means: vec4<f32>,
    smoke_rest: vec4<f32>,
    smoke_x: vec4<f32>,
    smoke_y: vec4<f32>,
    smoke_z: vec4<f32>,
    smoke_cells: vec3<f32>,
    smoke_most: f32,
    smoke_half: vec3<u32>,      // cells at half the size
    smoke_volume: f32,          // cubic metres of one of those
    // The colours of black bodies, with a luminance of 1 cd/m²: see `shine_of_smoke`.
    fire: array<vec4<f32>, 32>,
}

struct Thing {
    // Rows of the matrices from the shape to the world, now and in the picture before.
    x: vec4<f32>,
    y: vec4<f32>,
    z: vec4<f32>,
    old_x: vec4<f32>,
    old_y: vec4<f32>,
    old_z: vec4<f32>,
    first_corner: u32,
    first_face: u32,
    matter: u32,
    old_corner: u32,    // the first one in the picture before, for shapes that bend
    shiner: u32,        // or NONE
    closed: u32,        // whether the shape has an inside, which nobody sees
    pad_a: u32,
    pad_b: u32,
}

struct Corner {
    at: vec3<f32>,
    normal: u32,
    place: vec2<f32>,
    tangent: u32,
    colour: u32,
}

struct Matter {
    colour: vec4<f32>,
    edge: vec4<f32>,
    deep: vec4<f32>,
    through: vec4<f32>,
    glow: vec4<f32>,
    fuzz: vec4<f32>,
    under: vec4<f32>,
    rough: f32,
    metal: f32,
    bend: f32,
    spread: f32,
    grain: f32,
    clear: f32,
    beam: f32,
    cut: f32,
    // Where each picture is.
    colours: u32,
    surface: u32,
    bumps: u32,
    glows: u32,
    thin: u32,
    fuzz_rough: f32,
    brushed: f32,
    brush_turn: f32,
    varnish: f32,
    varnish_rough: f32,
    film: f32,
    film_bend: f32,
    brush: u32,
    solid: u32,
    spreads: u32,
    films: u32,
}

@group(1) @binding(0) var<uniform> world: World;
@group(1) @binding(1) var<storage, read> things: array<Thing>;
@group(1) @binding(2) var<storage, read> corners: array<Corner>;
@group(1) @binding(3) var<storage, read> faces: array<u32>;
@group(1) @binding(4) var<storage, read> matters: array<Matter>;
@group(1) @binding(7) var smooth_picture: sampler;
@group(1) @binding(8) var colours_0: texture_2d_array<f32>;
@group(1) @binding(9) var colours_1: texture_2d_array<f32>;
@group(1) @binding(10) var colours_2: texture_2d_array<f32>;
@group(1) @binding(11) var colours_3: texture_2d_array<f32>;
@group(1) @binding(12) var colours_4: texture_2d_array<f32>;
@group(1) @binding(13) var pairs_0: texture_2d_array<f32>;
@group(1) @binding(14) var pairs_1: texture_2d_array<f32>;
@group(1) @binding(15) var pairs_2: texture_2d_array<f32>;
@group(1) @binding(16) var pairs_3: texture_2d_array<f32>;
@group(1) @binding(17) var pairs_4: texture_2d_array<f32>;
@group(1) @binding(18) var singles_0: texture_2d_array<f32>;
@group(1) @binding(19) var singles_1: texture_2d_array<f32>;
@group(1) @binding(20) var singles_2: texture_2d_array<f32>;
@group(1) @binding(21) var singles_3: texture_2d_array<f32>;
@group(1) @binding(22) var singles_4: texture_2d_array<f32>;

// Bits 20 and 21 of a picture, for one with only one number.
const SINGLES = 2u;

// Kinds of things for rays. Everything has one of them.
const SOLID = 1u;       // light can't get through
const SHEET = 2u;       // clear sheets, and those with holes
const CLEAR = 4u;       // glass and water, which bend light
const ALL_KINDS = 7u;
const LAMP = 8u;        // what shines, in addition

// A picture in bands. `wide` is how much of it the ray covers, as a power of two.
fn colour_at(picture: u32, place: vec2<f32>, wide: f32) -> Light {
    let layer = picture & 0xffffu;
    let size = picture >> 16u & 15u;
    let level = max(wide + 8.0 + f32(size), 0.0);
    switch size {
        case 0u: { return textureSampleLevel(colours_0, smooth_picture, place, layer, level).wxyz; }
        case 1u: { return textureSampleLevel(colours_1, smooth_picture, place, layer, level).wxyz; }
        case 2u: { return textureSampleLevel(colours_2, smooth_picture, place, layer, level).wxyz; }
        case 3u: { return textureSampleLevel(colours_3, smooth_picture, place, layer, level).wxyz; }
        default: { return textureSampleLevel(colours_4, smooth_picture, place, layer, level).wxyz; }
    }
}

// Pictures of two numbers and of one.
fn pair_at(picture: u32, place: vec2<f32>, wide: f32) -> vec2<f32> {
    let layer = picture & 0xffffu;
    let size = picture >> 16u & 15u;
    let level = max(wide + 8.0 + f32(size), 0.0);
    switch size {
        case 0u: { return textureSampleLevel(pairs_0, smooth_picture, place, layer, level).xy; }
        case 1u: { return textureSampleLevel(pairs_1, smooth_picture, place, layer, level).xy; }
        case 2u: { return textureSampleLevel(pairs_2, smooth_picture, place, layer, level).xy; }
        case 3u: { return textureSampleLevel(pairs_3, smooth_picture, place, layer, level).xy; }
        default: { return textureSampleLevel(pairs_4, smooth_picture, place, layer, level).xy; }
    }
}

fn single_at(picture: u32, place: vec2<f32>, wide: f32) -> f32 {
    let layer = picture & 0xffffu;
    let size = picture >> 16u & 15u;
    let level = max(wide + 8.0 + f32(size), 0.0);
    switch size {
        case 0u: { return textureSampleLevel(singles_0, smooth_picture, place, layer, level).x; }
        case 1u: { return textureSampleLevel(singles_1, smooth_picture, place, layer, level).x; }
        case 2u: { return textureSampleLevel(singles_2, smooth_picture, place, layer, level).x; }
        case 3u: { return textureSampleLevel(singles_3, smooth_picture, place, layer, level).x; }
        default: { return textureSampleLevel(singles_4, smooth_picture, place, layer, level).x; }
    }
}

// A place that a ray has met.
struct Spot {
    at: vec3<f32>,
    distance: f32,
    flat: vec3<f32>,    // the normal of the triangle, on the side of the ray
    front: bool,        // whether that is the front
    normal: vec3<f32>,  // the same with everything that bends it
    even: vec3<f32>,    // and without the bumps of a picture
    brush: vec3<f32>,   // where to a brush draws out the shine
    brushed: f32,       // and how much
    film: f32,          // thickness in nanometres, or 0
    solid: f32,         // the part of rays that meet it
    colour: Light,
    glow: Light,
    rough: f32,         // as the material has it
    metal: f32,
    clear: f32,
    matter: u32,
    thing: u32,
    part: u32,
    across: vec2<f32>,
    skin: f32,          // from `skin_of`
}

// The three corners of a triangle.
fn corners_of(thing: Thing, part: u32) -> vec3<u32> {
    let first = thing.first_face + 3u * part;
    return thing.first_corner + vec3(faces[first], faces[first + 1u], faces[first + 2u]);
}

// Its colour, from the 32 bits of `pack_colour` in `world.rs`.
fn colour_of(corner: Corner) -> Light {
    let root = unpack4x8unorm(corner.colour);
    return root * root;
}

fn turned(thing: Thing, v: vec3<f32>) -> vec3<f32> {
    return vec3(dot(thing.x.xyz, v), dot(thing.y.xyz, v), dot(thing.z.xyz, v));
}

fn placed(thing: Thing, v: vec3<f32>) -> vec3<f32> {
    return turned(thing, v) + vec3(thing.x.w, thing.y.w, thing.z.w);
}

fn placed_before(thing: Thing, v: vec3<f32>) -> vec3<f32> {
    let p = vec4(v, 1.0);
    return vec3(dot(thing.old_x, p), dot(thing.old_y, p), dot(thing.old_z, p));
}

// Where a spot is, by its triangle.
fn spot_now(spot: Spot) -> vec3<f32> {
    let thing = things[spot.thing];
    let i = corners_of(thing, spot.part);
    let share = vec3(1.0 - spot.across.x - spot.across.y, spot.across);
    return placed(thing, share.x * corners[i.x].at + share.y * corners[i.y].at + share.z * corners[i.z].at);
}

// Where a spot was in the picture before.
fn spot_before(spot: Spot) -> vec3<f32> {
    let thing = things[spot.thing];
    let i = corners_of(thing, spot.part) - thing.first_corner + thing.old_corner;
    let share = vec3(1.0 - spot.across.x - spot.across.y, spot.across);
    return placed_before(thing, share.x * corners[i.x].at + share.y * corners[i.y].at + share.z * corners[i.z].at);
}

// Look at what a ray has met. `cone` is how wide the ray is there.
fn look_at(met: Met, along: vec3<f32>, cone: f32) -> Spot {
    var spot: Spot;
    let thing = things[met.placed];
    let i = corners_of(thing, met.part);
    let a = corners[i.x];
    let b = corners[i.y];
    let c = corners[i.z];
    let share = vec3(1.0 - met.across.x - met.across.y, met.across);
    spot.distance = met.distance;
    spot.thing = met.placed;
    spot.part = met.part;
    spot.across = met.across;
    spot.matter = thing.matter;
    spot.at = placed(thing, share.x * a.at + share.y * b.at + share.z * c.at);
    // Normals are turned by the matrix of the cofactors. A mirror image keeps its front.
    let mirrored = select(1.0, -1.0, dot(thing.x.xyz, cross(thing.y.xyz, thing.z.xyz)) < 0.0);
    let side = turned(thing, b.at - a.at);
    let other = turned(thing, c.at - a.at);
    let across_triangle = cross(side, other);
    let double_area = length(across_triangle);
    spot.flat = across_triangle * (mirrored / max(double_area, 1e-30));
    spot.front = dot(spot.flat, along) < 0.0;
    spot.skin = skin_of(spot.at, spot.flat, placed(thing, a.at), side, other, vec3(thing.x.w, thing.y.w, thing.z.w));
    let inner = share.x * unpack_direction(a.normal) + share.y * unpack_direction(b.normal)
        + share.z * unpack_direction(c.normal);
    let cofactors = mat3x3(
        cross(thing.y.xyz, thing.z.xyz),
        cross(thing.z.xyz, thing.x.xyz),
        cross(thing.x.xyz, thing.y.xyz),
    );
    // Columns of WGSL are the rows here, so this multiplies by the matrix itself.
    spot.normal = normalize((inner * cofactors) * mirrored);

    let matter = matters[thing.matter];
    let place = share.x * a.place + share.y * b.place + share.z * c.place;
    let s = b.place - a.place;
    let o = c.place - a.place;
    // Ray cones (Akenine-Moeller and others 2021): how much of the picture the ray covers.
    let slope = max(abs(dot(spot.flat, along)), 0.05);
    let covered = abs(s.x * o.y - s.y * o.x) / max(double_area, 1e-30) * square(cone / slope);
    let wide = 0.5 * log2(max(covered, 1e-30));

    let whole = 0xffffffffu;
    spot.colour = matter.colour;
    if (a.colour & b.colour & c.colour) != whole {
        spot.colour *= share.x * colour_of(a) + share.y * colour_of(b) + share.z * colour_of(c);
    }
    if matter.colours != NONE {
        spot.colour *= colour_at(matter.colours, place, wide);
    }
    spot.glow = Light(0.0);
    if any(matter.glow > vec4(0.0)) && (spot.front || matter.thin == 1u) {
        spot.glow = matter.glow;
        if matter.glows != NONE {
            spot.glow *= colour_at(matter.glows, place, wide);
        }
        if matter.beam > 0.0 {
            spot.glow *= pow(abs(dot(spot.flat, along)), matter.beam);
        }
    }
    var solid = 1.0;
    spot.rough = matter.rough;
    spot.metal = matter.metal;
    spot.clear = matter.clear;
    if HAS_FILMS {
        spot.film = matter.film;
    }
    if matter.surface != NONE {
        if matter.surface >> 20u == SINGLES {
            spot.rough *= single_at(matter.surface, place, wide);
        } else {
            let numbers = pair_at(matter.surface, place, wide);
            spot.rough *= numbers.x;
            spot.metal *= numbers.y;
        }
        if HAS_FILMS && matter.films != NONE {
            spot.film *= single_at(matter.films, place, wide);
        }
    }
    if matter.solid != NONE {
        solid = single_at(matter.solid, place, wide);
    }
    spot.solid = select(select(1.0, 0.0, solid < matter.cut), -solid * matter.cut, matter.cut < 0.0);
    spot.even = spot.normal;
    let is_brushed = HAS_BRUSHED && matter.brushed > 0.0;
    if matter.bumps != NONE || is_brushed {
        let tangents = share.x * unpack_direction(a.tangent) + share.y * unpack_direction(b.tangent)
            + share.z * unpack_direction(c.tangent);
        let n = spot.normal;
        var x = turned(thing, tangents);
        x = normalize(x - n * dot(n, x));
        // This goes down in the picture.
        let y = cross(n, x) * select(1.0, -1.0, (a.tangent & 1u) == 1u) * mirrored;
        if matter.bumps != NONE {
            let local = pair_at(matter.bumps, place, wide) * 2.0 - 1.0;
            // Green goes up.
            spot.normal = normalize(x * local.x - y * local.y + n * sqrt(max(1.0 - dot(local, local), 1e-4)));
            // What is too small to see makes the surface rougher. Clear sheets don't get frosted: both of their
            // sides have the same bumps, so light goes straight on.
            let far = clamp(wide + 8.0 + f32(matter.bumps >> 16u & 15u), 0.0, 1.0);
            if far > 0.0 && !(matter.thin == 1u && matter.clear > 0.0) {
                let more = square(far * single_at(matter.spreads, place, wide));
                spot.rough = sqrt(sqrt(min(square(square(spot.rough)) + more, 1.0)));
            }
        }
        if is_brushed {
            var turn = vec2(cos(matter.brush_turn), sin(matter.brush_turn));
            spot.brushed = matter.brushed;
            if matter.brush != NONE {
                // This is as long as the brushing is strong.
                var way = pair_at(matter.brush, place, wide) * 2.0 - 1.0;
                let much = length(way);
                spot.brushed *= min(much, 1.0);
                way /= max(much, 1e-3);
                turn = vec2(turn.x * way.x - turn.y * way.y, turn.x * way.y + turn.y * way.x);
            }
            // If it isn't brushed here, any direction will do.
            spot.brush = turn.x * x - turn.y * y + 1e-4 * x;
        }
    }
    if !spot.front {
        spot.flat = -spot.flat;
        spot.normal = -spot.normal;
        spot.even = -spot.even;
    }
    spot.normal = facing_back(spot.normal, along);
    spot.even = facing_back(spot.even, along);
    return spot;
}

// Between the corners, a normal can point away from the ray although the triangle doesn't.
fn facing_back(normal: vec3<f32>, along: vec3<f32>) -> vec3<f32> {
    let facing = -dot(normal, along);
    return select(normal, normalize(normal - along * (0.02 - facing)), facing < 0.02);
}

// Whether a ray meets something that is only partly there. The same ray always finds the same.
fn is_there(spot: Spot, met: Met) -> bool {
    if spot.solid <= 0.0 || spot.solid >= 1.0 {
        return spot.solid > 0.0;
    }
    var dice = vec4(bitcast<vec2<u32>>(met.across), bitcast<u32>(met.distance), met.placed ^ (met.part << 12u));
    return roll(&dice).x < spot.solid;
}

// What a ray meets first, without what isn't solid there.
fn find(start: vec3<f32>, along: vec3<f32>, cone_start: f32, spread: f32) -> Spot {
    var spot: Spot;
    var from_here = 0.0;
    for (var i = 0u; i < 32u; i++) {
        let met = first_met_of(ALL_KINDS, start, along, from_here, FAR);
        if met.distance < 0.0 {
            break;
        }
        spot = look_at(met, along, cone_start + spread * met.distance);
        if is_there(spot, met) {
            return spot;
        }
        from_here = met.distance * 1.000001 + 1e-6;
    }
    spot.distance = -1.0;
    return spot;
}
