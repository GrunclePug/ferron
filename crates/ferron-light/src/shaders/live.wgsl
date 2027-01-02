// What all steps of the live light share: the settings, what each pixel sees, and the cells.
//
// Photons can only land somewhere if there is a place that keeps them. The surfaces are cut into cells,
// larger ones further away, and a cell exists only while some pixel wants to know how much light falls
// on it. It belongs to a thing and moves with it.

struct Live {
    eye: vec3<f32>,
    frame: u32,
    right: vec3<f32>,       // to the edge of the picture
    width: u32,
    up: vec3<f32>,
    height: u32,
    ahead: vec3<f32>,
    spread: f32,            // width of a pixel at a distance of 1
    old_eye: vec3<f32>,
    seed: u32,
    old_right: vec3<f32>,
    paths: u32,             // of photons in each picture
    old_up: vec3<f32>,
    bins: u32,              // in `plan`
    old_ahead: vec3<f32>,
    shiners: u32,           // that have bins
    sun_right: vec3<f32>,
    coarse: f32,            // size of cells at a distance of 1
    sun_up: vec3<f32>,
    fine: f32,
    middle: vec3<f32>,      // of a ball around the world
    radius: f32,
    jitter: vec2<f32>,
    unit: f32,              // lumens for each 1 that photons add to a cell
    buckets: u32,           // less one
    lamps_share: f32,       // of the photons that don't follow what is known
    sun_part: f32,
    lamps_sum: f32,
    learned: f32,           // share of those that do
    most: f32,              // pictures that cells remember
    sky: u32,               // whether there is light from it
    caustics: u32,          // whether anything bends light
    cut: u32,               // what has changed: some of the following
    white: f32,             // the luminance that looks white
    any_quick: u32,         // whether lamps move or flicker (1), and whether other things move (2)
    sun_quick: u32,         // the same as `quick` of a lamp, for the Sun
    sunny: f32,             // the part of the light in far haze that comes from the Sun
    sun_most: vec4<f32>,
    sun_now: vec4<f32>,
    sun_was: vec4<f32>,
    fire: u32,              // whether there is one, which has the last bins
    fire_quick: u32,        // the same as `quick` of a lamp, for that
    fire_was: f32,          // 1 if it burned in the picture before, or 0
    arrived: u32,           // the picture in which the eye jumped here, or the sky became another one
    since: array<Since, AGO>,   // one picture ago, two pictures ago and so on
}

// How much brighter the sky and the Sun are than in a picture before.
struct Since {
    sky: f32,
    sun: f32,
    photons: f32,           // the Sun for its photons: 1 while they bring what it had before, too
    stays: f32,             // how much what cells knew then about the sky still counts
}
// Nothing remembers a cell for longer that no picture wants.
const AGO = 128u;

// Lamps that rest have another light, the sky has, or a lamp is gone.
const LAMPS_CHANGED = 1u;
const SKY_CHANGED = 2u;
const LAMP_GONE = 4u;


// What a pixel sees. A graphics card spends more time on moving such numbers than on using them, so light is packed by
// `pack_light` and directions by `pack_direction`, and what a ray finds is in a buffer of its own.
struct Pixel {
    across: vec2<f32>,
    thing: u32,             // or NONE
    part: u32,
    along: u32,
    cone: f32,
    left: vec2<u32>,        // of the light from there on its way to the eye
    light: vec2<u32>,       // that is known already
    inside: u32,            // the clear matter that the eye sees it through at last, or NONE
    lesson: u32,            // for whom the ray is one: see `lesson_of`
    fine: u32,              // the cell for light that glass and mirrors bring together
    wide: u32,              // and a larger one around it
    worth: vec2<u32>,       // what a guide learns from the light of the ray
}

// What the eye has found in each pixel. After those comes how much light came to blocks of 8x8 pixels through panes and off
// them, in `way` and `glints`.
struct Pane {
    way: f32,               // 1 if one sees something through a pane, -1 if it is what the pane mirrors, and 0 without one
    glints: f32,            // how bright all lamps are together that the look for those in the pane found
    sure: f32,              // how bright the light is that the eye finds there in every picture, such as that of a lamp
    moved: u32,             // how everything else than images moved on the picture, as two `f16`
    mirror: vec4<u32>,      // the mirror that made an image: its thing and triangle, where on that, and its normal
    shown: vec4<u32>,       // what it shows, in the same way, or NONE for the sky, and how far that is from it, as bits
    kind: u32,              // which kind of mirror it is, or NO_MIRROR if the two above and below don't count
    deep: f32,              // what `motion_out` has to say about metal besides its motion
    deeper: f32,
}

const NO_MIRROR = 0u;
const A_PANE = 1u;
const A_METAL = 2u;

@group(2) @binding(29) var<storage, read_write> panes: array<Pane>;
const PANE = 8u;

fn pane_tiles() -> vec2<u32> {
    return (vec2(live.width, live.height) + PANE - 1u) / PANE;
}

// What the ray from there has found.
struct Found {
    ray: vec2<u32>,         // light that it found itself
    share: vec2<u32>,       // of the light on a cell
    mirrored: vec2<u32>,    // share of the light on the last ones
    cell: u32,
    plain: u32,             // the same without a random step to the side
    mirrored_fine: u32,     // like those of `Pixel`, for what a smooth surface shows
    mirrored_wide: u32,
    spot: u32,              // where the ray ended first, by `spot_name`
}

const NOTHING_FOUND = Found(vec2(0u), vec2(0u), vec2(0u), NONE, NONE, NONE, NONE, 0u);

// Four numbers from 0 on with 14 bits each and a common power of two. `frexp` and `ldexp` would do the same, but the
// rays of a picture would take a quarter longer.
fn pack_light(light: Light) -> vec2<u32> {
    let v = select(vec4(0.0), min(light, vec4(1e30)), light > vec4(0.0));
    let most = max(max(v.x, v.y), max(v.z, v.w));
    if most < 1e-30 {
        return vec2(0u);
    }
    // The power of two that is just larger, plus 126.
    let power = bitcast<u32>(most) >> 23u;
    let scale = bitcast<f32>((14u + 126u + 127u - power) << 23u);
    let parts = min(vec4<u32>(v * scale + 0.5), vec4(16383u));
    return vec2(parts.x | parts.y << 14u | power << 28u, parts.z | parts.w << 14u | (power >> 4u) << 28u);
}

fn unpack_light(bits: vec2<u32>) -> Light {
    let parts = vec4<f32>(vec4(bits.x, bits.x >> 14u, bits.y, bits.y >> 14u) & vec4(16383u));
    let power = bits.x >> 28u | (bits.y >> 28u) << 4u;
    // Nothing has a power of 0.
    return parts * bitcast<f32>(max(power, 14u) - 13u << 23u);
}

// What the steps need of a cell that look for one, close together: most of their time goes into waiting for memory.
struct Cell {
    wants: atomic<u32>,     // how much this picture needs it
    // The lines of `live_walls.wgsl` that all know, from the picture before. In the air, the last picture in which light
    // came there that glass or mirrors bent.
    lines: u32,
    light: vec2<u32>,       // all light on it, by `pack_light`
    anchor: atomic<u32>,    // the largest `anchor` of those that wanted this one
    mean: u32,              // the mean direction that its light comes from, on a surface
    last: u32,              // the picture that wanted it
    // For how many pictures in a row it may rest, some of the following, and from WAITED on, for how many it did, whose
    // light is still in `catches`.
    rest: u32,
}

const IS_BEYOND = 4u;       // the part of a cell on a surface beyond its lines
const IS_SOUND = 8u;        // there is enough surface in it to believe it
const IS_SURE = 16u;        // enough photons have come, or none that could change much
const WAITED = 32u;

// What photons bring to a cell.
struct Catch {
    // Lumens on it in this picture and those for which it rested, in steps of `unit_of`: from lamps that rest, from those
    // that move or flicker, and from the first ones as they were in the picture before. In a picture without LAMPS_CHANGED,
    // the first number of the last ones is all light of the Sun among the first ones.
    light: array<atomic<u32>, 4>,
    quick: array<atomic<u32>, 4>,
    was: array<atomic<u32>, 4>,
    hits: atomic<u32>,      // photons, and maybe FROM_MOVING
    heaviest: atomic<u32>,  // the most lumens that one of them brought, as the bits of an f32
    towards: array<atomic<i32>, 3>, // where light came from that glass and mirrors sent, times its lumens
    orders: array<atomic<i32>, 2>,  // the same for `orders` of `Note`
    usual: f32,             // the luminous flux of a picture
    unit: f32,              // see `unit_of`
    // What other cells share of what their rays to the sky brought, in the same steps, and how much of that is from the Sun.
    sky: array<atomic<u32>, 4>,
    sky_sunny: atomic<u32>,
}

// Which cell a place belongs to.
struct Where {
    at: vec3<i32>,
    code: u32,              // power of two of its size, side of the thing, and kind of cell
    thing: u32,
    anchor: u32,            // the place in the cell, or on the other side of a wall, the lines of the cell
}

// What a cell remembers. `light` and `area` are sums over `frames` pictures. In the air, there are lumens
// times metres instead of lumens, and cubic metres instead of square ones.
struct Note {
    light: vec4<f32>,       // lumens on it, from lamps that rest
    quick: vec4<f32>,       // lux, from the others
    sky: vec4<f32>,         // lux, over `rays`
    // On a surface, the bits of the mean before this picture, for other cells, or below 0. In the air, the third order
    // of `From`.
    sky_shown: vec4<u32>,
    at: vec3<i32>,
    code: u32,
    towards: vec3<f32>,     // where the light comes from, times its lumens, of all lamps
    brought: f32,           // the same lumens
    thing: u32,             // or NONE in the air
    quick_mean: f32,        // the luminance of `quick`, on average over the last 32 pictures or so
    area: f32,
    frames: f32,
    rays: f32,
    quick_light: f32,       // the same for the last few pictures, as luminous flux
    probes: f32,            // rays that measured the area
    noise: f32,
    hits: f32,              // photons, over `frames`
    heaviest: f32,          // the most that one of them brought, faded like `light`
    quiet: f32,             // pictures since the last one
    moving: f32,            // pictures since something that moves sent light here, or below 0 if nothing did
    // In the air: `From` for the light of the sky, and how much of each band comes from the main direction. On a surface,
    // the second one has the lines of `live_walls.wgsl`.
    sky_from: vec4<u32>,
    shares: u32,
    anchor: u32,            // a place that belongs to the cell
    // In the air, the second and third polynomial of Legendre around the main direction, times lumens as `towards`.
    // On a surface, the first one has the lumens that came by shine of SHARP or more. Those aren't in `towards`.
    orders: vec2<f32>,
    // The parts of `sky` and of `light` that come from the Sun.
    sunny: vec2<f32>,
    heaviest_ray: f32,      // the most that one ray brought, faded like `sky`
    alike: f32,             // how many photons were about as heavy as the heaviest one
}

const FROM_MOVING = 0x80000000u;

fn moves(thing: Thing) -> bool {
    return any(thing.x != thing.old_x) || any(thing.y != thing.old_y) || any(thing.z != thing.old_z)
        || thing.old_corner != thing.first_corner;
}

@group(2) @binding(0) var<uniform> live: Live;
@group(2) @binding(1) var<storage, read_write> pixels: array<Pixel>;
@group(2) @binding(2) var<storage, read_write> cells: array<Cell>;
@group(2) @binding(27) var<storage, read_write> catches: array<Catch>;
@group(2) @binding(3) var<storage, read_write> notes: array<Note>;
// The number of cells that are wanted, then the cells. After them, how many are in use, and for how many
// pictures they stay if nothing wants them.
@group(2) @binding(4) var<storage, read_write> wanted: array<atomic<u32>>;
@group(2) @binding(5) var<storage, read_write> plan: array<u32>;
@group(2) @binding(6) var<storage, read_write> scores: array<atomic<u32>>;
@group(2) @binding(7) var<storage, read_write> known: array<f32>;
// The key of each cell, or 0 if it is free. They are apart from the cells because each look for one reads many. After
// them, for each bucket, how many cells that belong into it found no room, then the keys of guides, and then those of
// guides that want a place.
@group(2) @binding(21) var<storage, read_write> keys: array<atomic<u32>>;
// The same from before the picture, or after `gather` with those that it made. A look at `keys` takes much longer,
// because it has to wait for what all other threads do there.
@group(2) @binding(26) var<storage, read> old_keys: array<vec4<u32>>;

const SLOTS = 8u;
// Where the grid of cells begins, in cells. Walls and floors are at round numbers, and shouldn't be on
// the border between two.
const GRID = vec3(0.3819660, 0.2763932, 0.4270510);
// For pixels, the shine of smoother things than this counts as a mirror. For rougher ones, they look for lamps.
const SHARP = 0.3;
// Photons follow the shine of smoother things than this from the lamps to where it falls. For what a matte surface sees,
// rougher shine is as good as matte.
const EVEN = 0.5;
const HAZY = 0.15;

fn hash(p: vec4<u32>) -> vec4<u32> {
    var v = p * 1664525u + 1013904223u;
    v.x += v.y * v.w;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v.w += v.y * v.z;
    v ^= v >> vec4(16u);
    v.x += v.y * v.w;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v.w += v.y * v.z;
    return v;
}

fn columns(thing: Thing) -> mat3x3<f32> {
    return mat3x3(
        vec3(thing.x.x, thing.y.x, thing.z.x),
        vec3(thing.x.y, thing.y.y, thing.z.y),
        vec3(thing.x.z, thing.y.z, thing.z.z),
    );
}

fn size_of(code: u32) -> f32 {
    return exp2(f32(code & 0xffu) - 64.0);
}

// Kinds of cells: for light that glass and mirrors bring together, and for the backs of surfaces. A
// sheet of paper that is a thin block has both backs and fronts in the same place.
const FINE = 0x1000u;
const BACK = 0x2000u;
// Larger ones of the first kind, for places where few photons fall.
const WIDE = 0x4000u;
const WIDE_LARGER = 3;
// Not on a surface, but in haze. They are larger, by powers of two, and those for light that glass and
// mirrors bring together are smaller than the wide ones by less, so that as many photons reach them.
const AIR = 0x8000u;
const AIR_LARGER = 2;
const WIDE_LARGER_IN_AIR = 2;

fn is_in_air(code: u32) -> bool {
    return HAS_HAZE && (code & AIR) != 0u;
}

// The area of a cell, or its volume.
fn extent_of(code: u32) -> f32 {
    let size = size_of(code);
    return size * size * select(1.0, size, is_in_air(code));
}

// The step in which a cell adds up lumens: a small part of what makes it look white, or of what it usually gets. A lamp in
// a small shade or the Sun on a wide field bring so much that whole numbers of one size for all cells ran over.
fn unit_for(code: u32, usual: f32) -> f32 {
    return max(extent_of(code) * live.white * 0x1p-12, usual * 0x1p-20);
}

fn unit_of(c: u32) -> f32 {
    let unit = catches[c].unit;
    if unit > 0.0 {
        return unit;
    }
    // It is new.
    return unit_for(notes[c].code, 0.0);
}

// What is in water or glass has cells of its own: along the edge of a pool, it is bright on one side and dark
// on the other.
const WET = 0x10000u;

// Where a wall or a window pane goes through a cell on a surface, each side has its own: see `live_walls.wgsl`.
const TURN = 0x800u;

fn face_of(front: bool) -> u32 {
    return select(BACK, 0u, front);
}

// `clear_around` only looks for clear matter if some of it takes light.
fn kind_of(front: bool, inside: vec2<u32>) -> u32 {
    return face_of(front) | select(WET, 0u, inside.x == NONE || world.depths == 0u);
}

// The size of cells there on surfaces, as a power of two, as `Where.code` has it.
fn level_at(at: vec3<f32>, kind: u32, larger: i32) -> u32 {
    let is_fine = (kind & FINE) != 0u;
    let size = max(distance(at, live.eye) * select(live.coarse, live.fine, is_fine),
        select(0.01, 0.002, is_fine));
    let more = larger + select(0, WIDE_LARGER, (kind & WIDE) != 0u);
    return u32(clamp(i32(ceil(log2(size))) + more, -60, 60) + 64);
}

fn size_at(at: vec3<f32>, kind: u32, larger: i32) -> f32 {
    return size_of(level_at(at, kind, larger));
}

// The cell of a place in the world on the side of a surface with the normal `flat`.
fn where_is(number: u32, at: vec3<f32>, flat: vec3<f32>, kind: u32, larger: i32) -> Where {
    let thing = things[number];
    let c = columns(thing);
    let long = vec3(length(c[0]), length(c[1]), length(c[2]));
    let p = at - vec3(thing.x.w, thing.y.w, thing.z.w);
    let c12 = cross(c[1], c[2]);
    let c20 = cross(c[2], c[0]);
    let c01 = cross(c[0], c[1]);
    // In metres along the three directions of the shape.
    let own = vec3(dot(c12, p), dot(c20, p), dot(c01, p)) * long / dot(c[0], c12);
    let facing = (flat * c) / long;
    let a = abs(facing);
    var side = 0u;
    if a.y > a.x && a.y >= a.z { side = 1u; }
    if a.z > a.x && a.z > a.y { side = 2u; }
    if facing[side] < 0.0 { side += 3u; }
    let level = level_at(at, kind, larger);
    let code = level | side << 8u | kind;
    let place = own / size_of(level) + GRID;
    return Where(vec3<i32>(floor(place)), code, number, anchor_bits(place));
}

fn anchor_bits(place: vec3<f32>) -> u32 {
    let part = vec3<u32>(clamp(fract(place) * 1024.0, vec3(0.0), vec3(1023.0)));
    return 0x80000000u | part.x | part.y << 10u | part.z << 20u;
}

// Where a cell is in the table, and its key. In the air, eight next to each other share a place, so that pixels next to
// each other read the same memory. On surfaces that fills some places too much.
fn hash_of(w: Where) -> vec2<u32> {
    let near = select(vec3(0u), vec3(1u), (w.code & AIR) != 0u);
    let h = hash(vec4(bitcast<vec3<u32>>(w.at >> near), w.code ^ w.thing * 0x20000u ^ w.thing >> 15u));
    let low = vec3<u32>(w.at) & near;
    return vec2((h.x & live.buckets) * SLOTS, (h.y + (low.x | low.y << 1u | low.z << 2u) * 0x9e3779b1u) | 1u);
}

// The place in `keys` that counts those of a bucket that are elsewhere.
fn away_from(bucket: u32) -> u32 {
    return (live.buckets + 1u) * SLOTS + bucket / SLOTS;
}

// Where cells go that find no room in their first bucket. One that finds none in any is left out, and which one that is
// would be another one in each run. With 4, that happened to one in 25,000 where a table was 40% full.
const BUCKETS = 16u;

// More rounds than any thread gets to, for loops that go on until all work is done. Because they count, `ferron-gpu` can
// show that they end, and `wgpu` needn't watch them.
const ROUNDS = 0xffffffffu;

fn other_bucket(h: vec2<u32>, i: u32) -> u32 {
    return ((h.x / SLOTS + i * (h.y >> 7u | 1u)) & live.buckets) * SLOTS;
}

// Which of four pairs of numbers are the same, as bits.
fn same_of(four: vec4<u32>, wanted: u32) -> u32 {
    return dot(select(vec4(0u), vec4(1u, 2u, 4u, 8u), four == vec4(wanted)), vec4(1u));
}

// The number of a cell, or NONE. Those that this picture makes can't be found before `gather` is done, but they don't
// know any light yet.
fn seek(w: Where) -> u32 {
    return seek_hash(hash_of(w));
}

fn seek_hash(h: vec2<u32>) -> u32 {
    var bucket = h.x;
    for (var j = 1u; j < BUCKETS + 1u; j++) {
        let low = old_keys[bucket / 4u];
        let high = old_keys[bucket / 4u + 1u];
        let there = firstTrailingBit(same_of(low, h.y) | same_of(high, h.y) << 4u);
        if there < SLOTS {
            return bucket + there;
        }
        if j == 1u {
            let away = away_from(h.x);
            if old_keys[away / 4u][away % 4u] == 0u {
                return NONE;
            }
        }
        bucket = other_bucket(h, j);
    }
    return NONE;
}

// The same for a cell that this picture wants. It gets made if there is none.
fn touch(w: Where, wants: u32) -> u32 {
    let h = hash_of(w);
    return claim(w, h, seek_hash(h), wants);
}

fn want(c: u32, wants: u32) {
    if atomicAdd(&cells[c].wants, wants) == 0u {
        atomicStore(&wanted[1u + atomicAdd(&wanted[0], 1u)], c);
    }
}

fn anchor_at(c: u32, anchor: u32) {
    // To look first is much faster where many pixels want the same one.
    if atomicLoad(&cells[c].anchor) < anchor {
        atomicMax(&cells[c].anchor, anchor);
    }
}

// The same if its hash is known, and its number if it is an old one.
fn claim(w: Where, h: vec2<u32>, old: u32, wants: u32) -> u32 {
    if old != NONE {
        want(old, wants);
        // Others know where they begin.
        if (w.code & (AIR | TURN)) == TURN {
            anchor_at(old, w.anchor);
        }
        return old;
    }
    var c = h.x;
    for (var i = 0u; i < BUCKETS * SLOTS; i++) {
        if i > 0u && i % SLOTS == 0u {
            c = other_bucket(h, i / SLOTS);
        }
        var key = atomicLoad(&keys[c]);
        for (var again = 0u; again < 8u; again++) {
            if key != 0u {
                break;
            }
            let tried = atomicCompareExchangeWeak(&keys[c], 0u, h.y);
            key = tried.old_value;
            if tried.exchanged {
                var note: Note;
                note.at = w.at;
                note.code = w.code;
                note.thing = w.thing;
                note.sky_shown = bitcast<vec4<u32>>(vec4(-1.0));
                note.moving = -1.0;
                notes[c] = note;
                cells[c].last = live.frame;
                key = h.y;
                if i >= SLOTS {
                    atomicAdd(&keys[away_from(h.x)], 1u);
                }
            }
        }
        if key == h.y {
            want(c, wants);
            anchor_at(c, w.anchor);
            return c;
        }
        c++;
    }
    return NONE;
}

// Light on a cell in lux from lamps that rest.
fn light_at_rest(c: u32) -> Light {
    let note = &notes[c];
    let area = max((*note).area, 0.02 * extent_of((*note).code) * (*note).frames);
    return select(Light(0.0), (*note).light / area, (*note).frames > 0.0);
}

// All light on a cell.
fn light_on(c: u32) -> Light {
    if c == NONE {
        return Light(0.0);
    }
    return unpack_light(cells[c].light);
}

fn all_of(light: Light) -> f32 {
    return light.x + light.y + light.z + light.w;
}

// How many photons as heavy as the heaviest one would bring all light that a cell gets in a picture.
fn equal_photons(c: u32) -> f32 {
    let note = &notes[c];
    let all = all_of((*note).light + (*note).quick * (*note).area);
    return min(all / max((*note).heaviest, 1e-20), (*note).hits) / max((*note).frames, 1.0);
}

// For lamps that move or flicker, a cell only remembers three pictures. Where few photons come in that time, or one brings
// more than all others together, it would be a bright spot that comes and goes. So this says how much of that light a cell
// shows at once. The rest counts as that of a lamp that rests, by its mean over many pictures.
fn at_once(equal: f32) -> f32 {
    return smoothstep(1.0, 3.0, 3.0 * equal);
}

// How much a small cell counts of the light that glass and mirrors bring together: as much as it should
// have photons. The larger one around it counts for the rest. All small ones in that count the same, so
// that no light gets lost. Where one photon brought more than all others together, there are too few,
// however many: what counts is how many as heavy as that one would bring the same light. The second
// number is for lamps that move or flicker, for which the memory is three pictures long, or one if the light
// won't be there any more in the next. The third one is how much of that light of the small cell to show.
fn small_share(fine: u32, wide: u32) -> vec3<f32> {
    const ENOUGH = 10.0;
    if wide == NONE {
        return vec3(1.0);
    }
    if fine == NONE {
        return vec3(0.0);
    }
    let equal = equal_photons(wide);
    let part = exp2(-2.0 * f32(WIDE_LARGER)) * equal;
    let known = part * notes[fine].frames;
    let few = part * select(3.0, 1.0, notes[wide].moving >= 0.0);
    let share = few / (few + ENOUGH);
    return vec3(known / (known + ENOUGH), share, share * at_once(equal));
}

// Whether small cells in a large one would ever get enough photons to count for more than a little. Most surfaces and
// most of the air get no such light at all, and don't need any small ones.
fn fills_small(wide: u32) -> bool {
    const LEAST = 0.5;
    if wide == NONE {
        return false;
    }
    let part = exp2(-2.0 * f32(WIDE_LARGER)) * equal_photons(wide);
    return part * live.most > LEAST || any(notes[wide].quick > vec4(0.0)) && part * 3.0 > LEAST;
}

// How much to believe a large cell: all of it from a few photons on (in the spirit of Zirr and others 2018). A single one
// would be a bright spot that comes and goes, so of its light only so much counts that nobody would notice.
fn trust(c: u32) -> f32 {
    if c == NONE {
        return 0.0;
    }
    let hidden = NOT_NOTICED * PI * live.white / max(all_of(light_at_rest(c)), 1e-20);
    return max(trust_in_shine(c), min(hidden, 1.0));
}

// The same for what something smooth shows of it. There, a single photon from behind a window was a glint on a painted wall.
fn trust_in_shine(c: u32) -> f32 {
    return smoothstep(1.0, TRUSTED, equal_photons(c) * max(notes[c].frames, 1.0));
}
const TRUSTED = 6.0;
const NOT_NOTICED = 0.04; // times what looks white, on something white

// The part to show of `all` light of a cell if the heaviest photons or rays, so many that were `alike`, brought `heaviest` each:
// no more than `most` of theirs, unless there are enough of them.
fn believed_of(all: f32, heaviest: f32, alike: f32, most: f32) -> f32 {
    // Glass parts colours, so some of it may have gone elsewhere.
    let heavy = min(alike * heaviest, all);
    let kept = max(smoothstep(1.0, TRUSTED, all / max(heaviest, 1e-20)) * heavy, most);
    return 1.0 - saturate((heavy - kept) / all);
}

// The part of a small cell's light to show. Where it is much brighter than the large one around it, a focus
// does that, with many photons, or one heavy photon by chance.
fn sharp(fine: u32, wide: u32) -> f32 {
    let own = all_of(light_at_rest(fine));
    let around = 2.0 * all_of(light_at_rest(wide));
    if wide == NONE || own <= around {
        return 1.0;
    }
    return mix(around / own, 1.0, trust(fine));
}

// That light in lux.
fn bent_light_on(fine: u32, wide: u32) -> Light {
    let share = small_share(fine, wide);
    var light = Light(0.0);
    if any(share > vec3(0.0)) && fine != NONE {
        light += share.x * sharp(fine, wide) * light_at_rest(fine) + share.z * notes[fine].quick;
    }
    if any(share < vec3(1.0)) {
        light += (1.0 - share.x) * trust(wide) * light_at_rest(wide) + (1.0 - share.y) * notes[wide].quick;
    }
    return light;
}

// And what a surface sends to the eye of it.
fn bent_light_from(look: Look, fine: u32, wide: u32) -> Light {
    let share = small_share(fine, wide);
    var light = Light(0.0);
    if any(share > vec3(0.0)) && fine != NONE {
        let worth = bent_worth(look, fine, true);
        light += (share.x * sharp(fine, wide) * light_at_rest(fine) + share.z * notes[fine].quick)
            * (worth.matte + worth.shine + worth.coat);
    }
    if any(share < vec3(1.0)) {
        let worth = bent_worth(look, wide, true);
        let shine = worth.shine + worth.coat;
        light += (1.0 - share.x) * (trust(wide) * worth.matte + trust_in_shine(wide) * shine) * light_at_rest(wide)
            + (1.0 - share.y) * (worth.matte + shine) * notes[wide].quick;
    }
    return light;
}

// What a surface sends to the eye of each lux that glass and mirrors bring to a cell. The cell knows from
// where that comes on average, and how much the directions differ. That difference makes the shine wider,
// as if the surface was rougher.
struct Worth {
    matte: Light,
    shine: Light,       // nothing for smooth surfaces, whose rays find such light
    coat: Light,        // the same for varnish
}

// Rays that leave the shine of what the eye sees look for lamps on rough shiny things themselves, because one mean
// direction can't say what it shows of those. So `finds` leaves out that part.
fn bent_worth(look: Look, c: u32, finds: bool) -> Worth {
    var worth: Worth;
    worth.matte = dull(look);
    let hazy = is_hazy(look);
    let hazy_coat = is_coat_hazy(look);
    if hazy {
        worth.shine = look.kept / PI;
    }
    if hazy_coat {
        worth.coat = Light(look.coat.kept / PI);
    }
    if c == NONE {
        return worth;
    }
    let brought = max(notes[c].brought, 1e-20);
    let shown = select(1.0, saturate(1.0 - notes[c].orders.x / brought), finds);
    worth.shine *= shown;
    worth.coat *= shown;
    let sum = length(notes[c].towards);
    if sum < 0.05 * brought {
        return worth;
    }
    let along = notes[c].towards / sum;
    let straight = max(dot(look.flat, along), 0.05);
    worth.matte = mix(worth.matte, dull_of(look, along).light / straight, min(sum / brought, 1.0));
    if hazy || hazy_coat {
        // The sharpness of a von Mises-Fisher distribution with this mean (Banerjee and others 2005). A
        // facet turns half as much as the light.
        // One photon has one direction, and that says nothing about how sharp the light is: a wet road made a bright spot of it.
        let equal = equal_photons(c) * max(notes[c].frames, 1.0);
        let same = min(sum / max(shown * brought, 1e-20), min(equal / (equal + 1.0), 0.99999));
        let sharp = same * (3.0 - same * same) / (1.0 - same * same);
        let parts = shines_of(wider(look, 0.5 / sharp), along);
        if hazy {
            worth.shine = shown * parts.shine / straight;
        }
        if hazy_coat {
            worth.coat = shown * parts.coat / straight;
        }
    }
    return worth;
}

// The same surface with rougher shine. `more` adds to the squares of its alphas.
fn wider(look: Look, more: f32) -> Look {
    var wide = look;
    wide.alpha = min(sqrt(look.alpha * look.alpha + more), 1.0);
    wide.along = min(sqrt(look.along * look.along + more), 1.0);
    wide.stretch = square(wide.along) - square(wide.alpha);
    wide.squeeze = square(wide.alpha / wide.along) - 1.0;
    wide.coat.alpha = min(sqrt(look.coat.alpha * look.coat.alpha + more), 1.0);
    return wide;
}

// The same for all other light, of which the matte part is left. Rough surfaces like wood and stone send more
// of it back to where it came from. A cell knows the mean of the directions. That gets split into light
// from one direction, like the Sun, and light from everywhere, whose mean is 2/3 of the normal.
fn worth_there(look: Look, c: u32) -> Light {
    if c == NONE {
        return dull(look);
    }
    return worth_from(look, unpack4x8snorm(cells[c].mean).xyz);
}

fn worth_from(look: Look, mean: vec3<f32>) -> Light {
    if look.grain <= 0.0 {
        return dull(look);
    }
    var along = mean;
    var one = 0.0;
    for (var i = 0u; i < 2u; i++) {
        let far = length(along);
        if far < 1e-3 {
            return dull(look);
        }
        along /= far;
        // |one * along + (1 - one) * 2/3 * flat| is the length of the mean.
        let straight = dot(look.flat, along);
        let a = 13.0 / 9.0 - 4.0 / 3.0 * straight;
        let b = 2.0 / 3.0 * straight - 4.0 / 9.0;
        one = saturate((sqrt(max(b * b - a * (4.0 / 9.0 - dot(mean, mean)), 0.0)) - b) / a);
        if one < 0.02 {
            return dull(look);
        }
        along = mean - (1.0 - one) * 2.0 / 3.0 * look.flat;
    }
    along = normalize(along);
    return mix(dull(look), dull_of(look, along).light / max(dot(look.flat, along), 0.05), one);
}

// Whether the shine and that of varnish are so rough that they count as a part of the matte light, where neither a pixel nor
// a mirror shows them. It must not depend on the direction, because rays and photons have to agree about it.
fn is_even(look: Look) -> vec2<bool> {
    if any(look.matte < 0.1 * look.straight) {
        return vec2(false);
    }
    return vec2(look.rough, look.coat.alpha) >= vec2(EVEN, EVEN * EVEN);
}

// Counts such shine as matte. Returns how much brighter that makes the matte light.
fn even_out(look: ptr<function, Look>) -> Light {
    let even = is_even(*look);
    let chances = (*look).chances;
    if !any((vec2(chances.x, chances.w) > vec2(0.0)) & even) || chances.y <= 0.0 {
        return Light(1.0);
    }
    let more = select(Light(0.0), (*look).kept, even.x) + select(0.0, (*look).coat.kept, even.y);
    let moved = select(vec2(0.0), chances.xw, even);
    (*look).chances = chances + vec4(-moved.x, moved.x + moved.y, 0.0, -moved.y);
    return 1.0 + more / max((*look).dull, Light(1e-6));
}

// Whether shine is so rough that cells know enough about light that glass and mirrors bring together.
// Rays from there would find a lamp behind them too seldom.
fn is_hazy(look: Look) -> bool {
    return look.chances.x > 0.0 && look.rough >= HAZY;
}

fn is_coat_hazy(look: Look) -> bool {
    return look.chances.w > 0.0 && look.coat.alpha >= HAZY * HAZY;
}

fn is_sound(c: u32) -> bool {
    return c != NONE && (cells[c].rest & IS_SOUND) != 0u;
}

fn is_sure(c: u32) -> bool {
    return c != NONE && (cells[c].rest & IS_SURE) != 0u;
}

// What a surface sends to the eye of the light that its cell took in, without its shine.
fn dull(look: Look) -> Light {
    return look.dull / PI;
}

// How much light from the direction `look.eye` a surface takes in, compared with light from everywhere:
// at a grazing angle, varnish sends most of it away. With this, `dull` of what a cell took in is the
// same in both directions, and nothing gets lost.
fn taken(look: Look) -> Light {
    return look.lets / look.lets_mean;
}

// A step to the side by up to half a cell, so that no edges of cells show.
fn beside(at: vec3<f32>, flat: vec3<f32>, size: f32, dice: vec2<f32>) -> vec3<f32> {
    let f = frame(flat);
    let step = (dice - 0.5) * size;
    return at + f[0] * step.x + f[1] * step.y;
}

// How wide the rays are that shine sends into the sky.
fn spread_for(rough: f32) -> f32 {
    return 0.25 * rough * rough;
}

// One of the ways in which light goes on from an opaque surface.
struct Lobe {
    along: vec3<f32>,
    light: Light,
    chance: f32,        // of the direction, or 0 if there was no other
    shines: bool,       // whether it is the shine
    coat: bool,         // of varnish
    sharp: bool,        // and that of a smooth thing
    hazy: bool,         // or of a rough one
    rough: f32,
    base: bool,         // whether it is the matte part, on this side
}

fn choose_lobe(look: Look, dice: vec4<f32>) -> Lobe {
    var lobe: Lobe;
    lobe.rough = 1.0;
    if dice.x < look.chances.x + look.chances.w {
        lobe.shines = true;
        lobe.coat = dice.x >= look.chances.x;
        lobe.rough = select(look.rough, sqrt(look.coat.alpha), lobe.coat);
        lobe.sharp = lobe.rough < SHARP;
        lobe.hazy = lobe.rough >= HAZY;
        if look.mirror && !lobe.coat {
            let shown = mirrored(look, dice.w);
            lobe.along = shown.along;
            lobe.light = shown.light / look.chances.x;
            return lobe;
        }
        if lobe.coat {
            lobe.along = varnish_way(look, dice.yz);
        } else {
            lobe.along = shine_way(look, dice.yzw);
        }
        if dot(lobe.along, look.flat) <= 0.0 {
            return lobe;
        }
        let parts = shines_of(look, lobe.along);
        lobe.chance = select(look.chances.x * parts.shine_chance, look.chances.w * parts.coat_chance, lobe.coat);
        if lobe.chance > 0.0 {
            lobe.light = select(parts.shine, parts.coat, lobe.coat) / lobe.chance;
        }
        return lobe;
    }
    let through = dice.x >= 1.0 - look.chances.z;
    lobe.base = !through;
    lobe.along = around(select(look.normal, -look.normal, through), dice.yz);
    let part = dull_of(look, lobe.along);
    lobe.chance = select(look.chances.y, look.chances.z, through) * part.chance;
    if lobe.chance > 0.0 && (dot(lobe.along, look.flat) < 0.0) == through {
        lobe.light = part.light / lobe.chance;
    }
    return lobe;
}

// Where a direction or a place, as seen from an eye, is on its picture, in pixels, and how deep.
fn on_picture(p: vec3<f32>, right: vec3<f32>, up: vec3<f32>, ahead: vec3<f32>) -> vec3<f32> {
    let depth = dot(p, ahead);
    let at = vec2(dot(p, right) / dot(right, right), -dot(p, up) / dot(up, up)) / max(depth, 1e-6);
    return vec3((at * 0.5 + 0.5) * vec2(f32(live.width), f32(live.height)), depth);
}
