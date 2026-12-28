// What matter does to light, and how a path of light goes on.

var<private> random_key: vec2<u32>;
// One for each group of 64 paths.
var<private> random_group: u32;
var<private> random_count: u32;
// Chooses the wavelength that goes on where glass spreads light. Neighbours and passes take
// turns, so that glass gets its colour sooner than with a random choice.
var<private> split: f32;

// Two new random numbers in [0, 1).
fn random() -> vec2<f32> {
    random_count += 1u;
    return fraction(random_at(random_key, vec2(settings.pass_number, random_count)));
}

// Move the cells of the gas for this path. Neighbours don't move them alike, so that the cells don't
// show in a picture with few paths.
fn move_grid() {
    let first = fraction(random_at(random_key, vec2(0xffffffffu, 0u)));
    let second = fraction(random_at(random_key, vec2(0xffffffffu, 1u)));
    grid_shift = fract(settings.shift + vec3(first, second.x)) - 0.5;
}

fn largest(light: Light) -> f32 {
    return max(max(light.x, light.y), max(light.z, light.w));
}

// Two directions at right angles to a unit vector (Duff et al. 2017).
fn frame(normal: vec3<f32>) -> mat3x3<f32> {
    let side = select(-1.0, 1.0, normal.z >= 0.0);
    let a = -1.0 / (side + normal.z);
    let b = normal.x * normal.y * a;
    return mat3x3(
        vec3(1.0 + side * normal.x * normal.x * a, side * b, -side * normal.x),
        vec3(b, side + normal.y * normal.y * a, -normal.y),
        normal,
    );
}

// Direction within a cone around z, evenly over the solid angle, for the cosine of its half
// angle.
fn in_cone(cone: f32, chance: vec2<f32>) -> vec3<f32> {
    let down = chance.x * (1.0 - cone);
    let across = sqrt(max(down * (2.0 - down), 0.0));
    let turn = 2.0 * PI * chance.y;
    return vec3(across * cos(turn), across * sin(turn), 1.0 - down);
}

// Direction around z with a density of cosine / (pi sin²), up to an angle with this sine.
fn by_cosine(sine_square: f32, chance: vec2<f32>) -> vec3<f32> {
    let square = chance.x * sine_square;
    let across = sqrt(square);
    let turn = 2.0 * PI * chance.y;
    return vec3(across * cos(turn), across * sin(turn), sqrt(max(1.0 - square, 0.0)));
}

// Part of the light that glass reflects, by Fresnel's formulas for light without polarization.
// `ratio` is the index in front over the index behind.
fn fresnel(cosine: f32, ratio: Light) -> Light {
    let square = 1.0 - ratio * ratio * (1.0 - cosine * cosine);
    let behind = sqrt(max(square, Light(0.0)));
    let across = (ratio * cosine - behind) / (ratio * cosine + behind);
    let along = (ratio * behind - cosine) / (ratio * behind + cosine);
    return select(0.5 * (across * across + along * along), Light(1.0), square <= Light(0.0));
}

// The same for metal with the index `n + i k`.
fn fresnel_metal(cosine: f32, n: Light, k: Light) -> Light {
    let c2 = cosine * cosine;
    let s2 = 1.0 - c2;
    let t0 = n * n - k * k - s2;
    let a2b2 = sqrt(t0 * t0 + 4.0 * n * n * k * k);
    let a = sqrt(max(0.5 * (a2b2 + t0), Light(0.0)));
    let t1 = a2b2 + c2;
    let t2 = 2.0 * a * cosine;
    let across = (t1 - t2) / (t1 + t2);
    let t3 = c2 * a2b2 + s2 * s2;
    let t4 = t2 * s2;
    return 0.5 * across * (1.0 + (t3 - t4) / (t3 + t4));
}

// Reflection of a smooth thing.
fn shine(thing: u32, cosine: f32) -> Light {
    if OPTICS && optic_of(thing) != 0u {
        return optic_shine(thing, cosine);
    }
    if scene.things[thing].matter == METAL {
        return fresnel_metal(cosine, scene.things[thing].colour, scene.things[thing].other);
    }
    return scene.things[thing].colour;
}

// Places on a way through glass with colours on a grid where a path looks at them.
const STAINS: u32 = 4u;
// The least that is left of light after the way that its colours are for.
const DARKEST: f32 = 0.002;

// Colour of a thing at a place, from those of the nodes of its grid around it, as linear Rec. 709.
fn paint_at(thing: u32, place: vec3<f32>) -> vec3<f32> {
    let first = scene.things[thing].cells_y;
    if first == 0u {
        return vec3(1.0);
    }
    let grid = grid_of(thing);
    let at = node_at(grid, thing, turned_back(scene.things[thing].turn, place - scene.things[thing].place));
    let cell = min(vec3<u32>(at), grid.nodes - 2u);
    let part = at - vec3<f32>(cell);
    var sum = vec4(0.0);
    for (var i = 0u; i < 8u; i++) {
        let corner = vec3(i, i >> 1u, i >> 2u) & vec3(1u);
        let share = select(1.0 - part, part, corner == vec3(1u));
        let node = cell + corner;
        let paint = unpack4x8unorm(levels[first + node.x + grid.nodes.x * (node.y + grid.nodes.y * node.z)]);
        sum += share.x * share.y * share.z * paint.w * vec4(paint.xyz * paint.xyz, 1.0);
    }
    return select(vec3(0.5), sum.xyz / max(sum.w, 1e-6), sum.w > 0.0);
}

// A colour at the four wavelengths: even for the green part, and what red and blue add to that. This
// is exact for each colour, as in Mallett and Yuksel (2019), and has no table to look up.
fn painted(colour: vec3<f32>) -> Light {
    let more = colour - colour.y;
    return max(colour.y + more.x * settings.red + more.z * settings.blue, Light(0.0));
}

// Depth of what a medium absorbs over a way that `march` found.
fn absorbed(medium: Medium, place: vec3<f32>, along: vec3<f32>, way: March) -> Light {
    if STAINED && medium.stained != NOTHING {
        return stain(medium.stained, place, along, way.at);
    }
    return medium.absorb * way.amount;
}

struct Gap {
    // What gets through, for each wavelength.
    light: Light,
    // The part that isn't scattered, which is the same for all wavelengths.
    unscattered: f32,
    // The solids that the other place is in.
    solids: u32,
}

// Light that gets from one place to another in a straight line. Glass blocks it, because light
// that enters glass turns.
fn between(start: vec3<f32>, along: vec3<f32>, distance: f32, solids_at_start: u32, last_thing: u32) -> Gap {
    var place = start;
    var left = distance * 0.99999;
    var solids = solids_at_start;
    var last = last_thing;
    var depth = Light(0.0);
    var scattering = 0.0;
    for (var i = 0u; i < 16u && work_left > 0; i++) {
        let hit = nearest(place, along, left, solids, last);
        let medium = medium_in(solids);
        let length = min(hit.at, left);
        let way = march(medium, place, along, length, FAR);
        depth += absorbed(medium, place, along, way);
        scattering += medium.scatter * way.amount;
        if hit.thing == NOTHING {
            let unscattered = exp(-scattering);
            return Gap(exp(-depth) * unscattered, unscattered, solids);
        }
        let matter = scene.things[hit.thing].matter;
        if matter != GLASS && matter != CLOUD {
            break;
        }
        let after = solids ^ (1u << hit.thing);
        if any(medium_in(after).index != medium.index) {
            break;
        }
        solids = after;
        place += hit.at * along;
        left -= hit.at;
        last = hit.thing;
    }
    return Gap(Light(0.0), 0.0, 0u);
}

// Whether a place on a thing is in one of its squares with the other colour.
fn in_other_square(thing: u32, place: vec3<f32>) -> bool {
    let size = scene.things[thing].squares;
    var local = turned_back(scene.things[thing].turn, place - scene.things[thing].place);
    let shape = scene.things[thing].shape;
    if shape == SHEET || shape == DISC {
        // Rounding puts places on either side of something flat, which is the edge of a square.
        local.z = 0.0;
    }
    // Off the grid, so that a flat side doesn't fall on the edge of a square.
    let square = vec3<i32>(floor(local / size + vec3(0.0, 0.001, 0.0)));
    return ((square.x + square.y + square.z) & 1) != 0;
}

// Colour of a matte thing at a place, which can have squares in two colours.
fn colour_at(thing: u32, place: vec3<f32>) -> Light {
    let size = scene.things[thing].squares;
    if LEVELS && size < 0.0 {
        return painted(paint_at(thing, place));
    }
    if size > 0.0 && in_other_square(thing, place) {
        return scene.things[thing].other;
    }
    return scene.things[thing].colour;
}

// A place where light can turn in any direction.
struct Vertex {
    place: vec3<f32>,
    // The thing whose surface this is, or NOTHING in fog.
    thing: u32,
    // Of the side that light arrives on.
    normal: vec3<f32>,
    // Towards the place before on the path.
    back: vec3<f32>,
    colour: Light,
    // In fog: the part scattered for each metre, and the shape of the scattering.
    scatter: f32,
    lean: f32,
    solids: u32,
}

// How strongly light turns from one direction into another, and the density with which paths
// that arrive from one of the two sides go to the other.
struct Lobe {
    light: Light,
    ahead: f32,
    back: f32,
}

const DARK = Lobe(Light(0.0), 0.0, 0.0);

// Cosine at a surface, or the part scattered for each metre in fog.
fn lean_of(v: Vertex, direction: vec3<f32>) -> f32 {
    if v.thing == NOTHING {
        return v.scatter;
    }
    return abs(dot(v.normal, direction));
}

const DROPS_LEAN: f32 = 2.0;
// From here on, clouds of small drops. Each kind has a number and a table.
const CLOUDS_LEAN: f32 = 3.0;
// From here on down, ice in the air, in the same way.
const ICE_LEAN: f32 = -2.0;
// Mean cosine of the angle that ice turns light by, for light that isn't from the Sun.
const ICE_AHEAD: f32 = 0.42;
const DROP_ROWS: u32 = 720u;
const ROUGH_ROWS: u32 = 32u;

// Part of the light in fog that turns by an angle, for each steradian. In a cloud of drops it
// comes from a table. Otherwise it follows Henyey and Greenstein.
fn phase(cosine: f32, lean: f32) -> Lobe {
    if lean >= DROPS_LEAN {
        let row = clamp(acos(clamp(cosine, -1.0, 1.0)) / PI * f32(DROP_ROWS) - 0.5, 0.0, f32(DROP_ROWS) - 1.001);
        let i = settings.drops + u32(row);
        let light = mix(tables[i], tables[i + 1u], fract(row));
        // Paths are chosen from the steps of the second table.
        let step = u32(min(acos(clamp(cosine, -1.0, 1.0)) / PI, 0.99999) * f32(DROP_ROWS));
        let density = tables[settings.drops + DROP_ROWS + step].y;
        return Lobe(light, density, density);
    }
    let under = 1.0 + lean * lean - 2.0 * lean * cosine;
    let value = (1.0 - lean * lean) / (4.0 * PI * under * sqrt(under));
    return Lobe(Light(value), value, value);
}

// Cosine of the angle that light in fog turns by.
fn turn_in_fog(lean: f32, chance: vec2<f32>) -> f32 {
    if lean >= DROPS_LEAN {
        // Find the step whose sum holds the chance.
        let start = settings.drops + DROP_ROWS;
        var low = 0u;
        var high = DROP_ROWS - 1u;
        for (var i = 0u; i < 12u && low < high; i++) {
            let middle = (low + high) / 2u;
            if tables[start + middle].x > chance.x {
                high = middle;
            } else {
                low = middle + 1u;
            }
        }
        // Evenly over the solid angle of the step.
        let from_cosine = cos(f32(low) / f32(DROP_ROWS) * PI);
        let to_cosine = cos(f32(low + 1u) / f32(DROP_ROWS) * PI);
        return mix(from_cosine, to_cosine, chance.y);
    }
    if abs(lean) < 1e-3 {
        return 1.0 - 2.0 * chance.x;
    }
    let part = (1.0 - lean * lean) / (1.0 - lean + 2.0 * lean * chance.x);
    return (1.0 + lean * lean - part * part) / (2.0 * lean);
}

// Light that a rough surface reflects in one bounce between its facets, from a table by
// `volume/rough.rs`. The last column is the mean over all directions.
fn rough_part(cosine: f32, roughness: f32) -> f32 {
    let column = clamp(cosine, 0.0, 1.0) * f32(ROUGH_ROWS - 1u);
    let row = clamp(roughness, 0.0, 1.0) * f32(ROUGH_ROWS - 1u);
    let c = min(u32(column), ROUGH_ROWS - 2u);
    let r = min(u32(row), ROUGH_ROWS - 2u);
    let i = settings.rough + r * ROUGH_ROWS + c;
    let near = mix(tables[i].x, tables[i + 1u].x, column - f32(c));
    let far = mix(tables[i + ROUGH_ROWS].x, tables[i + ROUGH_ROWS + 1u].x, column - f32(c));
    return mix(near, far, row - f32(r));
}

fn rough_mean(roughness: f32) -> f32 {
    let row = clamp(roughness, 0.0, 1.0) * f32(ROUGH_ROWS - 1u);
    let r = min(u32(row), ROUGH_ROWS - 2u);
    let i = settings.rough + r * ROUGH_ROWS;
    return mix(tables[i].y, tables[i + ROUGH_ROWS].y, row - f32(r));
}

// Smith's masking: how much longer the shadows of the facets make the way.
fn masked(cosine: f32, alpha: f32) -> f32 {
    let square = cosine * cosine;
    return 0.5 * (sqrt(1.0 + alpha * alpha * (1.0 - square) / square) - 1.0);
}

// A rough surface is made of facets whose directions follow the GGX distribution (Walter et al.
// 2007), with the masking of Smith. Light that bounces between facets more than once is put back
// evenly, as Kulla and Conty (2017) do, so that a surface that absorbs nothing loses nothing.
fn rough_lobe(v: Vertex, out: vec3<f32>) -> Lobe {
    if OPTICS {
        place_optic(v.place);
    }
    let c_in = dot(v.normal, v.back);
    let c_out = dot(v.normal, out);
    if c_in <= 0.0 || c_out <= 0.0 {
        return DARK;
    }
    let roughness = scene.things[v.thing].roughness;
    let alpha = roughness * roughness;
    let facet = normalize(v.back + out);
    let c_facet = dot(v.normal, facet);
    let under = c_facet * c_facet * (alpha * alpha - 1.0) + 1.0;
    let density = alpha * alpha / (PI * under * under);
    let mask_in = masked(c_in, alpha);
    let mask_out = masked(c_out, alpha);
    let glint = shine(v.thing, max(dot(v.back, facet), 0.0));
    let part_in = rough_part(c_in, roughness);
    let part_out = rough_part(c_out, roughness);
    let mean = rough_mean(roughness);
    // Mean reflection over all directions, by Schlick's approximation.
    let average = shine(v.thing, 1.0) * (20.0 / 21.0) + 1.0 / 21.0;
    let tint = select(
        average * average * mean / (1.0 - average * (1.0 - mean)),
        scene.things[v.thing].colour * scene.things[v.thing].colour * mean
            / (1.0 - scene.things[v.thing].colour * (1.0 - mean)),
        scene.things[v.thing].matter == MIRROR,
    );
    let again = (1.0 - part_in) * (1.0 - part_out) / (PI * max(1.0 - mean, 1e-6));
    let light = glint * density / (4.0 * c_in * c_out * (1.0 + mask_in + mask_out)) + tint * again;
    return Lobe(
        light,
        part_in * density / (4.0 * c_in * (1.0 + mask_in)) + (1.0 - part_in) * c_out / PI,
        part_out * density / (4.0 * c_out * (1.0 + mask_out)) + (1.0 - part_out) * c_in / PI,
    );
}

fn lobe(v: Vertex, out: vec3<f32>) -> Lobe {
    if v.thing == NOTHING {
        if CLOUDS && v.lean >= CLOUDS_LEAN {
            return cloud_lobe(v.lean, -v.back, out);
        }
        if ICE && v.lean <= ICE_LEAN {
            return ice_lobe(v.lean, -v.back, out);
        }
        return phase(-dot(v.back, out), v.lean);
    }
    if scene.things[v.thing].matter != MATTE {
        return rough_lobe(v, out);
    }
    let c_in = dot(v.normal, v.back);
    let c_out = dot(v.normal, out);
    if c_in <= 0.0 || c_out <= 0.0 {
        return DARK;
    }
    return Lobe(v.colour / PI, c_out / PI, c_in / PI);
}

// A new direction, with the density that `lobe` gives.
fn choose(v: Vertex) -> vec3<f32> {
    let chance = random();
    if v.thing == NOTHING {
        if CLOUDS && v.lean >= CLOUDS_LEAN {
            return cloud_choose(v.lean, -v.back, chance);
        }
        var lean = v.lean;
        if ICE && lean <= ICE_LEAN {
            lean = ICE_AHEAD;
        }
        let cosine = turn_in_fog(lean, chance);
        let turn = 2.0 * PI * random().x;
        let across = sqrt(max(1.0 - cosine * cosine, 0.0));
        return frame(-v.back) * vec3(across * cos(turn), across * sin(turn), cosine);
    }
    let around = frame(v.normal);
    if scene.things[v.thing].matter != MATTE {
        let roughness = scene.things[v.thing].roughness;
        let local = v.back * around;
        if random().x < rough_part(local.z, roughness) {
            // A facet that the light can see (Dupuy and Benyoub 2023).
            let alpha = roughness * roughness;
            let stretched = normalize(vec3(local.xy * alpha, local.z));
            let turn = 2.0 * PI * chance.x;
            let z = (1.0 - chance.y) * (1.0 + stretched.z) - stretched.z;
            let across = sqrt(clamp(1.0 - z * z, 0.0, 1.0));
            let cap = vec3(across * cos(turn), across * sin(turn), z) + stretched;
            let facet = normalize(vec3(cap.xy * alpha, max(cap.z, 1e-6)));
            return around * reflect(-local, facet);
        }
    }
    return around * by_cosine(1.0, chance);
}

// Below this roughness a surface counts as smooth.
const SMOOTH: f32 = 0.06;

fn is_smooth(thing: u32) -> bool {
    let matter = scene.things[thing].matter;
    return matter == GLASS || (matter != MATTE && scene.things[thing].roughness < SMOOTH);
}

// Whether light that leaves a surface is bundled, so that the next surface can show a sharp
// pattern.
fn is_sharp(v: Vertex) -> bool {
    return v.thing != NOTHING && scene.things[v.thing].matter != MATTE && scene.things[v.thing].roughness < 0.35;
}

// Weighing the ways to make a path.
//
// The same path of light can be made by aiming at a lamp, by aiming at the eye, by hitting a
// lamp by chance, by joining two paths with a line, or by joining them where they meet. Each way
// counts by its density over the sum of all densities (the balance heuristic of Veach, and for
// paths that meet, vertex connection and merging by Georgiev et al. 2012). The sums build up
// along a path. With f the density from the start of this path and b that from its other end, the
// density of all ways that make the path up to place i from the other end is b(i) Q(i), with
//
//     Q(i) = ways(i) / f(i) + merge(i) + b(i - 1) Q(i - 1) / f(i)
//
// b(i - 1) needs the direction in which the path leaves i, so `Sum` keeps the two parts.
struct Sum {
    fixed: f32,
    // To multiply with the density for turning back at this place.
    turning: f32,
}

// How much less a meeting counts where the path from the eye has turned before. When such a path
// comes to a bright spot by chance, it meets thousands of paths there at once. The balance
// heuristic takes them for as many independent samples, though they stand or fall together, and
// the picture gets bright specks. Grittmann et al. (2021) work out how much less they should count
// from the densities along the path. This is one small number instead: any will do, because both
// ends use the same one.
const LATER: f32 = 1e-4;

// State of a path between two places.
struct Walk {
    place: vec3<f32>,
    along: vec3<f32>,
    light: Light,
    solids: u32,
    last: u32,
    // Since the last place where the path turned.
    travelled: f32,
    unscattered: f32,
    // Q at that place, without the part for paths that meet there, which is `meeting`.
    sum: f32,
    meeting: f32,
    // Density of the direction, and the cosine or scattering there.
    ahead: f32,
    lean: f32,
    // Number of samples that join this place and the next one by a line: 0 behind glass.
    ways: f32,
    // Whether this path can aim at a lamp from there.
    open: bool,
    // Whether light from there makes sharp patterns.
    sharp: bool,
    // Whether the path has turned at a place that isn't smooth.
    turned: bool,
    // Straight pieces so far.
    bounces: u32,
}

// The sum on arriving at a place under a cosine, or with this much scattering for each metre.
// Paths from the eye only find out here whether paths from a lamp can meet them at the place
// before, which takes something here that makes light `sharp`.
fn arrive(walk: Walk, lean: f32, sharp: bool) -> Sum {
    let sum = walk.sum + select(0.0, walk.meeting, sharp || settings.merge_all == 1u);
    return Sum(
        walk.ways * walk.travelled * walk.travelled / (walk.ahead * lean * walk.unscattered),
        walk.lean * sum / (walk.ahead * lean),
    );
}

// Density of the light paths that leave a lamp at a place in a direction, over the cosine there.
fn flow_from(lamp: u32, place: vec3<f32>, along: vec3<f32>, cosine: f32) -> f32 {
    let l = scene.lamps[lamp];
    if l.guided == 0.0 {
        return l.flow;
    }
    var sum = 0.0;
    for (var i = 0u; i < settings.targets; i++) {
        let thing = scene.targets[i / 4u][i % 4u];
        let offset = scene.things[thing].place - place;
        let radius = scene.things[thing].reach;
        let square = dot(offset, offset);
        let ahead = dot(offset, along);
        let apart = offset - ahead * along;
        let meets = dot(apart, apart) < radius * radius;
        if l.disc > 0.0 {
            sum += select(0.0, 1.0 / (PI * radius * radius), meets);
        } else if square <= radius * radius {
            sum += 1.0 / (4.0 * PI);
        } else if meets && ahead > 0.0 {
            let sine = radius * radius / square;
            sum += (1.0 + sqrt(1.0 - sine)) / (2.0 * PI * sine);
        }
    }
    sum /= f32(settings.targets);
    if l.disc > 0.0 {
        return mix(l.flow, l.flow * PI * l.disc * l.disc * sum, l.guided);
    }
    return mix(l.flow, l.start / l.area * sum / max(cosine, 1e-6), l.guided);
}

// Weight of hitting a lamp by chance, for a path from the eye.
fn weigh_hit(walk: Walk, lamp: u32, cosine: f32) -> f32 {
    if walk.bounces == 0u {
        return 1.0;
    }
    let flow = flow_from(lamp, walk.place + walk.travelled * walk.along, -walk.along, cosine);
    var others = flow * walk.lean
        * (walk.sum + select(0.0, walk.meeting, settings.merge_all == 1u)) / walk.ahead;
    if walk.open {
        others += settings.aim_lamp * aim_density(lamp, walk.place, walk.travelled, cosine)
            / (walk.ahead * walk.unscattered);
    }
    return 1.0 / (1.0 + others);
}

// How much light in a place counts as arriving at the same place: a disc, or a ball in fog.
fn kernel(in_fog: bool) -> f32 {
    let r = settings.radius;
    return select(PI * r * r, 4.0 / 3.0 * PI * r * r * r, in_fog);
}

// How much a meeting counts at the end of a path from the eye.
fn meeting_at(walk: Walk, in_fog: bool) -> f32 {
    return settings.merge * kernel(in_fog) * select(1.0, LATER, walk.turned);
}

// The start of the choice between wavelengths for a pixel. Each block of 2 by 2 has all four.
fn split_for(pixel: vec2<u32>) -> f32 {
    let one = 2u * ((pixel.x ^ pixel.y) & 1u) + (pixel.y & 1u);
    return fract(settings.split + 0.25 * f32(one));
}

// Reflect at a mirror or go through the surface of glass. Returns false if the path ends.
// `eye` says that the path comes from the eye.
fn cross_smooth(walk: ptr<function, Walk>, hit: Hit, eye: bool) -> bool {
    if OPTICS {
        return cross_optic(walk, hit, eye);
    }
    let along = (*walk).along;
    let glass = scene.things[hit.thing].matter == GLASS;
    var after = (*walk).solids;
    var ratio = Light(0.0);
    if glass {
        after ^= 1u << hit.thing;
        ratio = medium_in((*walk).solids).index / medium_in(after).index;
    }
    let normal = turning_normal(hit, (*walk).place, along, ratio.x);
    let cosine = clamp(-dot(normal, along), 0.0, 1.0);
    let sum = arrive(*walk, cosine, true);
    (*walk).along = reflect(along, normal);
    if glass {
        let reflected = fresnel(cosine, ratio);
        let whole = dot((*walk).light, Light(1.0));
        if whole <= 0.0 {
            return false;
        }
        let part = dot((*walk).light, reflected) / whole;
        let chance = random();
        if chance.x < part {
            (*walk).light *= reflected / part;
        } else {
            // Which wavelength goes on, if they part.
            let through = (*walk).light * (1.0 - reflected);
            var bend = ratio.x;
            if any(ratio != Light(ratio.x)) {
                var left = split * dot(through, Light(1.0));
                var one = 3u;
                for (var i = 0u; i < 3u; i++) {
                    if left < through[i] {
                        one = i;
                        break;
                    }
                    left -= through[i];
                }
                // Rounding can leave one that carries nothing.
                if through[one] <= 0.0 {
                    return false;
                }
                bend = ratio[one];
                (*walk).light = select(Light(0.0), Light(whole), vec4(0u, 1u, 2u, 3u) == vec4(one));
            } else {
                (*walk).light = through / (1.0 - part);
            }
            let deeper = sqrt(max(1.0 - bend * bend * (1.0 - cosine * cosine), 0.0));
            (*walk).along = normalize(bend * along + (bend * cosine - deeper) * normal);
            (*walk).solids = after;
            if eye {
                // Light spreads out when it leaves glass, so its radiance grows inside.
                (*walk).light *= bend * bend;
            }
        }
    } else {
        (*walk).light *= shine(hit.thing, cosine);
    }
    (*walk).last = hit.thing;
    (*walk).sum = sum.turning;
    (*walk).meeting = 0.0;
    (*walk).ahead = 1.0;
    (*walk).lean = abs(dot(normal, (*walk).along));
    (*walk).ways = 0.0;
    (*walk).open = false;
    (*walk).sharp = true;
    (*walk).travelled = 0.0;
    (*walk).unscattered = 1.0;
    (*walk).bounces += 1u;
    return true;
}

// Go on from a place in a new direction. Returns false if the path ends.
fn go_on(walk: ptr<function, Walk>, v: Vertex, sum: Sum) -> bool {
    let out = choose(v);
    let turn = lobe(v, out);
    if turn.ahead <= 0.0 || largest(turn.light) <= 0.0 {
        return false;
    }
    let lean = lean_of(v, out);
    var part = turn.light / turn.ahead;
    if v.thing != NOTHING {
        part *= lean;
    }
    if OPTICS {
        part *= polar_turn(v, out, turn.light);
    }
    // Paths that carry little end by chance, and the others carry more instead. Not in clouds of drops: what
    // goes towards the Sun there carries little because the next drop makes up for it.
    if (*walk).bounces > 2u && !(CLOUDS && v.thing == NOTHING && v.lean >= CLOUDS_LEAN) {
        let stay = min(largest(part * (*walk).light) / largest((*walk).light), 1.0);
        if random().x >= stay {
            return false;
        }
        part /= stay;
    }
    (*walk).light *= part;
    (*walk).place = v.place;
    (*walk).along = out;
    (*walk).last = v.thing;
    (*walk).travelled = 0.0;
    (*walk).unscattered = 1.0;
    (*walk).sum = sum.fixed + turn.back * sum.turning;
    (*walk).ahead = turn.ahead;
    (*walk).lean = lean;
    (*walk).ways = settings.connect;
    (*walk).open = true;
    (*walk).sharp = is_sharp(v);
    (*walk).turned = true;
    (*walk).bounces += 1u;
    return true;
}

// Aiming at a lamp from a place.
struct Aim {
    along: vec3<f32>,
    distance: f32,
    glow: Light,
    // Density of the direction, with the chance of the lamp, which is the same for all.
    density: f32,
    flow: f32,
}

// Density with which `aim_at_lamp` picks a direction that meets a lamp, for a place that sees
// the lamp at this distance under this cosine.
fn aim_density(lamp: u32, from_place: vec3<f32>, distance: f32, cosine: f32) -> f32 {
    let l = scene.lamps[lamp];
    if l.disc > 0.0 {
        return l.aim / (2.0 * PI * (1.0 - l.cone));
    }
    if scene.things[l.thing].shape == BALL {
        let apart = scene.things[l.thing].place - from_place;
        let radius = scene.things[l.thing].size.x;
        let sine = radius * radius / dot(apart, apart);
        if sine >= 1.0 {
            return 0.0;
        }
        return l.aim / (2.0 * PI * sine / (1.0 + sqrt(1.0 - sine)));
    }
    return l.aim * distance * distance / (l.area * cosine);
}

// Light that a lamp sends from a point on it in a direction with this cosine.
fn glow_of(lamp: u32, cosine: f32) -> Light {
    return select(Light(0.0), scene.lamps[lamp].glow, cosine > 0.0 && cosine >= scene.lamps[lamp].cone);
}

fn pick_lamp() -> u32 {
    return min(u32(random().x * f32(settings.lamps)), settings.lamps - 1u);
}

fn aim_at_lamp(place: vec3<f32>, lamp: u32) -> Aim {
    let chance = random();
    let l = scene.lamps[lamp];
    if l.disc > 0.0 {
        let along = frame(l.facing) * in_cone(l.cone, chance);
        let flow = flow_from(lamp, place, -along, 1.0);
        return Aim(along, settings.farthest * 4.0, l.glow, l.aim / (2.0 * PI * (1.0 - l.cone)), flow);
    }
    let centre = scene.things[l.thing].place;
    if scene.things[l.thing].shape == BALL {
        let radius = scene.things[l.thing].size.x;
        let apart = centre - place;
        let square = dot(apart, apart);
        let sine = radius * radius / square;
        if sine >= 1.0 {
            return Aim(vec3(0.0, 1.0, 0.0), 0.0, Light(0.0), 1.0, 1.0);
        }
        let cone = sqrt(1.0 - sine);
        // 1 - cone without losing digits when the lamp is far away.
        let cap = sine / (1.0 + cone);
        let down = chance.x * cap;
        let across_square = down * (2.0 - down);
        let turn = 2.0 * PI * chance.y;
        let along = frame(apart / sqrt(square))
            * vec3(sqrt(across_square) * cos(turn), sqrt(across_square) * sin(turn), 1.0 - down);
        let middle = dot(apart, along);
        let distance = middle - sqrt(max(radius * radius - square * across_square, 0.0));
        let cosine = -dot((place + distance * along - centre) / radius, along);
        let flow = flow_from(lamp, place + distance * along, -along, cosine);
        return Aim(along, distance, glow_of(lamp, cosine), l.aim / (2.0 * PI * cap), flow);
    }
    let target_place = centre + turned(scene.things[l.thing].turn, on_flat(l.thing, chance));
    let apart = target_place - place;
    let distance = length(apart);
    let along = apart / distance;
    let cosine = -dot(l.facing, along);
    return Aim(
        along,
        distance,
        glow_of(lamp, cosine),
        l.aim * distance * distance / (l.area * max(cosine, 1e-6)),
        flow_from(lamp, target_place, -along, cosine),
    );
}

// The first of these sums that is larger than a part of the last one.
fn find_sum(first: u32, count: u32, chance: f32) -> u32 {
    let wanted = chance * gas_sums[first + count - 1u].x;
    var low = 0u;
    var high = count - 1u;
    for (var round = 0u; round < 32u && low < high; round++) {
        let middle = (low + high) / 2u;
        if gas_sums[first + middle].x > wanted {
            high = middle;
        } else {
            low = middle + 1u;
        }
    }
    return low;
}

// Aiming at glowing gas from a place where a path stops.
//
// A path that hits the gas counts all of its light along the ray, which is good from close by or
// if the gas is large. Aiming at a place in it, chosen by how bright it is there, is good from far
// away. Both count by the balance of their densities, piece by piece of the ray (Simon et al.
// 2017). One is a density of directions `a` and the other one of places `p`, so it takes a length
// `l` to compare them: `a` against `p r² l`. Any length is right on average. This one is the side
// of a cube that would hold all the light if it were as bright as most of the gas.
fn aim_at_gas(v: Vertex) -> Light {
    let gas = settings.aim_gas - 1u;
    if gas_sums[0].x <= 0.0 {
        return Light(0.0);
    }
    let blocks = blocks_of(gas);
    let chance = random();
    let z = find_sum(1u, blocks.count.z, chance.x);
    let y = find_sum(row_of(blocks, 0u, z), blocks.count.y, chance.y);
    let within = vec4(random(), random());
    let x = find_sum(block_of(blocks, vec3(0u, y, z)), blocks.count.x, within.w);
    let thing = scene.things[gas];
    let count = vec3<f32>(vec3(thing.cells_x, thing.cells_y, thing.cells_z));
    let block = vec3(x, y, z);
    let corners = corners_of(gas, blocks, block);
    let cell = corners.low + within.xyz * corners.size - grid_shift;
    let place = thing.place + turned(thing.turn, (2.0 * cell / count - 1.0) * thing.size.xyz);
    let apart = place - v.place;
    let square = dot(apart, apart);
    let distance = sqrt(square);
    let along = apart / distance;
    let turn = lobe(v, along);
    if distance <= 0.0 || largest(turn.light) <= 0.0 {
        return Light(0.0);
    }
    let there = gas_in(enter_cells(gas, place, along));
    let glow = thing.absorb * there.x * black_body(gas, there.y);
    if largest(glow) <= 0.0 {
        return Light(0.0);
    }
    let gap = between(v.place, along, distance, v.solids, v.thing);
    if gap.unscattered <= 0.0 || medium_in(gap.solids).gas != gas {
        return Light(0.0);
    }
    let cosine = select(lean_of(v, along), 1.0, v.thing == NOTHING);
    let length = gas_sums[0].y;
    let density = block_density(gas, blocks, block);
    return turn.light * glow * gap.light * (cosine * length / (turn.ahead + density * square * length));
}

// How else a path could have found the gas ahead of it.
fn aimed_before(walk: Walk, medium: Medium) -> Turned {
    if settings.aim_gas == 0u || !walk.open || medium.gas == NOTHING || gas_sums[0].x <= 0.0 {
        return Turned(0.0, 0.0, 0.0);
    }
    return Turned(walk.ahead, walk.travelled, random().x);
}

// Even point on a sheet or a disc.
fn on_flat(thing: u32, chance: vec2<f32>) -> vec3<f32> {
    let size = scene.things[thing].size;
    if scene.things[thing].shape == SHEET {
        return vec3((2.0 * chance - 1.0) * size.xy, 0.0);
    }
    let distance = sqrt(mix(size.y * size.y, size.x * size.x, chance.x));
    let turn = 2.0 * PI * chance.y;
    return vec3(distance * cos(turn), distance * sin(turn), 0.0);
}


// Light from the sky.
fn sky(along: vec3<f32>) -> Light {
    switch settings.sky_kind {
        case 1u: {
            // From the horizon to straight up. Below the horizon it is dark, but not right below
            // it, or there would be a black line where a large floor ends.
            if along.y < -0.002 {
                return Light(0.0);
            }
            return mix(settings.sky_low, settings.sky_high, sqrt(max(along.y, 0.0)));
        }
        case 2u: {
            return stars(along);
        }
        default: {
            return settings.sky_low;
        }
    }
}

// Stars at random places, and a faint band like the Milky Way. This is a backdrop, not a map. It
// belongs to the scene, so it is the same for every seed.
fn stars(along: vec3<f32>) -> Light {
    let band = dot(along, normalize(vec3(0.35, 0.8, 0.45)));
    var light = settings.sky_low * exp(-band * band * 18.0);
    let size = 60.0;
    // The face of a cube that the direction goes through, cut into cells with a star in each.
    let a = abs(along);
    let axis = select(select(2u, 1u, a.y >= a.z), 0u, a.x >= a.y && a.x >= a.z);
    let face = axis * 2u + u32(along[axis] > 0.0);
    let at = vec2(along[(axis + 1u) % 3u], along[(axis + 2u) % 3u]) / a[axis] * size;
    let cell = vec2<i32>(floor(at));
    let key = vec2(0u, 0x57415253u + face);
    let numbers = random_at(key, vec2<u32>(cell + 512));
    let place = 0.15 + 0.7 * fraction(numbers);
    let more = fraction(random_at(key + vec2(0u, 16u), vec2<u32>(cell + 512)));
    let apart = length(at - vec2<f32>(cell) - place);
    // Few are bright. Those look larger, as in a photograph.
    let radius = 0.03 + 0.06 * pow(more.x, 10.0);
    if apart < radius {
        let bright = pow(more.x, 14.0) * 60.0 + 1.2;
        light += mix(settings.sky_high, settings.sky_high.wzyx, more.y) * bright * (1.0 - apart / radius);
    }
    return light;
}

// How much to count what the fog along a straight piece of a path adds, or 0 to skip it. Thin fog
// adds little light, so some of the pieces are enough, and those count more. The 64 paths that a
// graphics card follows side by side decide together, because it waits for the slowest. If a picture has
// a single pass, that would show, so there none are skipped.
fn weight_in_fog(medium: Medium, reach: f32, step: u32) -> f32 {
    if medium.gas != NOTHING || settings.jittered != 0u {
        return 1.0;
    }
    let chance = clamp(8.0 * (1.0 - exp(-medium.scatter * reach)), 0.1, 1.0);
    let key = vec2(settings.seed, 0x40000000u ^ random_group);
    let drawn = fraction(random_at(key, vec2(settings.pass_number, step))).x;
    return select(0.0, 1.0 / chance, drawn < chance);
}

// The tiles of 8 by 8 pixels in an order that jumps about. So every piece of a pass has some of the
// simple and some of the difficult parts of the picture, and takes about as long as the others.
// The factor is a prime number, and no picture has that many tiles side by side.
fn nth_tile(number: u32) -> vec2<u32> {
    let across = (settings.width + 7u) / 8u;
    let tile = number * 7919u % (across * ((settings.height + 7u) / 8u));
    return vec2(tile % across, tile / across);
}
