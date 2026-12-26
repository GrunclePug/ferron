// When light arrives.
//
// Each path adds up how far it has come, as the way that light goes in a vacuum in the same time. In
// glass that is longer than the straight line by the group index, which differs from colour to
// colour. The time of a path from a lamp to the eye is then that of its two ends and of what is
// between them. The file after this one says what happens with it: `volume_slices.wgsl` or
// `volume_gate.wgsl`.

struct Clock {
    // When the first slice begins and how long each one is, as ways in metres.
    start: f32,
    step: f32,
    slices: u32,
    // 1 if the way from the first place that the eye sees to the eye counts.
    whole: u32,
    // How far from the middle of the scene light from the Sun and the sky is at the start.
    far: f32,
    // Whole numbers in a slice for one unit of light.
    unit: f32,
    // The middle and the length of the pulse, and how much of all other light to add.
    now: f32,
    pulse: f32,
    still: f32,
    pad_a: f32,
    pad_b: f32,
    pad_c: f32,
    // Group index of each thing at the four wavelengths.
    groups: array<vec4<f32>, 48>,
}

@group(0) @binding(13) var<uniform> clock: Clock;
// How far light has come at each mark.
@group(0) @binding(14) var<storage, read_write> mark_ways: array<vec4<f32>>;

var<private> way: Light;
var<private> way_pixel: u32;
// Whether all of the path counts, not only what comes after its first turn.
var<private> every_way: bool;
var<private> kept_weight: f32;

fn start_way(pixel: u32, so_far: f32, all: bool) {
    way = Light(so_far);
    way_pixel = pixel;
    every_way = all || clock.whole == 1u;
    kept_weight = 1.0;
}

// How far light from a distant lamp has come where its paths start.
fn from_afar(lamp: u32) -> f32 {
    return select(0.0, clock.far - settings.farthest, scene.lamps[lamp].disc > 0.0);
}

fn group_in(solids: u32) -> Light {
    if solids == 0u {
        return Light(1.0);
    }
    return clock.groups[countTrailingZeros(solids)];
}

fn way_from(solids: u32, place: vec3<f32>, length: f32) -> Light {
    var far = length;
    if settings.mass.w > 0.0 {
        far *= bent_index(place);
    }
    return far * group_in(solids);
}

// Go this far on a straight piece.
fn tick(walk: Walk, length: f32) {
    if every_way || walk.turned {
        way += way_from(walk.solids, walk.place, length);
    }
}

// Go along a curve that light in a vacuum far from any mass would take this long for.
fn tick_bent(walk: Walk, slowed: f32) {
    if every_way || walk.turned {
        way += slowed * group_in(walk.solids);
    }
}

// Light from a fog counts this many times.
fn weigh_kept(weight: f32) {
    kept_weight = weight;
}

fn way_in(v: Vertex, length: f32) -> Light {
    return way_from(v.solids, v.place, length);
}

// From the Sun and the sky, light comes in flat waves. They are where they are at the start.
fn way_through(place: vec3<f32>, toward: vec3<f32>) -> Light {
    return Light(clock.far - dot(place - settings.middle, toward));
}

fn way_to_lamp(v: Vertex, lamp: u32, at: Aim) -> Light {
    if scene.lamps[lamp].disc > 0.0 {
        return way_through(v.place, at.along);
    }
    return way_in(v, at.distance);
}

fn way_to_sky(walk: Walk, place: vec3<f32>) -> Light {
    if every_way || walk.turned {
        return way_through(place, walk.along);
    }
    return Light(0.0);
}

fn way_of_mark(slot: u32) -> Light {
    return mark_ways[slot];
}

fn leave_way(slot: u32) {
    mark_ways[slot] = way;
}

// Light that arrives at the eye on this path after some more way. Returns how much of it goes on the
// film, without the factor.
fn keep(light: Light, factor: Light, more: Light) -> Light {
    return keep_at(way_pixel, light, factor * kept_weight, way + more);
}

// The same for light that a path from a lamp sends to a pixel.
fn keep_splat(pixel: u32, light: Light, v: Vertex, distance: f32) -> Light {
    return keep_at(pixel, light, Light(1.0), way + select(Light(0.0), way_in(v, distance), clock.whole == 1u));
}
