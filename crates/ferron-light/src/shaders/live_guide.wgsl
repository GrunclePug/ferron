// Where light comes from in a part of the world that is a few cells wide. Rays that look for light go
// there more often, which makes less noise for the same work (Müller and others 2017, "Practical Path
// Guiding"). The best chance of a direction goes with the root of the mean square of its light (Rath
// and others 2020).

const TURNS = 16u;
const WAYS = 256u;              // TURNS * TURNS, of the same size, in the order of `sky_direction`
const GUIDE_SLOTS = 8u;
// How much larger they are than cells, as a power of two.
const GUIDE_LARGER = 2;
// Part of the rays that follow a guide. The others go everywhere, for light that nobody has found yet.
const GUIDED = 0.6;

struct Guide {
    key: atomic<u32>,                   // 0 if it is free
    last: atomic<u32>,                  // the picture that used it
    trust: f32,                         // pictures that it learned from, or 0 before it can be used
    pad: u32,
    found: array<atomic<u32>, WAYS>,    // in this picture
    mean: array<f32, WAYS>,
    up_to: array<f32, WAYS>,            // chance of this way and those before
}

@group(0) @binding(14) var<storage, read_write> guides: array<Guide>;

// The guide for a place. It gets made if there is none.
fn guide_at(number: u32, at: vec3<f32>, flat: vec3<f32>) -> u32 {
    let h = hash_of(where_is(number, at, flat, false, GUIDE_LARGER));
    let first = (h.x / SLOTS) % (arrayLength(&guides) / GUIDE_SLOTS) * GUIDE_SLOTS;
    for (var i = 0u; i < GUIDE_SLOTS; i++) {
        let g = first + i;
        var key = atomicLoad(&guides[g].key);
        for (var again = 0u; key == 0u && again < 8u; again++) {
            let tried = atomicCompareExchangeWeak(&guides[g].key, 0u, h.y);
            key = select(tried.old_value, h.y, tried.exchanged);
        }
        if key == h.y {
            atomicStore(&guides[g].last, live.frame);
            return g;
        }
    }
    return NONE;
}

fn can_guide(g: u32) -> bool {
    return g != NONE && guides[g].trust > 0.0;
}

fn guide_part(g: u32, way: u32) -> f32 {
    let before = select(0.0, guides[g].up_to[max(way, 1u) - 1u], way > 0u);
    return guides[g].up_to[way] - before;
}

fn way_of(along: vec3<f32>) -> u32 {
    let at = min(vec2<u32>(on_sky(along) * f32(TURNS)), vec2(TURNS - 1u));
    return at.y * TURNS + at.x;
}

// The chance of a direction for rays that go off a surface into every direction as they are needed.
fn guided_chance(g: u32, cosine: f32, along: vec3<f32>) -> f32 {
    let plain = max(cosine, 0.0) / PI;
    if !can_guide(g) {
        return plain;
    }
    return mix(plain, guide_part(g, way_of(along)) * f32(WAYS) / (4.0 * PI), GUIDED);
}

fn guided_way(g: u32, normal: vec3<f32>, dice: vec4<f32>) -> vec3<f32> {
    if !can_guide(g) || dice.x >= GUIDED {
        return around(normal, dice.yz);
    }
    let wanted = dice.x / GUIDED;
    var low = 0u;
    var high = WAYS;
    while high - low > 1u {
        let middle = (low + high) / 2u;
        if guides[g].up_to[middle - 1u] <= wanted { low = middle; } else { high = middle; }
    }
    return sky_direction((vec2(f32(low % TURNS), f32(low / TURNS)) + dice.yz) / f32(TURNS));
}

// Tell a guide what came from a direction: the light times the cosine over the root of its chance, in
// cd/m².
fn teach_guide(g: u32, way: u32, much: f32, dice: f32) {
    let light = much / live.white;
    atomicAdd(&guides[g].found[way], u32(min(light * light * 4096.0, 4e6) + dice));
}
