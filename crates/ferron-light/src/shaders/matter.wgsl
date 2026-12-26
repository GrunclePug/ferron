// What surfaces do with light.
//
// Most are opaque: microfacets (GGX, with visible normals after Heitz 2018) that reflect, over a rough
// matte base (EON, Portsmouth and others 2025). What the microfacets keep among themselves is given
// back (Turquin 2019), and the base gets what they let through, the same way in both directions
// (Kelemen and Szirmay-Kalos 2001). Glass and water are chosen by chance where a material is only partly
// clear, so there never is a mix of both.

@group(1) @binding(18) var shine_table: texture_2d<f32>;
@group(1) @binding(19) var smooth_table: sampler;

// Below this roughness, a surface is a perfect mirror.
const MIRROR = 0.04;

// A surface as seen from one side.
struct Look {
    normal: vec3<f32>,
    flat: vec3<f32>,
    skin: f32,
    eye: vec3<f32>,         // where the path came from
    facing: f32,            // cosine between the normal and that
    matte: Light,           // what the base reflects
    through: Light,         // and what comes out on the other side
    straight: Light,        // reflected when one looks straight at it
    dip: Light,             // how much less at a grazing angle (Hoffman 2023)
    boost: Light,           // for light that the microfacets reflect more than once
    kept: Light,            // not let through to the base from the eye's side, and on average
    kept_mean: Light,
    alpha: f32,
    grain: f32,
    mirror: bool,
    // Chances to choose the shine, the base and the other side.
    chances: vec3<f32>,
}

// How much all microfacets together reflect: a factor for `straight`, and what comes on top. The other
// two are averages over all directions.
fn shine_at(facing: f32, rough: f32) -> vec4<f32> {
    let side = vec2<f32>(textureDimensions(shine_table));
    let at = (vec2(facing, rough) * (side - 1.0) + 0.5) / side;
    return textureSampleLevel(shine_table, smooth_table, at, 0.0);
}

fn look_of(spot: Spot, eye: vec3<f32>) -> Look {
    let matter = matters[spot.matter];
    var look: Look;
    look.normal = spot.normal;
    look.flat = spot.flat;
    look.skin = spot.skin;
    look.eye = eye;
    look.facing = clamp(dot(spot.normal, eye), 1e-3, 1.0);
    look.alpha = max(square(spot.rough), 1e-4);
    look.mirror = spot.rough < MIRROR;
    look.grain = matter.grain;
    let plain = square((matter.bend - 1.0) / (matter.bend + 1.0));
    look.straight = mix(Light(plain), spot.colour, spot.metal);
    // The formula has its lowest point at a cosine of 1/7.
    let there = look.straight + (1.0 - look.straight) * pow(6.0 / 7.0, 5.0);
    look.dip = there * (1.0 - mix(Light(1.0), matter.edge, spot.metal)) * (7.0 / pow(6.0 / 7.0, 6.0));
    look.matte = spot.colour * (1.0 - spot.metal);
    look.through = matter.through * (1.0 - spot.metal);
    // Without a difference in the bend there is no surface to shine.
    let shines = select(0.0, 1.0, matter.bend > 1.0 || spot.metal > 0.0);
    let table = shine_at(look.facing, spot.rough) * shines;
    let once = max(table.x + table.y, 1e-3);
    look.boost = 1.0 + look.straight * (1.0 / once - 1.0) * shines;
    look.kept = min((look.straight * table.x + table.y) * look.boost, Light(1.0));
    let mean = max(table.z + table.w, 1e-3);
    look.kept_mean = min((look.straight * table.z + table.w)
        * (1.0 + look.straight * (1.0 / mean - 1.0)), Light(0.999)) * shines;
    look.straight *= shines;
    let weights = vec3(
        bright(look.kept),
        bright(look.matte * (1.0 - look.kept)),
        bright(look.through * (1.0 - look.kept)),
    );
    let sum = weights.x + weights.y + weights.z;
    look.chances = select(vec3(0.0, 1.0, 0.0), weights / sum, sum > 0.0);
    return look;
}

// How much a facet reflects at an angle.
fn facet(look: Look, cosine: f32) -> Light {
    let c = clamp(1.0 - cosine, 0.0, 1.0);
    let c2 = c * c;
    let c5 = c2 * c2 * c;
    let white = select(0.0, 1.0, any(look.straight > vec4(0.0)));
    return max(look.straight + (white - look.straight) * c5 - look.dip * cosine * c5 * c, Light(0.0));
}

fn smith(cosine: f32, alpha: f32) -> f32 {
    return sqrt(alpha * alpha + (1.0 - alpha * alpha) * cosine * cosine);
}

fn facets(cosine: f32, alpha: f32) -> f32 {
    let a = alpha * alpha;
    let d = cosine * cosine * (a - 1.0) + 1.0;
    return a / (PI * d * d);
}

// Directions of the shine for the chance with which they are chosen.
fn shine_chance(look: Look, half: vec3<f32>) -> f32 {
    let d = facets(dot(look.normal, half), look.alpha);
    return d / (2.0 * (look.facing + smith(look.facing, look.alpha)));
}

// How much of the light a rough matte surface reflects into one direction (EON).
fn matte_whole(cosine: f32, grain: f32) -> f32 {
    let c = 1.0 - cosine;
    let g = c * (0.0571085289 + c * (0.491881867 + c * (-0.332181442 + c * 0.0714429953)));
    return (1.0 + grain * g) / (1.0 + (0.5 - 2.0 / (3.0 * PI)) * grain);
}

// The matte base for unit light, without the cosine.
fn matte(look: Look, along: vec3<f32>, cosine: f32) -> Light {
    let r = look.grain;
    if r == 0.0 {
        return look.matte / PI;
    }
    let one = 0.5 - 2.0 / (3.0 * PI);
    let s = dot(along, look.eye) - cosine * look.facing;
    let t = select(s, s / max(cosine, look.facing), s > 0.0);
    let a = 1.0 / (1.0 + one * r);
    let mean = a * (1.0 + (2.0 / 3.0 - 28.0 / (15.0 * PI)) * r);
    let once = look.matte / PI * a * (1.0 + r * t);
    let more = look.matte * look.matte * mean / (1.0 - look.matte * (1.0 - mean));
    let lost = max(1.0 - matte_whole(cosine, r), 1e-7) * max(1.0 - matte_whole(look.facing, r), 1e-7)
        / max(1.0 - mean, 1e-7);
    return once + more / PI * lost;
}

// Light that comes from a direction and goes to the eye, times the cosine, by the base (or what comes
// through) and by the shine, each with the chance of the direction. Perfect mirrors don't count.
struct Parts {
    matte: Light,
    matte_chance: f32,
    shine: Light,
    shine_chance: f32,
}

fn parts_of(look: Look, along: vec3<f32>) -> Parts {
    let cosine = dot(look.normal, along);
    var parts: Parts;
    if dot(look.flat, along) <= 0.0 {
        // The other side of a sheet.
        let c = max(-cosine, 0.0);
        parts.matte = look.through * (1.0 - look.kept) * (1.0 - kept_from(look, c)) / (1.0 - look.kept_mean) * c / PI;
        parts.matte_chance = c / PI;
        return parts;
    }
    if cosine <= 0.0 {
        return parts;
    }
    parts.matte_chance = cosine / PI;
    if look.chances.y > 0.0 {
        parts.matte = matte(look, along, cosine) * (1.0 - look.kept) * (1.0 - kept_from(look, cosine))
            / (1.0 - look.kept_mean) * cosine;
    }
    if !look.mirror && look.chances.x > 0.0 {
        let half = normalize(along + look.eye);
        let d = facets(dot(look.normal, half), look.alpha);
        // Both sides of the microfacets hide each other (Heitz 2014).
        let hidden = 0.5 / (cosine * smith(look.facing, look.alpha) + look.facing * smith(cosine, look.alpha));
        parts.shine = facet(look, dot(half, along)) * look.boost * (d * hidden * cosine);
        parts.shine_chance = shine_chance(look, half);
    }
    return parts;
}

// All of it, with the chance that `scatter` chooses this direction.
struct Value {
    light: Light,
    chance: f32,
}

fn value_of(look: Look, along: vec3<f32>) -> Value {
    let parts = parts_of(look, along);
    let base = select(look.chances.z, look.chances.y, dot(look.flat, along) > 0.0);
    return Value(
        parts.matte + parts.shine,
        base * parts.matte_chance + look.chances.x * parts.shine_chance,
    );
}

// What the shine keeps from the base for light from another direction.
fn kept_from(look: Look, cosine: f32) -> Light {
    if all(look.straight == vec4(0.0)) {
        return Light(0.0);
    }
    let table = shine_at(cosine, sqrt(look.alpha));
    let once = max(table.x + table.y, 1e-3);
    return min((look.straight * table.x + table.y) * (1.0 + look.straight * (1.0 / once - 1.0)), Light(1.0));
}

// A normal of a facet that one can see (Dupuy and Benyoub 2023).
fn visible_facet(look: Look, dice: vec2<f32>) -> vec3<f32> {
    let base = frame(look.normal);
    let eye = look.eye * base;
    let v = normalize(vec3(eye.xy * look.alpha, max(eye.z, 1e-4)));
    let turn = 2.0 * PI * dice.x;
    let z = (1.0 - dice.y) * (1.0 + v.z) - v.z;
    let out = sqrt(clamp(1.0 - z * z, 0.0, 1.0));
    let h = vec3(out * cos(turn), out * sin(turn), z) + v;
    return base * normalize(vec3(h.xy * look.alpha, max(h.z, 1e-6)));
}

// Where light goes on.
struct Way {
    along: vec3<f32>,
    light: Light,       // what is left of it
    chance: f32,        // of this direction, or 0 if there was no other
    smooth_way: bool,   // whether a mirror or glass sent it there, so that it still is a beam
}

fn scatter(look: Look, dice: vec4<f32>) -> Way {
    var way: Way;
    if dice.x < look.chances.x {
        if look.mirror {
            way.along = reflect(-look.eye, look.normal);
            way.smooth_way = true;
            if dot(way.along, look.flat) > 0.0 {
                way.light = facet(look, look.facing) / look.chances.x;
            }
            return way;
        }
        way.along = reflect(-look.eye, visible_facet(look, dice.yz));
    } else if dice.x < look.chances.x + look.chances.y {
        way.along = around(look.normal, dice.yz);
    } else {
        way.along = around(-look.normal, dice.yz);
    }
    let value = value_of(look, way.along);
    if value.chance > 0.0 {
        way.light = value.light / value.chance;
        way.chance = value.chance;
    }
    return way;
}

// How much a smooth surface between two clear things reflects. `bend` is that of the other side over
// that of this side.
fn fresnel(cosine: f32, bend: f32) -> f32 {
    let g2 = bend * bend - 1.0 + cosine * cosine;
    if g2 <= 0.0 {
        return 1.0;
    }
    let g = sqrt(g2);
    let a = (g - cosine) / (g + cosine);
    let b = (cosine * (g + cosine) - 1.0) / (cosine * (g - cosine) + 1.0);
    return 0.5 * a * a * (1.0 + b * b);
}

// What a clear sheet lets through. Light goes back and forth between its two sides.
fn sheet_lets(spot: Spot, along: vec3<f32>) -> Light {
    let once = fresnel(abs(dot(spot.normal, along)), matters[spot.matter].bend);
    return spot.colour * (1.0 - 2.0 * once / (1.0 + once));
}

// One of the wavelengths of light, for a path that has all of them. Returns what is left.
fn choose_hue(hue: ptr<function, u32>, dice: f32) -> Light {
    *hue = min(u32(dice * 64.0), 63u);
    return world.parts[*hue];
}

// Who asks where glass and water send light: a lamp, an eye whose picture has to be right in the end, or
// one that wants a picture at once.
const PHOTON = 0u;
const EXACT = 1u;
const QUICK = 2u;
// Unless a picture has to be exact, all colours go the same way as long as they would part by less than the
// first angle in radians, and never from the second one on.
const TOGETHER = vec2(0.010, 0.016);

// Glass and water. What one sees gets brighter in glass, because the beams are narrower there, but there
// isn't more light, so photons don't.
fn scatter_clear(spot: Spot, eye: vec3<f32>, hue: ptr<function, u32>, asks: u32, dice: vec4<f32>) -> Way {
    let matter = matters[spot.matter];
    var way: Way;
    way.smooth_way = true;
    var half = spot.normal;
    let is_rough = spot.rough >= MIRROR;
    var look: Look;
    if is_rough {
        look.normal = spot.normal;
        look.eye = eye;
        look.facing = max(dot(spot.normal, eye), 1e-3);
        look.alpha = square(spot.rough);
        half = visible_facet(look, dice.yz);
        way.smooth_way = false;
    }
    let cosine = max(dot(half, eye), 1e-4);
    if matter.thin == 1u {
        let once = fresnel(cosine, matter.bend);
        let back = 2.0 * once / (1.0 + once);
        let mirrored = reflect(-eye, half);
        if dice.x < back {
            way.along = mirrored;
            way.light = Light(1.0);
        } else {
            way.along = select(-eye, mirrored - 2.0 * dot(mirrored, spot.normal) * spot.normal, is_rough);
            way.light = spot.colour;
        }
        if (dot(way.along, spot.flat) > 0.0) != (dice.x < back) {
            way.light = Light(0.0);
        }
        return way;
    }
    let mean = select(1.0 / matter.bend, matter.bend, spot.front);
    let back = fresnel(cosine, mean);
    if dice.x < back {
        way.along = reflect(-eye, half);
        way.light = Light(1.0);
        if dot(way.along, spot.flat) <= 0.0 {
            way.light = Light(0.0);
        }
    } else {
        way.light = spot.colour;
        var bend = matter.bend;
        if matter.spread > 0.0 {
            // The same number once more, as if it had been rolled again.
            var again = (dice.x - back) / (1.0 - back);
            if *hue == NONE && asks != EXACT {
                let ratio = select(1.0 / bend, bend, spot.front);
                let sine = (1.0 - cosine * cosine) / (ratio * ratio);
                let wide = matter.spread * (world.hues[0].x - world.hues[15].w);
                let part = wide / bend * sqrt(sine / max(1.0 - sine, 1e-4));
                let chance = clamp((part - TOGETHER.x) / (TOGETHER.y - TOGETHER.x), 0.0, 1.0);
                again = select(-1.0, again / max(chance, 1e-6), again < chance);
            }
            if *hue == NONE && again >= 0.0 {
                way.light *= choose_hue(hue, again);
            }
            if *hue != NONE {
                bend += matter.spread * world.hues[*hue / 4u][*hue % 4u];
            }
        }
        let ratio = select(1.0 / bend, bend, spot.front);
        let under = 1.0 - (1.0 - cosine * cosine) / (ratio * ratio);
        if under <= 0.0 {
            // Only this wavelength can't get out.
            way.along = reflect(-eye, half);
            return way;
        }
        way.along = normalize(-eye / ratio + half * (cosine / ratio - sqrt(under)));
        if asks != PHOTON {
            way.light /= ratio * ratio;
        }
        if dot(way.along, spot.flat) >= 0.0 {
            way.light = Light(0.0);
        }
    }
    if is_rough {
        // What other facets hide on the way out.
        let c = abs(dot(spot.normal, way.along));
        let a = look.alpha * look.alpha;
        let out = 2.0 * c / max(c + sqrt(a + (1.0 - a) * c * c), 1e-6);
        let both = smith_both(look.facing, c, look.alpha);
        let first = 2.0 * look.facing / (look.facing + smith(look.facing, look.alpha));
        way.light *= select(out, min(both / max(first, 1e-6), 1.0), dice.x < back);
    }
    return way;
}

// Part of the facets that both directions see, on the same side.
fn smith_both(a: f32, b: f32, alpha: f32) -> f32 {
    return 2.0 * a * b / max(b * smith(a, alpha) + a * smith(b, alpha), 1e-6);
}

// What clear matter leaves of light after a distance inside it. NONE is air.
fn deep(matter: u32, distance: f32) -> Light {
    if matter == NONE {
        return Light(1.0);
    }
    return exp(-matters[matter].deep * distance);
}

// The clear matter that a ray is in, and what is around that, like water around a ball of glass. NONE is
// air. Nothing has more than two around it here.
const IN_AIR = vec2(NONE, NONE);

fn has_inside(thing: u32) -> bool {
    let matter = things[thing].matter;
    return matters[matter].thin == 0u && matters[matter].clear > 0.0 && things[thing].closed != 0u;
}

// What a place is in: what a ray from there leaves first.
fn clear_around(at: vec3<f32>) -> vec2<u32> {
    if world.depths == 0u {
        return IN_AIR;
    }
    // Up, but not along any edges.
    const UP = vec3(0.0132, 0.9998, 0.0171);
    let met = first_met_of(CLEAR, at, UP, 0.0, FAR);
    if met.distance < 0.0 || !has_inside(met.placed) || look_at(met, UP, 0.0).front {
        return IN_AIR;
    }
    return vec2(things[met.placed].matter, NONE);
}

// What is left of light on its way to what it met. A ray that meets the back of something was in it.
fn left_of(spot: Spot, inside: vec2<u32>) -> Light {
    return deep(select(inside.x, spot.matter, !spot.front && has_inside(spot.thing)), spot.distance);
}

// The same for where it goes from there.
fn inside_after(spot: Spot, along: vec3<f32>, inside: vec2<u32>) -> vec2<u32> {
    if !has_inside(spot.thing) {
        return inside;
    }
    let is_known = inside.x == spot.matter;
    if dot(along, spot.flat) < 0.0 {
        if spot.front {
            return vec2(spot.matter, inside.x);
        }
        return vec2(select(NONE, inside.y, is_known), NONE);
    }
    if spot.front {
        return inside;
    }
    return vec2(spot.matter, select(NONE, inside.y, is_known));
}
