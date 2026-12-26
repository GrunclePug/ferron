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
    tilt: Tilt,
    // Chances to choose the shine, the base and the other side.
    chances: vec3<f32>,
}

// Bumps turn the normal of a surface that stays where it is. Light that a turned mirror sends into the surface would
// get lost, and leave dark rims. So each bump is a small step: the side that the normal belongs to, and a second one that
// goes straight up from the surface, like a mirror that takes nothing (Schuessler and others 2017). Light can meet the
// second side before the first one and after it. What still goes down then meets more bumps in reality. Here it comes
// out as if from a level mirror, so that nothing gets lost.
struct Tilt {
    is_on: bool,
    side: vec3<f32>,        // where the second side faces
    level: f32,             // cosine and sine between the normal and the surface
    slope: f32,
    share: f32,             // of light that meets the first side at once
    eye: vec3<f32>,         // what the first side sees in the second one
    facing: f32,
    boost: Light,
}

// Which part of the light on its way from or to a direction isn't hidden by the bumps.
fn unhidden(look: Look, along: vec3<f32>) -> f32 {
    let first = max(dot(along, look.normal), 0.0);
    let second = max(dot(along, look.tilt.side), 0.0) * look.tilt.slope;
    return clamp(dot(along, look.flat) * look.tilt.level / max(first + second, 1e-6), 0.0, 1.0);
}

fn tilt_of(look: Look, rough: f32) -> Tilt {
    var tilt: Tilt;
    tilt.level = dot(look.normal, look.flat);
    tilt.is_on = tilt.level < 0.9998 && tilt.level > 0.01;
    if !tilt.is_on {
        return tilt;
    }
    tilt.side = normalize(look.flat * tilt.level - look.normal);
    tilt.slope = sqrt(max(1.0 - tilt.level * tilt.level, 0.0));
    let first = max(dot(look.eye, look.normal), 0.0);
    let second = max(dot(look.eye, tilt.side), 0.0) * tilt.slope;
    tilt.share = first / max(first + second, 1e-6);
    tilt.eye = reflect(look.eye, tilt.side);
    tilt.facing = clamp(dot(tilt.eye, look.normal), 1e-3, 1.0);
    let table = shine_at(tilt.facing, rough);
    tilt.boost = 1.0 + look.straight * (1.0 / max(table.x + table.y, 1e-3) - 1.0);
    return tilt;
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
    if shines > 0.0 {
        look.tilt = tilt_of(look, spot.rough);
    }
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
fn shine_chance(look: Look, half: vec3<f32>, facing: f32) -> f32 {
    let d = facets(dot(look.normal, half), look.alpha);
    return d / (2.0 * (facing + smith(facing, look.alpha)));
}

// The shine of a surface without bumps, times the cosine, and in the last number the chance of the direction.
struct Shine {
    light: Light,
    chance: f32,
}

fn even_shine(look: Look, eye: vec3<f32>, facing: f32, boost: Light, along: vec3<f32>) -> Shine {
    let cosine = dot(look.normal, along);
    if cosine <= 0.0 {
        return Shine(Light(0.0), 0.0);
    }
    let half = normalize(along + eye);
    let d = facets(dot(look.normal, half), look.alpha);
    // Both sides of the microfacets hide each other (Heitz 2014).
    let hidden = 0.5 / (cosine * smith(facing, look.alpha) + facing * smith(cosine, look.alpha));
    return Shine(facet(look, dot(half, along)) * boost * (d * hidden * cosine), shine_chance(look, half, facing));
}

// The shine of bumps for light that comes to their first side from an eye. It gets out at once, or by the second side.
fn stepped_shine(look: Look, eye: vec3<f32>, facing: f32, boost: Light, along: vec3<f32>, share: f32) -> Shine {
    var shine = even_shine(look, eye, facing, boost, along);
    let seen = unhidden(look, along);
    shine.light *= seen;
    shine.chance *= seen;
    if dot(along, look.tilt.side) > 0.0 {
        let once = reflect(along, look.tilt.side);
        let hidden = 1.0 - unhidden(look, once);
        if hidden > 0.0 {
            let more = even_shine(look, eye, facing, boost, once);
            shine.light += more.light * hidden;
            shine.chance += more.chance * hidden;
        }
        let more = even_shine(look, eye, facing, boost, reflect(once, look.flat));
        shine.light += more.light;
        shine.chance += more.chance;
    }
    return Shine(shine.light * share, shine.chance * share);
}

fn shine_of(look: Look, along: vec3<f32>) -> Shine {
    if !look.tilt.is_on {
        return even_shine(look, look.eye, look.facing, look.boost, along);
    }
    let tilt = look.tilt;
    var shine: Shine;
    if tilt.share > 0.0 {
        shine = stepped_shine(look, look.eye, look.facing, look.boost, along, tilt.share);
    }
    if tilt.share < 1.0 {
        let more = stepped_shine(look, tilt.eye, tilt.facing, tilt.boost, along, 1.0 - tilt.share);
        shine.light += more.light;
        shine.chance += more.chance;
    }
    return shine;
}

// How light that comes from the first side of a bump gets out.
fn step_out(look: Look, first: vec3<f32>, dice: f32) -> vec3<f32> {
    var along = first;
    if dice >= unhidden(look, along) {
        along = reflect(along, look.tilt.side);
    }
    return along + max(-2.0 * dot(along, look.flat), 0.0) * look.flat;
}

// Where a facet that an eye sees sends light, or no direction at all if it goes into the surface.
fn facet_way(look: Look, eye: vec3<f32>, dice: vec2<f32>) -> vec3<f32> {
    let along = reflect(-eye, visible_facet(look, eye, dice));
    return select(vec3(0.0), along, dot(along, look.normal) > 0.0);
}

// A direction of the shine. The last number of the dice is for bumps.
fn shine_way(look: Look, dice: vec3<f32>) -> vec3<f32> {
    let share = look.tilt.share;
    if !look.tilt.is_on {
        return facet_way(look, look.eye, dice.xy);
    } else if dice.z < share {
        return step_out(look, facet_way(look, look.eye, dice.xy), dice.z / share);
    }
    return step_out(look, facet_way(look, look.tilt.eye, dice.xy), (dice.z - share) / (1.0 - share));
}

// Where a smooth mirror sends light, and what is left of it.
struct Mirrored {
    along: vec3<f32>,
    light: Light,
}

fn mirrored(look: Look, dice: f32) -> Mirrored {
    var way = Mirrored(reflect(-look.eye, look.normal), Light(0.0));
    var facing = look.facing;
    if look.tilt.is_on {
        let share = look.tilt.share;
        if dice < share {
            way.along = step_out(look, way.along, dice / share);
        } else {
            facing = look.tilt.facing;
            way.along = step_out(look, reflect(-look.tilt.eye, look.normal), (dice - share) / (1.0 - share));
        }
    }
    if dot(way.along, look.flat) > 0.0 {
        way.light = facet(look, facing);
    }
    return way;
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
    if cosine > 0.0 {
        parts.matte_chance = cosine / PI;
        if look.chances.y > 0.0 {
            parts.matte = matte(look, along, cosine) * (1.0 - look.kept) * (1.0 - kept_from(look, cosine))
                / (1.0 - look.kept_mean) * cosine;
        }
    }
    if !look.mirror && look.chances.x > 0.0 {
        let shine = shine_of(look, along);
        parts.shine = shine.light;
        parts.shine_chance = shine.chance;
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
fn visible_facet(look: Look, from_eye: vec3<f32>, dice: vec2<f32>) -> vec3<f32> {
    let base = frame(look.normal);
    let eye = from_eye * base;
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
            let shown = mirrored(look, dice.w);
            way.along = shown.along;
            way.smooth_way = true;
            way.light = shown.light / look.chances.x;
            return way;
        }
        way.along = shine_way(look, dice.yzw);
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

// Glass and water. `from_lamp` is for light that comes from a lamp instead of the eye: what one sees
// gets brighter in glass, because the beams are narrower there, but there isn't more light.
fn scatter_clear(spot: Spot, eye: vec3<f32>, hue: ptr<function, u32>, from_lamp: bool, dice: vec4<f32>) -> Way {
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
        half = visible_facet(look, eye, dice.yz);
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
            if *hue == NONE {
                // The same number once more, as if it had been rolled again.
                way.light *= choose_hue(hue, (dice.x - back) / (1.0 - back));
            }
            bend += matter.spread * world.hues[*hue / 4u][*hue % 4u];
        }
        let ratio = select(1.0 / bend, bend, spot.front);
        let under = 1.0 - (1.0 - cosine * cosine) / (ratio * ratio);
        if under <= 0.0 {
            // Only this wavelength can't get out.
            way.along = reflect(-eye, half);
            return way;
        }
        way.along = normalize(-eye / ratio + half * (cosine / ratio - sqrt(under)));
        if !from_lamp {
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

// What clear matter leaves of light after a distance inside it.
fn deep(matter: u32, distance: f32) -> Light {
    return exp(-matters[matter].deep * distance);
}
