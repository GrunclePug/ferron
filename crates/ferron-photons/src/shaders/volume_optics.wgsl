// Light that is a wave: paths that carry their polarisation, and surfaces that change it.
//
// The same functions as in `volume/optics/polar.rs`, in f32 and for the four wavelengths at once.
//
// A path from a lamp carries the polarisation of its light. A path from the eye carries that of light
// which would leave the eye the same way backwards. All matter here does the same to light in both
// directions (reciprocity), so both paths go through the same functions, and where they meet, `joined`
// says how much of the light the eye gets.

// Polarisation of the light of a path, as parts of its strength: `q` along `side` and not across it,
// `u` halfway between, `v` turning like a right hand around the direction.
struct Polar {
    // At right angles to the direction.
    side: vec3<f32>,
    q: Light,
    u: Light,
    v: Light,
}

// Of the path that is followed.
var<private> polar: Polar;
// Where it meets the surface whose reflection `mirrored` is asked for. A film can have another
// thickness at each place.
var<private> optic_place: vec3<f32>;

fn place_optic(place: vec3<f32>) {
    optic_place = place;
}

// What something does to light, in a frame whose `side` lies along one of the two parts of the field
// that it doesn't mix. `whole` and `cross` are for light without polarisation, `keep` is what stays of
// the difference between both parts, and `re` and `im` turn `u` and `v` into each other.
struct Change {
    whole: Light,
    cross: Light,
    keep: Light,
    re: Light,
    im: Light,
}

// From the factors for the field along `side` and across it.
fn change_of(a_re: Light, a_im: Light, b_re: Light, b_im: Light) -> Change {
    let a = a_re * a_re + a_im * a_im;
    let b = b_re * b_re + b_im * b_im;
    let whole = 0.5 * (a + b);
    return Change(whole, 0.5 * (a - b), whole, a_re * b_re + a_im * b_im, a_re * b_im - a_im * b_re);
}

// From the parts of the energy, for fields that stay in step.
fn change_by(a: Light, b: Light) -> Change {
    let whole = 0.5 * (a + b);
    return Change(whole, 0.5 * (a - b), whole, sqrt(max(a * b, Light(0.0))), Light(0.0));
}

// The same polarisation in a frame with another side. Both sides are at right angles to `along`.
fn seen_from(p: Polar, along: vec3<f32>, side: vec3<f32>) -> Polar {
    let cosine = dot(side, p.side);
    let sine = dot(side, cross(along, p.side));
    let twice = cosine * cosine - sine * sine;
    let both = 2.0 * cosine * sine;
    return Polar(side, p.q * twice + p.u * both, p.u * twice - p.q * both, p.v);
}

// Part of the light that goes on after a change, for light with a polarisation in the same frame.
fn left_by(change: Change, p: Polar) -> Light {
    return max(change.whole + change.cross * p.q, Light(0.0));
}

// The polarisation after a change that leaves this part of the light.
fn changed(change: Change, p: Polar, left: Light) -> Polar {
    let scale = select(Light(0.0), 1.0 / max(left, Light(1e-20)), left > Light(1e-12));
    return Polar(
        p.side,
        (change.cross + change.keep * p.q) * scale,
        (change.re * p.u - change.im * p.v) * scale,
        (change.im * p.u + change.re * p.v) * scale,
    );
}

// A direction at right angles to both, or to the first alone if they are the same.
fn across(along: vec3<f32>, other: vec3<f32>) -> vec3<f32> {
    let side = cross(along, other);
    let square = dot(side, side);
    if square > 1e-10 {
        return side / sqrt(square);
    }
    return frame(along)[0];
}

// Part of the light of a path from a lamp along `along` that arrives, if a path from the eye meets it
// the other way.
fn joined(lamp: Polar, along: vec3<f32>, eye: Polar) -> Light {
    let there = seen_from(eye, -along, lamp.side);
    // Seen from behind, halfway to one side is halfway to the other.
    return max(1.0 + lamp.q * there.q - lamp.u * there.u + lamp.v * there.v, Light(0.0));
}

// What an optic is, from its first row in `tables`.
const SHEER: u32 = 6u;

const POLARISER: u32 = 1u;
const PLATE: u32 = 2u;
const SKIN: u32 = 3u;

// First row of what an optic is made of. Other things have a zero there.
fn optic_of(thing: u32) -> u32 {
    return select(scene.things[thing].lamp, 0u, scene.things[thing].matter == LAMP);
}

// The rows for the whole scene.
//
//     0: q, v and strength behind the filter of the camera, most polarisation of the sky
//     1: the direction that the filter stops, and whether there is one
//     2: towards the Sun, and the square of a distance on the ball around, a little beyond its edge
//     3: first row of the tables of clouds, and of those of ice
fn start_polar(along: vec3<f32>, eye: bool) -> f32 {
    let filter_row = tables[OPTIC_ROWS];
    let stopped = tables[OPTIC_ROWS + 1u];
    if !eye || stopped.w == 0.0 {
        polar = Polar(frame(along)[0], Light(0.0), Light(0.0), Light(0.0));
        return 1.0;
    }
    polar = Polar(across(along, stopped.xyz), Light(filter_row.x), Light(0.0), Light(filter_row.y));
    return filter_row.z;
}

// Keep the frame of a path that bends without meeting anything. In the space around a mass at rest, a
// path stays in a plane, and so does what stands across the plane.
fn carry_polar(before: vec3<f32>, after: vec3<f32>) {
    let normal = cross(before, after);
    let square = dot(normal, normal);
    if square < 1e-14 {
        return;
    }
    let axis = normal / sqrt(square);
    polar = seen_from(polar, before, axis);
}

// Light from a clear sky is polarised, most of all at right angles to the Sun (Rayleigh). Light that
// the air scatters more than once lowers that, and is the reason for `most`.
fn polar_sky(along: vec3<f32>) -> Light {
    let most = tables[OPTIC_ROWS].w;
    if most == 0.0 {
        return Light(1.0);
    }
    let sun = tables[OPTIC_ROWS + 2u].xyz;
    let cosine = dot(sun, along);
    let part = most * (1.0 - cosine * cosine) / (1.0 + cosine * cosine);
    // The field stands across the plane of the Sun and the place in the sky.
    let there = seen_from(polar, along, across(along, sun));
    return max(1.0 + part * there.q, Light(0.0));
}

// What Fresnel's equations say about a surface.
struct Fresnel {
    reflected: Change,
    through: Change,
}

// `ratio` is the index in front over the one behind. The formulas are those of `fresnel`.
fn fresnel_both(cosine: f32, ratio: Light) -> Fresnel {
    let square = 1.0 - ratio * ratio * (1.0 - cosine * cosine);
    let whole = square <= Light(0.0);
    let behind = sqrt(abs(square));
    // Without total reflection, both are real.
    let s_under = 1.0 / (ratio * cosine + behind);
    let p_under = 1.0 / (cosine + ratio * behind);
    let s = (ratio * cosine - behind) * s_under;
    let p = (cosine - ratio * behind) * p_under;
    let flow = 4.0 * ratio * cosine * behind;
    var both = Fresnel(
        change_of(s, Light(0.0), p, Light(0.0)),
        change_by(flow * s_under * s_under, flow * p_under * p_under),
    );
    if any(whole) {
        // All is reflected, and the two parts fall behind by different angles: (a - i b) / (a + i b)
        // with a = ratio cosine and b = behind, and with a = cosine and b = ratio behind.
        let sa = ratio * cosine;
        let sb = behind;
        let pa = Light(cosine);
        let pb = ratio * behind;
        let s_long = 1.0 / (sa * sa + sb * sb);
        let p_long = 1.0 / (pa * pa + pb * pb);
        let all = change_of(
            (sa * sa - sb * sb) * s_long, -2.0 * sa * sb * s_long,
            (pa * pa - pb * pb) * p_long, -2.0 * pa * pb * p_long,
        );
        both.reflected.whole = select(both.reflected.whole, Light(1.0), whole);
        both.reflected.cross = select(both.reflected.cross, Light(0.0), whole);
        both.reflected.keep = select(both.reflected.keep, Light(1.0), whole);
        both.reflected.re = select(both.reflected.re, all.re, whole);
        both.reflected.im = select(both.reflected.im, all.im, whole);
        both.through.whole = select(both.through.whole, Light(0.0), whole);
        both.through.cross = select(both.through.cross, Light(0.0), whole);
        both.through.keep = select(both.through.keep, Light(0.0), whole);
        both.through.re = select(both.through.re, Light(0.0), whole);
    }
    return both;
}

// Reflection by a metal with the index `n + i k`, over that of what is in front.
fn fresnel_absorbing(cosine: f32, n: Light, k: Light) -> Change {
    // The index times the cosine behind the surface, a + i b.
    let e_re = n * n - k * k;
    let e_im = 2.0 * n * k;
    let square = e_re - (1.0 - cosine * cosine);
    let long = sqrt(square * square + e_im * e_im);
    let a = sqrt(max(0.5 * (long + square), Light(0.0)));
    let b = sqrt(max(0.5 * (long - square), Light(0.0)));
    // (cosine - (a + i b)) / (cosine + (a + i b))
    let s_long = 1.0 / ((cosine + a) * (cosine + a) + b * b);
    let s_re = (cosine * cosine - a * a - b * b) * s_long;
    let s_im = -2.0 * cosine * b * s_long;
    // (e cosine - (a + i b)) / (e cosine + (a + i b))
    let c_re = e_re * cosine;
    let c_im = e_im * cosine;
    let p_long = 1.0 / ((c_re + a) * (c_re + a) + (c_im + b) * (c_im + b));
    let p_re = (c_re * c_re - a * a + c_im * c_im - b * b) * p_long;
    let p_im = 2.0 * (c_im * a - c_re * b) * p_long;
    return change_of(s_re, s_im, p_re, p_im);
}

// Reflection of something that lets no light through, from a medium with an index.
fn mirrored(thing: u32, cosine: f32, index: Light) -> Change {
    let colour = scene.things[thing].colour;
    if FILMS && optic_of(thing) != 0u {
        return film_mirror(thing, optic_place, cosine, index, Wave(colour, scene.things[thing].other));
    }
    if scene.things[thing].matter == METAL {
        return fresnel_absorbing(cosine, colour / index, scene.things[thing].other / index);
    }
    // As something that conducts without any loss.
    return Change(colour, Light(0.0), colour, -colour, Light(0.0));
}

// Part of the light without polarisation that a coated surface reflects.
fn optic_shine(thing: u32, cosine: f32) -> Light {
    return mirrored(thing, cosine, Light(1.0)).whole;
}

// Go on with one of two ways, which had this chance.
fn take(walk: ptr<function, Walk>, left: Light, chance: f32) {
    (*walk).light *= left / chance;
}

// Chance to follow what a surface reflects, if that is this part of the light. A film or a pane reflects
// little, but often that is what one looks at, so the first pieces of a path from the eye go there more
// often than the light does.
fn chance_to_reflect(part: f32, least: f32, eye: bool, bounces: u32) -> f32 {
    if !eye || bounces > 2u || part <= 0.0 || part >= 1.0 {
        return part;
    }
    return clamp(part, least, 0.75);
}

// Choose which wavelength goes on alone, if they part. Returns 4 if none has light.
fn choose_one(through: Light) -> u32 {
    var left = split * dot(through, Light(1.0));
    var one = 3u;
    for (var i = 0u; i < 3u; i++) {
        if left < through[i] {
            one = i;
            break;
        }
        left -= through[i];
    }
    return select(one, 4u, through[one] <= 0.0);
}

// What `cross_smooth` does, for light with polarisation.
fn cross_optic(walk: ptr<function, Walk>, hit: Hit, eye: bool) -> bool {
    let along = (*walk).along;
    let matter = scene.things[hit.thing].matter;
    optic_place = (*walk).place;
    if CRYSTALS && is_crystal(hit.thing) {
        return cross_crystal(walk, hit, eye);
    }
    if GRATINGS && is_grating(hit.thing) {
        return cross_grating(walk, hit);
    }
    let sum_cosine = clamp(abs(dot(hit.normal, along)), 0.0, 1.0);
    if matter == SHEER {
        let normal = select(hit.normal, -hit.normal, dot(hit.normal, along) > 0.0);
        let sum = arrive(*walk, sum_cosine, true);
        if !cross_sheer(walk, hit.thing, normal, sum_cosine, medium_in((*walk).solids).index.x, eye) {
            return false;
        }
        pass_smooth(walk, hit.thing, normal, sum);
        return true;
    }
    let glass = matter == GLASS;
    var after = (*walk).solids;
    let index = medium_in((*walk).solids).index;
    var ratio = Light(0.0);
    if glass {
        after ^= 1u << hit.thing;
        ratio = index / medium_in(after).index;
    }
    let normal = turning_normal(hit, (*walk).place, along, ratio.x);
    let cosine = clamp(-dot(normal, along), 0.0, 1.0);
    let sum = arrive(*walk, cosine, true);
    let side = across(along, normal);
    let arriving = seen_from(polar, along, side);
    (*walk).along = reflect(along, normal);
    if !glass {
        let change = mirrored(hit.thing, cosine, index);
        let left = left_by(change, arriving);
        polar = changed(change, arriving, left);
        (*walk).light *= left;
        pass_smooth(walk, hit.thing, normal, sum);
        return largest((*walk).light) > 0.0;
    }
    var both: Fresnel;
    if FILMS && optic_of(hit.thing) != 0u {
        let below = (((*walk).solids >> hit.thing) & 1u) == 1u;
        let behind = Wave(medium_in(after).index, Light(0.0));
        both = film_at(hit.thing, (*walk).place, cosine, index, behind, below);
    } else {
        both = fresnel_both(cosine, ratio);
    }
    let reflected = left_by(both.reflected, arriving);
    let whole = dot((*walk).light, Light(1.0));
    if whole <= 0.0 {
        return false;
    }
    let part = clamp(dot((*walk).light, reflected) / whole, 0.0, 1.0);
    let chance = chance_to_reflect(part, select(0.1, 0.15, FILMS && optic_of(hit.thing) != 0u), eye, (*walk).bounces);
    if random().x < chance {
        polar = changed(both.reflected, arriving, reflected);
        take(walk, reflected, chance);
    } else {
        let passed = left_by(both.through, arriving);
        let through = (*walk).light * passed;
        polar = changed(both.through, arriving, passed);
        var bend = ratio.x;
        if any(ratio != Light(ratio.x)) {
            let one = choose_one(through);
            if one == 4u {
                return false;
            }
            bend = ratio[one];
            let all = dot(through, Light(1.0)) / (1.0 - chance);
            (*walk).light = select(Light(0.0), Light(all), vec4(0u, 1u, 2u, 3u) == vec4(one));
        } else {
            (*walk).light = through / (1.0 - chance);
        }
        let deeper = sqrt(max(1.0 - bend * bend * (1.0 - cosine * cosine), 0.0));
        (*walk).along = normalize(bend * along + (bend * cosine - deeper) * normal);
        (*walk).solids = after;
        if eye {
            // Light spreads out when it leaves glass, so its radiance grows inside.
            (*walk).light *= bend * bend;
        }
    }
    pass_smooth(walk, hit.thing, normal, sum);
    return true;
}

// What solids do to light between their faces. Returns the part of the light that is left.
fn optic_way(solids: u32, start: vec3<f32>, along: vec3<f32>, distance: f32) -> Light {
    if STRESS {
        strain_way(solids, start, along, distance);
    }
    if CRYSTALS {
        return crystal_left(solids, along, distance);
    }
    return Light(1.0);
}

// What all smooth surfaces do to the rest of a path, as at the end of `cross_smooth`.
fn pass_smooth(walk: ptr<function, Walk>, thing: u32, normal: vec3<f32>, sum: Sum) {
    (*walk).last = thing;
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
}

// Something flat that light goes straight through. Returns false if the path ends.
fn cross_sheer(walk: ptr<function, Walk>, thing: u32, normal: vec3<f32>, cosine: f32, outside: f32, eye: bool) -> bool {
    let row = optic_of(thing);
    let kind = u32(tables[row].x);
    let along = (*walk).along;
    let side = across(along, normal);
    let arriving = seen_from(polar, along, side);
    let light = (*walk).light;
    let whole = dot(light, Light(1.0));
    if whole <= 0.0 {
        return false;
    }
    if FILMS && kind == SKIN {
        let around = medium_in((*walk).solids).index;
        let both = film_at(thing, (*walk).place, cosine, around, Wave(around, Light(0.0)), false);
        let reflected = left_by(both.reflected, arriving);
        let part = clamp(dot(light, reflected) / whole, 0.0, 1.0);
        let chance = chance_to_reflect(part, 0.25, eye, (*walk).bounces);
        if random().x < chance {
            polar = changed(both.reflected, arriving, reflected);
            (*walk).along = reflect(along, normal);
            take(walk, reflected, chance);
        } else {
            let passed = left_by(both.through, arriving);
            polar = changed(both.through, arriving, passed);
            take(walk, passed, 1.0 - chance);
            if scene.things[thing].shape == BALL {
                // Into a bubble, or out of it.
                (*walk).solids ^= 1u << thing;
            }
        }
        return largest((*walk).light) > 0.0;
    }
    // The faces of the sheet, `y` being the index of what holds it.
    let ratio = outside / tables[row].y;
    let face = fresnel_both(cosine, Light(ratio));
    let rs = face.reflected.whole + face.reflected.cross;
    let rp = face.reflected.whole - face.reflected.cross;
    var front: Change;
    var middle: Change;
    var axis: vec3<f32>;
    // Direction and frame inside.
    let deeper = sqrt(max(1.0 - ratio * ratio * (1.0 - cosine * cosine), 0.0));
    let within = normalize(ratio * along + (ratio * cosine - deeper) * normal);
    if kind == POLARISER {
        // What the back face reflects has to pass the sheet twice more, and most of it is lost.
        front = face.through;
        let stopped = turned(scene.things[thing].turn, vec3(0.0, 1.0, 0.0));
        axis = across(within, stopped);
        middle = change_by(Light(tables[row].z), Light(tables[row].w));
    } else {
        // Both faces with all reflections between them, but without interference.
        front = change_by(sqrt((1.0 - rs) / (1.0 + rs)), sqrt((1.0 - rp) / (1.0 + rp)));
        let plate = plate_delay(thing, row, outside * along, normal, within);
        axis = plate.axis;
        middle = Change(Light(1.0), Light(0.0), Light(1.0), cos(plate.delay), sin(plate.delay));
    }
    var back = Change(rs, rs, rs, rs, rs);
    if kind == POLARISER {
        back = face.reflected;
    } else {
        back = change_by(2.0 * rs / (1.0 + rs), 2.0 * rp / (1.0 + rp));
        back.re *= sign(face.reflected.re);
    }
    let reflected = left_by(back, arriving);
    let part = clamp(dot(light, reflected) / whole, 0.0, 1.0);
    if random().x < part {
        polar = changed(back, arriving, reflected);
        (*walk).along = reflect(along, normal);
        take(walk, reflected, part);
        return true;
    }
    let first = left_by(front, arriving);
    let inside = seen_from(changed(front, arriving, first), within, axis);
    let second = left_by(middle, inside);
    let behind = seen_from(changed(middle, inside, second), within, side);
    let third = left_by(front, behind);
    polar = changed(front, behind, third);
    take(walk, first * second * third, 1.0 - part);
    return largest((*walk).light) > 0.0;
}

// How far one part of the field falls behind the other in a thin crystal, and the direction of the
// part that has the ordinary index.
struct Delay {
    axis: vec3<f32>,
    delay: Light,
}

// `wave` is the direction in front of it, times the index there.
// Row 1 has the ordinary index, row 2 the other one, row 3 the thickness in wavelengths times 2 pi,
// and row 4 the axis of the crystal in the frame of the thing.
fn plate_delay(thing: u32, row: u32, wave: vec3<f32>, normal: vec3<f32>, within: vec3<f32>) -> Delay {
    let ordinary = tables[row + 1u];
    let other = tables[row + 2u];
    let axis = turned(scene.things[thing].turn, tables[row + 4u].xyz);
    // Both waves keep what the wave in front has along the face. `down` is into the plate.
    let down = dot(axis, -normal);
    let flat = wave - dot(normal, wave) * normal;
    let sine = dot(flat, flat);
    let first = sqrt(max(ordinary * ordinary - sine, Light(0.0)));
    // (k c)² (1 / no² - 1 / ne²) + k² / ne² = 1, for k = flat + z down.
    let more = other * other / (ordinary * ordinary) - 1.0;
    let beside = dot(flat, axis);
    let a = 1.0 + more * down * down;
    let b = more * down * beside;
    let c = sine + more * beside * beside - other * other;
    let second = (sqrt(max(b * b - a * c, Light(0.0))) - b) / a;
    return Delay(across(within, axis), tables[row + 3u] * (second - first));
}

// How a place turns light from one direction into another, in the frame whose side is across both.
// Parts of the light that goes that way, as `lobe` gives it.
fn turn_of_light(v: Vertex, out: vec3<f32>, light: Light) -> Change {
    let none = Light(0.0);
    var change = Change(Light(1.0), none, none, none, none);
    if v.thing == NOTHING {
        if CLOUDS && v.lean >= CLOUDS_LEAN {
            return cloud_change(v.lean, -v.back, out);
        }
        return change;
    }
    if scene.things[v.thing].matter == MATTE {
        return change;
    }
    // Facets that reflect once keep the polarisation, as smooth metal does. What bounces between them
    // loses it.
    let c_in = dot(v.normal, v.back);
    let c_out = dot(v.normal, out);
    if c_in <= 0.0 || c_out <= 0.0 {
        return change;
    }
    optic_place = v.place;
    let roughness = scene.things[v.thing].roughness;
    let alpha = roughness * roughness;
    let facet = normalize(v.back + out);
    let c_facet = dot(v.normal, facet);
    let under = c_facet * c_facet * (alpha * alpha - 1.0) + 1.0;
    let density = alpha * alpha / (PI * under * under);
    let once = density / (4.0 * c_in * c_out * (1.0 + masked(c_in, alpha) + masked(c_out, alpha)));
    let glint = mirrored(v.thing, max(dot(v.back, facet), 0.0), Light(1.0));
    let scale = once / max(light, Light(1e-20));
    change.cross = glint.cross * scale;
    change.keep = min(glint.keep * scale, Light(1.0));
    change.re = glint.re * scale;
    change.im = glint.im * scale;
    return change;
}

// Whether light that turns here forgets its polarisation.
fn forgets(v: Vertex) -> bool {
    if v.thing == NOTHING {
        return !CLOUDS || v.lean < CLOUDS_LEAN;
    }
    return scene.things[v.thing].matter == MATTE;
}

// The polarisation of the path after a turn, and the factor for its light.
struct Turn {
    polar: Polar,
    light: Light,
}

fn turned_polar(v: Vertex, out: vec3<f32>, light: Light) -> Turn {
    let along = -v.back;
    let side = across(along, out);
    if forgets(v) {
        return Turn(Polar(side, Light(0.0), Light(0.0), Light(0.0)), Light(1.0));
    }
    let arriving = seen_from(polar, along, side);
    let change = turn_of_light(v, out, light);
    let left = left_by(change, arriving);
    return Turn(changed(change, arriving, left), left);
}

// Turn the path. The factor is for `light`, which `lobe` gives.
fn polar_turn(v: Vertex, out: vec3<f32>, light: Light) -> Light {
    let turn = turned_polar(v, out, light);
    polar = turn.polar;
    return turn.light;
}

// The factor for light without polarisation that arrives from `out`.
fn polar_aim(v: Vertex, out: vec3<f32>, light: Light) -> Light {
    return turned_polar(v, out, light).light;
}
