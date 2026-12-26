// Solid crystals with one axis. The same as in `volume/optics/crystal.rs`, in f32.
//
// A path in a crystal is one of its two waves, and has one wavelength.

const CRYSTAL: u32 = 6u;

const ORDINARY: u32 = 1u;
const OTHER: u32 = 2u;

// Which wave the path is while it is in a crystal.
var<private> crystal_wave: u32;

fn c_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn c_div(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y) / dot(b, b);
}

// The root of a real number that fades if it isn't real.
fn c_root(square: f32) -> vec2<f32> {
    let root = sqrt(abs(square));
    return select(vec2(0.0, root), vec2(root, 0.0), square >= 0.0);
}

// Complex fields of a wave: the electric one, and the magnetic one.
struct Beam {
    e_re: vec3<f32>,
    e_im: vec3<f32>,
    h_re: vec3<f32>,
    h_im: vec3<f32>,
}

// `flat` is the direction of the wave along the face, times the index, and `into` the way that it leaves
// the face.
fn crystal_beam(wave: u32, index: vec2<f32>, axis: vec3<f32>, flat: vec3<f32>, into: vec3<f32>) -> Beam {
    let o2 = index.x * index.x;
    let e2 = index.y * index.y;
    let square = dot(flat, flat);
    var deep: vec2<f32>;
    if wave == ORDINARY {
        deep = c_root(o2 - square);
    } else {
        let more = e2 / o2 - 1.0;
        let beside = dot(flat, axis);
        let down = dot(into, axis);
        let a = 1.0 + more * down * down;
        let b = more * beside * down;
        let c = square + more * beside * beside - e2;
        deep = (c_root(b * b - a * c) - vec2(b, 0.0)) / a;
    }
    let k_re = flat + deep.x * into;
    let k_im = deep.y * into;
    var e_re = cross(k_re, axis);
    var e_im = cross(k_im, axis);
    if dot(e_re, e_re) + dot(e_im, e_im) < 1e-8 {
        let sides = frame(axis);
        e_re = select(sides[1], sides[0], wave == ORDINARY);
        e_im = vec3(0.0);
    } else if wave == OTHER {
        let along = vec2(dot(k_re, axis), dot(k_im, axis));
        e_re = along.x * k_re - along.y * k_im - o2 * axis;
        e_im = along.x * k_im + along.y * k_re;
    }
    let scale = 1.0 / sqrt(dot(e_re, e_re) + dot(e_im, e_im));
    e_re *= scale;
    e_im *= scale;
    return Beam(e_re, e_im, cross(k_re, e_re) - cross(k_im, e_im), cross(k_re, e_im) + cross(k_im, e_re));
}

// Direction of the light of a wave, times its strength.
fn beam_flow(beam: Beam) -> vec3<f32> {
    return cross(beam.e_re, beam.h_re) + cross(beam.e_im, beam.h_im);
}

struct Along {
    e_side: vec2<f32>,
    h_ahead: vec2<f32>,
    e_ahead: vec2<f32>,
    h_side: vec2<f32>,
}

fn beam_along(beam: Beam, side: vec3<f32>, ahead: vec3<f32>) -> Along {
    return Along(
        vec2(dot(beam.e_re, side), dot(beam.e_im, side)),
        vec2(dot(beam.h_re, ahead), dot(beam.h_im, ahead)),
        vec2(dot(beam.e_re, ahead), dot(beam.e_im, ahead)),
        vec2(dot(beam.h_re, side), dot(beam.h_im, side)),
    );
}

// `a x + b y = right` for two equations.
fn c_solve(a: array<vec2<f32>, 2>, b: array<vec2<f32>, 2>, right: array<vec2<f32>, 2>) -> array<vec2<f32>, 2> {
    let whole = c_mul(a[0], b[1]) - c_mul(a[1], b[0]);
    return array(
        c_div(c_mul(right[0], b[1]) - c_mul(right[1], b[0]), whole),
        c_div(c_mul(a[0], right[1]) - c_mul(a[1], right[0]), whole),
    );
}

// Fields behind a face for each of the two parts of the field in front, across and within the plane.
struct Entered {
    side: vec3<f32>,
    // Reflected.
    across: array<vec2<f32>, 2>,
    within: array<vec2<f32>, 2>,
    ordinary: array<vec2<f32>, 2>,
    other: array<vec2<f32>, 2>,
    ordinary_way: vec3<f32>,
    other_way: vec3<f32>,
}

// `normal` points to where the light comes from.
fn enter_crystal(outside: f32, index: vec2<f32>, axis: vec3<f32>, normal: vec3<f32>, along: vec3<f32>) -> Entered {
    let side = across(along, normal);
    let ahead = cross(normal, side);
    let cosine = max(-dot(along, normal), 1e-4);
    let flat = outside * (along + cosine * normal);
    let deep = outside * cosine;
    let turn = dot(cross(-normal, side), ahead);
    let first = crystal_beam(ORDINARY, index, axis, flat, -normal);
    let second = crystal_beam(OTHER, index, axis, flat, -normal);
    let a = beam_along(first, side, ahead);
    let b = beam_along(second, side, ahead);
    let s = deep * turn;
    let p = s / (outside * outside);
    let a_rows = array(a.h_ahead + s * a.e_side, a.e_ahead - p * a.h_side);
    let b_rows = array(b.h_ahead + s * b.e_side, b.e_ahead - p * b.h_side);
    let flows = array(beam_flow(first), beam_flow(second));
    let root_a = sqrt(max(-dot(flows[0], normal) / deep, 0.0));
    let root_b = sqrt(max(-dot(flows[1], normal) / deep, 0.0));
    var entered: Entered;
    entered.side = side;
    entered.ordinary_way = normalize(flows[0]);
    entered.other_way = normalize(flows[1]);
    for (var i = 0u; i < 2u; i++) {
        var right = array(vec2(2.0 * s, 0.0), vec2(0.0));
        if i == 1u {
            right = array(vec2(0.0), vec2(2.0 * s / outside, 0.0));
        }
        let strong = c_solve(a_rows, b_rows, right);
        entered.across[i] = c_mul(a.e_side, strong[0]) + c_mul(b.e_side, strong[1]);
        entered.within[i] = -(c_mul(a.h_side, strong[0]) + c_mul(b.h_side, strong[1])) / outside;
        entered.ordinary[i] = root_a * strong[0];
        entered.other[i] = root_b * strong[1];
    }
    entered.across[0].x -= 1.0;
    entered.within[1].x -= 1.0;
    return entered;
}

struct Leaving {
    // Outside: the field across and within the plane, whose squares are parts of the light.
    side: vec3<f32>,
    across: vec2<f32>,
    within: vec2<f32>,
    way: vec3<f32>,
    // Parts of the light that stay inside as both waves.
    reflected: vec2<f32>,
    ordinary_way: vec3<f32>,
    other_way: vec3<f32>,
}

// Direction of the wave whose light goes along `along`, times its index.
fn crystal_front(index: vec2<f32>, axis: vec3<f32>, wave: u32, along: vec3<f32>) -> vec3<f32> {
    if wave == ORDINARY {
        return index.x * along;
    }
    let down = dot(along, axis) * axis;
    let beside = along - down;
    let o2 = index.x * index.x;
    let e2 = index.y * index.y;
    return (e2 * beside + o2 * down) / sqrt(e2 * dot(beside, beside) + o2 * dot(down, down));
}

// `normal` points out of the crystal.
fn leave_crystal(outside: f32, index: vec2<f32>, axis: vec3<f32>, normal: vec3<f32>, wave: u32, along: vec3<f32>) -> Leaving {
    let front = crystal_front(index, axis, wave, along);
    let flat = front - dot(front, normal) * normal;
    let square = dot(flat, flat);
    var ahead = frame(normal)[0];
    if square > 1e-10 {
        ahead = flat / sqrt(square);
    }
    let side = cross(ahead, normal);
    let deep = c_root(outside * outside - square);
    let turn = dot(cross(normal, side), ahead);
    let coming_beam = crystal_beam(wave, index, axis, flat, normal);
    let first = crystal_beam(ORDINARY, index, axis, flat, -normal);
    let second = crystal_beam(OTHER, index, axis, flat, -normal);
    let coming = beam_along(coming_beam, side, ahead);
    let a = beam_along(first, side, ahead);
    let b = beam_along(second, side, ahead);
    let s = turn * deep;
    let p = s / (outside * outside);
    let a_rows = array(a.h_ahead - c_mul(s, a.e_side), a.e_ahead + c_mul(p, a.h_side));
    let b_rows = array(b.h_ahead - c_mul(s, b.e_side), b.e_ahead + c_mul(p, b.h_side));
    let right = array(c_mul(s, coming.e_side) - coming.h_ahead, -coming.e_ahead - c_mul(p, coming.h_side));
    let strong = c_solve(a_rows, b_rows, right);
    let whole = max(dot(beam_flow(coming_beam), normal), 1e-6);
    let flows = array(beam_flow(first), beam_flow(second));
    let scale = sqrt(deep.x / whole);
    let e_side = coming.e_side + c_mul(a.e_side, strong[0]) + c_mul(b.e_side, strong[1]);
    let h_side = coming.h_side + c_mul(a.h_side, strong[0]) + c_mul(b.h_side, strong[1]);
    return Leaving(
        side,
        scale * e_side,
        -scale / outside * h_side,
        select(vec3(0.0), (flat + deep.x * normal) / outside, deep.x > 0.0),
        max(vec2(
            -dot(strong[0], strong[0]) * dot(flows[0], normal),
            -dot(strong[1], strong[1]) * dot(flows[1], normal),
        ) / whole, vec2(0.0)),
        normalize(flows[0]),
        normalize(flows[1]),
    );
}

// How much closer together the rays of light from all around are inside: the square of the index for glass.
fn crowding(index: vec2<f32>, axis: vec3<f32>, wave: u32, along: vec3<f32>) -> f32 {
    let o2 = index.x * index.x;
    if wave == ORDINARY {
        return o2;
    }
    let e2 = index.y * index.y;
    let down = dot(along, axis);
    let square = o2 * down * down + e2 * (1.0 - down * down);
    return e2 * e2 * o2 / (square * square);
}

// Part of polarised light that a pair of factors for the two parts of its field lets through, for each
// wavelength.
fn strength_of(factors: array<vec2<f32>, 2>, state: Polar) -> Light {
    let a = dot(factors[0], factors[0]);
    let b = dot(factors[1], factors[1]);
    // `a* b (u + i v)`, the real part.
    let re = dot(factors[0], factors[1]);
    let im = factors[0].x * factors[1].y - factors[0].y * factors[1].x;
    return 0.5 * (a * (1.0 + state.q) + b * (1.0 - state.q)) + re * state.u - im * state.v;
}

fn is_crystal(thing: u32) -> bool {
    let row = optic_of(thing);
    return scene.things[thing].matter == GLASS && row != 0u && u32(tables[row].x) == CRYSTAL;
}

fn cross_crystal(walk: ptr<function, Walk>, hit: Hit, eye: bool) -> bool {
    let along = (*walk).along;
    let normal = select(hit.normal, -hit.normal, dot(hit.normal, along) > 0.0);
    let light = (*walk).light;
    let whole = dot(light, Light(1.0));
    if whole <= 0.0 {
        return false;
    }
    let row = optic_of(hit.thing);
    let inside = (((*walk).solids >> hit.thing) & 1u) == 1u;
    let after = (*walk).solids ^ (1u << hit.thing);
    let around = medium_in(select((*walk).solids, after, inside)).index;
    // The light of each wavelength takes ways of its own, unless the crystal is told to bend all alike.
    var one = 0u;
    if any(tables[row + 2u] != tables[row + 2u].xxxx) || any(around != around.xxxx) {
        one = choose_one(light);
        if one == 4u {
            return false;
        }
        (*walk).light = select(Light(0.0), Light(whole), vec4(0u, 1u, 2u, 3u) == vec4(one));
    }
    let outside = around[one];
    let axis = turned(scene.things[hit.thing].turn, tables[row + 1u].xyz);
    let index = vec2(tables[row + 2u][one], tables[row + 3u][one]);
    let sum = arrive(*walk, clamp(-dot(normal, along), 0.0, 1.0), true);
    let pick = random().x;
    var scale = 1.0;
    if inside {
        let left = leave_crystal(outside, index, axis, -normal, crystal_wave, along);
        let through = dot(left.across, left.across) + dot(left.within, left.within);
        let all = through + left.reflected.x + left.reflected.y;
        if all <= 0.0 {
            return false;
        }
        scale = crowding(index, axis, crystal_wave, along);
        if pick * all < through {
            (*walk).along = normalize(left.way);
            (*walk).solids = after;
            scale /= outside * outside;
            let across = left.across;
            let within = left.within;
            polar = Polar(
                left.side,
                Light((dot(across, across) - dot(within, within)) / through),
                Light(2.0 * dot(across, within) / through),
                Light(2.0 * (across.x * within.y - across.y * within.x) / through),
            );
        } else {
            let first = pick * all < through + left.reflected.x;
            crystal_wave = select(OTHER, ORDINARY, first);
            (*walk).along = select(left.other_way, left.ordinary_way, first);
            scale /= crowding(index, axis, crystal_wave, (*walk).along);
        }
    } else {
        let entered = enter_crystal(outside, index, axis, normal, along);
        let state = seen_from(polar, along, entered.side);
        let across = strength_of(entered.across, state);
        let within = strength_of(entered.within, state);
        let ordinary = max(strength_of(entered.ordinary, state), Light(0.0));
        let other = max(strength_of(entered.other, state), Light(0.0));
        let reflected = max(across + within, Light(0.0));
        let all = reflected + ordinary + other;
        // Chances for all wavelengths together.
        let now = (*walk).light;
        let chances = vec3(dot(now, reflected), dot(now, ordinary), dot(now, other));
        let sum_of_chances = chances.x + chances.y + chances.z;
        let at = pick * sum_of_chances;
        if at < chances.x {
            (*walk).along = reflect(along, normal);
            (*walk).light *= reflected / all * (sum_of_chances / chances.x);
            // `across* within` over the mean of all fields that are in this light.
            let a = entered.across;
            let b = entered.within;
            let first = c_mul(vec2(a[0].x, -a[0].y), b[0]);
            let second = c_mul(vec2(a[1].x, -a[1].y), b[1]);
            let there = c_mul(vec2(a[0].x, -a[0].y), b[1]);
            let back = c_mul(vec2(a[1].x, -a[1].y), b[0]);
            let xx = 0.5 * (1.0 + state.q);
            let yy = 0.5 * (1.0 - state.q);
            let x = 0.5 * state.u;
            let y = 0.5 * state.v;
            let re = first.x * xx + second.x * yy + there.x * x - there.y * y + back.x * x + back.y * y;
            let im = first.y * xx + second.y * yy + there.x * y + there.y * x + back.y * x - back.x * y;
            let least = max(reflected, Light(1e-20));
            polar = Polar(entered.side, (across - within) / least, 2.0 * re / least, 2.0 * im / least);
        } else {
            let first = at < chances.x + chances.y;
            let own = select(other, ordinary, first);
            (*walk).light *= own / all * (sum_of_chances / select(chances.z, chances.y, first));
            crystal_wave = select(OTHER, ORDINARY, first);
            (*walk).along = select(entered.other_way, entered.ordinary_way, first);
            (*walk).solids = after;
            scale = outside * outside / crowding(index, axis, crystal_wave, (*walk).along);
            polar = Polar(frame((*walk).along)[0], Light(0.0), Light(0.0), Light(0.0));
        }
    }
    if eye {
        (*walk).light *= scale;
    }
    pass_smooth(walk, hit.thing, normal, sum);
    return true;
}

// What is left of the light of a wave after a way through a crystal, whose colour can depend on the wave.
fn crystal_left(solids: u32, along: vec3<f32>, distance: f32) -> Light {
    if solids == 0u || !is_crystal(countTrailingZeros(solids)) {
        return Light(1.0);
    }
    let thing = countTrailingZeros(solids);
    let row = optic_of(thing);
    let ordinary = tables[row + 4u];
    let down = dot(along, turned(scene.things[thing].turn, tables[row + 1u].xyz));
    let wide = sqrt(max(1.0 - down * down, 0.0));
    if crystal_wave == ORDINARY || wide < 1e-3 {
        return exp(-ordinary * distance);
    }
    // The parts of its field along the axis and across it absorb as they do alone.
    let o2 = tables[row + 2u] * tables[row + 2u];
    let e2 = tables[row + 3u] * tables[row + 3u];
    let long = sqrt(e2 * wide * wide + o2 * down * down);
    let k_across = e2 * wide / long;
    let k_along = o2 * down / long;
    let field_along = k_along * k_along - o2;
    let field_across = k_along * k_across;
    let strong = field_along * field_along + field_across * field_across;
    let flow = sqrt(strong) * abs(k_across * field_along - k_along * field_across);
    let absorbed = ordinary * tables[row + 2u] * field_across * field_across
        + tables[row + 5u] * tables[row + 3u] * field_along * field_along;
    return exp(-absorbed / flow * distance);
}
