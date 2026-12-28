// Grooves that send each colour its own way. `volume/optics/grating.rs` makes the tables.

const GRATING: u32 = 7u;

// `STEPS` there: wavelengths and directions in the table of each order.
const ORDER_COLUMNS: u32 = 96u;
const ORDER_LINES: u32 = 48u;
// Most times that light meets the grooves below a cover.
const MOST_MEETINGS: u32 = 8u;

fn is_grating(thing: u32) -> bool {
    let row = optic_of(thing);
    return row != 0u && scene.things[thing].matter == 1u && u32(tables[row].x) == GRATING;
}

// What the grooves do to light that goes into an order: parts for the magnetic and for the electric field
// along the grooves, and what turns `u` and `v` into each other. `waves` is how often the wave fits into
// the spacing, and `sine` the part of its direction across the grooves.
fn order_at(row: u32, number: i32, waves: f32, sine: f32) -> vec4<f32> {
    let which = u32(abs(number));
    let least = 0.5 * f32(which);
    let shift = least / waves;
    let place = abs(sine + 0.5 * f32(number) / waves);
    if shift >= 1.0 || place > 1.0 - shift {
        return vec4(0.0);
    }
    let end = max(1.0 - place / (1.0 - shift), 0.0);
    let line = (1.0 - sqrt(end)) * f32(ORDER_LINES - 1u);
    let column = clamp((waves - least) / (tables[row].w - least), 0.0, 1.0) * f32(ORDER_COLUMNS - 1u);
    let low = min(u32(line), ORDER_LINES - 2u);
    let first = min(u32(column), ORDER_COLUMNS - 2u);
    let at = u32(tables[row].z) + (which * ORDER_COLUMNS + first) * ORDER_LINES + low;
    let part = line - f32(low);
    return mix(
        mix(tables[at], tables[at + 1u], part),
        mix(tables[at + ORDER_LINES], tables[at + ORDER_LINES + 1u], part),
        column - f32(first),
    );
}

// Rows:
//
//     0: kind, index of the cover, first row of the table, most waves in it
//     1: direction of the grooves, or zeros if they go around the middle
//     2: spacings in a wave of the cover
//     3: part that the metal reflects
fn cross_grating(walk: ptr<function, Walk>, hit: Hit) -> bool {
    let along = (*walk).along;
    let normal = select(hit.normal, -hit.normal, dot(hit.normal, along) > 0.0);
    let cosine = clamp(-dot(normal, along), 1e-4, 1.0);
    let light = (*walk).light;
    let whole = dot(light, Light(1.0));
    if whole <= 0.0 {
        return false;
    }
    // Where the light goes depends on this wavelength, unless it is only reflected as by a mirror. Then all
    // four go on.
    let one = choose_one(light);
    if one == 4u {
        return false;
    }
    let sum = arrive(*walk, cosine, true);
    let row = optic_of(hit.thing);
    var grooves = turned(scene.things[hit.thing].turn, tables[row + 1u].xyz);
    if tables[row + 1u].w == 0.0 {
        grooves = cross(normal, (*walk).place - scene.things[hit.thing].place);
    }
    grooves = across(normal, cross(grooves, normal));
    let beside = cross(grooves, normal);
    let outside = medium_in((*walk).solids).index[one];
    let cover = max(tables[row].y, outside);
    // Along the face, the direction times the index. The part along the grooves never changes.
    var side_part = outside * dot(along, beside);
    let groove_part = outside * dot(along, grooves);
    let in_plane = sqrt(max(cover * cover - groove_part * groove_part, 1e-6));
    let waves = tables[row + 2u] * in_plane / cover;
    // Chance of this way for each wavelength, what the metal leaves, and what makes up for tables that
    // sum up to more than all light.
    var chance = Light(1.0);
    var kept = Light(1.0);
    var more = 1.0;
    var parted = false;
    var way = along;
    // Into the cover, or back from it.
    let front = fresnel_both(cosine, Light(outside / cover));
    let first_side = across(along, normal);
    polar = seen_from(polar, along, first_side);
    let glint = left_by(front.reflected, polar);
    if random().x < glint[one] {
        polar = changed(front.reflected, polar, glint);
        way = reflect(along, normal);
        chance = glint;
    } else {
        let passed = left_by(front.through, polar);
        polar = changed(front.through, polar, passed);
        chance = passed;
        var out = false;
        for (var i = 0u; i < MOST_MEETINGS && !out; i++) {
            let flat = side_part * beside + groove_part * grooves;
            let deep = sqrt(max(cover * cover - dot(flat, flat), 0.0));
            let down = normalize(flat - deep * normal);
            polar = seen_from(polar, down, across(down, grooves));
            // Choose an order by its light.
            let sine = side_part / in_plane;
            let state = vec2(polar.q[one], 0.0);
            let most = i32(min(2.0 * waves[one], 15.0));
            var all = 0.0;
            var strengths: array<f32, 31>;
            for (var number = -most; number < most + 1; number++) {
                let order = order_at(row, number, waves[one], sine);
                let strength = 0.5 * (order.x + order.y) + 0.5 * (order.x - order.y) * state.x;
                strengths[number + 15] = max(strength, 0.0);
                all += max(strength, 0.0);
            }
            more *= max(all, 1.0);
            var left = random().x * max(all, 1.0);
            var number = -most;
            for (; number < most; number++) {
                left -= strengths[number + 15];
                if left < 0.0 {
                    break;
                }
            }
            if left >= strengths[most + 15] && number == most {
                return false;
            }
            var change: Change;
            for (var lane = 0u; lane < 4u; lane++) {
                if number != 0 && lane != one {
                    continue;
                }
                let order = order_at(row, number, waves[lane], sine);
                change.whole[lane] = 0.5 * (order.x + order.y);
                change.cross[lane] = 0.5 * (order.x - order.y);
                change.re[lane] = order.z;
                change.im[lane] = order.w;
            }
            change.keep = change.whole;
            parted = parted || number != 0;
            side_part += f32(number) * cover / tables[row + 2u][one];
            let next = side_part * beside + groove_part * grooves;
            let up = normalize(next + sqrt(max(cover * cover - dot(next, next), 0.0)) * normal);
            let reflected = left_by(change, polar);
            polar = changed(change, polar, reflected);
            polar.side = across(up, grooves);
            chance *= reflected;
            kept *= tables[row + 3u];
            // Out of the cover, or back down.
            let behind = fresnel_both(clamp(dot(up, normal), 0.0, 1.0), Light(cover / outside));
            polar = seen_from(polar, up, across(up, normal));
            let back = left_by(behind.reflected, polar);
            if random().x < back[one] {
                polar = changed(behind.reflected, polar, back);
                chance *= back;
                let again = normalize(up - 2.0 * dot(up, normal) * normal);
                polar.side = across(again, normal);
            } else {
                let through = left_by(behind.through, polar);
                polar = changed(behind.through, polar, through);
                chance *= through;
                way = normalize(next / outside
                    + sqrt(max(1.0 - dot(next, next) / (outside * outside), 0.0)) * normal);
                polar.side = across(way, normal);
                out = true;
            }
        }
        if !out {
            return false;
        }
    }
    if parted {
        (*walk).light = select(Light(0.0), Light(whole * more) * kept, vec4(0u, 1u, 2u, 3u) == vec4(one));
    } else {
        (*walk).light = light * kept * chance * (more * whole / dot(light, chance));
    }
    (*walk).along = way;
    pass_smooth(walk, hit.thing, normal, sum);
    return largest((*walk).light) > 0.0;
}
