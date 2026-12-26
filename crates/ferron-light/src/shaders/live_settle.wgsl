// What cells learn from a picture, and the end of those that nobody wants any more.

fn take_light(c: u32, band: u32) -> f32 {
    return f32(atomicExchange(&cells[c].light[band], 0u)) * live.unit;
}

// The surface in a cell, from a ray straight through at a place by chance: on average, what it meets is
// as large as the surface is. Returns the area, and in `found` one of the places.
fn measure(note: Note, dice: vec2<f32>, found: ptr<function, Spot>) -> f32 {
    let thing = things[note.thing];
    let c = columns(thing);
    let u = mat3x3(normalize(c[0]), normalize(c[1]), normalize(c[2]));
    let size = size_of(note.code);
    let side = note.code >> 8u & 7u;
    let axis = side % 3u;
    let is_low = side >= 3u;
    var place = vec3<f32>(note.at) - GRID;
    place[axis] += select(1.0, 0.0, is_low);
    place[(axis + 1u) % 3u] += dice.x;
    place[(axis + 2u) % 3u] += dice.y;
    let start = vec3(thing.x.w, thing.y.w, thing.z.w) + u * (place * size);
    let down = u[axis] * select(-1.0, 1.0, is_low);
    let across = size * size * abs(dot(u[0], cross(u[1], u[2])));
    let is_fine = (note.code & 1u << 12u) != 0u;
    var area = 0.0;
    var from_here = 0.0;
    for (var i = 0u; i < 6u; i++) {
        let met = first_met_of(ALL_KINDS, start, down, from_here, size);
        if met.distance < 0.0 {
            break;
        }
        from_here = met.distance + size * 1e-4;
        if met.placed != note.thing {
            continue;
        }
        let spot = look_at(met, down, 0.0);
        if !spot.front && thing.closed == 1u || spot.solid <= 0.0 {
            continue;
        }
        let there = where_is(note.thing, spot.at, spot.flat, is_fine, 0);
        if all(there.at == note.at) && there.code == note.code {
            area += across / max(abs(dot(spot.flat, down)), 0.05);
            *found = spot;
        }
    }
    return area;
}

// Light from the sky on a place. Where a ray meets something else, it looks up what falls there.
fn sky_on(spot: Spot, dice: ptr<function, vec4<u32>>) -> Light {
    let guide = guide_at(spot.thing, spot.at, spot.flat);
    let first = guided_way(guide, spot.flat, roll(dice));
    let cosine = dot(spot.flat, first);
    if cosine <= 0.0 {
        return Light(0.0);
    }
    let chance = guided_chance(guide, cosine, first);
    let light = sky_from(spot, first, dice);
    if guide != NONE {
        teach_guide(guide, way_of(first), bright(light) * cosine / sqrt(chance), roll(dice).x);
    }
    return light * cosine / chance * taken(look_of(spot, first), spot.rough);
}

fn sky_from(spot: Spot, first: vec3<f32>, dice: ptr<function, vec4<u32>>) -> Light {
    var along = first;
    var start = off(spot.at, spot.flat);
    var left = Light(1.0);
    var hue = NONE;
    for (var i = 0u; i < 6u; i++) {
        let met = find(start, along, 0.0, 0.05);
        if met.distance < 0.0 {
            return left * sky_light(along);
        }
        let what = roll(dice);
        if what.x < met.clear * (1.0 - met.metal) {
            if !met.front && matters[met.matter].thin == 0u {
                left *= deep(met.matter, met.distance);
            }
            let way = scatter_clear(met, -along, &hue, false, roll(dice));
            left *= way.light;
            along = way.along;
        } else {
            let look = look_of(met, -along);
            let lobe = choose_lobe(look, met.rough, roll(dice));
            if !lobe.sharp {
                let c = seek(where_is(met.thing, met.at, met.flat, false, 0));
                if c != NONE && notes[c].rays > 0.0 {
                    let share = select(1.0, 1.0 - look.chances.x, met.rough < SHARP);
                    return left * dull(look, met.rough) / share * notes[c].sky / notes[c].rays;
                }
            }
            left *= lobe.light;
            along = lobe.along;
        }
        if all(left <= vec4(0.0)) {
            break;
        }
        start = off(met.at, met.flat * select(-1.0, 1.0, dot(along, met.flat) > 0.0));
    }
    return Light(0.0);
}

fn shorten(note: ptr<function, Note>, most: f32) {
    if (*note).frames > most {
        let share = most / (*note).frames;
        (*note).frames = most;
        (*note).light *= share;
        (*note).area *= share;
    }
    if (*note).rays > most {
        (*note).sky *= most / (*note).rays;
        (*note).rays = most;
    }
}

@compute @workgroup_size(64)
fn settle(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= atomicLoad(&wanted[0]) {
        return;
    }
    let c = atomicLoad(&wanted[1u + id.x]);
    var dice = vec4(c, 33u, live.frame, live.seed << 16u);
    var note = notes[c];
    let light = vec4(take_light(c, 0u), take_light(c, 1u), take_light(c, 2u), take_light(c, 3u));
    let is_new = note.frames == 0.0;
    let is_fine = (note.code & 1u << 12u) != 0u;

    // One that nobody has asked for, for a while, may be wrong by now.
    shorten(&note, max(live.most - f32(live.frame - note.last), 8.0));
    if live.cut != 0u {
        shorten(&note, 3.0);
    }
    let thing = things[note.thing];
    if any(thing.x != thing.old_x) || any(thing.y != thing.old_y) || any(thing.z != thing.old_z) {
        shorten(&note, 8.0);
    }

    var spot: Spot;
    spot.distance = -1.0;
    // Places that fill the cell evenly, going on from picture to picture (Roberts 2018).
    let probes = select(2u, 64u, is_new);
    let shift = vec4<f32>(hash(vec4(c, 5u, 0u, live.seed)) >> vec4(8u)) * 0x1p-24;
    var area = 0.0;
    for (var i = 0u; i < probes; i++) {
        let turn = f32((live.frame * 2u + i) % 65536u);
        area += measure(note, fract(shift.xy + turn * vec2(0.7548776662, 0.5698402910)), &spot);
    }
    area /= f32(probes);

    // Did the light change? Compare the last few pictures with all of them.
    let before = bright(note.light) / max(note.area, 1e-20);
    if !is_new && note.area > 0.0 {
        let now = bright(light) * note.frames / note.area;
        note.noise = mix(note.noise, square(now - before), 0.1);
        note.quick_light = mix(note.quick_light, bright(light), 1.0 / 6.0);
        note.quick_area = mix(note.quick_area, area, 1.0 / 6.0);
        let quick = note.quick_light * note.frames / note.area;
        if note.frames > 12.0 && abs(quick - before) > 3.0 * sqrt(note.noise / 11.0) + 0.05 * before {
            shorten(&note, 6.0);
            note.light = select(note.light * (quick / before), light * 6.0, before <= 0.0);
        }
    } else {
        note.quick_light = bright(light);
        note.quick_area = area;
        note.noise = square(bright(light) / max(area, 1e-20));
    }
    note.light += light;
    note.area += area;
    note.frames += 1.0;

    if live.sky != 0u && !is_fine && spot.distance >= 0.0 {
        let rays = select(1u, 4u, is_new);
        for (var i = 0u; i < rays; i++) {
            note.sky += sky_on(spot, &dice);
        }
        note.rays += f32(rays);
    }
    shorten(&note, live.most);

    // Lamps whose light came straight here. Those that no longer do get forgotten.
    note.hits *= select(0.95, 0.5, live.cut != 0u);
    for (var i = 0u; i < 4u; i++) {
        let lamp = atomicExchange(&cells[c].lamp[i], 0u);
        let hits = f32(atomicExchange(&cells[c].hits[i], 0u)) * live.unit;
        if lamp == 0u {
            continue;
        }
        var slot = 0u;
        for (var j = 0u; j < 4u; j++) {
            if note.lamps[j] == lamp - 1u {
                slot = j;
                break;
            }
            if note.hits[j] < note.hits[slot] {
                slot = j;
            }
        }
        if note.lamps[slot] == lamp - 1u {
            note.hits[slot] += hits;
        } else if hits > note.hits[slot] * 0.5 {
            note.lamps[slot] = lamp - 1u;
            note.hits[slot] = hits;
        }
    }
    note.last = live.frame;
    atomicStore(&cells[c].wants, 0u);
    notes[c] = note;
}

// Look at some of the cells in each picture, and free those that were not wanted for long.
@compute @workgroup_size(64)
fn sweep(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = id.x * 16u + live.frame % 16u;
    if c >= (live.buckets + 1u) * SLOTS || atomicLoad(&cells[c].key) == 0u {
        return;
    }
    if live.frame - notes[c].last > 120u {
        atomicStore(&cells[c].key, 0u);
    }
}

@group(0) @binding(12) var<storage, read_write> groups: array<u32>;

// Work for `settle`.
@compute @workgroup_size(1)
fn count_wanted() {
    groups[0] = (atomicLoad(&wanted[0]) + 63u) / 64u;
    groups[1] = 1u;
    groups[2] = 1u;
}
