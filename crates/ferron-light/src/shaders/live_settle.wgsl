// What cells learn from a picture, and the end of those that nobody wants any more.

fn take_light(c: u32, band: u32) -> f32 {
    return f32(atomicExchange(&cells[c].light[band], 0u)) * live.unit;
}

fn take_quick(c: u32, band: u32) -> f32 {
    return f32(atomicExchange(&cells[c].quick[band], 0u)) * live.unit;
}

fn take_was(c: u32, band: u32) -> f32 {
    return f32(atomicExchange(&cells[c].was[band], 0u)) * live.unit;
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
        if spot.solid <= 0.0 {
            continue;
        }
        let there = where_is(note.thing, spot.at, spot.flat, note.code & (FINE | WIDE) | face_of(spot.front), 0);
        if all(there.at == note.at) && there.code == note.code {
            area += across / max(abs(dot(spot.flat, down)), 0.05);
            *found = spot;
        }
    }
    return area;
}

// Light from the sky on a place. Where a ray meets something else, it looks up what falls there.
fn sky_on(spot: Spot, dice: ptr<function, vec4<u32>>) -> Light {
    let guide = guide_at(spot.thing, spot.at, spot.flat, spot.front);
    let first = guided_way(guide, spot.flat, roll(dice));
    let cosine = dot(spot.flat, first);
    if cosine <= 0.0 {
        return Light(0.0);
    }
    let chance = guided_chance(guide, cosine, first);
    let light = sky_from(off(spot.at, spot.flat), first, dice);
    if guide != NONE {
        teach_guide(guide, way_of(first), bright(light) * cosine / sqrt(chance), roll(dice).x);
    }
    return light * cosine / chance * taken(look_of(spot, first));
}

// The same for a place in the air. Returns the light over the chance of its direction.
fn sky_in_air(at: vec3<f32>, dice: ptr<function, vec4<u32>>, along: ptr<function, vec3<f32>>) -> Light {
    let guide = guide_in_air(at);
    *along = guided_way_in_air(guide, roll(dice));
    let chance = guided_chance_in_air(guide, *along);
    let light = sky_from(at, *along, dice);
    if guide != NONE {
        teach_guide(guide, way_of(*along), bright(light) / sqrt(chance), roll(dice).x);
    }
    return light / chance;
}

fn sky_from(first_start: vec3<f32>, first: vec3<f32>, dice: ptr<function, vec4<u32>>) -> Light {
    var along = first;
    var start = first_start;
    var left = Light(1.0);
    var hue = NONE;
    for (var i = 0u; i < 6u; i++) {
        let met = find(start, along, 0.0, 0.05);
        if world.hazy != 0u {
            let far = meet_haze(start, along, way_in_haze(met), &left, roll(dice));
            if far >= 0.0 {
                start += far * along;
                let c = seek_air(start, 0u);
                if c != NONE && notes[c].sky_shown.x >= 0.0 {
                    return left * notes[c].sky_shown * turned_packed(along, notes[c].thing);
                }
                along = haze_turn(along, dice);
                continue;
            }
        }
        if met.distance < 0.0 {
            return left * sky_light(along);
        }
        let what = roll(dice);
        if what.x < met.clear * (1.0 - met.metal) {
            if !met.front && matters[met.matter].thin == 0u {
                left *= deep(met.matter, met.distance);
            }
            let way = scatter_clear(met, -along, &hue, QUICK, roll(dice));
            left *= way.light;
            along = way.along;
        } else {
            let look = look_of(met, -along);
            let lobe = choose_lobe(look, met.rough, roll(dice));
            if lobe.base {
                let c = seek(where_is(met.thing, met.at, met.flat, face_of(met.front), 0));
                if c != NONE && notes[c].sky_shown.x >= 0.0 {
                    return left * dull(look) / look.chances.y * notes[c].sky_shown;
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
        (*note).hits *= share;
        (*note).heaviest *= share;
        (*note).towards *= share;
        (*note).brought *= share;
    }
    if (*note).rays > most {
        (*note).sky *= most / (*note).rays;
        (*note).sky_from *= most / (*note).rays;
        (*note).rays = most;
    }
}

@compute @workgroup_size(64)
fn settle(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= atomicLoad(&wanted[0]) {
        return;
    }
    let c = atomicLoad(&wanted[1u + id.x]);
    // The place of a cell in the table isn't the same in each run, but its key is.
    let name = atomicLoad(&cells[c].key);
    var dice = vec4(name, 33u, live.frame, live.seed << 16u);
    var note = notes[c];
    var light = vec4(take_light(c, 0u), take_light(c, 1u), take_light(c, 2u), take_light(c, 3u));
    let is_new = note.frames == 0.0;
    let is_fine = (note.code & FINE) != 0u;
    let in_air = (note.code & AIR) != 0u;

    // One that nobody has asked for, for a while, may be wrong by now.
    shorten(&note, max(live.most - f32(live.frame - note.last), 8.0));
    if live.frame < 24u {
        // Until photons know where to go, single ones bring far too much.
        shorten(&note, 3.0);
    }
    if (live.cut & LAMPS_CHANGED) != 0u {
        // Each photon brought the light that its lamp has now, and what it had before. The part by which
        // that changed is less noisy than either (Schied and others 2018 use this for pictures).
        let was = vec4(take_was(c, 0u), take_was(c, 1u), take_was(c, 2u), take_was(c, 3u));
        if all(was <= vec4(0.0)) {
            shorten(&note, select(1.0, 4.0, all(light <= vec4(0.0))));
        } else if any(abs(light - was) > 0.02 * was) {
            let change = select(Light(1.0), light / was, was > vec4(0.0));
            note.light *= change;
            let whole = all_of(light) / all_of(was);
            note.heaviest *= whole;
            note.towards *= whole;
            note.brought *= whole;
            note.quick_light *= bright(light) / bright(was);
            shorten(&note, 16.0);
        }
    }
    if (live.cut & SKY_CHANGED) != 0u && note.rays > 2.0 {
        note.sky *= 2.0 / note.rays;
        note.sky_from *= 2.0 / note.rays;
        note.rays = 2.0;
    }
    if (live.cut & LAMP_GONE) != 0u {
        shorten(&note, 3.0);
    }
    if !in_air && moves(things[note.thing]) {
        shorten(&note, 8.0);
    }
    let raw_hits = atomicExchange(&cells[c].hits, 0u);
    if (raw_hits & FROM_MOVING) != 0u {
        note.moving = 0.0;
    } else if note.moving >= 0.0 {
        note.moving += 1.0;
    }
    if note.moving >= 0.0 {
        // The rest has to be ready for when that thing stops.
        shorten(&note, 8.0);
        if (live.any_quick & 2u) == 0u || note.moving > 8.0 {
            // It did. What it sent goes on as the light of something at rest.
            note.light += note.quick * note.area;
            note.quick = Light(0.0);
            note.moving = -1.0;
        }
    }

    var spot: Spot;
    spot.distance = -1.0;
    let anchor = atomicExchange(&cells[c].anchor, 0u);
    if is_new && in_air {
        note.anchor = anchor;
        notes[c].anchor = anchor;
    }
    // Places that fill the cell evenly, going on from picture to picture (Roberts 2018).
    let probes = select(2u, select(64u, 16u, in_air), is_new);
    let shift = vec4<f32>(hash(vec4(name, 5u, 0u, live.seed)) >> vec4(8u)) * 0x1p-24;
    var area = 0.0;
    for (var i = 0u; i < probes; i++) {
        let turn = f32((live.frame * 2u + i) % 65536u);
        if in_air {
            // How much of the cell sees the place that wanted it.
            let part = fract(shift.xyz + turn * vec3(0.8191725134, 0.6710436067, 0.5497004779));
            let at = (vec3<f32>(note.at) - GRID + part) * size_of(note.code);
            if sees(anchor_of(c), at) {
                area += extent_of(note.code);
                spot.at = at;
                spot.distance = 0.0;
            }
            continue;
        }
        area += measure(note, fract(shift.xy + turn * vec2(0.7548776662, 0.5698402910)), &spot);
    }
    area /= f32(probes);
    var quick = vec4(take_quick(c, 0u), take_quick(c, 1u), take_quick(c, 2u), take_quick(c, 3u));
    if in_air && is_new && area < 0.99 * extent_of(note.code) {
        // Until now, photons didn't know on which side of a wall they were.
        light = Light(0.0);
        quick = Light(0.0);
    }

    // Did the light change? Compare the last few pictures with all of them.
    let before = bright(note.light) / max(note.area, 1e-20);
    if !is_new && note.area > 0.0 {
        let now = bright(light) * note.frames / note.area;
        note.noise = mix(note.noise, square(now - before), 0.1);
        note.quick_light = mix(note.quick_light, bright(light), 1.0 / 6.0);
        note.quick_area = mix(note.quick_area, area, 1.0 / 6.0);
        let quick = note.quick_light * note.frames / note.area;
        // Where few photons fall, or a single one brings most of the light, none for a while means nothing.
        let equal = min(all_of(note.light) / max(note.heaviest, 1e-20), note.hits) / note.frames;
        if equal * note.quiet > 8.0 {
            // By chance, that would happen once in 3,000 times.
            shorten(&note, 3.0);
            note.light = Light(0.0);
        } else if note.frames > 12.0 && equal * 11.0 > 16.0
            && abs(quick - before) > 3.0 * sqrt(note.noise / 11.0) + 0.05 * before {
            shorten(&note, 6.0);
            note.light = select(note.light * (quick / before), light * 6.0, before <= 0.0);
            note.heaviest = select(note.heaviest * (quick / before), 0.0, before <= 0.0);
        }
    } else {
        note.quick_light = bright(light);
        note.quick_area = area;
        note.noise = square(bright(light) / max(area, 1e-20));
    }
    note.light += light;
    note.area += area;
    note.frames += 1.0;
    let hits = f32(raw_hits & ~FROM_MOVING);
    note.hits += hits;
    note.quiet = select(note.quiet + 1.0, 0.0, hits > 0.0);
    note.heaviest = max(note.heaviest, bitcast<f32>(atomicExchange(&cells[c].heaviest, 0u)));
    // Light that changes all the time gets a short memory.
    if is_fine || in_air {
        note.towards += live.unit * vec3(
            f32(atomicExchange(&cells[c].towards[0], 0)),
            f32(atomicExchange(&cells[c].towards[1], 0)),
            f32(atomicExchange(&cells[c].towards[2], 0)),
        );
        note.brought += all_of(light + quick);
    }
    if live.any_quick != 0u {
        let lux = quick * note.frames / max(note.area, 0.02 * extent_of(note.code) * note.frames);
        // With many photons, one picture says enough.
        note.quick = mix(note.quick, lux, select(max(0.3, hits / (hits + 20.0)), 1.0, is_new));
    } else {
        note.quick = Light(0.0);
    }

    if live.sky != 0u && !is_fine && spot.distance >= 0.0 {
        let rays = select(1u, 4u, is_new);
        for (var i = 0u; i < rays; i++) {
            if in_air {
                var along: vec3<f32>;
                let sky = sky_in_air(spot.at, &dice, &along);
                note.sky += sky;
                note.sky_from += along * all_of(sky);
            } else {
                note.sky += sky_on(spot, &dice);
            }
        }
        note.rays += f32(rays);
    }
    shorten(&note, live.most);

    note.last = live.frame;
    atomicStore(&cells[c].wants, 0u);
    notes[c] = note;
}

// Free the places of cells that nothing has wanted for long.
@compute @workgroup_size(64)
fn sweep(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = id.x;
    let count = (live.buckets + 1u) * SLOTS;
    if c >= count || atomicLoad(&cells[c].key) == 0u {
        return;
    }
    if live.frame - notes[c].last <= atomicLoad(&wanted[count + 2u]) {
        atomicAdd(&wanted[count + 1u], 1u);
        return;
    }
    atomicStore(&cells[c].key, 0u);
    let thing = select(notes[c].thing, NONE, (notes[c].code & AIR) != 0u);
    let home = hash_of(Where(notes[c].at, notes[c].code, thing, 0u)).x;
    if home != c / SLOTS * SLOTS {
        atomicSub(&cells[home].away, 1u);
    }
    // While the next one at this place gets made, others may look at it already.
    notes[c] = Note();
}

// Let others see the light from the sky, after all have looked.
@compute @workgroup_size(64)
fn publish(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < atomicLoad(&wanted[0]) {
        let c = atomicLoad(&wanted[1u + id.x]);
        if notes[c].rays > 0.0 {
            notes[c].sky_shown = notes[c].sky / notes[c].rays;
            if (notes[c].code & AIR) != 0u {
                notes[c].thing = pack_from(notes[c].sky_from, all_of(notes[c].sky));
            }
        }
    }
}

@group(0) @binding(12) var<storage, read_write> groups: array<u32>;

// Work for `settle`. If the table gets full, cells that nothing wants leave it sooner.
@compute @workgroup_size(1)
fn count_wanted() {
    let count = (live.buckets + 1u) * SLOTS;
    let load = f32(atomicExchange(&wanted[count + 1u], 0u)) / f32(count);
    atomicStore(&wanted[count + 2u], u32(clamp((0.5 - load) * 480.0, 4.0, 120.0)));
    groups[0] = (atomicLoad(&wanted[0]) + 63u) / 64u;
    groups[1] = 1u;
    groups[2] = 1u;
}
