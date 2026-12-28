// Paths that start at the eye. Where they stop, they aim at a lamp, join the path from a lamp
// that left a mark somewhere else, and gather the marks around them.

@group(0) @binding(3) var<storage, read> marks: array<Mark>;
@group(0) @binding(4) var<storage, read> starts: array<u32>;
@group(0) @binding(5) var<storage, read> order: array<u32>;
// X, Y and Z of each pixel, summed over the passes, and the first thing in it.
@group(0) @binding(6) var<storage, read_write> film: array<vec4<f32>>;

// How many marks in a cell a path looks at. If there are more, it takes every second or third one
// and so on, and counts them more.
const MOST_MARKS: u32 = 96u;

fn aim(v: Vertex, light: Light, sum: Sum, lamp: u32) -> Light {
    let at = aim_at_lamp(v.place, lamp);
    let turn = lobe(v, at.along);
    let arriving = turn.light * at.glow;
    if largest(arriving) <= 0.0 {
        return Light(0.0);
    }
    let gap = between(v.place, at.along, at.distance, v.solids, v.thing);
    if gap.unscattered <= 0.0 {
        return Light(0.0);
    }
    let lean = lean_of(v, at.along);
    let others = gap.unscattered / at.density
        * (turn.ahead + at.flow * lean * (sum.fixed + turn.back * sum.turning));
    let cosine = select(lean, 1.0, v.thing == NOTHING);
    var seen = light;
    if OPTICS {
        seen *= polar_aim(v, at.along, turn.light);
    }
    let found = seen * arriving * gap.light * (cosine / at.density / (1.0 + others));
    return keep(found, Light(1.0), way_to_lamp(v, lamp, at));
}

fn join(v: Vertex, light: Light, sum: Sum, meeting: f32, pieces: u32) -> Light {
    let count = starts[settings.cells + (settings.paths * settings.slots + 63u) / 64u];
    if count == 0u {
        return Light(0.0);
    }
    let slot = order[min(u32(random().x * f32(count)), count - 1u)];
    let mark = marks[slot];
    if pieces + ((mark.about >> 8u) & 0xffu) + 1u > settings.bounces {
        return Light(0.0);
    }
    let apart = mark.place - v.place;
    let square = dot(apart, apart);
    let along = apart / sqrt(square);
    let from_eye = lobe(v, along);
    if largest(from_eye.light * mark.light) <= 0.0 {
        return Light(0.0);
    }
    var there = Vertex(
        mark.place, mark.about & 0xffu, unpack_direction(mark.normal), unpack_direction(mark.back),
        Light(0.0), 0.0, 0.0, 0u,
    );
    if there.thing == 0xffu {
        there.thing = NOTHING;
        let filled = (mark.about >> 16u) & 0xffu;
        let medium = medium_in(select(1u << (filled & 31u), 0u, filled == 0xffu));
        there.scatter = medium.scatter * density_at(medium, mark.place);
        there.lean = medium.lean;
    } else {
        there.colour = colour_at(there.thing, there.place);
    }
    cloud_side(true);
    let from_lamp = lobe(there, -along);
    cloud_side(false);
    if largest(from_lamp.light) <= 0.0 {
        return Light(0.0);
    }
    let gap = between(v.place, along, sqrt(square), v.solids, v.thing);
    if gap.unscattered <= 0.0 {
        return Light(0.0);
    }
    let lean = lean_of(v, along);
    let lean_there = lean_of(there, along);
    let here = sum.fixed + from_eye.back * sum.turning
        + select(0.0, meeting, is_sharp(there) || settings.merge_all == 1u);
    let others = gap.unscattered / square
        * (from_eye.ahead * lean_there * (mark.fixed + from_lamp.back * mark.turning)
            + from_lamp.ahead * lean * here);
    let cosines = select(lean, 1.0, v.thing == NOTHING) * select(lean_there, 1.0, there.thing == NOTHING);
    var seen = light;
    if OPTICS {
        seen *= polar_join(v, there, slot, along, from_eye.light, from_lamp.light);
    }
    let found = seen * from_eye.light * from_lamp.light * mark.light * gap.light
        * (cosines / square * f32(count) / f32(settings.paths) * settings.connect / (settings.connect + others));
    return keep(found, Light(1.0), way_of_mark(slot) + way_in(v, sqrt(square)));
}

fn gather(v: Vertex, light: Light, sum: Sum, own: f32, pieces: u32) -> Light {
    let in_fog = v.thing == NOTHING;
    // The marks count paths that turned before they come here, so add what this one has more.
    let more = own - LATER * settings.merge * kernel(in_fog);
    let corner = cell_of(v.place - settings.radius);
    let r2 = settings.radius * settings.radius;
    let scale = select(1.0, 1.0 / v.scatter, in_fog) / (f32(settings.paths) * kernel(in_fog));
    var total = Light(0.0);
    for (var i = 0u; i < 8u; i++) {
        let cell = corner + vec3<i32>(vec3(i & 1u, (i >> 1u) & 1u, i >> 2u));
        let key = cell_key(cell);
        let start = starts[key];
        let count = starts[key + 1u] - start;
        if count == 0u {
            continue;
        }
        let stride = 1u + (count - 1u) / MOST_MARKS;
        var skip = 0u;
        if stride > 1u {
            skip = min(u32(random().x * f32(stride)), stride - 1u);
        }
        for (var n = 0u; n < MOST_MARKS; n++) {
            let j = skip + n * stride;
            if j >= count {
                break;
            }
            let index = order[start + j];
            let place = marks[index].place;
            let apart = place - v.place;
            // Other cells can share the key.
            if dot(apart, apart) > r2 || any(cell_of(place) != cell) {
                continue;
            }
            let mark = marks[index];
            if ((mark.about & 0xffu) == 0xffu) != in_fog
                || pieces + ((mark.about >> 8u) & 0xffu) > settings.bounces {
                continue;
            }
            if !in_fog && (dot(unpack_direction(mark.normal), v.normal) < 0.95
                || abs(dot(apart, v.normal)) > 0.2 * settings.radius) {
                continue;
            }
            let turn = lobe(v, unpack_direction(mark.back));
            let sums = mark.fixed + more + turn.ahead * mark.turning + sum.fixed + turn.back * sum.turning;
            var met = turn.light * mark.light;
            if OPTICS {
                met *= polar_meet(v, index, unpack_direction(mark.back), turn.light);
            }
            let found = met * (f32(stride << (mark.about >> 24u)) * own / sums);
            total += keep(found, light * scale, way_of_mark(index));
        }
    }
    return total * light * scale;
}

// The same somewhere else on the surface. In fog, that would only take time.
fn strayed(v: Vertex) -> Vertex {
    if settings.stray == 0.0 || v.thing == NOTHING {
        return v;
    }
    var there = v;
    let chance = random();
    let turn = 2.0 * PI * chance.x;
    there.place += settings.stray * sqrt(chance.y) * (frame(v.normal) * vec3(cos(turn), sin(turn), 0.0));
    return there;
}

// Everything that a path does where it stops.
fn collect(v: Vertex, light: Light, sum: Sum, meeting: f32, pieces: u32, lamp: u32) -> Light {
    var total = Light(0.0);
    if settings.aim_lamp > 0.0 && pieces < settings.bounces {
        total += aim(v, light, sum, lamp);
    }
    if settings.connect > 0.0 && pieces + 1u < settings.bounces {
        total += join(v, light, sum, meeting, pieces);
    }
    if settings.merge > 0.0 && pieces < settings.bounces {
        total += gather(strayed(v), light, sum, meeting, pieces);
    }
    return total;
}

// Collect somewhere on a straight piece through fog, whether the path stops there or not.
fn collect_fog(walk: Walk, medium: Medium, reach: f32) -> Light {
    let lamp = pick_lamp();
    var at = 0.0;
    var density = 0.0;
    let chance = random();
    // By how much light gets here, if the fog is even.
    let even = medium.gas == NOTHING;
    let whole = 1.0 - exp(-medium.scatter * reach);
    if scene.lamps[lamp].disc > 0.0 || chance.y < 0.3 {
        at = min(select(chance.x * reach, -log(1.0 - chance.x * whole) / medium.scatter, even), reach);
    } else {
        // Evenly over the angle that the lamp sees (Kulla and Fajardo 2012).
        let apart = walk.place - scene.things[scene.lamps[lamp].thing].place;
        let middle = -dot(apart, walk.along);
        let nearest = max(length(apart + middle * walk.along), 1e-5);
        let from_angle = atan(-middle / nearest);
        let to_angle = atan((reach - middle) / nearest);
        at = clamp(middle + nearest * tan(mix(from_angle, to_angle, chance.x)), 0.0, reach);
    }
    // The density of both ways together.
    density = select(1.0 / reach, medium.scatter * exp(-medium.scatter * at) / whole, even);
    if scene.lamps[lamp].disc == 0.0 {
        let apart = walk.place - scene.things[scene.lamps[lamp].thing].place;
        let middle = -dot(apart, walk.along);
        let nearest = max(length(apart + middle * walk.along), 1e-5);
        let from_angle = atan(-middle / nearest);
        let to_angle = atan((reach - middle) / nearest);
        let away = at - middle;
        density = mix(nearest / ((to_angle - from_angle) * (nearest * nearest + away * away)), density, 0.3);
    }
    if !(density > 0.0) {
        return Light(0.0);
    }
    let place = walk.place + at * walk.along;
    let scatter = medium.scatter * density_at(medium, place);
    if scatter <= 0.0 {
        return Light(0.0);
    }
    let amount = march(medium, walk.place, walk.along, at, FAR).amount;
    var here = walk;
    here.travelled += at;
    here.unscattered *= exp(-medium.scatter * amount);
    let v = Vertex(
        place, NOTHING, vec3(0.0), -walk.along, Light(0.0), scatter, medium.lean, walk.solids,
    );
    let light = walk.light * exp(-(medium.absorb + medium.scatter) * amount) * scatter / density;
    tick(walk, at);
    let found = collect(v, light, arrive(here, scatter, false), meeting_at(walk, true), walk.bounces + 1u, lamp);
    tick(walk, -at);
    return found;
}

// The lamp that a direction out of the scene meets, and its light.
fn distant_light(walk: Walk) -> Light {
    var total = sky(walk.along);
    if OPTICS {
        total *= polar_sky(walk.along);
    }
    for (var i = 0u; i < settings.lamps; i++) {
        if scene.lamps[i].disc > 0.0 && dot(walk.along, scene.lamps[i].facing) >= scene.lamps[i].cone {
            total += scene.lamps[i].glow * weigh_hit(walk, i, 1.0);
        }
    }
    return total;
}

fn follow(pixel: vec2<u32>, first: ptr<function, u32>) -> Light {
    let size = vec2(f32(settings.width), f32(settings.height));
    let within = select(random(), settings.jitter, settings.jittered != 0u);
    let at = (vec2<f32>(pixel) + within) / size * 2.0 - 1.0;
    let on_plane = settings.ahead + at.x * settings.right - at.y * settings.up;
    let depth = 1.0 / length(on_plane);
    let pixel_size = 4.0 * length(settings.right) * length(settings.up) / (size.x * size.y);
    var walk = Walk(
        settings.eye, on_plane * depth, Light(1.0), solids_at(settings.eye, settings.solids), NOTHING, 0.0, 1.0,
        0.0, 0.0, 1.0 / (pixel_size * depth * depth * depth), 1.0, settings.aim_eye, false, false, false, 0u,
    );
    if OPTICS {
        walk.light *= start_polar(walk.along, true);
    }
    var total = Light(0.0);
    for (var step = 0u; step < MOST_STEPS && work_left > 0; step++) {
        if walk.bounces >= settings.bounces || largest(walk.light) <= 0.0 || is_too_late() {
            return total;
        }
        let medium = medium_in(walk.solids);
        var hit: Hit;
        if settings.mass.w > 0.0 {
            let bent = nearest_bent(walk.place, walk.along, walk.solids, walk.last);
            if OPTICS {
                carry_polar(walk.along, bent.along);
            }
            hit = bent.hit;
            walk.place = bent.place;
            walk.along = bent.along;
            walk.travelled += bent.travelled;
            tick_bent(walk, bent.slowed);
            if bent.swallowed {
                return total;
            }
        } else {
            hit = nearest(walk.place, walk.along, FAR, walk.solids, walk.last);
        }
        if walk.bounces == 0u && *first == NOTHING && hit.thing != NOTHING
            && scene.things[hit.thing].matter != CLOUD {
            *first = hit.thing;
        }
        let reach = min(hit.at, 2.0 * settings.farthest);
        total += walk.light * gas_glow(medium, walk.place, walk.along, reach, aimed_before(walk, medium));
        if medium.scatter > 0.0 {
            let weight = weight_in_fog(medium, reach, step);
            if settings.lamps > 0u && weight > 0.0 {
                weigh_kept(weight);
                total += weight * collect_fog(walk, medium, reach);
                weigh_kept(1.0);
            }
        }
        let wanted = select(FAR, -log(1.0 - random().x) / medium.scatter, medium.scatter > 0.0);
        let way = march(medium, walk.place, walk.along, reach, wanted);
        walk.light *= exp(-absorbed(medium, walk.place, walk.along, way));
        if OPTICS {
            walk.light *= optic_way(walk.solids, walk.place, walk.along, way.at);
        }
        walk.travelled += way.at;
        walk.unscattered *= exp(-medium.scatter * way.amount);
        let in_fog = way.at < reach;
        if in_fog || hit.thing != NOTHING {
            tick(walk, way.at);
        }
        var v = Vertex(
            walk.place + way.at * walk.along, NOTHING, vec3(0.0), -walk.along,
            Light(0.0), medium.scatter * way.density, medium.lean, walk.solids,
        );
        if !in_fog {
            if hit.thing == NOTHING {
                return total + keep(walk.light * distant_light(walk), Light(1.0), way_to_sky(walk, walk.place));
            }
            walk.place += reach * walk.along;
            let thing = hit.thing;
            let matter = scene.things[thing].matter;
            let facing = dot(hit.normal, walk.along);
            if matter == LAMP {
                // `weigh_hit` needs the place before.
                let lamp = scene.things[thing].lamp;
                let glow = glow_of(lamp, -facing);
                if largest(glow) > 0.0 {
                    walk.place -= walk.travelled * walk.along;
                    total += keep(walk.light * glow * weigh_hit(walk, lamp, -facing), Light(1.0), Light(0.0));
                }
                return total;
            }
            if matter == GLASS || matter == CLOUD {
                let after = walk.solids ^ (1u << thing);
                if all(medium_in(after).index == medium.index) {
                    walk.solids = after;
                    walk.last = thing;
                    continue;
                }
            }
            if is_smooth(thing) {
                if !cross_smooth(&walk, hit, true) {
                    return total;
                }
                continue;
            }
            v = Vertex(
                walk.place, thing, select(hit.normal, -hit.normal, facing > 0.0), -walk.along,
                colour_at(thing, walk.place), 0.0, 0.0, walk.solids,
            );
        }
        let sum = arrive(walk, lean_of(v, v.back), is_sharp(v));
        let meeting = meeting_at(walk, in_fog);
        // Fog has done this for the whole piece in `collect_fog`.
        if settings.lamps > 0u && !in_fog {
            total += collect(v, walk.light, sum, meeting, walk.bounces + 1u, pick_lamp());
        }
        if settings.aim_gas != 0u && walk.bounces + 1u < settings.bounces {
            total += walk.light * aim_at_gas(v);
        }
        if !go_on(&walk, v, sum) {
            return total;
        }
        walk.meeting = meeting;
    }
    return total;
}

// The picture in tiles of 8 by 8 pixels.
@compute @workgroup_size(64)
fn eye_paths(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) index: u32) {
    let tile = nth_tile(settings.first + group.x);
    let at = tile * 8u + vec2(index % 8u, index / 8u);
    if at.x >= settings.width || at.y >= settings.height {
        return;
    }
    let pixel = at.y * settings.width + at.x;
    random_key = vec2(settings.seed, pixel);
    random_group = group.x + settings.first;
    random_count = 0u;
    move_grid();
    split = split_for(at);
    var first = NOTHING;
    start_way(pixel, 0.0, false);
    let light = follow(at, &first);
    stop_way();
    let seen = vec3(dot(light, settings.to_x), dot(light, settings.to_y), dot(light, settings.to_z));
    film[pixel] += vec4(seen, 0.0);
    if OPENING {
        keep_light(pixel, light);
    }
    // A path that stops in fog doesn't get to it, so keep what an earlier one found.
    if first != NOTHING {
        film[pixel].w = f32(first + 1u);
    }
}
