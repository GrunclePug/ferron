// Paths that start at the lamps. Where they stop on something that isn't smooth, they send light
// straight to the eye, and leave a mark for the paths from the eye.

@group(0) @binding(3) var<storage, read_write> marks: array<Mark>;
@group(0) @binding(4) var<storage, read_write> keys: array<u32>;
// X, Y and Z of each pixel, as whole numbers of 64 bits, low half first. Adding whole numbers
// gives the same sum in any order.
@group(0) @binding(5) var<storage, read_write> splats: array<atomic<u32>>;

const SPLAT_UNIT: f32 = 65536.0;

fn add_splat(slot: u32, value: f32, chance: f32) {
    // Round up or down by chance, so that small amounts aren't lost.
    let amount = value * SPLAT_UNIT + chance;
    if !(amount >= 1.0) {
        return;
    }
    let high = u32(amount / 4294967296.0);
    let low = u32(amount - f32(high) * 4294967296.0);
    let before = atomicAdd(&splats[slot], low);
    let carry = select(0u, 1u, before + low < before);
    if high + carry > 0u {
        atomicAdd(&splats[slot + 1u], high + carry);
    }
}

// Aim at the eye from a place.
fn show(v: Vertex, light: Light, sum: Sum) {
    let apart = settings.eye - v.place;
    let distance = length(apart);
    let out = apart / distance;
    let depth = -dot(out, settings.ahead);
    if depth <= 0.0 {
        return;
    }
    let on_plane = -out / depth;
    let across = dot(on_plane, settings.right) / dot(settings.right, settings.right);
    let down = -dot(on_plane, settings.up) / dot(settings.up, settings.up);
    if abs(across) >= 1.0 || abs(down) >= 1.0 {
        return;
    }
    let turn = lobe(v, out);
    if largest(turn.light) <= 0.0 {
        return;
    }
    let gap = between(v.place, out, distance, v.solids, v.thing);
    if gap.unscattered <= 0.0 {
        return;
    }
    let size = vec2(f32(settings.width), f32(settings.height));
    // Density of the directions from the eye, with one path for each pixel.
    let pixel = 4.0 * length(settings.right) * length(settings.up) / (size.x * size.y);
    let density = 1.0 / (pixel * depth * depth * depth);
    let lean = lean_of(v, out);
    let arrives = density * gap.unscattered / (distance * distance);
    let others = arrives * lean * (sum.fixed + turn.back * sum.turning);
    let paths = f32(settings.paths);
    // The scattering of fog is already in `light`.
    let cosine = select(lean, 1.0, v.thing == NOTHING);
    var shown = light;
    if OPTICS {
        shown *= polar_show(v, out, turn.light);
    }
    let value = shown * turn.light * gap.light * (density * cosine / (distance * distance) / (paths + others));
    let at = vec2<u32>((vec2(across, down) * 0.5 + 0.5) * size);
    let there = min(at.y, settings.height - 1u) * settings.width + min(at.x, settings.width - 1u);
    let slot = 6u * there;
    let chance = random();
    let kept = keep_splat(there, value, v, distance);
    stop_way();
    add_splat(slot, dot(kept, settings.to_x), chance.x);
    add_splat(slot + 2u, dot(kept, settings.to_y), chance.y);
    add_splat(slot + 4u, dot(kept, settings.to_z), random().x);
}

// Aim at the eye from somewhere on a straight piece through fog, whether the path stops there
// or not. The place is chosen evenly over the angle that the eye sees (Kulla and Fajardo 2012),
// from the part that is in the picture.
fn show_fog(walk: Walk, medium: Medium, reach: f32) {
    // Cut the piece to what is inside the picture.
    let from_eye = walk.place - settings.eye;
    let edge = vec2(length(settings.right), length(settings.up));
    let right = settings.right / edge.x;
    let up = settings.up / edge.y;
    let start = vec3(dot(from_eye, right), dot(from_eye, up), dot(from_eye, settings.ahead));
    let step = vec3(dot(walk.along, right), dot(walk.along, up), dot(walk.along, settings.ahead));
    var low = 0.0;
    var high = reach;
    for (var i = 0u; i < 4u; i++) {
        let side = select(-1.0, 1.0, (i & 1u) == 0u);
        let axis = i / 2u;
        // edge depth - side across >= 0
        let value = edge[axis] * start.z - side * start[axis];
        let slope = edge[axis] * step.z - side * step[axis];
        let at = -value / slope;
        if slope > 0.0 {
            low = max(low, at);
        } else if slope < 0.0 {
            high = min(high, at);
        } else if value < 0.0 {
            return;
        }
    }
    if low >= high {
        return;
    }
    let middle = -dot(from_eye, walk.along);
    let nearest = max(length(from_eye + middle * walk.along), 1e-5);
    let from_angle = atan((low - middle) / nearest);
    let to_angle = atan((high - middle) / nearest);
    let away = nearest * tan(mix(from_angle, to_angle, random().x));
    let at = clamp(middle + away, low, high);
    let density = nearest / ((to_angle - from_angle) * (nearest * nearest + away * away));
    let scatter = medium.scatter * density_at(medium, walk.place + at * walk.along);
    if scatter <= 0.0 {
        return;
    }
    let amount = march(medium, walk.place, walk.along, at, FAR).amount;
    var here = walk;
    here.travelled += at;
    here.unscattered *= exp(-medium.scatter * amount);
    let v = Vertex(
        walk.place + at * walk.along,
        NOTHING,
        vec3(0.0),
        -walk.along,
        Light(0.0),
        scatter,
        medium.lean,
        walk.solids,
    );
    if !(density > 0.0) {
        return;
    }
    let light = walk.light * exp(-(medium.absorb + medium.scatter) * amount) * scatter / density;
    tick(walk, at);
    show(v, light, with_meeting(arrive_from_lamp(here, v.scatter, v.place), here, true, 1.0));
    tick(walk, -at);
}

// The lamp where the path starts, the cosine there, and the density of such paths.
var<private> from_lamp: u32;
var<private> start_cosine: f32;
var<private> start_flow: f32;

// The sum for a path from a lamp. On its first piece, the other way to make it is to aim at the
// lamp.
fn arrive_from_lamp(walk: Walk, lean: f32, place: vec3<f32>) -> Sum {
    var sum = arrive(walk, lean, false);
    if walk.bounces == 0u {
        sum.fixed = settings.aim_lamp * aim_density(from_lamp, place, walk.travelled, start_cosine)
            / (start_flow * lean * walk.unscattered);
    }
    return sum;
}

// The sum with paths from the eye that end here. `share` is 1 if those come here without a turn,
// and `LATER` otherwise.
fn with_meeting(sum: Sum, walk: Walk, in_fog: bool, share: f32) -> Sum {
    let meets = walk.sharp || settings.merge_all == 1u;
    return Sum(sum.fixed + select(0.0, share * settings.merge * kernel(in_fog), meets), sum.turning);
}

fn leave_mark(slot: u32, walk: Walk, v: Vertex, sum: Sum) {
    let sharp = walk.sharp || settings.merge_all == 1u;
    marks[slot] = Mark(
        v.place,
        (v.thing & 0xffu) | ((walk.bounces + 1u) << 8u) | (filling(v.solids) << 16u),
        pack_direction(v.normal),
        pack_direction(v.back),
        sum.fixed,
        sum.turning,
        walk.light,
    );
    leave_way(slot);
    if OPTICS {
        leave_polar(slot, v.back);
    }
    // Marks where light arrives sharply are sorted by the cell of the grid. After them come the
    // other marks, then the slots that nothing used. Each of those gets one key for 64 slots,
    // because sorting takes longer when many share a key.
    keys[slot] = select(settings.cells + slot / 64u, cell_key(cell_of(v.place)), sharp && settings.merge > 0.0);
}

@compute @workgroup_size(64)
fn light_paths(@builtin(global_invocation_id) id: vec3<u32>) {
    let path = settings.first + id.x;
    if path >= settings.paths {
        return;
    }
    let first_slot = path * settings.slots;
    let unused = settings.cells + (settings.paths * settings.slots + 63u) / 64u;
    for (var i = 0u; i < settings.slots; i++) {
        keys[first_slot + i] = unused + (first_slot + i) / 64u;
    }
    random_key = vec2(settings.seed, path ^ 0x80000000u);
    random_group = 0x80000000u ^ (path / 64u);
    random_count = 0u;
    cloud_side(true);
    move_grid();
    // The golden ratio spreads the paths evenly.
    split = fract(settings.split + f32(path * 2654435769u) / 4294967296.0);

    // Choose a lamp by its power, then a place on it and a direction.
    let pick = random();
    var lamp = 0u;
    var left = pick.x;
    for (var i = 1u; i < settings.lamps && left >= scene.lamps[lamp].start; i++) {
        left -= scene.lamps[lamp].start;
        lamp++;
    }
    from_lamp = lamp;
    let l = scene.lamps[lamp];
    let chance = random();
    let turn = random();
    var place = vec3(0.0);
    var along = vec3(0.0);
    // Some of the paths go towards one of the smooth things, wherever that is.
    let aimed = l.guided > 0.0 && random().x < l.guided;
    var goal = 0u;
    if aimed {
        let i = min(u32(pick.y * f32(settings.targets)), settings.targets - 1u);
        goal = scene.targets[i / 4u][i % 4u];
    }
    if l.disc > 0.0 {
        along = -(frame(l.facing) * in_cone(l.cone, turn));
        let middle = select(settings.middle, scene.things[goal].place, aimed);
        let distance = sqrt(chance.x) * select(l.disc, scene.things[goal].reach, aimed);
        let angle = 2.0 * PI * chance.y;
        let around = frame(along);
        place = middle + around * vec3(distance * cos(angle), distance * sin(angle), 0.0);
        // Start outside of everything.
        place -= along * (dot(place - settings.middle, along) + settings.farthest);
        start_cosine = 1.0;
    } else {
        var normal = l.facing;
        if scene.things[l.thing].shape == BALL {
            normal = in_cone(-1.0, chance);
            place = scene.things[l.thing].place + scene.things[l.thing].size.x * normal;
        } else {
            place = scene.things[l.thing].place
                + turned(scene.things[l.thing].turn, on_flat(l.thing, chance));
        }
        if aimed {
            let offset = scene.things[goal].place - place;
            let square = dot(offset, offset);
            let radius = scene.things[goal].reach;
            let sine = min(radius * radius / square, 1.0);
            let cone = select(sqrt(1.0 - sine), -1.0, square <= radius * radius);
            along = frame(offset / sqrt(square)) * in_cone(cone, turn);
        } else {
            along = frame(normal) * by_cosine(1.0 - l.cone * l.cone, turn);
        }
        start_cosine = dot(normal, along);
        if start_cosine <= 0.0 || start_cosine < l.cone {
            return;
        }
    }
    start_flow = flow_from(lamp, place, along, start_cosine);
    var walk = Walk(
        place, along, l.glow / start_flow, solids_at(place, l.solids), l.thing, 0.0, 1.0,
        1.0 / start_flow, 0.0, 1.0, 1.0, 0.0, false, false, false, 0u,
    );
    start_way(0u, from_afar(lamp), true);
    if OPTICS {
        walk.light *= start_polar(along, false);
    }
    var slot = 0u;
    for (var step = 0u; step < MOST_STEPS && work_left > 0; step++) {
        // A path that this pass adds light with has one piece more than up to here.
        if walk.bounces + 1u >= settings.bounces || largest(walk.light) <= 0.0 || is_too_late() {
            return;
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
            if hit.thing == NOTHING {
                return;
            }
        } else {
            hit = nearest(walk.place, walk.along, FAR, walk.solids, walk.last);
        }
        let reach = min(hit.at, 2.0 * settings.farthest);
        if medium.scatter > 0.0 {
            let weight = weight_in_fog(medium, reach, step);
            if settings.aim_eye > 0.0 && weight > 0.0 {
                var brighter = walk;
                brighter.light *= weight;
                show_fog(brighter, medium, reach);
            }
        }
        let wanted = select(FAR, -log(1.0 - random().x) / medium.scatter, medium.scatter > 0.0);
        let way = march(medium, walk.place, walk.along, reach, wanted);
        walk.light *= exp(-absorbed(medium, walk.place, walk.along, way));
        if OPTICS {
            walk.light *= optic_way(walk.solids, walk.place, walk.along, way.at);
        }
        walk.travelled += way.at;
        tick(walk, way.at);
        walk.unscattered *= exp(-medium.scatter * way.amount);
        if way.at < reach {
            let v = Vertex(
                walk.place + way.at * walk.along, NOTHING, vec3(0.0), -walk.along,
                Light(0.0), medium.scatter * way.density, medium.lean, walk.solids,
            );
            let sum = with_meeting(arrive_from_lamp(walk, v.scatter, v.place), walk, true, LATER);
            if slot < settings.slots {
                leave_mark(first_slot + slot, walk, v, sum);
                slot++;
            }
            if !go_on(&walk, v, sum) {
                return;
            }
            continue;
        }
        if hit.thing == NOTHING {
            return;
        }
        walk.place += reach * walk.along;
        let thing = hit.thing;
        let matter = scene.things[thing].matter;
        if matter == LAMP {
            return;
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
            if !cross_smooth(&walk, hit, false) {
                return;
            }
            continue;
        }
        let normal = select(hit.normal, -hit.normal, dot(hit.normal, walk.along) > 0.0);
        let v = Vertex(
            walk.place, thing, normal, -walk.along, colour_at(thing, walk.place), 0.0, 0.0,
            walk.solids,
        );
        let alone = arrive_from_lamp(walk, lean_of(v, v.back), v.place);
        if settings.aim_eye > 0.0 {
            show(v, walk.light, with_meeting(alone, walk, false, 1.0));
        }
        let sum = with_meeting(alone, walk, false, LATER);
        if slot < settings.slots {
            leave_mark(first_slot + slot, walk, v, sum);
            slot++;
        }
        if !go_on(&walk, v, sum) {
            return;
        }
    }
}
