// The plain way to follow light: a path from the eye that turns at random, and aims at a lamp
// from every place where it stops. It weighs nothing else, which makes it easy to check, and the
// other shaders have to match it.

@group(0) @binding(3) var<storage, read_write> film: array<vec4<f32>>;

fn follow(pixel: vec2<u32>, first: ptr<function, u32>) -> Light {
    let size = vec2(f32(settings.width), f32(settings.height));
    let within = select(random(), settings.jitter, settings.jittered != 0u);
    let at = (vec2<f32>(pixel) + within) / size * 2.0 - 1.0;
    let along = normalize(settings.ahead + at.x * settings.right - at.y * settings.up);
    var walk = Walk(
        settings.eye, along, Light(1.0), solids_at(settings.eye, settings.solids), NOTHING, 0.0, 1.0,
        0.0, 0.0, 1.0, 1.0, 0.0, false, false, false, 0u,
    );
    if OPTICS {
        walk.light *= start_polar(along, true);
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
        var v = Vertex(
            vec3(0.0), NOTHING, vec3(0.0), -walk.along, Light(0.0), medium.scatter, medium.lean,
            walk.solids,
        );
        var reach = min(hit.at, 2.0 * settings.farthest);
        total += walk.light * gas_glow(medium, walk.place, walk.along, reach, aimed_before(walk, medium));
        let wanted = select(FAR, -log(1.0 - random().x) / medium.scatter, medium.scatter > 0.0);
        let way = march(medium, walk.place, walk.along, reach, wanted);
        let in_fog = way.at < reach;
        reach = way.at;
        v.scatter *= way.density;
        walk.light *= exp(-absorbed(medium, walk.place, walk.along, way));
        if in_fog || hit.thing != NOTHING {
            tick(walk, way.at);
        }
        if OPTICS {
            walk.light *= optic_way(walk.solids, walk.place, walk.along, way.at);
        }
        walk.place += reach * walk.along;
        walk.travelled += reach;
        if !in_fog {
            // Light that this path could have aimed at counts by the balance of both ways.
            if hit.thing == NOTHING {
                var above = sky(walk.along);
                if OPTICS {
                    above *= polar_sky(walk.along);
                }
                let start = walk.place - reach * walk.along;
                total += keep(walk.light * above, Light(1.0), way_to_sky(walk, start));
                for (var i = 0u; i < settings.lamps; i++) {
                    let lamp = scene.lamps[i];
                    if lamp.disc > 0.0 && dot(walk.along, lamp.facing) >= lamp.cone {
                        let aimed = select(0.0, aim_density(i, walk.place, 1.0, 1.0), walk.open);
                        let found = walk.light * lamp.glow * walk.ahead / (walk.ahead + aimed);
                        total += keep(found, Light(1.0), way_to_sky(walk, start));
                    }
                }
                return total;
            }
            let thing = hit.thing;
            let matter = scene.things[thing].matter;
            let facing = dot(hit.normal, walk.along);
            if matter == LAMP {
                let lamp = scene.things[thing].lamp;
                if facing < 0.0 {
                    let from_place = walk.place - walk.travelled * walk.along;
                    let aimed = select(0.0, aim_density(lamp, from_place, walk.travelled, -facing), walk.open);
                    let found = walk.light * glow_of(lamp, -facing) * walk.ahead
                        / (walk.ahead + settings.aim_lamp * aimed);
                    total += keep(found, Light(1.0), Light(0.0));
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
            v.thing = thing;
            v.normal = select(hit.normal, -hit.normal, facing > 0.0);
            v.colour = colour_at(thing, walk.place);
        }
        v.place = walk.place;
        if settings.lamps > 0u && settings.aim_lamp > 0.0 && walk.bounces + 1u < settings.bounces {
            let lamp = pick_lamp();
            let at = aim_at_lamp(v.place, lamp);
            let turn = lobe(v, at.along);
            let cosine = select(abs(dot(v.normal, at.along)), 1.0, in_fog);
            var arriving = turn.light * at.glow * cosine;
            if OPTICS {
                arriving *= polar_aim(v, at.along, turn.light);
            }
            if largest(arriving) > 0.0 {
                let gap = between(v.place, at.along, at.distance, v.solids, v.thing);
                let found = walk.light * arriving * gap.light / (at.density + turn.ahead);
                total += keep(found, Light(1.0), way_to_lamp(v, lamp, at));
            }
        }
        if settings.aim_gas != 0u && walk.bounces + 1u < settings.bounces {
            total += walk.light * aim_at_gas(v);
        }
        if !go_on(&walk, v, Sum(0.0, 0.0)) {
            return total;
        }
    }
    return total;
}

// The picture in tiles of 8 by 8 pixels.
@compute @workgroup_size(64)
fn reference(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) index: u32) {
    let tile = nth_tile(settings.first + group.x);
    let at = tile * 8u + vec2(index % 8u, index / 8u);
    if at.x >= settings.width || at.y >= settings.height {
        return;
    }
    let pixel = at.y * settings.width + at.x;
    random_key = vec2(settings.seed, pixel);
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
