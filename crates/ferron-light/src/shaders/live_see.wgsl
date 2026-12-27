// What each pixel sees, straight on or through mirrors and glass.

@group(0) @binding(8) var diffuse_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(9) var specular_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(10) var normal_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(11) var motion_out: texture_storage_2d<rgba32float, write>;

@group(0) @binding(15) var<storage, read_write> veils: array<Veil>;

struct Seen {
    spot: Spot,             // with a distance below 0 if there is nothing
    light: Light,
    left: Light,
    along: vec3<f32>,
    cone: f32,
    inside: vec2<u32>,      // clear matter around the ray
    far: f32,               // along the whole way
    bent: bool,             // whether there was glass or a mirror
    veil: Veil,             // one of the ways through haze, more often one with much of it
    veil_chance: f32,
    ahead: Light,           // like that of `Veil`
    hidden: Light,          // part of the light that comes from haze instead, if all had the same light
}

// How much the normal turns on the way over a triangle, in radians for each metre. Above 0 if the ray meets
// the outside of the bend.
fn curve_of(spot: Spot) -> f32 {
    let thing = things[spot.thing];
    let i = corners_of(thing, spot.part);
    let a = corners[i.x];
    var bend = 0.0;
    for (var j = 1u; j < 3u; j++) {
        let b = corners[i[j]];
        let way = b.at - a.at;
        let turn = unpack_direction(b.normal) - unpack_direction(a.normal);
        let long = length(turned(thing, way));
        bend += 0.5 * sign(dot(turn, way)) * length(turn) / max(long, 1e-9);
    }
    return select(-bend, bend, spot.front);
}

// Follow a ray from the eye to the first thing that keeps light. It is as wide as a pixel, and curved glass
// and mirrors make it wider or narrower (after Akenine-Moeller and others 2021). Where it is wider than the
// Sun, it always gets a part of the light, instead of all of it once in a while: a glint on a small ball
// would flash otherwise.
//
// Without dice it takes the way with the
// most light at each glass.
fn look_along(towards: vec3<f32>, dice: ptr<function, vec4<u32>>, by_chance: bool) -> Seen {
    var seen: Seen;
    seen.left = Light(1.0);
    var spread = live.spread;
    var width = 0.0;        // below 0 behind a focus
    var sun_found = false;
    var start = live.eye;
    var along = towards;
    seen.inside = clear_around(start);
    var hue = NONE;
    var veils_all = 0.0;
    var veil_here = 0.0;    // how much of all is in the chosen one
    var hazy = 0.0;         // metres of the thickest fog
    for (var i = 0u; i < 12u; i++) {
        let spot = find(start, along, seen.cone, abs(spread));
        seen.along = along;
        seen.spot = spot;
        let far = way_in_haze(spot, seen.inside, way_out(start, along));
        let hazy_way = way_of_haze(start, along, far);
        if has_fire() {
            var rest = seen.left;
            seen.light += fire_along(start, along, far, FULL, &rest);
        }
        if hazy_way.y > hazy_way.x {
            let depth = haze_depth(start, along, far);
            let lets = left_behind(depth, FULL);
            // The colour of all of it together.
            let fog = world.haze * depth.x;
            let smoke_too = smoke_as().out * depth.y;
            let keeps = (fog * world.haze_keeps + smoke_too * smoke_as().keeps) / max(fog + smoke_too, vec4(1e-20));
            let from_haze = seen.left * keeps * (1.0 - lets);
            seen.hidden += from_haze;
            if by_chance {
                let much = all_of(from_haze);
                veils_all += much;
                if roll(dice).x * veils_all < much {
                    veil_here = much;
                    seen.veil = Veil(start + hazy_way.x * along, hazy_way.y - hazy_way.x, along, NONE, seen.left, NONE, NONE, 0.0, 0u, Light(0.0), Light(0.0), Light(0.0));
                }
                seen.veil_chance = veil_here / max(veils_all, 1e-30);
            }
            seen.left *= lets;
            hazy += depth.x;
            seen.ahead = exp(min((world.haze - world.haze_soft) * hazy, Light(60.0))) - 1.0;
        }
        if spot.distance < 0.0 {
            let end = start + far * along;
            seen.light += seen.left * far_light_seen(end, along, abs(spread), seen.ahead);
            if !sun_found {
                seen.light += seen.left * sun_seen(end, along) * haze_lets(end, along, FAR, FULL);
            }
            return seen;
        }
        seen.far += spot.distance;
        width += spread * spot.distance;
        seen.cone = abs(width);
        seen.left *= left_of(spot, seen.inside);
        seen.light += seen.left * spot.glow;
        let glass = spot.clear * (1.0 - spot.metal);
        let slope = max(-dot(spot.normal, along), 0.1);
        let turn = curve_of(spot) * width / sqrt(slope);
        var chance = roll(dice);
        if !by_chance {
            chance = vec4(0.5);
        }
        if chance.x < glass {
            seen.bent = true;
            var rolled = roll(dice);
            if !by_chance {
                // No surface sends exactly half of the light back, so this is the brighter way.
                rolled = vec4(0.5);
                hue = 32u;
            }
            let way = scatter_clear(spot, -along, &hue, QUICK, rolled);
            seen.left *= way.light;
            if dot(way.along, spot.flat) > 0.0 {
                spread += 2.0 * turn;
            } else if matters[spot.matter].thin == 0u {
                let bend = select(1.0 / matters[spot.matter].bend, matters[spot.matter].bend, spot.front);
                spread = spread / bend - turn * (1.0 - 1.0 / bend);
            }
            along = way.along;
            seen.inside = inside_after(spot, along, seen.inside);
        } else {
            let look = look_of(spot, -along);
            // A mirror shows something else, unless there is a base under it.
            if !(look.mirror && look.chances.x >= 1.0) {
                return seen;
            }
            seen.bent = true;
            spread += 2.0 * turn;
            let shown = mirrored(look, chance.y);
            along = shown.along;
            seen.left *= shown.light;
        }
        if all(seen.left <= vec4(0.0)) {
            break;
        }
        let outwards = spot.flat * select(-1.0, 1.0, dot(along, spot.flat) > 0.0);
        start = off(spot.at, outwards, spot.skin);
        if by_chance && world.sun_radius > 0.0 && (dot(along, spot.flat) > 0.0) == spot.front
            && matters[spot.matter].thin == 0u {
            // The circle with the same area as the square of the pixel.
            let radius = min(sqrt(square(world.sun_radius) + square(spread * 0.5642)), 1.5);
            if dot(along, world.sun_towards) > cos(radius) {
                let share = 2.0 * PI * (1.0 - cos(radius));
                seen.light += seen.left * world.sun / share * sun_passes(spot.at)
                    * lets_through(spot.at, outwards, spot.skin, seen.inside, from_sun(spot.at, roll(dice).xy), SOFT);
            }
            sun_found = true;
        }
    }
    seen.spot.distance = -1.0;
    return seen;
}

// The colour of a surface in daylight.
fn as_seen(part: Light) -> vec3<f32> {
    return clamp(to_colour(part * DAYLIGHT), vec3(0.0), vec3(1.0));
}

// Where a direction or a place is in the picture of a camera, in pixels, and how deep.
fn on_picture(p: vec3<f32>, right: vec3<f32>, up: vec3<f32>, ahead: vec3<f32>) -> vec3<f32> {
    let depth = dot(p, ahead);
    let at = vec2(dot(p, right) / dot(right, right), -dot(p, up) / dot(up, up)) / max(depth, 1e-6);
    return vec3((at * 0.5 + 0.5) * vec2(f32(live.width), f32(live.height)), depth);
}

@compute @workgroup_size(8, 8)
fn see(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= live.width || id.y >= live.height {
        return;
    }
    smoke_pace = 1.0;
    var dice = vec4(id.xy, live.frame, live.seed << 16u);
    let at = (vec2<f32>(id.xy) + live.jitter) / vec2(f32(live.width), f32(live.height)) * 2.0 - 1.0;
    let along = normalize(live.ahead + at.x * live.right - at.y * live.up);
    let seen = look_along(along, &dice, true);
    var pixel: Pixel;
    pixel.thing = NONE;
    pixel.light = seen.light;
    pixel.cell = NONE;
    pixel.plain = NONE;
    pixel.fine = NONE;
    pixel.lesson = NONE;
    pixel.wide = NONE;
    pixel.mirrored_fine = NONE;
    pixel.mirrored_wide = NONE;
    if seen.spot.distance >= 0.0 {
        pixel.thing = seen.spot.thing;
        pixel.part = seen.spot.part;
        pixel.across = seen.spot.across;
        pixel.along = seen.along;
        pixel.cone = seen.cone;
        pixel.left = seen.left;
        pixel.inside = seen.inside.x;
    }
    if has_haze() {
        var veil = seen.veil;
        veil.left /= max(seen.veil_chance, 1e-6);
        veil.known = seen.light;
        veil.ahead = seen.ahead;
        pixel.light = Light(0.0);
        veils[id.y * live.width + id.x] = veil;
    }
    pixels[id.y * live.width + id.x] = pixel;

    // The denoiser wants to know what is there. That can't be another way in each picture.
    var steady = seen;
    if seen.bent {
        steady = look_along(along, &dice, false);
    }
    var diffuse = vec3(0.0);
    var specular = vec3(0.0);
    var normal = vec4(-along, 1.0);
    // Where it seems to be.
    var place = along * steady.far;
    var before = place + live.eye - live.old_eye;
    if steady.spot.distance >= 0.0 {
        let spot = steady.spot;
        let look = look_of(spot, -steady.along);
        diffuse = as_seen(steady.left * (look.dull + look.through * look.lets));
        // Haze is white, more or less, and hides the colours behind it.
        diffuse += as_seen(steady.hidden);
        specular = as_seen(steady.left * (look.kept + look.coat.kept));
        // The shine that is stronger says how rough it is.
        normal = vec4(spot.normal, select(look.rough, sqrt(look.coat.alpha), look.chances.w > look.chances.x));
        before += spot_before(spot) - spot.at;
    } else {
        place = along;
        before = along;
    }
    let now_at = on_picture(place, live.right, live.up, live.ahead);
    let old_at = on_picture(before, live.old_right, live.old_up, live.old_ahead);
    textureStore(diffuse_out, id.xy, vec4(diffuse, 1.0));
    textureStore(specular_out, id.xy, vec4(specular, 1.0));
    textureStore(normal_out, id.xy, normal);
    let far = select(0.0, 1.0, steady.spot.distance >= 0.0);
    textureStore(motion_out, id.xy, vec4(
        old_at.xy - now_at.xy,
        mix(1e5, now_at.z, far),
        (old_at.z - now_at.z) * far,
    ));
}
