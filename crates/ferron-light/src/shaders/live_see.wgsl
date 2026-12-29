// What each pixel sees, straight on or through mirrors and glass.

@group(2) @binding(8) var diffuse_out: texture_storage_2d<rgba16float, write>;
@group(2) @binding(9) var specular_out: texture_storage_2d<rgba16float, write>;
@group(2) @binding(10) var normal_out: texture_storage_2d<rgba16float, write>;
@group(2) @binding(11) var motion_out: texture_storage_2d<rgba32float, write>;

// A look from the eye, on its way to the first thing that keeps light.
struct Glance {
    start: vec3<f32>,
    along: vec3<f32>,
    steps: u32,
    spot: Spot,             // the last thing that it met, with a distance below 0 if there is nothing
    light: Light,
    left: Light,
    inside: vec2<u32>,      // clear matter around the ray
    hue: u32,
    far: f32,               // along the whole way
    spread: f32,
    width: f32,             // below 0 behind a focus
    bent: bool,             // whether there was glass or a mirror
    likely: bool,           // whether the way with the most light would have been the same
    sun_found: bool,
    veil: Veil,             // one of the ways through haze, more often one with much of it
    veil_all: f32,
    veil_here: f32,         // how much of all is in the chosen one
    hazy: f32,              // metres of the thickest fog
    ahead: Light,           // like that of `Glow`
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

fn look_from_eye(towards: vec3<f32>) -> Glance {
    var look: Glance;
    look.start = live.eye;
    look.along = towards;
    look.left = Light(1.0);
    look.inside = clear_around(live.eye);
    look.hue = NONE;
    look.spread = live.spread;
    look.likely = true;
    return look;
}

const GOES_ON = 0u;
const ENDS = 1u;
const AT_GLASS = 2u;
const MOST_LOOKS = 12u;

// Follow a look to the next thing. The ray is as wide as a pixel, and curved glass and mirrors make it wider or narrower
// (after Akenine-Moeller and others 2021). Where it is wider than the Sun, it always gets a part of the light, instead
// of all of it once in a while: a glint on a small ball would flash otherwise.
//
// Without `by_chance` it takes the way with the most light at each glass, and with `only_first`, it stops there.
fn look_on(seen: ptr<function, Glance>, dice: ptr<function, vec4<u32>>, by_chance: bool, only_first: bool) -> u32 {
    let start = (*seen).start;
    let along = (*seen).along;
    var spread = (*seen).spread;
    let spot = find(start, along, abs((*seen).width), abs(spread));
    (*seen).spot = spot;
    let far = way_in_haze(spot, (*seen).inside, way_out(start, along));
    let hazy_way = way_of_haze(start, along, far);
    if has_fire() {
        var rest = (*seen).left;
        (*seen).light += fire_along(start, along, far, FULL, &rest);
    }
    if hazy_way.y > hazy_way.x {
        let depth = haze_depth(start, along, far);
        let lets = left_behind(depth, FULL);
        // The colour of all of it together.
        let fog = world.haze * depth.x;
        let smoke_too = smoke_as().out * depth.y;
        let keeps = (fog * world.haze_keeps + smoke_too * smoke_as().keeps) / max(fog + smoke_too, vec4(1e-20));
        // What the haze before this one turned a little still comes from here.
        let left = (*seen).left * (1.0 + (*seen).ahead);
        let from_haze = left * keeps * (1.0 - lets);
        (*seen).hidden += from_haze;
        if by_chance {
            let much = all_of(from_haze);
            (*seen).veil_all += much;
            if roll(dice).x * (*seen).veil_all < much {
                (*seen).veil_here = much;
                (*seen).veil = Veil(start + hazy_way.x * along, hazy_way.y - hazy_way.x, along, 0.0, pack_light(left), NONE, NONE, NONE, (*seen).hazy, array(0u, 0u));
            }
        }
        (*seen).left *= lets;
        (*seen).hazy += depth.x;
        (*seen).ahead = exp(min((world.haze - world.haze_soft) * (*seen).hazy, Light(60.0))) - 1.0;
    }
    if spot.distance < 0.0 {
        let end = start + far * along;
        (*seen).light += (*seen).left * far_light_seen(end, along, abs(spread), (*seen).ahead);
        if !(*seen).sun_found {
            (*seen).light += (*seen).left * sun_seen(end, along) * haze_lets(end, along, FAR, FULL);
        }
        return ENDS;
    }
    (*seen).far += spot.distance;
    (*seen).width += spread * spot.distance;
    (*seen).left *= left_of(spot, (*seen).inside);
    (*seen).light += (*seen).left * spot.glow;
    let glass = spot.clear * (1.0 - spot.metal);
    var chance = roll(dice);
    if !by_chance {
        chance = vec4(0.5);
    }
    let is_glass = chance.x < glass;
    if is_glass != (glass > 0.5) {
        (*seen).likely = false;
    }
    var look: Look;
    if !is_glass {
        look = look_of(spot, -along);
        // A mirror shows something else, unless there is a base under it.
        if !(look.mirror && look.chances.x >= 1.0) {
            return ENDS;
        }
    }
    if only_first {
        return AT_GLASS;
    }
    (*seen).bent = true;
    let slope = max(-dot(spot.normal, along), 0.1);
    let turn = curve_of(spot) * (*seen).width / sqrt(slope);
    let matter = matters[spot.matter];
    if is_glass {
        var rolled = roll(dice);
        if !by_chance {
            // No surface sends exactly half of the light back, so this is the brighter way.
            rolled = vec4(0.5);
            (*seen).hue = 32u;
        }
        var hue = (*seen).hue;
        let way = scatter_clear(spot, -along, &hue, QUICK, rolled);
        (*seen).hue = hue;
        (*seen).left *= way.light;
        if !way.likely || !way.smooth_way || matter.thin == 0u && matter.spread > 0.0 {
            (*seen).likely = false;
        }
        if dot(way.along, spot.flat) > 0.0 {
            spread += 2.0 * turn;
        } else if matter.thin == 0u {
            let bend = select(1.0 / matter.bend, matter.bend, spot.front);
            spread = spread / bend - turn * (1.0 - 1.0 / bend);
        }
        (*seen).along = way.along;
        (*seen).inside = inside_after(spot, way.along, (*seen).inside);
    } else {
        spread += 2.0 * turn;
        let shown = mirrored(look, chance.y);
        (*seen).along = shown.along;
        (*seen).left *= shown.light;
        if look.tilt.is_on {
            (*seen).likely = false;
        }
    }
    (*seen).spread = spread;
    (*seen).steps += 1u;
    if all((*seen).left <= vec4(0.0)) || (*seen).steps >= MOST_LOOKS {
        (*seen).spot.distance = -1.0;
        return ENDS;
    }
    let next = (*seen).along;
    let outwards = spot.flat * select(-1.0, 1.0, dot(next, spot.flat) > 0.0);
    (*seen).start = off(spot.at, outwards, spot.skin);
    if by_chance && world.sun_radius > 0.0 && (dot(next, spot.flat) > 0.0) == spot.front && matter.thin == 0u {
        // The circle with the same area as the square of the pixel.
        let radius = min(sqrt(square(world.sun_radius) + square(spread * 0.5642)), 1.5);
        if dot(next, world.sun_towards) > cos(radius) {
            let share = 2.0 * PI * (1.0 - cos(radius));
            (*seen).light += (*seen).left * world.sun / share * sun_passes(spot.at)
                * lets_through(spot.at, outwards, spot.skin, (*seen).inside, from_sun(spot.at, roll(dice).xy), SOFT);
        }
        (*seen).sun_found = true;
    }
    return GOES_ON;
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

fn towards_pixel(at: vec2<u32>) -> vec3<f32> {
    let place = (vec2<f32>(at) + live.jitter) / vec2(f32(live.width), f32(live.height)) * 2.0 - 1.0;
    return normalize(live.ahead + place.x * live.right - place.y * live.up);
}

fn note_pixel(number: u32, seen: Glance) {
    var pixel: Pixel;
    pixel.thing = NONE;
    pixel.light = pack_light(seen.light);
    pixel.fine = NONE;
    pixel.lesson = NONE;
    pixel.wide = NONE;
    if seen.spot.distance >= 0.0 {
        pixel.thing = seen.spot.thing;
        pixel.part = seen.spot.part;
        pixel.across = seen.spot.across;
        pixel.along = pack_direction(seen.along);
        pixel.cone = abs(seen.width);
        pixel.left = pack_light(seen.left);
        pixel.inside = seen.inside.x;
    }
    if has_haze() {
        var veil = seen.veil;
        veil.left = pack_light(unpack_light(veil.left) / max(seen.veil_here / max(seen.veil_all, 1e-30), 1e-6));
        glows[number] = Glow(pack_light(seen.light), pack_light(seen.ahead), vec2(0u));
        pixel.light = vec2(0u);
        veils[number] = veil;
    }
    pixels[number] = pixel;
}

// What a denoiser wants to know.
fn draw_guides(at: vec2<u32>, steady: Glance) {
    let along = towards_pixel(at);
    var diffuse = vec3(0.0);
    var specular = vec3(0.0);
    var normal = vec4(-along, 1.0);
    // Where it seems to be.
    var place = along * steady.far;
    var before = place + live.eye - live.old_eye;
    var moves = vec3(0.0);
    if steady.spot.distance >= 0.0 {
        let spot = steady.spot;
        let look = look_of(spot, -steady.along);
        diffuse = as_seen(steady.left * (look.dull + look.through * look.lets));
        // Haze is white, more or less, and hides the colours behind it.
        diffuse += as_seen(steady.hidden);
        specular = as_seen(steady.left * (look.kept + look.coat.kept));
        // The shine that is stronger says how rough it is.
        normal = vec4(spot.normal, select(look.rough, sqrt(look.coat.alpha), look.chances.w > look.chances.x));
        moves = spot_before(spot) - spot.at;
    } else {
        place = along;
        before = along;
    }
    let now_at = on_picture(place, live.right, live.up, live.ahead);
    let old_at = on_picture(before + moves, live.old_right, live.old_up, live.old_ahead);
    // Whether it rests, up to half a pixel.
    let rests = distance(old_at.xy, on_picture(before, live.old_right, live.old_up, live.old_ahead).xy) < 0.5;
    textureStore(diffuse_out, at, vec4(diffuse, select(0.0, 1.0, rests)));
    textureStore(specular_out, at, vec4(specular, 1.0));
    textureStore(normal_out, at, normal);
    let far = select(0.0, 1.0, steady.spot.distance >= 0.0);
    textureStore(motion_out, at, vec4(
        old_at.xy - now_at.xy,
        mix(1e5, now_at.z, far),
        (old_at.z - now_at.z) * far,
    ));
}

fn dice_for(at: vec2<u32>) -> vec4<u32> {
    return vec4(at, live.frame, live.seed << 16u);
}

// Most pixels show the first thing that is there. Those with glass or a mirror come into a list.
@compute @workgroup_size(8, 8)
fn see(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= live.width || id.y >= live.height {
        return;
    }
    smoke_pace = 1.0;
    let number = id.y * live.width + id.x;
    var dice = dice_for(id.xy);
    var seen = look_from_eye(towards_pixel(id.xy));
    if look_on(&seen, &dice, true, true) == AT_GLASS {
        put(QUESTIONS, number);
        return;
    }
    note_pixel(number, seen);
    draw_guides(id.xy, seen);
}

// Work for `see_on`.
@compute @workgroup_size(1)
fn count_glass() {
    hand_out(QUESTIONS);
}

// The pixels of that list from the beginning, through all glass.
@compute @workgroup_size(64)
fn see_on() {
    smoke_pace = 1.0;
    let count = atomicLoad(&lists[AT_WORK]);
    var number = 0u;
    var at = vec2(0u);
    var dice = vec4(0u);
    var seen: Glance;
    var goes_on = false;
    for (var round = 0u; round < ROUNDS; round++) {
        if !goes_on {
            if !take_next(QUESTIONS, count, &number) {
                break;
            }
            at = vec2(number % live.width, number / live.width);
            dice = dice_for(at);
            seen = look_from_eye(towards_pixel(at));
        }
        goes_on = look_on(&seen, &dice, true, false) == GOES_ON;
        if !goes_on {
            note_pixel(number, seen);
            if seen.likely {
                draw_guides(at, seen);
            } else {
                put(0u, number);
            }
        }
    }
}

// Work for `see_likely`.
@compute @workgroup_size(1)
fn count_unlikely() {
    hand_out(0u);
}

// A denoiser wants to know what is there, and that can't be another way through glass in each picture. So there is
// another look for pixels that didn't show the likely way.
@compute @workgroup_size(64)
fn see_likely() {
    smoke_pace = 1.0;
    let count = atomicLoad(&lists[AT_WORK]);
    var number = 0u;
    var at = vec2(0u);
    var dice = vec4(0u);
    var seen: Glance;
    var goes_on = false;
    for (var round = 0u; round < ROUNDS; round++) {
        if !goes_on {
            if !take_next(0u, count, &number) {
                break;
            }
            at = vec2(number % live.width, number / live.width);
            seen = look_from_eye(towards_pixel(at));
        }
        goes_on = look_on(&seen, &dice, false, false) == GOES_ON;
        if !goes_on {
            draw_guides(at, seen);
        }
    }
}
