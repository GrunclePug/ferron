// The slow way that is exactly right in the end: one path for each pixel from the eye, with a ray to
// each kind of lamp from every surface (Kajiya 1986, Veach 1997).

struct Settings {
    eye: vec3<f32>,
    pass_number: u32,
    right: vec3<f32>,       // to the edge of the picture
    width: u32,
    up: vec3<f32>,
    height: u32,
    ahead: vec3<f32>,
    most: u32,              // surfaces on a path
    spread: f32,            // width of a pixel at a distance of 1
    seed: u32,
    first_row: u32,
    pad: u32,
}

@group(0) @binding(0) var<uniform> settings: Settings;
@group(0) @binding(1) var<storage, read_write> film: array<vec4<f32>>;
@group(0) @binding(2) var light_out: texture_storage_2d<rgba32float, write>;

// How much one of two ways to find the same light counts (Veach's power heuristic).
fn weight(chance: f32, other: f32) -> f32 {
    let a = chance * chance;
    return select(a / (a + other * other), 1.0, other <= 0.0 || a > 1e30);
}

// Paths with little light left end by chance.
fn goes_on(step: u32, left: ptr<function, Light>, dice: f32) -> bool {
    if step <= 3u {
        return true;
    }
    let go_on = min(max(max((*left).x, (*left).y), max((*left).z, (*left).w)), 0.95);
    *left /= max(go_on, 1e-30);
    return dice < go_on;
}

fn follow(start_at: vec3<f32>, towards: vec3<f32>, dice: ptr<function, vec4<u32>>) -> Light {
    var light = Light(0.0);
    var left = Light(1.0);
    var start = start_at;
    var along = towards;
    // The chance of the last direction, or 0 if light from lamps can only be found this way.
    var chance = 0.0;
    // How far the path came since then through clear sheets.
    var gone = 0.0;
    var hue = NONE;
    var cone = 0.0;
    var spread = settings.spread;
    for (var i = 0u; i < settings.most; i++) {
        let spot = find(start, along, cone, spread);
        var hazy = -1.0;
        if world.hazy != 0u {
            hazy = meet_haze(start, along, way_in_haze(spot), &left, roll(dice));
        }
        if hazy >= 0.0 {
            // Haze sends the light elsewhere.
            let at = start + hazy * along;
            var beams = array(from_lamp(at, roll(dice), roll(dice).xy), from_sky(roll(dice)), from_sun(roll(dice).xy));
            for (var j = 0u; j < 3u; j++) {
                let beam = beams[j];
                if beam.chance > 0.0 && any(beam.light > vec4(0.0)) {
                    let part = haze_sends(dot(along, beam.along));
                    light += left * part * beam.light * weight(beam.chance, part)
                        * lets_through(at, beam.along, beam);
                }
            }
            let next = haze_turn(along, dice);
            chance = haze_sends(dot(along, next));
            along = next;
            start = at;
            gone = 0.0;
            if !goes_on(i, &left, roll(dice).x) {
                break;
            }
            continue;
        }
        if spot.distance < 0.0 {
            light += left * sky_light(along) * weight(chance, select(0.0, sky_chance(along), chance > 0.0));
            if world.sun_radius > 0.0 && dot(along, world.sun_towards) > cos(world.sun_radius) {
                let share = sun_share();
                light += left * world.sun / share * weight(chance, select(0.0, 1.0 / share, chance > 0.0));
            }
            break;
        }
        cone += spread * spot.distance;
        let glass_here = spot.clear * (1.0 - spot.metal);
        if !spot.front && matters[spot.matter].thin == 0u && matters[spot.matter].clear > 0.0 {
            left *= deep(spot.matter, spot.distance);
        }
        if any(spot.glow > vec4(0.0)) {
            light += left * spot.glow * weight(chance, select(0.0, lamp_chance(spot, along, gone + spot.distance), chance > 0.0));
        }
        let what = roll(dice);
        if what.x < glass_here {
            let way = scatter_clear(spot, -along, &hue, EXACT, roll(dice));
            left *= way.light;
            if all(left <= vec4(0.0)) {
                break;
            }
            let straight = matters[spot.matter].thin == 1u && spot.rough < MIRROR && dot(way.along, along) > 0.9999;
            gone += spot.distance;
            if !straight {
                chance = 0.0;
                gone = 0.0;
                along = way.along;
            }
            start = off(spot.at, spot.flat * select(-1.0, 1.0, dot(along, spot.flat) > 0.0));
        } else {
            let look = look_of(spot, -along);
            let outside = off(spot.at, spot.flat);
            // A ray to each kind of lamp.
            var beams = array(from_lamp(spot.at, roll(dice), roll(dice).xy), from_sky(roll(dice)), from_sun(what.yz));
            for (var j = 0u; j < 3u; j++) {
                let beam = beams[j];
                if beam.chance <= 0.0 {
                    continue;
                }
                let value = value_of(look, beam.along);
                if all(value.light <= vec4(0.0)) || all(beam.light <= vec4(0.0)) {
                    continue;
                }
                light += left * value.light * beam.light * weight(beam.chance, value.chance)
                    * lets_through(spot.at, spot.flat, beam);
            }
            let way = scatter(look, roll(dice));
            left *= way.light;
            chance = way.chance;
            gone = 0.0;
            along = way.along;
            spread = max(spread, 0.25 * square(spot.rough));
            start = select(off(spot.at, -spot.flat), outside, dot(along, spot.flat) > 0.0);
            if all(left <= vec4(0.0)) {
                break;
            }
        }
        if !goes_on(i, &left, what.w) {
            break;
        }
    }
    return light;
}

@compute @workgroup_size(8, 8)
fn reference(@builtin(global_invocation_id) id: vec3<u32>) {
    let pixel = vec2(id.x, id.y + settings.first_row);
    if pixel.x >= settings.width || pixel.y >= settings.height {
        return;
    }
    var dice = vec4(pixel, settings.pass_number, settings.seed << 16u);
    let jitter = roll(&dice).xy;
    let at = (vec2<f32>(pixel) + jitter) / vec2(f32(settings.width), f32(settings.height)) * 2.0 - 1.0;
    let along = normalize(settings.ahead + at.x * settings.right - at.y * settings.up);
    let light = follow(settings.eye, along, &dice);
    film[pixel.y * settings.width + pixel.x] += light;
}

// The mean of all passes, as X, Y and Z of the CIE, each 1 for white light with 1 cd/m².
@compute @workgroup_size(8, 8)
fn develop(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= settings.width || id.y >= settings.height {
        return;
    }
    let light = film[id.y * settings.width + id.x] / f32(max(settings.pass_number, 1u));
    let seen = vec3(dot(light, SEEN_X) / 0.95047, dot(light, SEEN_Y), dot(light, SEEN_Z) / 1.08883);
    textureStore(light_out, id.xy, vec4(max(seen, vec3(0.0)), 1.0));
}
