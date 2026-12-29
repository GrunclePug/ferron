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

@group(2) @binding(0) var<uniform> settings: Settings;
@group(2) @binding(1) var<storage, read_write> film: array<vec4<f32>>;
@group(2) @binding(2) var light_out: texture_storage_2d<rgba32float, write>;

// How much one of two ways to find the same light counts (Veach's power heuristic).
fn weight(chance: f32, other: f32) -> f32 {
    let a = chance * chance;
    return select(a / (a + other * other), 1.0, other <= 0.0 || a > 1e30);
}

// How often haze can turn a path. White fog takes nothing away, and a part of its light only comes out after
// hundreds of turns.
const TURNS = 4096u;

// Paths with little light left end by chance. The others never do: a few that stood for all that ended would
// count millions of times after a while, and nobody has the time to wait for one of those.
fn goes_on(step: u32, left: ptr<function, Light>, dice: f32) -> bool {
    if step <= 3u {
        return true;
    }
    let go_on = min(max(max((*left).x, (*left).y), max((*left).z, (*left).w)), 1.0);
    *left /= max(go_on, 1e-30);
    return dice < go_on;
}

// Light from a ray to each kind of lamp.
fn from_lamps(look: Look, spot: Spot, inside: vec2<u32>, sun: vec2<f32>, dice: ptr<function, vec4<u32>>) -> Light {
    var light = Light(0.0);
    var beams = array(from_lamp(spot.at, roll(dice), roll(dice).xy), from_sky(spot.at, roll(dice)), from_sun(spot.at, sun));
    for (var i = 0u; i < 3u; i++) {
        let beam = beams[i];
        if beam.chance <= 0.0 {
            continue;
        }
        let value = value_of(look, beam.along);
        if all(value.light <= vec4(0.0)) || all(beam.light <= vec4(0.0)) {
            continue;
        }
        light += value.light * beam.light * weight(beam.chance, value.chance)
            * lets_through(spot.at, spot.flat, spot.skin, inside, beam, FULL);
    }
    if has_fire() {
        let beam = from_fire(spot.at, roll(dice));
        let value = value_of(look, beam.along);
        if any(value.light * beam.light > vec4(0.0)) {
            light += value.light * beam.light * weight(beam.chance, value.chance)
                * fire_seen(spot.at, spot.flat, spot.skin, inside, beam.along, FULL);
        }
    }
    return light;
}

fn follow(start_at: vec3<f32>, towards: vec3<f32>, dice: ptr<function, vec4<u32>>) -> Light {
    var light = Light(0.0);
    var left = Light(1.0);
    var start = start_at;
    var along = towards;
    var inside = clear_around(start);
    // The chance of the last direction, or 0 if light from lamps can only be found this way.
    var chance = 0.0;
    // How far the path came since then through clear sheets.
    var gone = 0.0;
    // The chance that a fire would have been found in this direction otherwise.
    var fire_other = 0.0;
    var hue = NONE;
    var cone = 0.0;
    var turns = 0u;
    for (var i = 0u; i < settings.most + turns; i++) {
        var spot = find(start, along, cone, settings.spread);
        var hazy = -1.0;
        if has_haze() {
            if has_fire() {
                var rest = left;
                light += weight(chance, fire_other)
                    * fire_along(start, along, way_in_haze(spot, inside, FAR), FULL, &rest);
            }
            hazy = meet_haze(start, along, way_in_haze(spot, inside, FAR), FULL, &left, roll(dice));
        }
        if hazy >= 0.0 {
            // Haze sends the light elsewhere.
            turns = min(turns + 1u, TURNS);
            let at = start + hazy * along;
            var beams = array(from_lamp(at, roll(dice), roll(dice).xy), from_sky(at, roll(dice)), from_sun(at, roll(dice).xy));
            for (var j = 0u; j < 3u; j++) {
                let beam = beams[j];
                if beam.chance > 0.0 && any(beam.light > vec4(0.0)) {
                    let part = haze_sends(dot(along, beam.along), FULL);
                    light += left * part * beam.light * weight(beam.chance, part)
                        * lets_through(at, beam.along, 0.0, IN_AIR, beam, FULL);
                }
            }
            let next = haze_turn(along, FULL, dice);
            if has_fire() {
                let beam = from_fire(at, roll(dice));
                let part = haze_sends(dot(along, beam.along), FULL);
                light += left * part * beam.light * weight(beam.chance, part)
                    * fire_seen(at, beam.along, 0.0, IN_AIR, beam.along, FULL);
                fire_other = fire_chance(at, next);
            }
            chance = haze_sends(dot(along, next), FULL);
            along = next;
            start = at;
            gone = 0.0;
            if !goes_on(i, &left, roll(dice).x) {
                break;
            }
            continue;
        }
        if spot.distance < 0.0 {
            light += left * sky_exact(start, along, settings.spread)
                * weight(chance, select(0.0, sky_chance(along), chance > 0.0));
            let sun = sun_seen(start, along);
            if any(sun > vec4(0.0)) {
                light += left * sun * weight(chance, select(0.0, 1.0 / sun_share(), chance > 0.0));
            }
            break;
        }
        cone += settings.spread * spot.distance;
        let glass_here = spot.clear * (1.0 - spot.metal);
        left *= left_of(spot, inside);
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
                fire_other = 0.0;
                gone = 0.0;
                along = way.along;
            }
            inside = inside_after(spot, along, inside);
            start = off(spot.at, spot.flat * select(-1.0, 1.0, dot(along, spot.flat) > 0.0), spot.skin);
        } else {
            var look = look_of(spot, -along);
            let is_deep = goes_under(spot, 0.0);
            if is_deep {
                look = without_base(look);
            }
            light += left * from_lamps(look, spot, inside, what.yz, dice);
            var chosen = roll(dice);
            if is_deep && chosen.x >= 1.0 - look.chances.z {
                // Light goes under the surface, and on from another place.
                let door = walk_under(spot, 2048u, dice);
                left *= door.light * look.lets * (1.0 - spot.metal) / look.chances.z;
                if all(left <= vec4(0.0)) {
                    break;
                }
                spot = door.spot;
                look = door_of(spot);
                chosen = roll(dice);
                light += left * from_lamps(look, spot, inside, roll(dice).xy, dice);
            }
            let way = scatter(look, chosen);
            left *= way.light;
            chance = way.chance;
            gone = 0.0;
            along = way.along;
            start = off(spot.at, spot.flat * select(-1.0, 1.0, dot(along, spot.flat) > 0.0), spot.skin);
            if all(left <= vec4(0.0)) {
                break;
            }
            fire_other = 0.0;
            if chance > 0.0 && has_fire() {
                fire_other = fire_chance(spot.at, along);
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
    smoke_pace = 1.0;
    smoke_full = 1u;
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
