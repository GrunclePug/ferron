// Where light comes from: triangles that shine, the Sun and the sky.

// A triangle that shines, in the world.
struct Lamp {
    corner: vec3<f32>,
    keep: f32,          // part of the draws of this place among those of its thing that stay with it
    side: vec3<f32>,
    alias_to: u32,      // where the rest goes
    other: vec3<f32>,
    thing: u32,
    normal: vec3<f32>,
    part: u32,
}

// A thing that shines.
struct Shiner {
    light: vec4<f32>,   // lumens
    middle: vec3<f32>,
    radius: f32,
    first: u32,         // its lamps
    count: u32,
    thing: u32,
    area: f32,
    chance: f32,        // to choose it by its lumens
    keep: f32,
    alias_to: u32,
    one_way: u32,       // whether all of it faces one direction
    // Photons bring the light of this picture and that of the one before in one go: the more of both,
    // and the parts of that which they are.
    most: vec4<f32>,
    now: vec4<f32>,
    was: vec4<f32>,
    quick: u32,         // 1 if it moves or flickers, and 2 if it did in the picture before
    pad_a: u32,
    pad_b: u32,
    pad_c: u32,
}

struct Heaven {
    light: vec4<f32>,
    chance: f32,        // to choose it, over its part of the sky
    keep: f32,
    alias_to: u32,
    pad: u32,
}

@group(1) @binding(5) var<storage, read> lamps: array<Lamp>;
@group(1) @binding(6) var<storage, read> heavens: array<Heaven>;
@group(1) @binding(20) var<storage, read> shiners: array<Shiner>;

// Light for a surface from one place of a lamp.
struct Beam {
    along: vec3<f32>,       // towards the lamp
    distance: f32,
    light: Light,           // for a surface that faces it, over the chance to choose it
    chance: f32,            // over directions
}

// Choose a thing that shines by its lumens.
fn any_shiner(dice: vec2<f32>) -> u32 {
    let at = min(u32(dice.x * f32(world.shiners)), world.shiners - 1u);
    return select(shiners[at].alias_to, at, dice.y < shiners[at].keep);
}

// Choose one of its triangles by their areas.
fn any_lamp(row: Shiner, dice: vec2<f32>) -> u32 {
    let at = row.first + min(u32(dice.x * f32(row.count)), row.count - 1u);
    return select(row.first + lamps[at].alias_to, at, dice.y < lamps[at].keep);
}

// A place on a triangle, with the same chance everywhere.
fn on_triangle(dice: vec2<f32>) -> vec2<f32> {
    let root = sqrt(dice.x);
    return vec2(root * (1.0 - dice.y), root * dice.y);
}

// How brightly a place on a lamp shines into a direction. `whole` is without its picture and beam.
fn lamp_glow(whole: Light, lamp: Lamp, across: vec2<f32>, cosine: f32) -> Light {
    var glow = whole;
    let matter = matters[things[lamp.thing].matter];
    if matter.beam > 0.0 {
        glow *= pow(cosine, matter.beam);
    }
    if matter.pictures.w != NONE {
        let i = corners_of(things[lamp.thing], lamp.part);
        let place = (1.0 - across.x - across.y) * corners[i.x].place + across.x * corners[i.y].place
            + across.y * corners[i.z].place;
        glow = glow * colour_at(matter.pictures.w, place, -8.0);
    }
    return glow;
}

// Light from a place on a thing that was chosen with some chance.
fn from_shiner(shiner: u32, chance: f32, at: vec3<f32>, which: vec2<f32>, dice: vec2<f32>) -> Beam {
    var beam: Beam;
    let row = shiners[shiner];
    let lamp = lamps[any_lamp(row, which)];
    let across = on_triangle(dice);
    let to = lamp.corner + across.x * lamp.side + across.y * lamp.other - at;
    let d2 = max(dot(to, to), 1e-12);
    beam.distance = sqrt(d2);
    beam.along = to / beam.distance;
    var cosine = -dot(lamp.normal, beam.along);
    let matter = matters[things[lamp.thing].matter];
    if matter.thin == 1u {
        cosine = abs(cosine);
    }
    if cosine <= 0.0 {
        return beam;
    }
    beam.chance = chance / row.area * d2 / cosine;
    beam.light = lamp_glow(matter.glow, lamp, across, cosine) / beam.chance;
    return beam;
}

fn from_lamp(at: vec3<f32>, which: vec4<f32>, dice: vec2<f32>) -> Beam {
    if world.shiners == 0u {
        return Beam();
    }
    let shiner = any_shiner(which.xy);
    return from_shiner(shiner, shiners[shiner].chance, at, which.zw, dice);
}

// The chance that `from_lamp` would have chosen a spot, from a place at this distance.
fn lamp_chance(spot: Spot, along: vec3<f32>, distance: f32) -> f32 {
    let shiner = things[spot.thing].shiner;
    if shiner == NONE {
        return 0.0;
    }
    return shiners[shiner].chance / shiners[shiner].area * square(distance)
        / max(abs(dot(spot.flat, along)), 1e-6);
}

fn sun_share() -> f32 {
    // How much of the sky the Sun takes.
    return 4.0 * PI * square(sin(0.5 * world.sun_radius));
}

fn from_sun(dice: vec2<f32>) -> Beam {
    var beam: Beam;
    if world.sun_radius <= 0.0 {
        return beam;
    }
    // 1 - cosine, which keeps its precision for such a small angle.
    let far = dice.x * 2.0 * square(sin(0.5 * world.sun_radius));
    let cosine = 1.0 - far;
    let out = sqrt(far * (2.0 - far));
    let turn = 2.0 * PI * dice.y;
    beam.along = frame(world.sun_towards) * vec3(out * cos(turn), out * sin(turn), cosine);
    beam.distance = FAR;
    beam.light = world.sun;
    beam.chance = 1.0 / sun_share();
    return beam;
}

// Where a direction is on the square of the sky, from 0 to 1: the way back from `Sky::direction`.
fn on_sky(along: vec3<f32>) -> vec2<f32> {
    let radius = sqrt(max(1.0 - abs(along.y), 0.0));
    let a = abs(along.xz);
    let turn = select(atan2(a.y, a.x) * (2.0 / PI), 0.0, all(a == vec2(0.0)));
    var p = vec2(radius - turn * radius, turn * radius);
    if along.y < 0.0 {
        p = 1.0 - p.yx;
    }
    p = select(-p, p, along.xz >= vec2(0.0));
    return p * 0.5 + 0.5;
}

fn heaven(p: vec2<i32>) -> Light {
    let side = i32(world.sky_side);
    // Over an edge of the square, the sky goes on at the other half of the same edge.
    var q = p;
    if q.x < 0 { q = vec2(-1 - q.x, side - 1 - q.y); }
    if q.x >= side { q = vec2(2 * side - 1 - q.x, side - 1 - q.y); }
    if q.y < 0 { q = vec2(side - 1 - q.x, -1 - q.y); }
    if q.y >= side { q = vec2(side - 1 - q.x, 2 * side - 1 - q.y); }
    return heavens[q.y * side + q.x].light;
}

fn sky_light(along: vec3<f32>) -> Light {
    let at = on_sky(along) * f32(world.sky_side) - 0.5;
    let low = floor(at);
    let share = at - low;
    let p = vec2<i32>(low);
    return mix(
        mix(heaven(p), heaven(p + vec2(1, 0)), share.x),
        mix(heaven(p + vec2(0, 1)), heaven(p + vec2(1, 1)), share.x),
        share.y,
    );
}

fn sky_chance(along: vec3<f32>) -> f32 {
    let side = world.sky_side;
    let p = min(vec2<u32>(on_sky(along) * f32(side)), vec2(side - 1u));
    return heavens[p.y * side + p.x].chance;
}

fn from_sky(dice: vec4<f32>) -> Beam {
    var beam: Beam;
    let side = world.sky_side;
    let count = side * side;
    var at = min(u32(dice.x * f32(count)), count - 1u);
    if dice.y >= heavens[at].keep {
        at = heavens[at].alias_to;
    }
    let place = (vec2(f32(at % side), f32(at / side)) + dice.zw) / f32(side);
    beam.along = sky_direction(place);
    beam.distance = FAR;
    beam.chance = heavens[at].chance;
    beam.light = select(Light(0.0), sky_light(beam.along) / beam.chance, beam.chance > 0.0);
    return beam;
}

// The same as `Sky::direction`.
fn sky_direction(place: vec2<f32>) -> vec3<f32> {
    let p = 2.0 * place - 1.0;
    let a = abs(p);
    let down = 1.0 - (a.x + a.y);
    let radius = 1.0 - abs(down);
    let turn = select(((a.y - a.x) / radius + 1.0) * PI / 4.0, 0.0, radius == 0.0);
    let up = select(-1.0, 1.0, down >= 0.0) * (1.0 - radius * radius);
    let flat = radius * sqrt(max(2.0 - radius * radius, 0.0));
    let s = select(vec2(-1.0), vec2(1.0), p >= vec2(0.0));
    return vec3(s.x * flat * cos(turn), up, s.y * flat * sin(turn));
}

// What comes through from a lamp to a place: nothing behind solid things and glass that bends light, and a
// part behind clear sheets and through haze. For a place on a surface, `flat` is its normal, and otherwise
// the direction of the lamp.
fn lets_through(at: vec3<f32>, flat: vec3<f32>, beam: Beam) -> Light {
    let start = off(at, flat * select(-1.0, 1.0, dot(beam.along, flat) > 0.0));
    var along = beam.along;
    var most = FAR;
    if beam.distance < FAR {
        // From a little off the surface, it is less far. Rays of the same length would end inside of
        // a lamp that is close.
        let to = at + beam.along * beam.distance - start;
        most = length(to);
        along = to / most;
        most *= 0.9999;
    }
    if anything_met_of(SOLID | CLEAR, start, along, 0.0, most) {
        return Light(0.0);
    }
    var left = haze_lets(start, along, most);
    if world.sheets == 0u {
        return left;
    }
    var from_here = 0.0;
    for (var i = 0u; i < 16u; i++) {
        let met = first_met_of(SHEET, start, along, from_here, most);
        if met.distance < 0.0 {
            return left;
        }
        let spot = look_at(met, along, 0.0);
        if spot.solid > 0.0 {
            let matter = matters[spot.matter];
            // Frosted glass sends light somewhere else.
            if spot.clear * (1.0 - spot.metal) < 1.0 || matter.thin == 0u || spot.rough >= MIRROR {
                return Light(0.0);
            }
            left *= sheet_lets(spot, along);
        }
        from_here = met.distance * 1.000001 + 1e-6;
    }
    return Light(0.0);
}
