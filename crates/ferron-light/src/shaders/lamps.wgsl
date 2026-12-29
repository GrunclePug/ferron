// Where light comes from: triangles that shine, the Sun and the sky, which is in `sky.wgsl`.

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

@group(1) @binding(5) var<storage, read> lamps: array<Lamp>;
@group(1) @binding(25) var<storage, read> shiners: array<Shiner>;

// Light for a surface from one place of a lamp.
struct Beam {
    along: vec3<f32>,       // towards the lamp
    distance: f32,
    light: Light,           // for a surface that faces it, over the chance to choose it
    chance: f32,            // over directions
    foggy: bool,            // `light` is what fog has left of it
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
    if matter.glows != NONE {
        let i = corners_of(things[lamp.thing], lamp.part);
        let place = (1.0 - across.x - across.y) * corners[i.x].place + across.x * corners[i.y].place
            + across.y * corners[i.z].place;
        glow = glow * colour_at(matter.glows, place, -8.0);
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

fn from_sun(at: vec3<f32>, dice: vec2<f32>) -> Beam {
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
    beam.light = world.sun * sun_face(beam.along) * sun_passes(at);
    beam.chance = 1.0 / sun_share();
    return beam;
}

// The same from its disc or its aureole.
fn from_bright_sun(at: vec3<f32>, dice: vec2<f32>) -> Beam {
    if world.sun_radius <= 0.0 || heavens.reach <= 0.0 {
        return from_sun(at, dice);
    }
    var beam: Beam;
    beam.distance = FAR;
    if dice.x < heavens.glare {
        let place = dice.x / heavens.glare * 16.0;
        let ring = min(u32(place), 15u);
        let far = mix(ring_from(ring), ring_from(ring + 1u), fract(place));
        let out = sqrt(far * (2.0 - far));
        let turn = 2.0 * PI * dice.y;
        beam.along = frame(world.sun_towards) * vec3(out * cos(turn), out * sin(turn), 1.0 - far);
    } else {
        beam.along = from_sun(at, vec2((dice.x - heavens.glare) / (1.0 - heavens.glare), dice.y)).along;
    }
    let sun = bright_sun(beam.along);
    if sun.chance > 0.0 {
        beam.light = sun.light / sun.chance * sun_passes(at);
        beam.chance = sun.chance;
    }
    return beam;
}

// Light from the sky, more often from where it is bright.
fn from_sky(at: vec3<f32>, dice: vec4<f32>) -> Beam {
    var beam: Beam;
    beam.along = any_sky(dice);
    beam.distance = FAR;
    beam.chance = sky_chance(beam.along);
    if beam.chance > 0.0 {
        beam.light = sky_exact(at, beam.along, 1.0) / beam.chance;
    }
    return beam;
}

// What of straight light comes through a sheet.
fn through_sheet(spot: Spot, along: vec3<f32>) -> Light {
    if spot.solid <= 0.0 {
        return Light(1.0);
    }
    let matter = matters[spot.matter];
    // Frosted glass sends light somewhere else.
    var lets = Light(0.0);
    if spot.clear * (1.0 - spot.metal) >= 1.0 && matter.thin == 1u && spot.rough < MIRROR {
        lets = sheet_lets(spot, along);
    }
    return mix(Light(1.0), lets, spot.solid);
}

// What comes through from a lamp to a place, `inside` something clear or air: nothing behind solid things and
// glass that bends light, and a part behind clear sheets and through haze. For a place on a surface, `flat` is
// its normal, and otherwise the direction of the lamp. `how` haze counts: SOFT if nothing else looks for the light
// that it turns by a degree or two.
fn lets_through(at: vec3<f32>, flat: vec3<f32>, skin: f32, inside: vec2<u32>, beam: Beam, how: u32) -> Light {
    let start = off(at, flat * select(-1.0, 1.0, dot(beam.along, flat) > 0.0), skin);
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
    var left = deep(inside.x, beam.distance);
    if inside.x == NONE {
        var depth = haze_depth(start, along, most);
        depth.x = select(depth.x, 0.0, beam.foggy);
        left = left_behind(depth, how);
    }
    if world.sheets == 0u {
        return left;
    }
    var from_here = 0.0;
    for (var i = 0u; i < 16u; i++) {
        let met = first_met_of(SHEET, start, along, from_here, most);
        if met.distance < 0.0 {
            return left;
        }
        left *= through_sheet(look_at(met, along, 0.0), along);
        if all(left <= vec4(0.0)) {
            return left;
        }
        from_here = met.distance * 1.000001 + 1e-6;
    }
    return Light(0.0);
}
