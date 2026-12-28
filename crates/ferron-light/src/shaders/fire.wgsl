// Fire: smoke that is hot enough to shine. What takes light away gives as much off as a black body with its
// temperature, times the part that it takes (Kirchhoff 1860).

// How bright the cells of the smoke at half the size are: the sum of all, sums over groups of 256, and in each
// group the sums over its cells.
@group(1) @binding(28) var<storage, read> fire: array<f32>;

const BRIGHT = 3e5;         // cd/m² for each 1 in the cells

fn has_fire() -> bool {
    return HAS_FIRE && has_haze() && has_smoke() && fire[0] > 0.0;
}

// The light of smoke with these numbers, on a metre: cd/m² in each band.
fn shine_of_smoke(cell: vec4<f32>) -> Light {
    if cell.y <= 0.0 {
        return Light(0.0);
    }
    // A thousand over the temperature in kelvins, in rows of the table.
    let at = clamp((cell.y / max(cell.z, 1e-20) - 0.1) / 0.05, 0.0, 30.999);
    let low = u32(at);
    let colour = mix(world.fire[low], world.fire[low + 1u], at - f32(low));
    return cell.y * BRIGHT * smoke_as().out * (1.0 - smoke_as().keeps) * colour;
}

// The light that comes from the hot smoke on a part of a ray to its start. `left` is that of what comes from further
// away, and this takes off what haze takes on the part.
fn fire_along(start: vec3<f32>, along: vec3<f32>, far: f32, how: u32, left: ptr<function, Light>) -> Light {
    let fog = haze_as(how).out;
    let way = through_smoke(start, along, far);
    if way.to <= way.from_there {
        *left *= exp(-fog * layer_depth(start, along, far));
        return Light(0.0);
    }
    *left *= exp(-fog * layer_depth(start, along, way.from_there));
    var light = Light(0.0);
    let most = most_in_smoke(smoke_pace);
    var at = way.from_there;
    for (var i = 0u; i < most; i++) {
        if at >= way.to {
            break;
        }
        let long = min(way.step, way.to - at);
        let cell = textureSampleLevel(smoke, smooth_table, (way.at + (at + 0.5 * long) * way.along) / world.smoke_cells,
            smoke_pace - 1.0);
        let depth = smoke_as().out * cell.x * long + fog * layer_depth(start + at * along, along, long);
        // The mean of what is left on this step.
        let mean = select((1.0 - exp(-depth)) / max(depth, vec4(1e-6)), 1.0 - 0.5 * depth, depth < vec4(1e-3));
        light += *left * mean * long * shine_of_smoke(cell);
        *left *= exp(-depth);
        at += way.step;
    }
    *left *= exp(-fog * layer_depth(start + way.to * along, along, far - way.to));
    return light;
}

// The chance over directions that `any_fire` leads from a place into this one, wherever on the line the fire is
// (Simon and others 2017).
fn fire_chance(at: vec3<f32>, along: vec3<f32>) -> f32 {
    let way = through_smoke(at, along, FAR);
    let step = way.step * 2.0 / smoke_pace;
    var sum = 0.0;
    let most = most_in_smoke(2.0);
    var far = way.from_there;
    for (var i = 0u; i < most; i++) {
        if far >= way.to {
            break;
        }
        let next = min(far + step, way.to);
        let cell = textureSampleLevel(smoke, smooth_table, (way.at + 0.5 * (far + next) * way.along) / world.smoke_cells, 1.0);
        sum += cell.y * (next * next * next - far * far * far) / 3.0;
        far += step;
    }
    return sum / (fire[0] * world.smoke_volume);
}

// From a number between 0 and 1, one from -1 to 1 that is more often close to 0.
fn tent(x: f32) -> f32 {
    return select(1.0 - sqrt(2.0 - 2.0 * x), sqrt(2.0 * x) - 1.0, x < 0.5);
}

// A place in the fire, more often where it is bright.
fn any_fire(dice: vec4<f32>) -> vec3<f32> {
    let size = world.smoke_half;
    let count = size.x * size.y * size.z;
    let groups = (count + 255u) / 256u;
    var wanted = dice.x * fire[0];
    var low = 0u;
    var high = groups - 1u;
    for (var round = 0u; round < 32u; round++) {
        if low >= high {
            break;
        }
        let middle = (low + high) / 2u;
        if fire[1u + middle] <= wanted { low = middle + 1u; } else { high = middle; }
    }
    if low > 0u {
        wanted -= fire[low];
    }
    let first = 1u + groups + low * 256u;
    low = low * 256u;
    high = min(low + 255u, count - 1u);
    let before = low;
    for (var round = 0u; round < 32u; round++) {
        if low >= high {
            break;
        }
        let middle = (low + high) / 2u;
        if fire[first + middle - before] <= wanted { low = middle + 1u; } else { high = middle; }
    }
    // Between the cells, the light goes evenly from one to the next. At the walls of the box it stays the same.
    let cell = vec3(low % size.x, low / size.x % size.y, low / (size.x * size.y));
    let sides = vec3<f32>(size);
    var at = abs(vec3<f32>(cell) + 0.5 + vec3(tent(dice.y), tent(dice.z), tent(dice.w)));
    at = sides - abs(sides - at);
    return out_of_smoke(at / sides);
}

// The direction of some place in the fire, and one over the chance for that.
fn from_fire(at: vec3<f32>, dice: vec4<f32>) -> Beam {
    var beam: Beam;
    let to = any_fire(dice) - at;
    beam.distance = length(to);
    if beam.distance < 1e-6 {
        return beam;
    }
    beam.along = to / beam.distance;
    beam.chance = fire_chance(at, beam.along);
    if beam.chance > 0.0 {
        beam.light = Light(1.0 / beam.chance);
    }
    return beam;
}

// A place in the fire as if it were a small lamp. This is quicker than to look at the whole line, but it doesn't say
// how likely the direction is, and next to the fire it is far too bright now and then. Closer than a cell, it counts
// as if it were a cell away.
fn spot_in_fire(at: vec3<f32>, dice: vec4<f32>) -> Beam {
    var beam: Beam;
    let place = any_fire(dice);
    let to = place - at;
    let cell = textureSampleLevel(smoke, smooth_table, into_smoke(place) / world.smoke_cells, 1.0);
    beam.distance = length(to);
    if beam.distance < 1e-6 || cell.y <= 0.0 {
        return beam;
    }
    beam.along = to / beam.distance;
    beam.chance = 1.0;
    let d2 = max(beam.distance * beam.distance, pow(world.smoke_volume, 2.0 / 3.0));
    beam.light = shine_of_smoke(cell) * (fire[0] * world.smoke_volume / (cell.y * d2));
    return beam;
}

// The light of all fire in a direction from a place, `inside` something clear or air. See `lets_through`.
fn fire_seen(at: vec3<f32>, flat: vec3<f32>, skin: f32, inside: vec2<u32>, along: vec3<f32>, how: u32) -> Light {
    if inside.x != NONE {
        return Light(0.0);
    }
    let start = off(at, flat * select(-1.0, 1.0, dot(along, flat) > 0.0), skin);
    let way = through_smoke(start, along, FAR);
    if way.to <= way.from_there {
        return Light(0.0);
    }
    var most = way.to;
    let wall = first_met_of(SOLID | CLEAR, start, along, 0.0, most);
    if wall.distance >= 0.0 {
        most = wall.distance;
    }
    if most <= way.from_there {
        return Light(0.0);
    }
    var light = Light(0.0);
    var left = Light(1.0);
    var from_here = 0.0;
    for (var i = 0u; i < 16u; i++) {
        var met: Met;
        met.distance = -1.0;
        if world.sheets != 0u {
            met = first_met_of(SHEET, start, along, from_here, most);
        }
        let to = select(most, met.distance, met.distance >= 0.0);
        light += fire_along(start + from_here * along, along, to - from_here, how, &left);
        if met.distance < 0.0 {
            break;
        }
        left *= through_sheet(look_at(met, along, 0.0), along);
        if all(left <= vec4(0.0)) {
            break;
        }
        from_here = met.distance * 1.000001 + 1e-6;
    }
    return light;
}
