// How clouds of small drops turn light, from the tables of `volume/optics/mie.rs`.

// Steps from straight on to a right angle, and as many from there to straight back.
const CLOUD_STEPS: u32 = 720u;
const CLOUD_ANGLES: u32 = 2u * (CLOUD_STEPS + 1u);
const CLOUD_ROWS: u32 = 4u * CLOUD_ANGLES + 2u * CLOUD_STEPS;

// Where a turn is in a table.
struct CloudTurn {
    // First row of the angle before it.
    row: u32,
    // Part of the way to the next one.
    part: f32,
    // Row of the step for choosing.
    step: u32,
}

// First row of the table for this kind of cloud.
fn cloud_rows(lean: f32) -> u32 {
    return u32(tables[OPTIC_ROWS + 3u].x) + u32(lean - CLOUDS_LEAN) * CLOUD_ROWS;
}

fn cloud_place(lean: f32, along: vec3<f32>, out: vec3<f32>) -> CloudTurn {
    // Near both ends, a distance says more about the angle than a cosine.
    let back = dot(along, out) < 0.0;
    let half = 0.5 * length(out - select(along, -along, back));
    let angle = 2.0 * asin(min(half, 1.0));
    let place = clamp((sqrt(1.0 + 198.0 / PI * angle) - 1.0) / 9.0, 0.0, 0.999999) * f32(CLOUD_STEPS);
    let near = min(u32(place), CLOUD_STEPS - 1u);
    let start = cloud_rows(lean);
    let half_rows = select(0u, 1u, back);
    return CloudTurn(
        start + 4u * (near + half_rows * (CLOUD_STEPS + 1u)),
        place - f32(near),
        start + 4u * CLOUD_ANGLES + near + half_rows * CLOUD_STEPS,
    );
}

// Drops send much of the light almost straight on. So a path from the eye that turns at random towards the
// Sun finds a place where the next drop makes it a thousand times brighter, and one in thousands does. To
// find such ways as often as they matter, this part of the turns goes around the direction of the Sun, with
// the curve that the next drop has around the direction of the path. A larger part makes thick clouds
// noisier, as every turn that follows the drops then counts for more.
const SUNWARD: f32 = 0.15;

// Whether the path comes from a lamp, whose turns only follow the drops.
var<private> lamp_side: bool;

fn cloud_side(from_lamp: bool) {
    lamp_side = from_lamp;
}

// What `phase` does, for the direction `out` of light that came along `along`.
fn cloud_lobe(lean: f32, along: vec3<f32>, out: vec3<f32>) -> Lobe {
    let place = cloud_place(lean, along, out);
    let density = tables[place.step].y;
    let light = mix(tables[place.row], tables[place.row + 4u], place.part);
    let sun = tables[OPTIC_ROWS + 2u];
    if sun.w == 0.0 {
        return Lobe(light, density, density);
    }
    // A path from the eye would go on along `out`, or back to where the light came from.
    let from_eye = select(out, -along, lamp_side);
    let guided = mix(density, tables[cloud_place(lean, sun.xyz, from_eye).step].y, SUNWARD);
    return Lobe(light, select(guided, density, lamp_side), select(density, guided, lamp_side));
}

// A new direction by the density of `cloud_lobe`.
fn cloud_choose(lean: f32, before: vec3<f32>, chance: vec2<f32>) -> vec3<f32> {
    var along = before;
    let sun = tables[OPTIC_ROWS + 2u];
    if sun.w != 0.0 && !lamp_side && random().x < SUNWARD {
        along = sun.xyz;
    }
    // Which half, and then the step whose sum holds the chance.
    var start = cloud_rows(lean) + 4u * CLOUD_ANGLES;
    let ahead = tables[start].z;
    let back = chance.x >= ahead;
    var left = chance.x / ahead;
    if back {
        left = (chance.x - ahead) / (1.0 - ahead);
        start += CLOUD_STEPS;
    }
    var low = 0u;
    var high = CLOUD_STEPS - 1u;
    for (var i = 0u; i < 11u && low < high; i++) {
        let middle = (low + high) / 2u;
        if tables[start + middle].x > left {
            high = middle;
        } else {
            low = middle + 1u;
        }
    }
    // Evenly over the solid angle of the step, which goes with the square of the sine of half the angle.
    let edges = 1.0 + 9.0 / f32(CLOUD_STEPS) * vec2(f32(low), f32(low + 1u));
    let halves = sin(0.25 * PI / 99.0 * (edges * edges - 1.0));
    let square = mix(halves.x * halves.x, halves.y * halves.y, chance.y);
    let sine = 2.0 * sqrt(square * (1.0 - square));
    let cosine = 1.0 - 2.0 * square;
    let turn = 2.0 * PI * random().x;
    return frame(along) * vec3(sine * cos(turn), sine * sin(turn), select(cosine, -cosine, back));
}

// What drops do to the polarisation. Balls don't mix the two directions of the field.
fn cloud_change(lean: f32, along: vec3<f32>, out: vec3<f32>) -> Change {
    let place = cloud_place(lean, along, out);
    var rows: array<Light, 4>;
    for (var i = 0u; i < 4u; i++) {
        rows[i] = mix(tables[place.row + i], tables[place.row + 4u + i], place.part);
    }
    let scale = 1.0 / max(rows[0], Light(1e-20));
    return Change(Light(1.0), rows[1] * scale, Light(1.0), rows[2] * scale, rows[3] * scale);
}
