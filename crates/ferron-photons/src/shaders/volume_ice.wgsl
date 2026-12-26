// How crystals of ice turn light, from the tables of `volume/optics/ice.rs`.

// Cells of a table: angles around the vertical from the way of the light of the Sun, and heights from
// straight down to straight up.
const ICE_ACROSS: u32 = 720u;
const ICE_DOWN: u32 = 720u;

// Part of the light of the Sun that goes along a direction, for each steradian.
fn ice_light(lean: f32, way: vec3<f32>) -> Light {
    let sun = tables[OPTIC_ROWS + 2u].xyz;
    let flat = -sun.xz;
    let square = dot(flat, flat);
    let axis = select(vec2(0.0, -1.0), flat / sqrt(max(square, 1e-12)), square > 1e-10);
    let turned = atan2(abs(way.z * axis.x - way.x * axis.y), dot(way.xz, axis)) / PI;
    let height = atan2(way.y, length(way.xz)) / PI + 0.5;
    // Between the middles of four cells.
    let x = clamp(turned * f32(ICE_ACROSS) - 0.5, 0.0, f32(ICE_ACROSS) - 1.001);
    let y = clamp(height * f32(ICE_DOWN) - 0.5, 0.0, f32(ICE_DOWN) - 1.001);
    let table = u32(tables[OPTIC_ROWS + 3u].y) + u32(ICE_LEAN - lean) * ICE_ACROSS * ICE_DOWN;
    let row = table + u32(y) * ICE_ACROSS + u32(x);
    let low = mix(tables[row], tables[row + 1u], fract(x));
    let high = mix(tables[row + ICE_ACROSS], tables[row + ICE_ACROSS + 1u], fract(x));
    return mix(low, high, fract(y));
}

// The light of the Sun goes where the table says, also for a path that goes to the Sun backwards. Other
// light has no sharp features, so it follows a smooth curve, and directions are chosen by that.
fn ice_lobe(lean: f32, along: vec3<f32>, out: vec3<f32>) -> Lobe {
    // As `phase` for haze.
    let under = 1.0 + ICE_AHEAD * ICE_AHEAD - 2.0 * ICE_AHEAD * dot(along, out);
    let value = (1.0 - ICE_AHEAD * ICE_AHEAD) / (4.0 * PI * under * sqrt(under));
    var turned = Lobe(Light(value), value, value);
    let sun = tables[OPTIC_ROWS + 2u];
    let arriving = along + sun.xyz;
    let leaving = out - sun.xyz;
    if dot(arriving, arriving) < sun.w {
        turned.light = ice_light(lean, out);
    } else if dot(leaving, leaving) < sun.w {
        turned.light = ice_light(lean, -along);
    }
    return turned;
}
