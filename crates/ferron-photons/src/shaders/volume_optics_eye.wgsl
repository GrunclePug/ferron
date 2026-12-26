// Paths from the eye that meet the polarised light of the lamps.

fn polar_of(index: u32, along: vec3<f32>) -> Polar {
    let mark = marks[settings.paths * settings.slots + index];
    return Polar(
        frame(along)[0],
        vec4(mark.place, bitcast<f32>(mark.about)),
        vec4(bitcast<f32>(mark.normal), bitcast<f32>(mark.back), mark.fixed, mark.turning),
        mark.light,
    );
}

// The factor for a path that meets a mark with this number. `back` is the direction that its light
// came from, and `light` what `lobe` gives.
fn polar_meet(v: Vertex, index: u32, back: vec3<f32>, light: Light) -> Light {
    if forgets(v) {
        return Light(1.0);
    }
    let turn = turned_polar(v, back, light);
    return turn.light * joined(polar_of(index, -back), -back, turn.polar);
}

// The same for a path that goes on to the mark along a line.
fn polar_join(v: Vertex, there: Vertex, index: u32, along: vec3<f32>, light: Light, light_there: Light) -> Light {
    let here = turned_polar(v, along, light);
    let before = polar;
    polar = polar_of(index, -there.back);
    let other = turned_polar(there, -along, light_there);
    polar = before;
    return here.light * other.light * joined(other.polar, -along, here.polar);
}
