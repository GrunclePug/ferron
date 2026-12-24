// Part that glass with colours on a grid absorbs over a way of `length`, as a depth.
fn stain(thing: u32, place: vec3<f32>, along: vec3<f32>, length: f32) -> Light {
    // Places that change from path to path, one in each of a few equal pieces of the way. So edges
    // between colours don't show as bands.
    let step = length / f32(STAINS);
    let shift = random().x;
    var depth = vec3(0.0);
    for (var i = 0u; i < STAINS; i++) {
        let colour = paint_at(thing, place + (f32(i) + shift) * step * along);
        depth -= log(max(colour, vec3(DARKEST)));
    }
    // The wavelengths of a pass together show the right colour only for what is left at the end.
    let left = painted(exp(-depth * step / -scene.things[thing].squares));
    return -log(max(left, Light(1e-6)));
}
