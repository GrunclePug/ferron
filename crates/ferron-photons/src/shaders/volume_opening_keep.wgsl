// Keep the light of a pixel in this pass at its four wavelengths, for `volume_opening.wgsl`.
//
// It lies behind the film: the roots as halves of 16 bits, two pixels in the room of one. No half is so
// small that both together, as the bits of an `f32`, aren't a usual number that every driver leaves alone.

fn keep_light(pixel: u32, light: Light) {
    let roots = clamp(sqrt(light), Light(1e-4), Light(65504.0));
    let words = bitcast<vec2<f32>>(vec2(pack2x16float(roots.xy), pack2x16float(roots.zw)));
    let place = settings.width * settings.height + pixel / 2u;
    // Another path may write the other half at the same time.
    if (pixel & 1u) == 0u {
        film[place].x = words.x;
        film[place].y = words.y;
    } else {
        film[place].z = words.x;
        film[place].w = words.y;
    }
}
