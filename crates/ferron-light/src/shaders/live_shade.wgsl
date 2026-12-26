// Put the light of each pixel together.

@group(0) @binding(13) var light_out: texture_storage_2d<rgba32float, write>;

@compute @workgroup_size(8, 8)
fn shade(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= live.width || id.y >= live.height {
        return;
    }
    let pixel = pixels[id.y * live.width + id.x];
    var light = pixel.light;
    if pixel.thing != NONE {
        let cell = select(pixel.plain, pixel.cell, is_sound(pixel.cell));
        light += pixel.share * light_on(cell);
        if pixel.fine != NONE {
            let spot = look_at(Met(0.0, pixel.thing, pixel.part, pixel.across), pixel.along, pixel.cone);
            let look = look_of(spot, -pixel.along);
            light += pixel.left * dull(look, spot.rough) * light_on(pixel.fine);
        }
    }
    // Each part is 1 for white light with a luminance of 1 cd/m².
    let seen = vec3(dot(light, SEEN_X) / 0.95047, dot(light, SEEN_Y), dot(light, SEEN_Z) / 1.08883);
    textureStore(light_out, id.xy, vec4(max(seen, vec3(0.0)), 1.0));
}
