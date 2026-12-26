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
        var found = pixel.ray + pixel.share * light_on(cell);
        if pixel.lesson != NONE {
            var dice = vec4(id.xy, live.frame, (live.seed << 16u) + 3000u);
            teach_guide(pixel.lesson / WAYS, pixel.lesson % WAYS, bright(found * pixel.worth), roll(&dice).x);
        }
        if pixel.fine != NONE || pixel.wide != NONE {
            let spot = look_at(Met(0.0, pixel.thing, pixel.part, pixel.across), pixel.along, pixel.cone);
            let look = look_of(spot, -pixel.along);
            light += pixel.left * bent_light_from(look, pixel.fine, pixel.wide);
        }
        if pixel.mirrored_fine != NONE || pixel.mirrored_wide != NONE {
            found += pixel.mirrored * bent_light_on(pixel.mirrored_fine, pixel.mirrored_wide);
        }
        if pixel.lesson != NONE {
            // A ray that is lucky beyond measure makes a spark, which nothing after this can tell from a lamp.
            // Next to the light that a bright place gets anyway, nobody sees it.
            let most = live.brightest * (live.white + dot(light, SEEN_Y));
            found *= min(most / max(dot(found, SEEN_Y), 1e-20), 1.0);
        }
        light += found;
    }
    // Each part is 1 for white light with a luminance of 1 cd/m².
    let seen = vec3(dot(light, SEEN_X) / 0.95047, dot(light, SEEN_Y), dot(light, SEEN_Z) / 1.08883);
    textureStore(light_out, id.xy, vec4(max(seen, vec3(0.0)), 1.0));
}
