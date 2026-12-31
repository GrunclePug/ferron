// Put the light of each pixel together.

@group(2) @binding(13) var light_out: texture_storage_2d<rgba32float, write>;

@group(2) @binding(22) var<storage, read_write> founds: array<Found>;

var<workgroup> by_panes: array<vec2<f32>, 64>;

@compute @workgroup_size(8, 8)
fn shade(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) own: u32,
    @builtin(workgroup_id) group: vec3<u32>) {
    by_panes[own] = vec2(0.0);
    if id.x < live.width && id.y < live.height {
        let light = light_of_pixel(id.xy);
        let pane = panes[id.y * live.width + id.x];
        by_panes[own] = max(bright(light) - pane.glints, 0.0) * vec2(max(pane.way, 0.0), max(-pane.way, 0.0));
        finish(id.xy, light);
    }
    workgroupBarrier();
    if own == 0u {
        var sum = vec2(0.0);
        for (var i = 0u; i < 64u; i++) {
            sum += by_panes[i];
        }
        let tile = live.width * live.height + group.y * pane_tiles().x + group.x;
        let before = panes[tile];
        let now = mix(vec2(before.way, before.glints), sum, 0.125);
        panes[tile] = Pane(now.x, now.y, 0.0);
    }
}

fn light_of_pixel(at: vec2<u32>) -> Light {
    let pixel = pixels[at.y * live.width + at.x];
    var light = unpack_light(pixel.light);
    if pixel.thing == NONE {
        return light;
    }
    let from_ray = founds[at.y * live.width + at.x];
    let cell = select(from_ray.plain, from_ray.cell, is_sound(from_ray.cell));
    var found = unpack_light(from_ray.ray) + unpack_light(from_ray.share) * light_on(cell);
    if pixel.lesson != NONE {
        var dice = vec4(at, live.frame, (live.seed << 16u) + 3000u);
        learn_from(pixel.lesson, bright(found * unpack_light(pixel.worth)), from_ray.spot, roll(&dice));
    }
    if pixel.fine != NONE || pixel.wide != NONE {
        let along = unpack_direction(pixel.along);
        let spot = look_at(Met(0.0, pixel.thing, pixel.part, pixel.across), along, pixel.cone);
        let look = look_of(spot, -along);
        light += unpack_light(pixel.left) * bent_light_from(look, pixel.fine, pixel.wide);
    }
    if from_ray.mirrored_fine != NONE || from_ray.mirrored_wide != NONE {
        found += unpack_light(from_ray.mirrored) * bent_light_on(from_ray.mirrored_fine, from_ray.mirrored_wide);
    }
    light += found;
    return light;
}

fn finish(at: vec2<u32>, all: Light) {
    var light = all;
    if has_haze() {
        let number = at.y * live.width + at.x;
        let veil = veils[number];
        glows[number].turned = pack_light(light * unpack_light(glows[number].ahead));
        light += unpack_light(glows[number].known);
        if veil.far > 0.0 {
            smoky = veil.smoky;
            light += unpack_light(veil.left) * (light_in_air(veil.cell, veil.along)
                + bent_light_in_air(veil.fine, veil.wide, veil.along));
        }
        // `blur` writes it.
        glows[number].known = pack_light(light);
        return;
    }
    write_light(at, light);
}

fn write_light(at: vec2<u32>, light: Light) {
    // Each part is 1 for white light with a luminance of 1 cd/m².
    let seen = vec3(dot(light, SEEN_X) / 0.95047, dot(light, SEEN_Y), dot(light, SEEN_Z) / 1.08883);
    // And which part of it may be noise.
    let sure = panes[at.y * live.width + at.x].sure;
    textureStore(light_out, at, vec4(max(seen, vec3(0.0)), 1.0 - clamp(sure / max(bright(light), 1e-20), 0.0, 1.0)));
}

// Large drops turn half of the light by a degree or two. So part of the light of a surface comes from where the
// surfaces next to it are, and what is far away in fog isn't only pale, but also blurred.
@compute @workgroup_size(8, 8)
fn blur(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= live.width || id.y >= live.height {
        return;
    }
    let number = id.y * live.width + id.x;
    let glow = glows[number];
    let own = unpack_light(glow.ahead);
    var light = unpack_light(glow.known);
    if any(own > vec4(0.0)) {
        var dice = vec4(id.xy, live.frame, (live.seed << 16u) + 4000u);
        const PLACES = 2u;
        let size = vec2(f32(live.width), f32(live.height));
        // How often it was turned on average, and how far.
        let times = log(1.0 + dot(own, vec4(0.25)));
        let g = world.haze_lobes.x;
        let same = min((exp(-times * (1.0 - g)) - exp(-times)) / max(1.0 - exp(-times), 1e-6), g);
        // If that was close to the surface, it comes from close to its place in the picture.
        let sharp = 1.0 - (1.0 - same) / 3.0;
        // What haze takes away over what of that it only turns a little, in one metre.
        let long = world.haze / max(world.haze - world.haze_soft, vec4(1e-20));
        for (var i = 0u; i < PLACES; i++) {
            let first = roll(&dice);
            let t = (1.0 - sharp * sharp) / (1.0 - sharp + 2.0 * sharp * first.x);
            let cosine = clamp((1.0 + sharp * sharp - t * t) / (2.0 * sharp), 0.1, 1.0);
            let far = sqrt(1.0 - cosine * cosine) / (cosine * live.spread);
            let turn = 2.0 * PI * first.y;
            // Beyond the edge of the picture, take it as a mirror.
            var at = abs(vec2<f32>(id.xy) + 0.5 + far * vec2(cos(turn), sin(turn)));
            at = size - abs(size - at % (2.0 * size));
            let p = min(vec2<u32>(at), vec2(live.width, live.height) - 1u);
            let there = glows[p.y * live.width + p.x];
            // Its light, as if it were as far away as this one.
            let other = unpack_light(there.ahead);
            let nearer = exp(clamp(long * log((1.0 + other) / (1.0 + own)), vec4(-60.0), vec4(60.0)));
            let light_there = unpack_light(there.turned) * own * nearer / max(other, vec4(1e-6));
            // If it is closer, only the haze in front of both can do it. What the haze behind it turns comes from
            // surfaces that can't be seen: take those as bright as here.
            let share = min(other * (1.0 + own) / (max(own, vec4(1e-20)) * (1.0 + other)), vec4(1.0));
            light += mix(unpack_light(glow.turned), light_there, select(vec4(0.0), share, other > vec4(1e-6))) / f32(PLACES);
        }
    }
    write_light(id.xy, light);
}
