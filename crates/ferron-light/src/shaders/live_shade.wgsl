// Put the light of each pixel together.

@group(2) @binding(13) var light_out: texture_storage_2d<rgba32float, write>;

@group(2) @binding(11) var motion_out: texture_storage_2d<rgba32float, write>;
@group(2) @binding(30) var image_out: texture_storage_2d<rgba16float, write>;

@group(2) @binding(22) var<storage, read_write> founds: array<Found>;

var<workgroup> by_panes: array<vec2<f32>, 64>;
// How what panes mirror moved, times how bright it is, and that.
var<workgroup> images: array<vec3<f32>, 64>;
var<workgroup> image: vec2<f32>;
// The light of pixels with a pane that the pane mirrors, and all of it. Then, which part that is.
var<workgroup> by_images: array<vec2<f32>, 64>;
var<workgroup> image_part: f32;
const NOWHERE = 1e9;

@compute @workgroup_size(8, 8)
fn shade(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) own: u32,
    @builtin(workgroup_id) group: vec3<u32>) {
    by_panes[own] = vec2(0.0);
    images[own] = vec3(0.0);
    by_images[own] = vec2(0.0);
    let is_inside = id.x < live.width && id.y < live.height;
    var pane: Pane;
    var moved = vec2(0.0);
    if is_inside {
        let light = light_of_pixel(id.xy);
        pane = panes[id.y * live.width + id.x];
        moved = unpack2x16float(pane.moved);
        if pane.kind != NO_MIRROR {
            moved = image_moved(pane);
        }
        // What metal shows is all that one sees there.
        if pane.kind == A_METAL {
            textureStore(motion_out, id.xy, vec4(moved, pane.deep, pane.deeper));
        }
        by_panes[own] = max(bright(light) - pane.glints, 0.0) * vec2(max(pane.way, 0.0), max(-pane.way, 0.0));
        if pane.kind == A_PANE {
            images[own] = vec3(moved, 1.0) * (bright(light) + pane.sure);
        }
        if pane.way != 0.0 {
            var all = bright(light);
            if has_haze() {
                all += bright(unpack_light(glows[id.y * live.width + id.x].known));
            }
            let lamps = select(0.0, min(pane.sure, all), pane.kind == A_PANE);
            by_images[own] = vec2(select(lamps, all, pane.way < 0.0), all);
        }
        finish(id.xy, light);
    }
    workgroupBarrier();
    if own == 0u {
        var sum = vec2(0.0);
        var all = vec3(0.0);
        var both = vec2(0.0);
        for (var i = 0u; i < 64u; i++) {
            sum += by_panes[i];
            all += images[i];
            both += by_images[i];
        }
        image_part = both.x / max(both.y, 1e-20);
        let tile = live.width * live.height + group.y * pane_tiles().x + group.x;
        let before = panes[tile];
        let now = mix(vec2(before.way, before.glints), sum, 0.125);
        panes[tile].way = now.x;
        panes[tile].glints = now.y;
        image = select(vec2(NOWHERE), all.xy / all.z, all.z > 0.0);
    }
    workgroupBarrier();
    // Only some looks go back from a pane. The others take what those around them have found.
    if is_inside {
        if pane.kind != A_PANE && pane.way != 0.0 && image.x != NOWHERE {
            moved = image;
        }
        textureStore(image_out, id.xy, vec4(moved, select(0.0, image_part, pane.way != 0.0), 0.0));
    }
}

// How a thing that a mirror shows moved on the picture since the one before, in pixels from now to then. It moves another way
// than the mirror, and than what is behind a pane. A denoiser that only knew those smeared the letters of a neon sign in a
// window into a bar, and made dots of strips of chrome.
//
// The mirror showed it at another place on its surface then, where the way from the eye to the thing was the shortest. So that
// is what this looks for, with steps after Newton on the surface as it bends around here (as in Zimmer and others 2015).
fn image_moved(pane: Pane) -> vec2<f32> {
    // The triangle of the mirror, now and then.
    let owner = things[pane.mirror.x];
    let i = corners_of(owner, pane.mirror.y);
    let j = i - owner.first_corner + owner.old_corner;
    let share = unpack2x16unorm(pane.mirror.z);
    let corner = placed(owner, corners[i.x].at);
    let sides = mat2x3(placed(owner, corners[i.y].at) - corner, placed(owner, corners[i.z].at) - corner);
    let old_corner = placed_before(owner, corners[j.x].at);
    let old_sides = mat2x3(placed_before(owner, corners[j.y].at) - old_corner,
        placed_before(owner, corners[j.z].at) - old_corner);
    let normal = unpack_direction(pane.mirror.w);
    let towards = corner + sides * share - live.eye;
    let is_sky = pane.shown.x == NONE;
    var goal = live.eye + towards + select(bitcast<f32>(pane.shown.w), FAR, is_sky) * reflect(normalize(towards), normal);
    if !is_sky {
        var shown: Spot;
        shown.thing = pane.shown.x;
        shown.part = pane.shown.y;
        shown.across = unpack2x16unorm(pane.shown.z);
        goal += spot_before(shown) - spot_now(shown);
    }
    let at = old_corner + old_sides * share;
    let flat = normalize(cross(sides[0], sides[1]));
    let turns = (normalize(cross(old_sides[0], old_sides[1])) - flat) * select(-1.0, 1.0, dot(flat, normal) > 0.0);
    let up = normalize(normal + turns);
    let axes = frame(up);
    let plane = mat2x3(axes[0], axes[1]);
    // How the normal turns along the surface.
    let first = normalize(turned(owner, unpack_direction(corners[i.x].normal)));
    let bends = mat2x3(normalize(turned(owner, unpack_direction(corners[i.y].normal))) - first,
        normalize(turned(owner, unpack_direction(corners[i.z].normal))) - first);
    let on = transpose(plane) * sides;
    let much = determinant(on) * select(-1.0, 1.0, dot(first, normal) > 0.0);
    var bend = mat2x2<f32>();
    if abs(much) > 0.0 {
        bend = transpose(plane) * bends * (mat2x2(on[1].y, -on[0].y, -on[1].x, on[0].x) * (1.0 / much));
        bend = 0.5 * (bend + transpose(bend));
    }
    var place = at;
    var to = vec2(0.0);
    for (var round = 0u; round < 3u; round++) {
        let down = bend * to;
        place = at + plane * to - 0.5 * dot(to, down) * up;
        let here = plane - mat2x3(down.x * up, down.y * up);
        let from_eye = place - live.old_eye;
        let on_way = goal - place;
        let near = vec2(1.0 / length(from_eye), 1.0 / length(on_way));
        let u = from_eye * near.x;
        let v = on_way * near.y;
        let own = transpose(here) * u;
        let other = transpose(here) * v;
        let bent = -dot(u - v, up);
        let sum = near.x + near.y;
        let h = mat2x2(near.x * (vec2(1.0, 0.0) - own.x * own) + near.y * (vec2(1.0, 0.0) - other.x * other) + bent * bend[0],
            near.x * (vec2(0.0, 1.0) - own.y * own) + near.y * (vec2(0.0, 1.0) - other.y * other) + bent * bend[1]);
        let size = determinant(h);
        // In the focus of a hollow mirror, a thing is everywhere at once.
        if size < 1e-3 * sum * sum {
            place = at;
            break;
        }
        let wrong = own - other;
        to -= vec2(h[1].y * wrong.x - h[1].x * wrong.y, h[0].x * wrong.y - h[0].y * wrong.x) / size;
        place = at + plane * to - 0.5 * dot(to, bend * to) * up;
    }
    let moved = on_picture(place - live.old_eye, live.old_right, live.old_up, live.old_ahead).xy
        - on_picture(towards, live.right, live.up, live.ahead).xy;
    // A triangle without an area has no normal, and no comparison lets through what isn't a number.
    return select(vec2(0.0), moved, abs(moved) < vec2(1e4));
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
