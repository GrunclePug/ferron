// What an eye would see around one black hole: gas that glows, and where on the sky each ray ends.

// Red, green and blue of the gas, and how much of what is behind gets through.
@group(0) @binding(2) var<storage, read_write> glow_out: array<vec4<f32>>;
// The direction of the sky, and by how much its light was redder or bluer there: the frequency at
// the sky over that at the eye. Zero where there is no sky.
@group(0) @binding(3) var<storage, read_write> sky_out: array<vec4<f32>>;
// The same as `glow_out`, from more rays where one isn't enough.
@group(0) @binding(4) var<storage, read_write> fine_out: array<vec4<f32>>;
// How many pixels get more rays, and then which, and a dispatch for them.
@group(0) @binding(5) var<storage, read_write> list: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> wanted: array<atomic<u32>, 3>;

struct Seen {
    glow: vec4<f32>,
    sky: vec4<f32>,
};

/// Follow the ray through a point of the picture, in pixels from its upper left corner.
fn look(point: vec2<f32>) -> Seen {
    var ray = start((point - s.view.zw) * vec2<f32>(1.0, -1.0)).ray;
    var glow = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    var dark = is_dark(ray);
    let edge = s.hole.w;
    var count = 0u;
    for (; count < s.size.z && !dark; count++) {
        var step = s.steps.x / bend(ray);
        if GAS {
            if ray.v > edge {
                let part = stride_at(ray);
                step = min(step, s.steps.y * part / (abs(ray.v_rate) / ray.v + length(ray.n_rate)));
            } else if ray.v_rate > 0.0 {
                // Not past the edge of the gas.
                step = min(step, (1.01 * edge - ray.v) / ray.v_rate);
            }
        }
        if ray.v + step * ray.v_rate <= 0.0 {
            break;
        }
        let way = advance(ray, step);
        ray = way.end;
        dark = is_dark(ray);
        if GAS && !dark && way.middle.v > edge {
            let place = place_of(way.middle);
            let cloud = cloud_at(place);
            if cloud.take > 0.0 {
                let momentum = momentum_of(way.middle, inflow(way.middle));
                let frequency = -dot(momentum, cloud.velocity);
                let depth = cloud.take * frequency * step
                    * sigma_at(place.radius, place.direction.z);
                let passed = exp(-depth);
                // A black body stays one, only cooler or warmer.
                glow = vec4<f32>(
                    glow.rgb + glow.a * (1.0 - passed) * black_body(cloud.kelvin / frequency),
                    glow.a * passed,
                );
                if glow.a < s.steps.z {
                    dark = true;
                }
            }
        }
    }
    if dark || ray.v_rate >= 0.0 {
        // Where no light comes from there is nothing to let through.
        return Seen(vec4<f32>(glow.rgb, 0.0), vec4<f32>(0.0));
    }
    if ray.v > 0.0 {
        ray = advance(ray, last_step(ray)).end;
    }
    return Seen(glow, vec4<f32>(normalize(turned(ray.n, ray.around)), abs(ray.energy)));
}

@compute @workgroup_size(8, 8)
fn visible(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= s.size.xy) {
        return;
    }
    let seen = look(vec2<f32>(id.xy) + 0.5);
    let index = id.y * s.size.x + id.x;
    glow_out[index] = seen.glow;
    sky_out[index] = seen.sky;
}

/// About how bright light is on a screen.
fn on_screen(light: vec4<f32>) -> vec2<f32> {
    let bright = dot(light.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    return vec2<f32>(bright / (1.0 + bright), light.a);
}

fn beside(id: vec2<u32>, side: vec2<i32>) -> vec2<f32> {
    let at = vec2<u32>(clamp(vec2<i32>(id) + side, vec2<i32>(0), vec2<i32>(s.size.xy) - 1));
    return on_screen(glow_out[at.y * s.size.x + at.x]);
}

/// Pick the pixels that differ much from those around them. The images of the disk that went around
/// the hole once more are thinner than a pixel, and single rays hit or miss them.
@compute @workgroup_size(8, 8)
fn pick(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= s.size.xy) {
        return;
    }
    let index = id.y * s.size.x + id.x;
    let own = glow_out[index];
    fine_out[index] = own;
    let here = on_screen(own);
    // How far a pixel is from the middle between those on both sides of it.
    var apart = 0.0;
    let sides = array<vec2<i32>, 4>(
        vec2<i32>(1, 0), vec2<i32>(0, 1), vec2<i32>(1, 1), vec2<i32>(1, -1),
    );
    for (var side = 0; side < 4; side++) {
        let off = abs(2.0 * here - beside(id.xy, sides[side]) - beside(id.xy, -sides[side]));
        apart = max(apart, max(off.x, 0.2 * off.y));
    }
    if apart > 0.03 {
        let place = atomicAdd(&list[0], 1u);
        atomicStore(&list[place + 1u], index);
        atomicMax(&wanted[0], min(place + 1u, 1024u));
        atomicMax(&wanted[1], place / 1024u + 1u);
    }
}

var<workgroup> parts: array<vec4<f32>, 16>;

/// Look again at one pixel, with 16 rays side by side.
@compute @workgroup_size(16)
fn refine(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) part: u32,
) {
    let place = group.y * 1024u + group.x;
    let some = place < atomicLoad(&list[0]);
    var index = 0u;
    if some {
        index = atomicLoad(&list[place + 1u]);
        let inside = vec2<f32>(vec2<u32>(part % 4u, part / 4u)) * 0.25 + 0.125;
        let corner = vec2<u32>(index % s.size.x, index / s.size.x);
        parts[part] = look(vec2<f32>(corner) + inside).glow;
    }
    workgroupBarrier();
    if some && part == 0u {
        var sum = vec4<f32>(0.0);
        for (var each = 0; each < 16; each++) {
            sum += parts[each];
        }
        fine_out[index] = sum / 16.0;
    }
}

/// Red, green and blue of a black body, against the brightness of one with the temperature that
/// the exposure is for.
fn black_body(kelvin: f32) -> vec3<f32> {
    let at = (log(kelvin) - LOWEST_KELVIN) / RANGE_KELVIN;
    if at <= 0.0 {
        return vec3<f32>(0.0);
    }
    return s.steps.w * exp(row(FIRST_BLACK, ROWS_BLACK, at).rgb);
}
