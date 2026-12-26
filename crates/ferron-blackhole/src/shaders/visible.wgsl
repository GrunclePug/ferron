// What an eye would see around one black hole: gas that glows, and where on the sky each ray ends.

// Red, green and blue of the gas, and how much of what is behind gets through.
@group(0) @binding(2) var<storage, read_write> glow_out: array<vec4<f32>>;
// The direction of the sky, and by how much its light was redder or bluer there: the frequency at
// the sky over that at the eye. Zero where there is no sky.
@group(0) @binding(3) var<storage, read_write> sky_out: array<vec4<f32>>;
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

/// About how much light is on a screen, and how much of what is behind it.
fn on_screen(light: vec4<f32>) -> vec2<f32> {
    let bright = dot(light.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    return vec2<f32>(bright / (1.0 + bright), light.a);
}

/// If a pixel is far from the middle between those on both sides of it: see refine.wgsl.
fn differs(own: vec4<f32>, one: vec4<f32>, other: vec4<f32>) -> bool {
    let off = abs(2.0 * on_screen(own) - on_screen(one) - on_screen(other));
    return max(off.x, 0.2 * off.y) > 0.03;
}

fn first(index: u32) -> vec4<f32> {
    return glow_out[index];
}

fn light_through(point: vec2<f32>) -> vec4<f32> {
    return look(point).glow;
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
