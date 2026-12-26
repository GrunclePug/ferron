// What an eye would see around one black hole: gas that glows, and where on the sky each ray ends.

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
        return Seen(vec4<f32>(glow.rgb, select(0.0, 1e-9, glow.a < s.steps.z)), vec4<f32>(0.0));
    }
    if ray.v > 0.0 {
        ray = advance(ray, last_step(ray)).end;
    }
    return Seen(glow, vec4<f32>(normalize(turned(ray.n, ray.around)), abs(ray.energy)));
}
