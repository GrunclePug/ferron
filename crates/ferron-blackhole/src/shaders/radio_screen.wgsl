// A radio picture on a screen: blurred as by a telescope, with colours for how bright it is and
// lines for how the light swings. `Uniforms` in radio_screen.rs has the same layout as `Screen`.

struct Screen {
    // Pixels of the picture and of the screen.
    size: vec4<u32>,
    // The brightness that is drawn as white, the spread of the blur in pixels of the picture, how
    // to draw polarisation (0 not at all, 1 as short lines, 2 as streaks), and how far the lines
    // are apart.
    show: vec4<f32>,
    // The polarised light that gets the longest line, the size of a grain of the streaks, and where
    // the upper left corner of the picture is on the screen.
    lines: vec4<f32>,
    // The power of the brightness that is drawn, and nothing else.
    faint: vec4<f32>,
};

@group(0) @binding(0) var<uniform> screen: Screen;
@group(0) @binding(1) var<storage, read> from_light: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> to_light: array<vec4<f32>>;

/// Blur along one axis. There is no light outside of the picture.
fn blur(id: vec2<u32>, along: vec2<i32>) {
    if any(id >= screen.size.xy) {
        return;
    }
    let sigma = max(screen.show.y, 0.01);
    let reach = i32(ceil(3.5 * sigma));
    var sum = vec4<f32>(0.0);
    var weights = 0.0;
    for (var step = -reach; step < reach + 1; step++) {
        let x = f32(step) / sigma;
        let weight = exp(-0.5 * x * x);
        weights += weight;
        let at = vec2<i32>(id) + along * step;
        if all(at >= vec2<i32>(0)) && all(at < vec2<i32>(screen.size.xy)) {
            sum += weight * from_light[u32(at.y) * screen.size.x + u32(at.x)];
        }
    }
    to_light[id.y * screen.size.x + id.x] = sum / weights;
}

@compute @workgroup_size(8, 8)
fn across(@builtin(global_invocation_id) id: vec3<u32>) {
    blur(id.xy, vec2<i32>(1, 0));
}

@compute @workgroup_size(8, 8)
fn down(@builtin(global_invocation_id) id: vec3<u32>) {
    blur(id.xy, vec2<i32>(0, 1));
}

@vertex
fn corner(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32((index & 1u) << 2u) - 1.0, f32((index & 2u) << 1u) - 1.0, 0.0, 1.0);
}

/// The light at a point of the picture, in its pixels.
fn light_at(point: vec2<f32>) -> vec4<f32> {
    let most = vec2<f32>(screen.size.xy) - 1.0;
    let at = clamp(point - 0.5, vec2<f32>(0.0), most);
    let low = vec2<u32>(at);
    let high = min(low + 1u, screen.size.xy - 1u);
    let part = at - vec2<f32>(low);
    let above = mix(from_light[low.y * screen.size.x + low.x],
        from_light[low.y * screen.size.x + high.x], part.x);
    let below = mix(from_light[high.y * screen.size.x + low.x],
        from_light[high.y * screen.size.x + high.x], part.x);
    return mix(above, below, part.y);
}

/// The direction in which light swings, on the screen: x to the right and y down.
fn swing(light: vec4<f32>) -> vec2<f32> {
    let angle = 0.5 * atan2(light.z, light.y);
    return vec2<f32>(-sin(angle), -cos(angle));
}

fn grain(at: vec2<f32>) -> f32 {
    let low = vec2<i32>(floor(at));
    let part = smoothstep(vec2<f32>(0.0), vec2<f32>(1.0), at - floor(at));
    var sum = 0.0;
    for (var side = 0; side < 4; side++) {
        let up = vec2<i32>(side & 1, side >> 1u);
        let cell = bitcast<vec2<u32>>(low + up);
        var x = cell.x * 0x8da6b343u ^ cell.y * 0xd8163841u;
        x = (x ^ (x >> 15u)) * 0x2c1b3c6du;
        x = (x ^ (x >> 12u)) * 0x297a2d39u;
        x = x ^ (x >> 15u);
        let share = select(1.0 - part, part, up == vec2<i32>(1));
        sum += share.x * share.y * (f32(x >> 8u) / 16777216.0);
    }
    return 2.0 * sum - 1.0;
}

/// Noise smeared along the direction of polarisation (Cabral and Leedom 1993), from -1 to 1.
fn streaks(point: vec2<f32>) -> f32 {
    const STEPS: i32 = 14;
    var sum = grain(point / screen.lines.y);
    for (var side = 0; side < 2; side++) {
        var at = point;
        var way = swing(light_at(at)) * select(1.0, -1.0, side == 1);
        for (var step = 0; step < STEPS; step++) {
            at += way * screen.lines.y;
            let there = swing(light_at(at));
            way = select(-there, there, dot(there, way) > 0.0);
            sum += grain(at / screen.lines.y);
        }
    }
    return clamp(sum / 9.0, -1.0, 1.0);
}

@fragment
fn paint(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let scale = vec2<f32>(screen.size.xy) / vec2<f32>(screen.size.zw);
    let point = (position.xy - screen.lines.zw) * scale;
    let light = light_at(point);
    var bright = pow(max(light.x / screen.show.x, 0.0), screen.faint.x);
    let kind = u32(screen.show.z);
    if kind == 2u {
        let share = length(light.yz) / max(light.x, 1e-30);
        bright *= 1.0 + 0.55 * streaks(point) * smoothstep(0.0, 0.08, share);
    }
    // Black, red, orange, yellow, white.
    var colour = clamp(vec3<f32>(2.0 * bright, 2.0 * bright - 0.5, 2.0 * bright - 1.0),
        vec3<f32>(0.0), vec3<f32>(1.0));
    if kind == 1u {
        let apart = screen.show.w;
        let cell = floor(point / apart);
        var cover = 0.0;
        for (var y = -1; y <= 1; y++) {
            for (var x = -1; x <= 1; x++) {
                let middle = (cell + vec2<f32>(vec2<i32>(x, y)) + 0.5) * apart;
                let there = light_at(middle);
                let much = length(there.yz) / screen.lines.x;
                if there.x < 0.08 * screen.show.x || much < 0.05 {
                    continue;
                }
                let way = swing(there);
                let half = 0.5 * apart * min(much, 1.6);
                let to = point - middle;
                let off = length(to - way * clamp(dot(to, way), -half, half)) / scale.y;
                let wide = 0.055 * apart / scale.y;
                cover = max(cover, 1.0 - smoothstep(wide - 0.6, wide + 0.6, off));
            }
        }
        colour = mix(colour, vec3<f32>(0.35, 0.95, 1.0), 0.92 * cover);
    }
    // The screen wants linear light.
    return vec4<f32>(pow(colour, vec3<f32>(2.2)), 1.0);
}
