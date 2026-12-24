// Matter in 2D: every grain spreads a little cloud, and where the clouds are thick enough there is
// matter. This way it has smooth outlines, whatever its grains do.

// How far the cloud of a grain reaches, in radii of the grain.
const CLOUD = 3.2;

// What a pixel gets from the grain that is nearest to it reaches this far.
const NEAREST = 2.2;

// The thickness on the outline. Grains at rest have about 2.7, and half of that where they end.
// Each grain adds 1 up to its own radius on top of that, so that lone ones can be seen as well.
const OUTLINE = 1.05;

struct Grain {
    @builtin(position) clip: vec4<f32>,
    @location(0) at: vec2<f32>,
    @location(1) @interpolate(flat) tint: vec4<f32>,
}

fn grain(vertex: u32, which: u32, reach: f32) -> Grain {
    let side = vec2(f32(vertex & 1u), f32(vertex >> 1u)) * 2.0 - 1.0;
    let at = place(which) + vec3(side * reach * scene.radius, 0.0);
    var out: Grain;
    out.clip = scene.projection * scene.view * vec4(at, 1.0);
    out.at = side;
    out.tint = tint_of(which);
    return out;
}

@vertex
fn cloud(@builtin(vertex_index) vertex: u32, @builtin(instance_index) which: u32) -> Grain {
    return grain(vertex, which, CLOUD);
}

@vertex
fn nearest(@builtin(vertex_index) vertex: u32, @builtin(instance_index) which: u32) -> Grain {
    return grain(vertex, which, NEAREST);
}

@fragment
fn fill_cloud(in: Grain) -> @location(0) vec4<f32> {
    let thin = max(1.0 - dot(in.at, in.at), 0.0);
    let inside = 1.0 - smoothstep(0.8, 1.1, length(in.at) * CLOUD);
    return vec4(in.tint.rgb * in.tint.rgb, 1.0) * (thin * thin + inside);
}

struct Nearest {
    @location(0) tint: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

@fragment
fn fill_nearest(in: Grain) -> Nearest {
    let away = length(in.at);
    if away >= 1.0 {
        discard;
    }
    return Nearest(in.tint, 1.0 - away);
}

// How thick the matter on both sides of a pixel is. Matter that is sheared has cracks between its
// grains that are narrower than a grain, and they aren't real.
fn around(pixel: vec2<i32>, radius: f32) -> f32 {
    const WAYS = array(vec2(1.0, 0.0), vec2(0.7, 0.7), vec2(0.0, 1.0), vec2(-0.7, 0.7));
    var most = 0.0;
    for (var i = 0; i < 4; i++) {
        var sides = vec2(0.0);
        for (var far = 1.0; far < 2.5; far += 1.0) {
            let way = vec2<i32>(round(WAYS[i] * max(radius * far, far)));
            let ahead = textureLoad(first, pixel + way, 0).a;
            let behind = textureLoad(first, pixel - way, 0).a;
            sides = max(sides, vec2(ahead, behind));
        }
        most = max(most, min(sides.x, sides.y));
    }
    return most;
}

// `first` has the clouds, `second` the nearest grain.
@fragment
fn compose(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(at.xy);
    let sum = textureLoad(first, pixel, 0);
    let thick = sum.a;
    let steep = max(length(vec2(dpdx(thick), dpdy(thick))), 1e-5);
    // How many pixels inside the outline this is.
    let inside = (thick - OUTLINE) / steep;
    var cover = clamp(inside + 0.5, 0.0, 1.0);
    let radius = scene.projection[1][1] * scene.size.y * 0.5 * scene.radius;
    if thick > 0.05 && cover < 1.0 {
        cover = max(cover, smoothstep(1.2, 1.7, around(pixel, radius) / OUTLINE));
    }
    if cover <= 0.0 {
        discard;
    }
    let tint = textureLoad(second, pixel, 0);
    let look = scene.looks[material_of(tint)];
    // Clouds mix the colours of neighbours, and the nearest grain keeps its own.
    let own = tint.rgb * tint.rgb;
    let colour = mix(own, sum.rgb / thick, min(look.soft, 1.0));
    // One can look into clear things, so their outline shows.
    let width = radius * 1.6;
    let edge = 1.0 - smoothstep(width * 0.6, width, inside);
    let is_clear = f32(look.clear > 0.0);
    let filled = colour * mix(1.0, mix(0.5, 1.15, edge), is_clear);
    return vec4(filled, cover * mix(1.0, mix(0.85, 1.0, edge), is_clear));
}

struct Flat {
    @builtin(position) clip: vec4<f32>,
    @location(0) on_disc: vec2<f32>,
    @location(1) part: f32,
    @location(2) @interpolate(flat) colour: vec3<f32>,
    // Whether to draw a stripe.
    @location(3) @interpolate(flat) stripe: f32,
}

@vertex
fn solid(corner: Corner) -> Flat {
    var half = corner.half;
    var radius = corner.radius;
    if corner.part > 0.0 {
        // On the inner side of the border.
        radius -= corner.border;
        if corner.radius > 0.0 {
            half = max(half + min(radius, 0.0), vec3(0.0));
            radius = max(radius, 0.0);
        }
    }
    let own = corner.core * half + corner.round * radius;
    var out: Flat;
    let at = corner.position + turn(corner.rotation, own);
    out.clip = scene.projection * scene.view * vec4(at, 1.0);
    out.on_disc = corner.round.xy;
    out.part = corner.part;
    out.colour = corner.colour;
    out.stripe = select(0.0, 1.0, corner.radius > 0.0 && all(corner.half == vec3(0.0)));
    return out;
}

@fragment
fn fill_solid(in: Flat) -> @location(0) vec4<f32> {
    // The stripe goes from the middle to the edge.
    let across = abs(in.on_disc.y) - 0.09;
    let sharp = clamp(0.5 - across / fwidth(across), 0.0, 1.0);
    let stripe = in.stripe * select(0.0, sharp, in.on_disc.x > 0.0);
    let border = step(in.part, 1.0);
    return vec4(in.colour * mix(0.32, 1.0, max(border, stripe)), 1.0);
}

@fragment
fn fill_glass(in: Flat) -> @location(0) vec4<f32> {
    return vec4(in.colour, mix(0.12, 0.85, step(in.part, 1.0)));
}
