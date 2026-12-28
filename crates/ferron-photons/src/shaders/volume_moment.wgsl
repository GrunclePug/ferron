// One moment of a film in slices, or when most light arrives, as parts of white.

struct Settings {
    // One over white.
    scale: vec3<f32>,
    slices: u32,
    size: vec2<u32>,
    // 0 for a flash, 1 for lamps that go on, 2 for when most light arrives.
    kind: u32,
    // The middle and the length of the flash, in slices.
    now: f32,
    pulse: f32,
    still: f32,
    // From the sums of the film, and from the whole numbers in the slices.
    passes: f32,
    part: f32,
}

@group(0) @binding(0) var<uniform> settings: Settings;
@group(0) @binding(1) var<storage, read> film: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> splats: array<u32>;
@group(0) @binding(3) var<storage, read> slices_x: array<u32>;
@group(0) @binding(4) var<storage, read> slices_y: array<u32>;
@group(0) @binding(5) var<storage, read> slices_z: array<u32>;
@group(0) @binding(6) var light: texture_storage_2d<rgba16float, write>;

// The splats have 16 bits behind the point.
fn splat(slot: u32) -> f32 {
    return f32(splats[slot + 1]) * 65536.0 + f32(splats[slot]) / 65536.0;
}

fn slice(place: u32) -> vec3<f32> {
    return vec3(f32(slices_x[place]), f32(slices_y[place]), f32(slices_z[place]));
}

fn flash(first: u32) -> vec3<f32> {
    // The same curve as in `volume_gate.wgsl`.
    let from_slice = u32(clamp(floor(settings.now - 2.0 * settings.pulse), 0.0, f32(settings.slices)));
    let to_slice = u32(clamp(ceil(settings.now + 2.0 * settings.pulse), 0.0, f32(settings.slices)));
    var sum = vec3(0.0);
    for (var i = from_slice; i < to_slice; i++) {
        let off = (f32(i) + 0.5 - settings.now) / settings.pulse;
        sum += exp(-2.7725887 * off * off) * slice(first + i);
    }
    return sum;
}

fn so_far(first: u32) -> vec3<f32> {
    var sum = vec3(0.0);
    let last = clamp(settings.now, 0.0, f32(settings.slices));
    for (var i = 0u; i < u32(ceil(last)); i++) {
        sum += min(last - f32(i), 1.0) * slice(first + i);
    }
    return sum;
}

// Linear Rec. 709 from red over yellow, green and blue to violet, all about as bright.
fn hue(part: f32) -> vec3<f32> {
    let turn = 5.0 * clamp(part, 0.0, 1.0);
    let colour = clamp(vec3(abs(turn - 3.0) - 1.0, 2.0 - abs(turn - 2.0), 2.0 - abs(turn - 4.0)), vec3(0.0), vec3(1.0));
    return colour / dot(colour, vec3(0.2126, 0.7152, 0.0722)) * 0.6;
}

fn arrival(first: u32, still: vec3<f32>) -> vec3<f32> {
    var most = 0u;
    var when = 0u;
    for (var i = 0u; i < settings.slices; i++) {
        let found = slices_y[first + i];
        if found > most {
            most = found;
            when = i;
        }
    }
    if most == 0u {
        return vec3(0.0);
    }
    let colour = hue(f32(when) / max(f32(settings.slices) - 1.0, 1.0)) * still.y;
    // To parts of white, which are the same for grey.
    let xyz = vec3(
        dot(colour, vec3(0.4124564, 0.3575761, 0.1804375)),
        dot(colour, vec3(0.2126729, 0.7151522, 0.0721750)),
        dot(colour, vec3(0.0193339, 0.1191920, 0.9503041)),
    );
    return xyz / vec3(0.95047, 1.0, 1.08883);
}

@compute @workgroup_size(8, 8)
fn moment(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= settings.size) {
        return;
    }
    let pixel = id.y * settings.size.x + id.x;
    let first = pixel * settings.slices;
    let found = film[pixel];
    let still = settings.passes * settings.scale
        * (found.xyz + vec3(splat(6 * pixel), splat(6 * pixel + 2), splat(6 * pixel + 4)));
    var seen = vec3(0.0);
    switch settings.kind {
        case 0u: {
            seen = settings.part * settings.scale * flash(first) + settings.still * still;
        }
        case 1u: {
            seen = settings.part * settings.scale * so_far(first) + settings.still * still;
        }
        default: {
            seen = arrival(first, still);
        }
    }
    // The largest that the texture holds.
    textureStore(light, id.xy, vec4(min(seen, vec3(65504.0)), found.w));
}
