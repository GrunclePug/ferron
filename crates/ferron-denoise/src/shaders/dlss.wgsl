// What DLSS wants besides what comes in, and the way back. The matrices lie in columns.

struct Settings {
    // From the colours of the light to ACEScg at the right exposure, and back.
    there: mat3x3<f32>,
    back: mat3x3<f32>,
    // From the colours of surfaces to ACEScg.
    surfaces: mat3x3<f32>,
}

@group(0) @binding(0) var<uniform> settings: Settings;
@group(0) @binding(1) var light_in: texture_2d<f32>;
@group(0) @binding(2) var diffuse_in: texture_2d<f32>;
@group(0) @binding(3) var specular_in: texture_2d<f32>;
@group(0) @binding(4) var motion_in: texture_2d<f32>;
@group(0) @binding(5) var light_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var diffuse_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var specular_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var depth_out: texture_storage_2d<r32float, write>;

// Depth of the sky.
const FAR: f32 = 65504.0;

@compute @workgroup_size(8, 8)
fn prepare(@builtin(global_invocation_id) id: vec3<u32>) {
    let pixel = id.xy;
    if any(pixel >= textureDimensions(light_in)) {
        return;
    }
    let light = settings.there * sound(textureLoad(light_in, pixel, 0).rgb);
    let depth = min(textureLoad(motion_in, pixel, 0).z, FAR);
    // NVIDIA's guide asks for grey where there is only sky.
    let diffuse = select(textureLoad(diffuse_in, pixel, 0).rgb, vec3(0.5), depth == FAR);
    let specular = textureLoad(specular_in, pixel, 0).rgb;
    textureStore(light_out, pixel, vec4(clean(light), 1.0));
    textureStore(diffuse_out, pixel, vec4(settings.surfaces * diffuse, 1.0));
    textureStore(specular_out, pixel, vec4(settings.surfaces * specular, 1.0));
    textureStore(depth_out, pixel, vec4(depth));
}

@compute @workgroup_size(8, 8)
fn finish(@builtin(global_invocation_id) id: vec3<u32>) {
    let pixel = id.xy;
    if any(pixel >= textureDimensions(light_in)) {
        return;
    }
    let light = settings.back * clean(textureLoad(light_in, pixel, 0).rgb);
    textureStore(light_out, pixel, vec4(clean(light), 1.0));
}
