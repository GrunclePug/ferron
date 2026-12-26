// All light, sorted into slices of time for each pixel.

// X, Y and Z as whole numbers, all slices of a pixel side by side. Adding whole numbers gives the
// same sum in any order.
@group(0) @binding(15) var<storage, read_write> slices_x: array<atomic<u32>>;
@group(0) @binding(16) var<storage, read_write> slices_y: array<atomic<u32>>;
@group(0) @binding(17) var<storage, read_write> slices_z: array<atomic<u32>>;

const FULL: u32 = 0xffffffffu;

// Light for one slice waits here, because the next one often belongs to the same.
var<private> held: vec3<f32>;
var<private> held_for: u32 = NOTHING;
var<private> times_held: u32;
// Which of two slices light goes into, or less than 0 at the start of a path.
var<private> turn_to_slice: f32 = -1.0;

fn is_too_late() -> bool {
    return false;
}

fn keep_at(pixel: u32, light: Light, factor: Light, when: Light) -> Light {
    let value = light * factor;
    // Light between the middles of two slices goes into either of them, more often into the closer
    // one. Without this, a flash would have steps. The golden ratio spreads the choices evenly.
    if turn_to_slice < 0.0 {
        turn_to_slice = fraction(random_at(random_key, vec2(settings.pass_number, 0xc0000000u))).x;
    }
    turn_to_slice = fract(turn_to_slice + 0.618034);
    let at = (when - clock.start) / clock.step;
    let slice = select(floor(at), max(floor(at - 0.5 + turn_to_slice), Light(0.0)), at >= Light(0.0));
    if all(slice == Light(slice.x)) {
        hold(pixel, slice.x, vec3(dot(value, settings.to_x), dot(value, settings.to_y), dot(value, settings.to_z)));
    } else {
        for (var i = 0u; i < 4u; i++) {
            hold(pixel, slice[i], value[i] * vec3(settings.to_x[i], settings.to_y[i], settings.to_z[i]));
        }
    }
    return light;
}

fn hold(pixel: u32, slice: f32, seen: vec3<f32>) {
    if !(slice >= 0.0 && slice < f32(clock.slices) && seen.x + seen.y + seen.z > 0.0) {
        return;
    }
    let place = pixel * clock.slices + u32(slice);
    if place != held_for {
        stop_way();
        held_for = place;
        held = vec3(0.0);
    }
    held += seen;
}

fn stop_way() {
    if held_for == NOTHING {
        return;
    }
    times_held += 1u;
    // Round up or down by chance, so that small amounts aren't lost.
    let chance = fraction(random_at(random_key, vec2(settings.pass_number, 0x80000000u + times_held))).x;
    let amount = vec3<u32>(min(held * clock.unit + chance, vec3(4e9)));
    // A full slice stays full.
    if amount.x > 0u && atomicAdd(&slices_x[held_for], amount.x) > FULL - amount.x {
        atomicStore(&slices_x[held_for], FULL);
    }
    if amount.y > 0u && atomicAdd(&slices_y[held_for], amount.y) > FULL - amount.y {
        atomicStore(&slices_y[held_for], FULL);
    }
    if amount.z > 0u && atomicAdd(&slices_z[held_for], amount.z) > FULL - amount.z {
        atomicStore(&slices_z[held_for], FULL);
    }
    held_for = NOTHING;
}
