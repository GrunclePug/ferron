// Only light that arrives at one moment.

// A flash is over this many of its lengths before and after its middle.
const TAIL: f32 = 2.0;

fn keep_at(pixel: u32, light: Light, factor: Light, when: Light) -> Light {
    if clock.pulse <= 0.0 {
        // The lamps have been on since the start.
        return light * (clock.still + step(when, Light(clock.now)));
    }
    let off = (when - clock.now) / clock.pulse;
    // Half as strong half a length before and after the middle.
    let part = select(exp(-2.7725887 * off * off), Light(0.0), abs(off) > Light(TAIL));
    return light * (clock.still + part);
}

// Whether all that this path can still find arrives after that.
fn is_too_late() -> bool {
    let least = min(min(way.x, way.y), min(way.z, way.w));
    return clock.still <= 0.0 && least > clock.now + TAIL * clock.pulse;
}

fn stop_way() {}
