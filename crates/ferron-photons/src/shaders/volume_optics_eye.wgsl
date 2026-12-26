// Paths from the eye that meet the polarised light of the lamps.

fn unpack_two(word: u32) -> vec2<f32> {
    return (vec2<f32>(vec2(word & 0xffffu, word >> 16u)) - 16384.0) / 16000.0;
}

fn unpack_four(words: vec2<u32>) -> Light {
    return Light(unpack_two(words.x), unpack_two(words.y));
}

fn polar_of(index: u32, along: vec3<f32>) -> Polar {
    let room = marks[settings.paths * settings.slots + index / 2u];
    let side = frame(along)[0];
    if (index & 1u) == 0u {
        let place = bitcast<vec3<u32>>(room.place);
        return Polar(
            side, unpack_four(place.xy), unpack_four(vec2(place.z, room.about)),
            unpack_four(vec2(room.normal, room.back)),
        );
    }
    let light = bitcast<vec4<u32>>(room.light);
    let first = bitcast<vec2<u32>>(vec2(room.fixed, room.turning));
    return Polar(side, unpack_four(first), unpack_four(light.xy), unpack_four(light.zw));
}

// The factor for a path that meets a mark with this number. `back` is the direction that its light
// came from, and `light` what `lobe` gives.
fn polar_meet(v: Vertex, index: u32, back: vec3<f32>, light: Light) -> Light {
    if forgets(v) {
        return Light(1.0);
    }
    let turn = turned_polar(v, back, light);
    return turn.light * joined(polar_of(index, -back), -back, turn.polar);
}

// The same for a path that goes on to the mark along a line.
fn polar_join(v: Vertex, there: Vertex, index: u32, along: vec3<f32>, light: Light, light_there: Light) -> Light {
    let here = turned_polar(v, along, light);
    let before = polar;
    polar = polar_of(index, -there.back);
    let other = turned_polar(there, -along, light_there);
    polar = before;
    return here.light * other.light * joined(other.polar, -along, here.polar);
}
