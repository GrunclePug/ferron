// Distances to the solids close to a brick. Needs `field`, `solids` and `near`.

fn solid_distance(brick: u32, place: vec3<f32>) -> f32 {
    var nearest = 1e30;
    for (var word = 0u; word < (field.solids + 31u) / 32u; word++) {
        var rest = near[brick * NEAR_WORDS + word];
        for (var bit = 0u; bit < 32u && rest != 0u; bit++) {
            let i = 32u * word + firstTrailingBit(rest);
            rest &= rest - 1u;
            nearest = min(nearest, distance_to(solids[i], place));
        }
    }
    return nearest;
}
