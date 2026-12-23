// Threefry-2x32 with 20 rounds (Salmon et al. 2011). `random_at` in ferron-core is the same.

fn random_at(key: vec2<u32>, counter: vec2<u32>) -> vec2<u32> {
    var turns = array(vec4(13u, 15u, 26u, 6u), vec4(17u, 29u, 16u, 24u));
    var keys = array(key.x, key.y, 0x1BD11BDAu ^ key.x ^ key.y);
    var x = counter + key;
    for (var group = 0u; group < 5u; group++) {
        let turn = turns[group % 2u];
        for (var i = 0u; i < 4u; i++) {
            x.x += x.y;
            x.y = ((x.y << turn[i]) | (x.y >> (32u - turn[i]))) ^ x.x;
        }
        let next = group + 1u;
        x += vec2(keys[next % 3u], keys[(next + 1u) % 3u] + next);
    }
    return x;
}

fn fraction(random: vec2<u32>) -> vec2<f32> {
    return vec2<f32>(random >> vec2(8u)) * 0x1p-24;
}
