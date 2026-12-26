// Counts the atoms in each level. Comes after `rich.wgsl`.

// How many atoms are in levels 1, 2 and 3: in the first, second and last number. The third is by how
// much more there are in level 2 than in level 1.
fn measure(id: vec3<u32>, i: u32) -> vec4<f32> {
    let mark = marks[i];
    var sum = vec4(0.0);
    for (var c = 0u; c < 3u; c++) {
        if E_PART[c] == NONE || (mark >> c & 1u) != 0u {
            continue;
        }
        let node = rich_node(id, i, mark, c);
        if !has_atoms(node) {
            continue;
        }
        let one = row_of(node.material, ATOMS_ROW + 2u).y + poles[atoms_at(LEVEL, c, i)];
        let two = poles[atoms_at(LEVEL + 1u, c, i)];
        let three = poles[atoms_at(LEVEL + 2u, c, i)];
        sum += node.share * vec4(one, two, 0.0, three) / f32(E_PARTS);
        sum.z = max(sum.z, two - one);
    }
    return sum;
}
