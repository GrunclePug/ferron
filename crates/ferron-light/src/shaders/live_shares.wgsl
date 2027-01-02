// Hardly any photons and rays find their way through a small window into a dark corner, but each of those brings a cell
// hundreds of times what it usually gets. It showed that for seconds, as a glow in the colour of the window. The light is
// real, but others like it come to the places around as often. So it is shared among the cells there, in a reach that is as
// wide as it takes for none of them to get much more than it shows.

// How much brighter a cell may get at once, as a part of what it shows. What it remembers from fewer pictures counts as if it
// were from so many, or new cells would share all of their light.
const HEAVY = 0.1;
const LEAST_PICTURES = 48.0;
const SHARES = 24u;
const WIDEST = 40.0;        // compared with the extent of a cell

// Square metres on which these lumens have to fall, for what this cell shows and for how many pictures it remembers light of
// photons or that of rays.
fn reach_for(c: u32, lumens: f32, of_ray: bool) -> f32 {
    let shows = max(all_of(unpack_light(cells[c].light)), 0.5 * live.white);
    let pictures = max(select(notes[c].frames, notes[c].rays, of_ray), LEAST_PICTURES);
    return min(lumens / (HEAVY * pictures * shows), WIDEST * extent_of(notes[c].code));
}

fn is_heavy(c: u32, lumens: f32, of_ray: bool) -> bool {
    return notes[c].frames > 0.0 && reach_for(c, lumens, of_ray) > extent_of(notes[c].code);
}

// The cell that gets this share of light that came to a place in `c`. Each cell gives as much to another as it gets from
// that one if the same light falls on both (with the rule of Metropolis and others 1953). So nothing gets darker by it.
fn cell_for_share(c: u32, share: u32, lumens: f32, of_ray: bool, spot: Spot, kind: u32, turn: vec4<f32>) -> u32 {
    let reach = reach_for(c, lumens, of_ray);
    let far = sqrt(reach / PI * (f32(share) + turn.x) / f32(SHARES));
    let angle = 2.0 * PI * fract(turn.y + f32(share) * 0.3819660);
    let axes = frame(spot.flat);
    let way = far * (cos(angle) * axes[0] + sin(angle) * axes[1]);
    let other = seek_on(where_is(spot.thing, spot.at + way, spot.flat, kind, 0));
    if other == NONE || other == c || notes[other].frames <= 0.0 {
        return c;
    }
    let its_reach = reach_for(other, lumens, of_ray);
    let filled = notes[other].area / (notes[other].frames * extent_of(notes[other].code));
    if PI * far * far > its_reach || turn.z * its_reach > reach || turn.w > filled {
        return c;
    }
    let start = off(spot.at, spot.flat, spot.skin);
    return select(c, other, sees(start, start + way));
}
