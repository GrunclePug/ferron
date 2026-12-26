// What the guides know about polarisers, films and grooves. Their colours come from the exact formulas at
// twelve wavelengths, for light without polarisation: `FILM_RGB` has the share of each in linear Rec. 709.

// Steps of the wavelength around each of the four that the rows of the optics have. Light with a wavelength
// that is longer by a factor sees a film as if it were thinner by it.
const FILM_STEPS = vec3(0.96, 1.0, 1.04);

// The first film that a ray goes through, and what it and the ones behind it reflect.
var<private> sheen: Found;
var<private> sheen_seen: bool;

fn start_sheen() {
    sheen_seen = false;
    sheen = Found(vec3(0.0), vec3(0.0), vec3(0.0), 0.0, FAR, vec3(0.0));
}

fn film_colour(thing: u32, place: vec3<f32>, cosine: f32, front: Light, behind: Wave, below: bool) -> vec3<f32> {
    let row = optic_of(thing);
    let scale = film_scale(thing, row, place);
    var colour = vec3(0.0);
    for (var i = 0u; i < 3u; i++) {
        let part = film_change(row, cosine, scale / FILM_STEPS[i], front, behind, below).reflected.whole;
        for (var j = 0u; j < 4u; j++) {
            colour += part[j] * FILM_RGB[3u * j + i];
        }
    }
    return clamp(colour, vec3(0.0), vec3(1.0));
}

fn add_sheen(hit: Hit, place: vec3<f32>, along: vec3<f32>, way: f32, back: vec3<f32>) {
    if !sheen_seen {
        sheen_seen = true;
        let normal = select(hit.normal, -hit.normal, dot(hit.normal, along) > 0.0);
        sheen = Found(vec3(0.0), sheen.specular, normal, 0.0, way, motion_of(hit.thing, place));
    }
    sheen.specular += back;
}

// Whether a ray goes straight on through something. What is left of the light and the solids change.
fn goes_through(
    hit: Hit, place: vec3<f32>, along: vec3<f32>, way: f32, solids: ptr<function, u32>, left: ptr<function, vec3<f32>>,
) -> bool {
    let thing = hit.thing;
    if scene.things[thing].matter != SHEER {
        return false;
    }
    let row = optic_of(thing);
    let front = medium_in(*solids).index;
    let cosine = max(abs(dot(hit.normal, along)), 1e-3);
    if FILMS && u32(tables[row].x) == SKIN {
        let back = film_colour(thing, place, cosine, front, Wave(front, Light(0.0)), false);
        add_sheen(hit, place, along, way, *left * back);
        *left *= 1.0 - back;
        if scene.things[thing].shape == BALL {
            *solids ^= 1u << thing;
        }
        return true;
    }
    let faces = fresnel(cosine, front / tables[row].y).x;
    var middle = 1.0;
    if u32(tables[row].x) == POLARISER {
        middle = 0.5 * (tables[row].z + tables[row].w);
    }
    *left *= middle * (1.0 - faces) * (1.0 - faces);
    return true;
}

// Part that a film on glass reflects, or a negative number if there is none.
fn coat_colour(hit: Hit, place: vec3<f32>, along: vec3<f32>, way: f32, solids: u32, left: vec3<f32>) -> vec3<f32> {
    let thing = hit.thing;
    if !FILMS || optic_of(thing) == 0u || u32(tables[optic_of(thing)].x) != 4u {
        return vec3(-1.0);
    }
    let cosine = max(abs(dot(hit.normal, along)), 1e-3);
    let behind = Wave(medium_in(solids ^ (1u << thing)).index, Light(0.0));
    let below = ((solids >> thing) & 1u) == 1u;
    let back = film_colour(thing, place, cosine, medium_in(solids).index, behind, below);
    add_sheen(hit, place, along, way, left * back);
    return back;
}

// The colours of a surface with a film or grooves.
fn dressed(found: Found, thing: u32, place: vec3<f32>, cosine: f32) -> Found {
    let row = optic_of(thing);
    if row == 0u || scene.things[thing].matter != METAL {
        return found;
    }
    var other = found;
    if FILMS && u32(tables[row].x) == 4u {
        let behind = Wave(scene.things[thing].colour, scene.things[thing].other);
        other.specular = film_colour(thing, place, max(cosine, 1e-3), Light(1.0), behind, false);
    } else {
        // Grooves send light to many sides, so what one sees isn't the picture of a mirror.
        other.specular = vec3(0.9);
        other.roughness = 0.3;
    }
    return other;
}

fn ends_ray(thing: u32) -> bool {
    return GRATINGS && is_grating(thing);
}

// What is found, with the films in front of it. If they give back more of the light, the films are what one
// sees.
fn with_sheen(found: Found) -> Found {
    if !sheen_seen {
        return found;
    }
    var all = found;
    all.specular += sheen.specular;
    let more = max(sheen.specular.x, max(sheen.specular.y, sheen.specular.z));
    let behind = found.diffuse + found.specular;
    if more > max(behind.x, max(behind.y, behind.z)) {
        all.normal = sheen.normal;
        all.roughness = sheen.roughness;
        all.way = sheen.way;
        all.moved = sheen.moved;
    }
    return all;
}
