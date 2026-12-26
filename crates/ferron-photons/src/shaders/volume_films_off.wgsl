// What `volume_films.wgsl` has, for scenes without films. Nothing calls it.

struct Wave {
    re: Light,
    im: Light,
}

fn film_mirror(thing: u32, place: vec3<f32>, cosine: f32, front: Light, behind: Wave) -> Change {
    return Change(Light(0.0), Light(0.0), Light(0.0), Light(0.0), Light(0.0));
}

fn film_at(thing: u32, place: vec3<f32>, cosine: f32, front: Light, behind: Wave, below: bool) -> Fresnel {
    let none = Change(Light(0.0), Light(0.0), Light(0.0), Light(0.0), Light(0.0));
    return Fresnel(none, none);
}
