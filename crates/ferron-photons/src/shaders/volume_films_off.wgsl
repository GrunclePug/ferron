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

fn film_change(row: u32, cosine: f32, scale: f32, front: Light, behind: Wave, below: bool) -> Fresnel {
    return fresnel_both(cosine, Light(1.0));
}

fn film_scale(thing: u32, row: u32, place: vec3<f32>) -> f32 {
    return 1.0;
}
