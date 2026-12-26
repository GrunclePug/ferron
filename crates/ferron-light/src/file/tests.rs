//! Tests with small files that are written here.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use glam::{Affine3A, Quat, Vec2, Vec3, Vec4};
use serde_json::{Value, json};

use super::*;
use crate::{Film, Mesh, PictureId};

/// Writes files.
struct Maker {
    bytes: Vec<u8>,
    root: Value,
}

const FLOAT: u32 = 5126;

impl Maker {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            root: json!({
                "asset": {"version": "2.0"},
                "nodes": [], "meshes": [], "accessors": [], "bufferViews": [], "buffers": [],
                "materials": [], "textures": [], "images": [], "skins": [], "animations": [],
            }),
        }
    }

    fn add(&mut self, list: &str, value: Value) -> usize {
        let list = self.root[list].as_array_mut().expect("it is a list");
        list.push(value);
        list.len() - 1
    }

    fn view(&mut self, bytes: &[u8]) -> usize {
        while !self.bytes.len().is_multiple_of(4) {
            self.bytes.push(0);
        }
        let at = self.bytes.len();
        self.bytes.extend(bytes);
        self.add(
            "bufferViews",
            json!({"buffer": 0, "byteOffset": at, "byteLength": bytes.len()}),
        )
    }

    fn table(&mut self, kind: u32, shape: &str, count: usize, bytes: &[u8]) -> usize {
        let view = self.view(bytes);
        self.add(
            "accessors",
            json!({"bufferView": view, "componentType": kind, "type": shape, "count": count}),
        )
    }

    fn vectors(&mut self, vectors: &[Vec3]) -> usize {
        self.table(FLOAT, "VEC3", vectors.len(), bytemuck::cast_slice(vectors))
    }

    fn numbers(&mut self, numbers: &[f32]) -> usize {
        self.table(
            FLOAT,
            "SCALAR",
            numbers.len(),
            bytemuck::cast_slice(numbers),
        )
    }

    /// A shape with everything that it has.
    fn mesh(&mut self, mesh: &Mesh, material: Option<usize>) -> usize {
        let faces: &[u32] = bytemuck::cast_slice(&mesh.faces);
        let mut attributes = json!({"POSITION": self.vectors(&mesh.points)});
        if !mesh.normals.is_empty() {
            attributes["NORMAL"] = self.vectors(&mesh.normals).into();
        }
        if !mesh.places.is_empty() {
            let bytes = bytemuck::cast_slice(&mesh.places);
            attributes["TEXCOORD_0"] = self.table(FLOAT, "VEC2", mesh.places.len(), bytes).into();
        }
        if !mesh.tangents.is_empty() {
            let bytes = bytemuck::cast_slice(&mesh.tangents);
            attributes["TANGENT"] = self.table(FLOAT, "VEC4", mesh.tangents.len(), bytes).into();
        }
        let indices = self.table(5125, "SCALAR", faces.len(), bytemuck::cast_slice(faces));
        let mut primitive = json!({"attributes": attributes, "indices": indices});
        if let Some(material) = material {
            primitive["material"] = material.into();
        }
        self.add("meshes", json!({"primitives": [primitive]}))
    }

    fn picture(&mut self, size: u32, pixel: impl Fn(u32, u32) -> [u8; 4]) -> usize {
        let pixels: Vec<u8> = (0..size)
            .flat_map(|y| (0..size).map(move |x| (x, y)))
            .flat_map(|(x, y)| pixel(x, y))
            .collect();
        let mut png = Vec::new();
        let mut encoder = png::Encoder::new(&mut png, size, size);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(&pixels).unwrap();
        writer.finish().unwrap();
        let view = self.view(&png);
        let image = self.add(
            "images",
            json!({"bufferView": view, "mimeType": "image/png"}),
        );
        self.add("textures", json!({"source": image}))
    }

    /// The file as a `.glb`.
    fn glb(&self) -> Vec<u8> {
        let mut root = self.root.clone();
        root["buffers"] = json!([{"byteLength": self.bytes.len()}]);
        glb(root.to_string().as_bytes(), &self.bytes)
    }

    fn model(&self) -> Model {
        Model::from_bytes(&self.glb(), None, &Reading::default()).expect("the file is fine")
    }

    /// The first material that comes out.
    fn matter(material: Value, mesh: &Mesh) -> (Matter, Vec<String>) {
        let mut maker = Self::new();
        let material = maker.add("materials", material);
        let mesh = maker.mesh(mesh, Some(material));
        maker.add("nodes", json!({"mesh": mesh}));
        let model = maker.model();
        (model.matters[0], model.notes)
    }
}

fn glb(text: &[u8], binary: &[u8]) -> Vec<u8> {
    let mut file = b"glTF\x02\0\0\0\0\0\0\0".to_vec();
    for (kind, chunk, fill) in [(b"JSON", text, b' '), (b"BIN\0", binary, 0)] {
        let long = chunk.len().next_multiple_of(4);
        file.extend((long as u32).to_le_bytes());
        file.extend(kind);
        file.extend(chunk);
        file.resize(file.len() + long - chunk.len(), fill);
    }
    let length = file.len() as u32;
    file[8..12].copy_from_slice(&length.to_le_bytes());
    file
}

fn quad() -> Mesh {
    Mesh::wall(Vec2::ONE, 1.0)
}

/// A file with a bit of everything.
fn rich() -> Maker {
    let mut maker = Maker::new();
    let texture = maker.picture(4, |x, y| [x as u8 * 60, y as u8 * 60, 200, 255]);
    let bumps = maker.picture(4, |_, _| [150, 128, 240, 255]);
    maker.root["samplers"] = json!([{"wrapS": 33071, "wrapT": 33648}]);
    maker.root["textures"][0]["sampler"] = 0.into();
    let material = maker.add(
        "materials",
        json!({
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": texture, "extensions": {
                    "KHR_texture_transform": {"offset": [0.5, 0.0], "rotation": 0.4, "scale": [2.0, 1.5]}}},
                "metallicRoughnessTexture": {"index": texture},
            },
            "normalTexture": {"index": bumps, "scale": 0.5},
            "emissiveTexture": {"index": texture}, "emissiveFactor": [0.1, 0.2, 0.3],
            "alphaMode": "MASK", "alphaCutoff": 0.25, "doubleSided": true,
            "extensions": {
                "KHR_materials_emissive_strength": {"emissiveStrength": 3.0},
                "KHR_materials_transmission": {"transmissionFactor": 0.5, "transmissionTexture": {"index": texture}},
                "KHR_materials_volume": {"thicknessFactor": 0.1, "attenuationDistance": 0.5,
                    "attenuationColor": [0.5, 0.9, 0.7]},
                "KHR_materials_clearcoat": {"clearcoatFactor": 0.7, "clearcoatRoughnessFactor": 0.1},
                "KHR_materials_sheen": {"sheenColorFactor": [0.5, 0.2, 0.7], "sheenRoughnessFactor": 0.4,
                    "sheenColorTexture": {"index": texture}},
                "KHR_materials_anisotropy": {"anisotropyStrength": 0.6, "anisotropyRotation": 1.0,
                    "anisotropyTexture": {"index": bumps}},
                "KHR_materials_iridescence": {"iridescenceFactor": 1.0, "iridescenceIor": 1.4,
                    "iridescenceTexture": {"index": texture}, "iridescenceThicknessMinimum": 200.0, "iridescenceThicknessMaximum": 500.0,
                    "iridescenceThicknessTexture": {"index": texture}},
                "KHR_materials_specular": {"specularFactor": 0.7, "specularColorFactor": [1.0, 0.5, 0.2]},
            },
        }),
    );
    let mut wall = quad();
    wall.tangents = vec![Vec4::new(1.0, 0.0, 0.0, 1.0); 4];
    let mesh = maker.mesh(&wall, Some(material));
    let primitive = &mut maker.root["meshes"][mesh]["primitives"][0].clone();
    // A skin with two joints, and a target.
    let joints = maker.table(
        5121,
        "VEC4",
        4,
        &[0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0],
    );
    let weights = [[0.25_f32, 0.75, 0.0, 0.0]; 4];
    let weights = maker.table(FLOAT, "VEC4", 4, bytemuck::cast_slice(&weights));
    let target = maker.vectors(&[Vec3::Z; 4]);
    primitive["attributes"]["JOINTS_0"] = joints.into();
    primitive["attributes"]["WEIGHTS_0"] = weights.into();
    primitive["targets"] = json!([{"POSITION": target}]);
    maker.root["meshes"][mesh]["primitives"][0] = primitive.clone();
    maker.root["meshes"][mesh]["weights"] = json!([0.5]);
    let times = maker.numbers(&[0.0, 1.0, 2.5]);
    let turns = [
        Quat::IDENTITY,
        Quat::from_rotation_x(1.0),
        Quat::from_rotation_y(1.0),
    ];
    let turns = maker.table(
        FLOAT,
        "VEC4",
        3,
        bytemuck::cast_slice(&turns.map(|q| q.to_array())),
    );
    let much = maker.numbers(&[0.0, 1.0, 0.5]);
    maker.add(
        "animations",
        json!({"name": "wave", "samplers": [
            {"input": times, "output": turns}, {"input": times, "output": much, "interpolation": "STEP"}],
            "channels": [
            {"sampler": 0, "target": {"node": 1, "path": "rotation"}},
            {"sampler": 1, "target": {"node": 0, "path": "weights"}}]}),
    );
    maker.root["cameras"] =
        json!([{"type": "perspective", "perspective": {"yfov": 0.8, "znear": 0.1}}]);
    maker.root["extensions"] = json!({"KHR_lights_punctual": {"lights": [
        {"type": "point", "intensity": 40.0, "color": [1.0, 0.8, 0.6]},
        {"type": "spot", "intensity": 90.0, "spot": {"innerConeAngle": 0.2, "outerConeAngle": 0.6}},
        {"type": "directional", "intensity": 10000.0}]}});
    let copies = maker.vectors(&[Vec3::X, Vec3::Y, Vec3::Z]);
    for node in [
        json!({"name": "flag", "mesh": 0, "skin": 0, "children": [1, 3]}),
        json!({"name": "pole", "translation": [0.0, 1.0, 0.0], "children": [2]}),
        json!({"name": "tip", "matrix": [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0],
            "camera": 0, "extensions": {"KHR_lights_punctual": {"light": 0}}}),
        json!({"name": "row", "mesh": 0, "extensions": {"KHR_lights_punctual": {"light": 1},
            "EXT_mesh_gpu_instancing": {"attributes": {"TRANSLATION": copies}}}}),
        json!({"name": "sun", "extensions": {"KHR_lights_punctual": {"light": 2}}}),
    ] {
        maker.add("nodes", node);
    }
    maker.add("skins", json!({"joints": [1, 2]}));
    maker.root["scenes"] = json!([{"nodes": [0, 4]}]);
    maker.root["scene"] = 0.into();
    maker
}

#[test]
fn a_file_with_everything_opens() {
    let model = rich().model();
    let mut world = World::new();
    let placed = model.put(&mut world, Affine3A::IDENTITY).expect("it fits");
    for note in model.notes() {
        println!("{note}");
    }
    // The wall is split by its picture, once with a skin and three times without, and two lamps.
    let things = placed.things().count();
    assert_eq!(
        things,
        model.parts.len() - 2 + 3 * (model.parts.len() - 2) + 2
    );
    let rest = model.rest();
    assert_eq!(model.eyes(&rest, Affine3A::IDENTITY).len(), 1);
    let (_, eye) = model.eyes(&rest, Affine3A::IDENTITY)[0];
    assert!(eye.at.abs_diff_eq(Vec3::new(0.0, 2.0, 0.0), 1e-6));
    let (_, sun) = model.suns(&rest, Affine3A::IDENTITY)[0];
    assert!(sun.towards.abs_diff_eq(Vec3::Z, 1e-6));
    assert!((sun.light.luminance() - 10_000.0).abs() < 10.0);
    assert_eq!(model.motions()[0].name, "wave");
    assert!((model.motions()[0].seconds - 2.5).abs() < 1e-6);
}

/// Whatever is written instead of a number, and wherever the file ends, there is no panic.
#[test]
fn nothing_in_a_file_is_trusted() {
    let maker = rich();
    let whole = maker.glb();
    let mut root = maker.root.clone();
    root["buffers"] = json!([{"byteLength": maker.bytes.len()}]);
    let try_it = |bytes: &[u8]| {
        if let Ok(model) = Model::from_bytes(bytes, None, &Reading::default()) {
            let mut world = World::new();
            if let Ok(mut placed) = model.put(&mut world, Affine3A::IDENTITY) {
                for i in 0..model.motions().len() {
                    let pose = model.pose(i, 0.7);
                    let _ = placed.set(&mut world, &model, &pose);
                    placed.shapes(&model, &pose);
                }
            }
            return true;
        }
        false
    };
    assert!(try_it(&whole));
    for end in (0..whole.len()).step_by(7) {
        assert!(
            !try_it(&whole[..end]),
            "it opens without its end from {end}"
        );
    }

    // Every number in the text becomes another one.
    let text = root.to_string();
    let mut numbers = Vec::new();
    let mut start = None;
    let mut in_name = false;
    for (i, c) in text.char_indices() {
        in_name ^= c == '"';
        let part = !in_name && (c.is_ascii_digit() || ".-e".contains(c));
        match (part, start) {
            (true, None) if c.is_ascii_digit() || c == '-' => start = Some(i),
            (false, Some(from)) => {
                numbers.push(from..i);
                start = None;
            }
            _ => {}
        }
    }
    println!("{} numbers", numbers.len());
    assert!(numbers.len() > 150);
    let (mut opened, mut refused) = (0, 0);
    for range in numbers {
        for other in [
            "-1",
            "0",
            "1",
            "3",
            "5123",
            "4294967295",
            "18446744073709551615",
            "1e39",
            "0.5",
            "null",
        ] {
            let mut text = text.clone();
            text.replace_range(range.clone(), other);
            if try_it(&glb(text.as_bytes(), &maker.bytes)) {
                opened += 1;
            } else {
                refused += 1;
            }
        }
    }
    println!("{opened} opened, {refused} refused");
    assert!(opened > 500 && refused > 500);

    // Wrong bytes in the numbers and pictures.
    let mut seed = 1_u32;
    let mut random = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        seed >> 8
    };
    for _ in 0..1000 {
        let mut bytes = maker.bytes.clone();
        for _ in 0..1 + random() % 8 {
            let at = random() as usize % bytes.len();
            bytes[at] = random() as u8;
        }
        try_it(&glb(text.as_bytes(), &bytes));
    }
}

#[test]
fn errors_say_what_is_wrong() {
    type Break = fn(&mut Value);
    let cases: [(&str, Break); 17] = [
        ("version \"1.0\"", |r| r["asset"]["version"] = "1.0".into()),
        ("KHR_materials_magic", |r| {
            r["extensionsRequired"] = json!(["KHR_materials_magic"]);
        }),
        ("there is no node 77", |r| {
            r["nodes"][0]["children"][0] = 77.into()
        }),
        ("hangs on two others", |r| {
            r["nodes"][4]["children"] = json!([1])
        }),
        ("in a circle", |r| r["nodes"][2]["children"] = json!([0])),
        ("there is no mesh 9", |r| r["nodes"][0]["mesh"] = 9.into()),
        ("there is no accessor 99", |r| {
            r["meshes"][0]["primitives"][0]["attributes"]["POSITION"] = 99.into();
        }),
        ("there is no material 5", |r| {
            r["meshes"][0]["primitives"][0]["material"] = 5.into();
        }),
        ("there is no texture 8", |r| {
            r["materials"][0]["normalTexture"]["index"] = 8.into();
        }),
        ("goes over the end", |r| {
            r["bufferViews"][3]["byteLength"] = 1_000_000.into()
        }),
        ("don't fit into", |r| {
            r["accessors"][0]["count"] = 1000.into()
        }),
        ("more than 400000000 numbers", |r| {
            r["accessors"][0]["count"] = 4_000_000_000_u64.into();
        }),
        ("no numbers of kind 7", |r| {
            r["accessors"][0]["componentType"] = 7.into()
        }),
        ("elements for 4 corners", |r| {
            r["accessors"][1]["count"] = 3.into()
        }),
        ("more joints than the 1", |r| {
            r["skins"][0]["joints"] = json!([1])
        }),
        ("no way \"MAGIC\"", |r| {
            r["animations"][0]["samplers"][0]["interpolation"] = "MAGIC".into();
        }),
        ("should have", |r| {
            r["buffers"][0]["byteLength"] = 10_000_000.into()
        }),
    ];
    for (want, change) in cases {
        let maker = rich();
        let mut root = maker.root.clone();
        root["buffers"] = json!([{"byteLength": maker.bytes.len()}]);
        change(&mut root);
        let file = glb(root.to_string().as_bytes(), &maker.bytes);
        let error = Model::from_bytes(&file, None, &Reading::default())
            .expect_err(want)
            .to_string();
        assert!(error.contains(want), "{error:?} instead of {want:?}");
    }
    for (bytes, want) in [
        (&b"{"[..], "the text of the file is wrong"),
        (b"glTF\x01\0\0\0\x0c\0\0\0", "version 1"),
        (b"glTF\x02\0\0\0\xff\0\0\0", "should have 255 bytes"),
        (b"glTF\x02\0\0\0\x0c\0\0\0", "no text"),
        (b"glTF\x02", "within its header"),
        (b"", "the text of the file is wrong"),
    ] {
        let error = Model::from_bytes(bytes, None, &Reading::default()).expect_err(want);
        assert!(
            error.to_string().contains(want),
            "{error} instead of {want:?}"
        );
    }
    let missing = Model::open("there/is/no.glb", &Reading::default()).expect_err("it isn't there");
    assert!(missing.to_string().contains("no.glb"), "{missing}");
}

/// Files beside a `.gltf` are found, and those elsewhere aren't.
#[test]
fn files_lie_beside_each_other() {
    let folder = tempfile::tempdir().unwrap();
    let mut maker = Maker::new();
    let mesh = maker.mesh(&quad(), None);
    maker.add("nodes", json!({"mesh": mesh}));
    let mut root = maker.root.clone();
    root["buffers"] = json!([{"byteLength": maker.bytes.len(), "uri": "sub/my%20data.bin"}]);
    std::fs::create_dir(folder.path().join("sub")).unwrap();
    std::fs::write(folder.path().join("sub/my data.bin"), &maker.bytes).unwrap();
    let path = folder.path().join("it.gltf");
    std::fs::write(&path, root.to_string()).unwrap();
    let model = Model::open(&path, &Reading::default()).expect("it is all there");
    assert_eq!(model.parts[0].mesh.faces.len(), 2);

    root["buffers"][0]["uri"] = "../secret.bin".into();
    std::fs::write(&path, root.to_string()).unwrap();
    let error = Model::open(&path, &Reading::default()).expect_err("it is elsewhere");
    assert!(
        error.to_string().contains("isn't a file in the folder"),
        "{error}"
    );
}

/// All ways to write the same numbers give the same numbers.
#[test]
fn numbers_can_be_written_in_many_ways() {
    let want = [Vec3::ZERO, Vec3::X, Vec3::new(0.0, 1.0, 0.0)];
    let mut found = Vec::new();
    for way in 0..4 {
        let mut maker = Maker::new();
        let points = match way {
            // Every element has something else after it.
            0 => {
                let mut bytes = Vec::new();
                for p in want {
                    bytes.extend_from_slice(bytemuck::bytes_of(&p.extend(7.0)));
                }
                let points = maker.table(FLOAT, "VEC3", 3, &bytes);
                maker.root["bufferViews"][0]["byteStride"] = 16.into();
                points
            }
            // Parts of 32767.
            1 => {
                let bytes: Vec<u8> = want
                    .iter()
                    .flat_map(|p| [p.x, p.y, p.z, 0.0])
                    .flat_map(|v| ((v * 32767.0) as i16).to_le_bytes())
                    .collect();
                let points = maker.table(5122, "VEC3", 3, &bytes);
                maker.root["bufferViews"][0]["byteStride"] = 8.into();
                maker.root["accessors"][points]["normalized"] = true.into();
                points
            }
            // Zeros, and what is different.
            2 => {
                let which = maker.view(&[1, 0, 2, 0]);
                let values = maker.view(bytemuck::cast_slice(&want[1..]));
                maker.add(
                    "accessors",
                    json!({"componentType": FLOAT, "type": "VEC3", "count": 3, "sparse": {"count": 2,
                        "indices": {"bufferView": which, "componentType": 5123},
                        "values": {"bufferView": values}}}),
                )
            }
            _ => maker.vectors(&want),
        };
        let mesh = maker.add(
            "meshes",
            json!({"primitives": [{"attributes": {"POSITION": points}}]}),
        );
        maker.add("nodes", json!({"mesh": mesh}));
        found.push(maker.model().parts[0].mesh.clone());
    }
    for mesh in &found {
        assert_eq!(*mesh, found[0]);
        assert_eq!(mesh.points, want);
        // It has none in the file.
        assert_eq!(mesh.normals, [Vec3::Z; 3]);
    }
}

#[test]
fn strips_and_fans_are_triangles() {
    let points = [
        Vec3::ZERO,
        Vec3::X,
        Vec3::Y,
        Vec3::new(1.0, 1.0, 0.0),
        Vec3::new(0.0, 2.0, 0.0),
    ];
    let around = [
        Vec3::ZERO,
        Vec3::X,
        Vec3::new(1.0, 1.0, 0.0),
        Vec3::Y,
        Vec3::new(-1.0, 0.5, 0.0),
    ];
    for (mode, points, area) in [(5, points, 1.5), (6, around, 1.5)] {
        let mut maker = Maker::new();
        let points = maker.vectors(&points);
        let mesh = maker.add(
            "meshes",
            json!({"primitives": [{"attributes": {"POSITION": points}, "mode": mode}]}),
        );
        maker.add("nodes", json!({"mesh": mesh}));
        let mesh = maker.model().parts[0].mesh.clone();
        assert_eq!(mesh.faces.len(), 3, "{mode}");
        assert!((mesh.area() - area).abs() < 1e-6, "{mode}: {}", mesh.area());
        assert!(
            mesh.normals.iter().all(|n| n.abs_diff_eq(Vec3::Z, 1e-6)),
            "{mode}"
        );
    }
}

/// The direction of bumps is the same from the file, made here, and made by [`Mesh`].
#[test]
fn bumps_know_their_direction() {
    for mirrored in [false, true] {
        let mut wall = quad();
        if mirrored {
            for place in &mut wall.places {
                place.x = 1.0 - place.x;
            }
        }
        let mut found = Vec::new();
        // In the file, `w` says whether up in the picture is up on the wall.
        let along = if mirrored { -1.0 } else { 1.0 };
        for given in [false, true] {
            let mut wall = wall.clone();
            if given {
                wall.tangents = vec![Vec4::new(along, 0.0, 0.0, along); 4];
            }
            let mut maker = Maker::new();
            let bumps = maker.picture(2, |_, _| [200, 128, 200, 255]);
            let material = maker.add("materials", json!({"normalTexture": {"index": bumps}}));
            let mesh = maker.mesh(&wall, Some(material));
            maker.add("nodes", json!({"mesh": mesh}));
            found.push(maker.model().parts[0].mesh.tangents.clone());
        }
        found.push(wall.complete().expect("it is fine").tangents);
        for tangents in &found {
            for tangent in tangents {
                assert!(
                    tangent.abs_diff_eq(Vec4::new(along, 0.0, 0.0, -along), 1e-5),
                    "{found:?}"
                );
            }
        }
    }
}

#[test]
fn doors_are_found_and_opened() {
    let mut maker = Maker::new();
    let mesh = maker.mesh(&Mesh::block(Vec3::ONE, 1.0), None);
    maker.add(
        "nodes",
        json!({"name": "house", "mesh": mesh, "children": [1, 2], "scale": [2.0, 2.0, 2.0]}),
    );
    maker.add(
        "nodes",
        json!({"name": "door", "mesh": mesh, "translation": [1.0, 0.0, 0.0], "children": [3]}),
    );
    maker.add("nodes", json!({"name": "window", "mesh": mesh}));
    maker.add(
        "nodes",
        json!({"name": "handle", "mesh": mesh, "translation": [1.0, 0.0, 0.0]}),
    );
    let model = maker.model();
    let mut world = World::new();
    let place = Affine3A::from_translation(Vec3::new(0.0, 0.0, 5.0));
    let mut placed = model.put(&mut world, place).expect("it fits");
    let door = model.node("door").expect("there is a door");
    let things = placed.things_of(&model, door);
    assert_eq!(things.len(), 2);
    assert!(model.node("cellar").is_none());
    let at =
        |world: &World, i: usize| Vec3::from(world.thing(things[i]).unwrap().place.translation);
    assert!(at(&world, 1).abs_diff_eq(Vec3::new(4.0, 0.0, 5.0), 1e-5));
    let mut pose = model.rest();
    let open = pose.place(door) * Affine3A::from_rotation_y(FRAC_PI_2);
    pose.set_place(door, open);
    placed.set(&mut world, &model, &pose).expect("it is finite");
    // The door turns, and the handle goes around with it.
    assert!(at(&world, 0).abs_diff_eq(Vec3::new(2.0, 0.0, 5.0), 1e-5));
    assert!(at(&world, 1).abs_diff_eq(Vec3::new(2.0, 0.0, 3.0), 1e-5));
    let (low, high) = model.bounds(&pose, place).expect("there is something");
    assert!(low.abs_diff_eq(Vec3::new(-1.0, -1.0, 2.0), 1e-5), "{low}");
    assert!(high.abs_diff_eq(Vec3::new(3.0, 1.0, 6.0), 1e-5), "{high}");
    let again = model
        .put_again(&mut world, &placed, Affine3A::IDENTITY)
        .expect("it fits");
    assert_eq!(again.meshes, placed.meshes);
    assert_eq!(again.things().count(), 4);
}

/// A ribbon that follows two joints bends like an arm, and its normals with it.
#[test]
fn skins_follow_their_joints() {
    let mut maker = Maker::new();
    // Three pairs of corners, at the heights 0, 1 and 2.
    let mut ribbon = Mesh::default();
    for y in 0..3 {
        for x in 0..2 {
            ribbon.points.push(Vec3::new(x as f32 - 0.5, y as f32, 0.0));
            ribbon.normals.push(Vec3::Z);
        }
    }
    ribbon.faces = vec![[0, 1, 3], [0, 3, 2], [2, 3, 5], [2, 5, 4]];
    let mesh = maker.mesh(&ribbon, None);
    let joints: Vec<u16> = (0..6).flat_map(|i| [u16::from(i >= 4), 0, 0, 0]).collect();
    let joints = maker.table(5123, "VEC4", 6, bytemuck::cast_slice(&joints));
    // The weights don't have a sum of 1 in the file.
    let weights = maker.table(
        FLOAT,
        "VEC4",
        6,
        bytemuck::cast_slice(&[[0.5_f32, 0.0, 0.0, 0.0]; 6]),
    );
    let binds = [Affine3A::IDENTITY, Affine3A::from_translation(Vec3::NEG_Y)]
        .map(|bind| glam::Mat4::from(bind).to_cols_array());
    let binds = maker.table(FLOAT, "MAT4", 2, bytemuck::cast_slice(&binds));
    let attributes = &mut maker.root["meshes"][mesh]["primitives"][0]["attributes"];
    attributes["JOINTS_0"] = joints.into();
    attributes["WEIGHTS_0"] = weights.into();
    maker.add(
        "skins",
        json!({"joints": [1, 2], "inverseBindMatrices": binds}),
    );
    // The place of the node with the shape doesn't count.
    maker.add(
        "nodes",
        json!({"mesh": mesh, "skin": 0, "translation": [9.0, 9.0, 9.0]}),
    );
    maker.add("nodes", json!({"children": [2]}));
    maker.add(
        "nodes",
        json!({"name": "elbow", "translation": [0.0, 1.0, 0.0]}),
    );
    let model = maker.model();
    let mut world = World::new();
    let place = Affine3A::from_translation(Vec3::X * 3.0);
    let mut placed = model.put(&mut world, place).expect("it fits");
    let thing = world.thing(placed.things().next().unwrap()).unwrap();
    assert_eq!(thing.place, place);
    let elbow = model.node("elbow").unwrap();
    let mut pose = model.rest();
    pose.set_place(
        elbow,
        pose.place(elbow) * Affine3A::from_rotation_x(FRAC_PI_2),
    );
    let (id, shape) = placed.shapes(&model, &pose).remove(0);
    placed.set(&mut world, &model, &pose).expect("it is finite");
    let mesh = world.mesh(id);
    assert_eq!(mesh.points, shape.points);
    assert_eq!(mesh.normals, shape.normals);
    // What was up is towards z.
    for (before, (after, normal)) in
        (model.parts[0].mesh.points.iter()).zip(mesh.points.iter().zip(&mesh.normals))
    {
        let (want, facing) = if before.y > 1.5 {
            (Vec3::new(before.x, 1.0, 1.0), Vec3::NEG_Y)
        } else {
            (*before, Vec3::Z)
        };
        assert!(after.abs_diff_eq(want, 1e-5), "{after} for {want}");
        assert!(normal.abs_diff_eq(facing, 1e-5), "{normal} for {facing}");
    }
}

#[test]
fn targets_move_corners() {
    let mut maker = Maker::new();
    // Without normals, so that they have to follow.
    let points = maker.vectors(&[Vec3::ZERO, Vec3::X, Vec3::Y]);
    let target = maker.vectors(&[Vec3::ZERO, Vec3::ZERO, Vec3::new(0.0, -1.0, 1.0)]);
    let mesh = maker.add(
        "meshes",
        json!({"weights": [0.0], "primitives": [{"attributes": {"POSITION": points}, "targets": [{"POSITION": target}]}]}),
    );
    let node = maker.add("nodes", json!({"mesh": mesh}));
    let model = maker.model();
    let placed = model
        .put(&mut World::new(), Affine3A::IDENTITY)
        .expect("it fits");
    let mut pose = model.rest();
    for (much, point, normal) in [
        (0.0, Vec3::Y, Vec3::Z),
        (1.0, Vec3::Z, Vec3::NEG_Y),
        (
            0.5,
            Vec3::new(0.0, 0.5, 0.5),
            Vec3::new(0.0, -0.5, 0.5).normalize(),
        ),
    ] {
        pose.set_weights(NodeId(node as u32), &[much]);
        let (_, mesh) = &placed.shapes(&model, &pose)[0];
        assert!(mesh.points[2].abs_diff_eq(point, 1e-6));
        assert!(
            mesh.normals[0].abs_diff_eq(normal, 1e-6),
            "{much}: {}",
            mesh.normals[0]
        );
    }
    let half = model.rest().mix(&pose, 0.5);
    assert_eq!(half.weights(NodeId(node as u32)), [0.25]);
}

/// Lamps have the candela and the lumens that the file says.
#[test]
fn lamps_are_as_bright_as_they_say() {
    let light = |kind: &str, inner: f32, outer: f32| json::Light {
        kind: kind.to_owned(),
        color: [1.0; 3],
        intensity: 100.0,
        range: None,
        spot: Some(json::Spot {
            inner_cone_angle: inner,
            outer_cone_angle: Some(outer),
        }),
    };
    let candela = Bands::of_lit_colour([100.0; 3]);
    let (ball, matter) = lamp(&light("point", 0.0, 1.0), candela, 0.05);
    let lumens = matter.power().luminance() * ball.area();
    assert!((lumens / (4.0 * PI * 100.0) - 1.0).abs() < 1e-4, "{lumens}");
    for (inner, outer) in [(0.0_f32, 0.785_f32), (0.3, 0.5), (0.1, 0.2)] {
        let (disc, matter) = lamp(&light("spot", inner, outer), candela, 0.05);
        let middle = matter.glow.luminance() * disc.area();
        assert!((middle / 100.0 - 1.0).abs() < 1e-4, "{middle}");
        // The light in the cone of the file, summed up.
        let (from, to) = (libm::cosf(outer), libm::cosf(inner));
        let steps = 20_000;
        let want: f64 = (0..steps)
            .map(|i| {
                let cos = 1.0 - (i as f32 + 0.5) / steps as f32;
                let share = ((cos - from) / (to - from)).clamp(0.0, 1.0);
                f64::from(share * share * 100.0 * TAU / steps as f32)
            })
            .sum();
        let lumens = f64::from(matter.power().luminance() * disc.area());
        assert!((lumens / want - 1.0).abs() < 2e-3, "{lumens} for {want}");
        assert!(disc.clone().smooth().normals[0].abs_diff_eq(Vec3::NEG_Z, 1e-5));
    }
}

#[test]
fn materials_become_ours() {
    let ball = Mesh::ball(1.0, 16);
    let open = quad();
    let (usual, _) = Maker::matter(json!({}), &ball);
    assert_eq!((usual.metal, usual.rough, usual.thin), (1.0, 1.0, false));
    assert_eq!(usual.colour, Bands::of_colour([1.0; 3]));

    let glass = json!({"pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 0.0}, "extensions": {
        "KHR_materials_transmission": {"transmissionFactor": 1.0}, "KHR_materials_ior": {"ior": 1.8},
        "KHR_materials_dispersion": {"dispersion": 0.8},
        "KHR_materials_volume": {"thicknessFactor": 0.2, "attenuationDistance": 0.1, "attenuationColor": [0.5, 0.5, 0.5]}}});
    let (matter, notes) = Maker::matter(glass.clone(), &ball);
    assert!(notes.is_empty(), "{notes:?}");
    assert_eq!((matter.clear, matter.bend, matter.thin), (1.0, 1.8, false));
    assert!((matter.abbe - 25.0).abs() < 1e-4);
    // Half of the light is left after 10 cm.
    for deep in matter.deep.0 {
        let left = libm::expf(-deep * 0.1);
        assert!((left - 0.5).abs() < 0.01, "{left}");
    }
    // A sheet of the same glass takes as much light as if it were thick.
    let (matter, notes) = Maker::matter(glass, &open);
    assert!(matter.thin && notes.len() == 1, "{notes:?}");
    assert!((matter.colour.0[1] - 0.25).abs() < 0.01);

    let (matter, _) = Maker::matter(
        json!({"emissiveFactor": [1.0, 1.0, 1.0], "extensions": {
            "KHR_materials_emissive_strength": {"emissiveStrength": 5.0}}}),
        &ball,
    );
    assert!((matter.glow.luminance() - 1500.0).abs() < 1.0);

    let plastic =
        |more: Value| json!({"pbrMetallicRoughness": {"metallicFactor": 0.0}, "extensions": more});
    let (matter, _) = Maker::matter(
        plastic(json!({"KHR_materials_specular": {"specularFactor": 0.0}})),
        &ball,
    );
    assert!((matter.bend - 1.0).abs() < 1e-6);
    let (matter, notes) = Maker::matter(
        plastic(
            json!({"KHR_materials_clearcoat": {"clearcoatFactor": 1.0, "clearcoatRoughnessFactor": 0.05}}),
        ),
        &ball,
    );
    assert!(notes.is_empty(), "{notes:?}");
    assert_eq!((matter.varnish, matter.varnish_rough), (1.0, 0.05));
    assert_eq!(matter.rough, 1.0);
    let (matter, _) = Maker::matter(
        json!({"alphaMode": "BLEND", "doubleSided": true, "pbrMetallicRoughness": {
            "metallicFactor": 0.0, "baseColorFactor": [0.2, 0.2, 0.2, 0.25]}}),
        &open,
    );
    let through = matter.colour.0[1] * matter.clear;
    assert!((through - 0.75).abs() < 1e-3 && matter.thin, "{through}");
    let (matter, _) = Maker::matter(json!({"doubleSided": true}), &ball);
    assert!(!matter.thin);
}

/// Fibres, brushed metal and thin films.
#[test]
fn what_is_on_a_surface_comes_along() {
    let quad = quad();
    let (matter, notes) = Maker::matter(
        json!({"extensions": {
            "KHR_materials_sheen": {"sheenColorFactor": [0.5, 0.5, 0.5], "sheenRoughnessFactor": 0.5},
            "KHR_materials_anisotropy": {"anisotropyStrength": 0.8, "anisotropyRotation": 0.3},
            "KHR_materials_iridescence": {"iridescenceFactor": 1.0}}}),
        &quad,
    );
    assert!(notes.is_empty(), "{notes:?}");
    assert_eq!(matter.fuzz, Bands::of_colour([0.5; 3]));
    assert!((matter.fuzz_rough - 0.545).abs() < 1e-3);
    assert_eq!((matter.brushed, matter.brush_turn), (0.8, 0.3));
    assert_eq!(
        matter.film,
        Some(Film {
            thick: 400.0,
            bend: 1.3
        })
    );
    // Without a word about them, there is nothing on it.
    let (plain, _) = Maker::matter(
        json!({"extensions": {"KHR_materials_iridescence": {}, "KHR_materials_sheen": {},
            "KHR_materials_anisotropy": {}}}),
        &quad,
    );
    assert_eq!((plain.fuzz, plain.brushed), (Bands::NONE, 0.0));
    assert_eq!(plain.film, None);

    // A picture of how thick a film is goes along with how rough the surface is, also upside down, and what is in the
    // last channel of the second doesn't matter.
    for (ends, black, white) in [([100.0_f32, 400.0], 0.25, 1.0), ([500.0, 200.0], 1.0, 0.4)] {
        let mut maker = Maker::new();
        let thick = maker.picture(8, |x, _| if x < 4 { [0; 4] } else { [255; 4] });
        let rough = maker.picture(2, |_, _| [0, 128, 51, 7]);
        maker.add(
            "materials",
            json!({"pbrMetallicRoughness": {"metallicRoughnessTexture": {"index": rough}}, "extensions": {
                "KHR_materials_iridescence": {"iridescenceFactor": 1.0, "iridescenceThicknessMinimum": ends[0],
                    "iridescenceThicknessMaximum": ends[1], "iridescenceThicknessTexture": {"index": thick}}}}),
        );
        let mesh = maker.mesh(&quad, Some(0));
        maker.add("nodes", json!({"mesh": mesh}));
        let model = maker.model();
        let matter = model.matters[0];
        assert_eq!(
            matter.film.map(|film| film.thick),
            Some(ends[0].max(ends[1]))
        );
        let picture = &model.pictures[matter.pictures.surface.unwrap().0 as usize];
        assert_eq!(picture.size, [8, 8]);
        for (x, want) in [(1, black), (6, white)] {
            let [_, green, blue, film] = picture.pixels[8 * 3 + x];
            assert_eq!((green, blue), (128, 51));
            assert!((f32::from(film) / 255.0 - want).abs() < 0.003, "{film}");
        }
    }
    // A picture can say where the film is, and which way the surface is brushed.
    let mut maker = Maker::new();
    let there = maker.picture(4, |x, _| [if x < 2 { 100 } else { 200 }, 9, 9, 255]);
    let brush = maker.picture(4, |_, _| [255, 128, 200, 255]);
    maker.add(
        "materials",
        json!({"extensions": {
            "KHR_materials_anisotropy": {"anisotropyStrength": 0.5, "anisotropyTexture": {"index": brush}},
            "KHR_materials_iridescence": {"iridescenceFactor": 1.0, "iridescenceTexture": {"index": there}}}}),
    );
    let mesh = maker.mesh(&quad, Some(0));
    maker.add("nodes", json!({"mesh": mesh}));
    let model = maker.model();
    assert!(model.notes.is_empty(), "{:?}", model.notes);
    let pictures = model.matters[0].pictures;
    let found = |id: Option<PictureId>| &model.pictures[id.expect("it is there").0 as usize].pixels;
    assert_eq!(
        [0, 3].map(|x| found(pictures.surface)[x]),
        [[255, 255, 255, 0], [255; 4]]
    );
    assert_eq!(found(pictures.brush)[0], [255, 128, 200, 255]);
    assert_eq!(model.matters[0].brushed, 0.5);
    // Without a picture of how thick it is, it is as thick everywhere.
    let mut maker = Maker::new();
    let rough = maker.picture(2, |_, _| [0, 128, 51, 7]);
    maker.add(
        "materials",
        json!({"pbrMetallicRoughness": {"metallicRoughnessTexture": {"index": rough}},
            "extensions": {"KHR_materials_iridescence": {"iridescenceFactor": 1.0}}}),
    );
    let mesh = maker.mesh(&quad, Some(0));
    maker.add("nodes", json!({"mesh": mesh}));
    let model = maker.model();
    let picture = &model.pictures[model.matters[0].pictures.surface.unwrap().0 as usize];
    assert!(
        picture
            .pixels
            .iter()
            .all(|pixel| *pixel == [255, 128, 51, 255])
    );
}

/// Pictures on the same surface that are turned and repeated in different ways still fit on each other.
#[test]
fn pictures_are_moved_against_each_other() {
    let mut maker = Maker::new();
    let stripes = maker.picture(64, |x, _| if x < 32 { [255; 4] } else { [0, 0, 0, 255] });
    let rough = maker.picture(64, |_, y| [0, y as u8 * 4, 0, 255]);
    let material = maker.add(
        "materials",
        json!({"pbrMetallicRoughness": {
            "baseColorTexture": {"index": stripes, "extensions": {"KHR_texture_transform": {"scale": [2.0, 1.0]}}},
            "metallicRoughnessTexture": {"index": rough}}}),
    );
    let mesh = maker.mesh(&quad(), Some(material));
    maker.add("nodes", json!({"mesh": mesh}));
    let model = maker.model();
    let mesh = &model.parts[0].mesh;
    for (point, place) in mesh.points.iter().zip(&mesh.places) {
        assert_eq!(*place, Vec2::new(point.x + 0.5, 0.5 - point.y));
    }
    let at = |picture: usize, x: f32, y: f32| {
        let picture = &model.pictures[picture];
        let [x, y] = [x * picture.size[0] as f32, y * picture.size[1] as f32];
        picture.pixels[y as usize * picture.size[0] as usize + x as usize]
    };
    for (x, white) in [(0.1, true), (0.4, false), (0.6, true), (0.9, false)] {
        assert_eq!(at(0, x, 0.5)[0], if white { 255 } else { 0 }, "{x}");
    }
    let half = at(1, 0.3, 0.5)[1];
    assert!((i32::from(half) - 128).abs() < 6, "{half}");
}

/// Glass only where a picture says so.
#[test]
fn pictures_tell_glass_from_the_rest() {
    let mut maker = Maker::new();
    let mask = maker.picture(8, |x, _| if x < 4 { [255; 4] } else { [0, 0, 0, 255] });
    let material = maker.add(
        "materials",
        json!({"extensions": {"KHR_materials_transmission": {
            "transmissionFactor": 0.9, "transmissionTexture": {"index": mask}}}}),
    );
    // Four strips from left to right.
    let mut sheet = Mesh::default();
    for x in 0..5 {
        for y in 0..2 {
            sheet.points.push(Vec3::new(x as f32, y as f32, 0.0));
            sheet.places.push(Vec2::new(x as f32 / 4.0, 1.0 - y as f32));
        }
    }
    for i in 0..4 {
        let a = 2 * i;
        sheet.faces.extend([[a, a + 2, a + 3], [a, a + 3, a + 1]]);
    }
    let mesh = maker.mesh(&sheet, Some(material));
    maker.add("nodes", json!({"mesh": mesh}));
    let model = maker.model();
    assert_eq!(model.parts.len(), 2);
    for part in &model.parts {
        let clear = model.matters[part.matter].clear > 0.5;
        assert_eq!(part.mesh.faces.len(), 4);
        let left = part.mesh.points.iter().all(|p| p.x <= 2.0);
        assert_eq!(clear, left);
    }
}

#[test]
fn packed_tables_are_read() {
    let mut maker = Maker::new();
    let mesh = maker.mesh(&quad(), None);
    maker.add("nodes", json!({"mesh": mesh}));
    let corners = maker.root["accessors"].as_array().unwrap().len();
    // Two triangles whose corners are 0, 1, 2 and 2, 1, 3, packed by hand: the first has three new corners, and
    // the second goes on from the newest edge but one.
    let packed = [[0xe1, 0xf0, 0x10].as_slice(), &[0; 16]].concat();
    let from = maker.view(&packed);
    let from = maker.root["bufferViews"][from]["byteOffset"].clone();
    let mut root = maker.root.clone();
    root["buffers"] = json!([{"byteLength": maker.bytes.len()}, {"byteLength": 12}]);
    let view = json!({"buffer": 1, "byteLength": 12, "extensions": {"EXT_meshopt_compression": {
        "buffer": 0, "byteOffset": from, "byteLength": packed.len(), "byteStride": 2, "count": 6,
        "mode": "TRIANGLES",
    }}});
    let views = root["bufferViews"].as_array_mut().unwrap();
    views.push(view);
    let view = views.len() - 1;
    let tables = root["accessors"].as_array_mut().unwrap();
    tables.push(json!({"bufferView": view, "componentType": 5123, "type": "SCALAR", "count": 6}));
    root["meshes"][0]["primitives"][0]["indices"] = corners.into();
    let open = |root: &Value| {
        let file = glb(root.to_string().as_bytes(), &maker.bytes);
        Model::from_bytes(&file, None, &Reading::default())
    };
    let model = open(&root).expect("the file is fine");
    assert_eq!(model.parts[0].mesh.faces, [[0, 1, 2], [2, 1, 3]]);
    assert!(model.notes.is_empty(), "{:?}", model.notes);

    // The size of the view must fit.
    root["bufferViews"][view]["byteLength"] = 10.into();
    let why = open(&root)
        .map(|_| ())
        .expect_err("it is broken")
        .to_string();
    assert!(why.contains("12 bytes instead of 10"), "{why}");
}

/// A picture as KTX2 is found through its extension, also without another one for those who can't read it.
#[test]
fn packed_pictures_are_read() {
    let mut maker = Maker::new();
    let packed = maker.view(include_bytes!("../../tests/files/etc1s.ktx2"));
    let image = maker.add(
        "images",
        json!({"bufferView": packed, "mimeType": "image/ktx2"}),
    );
    let texture = maker.add(
        "textures",
        json!({"extensions": {"KHR_texture_basisu": {"source": image}}}),
    );
    let material = maker.add(
        "materials",
        json!({"pbrMetallicRoughness": {"baseColorTexture": {"index": texture}}}),
    );
    let mesh = maker.mesh(&quad(), Some(material));
    maker.add("nodes", json!({"mesh": mesh}));
    maker.root["extensionsRequired"] = json!(["KHR_texture_basisu"]);
    let model = maker.model();
    assert_eq!(model.pictures[0].size, [64, 64]);
    assert!(model.matters[0].pictures.colour.is_some());
    assert!(model.notes.is_empty(), "{:?}", model.notes);
}
