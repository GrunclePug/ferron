//! Tables with what surfaces reflect, for `matter.wgsl`. `shine.wgsl` makes them on the graphics card.

use ferron_gpu::GpuContext;

use crate::bands::{daylight, shares};

/// Numbers on each side of the table for rough surfaces.
const SHINE: u32 = 64;
/// Numbers on each side of a tile for brushed metal, and how many tiles there are: for the strength of the brush, and
/// for the angle to it.
const BRUSH_TILE: u32 = 16;
const BRUSH_TILES: [u32; 2] = [8, 5];
/// Width and height of all tables together.
const TABLES: [u32; 2] = [128, SHINE + BRUSH_TILES[1] * BRUSH_TILE + 2];
/// Nanometres between two numbers for thin films.
const FILM_STEP: f64 = 125.0;

/// How much each wavelength in nanometres counts in the bands, in daylight. Each band adds up to 1.
fn shares_of_daylight() -> Vec<(f64, [f64; 4])> {
    let mut rows: Vec<(f64, [f64; 4])> = (0..=350)
        .map(|i| 380.0 + f64::from(i))
        .map(|at| (at, shares(at).map(|share| share * daylight(at))))
        .collect();
    let sums: [f64; 4] = std::array::from_fn(|band| rows.iter().map(|(_, row)| row[band]).sum());
    for (_, row) in &mut rows {
        for (share, sum) in row.iter_mut().zip(sums) {
            *share /= sum;
        }
    }
    rows
}

/// WGSL with the sizes of the tables, and with how often a wave of each band turns in a nanometre.
pub(crate) fn source() -> String {
    let [tiles, turns] = BRUSH_TILES;
    let [wide, high] = TABLES;
    let [a, b, c, d] = middle_turns(&shares_of_daylight()).map(|v| v as f32);
    format!(
        "const SHINE = {SHINE}u;
const BRUSH_TILE = {BRUSH_TILE}u;
const BRUSH_TILES = vec2<u32>({tiles}u, {turns}u);
const TABLES = vec2<u32>({wide}u, {high}u);
const FILM_STEP = {FILM_STEP:?};
const FILM_TURNS = vec4<f32>({a:?}, {b:?}, {c:?}, {d:?});
"
    )
}

fn middle_turns(rows: &[(f64, [f64; 4])]) -> [f64; 4] {
    std::array::from_fn(|band| rows.iter().map(|(at, row)| row[band] / at).sum())
}

/// What light does in thin films, in two rows: the means over each band of the cosine and the sine of a wave that is
/// late by so many times [`FILM_STEP`], less the turns of a wave in the middle of the band. That changes slowly enough
/// for a table.
fn film_source() -> String {
    let rows = shares_of_daylight();
    let middle = middle_turns(&rows);
    let count = TABLES[0] as usize;
    let numbers = |wave: fn(f64) -> f64| {
        let rows = &rows;
        (0..count).map(move |i| {
            // Beyond the table there are no colours.
            let fade = if i + 1 == count { 0.0 } else { 1.0 };
            let late = i as f64 * FILM_STEP * std::f64::consts::TAU;
            let [a, b, c, d]: [f64; 4] = std::array::from_fn(|band| {
                rows.iter()
                    .map(|(at, row)| row[band] * wave(late * (1.0 / at - middle[band])))
                    .sum::<f64>()
                    * fade
            });
            format!("vec4<f32>({a:.6}, {b:.6}, {c:.6}, {d:.6})")
        })
    };
    let all: Vec<String> = numbers(libm::cos).chain(numbers(libm::sin)).collect();
    format!("const FILM = array({});\n", all.join(", "))
}

/// Make the tables.
pub(crate) fn tables(gpu: &GpuContext) -> wgpu::TextureView {
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("light-shine"),
        size: wgpu::Extent3d {
            width: TABLES[0],
            height: TABLES[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());
    let shader = source()
        + &film_source()
        + include_str!("../shaders/velvet.wgsl")
        + include_str!("../shaders/shine.wgsl");
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let mut pass = encoder.begin_compute_pass(&Default::default());
    let [tiles, turns] = BRUSH_TILES;
    for (entry, [wide, high]) in [
        ("shine", [SHINE, SHINE]),
        ("fuzz", [SHINE, SHINE]),
        ("brush", [tiles * BRUSH_TILE, turns * BRUSH_TILE]),
        ("film", [TABLES[0], 2]),
    ] {
        let pipeline = gpu.compute_pipeline(&shader, entry);
        let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("light-shine"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            }],
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(wide.div_ceil(8), high.div_ceil(8), 1);
    }
    drop(pass);
    gpu.queue.submit(Some(encoder.finish()));
    view
}
