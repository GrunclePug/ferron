//! Running on a device that another program created.

use ferron_core::Rng;
use ferron_gpu::{GpuContext, GpuError, block_on, read_buffer};
use ferron_grid::surface::{self, Particles, Room, Surface, SurfaceError, SurfaceSettings};
use ferron_grid::{D3, Grid, GridError, GridSettings, required_limits};

const COUNT: u32 = 3000;

/// A device with these limits and nothing more.
fn device_with(required_limits: wgpu::Limits) -> GpuContext {
    let own = GpuContext::new_headless(true).expect("lavapipe is installed");
    let (device, queue) = block_on(own.adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits,
        ..Default::default()
    }))
    .expect("lavapipe meets the published limits");
    let gpu = GpuContext::from_wgpu(own.instance, own.adapter, device, queue);
    assert!(gpu.device.features().is_empty());
    gpu
}

#[test]
fn sorts_on_a_device_with_only_the_published_limits() {
    let gpu = device_with(required_limits::<D3>(COUNT));

    let settings = |radius| GridSettings::<D3> {
        lower: [0.0; 3].into(),
        size: [10.0; 3].into(),
        wrap: [true; 3],
        radius,
    };
    let mut rng = Rng::new(4, 0);
    let positions: Vec<f32> = (0..COUNT * 3).map(|_| rng.next_f32() * 10.0).collect();
    let buffer = gpu.storage_buffer("positions", COUNT * 3);
    gpu.queue
        .write_buffer(&buffer, 0, bytemuck::cast_slice(&positions));
    let starts = |grid: &Grid<D3>, buffer: &wgpu::Buffer| {
        read_buffer::<u32>(&gpu, buffer, (grid.starts().size() / 4) as usize)
            .expect("read the starts")
    };

    // Resizing in between leaves work that is already recorded alone.
    let mut grid = Grid::new(&gpu, &settings(1.0), COUNT).expect("the device meets the limits");
    let mut together = gpu.device.create_command_encoder(&Default::default());
    grid.encode(&gpu, &mut together, &buffer);
    let first = grid.starts().clone();
    let first_len = (first.size() / 4) as usize;
    grid.resize(&gpu, &settings(2.0), COUNT)
        .expect("valid settings");
    grid.encode(&gpu, &mut together, &buffer);
    gpu.queue.submit(Some(together.finish()));
    let coarse = starts(&grid, grid.starts());
    assert_eq!(coarse.len(), 4 * 4 * 4 + 1);
    let fine: Vec<u32> = read_buffer(&gpu, &first, first_len).expect("read the starts");
    assert_eq!(fine.len(), 9 * 9 * 9 + 1);
    assert_eq!((fine.last(), coarse.last()), (Some(&COUNT), Some(&COUNT)));

    // More than the host asked for is an error, and the grid stays as it was.
    let too_many = (gpu.device.limits().max_storage_buffer_binding_size / 12) as u32 + 1;
    assert!(matches!(
        grid.resize(&gpu, &settings(2.0), too_many),
        Err(GridError::Gpu(GpuError::Unsupported(_)))
    ));
    assert!(matches!(
        grid.resize(&gpu, &settings(2.0), 0),
        Err(GridError::Particles(0))
    ));
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    grid.encode(&gpu, &mut encoder, &buffer);
    gpu.queue.submit(Some(encoder.finish()));
    assert_eq!(starts(&grid, grid.starts()), coarse);
}

#[test]
fn finds_a_surface_on_a_device_with_only_the_published_limits() {
    let room = Room::<D3> {
        nodes: [40, 30, 20],
        particles: 2 * COUNT,
        colours: true,
        velocities: true,
    };
    let limits = surface::required_limits(&room);
    // Large ones need larger buffers. Lavapipe has none that are large enough to try it.
    let large = Room {
        nodes: [400; 3],
        ..room
    };
    let more = surface::required_limits(&large).max_storage_buffer_binding_size;
    assert_eq!(more, 8 * 400 * 400 * 400);
    assert!(limits.max_storage_buffer_binding_size < more);
    let gpu = device_with(limits);
    let mut surface = Surface::new(&gpu, room).expect("the device meets the limits");

    let vectors = gpu.storage_buffer("vectors", 3 * COUNT);
    let mut rng = Rng::new(4, 0);
    let positions: Vec<f32> = (0..COUNT * 3).map(|_| rng.next_f32() * 10.0).collect();
    gpu.queue
        .write_buffer(&vectors, 0, bytemuck::cast_slice(&positions));
    let labels = gpu.storage_buffer("labels", COUNT);
    let particles = Particles {
        positions: &vectors,
        velocities: &vectors,
        labels: &labels,
        colours: None,
        count: COUNT,
    };
    let settings = |nodes| SurfaceSettings::<D3> {
        colours: Some(vec![[0.5; 3]]),
        velocities: true,
        ..SurfaceSettings::new([-1.0; 3].into(), 0.5, nodes, 0.7)
    };
    let draw = |surface: &Surface<D3>, nodes: [u32; 3]| {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        surface
            .encode(&gpu, &mut encoder, &settings(nodes), &particles)
            .expect("there is room");
        gpu.queue.submit(Some(encoder.finish()));
        let len = nodes.iter().product::<u32>() as usize;
        read_buffer::<f32>(&gpu, surface.distances(), len).expect("read the distances")
    };
    // The buffers can be larger than the grid of a picture.
    let small = draw(&surface, [25, 25, 20]);
    assert!(small.iter().any(|d| *d < 0.0) && small.iter().any(|d| *d > 0.0));

    // Different room, same surface.
    let tight = Room {
        nodes: [25, 25, 20],
        particles: COUNT,
        ..room
    };
    surface.resize(&gpu, tight).expect("less room fits, too");
    assert_eq!(surface.room(), &tight);
    assert_eq!(draw(&surface, [25, 25, 20]), small);

    // More than the host asked for is an error, and the room stays as it was.
    let huge = Room {
        nodes: [600; 3],
        ..tight
    };
    assert!(matches!(
        surface.resize(&gpu, huge),
        Err(SurfaceError::Gpu(GpuError::Unsupported(_)))
    ));
    assert_eq!(surface.room(), &tight);
    assert_eq!(draw(&surface, [25, 25, 20]), small);
}
