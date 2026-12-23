//! Running on a device that another program created.

use ferron_core::Rng;
use ferron_gpu::{GpuContext, GpuError, block_on, read_buffer};
use ferron_grid::{D3, Grid, GridError, GridSettings, required_limits};

const COUNT: u32 = 3000;

#[test]
fn sorts_on_a_device_with_only_the_published_limits() {
    let own = GpuContext::new_headless(true).expect("lavapipe is installed");
    let (device, queue) = block_on(own.adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: required_limits::<D3>(COUNT),
        ..Default::default()
    }))
    .expect("lavapipe meets the published limits");
    let gpu = GpuContext::from_wgpu(own.instance, own.adapter, device, queue);
    assert!(gpu.device.features().is_empty());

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
