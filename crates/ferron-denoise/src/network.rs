//! The layers of the network, their weights and the steps that run them.

use ferron_gpu::GpuContext;
use wgpu::util::DeviceExt as _;

use crate::unroll::unroll;

/// Intel's weights, only without names and compression. `assets/convert.py` made it.
const PUBLISHED: &[u8] = include_bytes!("../assets/weights.bin");

/// Inputs of the first two layers and outputs of the second, for each pixel of the picture.
const EMBED: [usize; 3] = [26, 64, 32];

/// `Layers` in `embed.wgsl`. Each matrix goes from four to four, column by column.
fn embed_layers(reader: &mut Reader) -> Vec<f32> {
    let [known, hidden, outputs] = EMBED;
    let (mut matrices, mut biases) = (Vec::new(), Vec::new());
    for (inputs, outputs) in [(known, hidden), (hidden, outputs)] {
        let weights = reader.floats(inputs * outputs);
        for row in (0..outputs).step_by(4) {
            for column in 0..inputs.next_multiple_of(4) {
                matrices.extend((row..row + 4).map(|output| {
                    // The inputs are filled up with zeros.
                    let own = &weights[output * inputs..][..inputs];
                    own.get(column).copied().unwrap_or(0.0)
                }));
            }
        }
        biases.extend(reader.floats(outputs));
    }
    matrices.extend(biases);
    matrices
}

/// Reads the numbers one after the other.
struct Reader(&'static [u8]);

impl Reader {
    fn bytes(&mut self, count: usize) -> &'static [u8] {
        let (first, rest) = self.0.split_at(count);
        self.0 = rest;
        first
    }

    fn floats(&mut self, count: usize) -> Vec<f32> {
        bytemuck::pod_collect_to_vec(self.bytes(4 * count))
    }
}

/// The weights of all layers in the order in which the shaders want them.
#[derive(Default)]
struct Packed {
    weights: Vec<u32>,
    scales: Vec<u32>,
}

/// One layer. Features count in words of four.
struct Layer {
    /// Pixels on each side that count for one: 1 or 3.
    wide: usize,
    inputs: usize,
    outputs: usize,
    /// Where it starts, in vectors of four words.
    weights: usize,
    /// The same for its scales.
    scales: usize,
    /// How much of an earlier layer it adds.
    residual: Option<f32>,
}

impl Packed {
    /// Read a layer with `inputs` and `outputs` single features.
    fn layer(
        &mut self,
        reader: &mut Reader,
        wide: usize,
        [inputs, outputs]: [usize; 2],
        adds: bool,
    ) -> Layer {
        let taps = wide * wide;
        let from: &[i8] = bytemuck::cast_slice(reader.bytes(outputs * inputs * taps));
        let scales = reader.floats(2 * outputs);
        let layer = Layer {
            wide,
            inputs: inputs / 4,
            outputs: outputs / 4,
            weights: self.weights.len() / 4,
            scales: self.scales.len() / 4,
            residual: adds.then(|| reader.floats(1)[0]),
        };
        let own = |output: usize| &from[output * inputs * taps..][..inputs * taps];
        for eight in 0..outputs / 8 {
            for four in 0..inputs / 4 {
                for tap in 0..taps {
                    for output in 8 * eight..8 * (eight + 1) {
                        let word: [i8; 4] =
                            std::array::from_fn(|i| own(output)[(4 * four + i) * taps + tap]);
                        self.weights
                            .push(u32::from_le_bytes(word.map(i8::cast_unsigned)));
                    }
                }
            }
        }
        for four in 0..outputs / 4 {
            let all = [0, 1, 2, 3].map(|i| 4 * four + i);
            self.scales
                .extend(all.map(|output| scales[2 * output].to_bits()));
            self.scales
                .extend(all.map(|output| scales[2 * output + 1].to_bits()));
            // The shader counts features from -128, so all of them are too low by that.
            self.scales.extend(all.map(|output| {
                let sum: i32 = own(output).iter().map(|&weight| i32::from(weight)).sum();
                (128 * sum).cast_unsigned()
            }));
        }
        layer
    }
}

/// Something that the graphics card does, on pictures of a level.
struct Step {
    label: String,
    /// Which tensor goes to which binding.
    tensors: Vec<(u32, usize)>,
    /// Whether it needs the weights.
    weighs: bool,
    /// Half the picture for level 0, a quarter for level 1, and so on.
    level: u32,
    /// Pixels and features of one group.
    group: [u32; 3],
    /// Words of features.
    deep: u32,
}

/// Features on a level.
#[derive(Clone, Copy)]
struct Shape {
    level: u32,
    words: usize,
}

/// The source of a shader, and the function to start with.
pub(crate) type Shader = (String, &'static str);

/// Turns the embedded picture into weights for filters of five sizes.
pub(crate) struct Network {
    /// Weights and biases of the first two layers.
    pub(crate) embed: wgpu::Buffer,
    weights: wgpu::Buffer,
    scales: wgpu::Buffer,
    steps: Vec<Step>,
    /// One for each step.
    pub(crate) pipelines: Vec<wgpu::ComputePipeline>,
    shapes: Vec<Shape>,
    /// The tensor that goes in.
    input: usize,
    /// The features for the filters, from the finest to the coarsest.
    pub(crate) heads: [usize; 5],
    /// The most that old pictures count, and the part by which the depths of a surface may differ.
    pub(crate) keep: f32,
    pub(crate) same_depth: f32,
}

/// Collects the steps while the weights are read.
struct Builder {
    reader: Reader,
    packed: Packed,
    steps: Vec<Step>,
    shaders: Vec<Shader>,
    shapes: Vec<Shape>,
}

const SETTINGS: &str = include_str!("shaders/settings.wgsl");

impl Builder {
    fn tensor(&mut self, level: u32, words: usize) -> usize {
        self.shapes.push(Shape { level, words });
        self.shapes.len() - 1
    }

    /// A layer from one tensor to a new one with `outputs` features. `add` counts as well.
    fn layer(
        &mut self,
        name: &str,
        wide: usize,
        from: usize,
        outputs: usize,
        add: Option<usize>,
        logits: bool,
    ) -> usize {
        let Shape { level, words } = self.shapes[from];
        let layer = self
            .packed
            .layer(&mut self.reader, wide, [4 * words, outputs], add.is_some());
        let to = self.tensor(level, layer.outputs);
        // Runs that share a group read the same features for other outputs.
        let deep = (layer.outputs as u32 / 2).min(32);
        let source = format!(
            "const LEVEL: u32 = {level}; const DEEP: u32 = {deep}; const WIDE: u32 = {}; const BORDER: u32 = {}; const INPUTS: u32 = {}; \
             const OUTPUTS: u32 = {}; const WEIGHTS: u32 = {}; const SCALES: u32 = {}; \
             const RESIDUAL: f32 = {:?}; const ADDS: bool = {}; const LOGITS: bool = {logits};\n{}{}",
            layer.wide,
            layer.wide / 2,
            layer.inputs,
            layer.outputs,
            layer.weights,
            layer.scales,
            layer.residual.unwrap_or(0.0),
            layer.residual.is_some(),
            SETTINGS,
            include_str!("shaders/convolve.wgsl"),
        );
        // A layer that adds nothing still has to have the binding.
        let mut tensors = vec![(1, from), (3, to), (6, add.unwrap_or(from))];
        if wide == 3 {
            tensors.push((2, from));
        }
        self.shaders.push((unroll(&source), "convolve"));
        self.steps.push(Step {
            label: name.to_owned(),
            tensors,
            weighs: true,
            level,
            group: [16, 4, 2 * deep],
            deep: layer.outputs as u32,
        });
        to
    }

    /// A 3 x 3 layer, then two for each pixel alone that add to it.
    fn block(&mut self, name: &str, from: usize, outputs: usize) -> usize {
        let first = self.layer(name, 3, from, outputs, None, false);
        let more = self.layer(name, 1, first, 2 * outputs, None, false);
        self.layer(name, 1, more, outputs, Some(first), false)
    }

    /// `shrink` or `grow`.
    fn between(
        &mut self,
        entry: &'static str,
        level: u32,
        words: usize,
        tensors: Vec<(u32, usize)>,
    ) {
        let source = format!(
            "const LEVEL: u32 = {level}; const WORDS: u32 = {words};\n{SETTINGS}{}",
            include_str!("shaders/between.wgsl"),
        );
        self.shaders.push((source, entry));
        self.steps.push(Step {
            label: entry.to_owned(),
            tensors,
            weighs: false,
            level: if entry == "shrink" { level + 1 } else { level },
            group: [32, 8, 1],
            deep: words as u32,
        });
    }

    fn shrink(&mut self, from: usize) -> usize {
        let Shape { level, words } = self.shapes[from];
        let to = self.tensor(level + 1, words);
        self.between("shrink", level, words, vec![(1, from), (3, to)]);
        to
    }

    fn grow(&mut self, coarse: usize, earlier: usize) -> usize {
        let Shape { level, words } = self.shapes[earlier];
        let to = self.tensor(level, words);
        let tensors = vec![(1, coarse), (3, to), (6, earlier)];
        self.between("grow", level, words, tensors);
        to
    }
}

impl Network {
    /// Read the weights. The pipelines are still missing: make them from the shaders, which are in
    /// the same order.
    pub(crate) fn read(gpu: &GpuContext) -> (Self, Vec<Shader>) {
        let mut reader = Reader(PUBLISHED);
        let embed = embed_layers(&mut reader);
        let mut b = Builder {
            reader,
            packed: Packed::default(),
            steps: Vec::new(),
            shaders: Vec::new(),
            shapes: Vec::new(),
        };

        let input = b.tensor(0, EMBED[2]);
        let level0 = b.block("enc0", input, 96);
        let skip1 = b.shrink(level0);
        let level1 = b.block("enc1", skip1, 96);
        let skip2 = b.shrink(level1);
        let level2 = b.block("enc2", skip2, 128);
        let skip3 = b.shrink(level2);
        let level3 = b.block("enc3", skip3, 128);
        let level4 = b.shrink(level3);
        let wide = b.layer("enc4a", 3, level4, 192, None, false);
        let mut coarse = b.layer("enc4b", 3, wide, 128, None, false);
        let mut heads = [0; 5];
        heads[4] = b.layer("enc4b", 1, coarse, 36, None, true);
        for (head, name, skip, outputs) in [
            (3, "dec3", skip3, 96),
            (2, "dec2", skip2, 96),
            (1, "dec1", skip1, 128),
        ] {
            let sum = b.grow(coarse, skip);
            coarse = b.block(name, sum, outputs);
            heads[head] = b.layer(name, 1, coarse, 56, None, true);
        }
        let sum = b.grow(coarse, input);
        let first = b.layer("dec0", 3, sum, 128, None, false);
        let more = b.layer("dec0", 1, first, 256, None, false);
        heads[0] = b.layer("dec0", 1, more, 120, None, true);
        let last = b.reader.floats(2);
        assert!(b.reader.0.is_empty(), "the file holds exactly these layers");

        let buffer = |label, contents: &[u8], usage| {
            gpu.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents,
                    usage,
                })
        };
        let network = Self {
            embed: buffer(
                "denoise-embed",
                bytemuck::cast_slice(&embed),
                wgpu::BufferUsages::UNIFORM,
            ),
            weights: buffer(
                "denoise-weights",
                bytemuck::cast_slice(&b.packed.weights),
                wgpu::BufferUsages::STORAGE,
            ),
            scales: buffer(
                "denoise-scales",
                bytemuck::cast_slice(&b.packed.scales),
                wgpu::BufferUsages::STORAGE,
            ),
            steps: b.steps,
            pipelines: Vec::new(),
            shapes: b.shapes,
            input,
            heads,
            keep: last[0],
            same_depth: last[1],
        };
        (network, b.shaders)
    }

    /// Bytes of the largest tensor for a picture of `padded` pixels.
    pub(crate) fn largest(padded: [u32; 2]) -> u64 {
        // 256 features for each four pixels.
        u64::from(padded[0]) * u64::from(padded[1]) / 4 * 256
    }
}

/// Memory for the features of a picture, and the steps bound to it.
pub(crate) struct Tensors {
    buffers: Vec<wgpu::Buffer>,
    groups: Vec<wgpu::BindGroup>,
    padded: [u32; 2],
}

impl Tensors {
    pub(crate) fn new(
        gpu: &GpuContext,
        network: &Network,
        settings: &wgpu::Buffer,
        padded: [u32; 2],
    ) -> Self {
        let buffers: Vec<_> = network
            .shapes
            .iter()
            .map(|shape| {
                let [wide, high] = padded.map(|size| size >> (shape.level + 1));
                // The same as `plane` in the shaders.
                let plane = 4 * (wide.div_ceil(8) * 2 + 2) * (high + 2);
                gpu.storage_buffer("denoise-features", plane * shape.words as u32)
            })
            .collect();
        let groups = network
            .steps
            .iter()
            .zip(&network.pipelines)
            .map(|(step, pipeline)| {
                let mut entries: Vec<_> = step
                    .tensors
                    .iter()
                    .map(|&(binding, tensor)| (binding, &buffers[tensor]))
                    .collect();
                entries.push((0, settings));
                if step.weighs {
                    entries.extend([(4, &network.weights), (5, &network.scales)]);
                }
                gpu.bind_group(pipeline, &entries)
            })
            .collect();
        Self {
            buffers,
            groups,
            padded,
        }
    }

    /// Where the embedded picture goes.
    pub(crate) fn input<'a>(&'a self, network: &Network) -> &'a wgpu::Buffer {
        &self.buffers[network.input]
    }

    /// The features for the filter of a level.
    pub(crate) fn head<'a>(&'a self, network: &Network, level: usize) -> &'a wgpu::Buffer {
        &self.buffers[network.heads[level]]
    }

    pub(crate) fn encode(&self, network: &Network, pass: &mut wgpu::ComputePass) {
        let steps = network.steps.iter().zip(&network.pipelines);
        for ((step, pipeline), group) in steps.zip(&self.groups) {
            let [wide, high] = self.padded.map(|size| size >> (step.level + 1));
            pass.push_debug_group(&step.label);
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(
                wide.div_ceil(step.group[0]),
                high.div_ceil(step.group[1]),
                step.deep.div_ceil(step.group[2]),
            );
            pass.pop_debug_group();
        }
    }
}
