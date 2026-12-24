# Where the network comes from

* **`weights.bin`**: the numbers of the network behind the filter `RTViewportTemporalDenoiseUpscale` of [Intel Open Image Denoise](https://github.com/RenderKit/oidn), version 3.0.0-alpha of 24 December 2026, from [RenderKit/oidn-weights](https://github.com/RenderKit/oidn-weights), branch `oidn3`, file `rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza`.
  * Copyright 2018 Intel Corporation, [Apache License 2.0](LICENSE-APACHE).
  * Changes: [`convert.py`](convert.py) writes the same numbers in another container.
* **The shaders** in `src/shaders` are written for ferron in WGSL. They do what the model in Intel's training code (`training/model.py`, same license) does.
