include config.mk

.PHONY: all tools build run test test-app test-fluids test-rest fmt fmt-check lint ci clean sweep install uninstall bench blackhole-bench photons-bench grid-bench surface-bench particles-bench bodies-bench gravity-bench fields-bench air-bench smoke-bench liquids-bench materials-bench materials-transfer-bench materials-accuracy materials-answers light-bench denoise-bench denoise-compare space-bench coupling-bench render golden golden-ci

all: build

# What builds the GPU programs of Nexus: a compiler for them, and the nightly Rust it needs.
tools:
	rustup toolchain install $(SHADER_RUST) --profile minimal --component clippy,rust-src,rustc-dev,llvm-tools
	$(CARGO) install cargo-gpu --version $(CARGO_GPU) --locked

build: sweep
	$(CARGO) build --release --locked

run: sweep
	$(CARGO) run -- $(ARGS)

test: sweep
	$(CARGO) test --workspace --all-targets --locked
	$(CARGO) test -p ferron-bodies --no-default-features --features dim2,dim3 --all-targets --locked
	$(CARGO) test -p ferron-gravity --all-targets --locked
	$(CARGO) test --workspace --doc --locked

# The same in three parts, which CI runs side by side. The first compares the reference images. They
# go on after a failure, so that one run shows everything that is wrong.
test-app: sweep
	$(CARGO) test -p ferron-app --all-targets --locked --no-fail-fast

test-fluids: sweep
	$(CARGO) test -p ferron-fluids --all-targets --locked --no-fail-fast

test-rest: sweep
	$(CARGO) test --workspace --exclude ferron-app --exclude ferron-fluids --all-targets --locked --no-fail-fast
	$(CARGO) test -p ferron-bodies --no-default-features --features dim2,dim3 --all-targets --locked
	$(CARGO) test -p ferron-gravity --all-targets --locked
	$(CARGO) test --workspace --doc --locked

fmt:
	$(CARGO) fmt --all

fmt-check:
	$(CARGO) fmt --all --check

lint: sweep
	$(CARGO) clippy --workspace --all-targets --locked -- -D warnings
	for dim in dim2 dim3 dim2-gpu dim3-gpu; do \
		$(CARGO) clippy -p ferron-bodies --no-default-features --features $$dim --all-targets --locked -- -D warnings || exit 1; \
	done
	$(CARGO) clippy -p ferron-gravity --all-targets --locked -- -D warnings
	for pair in "dim2 air" "dim3 air" "dim2 liquids" "dim3 liquids" "dim2 materials" "dim3 materials" cloth light; do \
		$(CARGO) clippy -p ferron-coupling --no-default-features --features "$$pair" --all-targets --locked -- -D warnings || exit 1; \
	done

# Everything CI runs: formatting, lints, and tests (GPU tests need lavapipe).
ci: fmt-check lint test

# Rewrite the reference images (with this machine's lavapipe) and the recorded Studio states in
# crates/ferron-app/tests. With ONLY=gravity, just the ones whose name starts with that.
golden: sweep
	FERRON_BLESS=1 $(if $(ONLY),FERRON_ONLY=$(ONLY)) $(CARGO) test --locked -p ferron-app --test golden --test input

# Copy the images a CI run rendered over the reference images.
golden-ci:
	@test -n "$(RUN)" || { echo "usage: make golden-ci RUN=<run id>"; exit 1; }
	gh run download $(RUN) -n golden -D target/ci-golden-$(RUN)
	for f in target/ci-golden-$(RUN)/*/actual.png; do \
		cp "$$f" "crates/ferron-app/tests/golden/$$(basename "$$(dirname "$$f")").png"; \
	done

# Run every benchmark on the active Vulkan adapter, or on lavapipe with ARGS=--software.
bench: blackhole-bench photons-bench grid-bench surface-bench particles-bench bodies-bench gravity-bench fields-bench air-bench smoke-bench liquids-bench materials-bench light-bench denoise-bench space-bench coupling-bench

# Run the headless black hole benchmark gate.
blackhole-bench: sweep
	$(CARGO) run --release -- bench $(ARGS)

# Run the headless forward photon benchmark.
photons-bench: sweep
	$(CARGO) run --release -- photons bench $(ARGS)

# Time building a grid and searching it for neighbours.
grid-bench: sweep
	$(CARGO) run --release -p ferron-grid --example bench -- $(ARGS)

# Compare ways to turn particles into a surface: how right, how calm and how fast. ARGS=--times or --quick for a part.
surface-bench: sweep
	$(CARGO) run --release -p ferron-grid --example surfaces -- $(ARGS)

# Measure steps of particle life in 2D and 3D.
particles-bench: sweep
	$(CARGO) run --release -p ferron-particles --example bench -- $(ARGS)

# Measure steps of rigid and soft bodies with different numbers of threads, and on the GPU.
bodies-bench: sweep
	$(CARGO) run --release -p ferron-bodies --features dim2-gpu,dim3-gpu --example bench -- $(ARGS)

# Measure how exact orbits and the forces between many bodies are, and how long they take.
gravity-bench: sweep
	$(CARGO) run --release -p ferron-gravity --example bench
	$(CARGO) run --release -p ferron-gravity --features gpu --example bench_many -- $(ARGS)

# Measure steps of heat, sound, light and water, and the better methods against the simple ones.
fields-bench: sweep
	$(CARGO) run --release -p ferron-fields --example bench -- $(ARGS)

# How exact airflow is and how fast. Name parts with ARGS: waves speed breakup channel wind sides cavity bodies.
air-bench: sweep
	$(CARGO) run --release -p ferron-fluids --example bench_air -- $(ARGS)

# The same for smoke. Its parts: swirls speed pressure.
smoke-bench: sweep
	$(CARGO) run --release -p ferron-fluids --example bench_smoke -- $(ARGS)

# Measure steps of liquids, and how still water stands with each way to find the pressure.
liquids-bench: sweep
	$(CARGO) run --release -p ferron-fluids --example liquids -- $(ARGS)

# Time a step of sand, snow, mud, jelly and water.
materials-bench: sweep
	$(CARGO) run --release -p ferron-materials --example bench -- $(ARGS)

# Time the ways to add particles to a grid that the materials chose from.
materials-transfer-bench: sweep
	$(CARGO) run --release -p ferron-materials --example transfers -- $(ARGS)

# Compare kernels and transfers for the materials on the processor.
materials-accuracy: sweep
	$(CARGO) run --release -p ferron-materials --example transfer_accuracy

# Compare the materials with formulas and experiments, at more sizes than the tests.
materials-answers: sweep
	$(CARGO) run --release -p ferron-materials --example known_answers -- $(ARGS)

# Measure how fast light in 3D settles, for each way to join paths.
light-bench: sweep
	$(CARGO) run --release -p ferron-photons --example bench -- $(ARGS)

# Measure how long it takes to make noisy pictures clear.
denoise-bench: sweep
	$(CARGO) run --release -p ferron-denoise --example bench -- $(ARGS)

# How close clear pictures come to the right ones, with the camera moving and at rest. Name scenes with ARGS.
denoise-compare: sweep
	$(CARGO) run --release -p ferron-denoise --example compare -- $(ARGS)

# Measure pictures of the solar system in 3D, and how fast one gets to a date.
space-bench: sweep
	$(CARGO) run --release -p ferron-space --example bench -- $(ARGS)

# How exact it is when things float, fly, fall into sand and wave in the wind, and how fast. Its
# parts: floating balloons thrown craters flags cost.
coupling-bench: sweep
	$(CARGO) run --release -p ferron-coupling --example bench -- $(ARGS)

# Render a headless Kerr black hole PNG.
render: sweep
	$(CARGO) run --release -- render --output target/render.png $(ARGS)

clean:
	$(CARGO) clean

sweep:
	@size=$$(du -s --block-size=1G target 2>/dev/null | cut -f1); \
	if [ -n "$$size" ] && [ "$$size" -ge $(TARGET_MAX) ]; then \
		echo "target/ is $${size}G, sweeping workspace builds"; \
		$(CARGO) clean --workspace; \
		size=$$(du -s --block-size=1G target 2>/dev/null | cut -f1); \
		if [ -n "$$size" ] && [ "$$size" -ge $(TARGET_MAX) ]; then $(CARGO) clean; fi; \
	fi

install:
	install -Dm755 target/release/$(APP) $(DESTDIR)$(PREFIX)/bin/$(APP)

uninstall:
	$(RM) $(DESTDIR)$(PREFIX)/bin/$(APP)
