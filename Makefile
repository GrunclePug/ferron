include config.mk

.PHONY: all tools dlss-sdk build run test dlss-test card-test test-app test-fluids test-rest fmt fmt-check lint ci clean sweep install uninstall bench blackhole-bench photons-bench grid-bench surface-bench particles-bench bodies-bench gravity-bench fields-bench air-bench smoke-bench liquids-bench materials-bench materials-transfer-bench materials-accuracy materials-answers light-bench light-look light-compare light-haze light-crowd light-places light-places-compare light-speed light-sky-report light-sky-speed light-clouds-report light-assets denoise-bench denoise-compare space-bench coupling-bench render golden golden-ci hole-bench quantum-bench radiation-bench plasma-bench plasma-accretion

all: build

# What builds the GPU programs of Nexus: a compiler for them, and the nightly Rust it needs.
tools:
	rustup toolchain install $(SHADER_RUST) --profile minimal --component clippy,rust-src,rustc-dev,llvm-tools
	$(CARGO) install cargo-gpu --version $(CARGO_GPU) --locked

# NVIDIA's DLSS for clear pictures on RTX cards, and the Vulkan headers that it needs. It has a license
# of its own, and isn't a part of ferron.
dlss-sdk:
	@echo "By using the DLSS SDK you accept NVIDIA's license:"
	@echo "https://github.com/NVIDIA/DLSS/blob/v$(DLSS_VERSION)/LICENSE.txt"
	test -d "$(DLSS_SDK)" || { \
		git -c advice.detachedHead=false clone --depth 1 --filter=blob:none --sparse \
			--branch v$(DLSS_VERSION) https://github.com/NVIDIA/DLSS "$(DLSS_SDK)" && \
		git -C "$(DLSS_SDK)" sparse-checkout set include lib/Linux_x86_64/rel; }
	test -d "$(VULKAN_SDK)" || { \
		git -c advice.detachedHead=false clone --depth 1 --filter=blob:none --sparse \
			--branch vulkan-sdk-$(VULKAN_VERSION) https://github.com/KhronosGroup/Vulkan-Headers "$(VULKAN_SDK)" && \
		git -C "$(VULKAN_SDK)" sparse-checkout set include; }

# Newer drivers bring the second one along.
DLSS_LIBRARIES = libnvidia-ngx-dlss.so.$(DLSS_VERSION) libnvidia-ngx-dlssd.so.$(DLSS_VERSION)

# NVIDIA's libraries have to be next to the program.
build: sweep
	$(CARGO) build --release --locked $(if $(DLSS),--features ferron-app/dlss)
	$(RM) target/release/libnvidia-ngx-*
	$(if $(DLSS),ln -s $(addprefix $(DLSS_SDK)/lib/Linux_x86_64/rel/,$(DLSS_LIBRARIES)) target/release/)

run: sweep
	$(CARGO) run $(if $(DLSS),--features ferron-app/dlss) -- $(ARGS)

test: sweep
	$(CARGO) test --workspace --all-targets --locked
	$(CARGO) test -p ferron-bodies --no-default-features --features dim2,dim3 --all-targets --locked
	$(CARGO) test -p ferron-gravity --all-targets --locked
	$(CARGO) test -p ferron-quantum --all-targets --locked
	$(CARGO) test --workspace --doc --locked

# The same in three parts, which CI runs side by side. The first compares the reference images. They
# go on after a failure, so that one run shows everything that is wrong.
test-app: sweep
	$(CARGO) test -p ferron-app --all-targets --locked --no-fail-fast

test-fluids: sweep
	$(CARGO) test -p ferron-fluids --all-targets --locked --no-fail-fast

test-rest: sweep
	$(CARGO) test --workspace --exclude ferron-app --exclude ferron-fluids --features ferron-light/craft --all-targets --locked --no-fail-fast
	$(CARGO) test -p ferron-bodies --no-default-features --features dim2,dim3 --all-targets --locked
	$(CARGO) test -p ferron-gravity --all-targets --locked
	$(CARGO) test -p ferron-quantum --all-targets --locked
	$(CARGO) test --workspace --doc --locked

# DLSS itself, which needs an RTX card.
dlss-test: sweep
	$(CARGO) test -p ferron-denoise --features dlss --lib --test dlss --locked

# What only shows on a card with ray tracing hardware, which is less exact than lavapipe.
card-test: sweep
	$(CARGO) test --release -p ferron-gpu -p ferron-light --test rays --test known --test hazes --test live --test skies --locked -- --ignored on_a_card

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
	$(CARGO) clippy -p ferron-quantum --all-targets --locked -- -D warnings
	$(CARGO) clippy -p ferron-radiation --all-targets --locked -- -D warnings
	$(CARGO) clippy -p ferron-light --all-targets --locked -- -D warnings
	for pair in "dim2 air" "dim3 air" "dim2 liquids" "dim3 liquids" "dim2 materials" "dim3 materials" cloth light; do \
		$(CARGO) clippy -p ferron-coupling --no-default-features --features "$$pair" --all-targets --locked -- -D warnings || exit 1; \
	done
	$(if $(DLSS),$(CARGO) clippy -p ferron-denoise -p ferron-app --features "ferron-denoise/dlss ferron-app/dlss" --all-targets --locked -- -D warnings)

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
bench: blackhole-bench photons-bench grid-bench surface-bench particles-bench bodies-bench gravity-bench fields-bench air-bench smoke-bench liquids-bench materials-bench light-bench denoise-bench space-bench coupling-bench hole-bench quantum-bench radiation-bench plasma-bench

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

# Pictures of a place outdoors under the sky from noon to full moon. For those of a file, see
# crates/ferron-light/examples/look.
light-look: sweep
	$(CARGO) run --release -p ferron-light --example look --locked -- sky target/look 256

# The light for games against the exact tracer in six rooms and three places of a house: how right, how noisy, and how long each step takes.
# Name some rooms with ROOMS. With FOG=60, there is fog in which one can see 60 m, and with FIRE=0,0,1 a camp fire burns
# at that place.
light-compare: sweep
	$(if $(FOG),FOG=$(FOG) )$(if $(FIRE),FIRE=$(FIRE) )$(CARGO) run --release -p ferron-light --example compare --features craft --locked -- target/light 64 4096 $(ROOMS)

# The same in fog and smoke, as a table.
light-haze: sweep
	$(CARGO) run --release -p ferron-light --example haze --locked

# How long a world with many things takes that move, with ray tracing hardware and without.
light-crowd: sweep
	$(CARGO) build --release -p ferron-light --example crowd --locked
	for way in hardware tree; do for size in "1000 100 8" "10000 1000 64" "100000 1000 64"; do \
		target/release/examples/crowd $$size $$way || exit 1; \
	done; done

# Worlds and models to look at. crates/ferron-light/data/worlds.txt says who made them, and their licences.
light-assets:
	@set -e; grep -v '^#' crates/ferron-light/data/worlds.txt | while read -r sum name from; do \
		test -n "$$sum" || continue; \
		file="$(LIGHT_WORLDS)/$$name"; \
		if echo "$$sum  $$file" | sha256sum --check --status 2>/dev/null; then continue; fi; \
		echo "$$name"; mkdir -p "$$(dirname "$$file")"; \
		curl --fail --silent --show-error --location --retry 3 --output "$$file.part" "$$from"; \
		echo "$$sum  $$file.part" | sha256sum --check --quiet; \
		mv "$$file.part" "$$file"; \
	done
	@echo "They are in $(LIGHT_WORLDS)."

# Pictures of a place that is made in code: day, evening or night for the house, street, hall, hall-evening
# or hall-night. ARGS names one of them, and views of it.
light-places: sweep
	$(CARGO) run --release -p ferron-light --features craft --example places --locked -- walks target/places 256 $(or $(ARGS),day)

# How well the light of a game agrees with the exact one there, and how long it takes.
light-places-compare: sweep
	$(CARGO) run --release -p ferron-light --features craft --example places --locked -- compare target/places 192 $(or $(ARGS),day)

# How long each step of that light takes for pictures of 1280x720, on the clock of the graphics card, and how much noise
# a single picture has. With WALK=1, for someone who walks and looks around, and with FOG=60 in fog.
light-speed: sweep
	$(if $(FOG),FOG=$(FOG) )$(if $(WALK),WALK=$(WALK) )$(CARGO) run --release -p ferron-light --features craft --example places --locked -- speed target/places 60 $(or $(ARGS),day)

# Everything that the docs say about the sky: speed, light on the ground, and others that computed or measured
# it. With SKY_MEASURED, it also compares with the folders of Kider and others (2014).
light-sky-report: sweep
	$(CARGO) test --release -p ferron-light --lib --locked -- --ignored --nocapture air::tests::report

# How long the graphics card takes for pixels that see the sky.
light-sky-speed: sweep
	$(CARGO) test --release -p ferron-light --lib --locked -- --ignored --nocapture air::look_tests::report_speed

# Clouds with a depth against random walks, what they cost, and how fast their light settles, on the graphics card.
light-clouds-report: sweep
	$(CARGO) test --release -p ferron-light --lib --locked -- --ignored --nocapture --test-threads 1 cloudscape::tests::report

# Measure how long it takes to make noisy pictures clear.
denoise-bench: sweep
	$(CARGO) run --release -p ferron-denoise $(if $(DLSS),--features dlss) --example bench -- $(ARGS)

# How close clear pictures come to the right ones, with the camera moving and at rest. Name scenes with ARGS.
denoise-compare: sweep
	$(CARGO) run --release -p ferron-denoise $(if $(DLSS),--features dlss) --example compare -- $(ARGS)

# Measure pictures of the solar system in 3D, and how fast one gets to a date.
space-bench: sweep
	$(CARGO) run --release -p ferron-space --example bench -- $(ARGS)

# How exact it is when things float, fly, fall into sand and wave in the wind, and how fast. Its
# parts: floating balloons thrown craters flags cost.
coupling-bench: sweep
	$(CARGO) run --release -p ferron-coupling --example bench -- $(ARGS)

# Measure pictures of gas around a black hole, for telescopes and for eyes, and of two holes. Its
# parts: radio eyes pair.
hole-bench: sweep
	$(CARGO) run --release -p ferron-blackhole --example bench -- $(ARGS)

# Compare the methods for single photons, atoms and matter waves with simpler ones, and time them.
quantum-bench: sweep
	$(CARGO) run --release -p ferron-quantum --example bench
	$(CARGO) run --release -p ferron-quantum --features gpu --example bench_waves -- $(ARGS)

# How fast particles and photons are followed, and X-ray and PET pictures are taken. Its parts: particles
# neutrons pictures pet rays orders.
radiation-bench: sweep
	$(CARGO) run --release -p ferron-radiation --features gpu --example bench -- $(ARGS)

# Time magnetised gas in flat space and around a hole.
plasma-bench: sweep
	$(CARGO) run --release -p ferron-plasma --example bench -- $(ARGS)

# Follow a ring that falls into a hole, and compare it with other programs. This takes half an hour on an RTX 4080.
plasma-accretion: sweep
	$(CARGO) run --release -p ferron-plasma --example accretion -- $(ARGS)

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

# NVIDIA's libraries are found next to the program, if it is started with its whole path.
install:
	if [ -e target/release/libnvidia-ngx-dlssd.so.$(DLSS_VERSION) ]; then \
		install -Dm755 -t $(DESTDIR)$(PREFIX)/lib/$(APP) target/release/$(APP) \
			$(addprefix target/release/,$(DLSS_LIBRARIES)) && \
		printf '#!/bin/sh\nexec "%s" "$$@"\n' "$(PREFIX)/lib/$(APP)/$(APP)" \
			| install -Dm755 /dev/stdin $(DESTDIR)$(PREFIX)/bin/$(APP); \
	else \
		install -Dm755 target/release/$(APP) $(DESTDIR)$(PREFIX)/bin/$(APP); \
	fi

uninstall:
	$(RM) $(DESTDIR)$(PREFIX)/bin/$(APP)
	$(RM) -r $(DESTDIR)$(PREFIX)/lib/$(APP)
