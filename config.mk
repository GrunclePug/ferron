# ferron build configuration, included by the Makefile.

APP = ferron
PREFIX ?= /usr/local
CARGO ?= cargo
# Keep target/ under this many GiB (see the sweep target).
TARGET_MAX ?= 6

# For Nexus 0.7, see `make tools`. Its version of rust-gpu needs exactly this nightly.
CARGO_GPU ?= 0.11.0
SHADER_RUST ?= nightly-2026-07-03
