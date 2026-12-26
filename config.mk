# ferron build configuration, included by the Makefile.

APP = ferron
PREFIX ?= /usr/local
CARGO ?= cargo
# Keep target/ under this many GiB (see the sweep target).
TARGET_MAX ?= 6

# NVIDIA's DLSS, which `make dlss-sdk` downloads. Everything is built with it once it is there. To
# leave it out, use DLSS=.
DLSS_VERSION ?= 310.9.1
VULKAN_VERSION ?= 1.4.370.0
DLSS_HOME ?= $(or $(XDG_DATA_HOME),$(HOME)/.local/share)/ferron
DLSS_SDK ?= $(DLSS_HOME)/dlss-$(DLSS_VERSION)
VULKAN_SDK ?= $(DLSS_HOME)/vulkan-headers-$(VULKAN_VERSION)
DLSS ?= $(wildcard $(DLSS_SDK)/include/nvsdk_ngx_vk.h)
ifneq ($(DLSS),)
export DLSS_SDK VULKAN_SDK
endif

# Where `make light-assets` puts worlds and models.
LIGHT_WORLDS ?= $(DLSS_HOME)/worlds

# For Nexus 0.7, see `make tools`. Its version of rust-gpu needs exactly this nightly.
CARGO_GPU ?= 0.11.0
SHADER_RUST ?= nightly-2026-07-03
