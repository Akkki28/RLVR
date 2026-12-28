#!/usr/bin/env bash
set -e
SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"
$SUDO apt-get update
$SUDO apt-get install -y libvulkan1 vulkan-tools
nvidia-smi -L
vulkaninfo --summary   # your NVIDIA GPU should be listed (not only llvmpipe)
