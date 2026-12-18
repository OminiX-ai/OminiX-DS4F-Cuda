#!/bin/bash
set -eu
for env in opt base; do
    source "$(dirname "$0")/env.sh" "$env"
    test -e "$CUDA_HOME/lib/libcudart.so.13"
    test -e "$CUDA_HOME/lib64" || ln -s lib "$CUDA_HOME/lib64"
    test -e "$CUDA_HOME/lib/libcudart.so" || ln -s libcudart.so.13 "$CUDA_HOME/lib/libcudart.so"
    test -e "$CUDA_HOME/lib/libnvrtc.so.13"
    test -e "$CUDA_HOME/lib/libnvrtc.so" || ln -s libnvrtc.so.13 "$CUDA_HOME/lib/libnvrtc.so"
done
