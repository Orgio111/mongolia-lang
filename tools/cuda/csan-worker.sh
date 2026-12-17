#!/bin/sh
exec /opt/cuda/bin/compute-sanitizer --tool memcheck /home/arajim/Documents/mongolia-lang/tools/cuda/mn-cuda-worker "$@"
