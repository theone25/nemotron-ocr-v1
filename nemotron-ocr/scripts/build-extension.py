#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import os
import sys
import shutil
from glob import glob

from pathlib import Path


def _get_opt_flag(env_name: str, default_level: str) -> str:
    """Return a validated optimization flag for the requested compiler."""
    value = os.environ.get(env_name, default_level).strip()
    if value.startswith("-O") and value[2:].isdigit():
        return value
    if value.isdigit():
        return f"-O{value}"
    return f"-O{default_level}"


def _get_nvcc_opt_flag() -> str:
    """Return a validated NVCC optimization flag.

    Lowering NVCC optimization helps avoid frontend OOMs on large Torch/CUDA
    translation units, especially on newer architectures like sm_120.
    """
    return _get_opt_flag("NEMOTRON_OCR_NVCC_OPT_LEVEL", "1")


def _get_cxx_opt_flag() -> str:
    """Return a validated host compiler optimization flag."""
    return _get_opt_flag("NEMOTRON_OCR_CXX_OPT_LEVEL", "2")


def _get_max_jobs() -> int:
    """Return the requested extension build parallelism."""
    raw = os.environ.get("NEMOTRON_OCR_MAX_JOBS") or os.environ.get("MAX_JOBS") or "1"
    try:
        return max(1, int(raw))
    except ValueError:
        return 1


def _get_bool_env(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_arch_list(arch_list: str) -> list[str]:
    """Parse TORCH_CUDA_ARCH_LIST-formatted string into nvcc -gencode flags.

    Accepts tokens like "7.5", "8.6", "8.6+PTX", "86", "90+PTX" separated by
    spaces, semicolons, or commas.
    """
    tokens = arch_list.replace(";", " ").replace(",", " ").split()
    flags: list[str] = []
    for token in tokens:
        with_ptx = token.endswith("+PTX")
        clean = token[:-4] if with_ptx else token
        clean = clean.replace(".", "")
        if not clean.isdigit():
            continue
        mm = clean
        flags.append(f"-gencode=arch=compute_{mm},code=sm_{mm}")
        if with_ptx:
            flags.append(f"-gencode=arch=compute_{mm},code=compute_{mm}")
    return flags


def _detect_arch_list() -> list[str]:
    """Best-effort detection of a single architecture if a GPU is visible.

    Falls back to a conservative list (sm_75 and sm_86) when detection isn't possible
    (common during Docker image build).
    """
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            mm = f"{major}{minor}"
            return [f"-gencode=arch=compute_{mm},code=sm_{mm}"]
    except Exception:
        pass

    # Fallback: reasonably modern GPUs supported by CUDA 12.x toolchains
    return [
        "-gencode=arch=compute_75,code=sm_75",
        "-gencode=arch=compute_86,code=sm_86",
    ]


# Decide architectures in this order of precedence:
# 1) Respect TORCH_CUDA_ARCH_LIST if provided
# 2) Detect from the visible GPU at runtime
# 3) Fallback to a safe default list
arch_env = os.environ.get("TORCH_CUDA_ARCH_LIST", "").strip()
cuda_architectures = _parse_arch_list(arch_env) if arch_env else _detect_arch_list()

includes = [
    "-I/usr/local/cuda/include",
    f"-I{os.getcwd()}/cpp/trove",
]

libs = []

cxx_common_args = ["-std=c++17"]
nvcc_common_args = ["-std=c++17"]
gcc_args = ["-fopenmp", "-DOMP_NESTED=true"]
cuda_args = []

# TODO: analyze if SIMD optimizations are beneficial on ARM
if os.environ.get("ARCH") != "arm64":
    gcc_args += ["-mavx2"]

files = sorted(glob("cpp/**/*.cu", recursive=True) + glob("cpp/**/*.cpp", recursive=True))
files = [f for f in files if "trove/tests" not in f]

# debug=True
debug = False
if debug:
    cxx_common_args += ["-g", "-O0"]
    nvcc_common_args += ["-g", "-O0"]
    cuda_args += ["-G"]
else:
    cxx_common_args += [_get_cxx_opt_flag(), "-DNDEBUG"]
    nvcc_common_args += [_get_nvcc_opt_flag(), "-DNDEBUG"]

compile_args = {
    "cxx": cxx_common_args + gcc_args + includes,
    "nvcc": nvcc_common_args + cuda_args + includes + cuda_architectures,
}


def build() -> None:
    if os.environ.get("BUILD_CPP_EXTENSION", "1") != "1":
        print("Environment variable BUILD_CPP_EXTENSION=1 not set. Skipping build.")
        sys.exit(0)

    max_jobs = _get_max_jobs()
    os.environ["MAX_JOBS"] = str(max_jobs)
    use_ninja = _get_bool_env("NEMOTRON_OCR_USE_NINJA", False)

    from setuptools import Distribution
    import torch.utils.cpp_extension
    from torch.utils.cpp_extension import CUDAExtension, BuildExtension

    # Relax CUDA version check for 13.x compatibility
    torch.utils.cpp_extension._check_cuda_version = lambda x, y: None

    ext_modules = [
        CUDAExtension(
            "_nemotron_ocr_cpp",
            files,
            extra_compile_args=compile_args,
            libraries=libs,
        )
    ]

    print(
        "Building _nemotron_ocr_cpp with NVCC flags:",
        " ".join(compile_args["nvcc"]),
        flush=True,
    )
    print(
        f"Building _nemotron_ocr_cpp with MAX_JOBS={max_jobs} and use_ninja={use_ninja}",
        flush=True,
    )

    distribution = Distribution({"name": "nemotron_ocr_cpp", "ext_modules": ext_modules})

    build_ext = BuildExtension.with_options(use_ninja=use_ninja)
    cmd = build_ext(distribution)
    cmd.ensure_finalized()
    cmd.parallel = max_jobs
    cmd.run()

    # Copy built extensions back to the project
    for output in cmd.get_outputs():
        output = Path(output)
        relative_extension = Path("src/nemotron_ocr_cpp") / output.relative_to(cmd.build_lib)

        shutil.copyfile(output, relative_extension)
        mode = os.stat(relative_extension).st_mode
        mode |= (mode & 0o444) >> 2
        os.chmod(relative_extension, mode)


if __name__ == "__main__":
    build()
