# TensorLib — header-only C++ tensor, autodiff and neural-network library with CUDA

[![Release](https://img.shields.io/github/v/release/SteveMTse/tensorlib-cpp?label=release)](https://github.com/SteveMTse/tensorlib-cpp/releases/latest)
[![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-blue.svg)](LICENSE)
[![CUDA 13](https://img.shields.io/badge/CUDA-13-76b900)](#requirements)
[![C++20](https://img.shields.io/badge/C%2B%2B-20%20header--only-00599c)](TUTORIAL.md)
[![Paper](https://img.shields.io/badge/paper-benchmark-b31b1b)](paper/Tensor_benchmark.pdf)

Prebuilt packages, tutorial and benchmarks for **TensorLib** (Tensor), a header-only C++20 library for NumPy-style n-dimensional arrays,
`numpy.linalg`, FFTs, reverse-mode automatic differentiation, PyTorch-style layers and optimizers,
and an optional GPU backend (CUDA with cuBLAS; AMD ROCm and Apple Metal from source) that runs
tensors, autodiff, linear, convolution, pooling, normalization, attention and RNN/LSTM/GRU layers,
and optimizers on the GPU.

This repository holds the built packages and their documentation:

- **Downloads:** the [Releases page](https://github.com/SteveMTse/tensorlib-cpp/releases/latest)
- **[Tutorial](TUTORIAL.md):** an installation guide, then the whole API with examples ([example sources](examples/))
- **[API examples](examples/api/):** eleven programs that together use every public function, method and class, each checking its results
- **[Benchmark paper](paper/Tensor_benchmark.pdf):** accuracy and speed against PyTorch, NumPy and SciPy on a Xeon CPU, an NVIDIA A100 and an RTX 4090, plus two language models trained with the library

| Download | For |
|---|---|
| `tensorlib-0.2.1-windows-x64-cuda13.zip` | Windows x64 with an NVIDIA GPU. Contains the headers, the CUDA backend as Release and Debug libraries, a CMake package, and test and example programs in `bin/` |
| `tensorlib-0.2.1-headers.zip` | Any OS, CPU only. Contains the headers, the GPU backend sources and a CMake package |
| `Tensor_benchmark.pdf` | Accuracy and speed against PyTorch, NumPy and SciPy on a Xeon CPU, an A100 and an RTX 4090 |
| `SHA256SUMS.txt` | Checksums for the two zips |

## Requirements

| | Windows CUDA package | Headers package |
|---|---|---|
| Compiler | Visual Studio 2022 | any C++20 compiler (GCC 12+, Clang 16+, MSVC 19.3x+) |
| GPU | NVIDIA, sm_75 or newer: RTX 20-series and later, T4, A100, L4, H100, B200 | none |
| Other | CUDA Toolkit 13.x (driver 580 or newer); CMake 3.18+ to use `find_package` | OpenMP, optional, for multi-threaded CPU loops with GCC or Clang |

## Install (Windows, NVIDIA)

1. Unzip `tensorlib-0.2.1-windows-x64-cuda13.zip`, for example into `C:\libs`.
2. Install the [CUDA Toolkit 13.x](https://developer.nvidia.com/cuda-downloads) and keep its `bin\x64` folder on `PATH`.
3. In your project:

```cmake
cmake_minimum_required(VERSION 3.18)
project(hello LANGUAGES CXX)
find_package(TensorLib 0.2 REQUIRED)
add_executable(hello hello.cpp)
target_link_libraries(hello PRIVATE TensorLib::tensorlib)
```

```cpp
#include "tensorlib.hpp"
#include <cstdio>
#include <iostream>
using tensorlib::cuda::DeviceTensor;

int main() {
    printf("GPU: %s\n", tensorlib::cuda::device_name().c_str());
    TensorXd b({1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, {2, 3});
    TensorXd m = b & b.transpose();               // matrix product: [[14, 32], [32, 77]]
    std::cout << m;

    DeviceTensor x = DeviceTensor::from(b);       // on the GPU when there is one
    DeviceTensor y = relu(matmul(x, DeviceTensor::from(TensorXd(b.transpose()))));
    printf("on GPU: %d, result matches the CPU: %d\n", (int)y.on_gpu(), (int)np::allclose(y.to_host(), m));
}
```

```bat
cmake -S . -B build -DCMAKE_PREFIX_PATH=C:\libs\tensorlib-0.2.1-windows-x64-cuda13
cmake --build build --config Release
build\Release\hello.exe
```

A Debug build automatically uses the Debug library, `tensorlib_gpud.lib`.

To check the install, run `bin\tests_device.exe`. It should end with `device: 339/339 checks passed`.

## Install (headers only, any OS)

Point the compiler at `include/tensorlib` in the unzipped folder. Nothing needs to be built:

```bash
g++ -std=c++20 -O3 -march=native -fopenmp -I/path/to/tensorlib-0.2.1-headers/include/tensorlib hello.cpp -o hello
```

`find_package(TensorLib)` also works with this folder.

Building a GPU backend yourself (Linux, AMD, Apple, other CUDA versions) and troubleshooting: see the
[installation guide](TUTORIAL.md#installation-guide).

## License

GPL-3.0. See [LICENSE](LICENSE). Each zip contains a copy of the license and the library's source code: the headers, plus the CUDA and Metal backend sources.
