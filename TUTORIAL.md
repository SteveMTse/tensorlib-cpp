# Tensor — Tutorial

A header-only C++ machine-learning package: numpy-style n-d arrays in every numpy dtype,
the full `numpy.linalg` set, FFTs, reverse-mode automatic differentiation, the PyTorch
layer catalog with modern language-model blocks, optimizers with resumable state, data
loading, scikit-learn-style metrics and preprocessing, training utilities, and optional GPU
backends for NVIDIA (CUDA), AMD (ROCm / HIP) and Apple M-series (Metal), all in plain C++.

The snippets in this tutorial come from [`examples/tutorial.cpp`](examples/tutorial.cpp),
shortened and without the printing. The prebuilt package's `bin\tutorial.exe` is that program,
so the code shown here is known to build and the results quoted in the comments are what it
prints. The end-to-end language-model example in section 15 is
[`examples/tiny_gpt.cpp`](examples/tiny_gpt.cpp) (`bin\tiny_gpt.exe` in the prebuilt package).

> **About this copy.** It accompanies the prebuilt packages in this repository. The library's
> source repository is not public, so the `make ...` commands, the `tests_*.cpp` files and
> `BUILDING.md` mentioned in sections 1, 16 and 18 are not available here. Use the installation
> guide below instead: the packages contain everything needed to build and run programs, and
> the prebuilt `tests_device` and `tests_cuda` programs run the GPU test suites.

[`examples/api/`](examples/api) has one program per area of the library that together use
every public function, method and class, each with its result checked:

| Program | Covers |
|---|---|
| `01_tensor_linalg_fft.cpp` | `Tensor` and its dtypes, indexing and views, `np::linalg`, `np::fft` |
| `02_numpy.cpp` | every `np::` function and `np::random` |
| `03_autograd.cpp` | `Variable` and every differentiable `ag::` function, with finite-difference checks |
| `04_double.cpp` | `Double` (scalar automatic differentiation), `VariableMath`, `VariableMath::Loss` |
| `05_layers.cpp` | the `nn::` layer catalog: convolutions, pooling, padding, normalization, RNNs, transformers, losses |
| `06_module.cpp` | `nn::Module`, hooks, `state_dict`, the core layers and activations, `nn::init` |
| `07_nn_utils_llm.cpp` | `nn::utils` (clipping, packing, parametrizations) and the LLM blocks |
| `08_optim_data_metrics_train.cpp` | optimizers, LR schedulers, `data::`, `metrics::`, `train::` |
| `09_device.cpp` | `DeviceTensor`, `cu::nn`, `cu::optim`, memory, precision, `float32.hpp` |
| `10_device_layers.cpp` | convolutions, pooling, normalization, attention and RNNs on the GPU |
| `11_legacy.cpp` | the older `Layer` / `Network` API of `layers.hpp`, `functions.hpp`, `network.hpp` |

Build one like any program (see the installation guide below); each prints `N/N checks passed`.
The packages also carry them, in `share/doc/tensorlib/examples/api`.

**Contents**

0. [Installation guide](#installation-guide)
1. [Getting started](#1-getting-started)
2. [Tensor — n-dimensional arrays](#2-tensor--n-dimensional-arrays)
3. [`np::` — the numpy-style API](#3-np--the-numpy-style-api)
4. [`np::linalg` — linear algebra](#4-nplinalg--linear-algebra)
5. [Variable — automatic differentiation](#5-variable--automatic-differentiation)
6. [Double — scalar forward-mode AD](#6-double--scalar-forward-mode-ad)
7. [`nn::` — layers and models](#7-nn--layers-and-models)
8. [Language-model building blocks](#8-language-model-building-blocks)
9. [Loss functions](#9-loss-functions)
10. [`optim::` — optimizers, schedules and checkpoints](#10-optim--optimizers-schedules-and-checkpoints)
11. [`data::` — datasets, loaders and preprocessing](#11-data--datasets-loaders-and-preprocessing)
12. [`metrics::` — evaluating models](#12-metrics--evaluating-models)
13. [`train::` — training utilities](#13-train--training-utilities)
14. [Worked example: classifying two spirals](#14-worked-example-classifying-two-spirals)
15. [Worked example: a tiny GPT](#15-worked-example-a-tiny-gpt)
16. [Running on GPUs: NVIDIA, AMD and Apple](#16-running-on-gpus-nvidia-amd-and-apple)
17. [Performance and memory](#17-performance-and-memory)
18. [Testing](#18-testing)
19. [Reference: what is available](#19-reference-what-is-available)

---

## Installation guide

There are three ways to get Tensor. Pick one, then check it as described at the end of
this section.

| Way | Use it when | You need |
|---|---|---|
| A. Download a prebuilt package | Windows x64 with an NVIDIA GPU | Visual Studio 2022, CUDA Toolkit 13.x, CMake 3.18+ |
| B. Download the headers only | any OS, CPU only, or you build the GPU backend yourself | a C++20 compiler |
| C. Headers package + your own GPU backend build | Linux, macOS, AMD GPUs, or another CUDA version | a C++20 compiler and the GPU toolkit |

### Requirements

| | Windows | Linux | macOS |
|---|---|---|---|
| Compiler | Visual Studio 2022 (MSVC 19.3x+) | GCC 12+ or Clang 16+ | Apple clang (Xcode command-line tools) |
| Multi-threaded CPU loops | single-threaded with MSVC; MinGW-w64 GCC builds use OpenMP | OpenMP (`libgomp`, comes with GCC) | single-threaded unless Homebrew `libomp` is installed |
| NVIDIA GPU | CUDA Toolkit 13.x for the prebuilt package; 12.x or 13.x with C | CUDA Toolkit 12.x or 13.x | not supported |
| AMD GPU | not supported | ROCm with hipBLAS | not supported |
| Apple GPU | — | — | built in (Metal), float32 only |

The prebuilt Windows package was compiled for NVIDIA architectures sm_75 to sm_120
(Turing, Ampere, Ada, Hopper, Blackwell), so it runs on RTX 20-series and newer cards and on
T4, A100, L4, H100 and B200 data-center cards.

### A. Prebuilt package (Windows, NVIDIA)

1. Download `tensorlib-0.2.1-windows-x64-cuda13.zip` from the
   [Releases page](https://github.com/SteveMTse/tensorlib-cpp/releases) and unzip it, for example into
   `C:\libs`. This gives the folder `C:\libs\tensorlib-0.2.1-windows-x64-cuda13`:

   ```text
   tensorlib-0.2.1-windows-x64-cuda13/
     include/tensorlib/     the headers (tensorlib.hpp and the rest)
     lib/tensorlib_gpu.lib  the CUDA backend, Release (/MD)
     lib/tensorlib_gpud.lib the CUDA backend, Debug (/MDd)
     lib/cmake/TensorLib/   TensorLibConfig.cmake for find_package
     bin/                   tutorial, tiny_gpt, tests_device, tests_cuda, gpu_report
     share/doc/tensorlib/   README, BUILDING, this tutorial, LICENSE, example sources
   ```

2. Install the [CUDA Toolkit 13.x](https://developer.nvidia.com/cuda-downloads) if it is
   not already installed. The package links to `cudart` and `cublas`, and the programs in
   `bin/` load `cublas64_13.dll` from the toolkit's `bin\x64` folder at run time, so that
   folder must be on `PATH` (the CUDA installer adds it).

3. Use it from CMake. Put these two files in a new folder:

   ```cmake
   # CMakeLists.txt
   cmake_minimum_required(VERSION 3.18)
   project(hello LANGUAGES CXX)
   find_package(TensorLib 0.2 REQUIRED)
   add_executable(hello hello.cpp)
   target_link_libraries(hello PRIVATE TensorLib::tensorlib)
   ```

   ```cpp
   // hello.cpp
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

   and build it from a "x64 Native Tools Command Prompt for VS 2022":

   ```bat
   cmake -S . -B build -DCMAKE_PREFIX_PATH=C:\libs\tensorlib-0.2.1-windows-x64-cuda13
   cmake --build build --config Release
   build\Release\hello.exe
   ```

   `TensorLib::tensorlib` brings the include folder, the compiler flags the headers need
   (`/std:c++20 /bigobj /permissive- /Zc:__cplusplus /Zc:preprocessor /EHsc /utf-8`),
   the `TENSORLIB_CUDA` define and the CUDA backend library. A Debug build picks
   `tensorlib_gpud.lib` by itself.

   Without CMake, compile with the same flags and link the libraries by hand:

   ```bat
   cl /std:c++20 /O2 /MD /EHsc /bigobj /permissive- /Zc:__cplusplus /Zc:preprocessor /utf-8 ^
      /D_USE_MATH_DEFINES /DNOMINMAX /DTENSORLIB_CUDA /IC:\libs\tensorlib-0.2.1-windows-x64-cuda13\include\tensorlib ^
      hello.cpp C:\libs\tensorlib-0.2.1-windows-x64-cuda13\lib\tensorlib_gpu.lib ^
      "%CUDA_PATH%\lib\x64\cudart.lib" "%CUDA_PATH%\lib\x64\cublas.lib"
   ```

### B. Headers only (any OS, CPU)

Download `tensorlib-0.2.1-headers.zip` from the
[Releases page](https://github.com/SteveMTse/tensorlib-cpp/releases) (or clone the repository),
unzip it and point the compiler at the folder that holds `tensorlib.hpp`. Nothing has to be
built:

```bash
g++ -std=c++20 -O3 -march=native -fopenmp -I/path/to/tensorlib-0.2.1-headers/include/tensorlib hello.cpp -o hello
```

```bat
cl /std:c++20 /O2 /EHsc /bigobj /permissive- /Zc:__cplusplus /Zc:preprocessor /utf-8 ^
   /D_USE_MATH_DEFINES /DNOMINMAX /IC:\path\to\tensorlib-0.2.1-headers\include\tensorlib hello.cpp
```

With CMake, `find_package(TensorLib)` works with this folder too (point `CMAKE_PREFIX_PATH` at it), with any
compiler; it gives the CPU-only library, so add OpenMP yourself for multi-threaded loops with GCC or Clang
(`find_package(OpenMP)` and `target_link_libraries(hello PRIVATE OpenMP::OpenMP_CXX)`).

The zip also holds `cuda_backend.cu` and `metal_backend.cpp`, so you can add a GPU backend
later (see [C](#c-headers-package-with-a-gpu-backend-you-build)).
Any number of `.cpp` files of one program can include the headers: every function in them is `inline`.

### C. Headers package with a GPU backend you build

For a GPU on Linux, macOS, an AMD card, or a CUDA version other than 13, compile the backend
source from the headers package once, then link it into your program. Commands are run from the
unzipped `tensorlib-0.2.1-headers` folder; `I=include/tensorlib`.

**NVIDIA, Linux** (CUDA Toolkit 12.x or 13.x; `nvidia-smi --query-gpu=compute_cap --format=csv`
gives the architecture, e.g. 8.6 → `sm_86`):

```bash
I=include/tensorlib
nvcc -O3 -std=c++17 -arch=sm_86 -DTENSORLIB_CUDA -c $I/cuda_backend.cu -o cuda_backend.o
g++ -std=c++20 -O3 -march=native -fopenmp -DTENSORLIB_CUDA -I$I hello.cpp cuda_backend.o \
    -L/usr/local/cuda/lib64 -lcudart -lcublas -o hello
```

If nvcc rejects your default g++, add `-ccbin g++-12` (or another version it accepts).

**NVIDIA, Windows** (x64 Native Tools Command Prompt for VS 2022; any CUDA 12.x or 13.x):

```bat
set I=include\tensorlib
nvcc -O3 -std=c++17 -arch=sm_86 -DTENSORLIB_CUDA -D_USE_MATH_DEFINES -DNOMINMAX -Xcompiler /utf-8,/wd4068,/MD -c %I%\cuda_backend.cu -o cuda_backend.obj
cl /std:c++20 /O2 /MD /EHsc /bigobj /permissive- /Zc:__cplusplus /Zc:preprocessor /utf-8 /wd4068 ^
   /D_USE_MATH_DEFINES /DNOMINMAX /DTENSORLIB_CUDA /I%I% hello.cpp cuda_backend.obj ^
   /link "/LIBPATH:%CUDA_PATH%\lib\x64" cudart.lib cublas.lib
```

**AMD, Linux** (ROCm 5.7+ with hipBLAS; `rocminfo | grep -m1 -o 'gfx[0-9a-f]*'` gives the
architecture):

```bash
I=include/tensorlib
hipcc -O3 -std=c++17 --offload-arch=gfx1100 -DTENSORLIB_HIP -x hip -c $I/cuda_backend.cu -o hip_backend.o
g++ -std=c++20 -O3 -fopenmp -DTENSORLIB_HIP -I$I hello.cpp hip_backend.o \
    -L/opt/rocm/lib -lamdhip64 -lhipblas -o hello
```

**Apple M-series** (Command Line Tools only, no Xcode; float32 on the GPU):

```bash
I=include/tensorlib
clang++ -std=c++20 -O3 -DTENSORLIB_METAL -I$I -c $I/metal_backend.cpp -o metal_backend.o
clang++ -std=c++20 -O3 -DTENSORLIB_METAL -I$I hello.cpp metal_backend.o \
    -framework Metal -framework Foundation -lobjc -o hello
```

The define (`TENSORLIB_CUDA`, `TENSORLIB_HIP` or `TENSORLIB_METAL`) must be the same for the
backend and for your program. Without a backend and without the define, the same program runs
on the CPU. The Windows commands above were tested with this release; the Linux, AMD and Apple
commands are the ones the library's own build uses, but they were not run for this release.

### Check the installation

1. Run the examples that come with the package (A) or the build (C):

   ```bat
   bin\tests_device.exe        :: autodiff, layers and optimizers on the GPU; ends with "device: 270/270 checks passed"
   bin\tests_cuda.exe          :: cuBLAS matrix products against the CPU; "cuda: 29/29 checks passed"
   bin\tutorial.exe            :: prints the results quoted in this tutorial
   ```

2. Build the `hello` program from A.3 (or C). The first line names the GPU, or says
   `none (no GPU backend in use)`, and the last line says `on GPU: 1` when the GPU is used. Setting the environment variable
   `TENSORLIB_BACKEND=cpu` forces the CPU, and `CUDA_VISIBLE_DEVICES` picks the GPU.

| Problem | Fix |
|---|---|
| `Could not find a package configuration file provided by "TensorLib"` | pass `-DCMAKE_PREFIX_PATH=` the folder that holds `lib/cmake/TensorLib` |
| `Could NOT find CUDAToolkit` | install the CUDA Toolkit, or set `CUDAToolkit_ROOT` |
| `cublas64_13.dll was not found` | add `%CUDA_PATH%\bin\x64` (CUDA 13) to `PATH` |
| `LNK2038: mismatch detected for 'RuntimeLibrary'` | build your program with the default `/MD` (Release) or `/MDd` (Debug) runtime |
| `fatal error C1128: number of sections exceeded` | compile with `/bigobj` (CMake adds it) |
| `on GPU: 0` on a GPU machine | check `nvidia-smi`, the driver version (CUDA 13 needs driver 580+), and that `TENSORLIB_BACKEND` is not set |

---

## 1. Getting started

The package is header-only: there is nothing to build or link. You need a C++23 compiler
with OpenMP (GCC 12 or newer).

```cpp
#include "tensorlib.hpp"     // everything below
```

```bash
g++ -std=c++23 -O3 -fopenmp -I/path/to/Tensor my_program.cpp -o my_program
```

You can also include only the headers you need:

| Header          | Provides                                                                    |
|-----------------|-----------------------------------------------------------------------------|
| `tensor.hpp`    | `Tensor<T>` and the dtype aliases (`TensorXd`, `TensorXf`, `TensorXi`, ...), numpy indexing (`indexing.hpp`) |
| `numpy.hpp`     | `np::` functions, `np::random`, `np::fft` (`fft.hpp`), `np::linalg` (`linalg.hpp`) |
| `variable.hpp`  | `Variable` (tensor autodiff) and all differentiable functions               |
| `nn.hpp`        | `nn::Module`, the layer catalog (`nn_layers.hpp`), LLM blocks (`nn_llm.hpp`), `nn::init` |
| `optim.hpp`     | optimizers, learning-rate schedulers, gradient clipping, optimizer state save/load |
| `data.hpp`      | `data::` datasets, `DataLoader`, samplers, splits, scalers, encoders, CSV files |
| `metrics.hpp`   | `metrics::` classification, ranking and regression metrics                  |
| `train.hpp`     | `train::` seeding, early stopping, EMA weights, gradcheck, `fit()`          |
| `scalar.hpp`    | `Double`, a scalar forward-mode AD number                                   |
| `device.hpp`    | `tensorlib::cuda::DeviceTensor`: tensors in GPU memory, with autodiff, layers and optimizers |
| `tensorlib.hpp` | all of the above                                                            |
| `float32.hpp`   | the `f32::` namespace: `Variable`, `nn::` and `optim::` in float32 (see [Training in float32](#training-in-float32)) |

Make targets (`make <target> CXX=g++` to pick a compiler; the default is `g++-12`):

| Target           | What it does                                                   |
|------------------|----------------------------------------------------------------|
| `make test`      | all unit tests (see [section 18](#18-testing))                 |
| `make tutorial`  | runs every snippet from this document                          |
| `make gpt`       | trains the tiny GPT language model                             |
| `make test-device` | `DeviceTensor` tests on the CPU and the GPU emulator         |
| `make test-cuda` | NVIDIA build: checks GPU against CPU results                   |
| `make test-hip`  | AMD build: the same checks                                     |
| `make test-metal`| Apple build: the same checks                                   |
| `make gpt-cuda`  | trains the tiny GPT with matrix products on the GPU            |

Thread count follows OpenMP: `OMP_NUM_THREADS=8 ./my_program`.

### Conventions used throughout

* Shapes are `std::vector<int>`, row-major, and printed as `(2, 3)`.
* Axis 0 is the batch (sample) axis for data, layers and losses.
* Negative axes count from the end, as in numpy.
* Class labels are `std::vector<int>` for losses, and numbers stored in a `TensorXd` for
  `np::` and `metrics::` (`data::to_labels` converts).
* Reductions over all elements return a tensor of shape `(1,)`. Call `.item()` for the
  number.

---

## 2. Tensor — n-dimensional arrays

`Tensor<T>` is a dense, row-major n-d array. `TensorXd` (`Tensor<double>`) is the default
and the type that autodiff, layers and most `np::` functions use.

### Creating tensors

```cpp
TensorXd a(2, 3);                                         // 2x3 zeros
TensorXd b({1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, {2, 3});       // data + shape
TensorXd X(8, 4, 5);  X.randn(0, 1);                      // random normal
TensorXd rr(10);      rr.linspace(0, 1);                  // fill with a range
```

Other fillers: `zeros()`, `ones()`, `init_val(v)`, `randn(mean, std)`, `arange(...)`.
For anything more, use `np::` (section 3): `np::zeros`, `np::arange`, `np::eye`,
`np::random::randn`, ...

### Shape and element access

```cpp
a.at(0, 1) = 5.0;              // read / write one element
a.shape();                     // std::vector<int>{2, 3}
a.dim();                       // rank
a.vec_data();                  // the underlying std::vector<double>
a.reshape(3, 2);               // in place, no copy
b.sum().item();                // the single value of a one-element tensor (21)
```

### Arithmetic and broadcasting

Operators work element-wise and broadcast like numpy: shapes are aligned on the right, and
size-1 or missing axes are stretched.

```cpp
TensorXd c = a + b * 2.0;                 // element-wise, broadcasting
TensorXd row({10.0, 20.0, 30.0}, {3});
TensorXd d = b + row;                     // (2,3) + (3) -> (2,3)
```

Comparisons (`<`, `<=`, `==`, `>=`, `>`) return tensors of 0/1. Compound assignments
(`+=`, `-=`, `*=`, `/=`) are in place when the shapes match.

Reductions take a list of axes and a "keep dims" flag:

```cpp
b.sum();                  // all elements -> shape (1,)
b.sum({1}, true);         // (2,3) -> (2,1)
b.mean({0}, false);       // (2,3) -> (3)
// also: max, min, var, std
```

### Matrix products, batched

`&` is matrix multiplication with numpy's `matmul` rules: the last two axes are the
matrix, all leading axes are batch axes and broadcast against each other.

```cpp
TensorXd m = b & b.transpose();           // (2,3) x (3,2) -> (2,2)

TensorXd X(8, 4, 5), W(5, 3);
TensorXd Y = X & W;                       // (8,4,5) x (5,3) -> (8,4,3): W shared by the batch
TensorXd G = X.swapaxes(-1, -2) & X;      // (8,5,5): one Gram matrix per sample
```

* `(B,1,M,K) & (H,K,N) -> (B,H,M,N)`
* a 1-D operand is treated as a vector (the extra axis is dropped from the result)
* `TensorXd::matmul(a, b)` is the same as `a & b`
* `t.transpose(axes)` follows numpy: axis `i` of the result is axis `axes[i]` of `t`, so
  a `(2, 3, 4)` tensor with `transpose({2, 0, 1})` becomes `(4, 2, 3)`. With no argument it
  swaps the two axes of a matrix. (Before 0.2.1 it used the inverse permutation.)
* `TensorXd::stack({t1, t2, ...}, axis)` builds a batch from equally shaped tensors

### Copies and moves

A tensor owns its buffer. Copying copies the data. Moving, or returning from a function,
does not.

```cpp
TensorXd b2 = b;                 // deep copy
TensorXd b3 = std::move(b2);     // no copy: b3 takes the buffer
```

### dtypes

Every numpy numeric dtype has an alias:

| Alias       | Element type                | numpy dtype  |
|-------------|-----------------------------|--------------|
| `TensorXd`  | `double`                    | `float64`    |
| `TensorXf`  | `float`                     | `float32`    |
| `TensorXl`  | `std::int64_t`              | `int64`      |
| `TensorXi`  | `std::int32_t`              | `int32`      |
| `TensorXu8` | `std::uint8_t`              | `uint8` (also used for boolean masks) |
| `TensorXcd` | `std::complex<double>`      | `complex128` |
| `TensorXcf` | `std::complex<float>`       | `complex64`  |

All of them support the same `Tensor` API (arithmetic, broadcasting, reductions, `matmul`,
indexing), `np::linalg` and `np::fft`. Mixed arithmetic follows numpy's type promotion.

```cpp
TensorXi counts({1, 2, 3, 4}, {2, 2});             // int32
TensorXf halves({0.5f, 1.5f, 2.5f, 3.5f}, {2, 2}); // float32
auto promoted = counts + halves;                   // int32 + float32 -> float32, like numpy
TensorXd as_double = counts.astype<double>();      // numpy's astype
TensorXi halved = counts / 2;                      // integer division stays integer: [0 1 1 2]
using cplx = std::complex<double>;
TensorXcd z({cplx(1, 2), cplx(3, -4)}, {2});       // complex128
TensorXd mag = np::absolute(z);                    // |z| = [2.236, 5]
counts.dtype();                                    // "int32"
```

Things to know:

* Integer division truncates toward zero, as in C++ (numpy's `//` rounds down, so the two
  differ for negative numbers).
* `uint8` arithmetic wraps around, as in numpy (`250 + 250 = 244`).
* `astype` from floating to integer truncates, like numpy's `astype(int)`.
* For complex tensors use `np::real`, `np::imag`, `np::absolute`, `np::angle`, `np::conj`
  and `np::complex(re, im)`.
* `Variable`, `nn::` and most element-wise `np::` functions work on `TensorXd`. Convert
  other dtypes with `astype<double>()` first.

### Indexing

`t[{...}]` takes numpy-style indices: integers, slices, `_` (a whole axis, numpy's `:`),
`np::ellipsis` (`...`), `np::newaxis` (`None`), integer index arrays and boolean masks.

```cpp
TensorXd v = np::reshape(np::arange(24), {2, 3, 4});
TensorXd first = v[{0}];                                   // (3, 4): an integer drops the axis
TensorXd block = v[{_, np::slice(0, 2), -1}];              // (2, 2): v[:, 0:2, -1]
TensorXd strided = v[{np::ellipsis, np::slice(0, 4, 2)}];  // (2, 3, 2): v[..., ::2]
TensorXd lifted = v[{np::newaxis, 1}];                     // (1, 3, 4): v[None, 1]
TensorXd picked = v[{TensorXl({1, 0, 1}, {3})}];           // (3, 3, 4): v[[1, 0, 1]]
TensorXd big = v[{np::mask(v > 20.0)}];                    // (3,): v[v > 20] = [21 22 23]
v[{np::mask(v > 20.0)}] = 0.0;                             // v[v > 20] = 0
v[{0, _, 0}] += 100.0;                                     // v[0, :, 0] += 100
v[{0, 1, 0}].item();                                       // one element: 104
```

* `np::slice(stop)` and `np::slice(start, stop, step)` are Python's `start:stop:step`.
  Negative values count from the end.
* Several index arrays broadcast against each other, and the position of the resulting axes
  follows numpy's rules exactly (in place when the advanced indices are adjacent, first
  otherwise). `np::ix_` builds open meshes like numpy's `np.ix_`.
* Assignment and `+=`, `-=`, `*=`, `/=` through any index write into the original tensor.
* With repeated indices in an assignment, the last write wins, as in numpy.

#### Views

As in numpy, basic indices (integers, slices, `_`, `np::ellipsis`, `np::newaxis`) give a
**view**: it records an offset and strides into the tensor's memory, so it copies nothing,
its writes change the tensor, and it sees later changes to the tensor. Keep one with
`auto`; storing the result in a `TensorXd` makes a copy.

```cpp
auto row = v[{1}];               // a view of v[1]: nothing is copied
row[{0}] = -1.0;                 // writes v[1, 0, :]
v.at(1, 2, 0) = 50;              // a later change to v ...
row(2, 0);                       // ... is seen through the view: 50
auto col = row[{_, 1}];          // a view of a view: v[1, :, 1]
col *= 10.0;                     // v[1, :, 1] *= 10
TensorXd snapshot = v[{1}];      // a copy (so is row.copy())
snapshot.at(0, 0) = 123;         // v is unchanged
row + 1.0;                       // arithmetic on a view gives a new tensor
```

* A view has `shape()`, `size()`, `strides()` and `offset()` (in elements, like numpy's
  strides divided by the item size), `at(i, j, ...)` and `(i, j, ...)` for single
  elements, `item()`, `copy()`, `base()` (the tensor it looks into) and
  `np::shares_memory(t, view)`.
* `+ - * /`, comparisons, `&` (matmul) and printing work on views and return tensors.
  Functions that take a `TensorXd` accept a view and read it; for other dtypes, or a
  template function, pass `view.copy()`.
* Overlapping assignments copy first, so `x[{np::slice(1, np::kSliceNone)}] = x[{np::slice(0, -1)}]`
  shifts the values like numpy.
* Index arrays and masks (advanced indexing) give a view too, but reading it gives a copy,
  as in numpy, and assigning through it writes into the tensor. Indexing such a view
  again still writes into the tensor (numpy's `a[[0, 1]][0] = 5` writes into a temporary).
* A view refers to its tensor, like a `std::span`: it must not outlive the tensor, and
  assigning a tensor of another size to the original invalidates it (a debug build stops
  with an error). Indexing a `const` tensor or a temporary returns a copy instead.
* Views are for `Tensor`. On a `Variable`, `ag::slice` and the other autodiff functions
  return new values that carry gradients.

---

## 3. `np::` — the numpy-style API

`numpy.hpp` mirrors numpy's functions. The conventions:

* every function takes tensors by `const&` and returns a new tensor
* `axis` may be negative; `np::None` (the default) means all axes
* `keep` (numpy's `keepdims`) keeps reduced axes with size 1
* integer results (`argmax`, `argsort`, ...) are stored as `double`
* binary functions broadcast, and accept a scalar on either side

```cpp
TensorXd t = np::reshape(np::arange(12), {3, 4});           // -1 is allowed: {3, -1}
TensorXd col_mean = np::mean(t, 0);                         // (4)
TensorXd centered = np::subtract(t, col_mean);              // broadcast
TensorXd idx      = np::argmax(t, 1);                       // (3)
TensorXd soft     = np::divide(np::exp(t), np::sum(np::exp(t), 1, true));

np::random::seed(0);                                         // reproducible, also seeds Tensor::randn
TensorXd r = np::random::normal(0.0, 1.0, {1000});

TensorXd s3 = np::einsum("bij,bkj->bik", X, X);              // (8,4,4): batched X X^T
TensorXd sorted = np::sort(np::array({3, 1, 2}));
```

`np::einsum` supports numpy's subscripts: implicit and explicit output (`"ij,jk"`,
`"ij,jk->ik"`), repeated indices for traces and diagonals (`"ii"`, `"ii->i"`), broadcasting
with `...`, and any number of operands.

The full list is in [section 19](#19-reference-what-is-available).

### Fourier transforms: `np::fft`

The same names and conventions as `numpy.fft`. Every transform accepts `n` (crop or
zero-pad along the axis), `axis`/`axes`, and `norm` = `"backward"` (default), `"ortho"` or
`"forward"`. Any length works: lengths whose prime factors are all at most 31 use a
mixed-radix transform, other lengths use Bluestein's algorithm, so every size is O(n log n).
Plans are cached per thread, so repeating a length is cheaper than the first call.

```cpp
const int n = 64;
TensorXd time = np::arange(n) / (double)n;                         // one second, 64 samples
TensorXd signal = np::sin(time * (2 * M_PI * 5.0)) + np::sin(time * (2 * M_PI * 12.0)) * 0.5;
TensorXcd spectrum = np::fft::rfft(signal);                        // 33 bins
TensorXd amplitude = np::absolute(spectrum) * (2.0 / n);           // 1.0 at 5 Hz, 0.5 at 12 Hz
TensorXd freqs = np::fft::rfftfreq(n, 1.0 / n);                    // 0, 1, ..., 32 Hz
TensorXd back = np::fft::irfft(spectrum, n);                       // round trip
```

Available: `fft ifft rfft irfft hfft ihfft fft2 ifft2 rfft2 irfft2 fftn ifftn rfftn irfftn
fftfreq rfftfreq fftshift ifftshift`. Inputs may be real or complex tensors of any dtype.

---

## 4. `np::linalg` — linear algebra

`np::linalg` is the complete `numpy.linalg` module plus the `scipy.linalg` factorizations
and matrix functions. Conventions, the same as numpy:

* **Batches.** Every function accepts stacks of matrices: an input of shape `(..., M, N)` is
  a batch of `M x N` matrices, and the batch axes are kept in the result.
* **dtypes.** `float64`/`float32` results stay `float64`/`float32`, complex stays complex,
  integer inputs are computed as `float64`. Internally everything runs in double precision.
* **Scalars.** Results that numpy returns as a number for one matrix (`det`, `slogdet`,
  `cond`, `matrix_rank`, `trace`) are tensors with one value per matrix, shape `(1,)` for a
  single matrix. Call `.item()` for the number. `norm()` without an axis returns the number
  directly.
* **Errors.** Singular or non-convergent problems throw `np::linalg::LinAlgError`.
* **Results with several parts** are small structs that work with structured bindings:
  `auto [U, S, Vt] = np::linalg::svd(M);`.

### Solving systems, inverses and determinants

```cpp
TensorXd A = np::array({4, 7, 2, 6}, {2, 2});
TensorXd x = np::linalg::solve(A, np::array({1, 2}));     // [-0.8, 0.6]
double det = np::linalg::det(A).item();                    // 10: det returns one value per matrix
TensorXd Ainv = np::linalg::inv(A);
```

Use `slogdet` instead of `det` for large matrices (the determinant overflows long before
its logarithm does): `auto [sign, logabsdet] = np::linalg::slogdet(A);`.

### Decompositions

```cpp
TensorXd M = np::random::randn({5, 3});
auto [U, S, Vt] = np::linalg::svd(M);                  // thin SVD: U (5,3), S (3), Vt (3,3)
auto [Q, R] = np::linalg::qr(M);                       // Q (5,3), R (3,3)
TensorXd SPD = (M.transpose() & M) + np::eye(3);       // symmetric positive definite
auto [evals, evecs] = np::linalg::eigh(SPD);           // ascending eigenvalues, eigenvectors in columns
TensorXd L = np::linalg::cholesky(SPD);                // SPD = L L^T

TensorXd rot = np::array({0, -1, 1, 0}, {2, 2});       // a 90-degree rotation
auto [lam, vecs] = np::linalg::eig(rot);               // complex: +i and -i
```

| Function | Returns | Notes |
|----------|---------|-------|
| `svd(A, full_matrices=false, compute_uv=true)` | `{U, S, Vt}` | thin by default; `full_matrices=true` gives numpy's square `U`, `Vt`; `S` descending |
| `svdvals(A)` | `S` | singular values only |
| `qr(A, mode="reduced")` | `{Q, R}` | modes `"reduced"`, `"complete"`, `"r"` |
| `eigh(A, UPLO="L")` / `eigvalsh` | `{eigenvalues, eigenvectors}` | symmetric / Hermitian; real ascending eigenvalues |
| `eig(A)` / `eigvals` | `{eigenvalues, eigenvectors}` | general matrices; always complex |
| `cholesky(A, upper=false)` | `L` | throws `LinAlgError` if `A` is not positive definite |
| `lu(A, permute_l=false)` | `{P, L, U}` | scipy's `A = P L U`, any shape |
| `schur(A)` / `hessenberg(A)` / `polar(A)` | `{T, Q}` / `{H, Q}` / `{U, P}` | scipy conventions |

### Least squares, norms, rank and pseudo-inverse

```cpp
TensorXd xs = np::array({0, 1, 2, 3}), ys = np::array({1.1, 2.9, 5.2, 6.8});
TensorXd design = np::stack({np::ones({4}), xs}, 1);  // fit y = c0 + c1 x
auto fit = np::linalg::lstsq(design, ys);             // fit.x = [1.09, 1.94], fit.rank = 2

np::linalg::norm(M);                     // Frobenius norm, a double
np::linalg::norm(M, 2);                  // largest singular value
np::linalg::cond(M).item();              // condition number
np::linalg::matrix_rank(M).item();       // 3
np::linalg::pinv(M);                     // Moore-Penrose pseudo-inverse
```

`norm(x, ord, axis, keepdims)` and `cond(A, ord)` take numpy's `ord`: a number (`1`, `2`,
`np::linalg::inf`, `-inf`, `0`, any `p`), `"fro"` or `"nuc"`. `vector_norm` and
`matrix_norm` are the explicit versions.

### Factor once, solve many times

```cpp
auto lu = np::linalg::lu_factor(SPD);                  // factor once ...
TensorXd x1 = np::linalg::lu_solve(lu, np::array({1, 0, 0}));   // ... solve many times
```

`cho_factor`/`cho_solve` do the same with a Cholesky factor, and `solve_triangular` solves
with a triangular matrix directly.

### Matrix functions

```cpp
TensorXd E = np::linalg::expm(np::array({0, 1, -1, 0}, {2, 2}));   // [[cos 1, sin 1], [-sin 1, cos 1]]
TensorXd root = np::linalg::sqrtm(SPD);                             // root & root == SPD
```

Also `logm`, `fractional_matrix_power`, `cosm`, `sinm`, `tanm`, `coshm`, `sinhm`, `tanhm`,
and `matrix_power(A, k)` (negative `k` inverts).

### Batches and errors

```cpp
TensorXd As = np::random::randn({10, 3, 3}), bs = np::random::randn({10, 3, 1});
TensorXd xsol = np::linalg::solve(As, bs);             // ten 3x3 systems at once: (10, 3, 1)
TensorXd dets = np::linalg::det(As);                   // (10,)

try {
    np::linalg::inv(np::array({1, 2, 2, 4}, {2, 2}));
} catch (const np::linalg::LinAlgError & e) {
    printf("LinAlgError: %s\n", e.what());             // "inv: singular matrix"
}
```

`solve` follows numpy 2.0: `b` is a vector only when it is 1-D. A batch of right-hand-side
vectors must therefore have a trailing axis of size 1, `(10, 3, 1)` above. A `(10, 3)`
`b` is read as one `10 x 3` matrix and does not fit the `3 x 3` systems.

---

## 5. Variable — automatic differentiation

`Variable` is the package's autodiff type. It wraps a `TensorXd` and records each operation
applied to it. Calling `backward()` on a scalar result computes the gradient with respect
to every `Variable` created with `requires_grad = true`, in a single backward pass
(reverse mode, that is, backpropagation).

```cpp
Variable w(np::array({1.0, -2.0, 3.0}), true);   // requires_grad = true: a parameter
Variable xin(np::array({0.5, 0.1, -0.3}));       // a constant input
Variable y = sum(tanh(w * xin) + square(w));      // build any expression
y.backward();                                     // fills w.grad()
TensorXd g = w.grad();                            // dy/dw, same shape as w
```

Functions such as `tanh`, `matmul`, `relu`, `cross_entropy` live in namespace `ag`. They
are found automatically when the argument is a `Variable` (argument-dependent lookup), so
`relu(x)` just works. You can also write `ag::relu(x)`.

### Key operations

| Need                       | Use                                                       |
|----------------------------|-----------------------------------------------------------|
| value / gradient           | `v.value()`, `v.grad()`, `v.has_grad()`                   |
| reset gradient             | `v.zero_grad()` (gradients accumulate across `backward`)  |
| non-scalar output          | `v.backward(seed_tensor)`                                 |
| backward twice on one graph | `loss.backward(true)` (retain graph)                     |
| stop gradient              | `v.detach()`                                              |
| no graph at all (inference, parameter updates) | `{ NoGrad guard; ... }`           |
| reproducible randomness    | `ag::manual_seed(n)` (initialization, dropout, shuffling) |

A seed gives the same numbers with every compiler. Since 0.2.1 the library draws its random
values with its own uniform, normal, integer and shuffle routines on top of
`std::mt19937_64`, which the C++ standard fully specifies. It no longer uses the
`std::*_distribution` classes, whose output differs between GCC, Clang and MSVC. This applies
to `ag::manual_seed`, `np::random::seed` (which also seeds `Tensor::randn`), `nn::init`,
dropout, the `data::` samplers and loaders, and `nn::sample_token`. Normal draws go through
`log`, `sqrt` and `cos`, so two compilers can still differ in the last bit.

```cpp
{
    NoGrad no_grad;                 // nothing inside is recorded
    Variable zz = w * 2.0;          // zz.requires_grad() == false
}
```

### Broadcasting and shapes

Every operation broadcasts like `TensorXd`. The gradient of a broadcast input is summed
back to that input's shape automatically: adding a `(D)` bias to a `(N, D)` activation
gives the bias a `(D)` gradient.

### Memory

The graph is reference counted, and it frees memory the way PyTorch does:

* A gradient rule keeps only the values it needs. `tanh` keeps its output, `x * w` keeps
  its two inputs, `x + b` keeps nothing. They are read in place at `backward()` time, not
  copied.
* An intermediate value that no `Variable` refers to and no rule needs is freed as soon as
  the forward pass is done with it.
* `backward()` frees each node's saved values right after using them, unless you pass
  `retain_graph = true`.
* Inside `NoGrad` no graph is built, so inference uses no extra memory.

Because rules read their inputs in place, changing a value that a recorded op used (for
example an optimizer step) between the forward pass and `backward()` changes the gradients.
Call `backward()` before you update the parameters. PyTorch raises an error in this case;
Tensor does not detect it.

### Writing your own differentiable op

`ag::make_op(name, value, parents, backward_fn)` records a node. `backward_fn` receives
the output gradient and returns one gradient per parent. Return them with `ag::grads(...)`,
which moves each one into the result (a braced list, `return { ga, gb };`, copies them):

```cpp
Variable cube(const Variable & a) {
    TensorXd x = a.value();
    TensorXd y = np::power(x, 3.0);
    return ag::make_op("cube", y, {a}, [x](const TensorXd & g) {
        return ag::grads(np::multiply(g, np::multiply(np::square(x), 3.0)));   // 3x^2 * g
    });
}
```

Check a new op with `train::gradcheck` ([section 13](#13-train--training-utilities)),
which compares your backward pass with finite differences.

### Available functions

* **arithmetic**: `+ - * /` (with tensors or scalars), unary `-`, `pow`, `maximum`, `minimum`
* **element-wise**: `exp log log1p expm1 sqrt rsqrt reciprocal square abs sin cos tanh sigmoid clamp`
* **activations**: `relu relu6 leaky_relu prelu elu selu celu gelu gelu_tanh silu/swish mish softplus softsign logsigmoid hardtanh hardsigmoid hardswish tanhshrink softshrink hardshrink threshold softmax log_softmax softmin`
* **reductions** (axes, keepdim): `sum mean max min var stddev logsumexp`
* **shape / indexing**: `reshape flatten squeeze unsqueeze swapaxes mT slice concat chunk stack embedding masked_fill where`
* **linear algebra**: `matmul` (batched, broadcasting)
* **convolution**: `conv2d` (stride, padding, dilation), `im2col`, `max_pool2d`, `avg_pool2d`
* **normalization**: `layer_norm rms_norm normalize cosine_similarity`, `dropout`
* **losses**: see [section 9](#9-loss-functions)

---

## 6. Double — scalar forward-mode AD

`Double` (from `scalar.hpp`) is a single number that carries its derivative with respect to
every "leaf" variable (forward mode). It suits small scalar problems, such as checking a
formula's derivative or a handful of parameters. For tensors and neural networks, use
`Variable`.

```cpp
Double s = 0.7, q = 1.3;
s.set_variable(true); q.set_variable(true);       // the leaves
Double f = VariableMath::gelu(s) * pow(q, s) + VariableMath::Loss::mse({s, q}, {1.0, 1.0});
f.val();       // value
f.grad(s);     // df/ds
f.grad(q);     // df/dq
```

`grad(v)` needs a leaf. Passing a constant or the result of an operation throws
`std::invalid_argument`; check with `v.is_leaf()`. A value with `no_grad` set, from the
`Double(value, true)` constructor or `set_no_grad(true)`, acts as a constant in every
operation that uses it. `set_grad(vector)` sets a tangent by hand, which makes any value a
variable. Each value stores one derivative per leaf created so far, so the cost grows with
the number of leaves. That is fine for tens of leaves; for more, use `Variable`.

It supports every operator and math function (`exp`, `log1p`, `tanh`, `erf`, `atan2`,
`hypot`, ...), every activation (`relu`, `gelu`, `mish`, `softplus`, ...), the vector
helpers `dot`, `softmax`, `log_softmax`, `logsumexp`, `norm` and `cosine_similarity`, and
the losses in `VariableMath::Loss` (`mse`, `huber`, `cross_entropy`, `focal`, ...).

---

## 7. `nn::` — layers and models

### Defining a model

Subclass `nn::Module`, hold layers as members, register them, and override `forward`:

```cpp
struct MLP : nn::Module {
    nn::Linear fc1{2, 16}, fc2{16, 2};
    MLP() { register_module("fc1", fc1); register_module("fc2", fc2); }
    Variable forward(const Variable & x) override { return fc2(relu(fc1(x))); }
};

MLP net;
Variable logits = net(Variable(inputs));     // operator() calls forward
```

`register_parameter(name, tensor)` adds a trainable tensor of your own, and
`register_buffer(name, tensor)` a non-trainable one that is still saved in checkpoints
(running statistics, for example). Modules are not copyable: hold them as members or as
`std::shared_ptr` (`nn::make<T>(args...)`).

### Without writing a class

```cpp
nn::Sequential cnn;
cnn.add<nn::Conv2d>(1, 8, 3, 1, 1)    // in, out, kernel, stride, padding
   .add<nn::BatchNorm2d>(8)
   .add<nn::ReLU>()
   .add<nn::MaxPool2d>(2)
   .add<nn::Flatten>()
   .add<nn::Linear>(8 * 4 * 4, 10);
```

### Training a model

```cpp
// learn XOR
TensorXd XX = np::array({0, 0, 0, 1, 1, 0, 1, 1}, {4, 2});
std::vector<int> yy = {0, 1, 1, 0};
optim::Adam opt(net.parameters(), 0.05);
for (int epoch = 0 ; epoch < 200 ; epoch++) {
    opt.zero_grad();
    Variable loss = cross_entropy(net(Variable(XX)), yy);
    loss.backward();
    opt.step();
}
TensorXd pred = np::argmax(net(Variable(XX)).value(), 1);   // 0 1 1 0
```

For real data, [sections 11 to 14](#11-data--datasets-loaders-and-preprocessing) add
mini-batches, validation, early stopping and the `train::fit` loop.

### Module utilities

| Method                         | Purpose                                              |
|--------------------------------|------------------------------------------------------|
| `parameters()`                 | every trainable `Variable`, sub-modules included     |
| `named_parameters()`           | `{"fc1.weight", Variable}` pairs                     |
| `named_modules()`              | every sub-module with its dotted name                |
| `num_parameters()`             | total number of scalars                              |
| `train()` / `eval()` / `is_training()` | switches Dropout and BatchNorm behavior      |
| `zero_grad()`                  | clears all parameter gradients                       |
| `save(path)` / `load(path)`    | binary checkpoint (parameters and buffers); errors throw |
| `state_dict()`                 | names and pointers to all tensors                    |
| `load_state_dict(map, strict)` | copies tensors in by name; returns the missing and unexpected keys |
| `named_buffers()`, `buffers()` | non-trainable tensors (BatchNorm's running statistics) |
| `children()`, `named_children()`, `modules()` | direct sub-modules; all modules, this one first |
| `get_submodule("0.fc")`, `get_parameter("0.fc.weight")`, `get_buffer(...)` | look up by dotted name |
| `apply(fn)`                    | calls `fn(module)` on every sub-module, then on this one |
| `requires_grad_(false)`        | freezes every parameter                              |
| `name()`                       | the class name, e.g. `"Linear"`                      |

```cpp
net.save("mlp.ckpt");
MLP net2; net2.load("mlp.ckpt");        // net2 now computes exactly what net computes
```

### The layer catalog

Names, arguments and defaults follow PyTorch's `torch.nn`.

| Category       | Layers                                                                         |
|----------------|--------------------------------------------------------------------------------|
| Containers     | `Sequential`, `ModuleList`, `ModuleDict`, `ParameterList`, `ParameterDict`      |
| Linear         | `Linear(in, out, bias)`, `Bilinear`, `LazyLinear`, `Identity`, `Flatten`, `Unflatten`, `Lambda(fn)` |
| Convolution    | `Conv1d/2d/3d(in, out, kernel, stride, padding, dilation, groups, bias)`, `ConvTranspose1d/2d/3d`, `Lazy*` variants, `Fold`, `Unfold` |
| Pooling        | `MaxPool1d/2d/3d`, `MaxUnpool1d/2d/3d`, `AvgPool1d/2d/3d`, `LPPool1d/2d/3d`, `AdaptiveMaxPool1d/2d/3d`, `AdaptiveAvgPool1d/2d/3d`, `FractionalMaxPool2d/3d`, `GlobalAvgPool2d` |
| Padding        | `ReflectionPad`, `ReplicationPad`, `ZeroPad`, `ConstantPad`, `CircularPad` (1d/2d/3d) |
| Normalization  | `BatchNorm1d/2d/3d`, `SyncBatchNorm`, `LayerNorm`, `RMSNorm`, `GroupNorm`, `InstanceNorm1d/2d/3d`, `LocalResponseNorm`, `CrossMapLRN2d`, `Lazy*` variants |
| Dropout        | `Dropout(p)`, `Dropout1d/2d/3d`, `AlphaDropout`, `FeatureAlphaDropout`          |
| Embedding      | `Embedding(num, dim)` (input: integer indices of any shape), `EmbeddingBag`     |
| Recurrent      | `RNN`, `LSTM` (with `proj_size`), `GRU`: multi-layer, bidirectional, dropout, initial state; `RNNCell`, `LSTMCell`, `GRUCell` |
| Attention      | `MultiheadAttention(dim, heads, causal)`, `scaled_dot_product_attention`, `causal_mask` |
| Transformer    | `Transformer`, `TransformerEncoder/Decoder`, `TransformerEncoderLayer/DecoderLayer`, `FeedForward`, `TransformerBlock` |
| Vision         | `PixelShuffle`, `PixelUnshuffle`, `Upsample`, `UpsamplingNearest2d`, `UpsamplingBilinear2d`, `ChannelShuffle` |
| Distance       | `CosineSimilarity`, `PairwiseDistance`                                          |
| Activations    | `ReLU ReLU6 LeakyReLU PReLU RReLU ELU SELU CELU GELU GELUTanh SiLU Swish Mish Sigmoid Tanh Softplus Softsign Hardtanh Hardsigmoid Hardswish LogSigmoid Tanhshrink Softshrink Hardshrink Threshold GLU Softmax LogSoftmax Softmin Softmax2d AdaptiveLogSoftmaxWithLoss` |
| Losses         | every `torch.nn` loss as a module (`CrossEntropyLoss`, `MSELoss`, `CTCLoss`, ...), with `reduction = "mean" / "sum" / "none"` |
| LLM blocks     | see [section 8](#8-language-model-building-blocks)                              |

`nn::utils::` has `freeze`/`unfreeze`, `summary`, gradient clipping, Conv/Linear +
BatchNorm fusion, `weight_norm`, `spectral_norm`, `parameters_to_vector`/
`vector_to_parameters`, packed sequences, parametrizations and `functional_call`
(see [Hooks](#hooks) and the sections after it).

Shape conventions follow PyTorch, with two differences:
* `Linear` maps `(..., in)` to `(..., out)`, and stores its weight as `(in, out)` (PyTorch
  stores `(out, in)`).
* Sequences are batch-first everywhere, `(N, T, features)`.
* Convolutions are NCHW.
* Attention masks use 1 (or `true`) for "blocked". A `key_padding_mask` `(N, S)` uses 1 for
  padding.

### Recurrent layers

```cpp
nn::LSTM lstm(8, 32, 2, true);                             // input 8, hidden 32, 2 layers, bidirectional
Variable seq(np::random::randn({4, 10, 8}));               // (N, T, features)
Variable out = lstm(seq);                                  // (4, 10, 64): both directions concatenated
lstm.h_n;                                                  // final hidden states: (layers * 2, N, hidden)
```

`lstm.forward(x, h0, c0)` starts from a given state, and `lstm.c_n` holds the final cell
states. `GRU` and `RNN` work the same way (without the cell state).

### Transformers

```cpp
nn::TransformerEncoderLayer enc(32, 4, 64, 0.0);           // d_model, heads, feed-forward size, dropout
Variable tokens(np::random::randn({2, 6, 32}));
TensorXd pad = np::zeros({2, 6}); pad.at(1, 5) = 1.0;      // 1 = padding (the last token of sample 1)
Variable encoded = enc.forward(tokens, nullptr, &pad);     // (2, 6, 32)
```

`forward(src, src_mask, src_key_padding_mask, is_causal)` takes the masks as pointers
(`nullptr` = none). `TransformerEncoderLayer` accepts `activation` (`"relu"`, `"gelu"`),
`layer_norm_eps` and `norm_first` (pre-norm) like PyTorch.

### Containers, freezing and a summary

```cpp
nn::ModuleList heads;
for (int i = 0 ; i < 3 ; i++) heads.emplace<nn::Linear>(32, 4);
nn::utils::freeze(heads[0]);                              // requires_grad = false for head 0
printf("%s", nn::utils::summary(cnn).c_str());
```

`summary` prints one line per parameter:

```
Parameter                                   Shape            Count
0.weight                                    (8, 1, 3, 3)     72
0.bias                                      (8)              8
...
Total parameters: 1386, trainable: 1386
```

Optimizers skip frozen parameters, which is how you fine-tune part of a model.

### Initialization

Layers start with PyTorch's default initialization. `nn::init::` has the rest of
`torch.nn.init`. The functions ending in `_` overwrite a parameter in place:

```cpp
nn::Linear layer(64, 64);
nn::init::orthogonal_(layer.weight);                      // W^T W = I
nn::init::zeros_(*layer.bias);       // bias is optional, so a pointer
nn::Conv2d conv(16, 32, 3);
nn::init::kaiming_normal_(conv.weight, 0.0, "fan_out", "relu");   // He initialization for ReLU networks
auto [fan_in, fan_out] = nn::init::calculate_fan_in_and_fan_out(conv.weight.value().shape());   // 144, 288

// every weight matrix of a model
for (auto & [name, p] : cnn.named_parameters())
    if (name.ends_with("weight") && p.value().dim() > 1) nn::init::xavier_uniform_(p);
```

| Function | Fills with |
|----------|------------|
| `uniform_(p, a, b)`, `normal_(p, mean, std)`, `constant_`, `zeros_`, `ones_` | the obvious |
| `xavier_uniform_(p, gain)`, `xavier_normal_` | Glorot: variance `2 / (fan_in + fan_out)` |
| `kaiming_uniform_(p, a, mode, nonlinearity)`, `kaiming_normal_` | He: variance `gain² / fan`, `mode` = `"fan_in"` or `"fan_out"` |
| `orthogonal_(p, gain)` | a (semi-)orthogonal matrix |
| `trunc_normal_(p, mean, std, a, b)` | normal, truncated to `[a, b]` (ViT, BERT) |
| `eye_(p)`, `dirac_(p, groups)` | identity matrix; identity convolution |
| `sparse_(p, sparsity, std)` | a fraction `sparsity` of each column set to 0 |
| `calculate_gain(nonlinearity, param)` | PyTorch's gain table (`relu` √2, `tanh` 5/3, `selu` 3/4, ...) |

Fans follow PyTorch: for a 2-D weight in this package's `(in, out)` layout, `fan_in = in`
and `fan_out = out`; for a convolution weight `(out, in/groups, *kernel)`,
`fan_in = in/groups × kernel size` and `fan_out = out × kernel size`. The same functions
without the `_` (for example `nn::init::orthogonal({64, 64})`) return a new `TensorXd` of the
given shape; the Xavier and Kaiming ones take the fans as arguments
(`nn::init::xavier_uniform(shape, fan_in, fan_out)`).
Seed everything with `ag::manual_seed(n)` or `train::set_seed(n)`.
`nn::utils::skip_init<nn::Linear>(1024, 1024)` builds a layer without the random fill
(all zeros), for when you overwrite the weights anyway.

### Hooks

A hook is a function the module calls around `forward`, as in PyTorch. Every register
function returns a handle; `handle.remove()` takes the hook off again.

```cpp
nn::Linear fc(4, 2);
// before forward: may return a replacement input (or nothing)
auto h1 = fc.register_forward_pre_hook([](nn::Module &, const Variable & x) { return x * 0.5; });
// after forward: may return a replacement output
auto h2 = fc.register_forward_hook([](nn::Module & m, const Variable & in, const Variable & out) {
    printf("%s: output (%d, %d)\n", m.name().c_str(), out.shape()[0], out.shape()[1]);
});
// during backward: grad_output arrives first, then grad_input with grad_output
fc.register_full_backward_pre_hook([](nn::Module &, const TensorXd & grad_out) { return grad_out; });
fc.register_full_backward_hook([](nn::Module &, const TensorXd & grad_in, const TensorXd & grad_out) {
    printf("grad_input norm %.3f\n", np::linalg::norm(grad_in));
});
Variable x(np::random::randn({3, 4}), true);
ag::sum(fc(x)).backward();
h1.remove(); h2.remove();
```

* A hook may return nothing (`void`) to only look, or a value to replace the input,
  output or gradient. Pass `true` as the second argument to put it before the others.
* `grad_input` is the gradient with respect to the module's input. It is empty when
  the input does not require a gradient. Returning a tensor from a full backward hook
  replaces it; parameter gradients are not affected.
* Global hooks run on every module, before the module's own:
  `nn::register_module_forward_pre_hook`, `register_module_forward_hook`,
  `register_module_full_backward_pre_hook`, `register_module_full_backward_hook`, and
  `register_module_parameter_registration_hook`, `..._buffer_registration_hook`,
  `..._module_registration_hook`, which see each tensor or sub-module as a module
  registers it.

```cpp
// print every layer's output shape while a model runs
auto shapes = nn::register_module_forward_hook([](nn::Module & m, const Variable &, const Variable & out) {
    printf("%-10s -> %d values per sample\n", m.name().c_str(), (int)(out.value().vec_data().size() / out.shape()[0]));
});
cnn(img);
shapes.remove();
```

### Variable-length sequences

A batch of sequences of different lengths is padded to the longest one. Packing it tells
`RNN`, `LSTM` and `GRU` where each sequence ends, so padding never reaches the hidden
state and `h_n` holds each sequence's state at its own last step. The functions match
`torch.nn.utils.rnn` (batch-first by default here).

```cpp
namespace R = nn::utils::rnn;
std::vector<Variable> sentences = { Variable(np::random::randn({5, 8})),   // (T_i, features)
                                    Variable(np::random::randn({2, 8})),
                                    Variable(np::random::randn({4, 8})) };
Variable padded = R::pad_sequence(sentences);                 // (3, 5, 8), zeros after each end
std::vector<long> lengths = { 5, 2, 4 };
R::PackedSequence packed = R::pack_padded_sequence(padded, lengths, true, false);   // batch_first, enforce_sorted
nn::GRU gru(8, 16, 1, true);
R::PackedSequence out_packed = gru(packed);
auto [out, out_lengths] = R::pad_packed_sequence(out_packed);   // (3, 5, 32), zero after each end
// gru.h_n: (2, 3, 16), the state at step 5, 2 and 4 of each sequence
```

* `pack_sequence(list)` packs a list directly; `unpack_sequence(packed)` and
  `unpad_sequence(padded, lengths)` turn the results back into a list.
* `pad_sequence(list, batch_first, padding_value, padding_side)` pads on the `"right"`
  (default) or `"left"`.
* `pad_packed_sequence(packed, batch_first, padding_value, total_length)` returns the
  padded tensor and the lengths in the original batch order.
* `lstm.forward_lengths(padded, lengths)` does the same masking without packing.
* Gradients flow back through packing and padding to the valid steps only.

### Parametrizations

A parametrization computes a weight from another stored tensor, so an optimizer can
train the stored tensor while the layer always sees, for example, an orthogonal or a
normalized weight. `nn::utils::parametrizations::` has PyTorch's three:

```cpp
namespace PZ = nn::utils::parametrizations;
nn::Linear rot(6, 6);
PZ::orthogonal(rot);                 // weight stays orthogonal while training
nn::Linear sn(32, 16);
PZ::spectral_norm(sn);               // largest singular value of weight = 1
nn::Conv2d wn(3, 8, 3);
PZ::weight_norm(wn);                 // weight = g * v / ||v||, g and v trained
```

* `orthogonal(m, name, map, use_trivialization)`: `map` is `"matrix_exp"`, `"cayley"` or
  `"householder"` (default: `matrix_exp` for square weights, `householder` otherwise).
* `spectral_norm(m, name, n_power_iterations, eps, dim)` runs one power iteration per
  call in training mode, none in eval mode.
* The stored tensor is the parameter `"parametrizations.weight.original"` (or
  `original0`, `original1`, ... for `weight_norm`), and `state_dict` uses PyTorch's keys.

Any module can be a parametrization:

```cpp
struct Symmetric : nn::Module {               // W = upper triangle of X, mirrored
    Variable forward(const Variable & X) override {
        const int n = X.shape()[0];
        Variable upper(np::triu(np::ones({n, n}))), strict(np::triu(np::ones({n, n}), 1));
        return X * upper + ag::swapaxes(X * strict, 0, 1);
    }
};
nn::Linear sym(5, 5);
nn::utils::parametrize::register_parametrization(sym, "weight", std::make_shared<Symmetric>());
```

* The weight is recomputed every time the module is called. After an optimizer step,
  `nn::utils::parametrize::refresh(m)` recomputes it if you read `m.weight` directly.
* Inside a `nn::utils::parametrize::cached c;` scope it is computed once and reused (for
  example by a loop that calls the layer many times).
* Derive from `nn::utils::parametrize::Parametrization` to give `right_inverse(W)`
  (turns the current weight into the stored value when registering) or several stored
  tensors.
* `remove_parametrizations(m, "weight", leave_parametrized)` turns the weight back into a
  plain parameter, keeping its current value or the stored one.
* Also: `is_parametrized`, `parametrizations_of`, `transfer_parametrizations_and_params`,
  `type_before_parametrizations`.

The older hook-based `nn::utils::weight_norm` and `spectral_norm` stay available, with
`remove_weight_norm` and `remove_spectral_norm`.

### Gradient clipping and inference fusion

```cpp
// after backward, before the optimizer step
double total = nn::utils::clip_grad_norm_(net.parameters(), 1.0);        // L2; returns the norm before clipping
nn::utils::clip_grad_norm_(net.parameters(), 1.0, INFINITY);             // or any p, or infinity
nn::utils::clip_grad_value_(net.parameters(), 0.5);                       // each entry to [-0.5, 0.5]
```

`get_total_norm(grads, p)` and `clip_grads_with_norm_(params, max_norm, total)` split
the two steps, and `error_if_nonfinite = true` throws on a NaN or infinite norm.

For inference, a BatchNorm after a convolution or a linear layer can be folded into it.
Both layers must be in eval mode:

```cpp
nn::Conv2d c(3, 16, 3, 1, 1);
nn::BatchNorm2d b(16);
c.eval(); b.eval();
nn::utils::fuse_conv_bn_eval(c, b);          // c now computes b(c(x)); a bias is added if c had none
// ConvTranspose: fuse_conv_bn_eval(ct, bn, true); Linear: fuse_linear_bn_eval(lin, bn)
```

`fuse_conv_bn_weights` and `fuse_linear_bn_weights` return the fused tensors without
changing a layer.

### Calling a model with other parameters

```cpp
// run net with replacement tensors (by name); net's own tensors are untouched
Variable W(np::random::randn({16, 2}), true);
Variable y = nn::utils::stateless::functional_call(net, {{"fc2.weight", W}}, Variable(XX));
```

Gradients go to the tensors you pass, which is how meta-learning (MAML) or an
ensemble shares one model definition. Buffers can be replaced the same way.

`nn::DataParallel(model)` and `nn::DistributedDataParallel(model)` wrap a model with
PyTorch's interface (the state dict keys start with `"module."`). This package runs them
in one process: the model itself is already parallel on the CPU threads and on one GPU.

### Training in float32

`Variable`, the `nn::` layers and the `optim::` optimizers compute in float64. Include
`float32.hpp` to get the same API in float32 under the namespace `f32`: every tensor in it
is a `TensorXf`, so weights, activations, gradients and optimizer state are all float32.

```cpp
#include "float32.hpp"

f32::nn::Sequential m32;                                   // float32 weights
m32.add(std::make_shared<f32::nn::Linear>(2, 16));
m32.add(std::make_shared<f32::nn::ReLU>());
m32.add(std::make_shared<f32::nn::Linear>(16, 2));
f32::optim::Adam opt(m32.parameters(), 0.01f);
TensorXf X32 = XX.astype<float>();                         // float32 inputs

for (int step = 0 ; step < 200 ; step++) {
    opt.zero_grad();
    f32::Variable loss = f32::ag::cross_entropy(m32(f32::Variable(X32)), yy);
    loss.backward();                                       // float32 gradients
    opt.step();
}                                                          // loss 0.724 -> 0.009

nn::Sequential m64;                                        // the same model in float64
m64.add(std::make_shared<nn::Linear>(2, 16));
m64.add(std::make_shared<nn::ReLU>());
m64.add(std::make_shared<nn::Linear>(16, 2));
nn::utils::copy_parameters(m64, m32);                      // float32 -> float64, by name

m32.save("model.ckpt");                                    // checkpoints are stored as float64,
m64.load("model.ckpt");                                    // so either precision loads them
```

* `f32` holds everything from `ag::` (with `f32::Variable`), the functional ops,
  `nn::` (with `nn::init`, `nn::utils` and the LLM blocks) and `optim::`. It is the same
  source compiled a second time with `float`, so every name matches the float64 package.
* The two precisions don't mix in one graph: convert with `astype<float>()` or
  `astype<double>()`. `f32::Variable` also accepts a `TensorXd` and converts it.
* `NoGrad`, the random generator (`ag::manual_seed`) and `nn::init::skip_init` are shared,
  so one seed makes the float32 and float64 models start from the same draws.
* `nn::utils::copy_parameters(dst, src)` copies every parameter and buffer by name in
  either direction. Lazy layers get their shapes at their first call, so call them once
  before copying.
* float32 halves the memory and makes matrix products faster (a 512×512 product with its
  backward pass takes about 60% of the float64 time on 4 cores). Use float64 when you
  need the precision, for example in gradient checks.
* `float32.hpp` is separate from `tensorlib.hpp` because it doubles the compile time.

`tests_float32.cpp` runs every layer, loss and optimizer in both precisions from the same
weights and checks that the float32 values and gradients match float64 to about 1e-4.

---

## 8. Language-model building blocks

`nn_llm.hpp` (included by `nn.hpp`) has the pieces of modern decoder-only language models,
all batch-first (tokens `(N, T)`, hidden states `(N, T, dim)`):

| Block | What it is |
|-------|------------|
| `RotaryEmbedding` | rotary position embedding (RoPE), rotate-half convention |
| `alibi_bias` | ALiBi attention biases |
| `SinusoidalPositionalEncoding`, `LearnedPositionalEmbedding` | absolute positions (original Transformer, GPT-2) |
| `GroupedQueryAttention` | multi-head, grouped-query and multi-query attention with RoPE, causal and sliding-window masks, ALiBi and a `KVCache` |
| `GatedFeedForward`, `SwiGLU`, `GeGLU` | gated feed-forward layers (LLaMA, Mistral) |
| `MixtureOfExperts` | top-k routed experts with a load-balancing loss (Mixtral) |
| `LoRALinear` | a frozen `Linear` plus a trainable low-rank update, mergeable |
| `DecoderBlock` | pre-norm block: RMSNorm → attention → RMSNorm → MLP or MoE |
| `LlamaModel` | the full model with `loss()` and `generate()` |
| `sample_token` | temperature, top-k and top-p (nucleus) sampling |

### A tiny LLaMA

```cpp
nn::LlamaConfig cfg;
cfg.vocab_size = 16; cfg.dim = 32; cfg.n_layers = 2; cfg.n_heads = 4; cfg.n_kv_heads = 2; cfg.max_seq_len = 64;
ag::manual_seed(0);
nn::LlamaModel llm(cfg);                                  // RMSNorm, RoPE, grouped-query attention, SwiGLU
optim::AdamW llm_opt(llm.parameters(), 1e-2);
std::vector<double> pattern; for (int i = 0 ; i < 26 ; i++) pattern.push_back("1234560"[i % 7] - '0');
TensorXd batch(std::vector<double>(pattern), {2, 13});   // two sequences of 13 tokens
for (int step = 0 ; step < 100 ; step++) {
    Variable loss = llm.loss(batch);                      // next-token cross entropy
    llm_opt.zero_grad(); loss.backward(); llm_opt.step();
}
std::vector<int> generated = llm.generate({1, 2, 3}, 8, 0.0);   // greedy decoding with a KV cache
```

The loss falls from 2.77 (about ln 16) to 0.0015, and the model continues `1 2 3` with
`4 5 6 0 1 2 3 4`.

* `LlamaConfig` fields: `vocab_size`, `dim`, `n_layers`, `n_heads`, `n_kv_heads` (fewer than
  `n_heads` = grouped-query attention, 1 = multi-query), `hidden_dim` (default ⅔ × 4 × dim),
  `max_seq_len`, `rope_base`, `norm_eps`, `dropout`, `tie_embeddings`, `num_experts` (more
  than 0 turns the feed-forward layers into a mixture of experts), `experts_top_k` and
  `sliding_window`.
* `loss(tokens)` takes `(N, T + 1)` tokens and predicts `tokens[:, 1:]` from
  `tokens[:, :-1]`. With experts, it adds the load-balancing loss.
* `generate(prompt, max_new_tokens, temperature, top_k, top_p, use_cache, gen)`: a
  temperature of 0 is greedy decoding. With `use_cache` (the default) each step processes
  only the new token.
* `logits(tokens, caches, start_pos)` gives the raw `(N, T, vocab)` scores.

### Attention and adapters on their own

```cpp
nn::GroupedQueryAttention gqa(32, 8, 2);                  // 8 query heads share 2 key/value heads
Variable hid(np::random::randn({2, 5, 32}));
nn::LoRALinear adapter(32, 32, 4);                        // frozen Linear + trainable rank-4 update
Variable before = adapter(hid);
adapter.merge();                                          // fold the adapter into the weight for inference
```

`GroupedQueryAttention(dim, heads, kv_heads, use_rope, max_seq_len, rope_base, causal,
dropout, sliding_window, bias, alibi)` maps `(N, T, dim)` to `(N, T, dim)`.
`LoRALinear(in, out, rank, alpha, dropout, bias)` freezes its base layer, so only the
`rank × (in + out)` adapter weights train; after `merge()` the output is unchanged and the
extra matrix product disappears.

For a complete character-level model written from the smaller pieces, see
[section 15](#15-worked-example-a-tiny-gpt).

---

## 9. Loss functions

All losses return a scalar `Variable` (mean reduction unless noted). Class labels are a
`std::vector<int>`.

| Task                    | Loss                                                                 |
|-------------------------|----------------------------------------------------------------------|
| Regression              | `mse_loss`, `l1_loss`, `huber_loss(δ)`, `smooth_l1_loss(β)`, `log_cosh_loss` |
| Multi-class             | `cross_entropy(logits, labels[, label_smoothing])`, `nll_loss(log_probs, labels)`, `soft_cross_entropy(logits, probs)`, `multi_margin_loss` |
| Binary / multi-label    | `binary_cross_entropy(prob, target)`, `bce_with_logits`, `focal_loss(γ, α)`, `multilabel_soft_margin_loss`, `soft_margin_loss` |
| Margin / SVM            | `hinge_loss`, `squared_hinge_loss`, `hinge_embedding_loss`           |
| Distributions           | `kl_div(log_pred, target)`, `poisson_nll_loss`, `gaussian_nll_loss`  |
| Metric learning         | `cosine_embedding_loss`, `margin_ranking_loss`, `triplet_margin_loss` |
| Segmentation            | `dice_loss`                                                          |
| Sequences               | `nn::CTCLoss` (module)                                               |

`cross_entropy` is fused: it computes the gradient `softmax − onehot` directly, so it is
fast and numerically stable. Every loss is also available as a module (`nn::MSELoss`,
`nn::CrossEntropyLoss`, ...) with PyTorch's `reduction` argument.

---

## 10. `optim::` — optimizers, schedules and checkpoints

```cpp
optim::AdamW opt(model.parameters(), 3e-4, 0.9, 0.999, 1e-8, 0.01);  // lr, β1, β2, eps, weight decay
optim::WarmupCosineLR sched(opt, 100, 5000);                          // warm-up steps, total steps

for (int step = 0 ; step < 5000 ; step++) {
    opt.zero_grad();
    Variable loss = ...;
    loss.backward();
    optim::clip_grad_norm(model.parameters(), 1.0);
    opt.step();
    sched.step();
}
```

| Optimizer   | Constructor (after the parameter list)                                   |
|-------------|--------------------------------------------------------------------------|
| `SGD`       | `lr, momentum=0, dampening=0, weight_decay=0, nesterov=false`            |
| `Adam`      | `lr=1e-3, β1=0.9, β2=0.999, eps=1e-8, weight_decay=0, amsgrad=false`     |
| `AdamW`     | same as Adam, `weight_decay=0.01` (decoupled)                            |
| `Adamax`    | `lr=2e-3, β1, β2, eps, weight_decay`                                     |
| `NAdam`     | `lr=2e-3, β1, β2, eps, weight_decay, momentum_decay=4e-3`                |
| `RAdam`     | `lr=1e-3, β1, β2, eps, weight_decay`                                     |
| `RMSprop`   | `lr=1e-2, alpha=0.99, eps, weight_decay, momentum, centered`             |
| `Adagrad`   | `lr=1e-2, lr_decay, weight_decay, eps`                                   |
| `Adadelta`  | `lr=1.0, rho=0.9, eps=1e-6, weight_decay`                                |
| `Lion`      | `lr=1e-4, β1=0.9, β2=0.99, weight_decay`                                 |

The learning rate is the public member `opt.lr`, which you can change at any time.

**Schedulers** (call `step()` once per epoch or iteration): `StepLR`, `MultiStepLR`,
`ExponentialLR`, `CosineAnnealingLR`, `LinearLR`, `WarmupCosineLR`, `OneCycleLR`, and
`ReduceLROnPlateau` (call `step(metric)`).

**Clipping**: `clip_grad_norm(params, max_norm)` returns the norm before clipping;
`clip_grad_value(params, v)` clips each element.

### Checkpoints and resuming training

Stopping a run and continuing it later needs three things: the model weights, the
optimizer state (Adam's moment estimates, momentum buffers, the step count and the
learning rate), and the scheduler's position. Resuming from all three continues
**bit for bit** as if the run had never stopped.

```cpp
// checkpoint: model, optimizer state and the scheduler position
net.save("run.model");
adamw.save("run.optim");
long resume_step = sched.last_epoch();
// ... later, in a new process:
MLP resumed;
resumed.load("run.model");
optim::AdamW adamw2(resumed.parameters(), 1e-3, 0.9, 0.999, 1e-8, 0.01);
optim::WarmupCosineLR sched2(adamw2, 10, 100);
adamw2.load("run.optim");          // moments, step count and learning rate
sched2.set_last_epoch(resume_step);     // continue the schedule where it stopped
```

* Build the optimizer **after** loading the model, over the same parameters in the same
  order, and build the scheduler before calling `opt.load` (a scheduler's constructor sets
  the learning rate).
* `opt.state_dict()` / `opt.load_state_dict(state)` do the same in memory. Loading checks
  that every buffer matches its parameter's size and throws `std::invalid_argument` if not.
* `ReduceLROnPlateau` exposes `best_metric()`, `num_bad_epochs()` and `set_state(best, bad)`
  for the same purpose.

---

## 11. `data::` — datasets, loaders and preprocessing

`data.hpp` has PyTorch's `torch.utils.data` and the scikit-learn helpers that usually come
before training. Axis 0 indexes samples everywhere. Every random choice takes an explicit
seed, or draws one from `ag::rng()`, so `train::set_seed(n)` makes a whole run reproducible.

### Splitting and scaling

```cpp
// a toy problem: label = 1 when x0 + x1 > 2
np::random::seed(3);
TensorXd features = np::random::randn({200, 2}) * 3.0 + 1.0;
TensorXd labels = np::greater(np::sum(features, 1), 2.0);           // (200,) of 0 / 1
auto split = data::train_test_split(features, labels, 0.25, 42, true);   // stratified 75 / 25
data::StandardScaler scaler;
TensorXd Xtr = scaler.fit_transform(split.X_train);
TensorXd Xte = scaler.transform(split.X_test);                         // the training statistics
```

Fit a scaler on the training data only and reuse it for the test data: statistics computed
on the test set leak information into the evaluation.

* `train_test_split(X, y, test_size=0.25, seed, stratify=false, shuffle=true)`:
  `test_size` below 1 is a fraction (rounded up, like scikit-learn); 1 or more is a number of
  samples. `stratify` keeps the class proportions in both parts. The result also holds
  `train_index` and `test_index`.
* Scalers: `StandardScaler` (zero mean, unit variance), `MinMaxScaler(lo, hi, clip)`,
  `MaxAbsScaler`, `RobustScaler` (median and interquartile range, robust to outliers). All
  have `fit`, `transform`, `fit_transform` and `inverse_transform`, work per column, and
  keep their statistics as public members (`mean_`, `scale_`, ...).
* `normalize(X, "l2")` scales each row to unit norm (`"l1"`, `"max"`).

### Datasets and the DataLoader

```cpp
data::TensorDataset train_set({Xtr, split.y_train});
data::TensorDataset test_set({Xte, split.y_test});
data::DataLoader loader(train_set, 32, true);                          // batch 32, reshuffled each epoch
data::DataLoader test_loader(test_set, 64);
for (auto & bt : loader) {               // one epoch
    Variable x(bt[0]);                   // (32, 2), the last batch is smaller
    std::vector<int> y = data::to_labels(bt[1]);
    // ...
}
```

A `data::Batch` is a `std::vector<TensorXd>`, one tensor per field of the dataset, each
with the batch on axis 0.

* `DataLoader(dataset, batch_size=1, shuffle=false, drop_last=false, seed=0)`. Each `for`
  loop over the loader is one epoch; with `shuffle`, every epoch sees a new order. Also
  `size()` (number of batches), `batch(b)`, `.sampler(...)` and `.transform(fn)` (applied to
  every batch, for example for data augmentation).
* Datasets: `TensorDataset` (tensors that share axis 0), `FunctionDataset(n, fn)` (samples
  computed on demand), `MapDataset(base, fn)`, `Subset(base, indices)`, `ConcatDataset`.
  Subclass `data::Dataset` and implement `size()` and `get(i)` for your own.
* Datasets hold a reference to the dataset they wrap, as in PyTorch: keep the underlying
  dataset alive while you use them.

### Loading in background threads

```cpp
data::DataLoader fast(train_set, 32, true);
fast.num_workers(4)                                   // 4 threads make batches ahead of the loop
    .transform([](data::Batch b) {                    // random augmentation
        std::normal_distribution<double> jitter(0.0, 0.01);
        for (auto & v : b[0].vec_data()) v += jitter(data::batch_generator());
        return b;
    });
for (auto & bt : fast) { /* train on bt while the next batches load */ }
```

* With `num_workers(n)`, `n` threads start when the loop starts and make batches while
  the model trains on the current one. Batches arrive in the same order, with the same
  contents, as with no workers.
* `prefetch_factor(k)` (default 2): each worker makes at most `k` batches ahead, so at
  most `n * k` batches wait in memory.
* `in_order(false)` hands out batches as soon as they are ready; `timeout(seconds)` throws
  if a batch takes longer; `worker_init_fn(f)` runs `f(worker_id)` once in each thread.
* An exception thrown while making a batch is rethrown when the loop reaches that batch.
  Leaving the loop early is fine: the threads stop at the next `begin()` or when the
  loader is destroyed.
* Workers are threads, not processes as in PyTorch, so they share the dataset:
  `get`, `get_batch` and the transform must be safe to call from several threads at once.
  The built-in datasets are; your own dataset is if `get` only reads its members.
* For randomness inside a dataset or transform, use `data::batch_generator()`. It is
  seeded per batch from the loader's seed, so the same seed gives the same batches with
  any number of workers. (`ag::rng()` is shared by all threads; don't use it in workers.)
  `data::get_worker_info()` returns the worker's `id` and `num_workers`, and `id == -1`
  outside a worker.
* Workers help when making a batch is slow (reading files, decoding, augmentation). For a
  `TensorDataset` held in memory, slicing rows is already fast.

### Samplers, cross-validation and imbalanced classes

```cpp
auto parts = data::random_split(train_set, std::vector<double>{0.8, 0.2}, 7);   // Subsets of 120 and 30
data::StratifiedKFold kfold(5, true, 0);
auto folds = kfold.split(split.y_train);                 // folds[k].train, folds[k].test: indices

data::WeightedRandomSampler balanced(data::class_balanced_weights(split.y_train), train_set.size());
data::DataLoader balanced_loader(train_set, 32);
balanced_loader.sampler(std::make_shared<data::WeightedRandomSampler>(balanced));
```

* `random_split` takes lengths or fractions, like PyTorch.
* `KFold(n_splits, shuffle, seed)` and `StratifiedKFold` give the same folds as
  scikit-learn's algorithms. Use the indices with `data::Subset` or `data::take_rows`.
* Samplers: `SequentialSampler`, `RandomSampler(replacement, num_samples)`,
  `SubsetRandomSampler(indices)`, `WeightedRandomSampler(weights, num_samples, replacement)`.
  `class_balanced_weights(y)` weights each sample by the inverse of its class frequency, so
  every class is drawn equally often.

### Encoding labels

```cpp
TensorXd onehot = data::one_hot(std::vector<int>{0, 2, 1}, 3);       // (3, 3)
```

Also `label_smoothing(onehot, ε)`, and `LabelEncoder<T>` to map arbitrary labels (strings,
for example) to `0 .. K-1` and back.

### CSV files

```cpp
data::write_csv("points.csv", np::concatenate({features, np::reshape(labels, {-1, 1})}, 1), {"x0", "x1", "label"});
data::Table table = data::read_csv("points.csv");
TensorXd label_col = table.column("label");
```

`read_csv(path, header=true, delim=',')` returns the column names and a `(rows, columns)`
tensor. It handles quoted fields, `#` comments and blank lines; fields that are not
numbers become NaN. `load_csv` returns only the values. `write_csv` writes full double
precision, so numbers survive a round trip exactly.

---

## 12. `metrics::` — evaluating models

The definitions are scikit-learn's (`sklearn.metrics`), and the results match it to
rounding. Labels are numbers in a `TensorXd`. Where a function takes predicted labels you
may also pass `(N, C)` scores; the argmax of each row is used.

```cpp
TensorXd y_true = np::array({0, 0, 1, 1, 2, 2, 2, 1});
TensorXd y_pred = np::array({0, 1, 1, 1, 2, 0, 2, 1});
metrics::accuracy(y_true, y_pred);                    // 0.750
metrics::f1(y_true, y_pred, "macro");                 // 0.719
metrics::precision(y_true, y_pred, "weighted");       // 0.781
metrics::matthews_corrcoef(y_true, y_pred);           // 0.634
TensorXd cm = metrics::confusion_matrix(y_true, y_pred);   // rows: true class, columns: predicted
printf("%s", metrics::classification_report(y_true, y_pred, {"cat", "dog", "bird"}).c_str());
```

```
             precision    recall  f1-score   support

         cat      0.50      0.50      0.50         2
         dog      0.75      1.00      0.86         3
        bird      1.00      0.67      0.80         3

    accuracy                          0.75         8
   macro avg      0.75      0.72      0.72         8
weighted avg      0.78      0.75      0.75         8
```

`average` is `"binary"` (only `pos_label`, the default for precision, recall and F-scores),
`"macro"` (plain mean over classes), `"micro"` (global counts) or `"weighted"` (weighted by
each class's support). A ratio with a zero denominator is 0, like scikit-learn's
`zero_division=0`.

### Scores and probabilities

```cpp
TensorXd yb = np::array({0, 0, 1, 1}), scores = np::array({0.1, 0.4, 0.35, 0.8});
auto roc = metrics::roc_curve(yb, scores);            // roc.fpr, roc.tpr, roc.thresholds
metrics::roc_auc(yb, scores);                         // 0.750
metrics::average_precision(yb, scores);               // 0.833
metrics::log_loss(yb, scores);                        // 0.4723
```

`roc_auc` takes `(N,)` scores for two classes and `(N, C)` scores for more (one-vs-rest by
default, `multi_class = "ovo"` for one-vs-one). `log_loss` takes probabilities: `(N,)` for
the positive class, or `(N, C)`.

### Regression

```cpp
TensorXd target = np::array({3, -0.5, 2, 7}), estimate = np::array({2.5, 0.0, 2, 8});
metrics::mean_squared_error(target, estimate);        // 0.375
metrics::mean_absolute_error(target, estimate);       // 0.5
metrics::r2(target, estimate);                        // 0.9486
```

The full list is in [section 19](#19-reference-what-is-available).

---

## 13. `train::` — training utilities

```cpp
train::set_seed(42);                                     // ag::rng() and np::random
train::AverageMeter meter;
meter.update(0.5, 32); meter.update(0.3, 32); meter.update(0.2, 16);
meter.avg();                                             // 0.360, weighted by batch size
```

### Early stopping

```cpp
train::EarlyStopping stopper(2);                         // stop after 2 epochs without improvement
double val_losses[] = {1.0, 0.8, 0.85, 0.82, 0.9};
for (int e = 0 ; e < 5 ; e++)
    if (stopper.step(val_losses[e], net)) break;         // stops after epoch 3; best 0.80 at epoch 1
stopper.restore(net);                                    // weights from the best epoch
```

`EarlyStopping(patience, min_delta, mode)`: `mode` is `"min"` for losses and `"max"` for
accuracy-like metrics; an improvement must exceed `min_delta`. Passing the model to `step`
keeps a copy of the best weights (parameters and buffers), which `restore` puts back.
`best` and `best_epoch` report the best value.

### Averaged weights

```cpp
train::ModelEMA ema(net, 0.99);                          // shadow copy of the weights
// after every opt.step(): ema.update(net);  for evaluation: ema.copy_to(eval_model)
```

An exponential moving average of the weights is often a better model than the last
weights. `ModelEMA(model, decay, warmup)` keeps it; with `warmup`, the decay starts small
and grows, so the average follows the model closely at the start. `swap(model)` exchanges
the averaged and the live weights (call it again to swap back).

### Gradient checking

```cpp
auto my_fn = [](const std::vector<Variable> & in) { return sum(tanh(matmul(in[0], in[1]))); };
auto check = train::gradcheck(my_fn, {np::random::randn({3, 4}), np::random::randn({4, 2})});
// check.ok == true, check.max_abs_error about 1e-10
```

`gradcheck(f, inputs, eps, atol, rtol)` compares the whole Jacobian from your backward pass
with central finite differences. Use it for every custom op. Keep the inputs small, since
it evaluates `f` twice per input element.

### `fit()`, `evaluate()` and `predict()`

For the common case, `train::fit` runs the loop: one optimizer step per batch, optional
gradient clipping, a scheduler stepped per epoch or per batch, `ReduceLROnPlateau`, early
stopping, EMA updates, a validation pass with a metric after every epoch, and a
`History` of losses, metrics and learning rates. When early stopping is used, `fit`
restores the best weights at the end. The next section shows it in a complete program.

* `train::evaluate(model, loader, loss_fn)`: mean loss over a loader, in `eval()` mode
  without a graph.
* `train::evaluate_metric(model, loader, metric_fn)`, `train::accuracy_metric()`.
* `train::predict(model, X, batch_size)`: the model's output for every row of `X`.

---

## 14. Worked example: classifying two spirals

Two interleaved spirals cannot be separated by a straight line, so this needs a real
network. The program splits the data, scales it, trains with `fit()`, and evaluates.

```cpp
train::set_seed(7);
const int per_class = 150;
std::vector<double> pts, cls;
std::mt19937_64 gen(3); std::normal_distribution<double> noise(0, 0.05);
for (int k = 0 ; k < 2 ; k++) for (int i = 0 ; i < per_class ; i++) {
    double radius = 0.3 + 2.7 * i / per_class, angle = 3.5 * M_PI * i / per_class + k * M_PI;
    pts.push_back(radius * std::cos(angle) + noise(gen));
    pts.push_back(radius * std::sin(angle) + noise(gen));
    cls.push_back(k);
}
TensorXd Xs(std::move(pts), {2 * per_class, 2}), ys2(std::move(cls), {2 * per_class});

auto sp = data::train_test_split(Xs, ys2, 0.2, 5, true);
data::StandardScaler sc;
TensorXd tr_x = sc.fit_transform(sp.X_train), te_x = sc.transform(sp.X_test);
data::TensorDataset tr({tr_x, sp.y_train}), te({te_x, sp.y_test});
data::DataLoader tr_loader(tr, 32, true), te_loader(te, 64);

nn::Sequential model;
model.add<nn::Linear>(2, 64).add<nn::Tanh>().add<nn::Linear>(64, 64).add<nn::Tanh>().add<nn::Linear>(64, 2);
optim::Adam adam(model.parameters(), 0.01);
optim::CosineAnnealingLR cosine(adam, 300);
train::EarlyStopping stop(40, 0.0, "max");              // watch validation accuracy

train::FitOptions o;
o.epochs = 300;
o.scheduler = &cosine;
o.early_stopping = &stop;
o.metric = train::accuracy_metric();
o.clip_grad_norm = 5.0;
o.verbose = false;
auto loss_fn = [](nn::Module & mdl, const data::Batch & bb) {
    return cross_entropy(mdl(Variable(bb[0])), data::to_labels(bb[1]));
};
train::History h = train::fit(model, adam, tr_loader, loss_fn, o, &te_loader);

TensorXd logits = train::predict(model, te_x);
metrics::accuracy(sp.y_test, logits);                  // 0.983
metrics::roc_auc(sp.y_test, logits);                   // 0.998
```

Output: `117 epochs, train loss 0.730 -> 0.010, test accuracy 0.983, ROC AUC 0.998`.
Early stopping ended the run 40 epochs after the best validation accuracy and restored
those weights.

`FitOptions` fields: `epochs`, `scheduler` (and `scheduler_per_batch`), `plateau`
(`ReduceLROnPlateau`, stepped with the validation loss), `clip_grad_norm`,
`early_stopping`, `ema`, `metric`, `verbose` (one line per epoch) and `on_epoch_end`, a
callback that receives the epoch, the training loss and the validation loss. A
`"max"`-mode `EarlyStopping` watches the metric, so it needs `metric` to be set.

---

## 15. Worked example: a tiny GPT

[`examples/tiny_gpt.cpp`](examples/tiny_gpt.cpp) trains a character-level transformer
language model from scratch.

```cpp
class GPT : public nn::Module {
public:
    nn::Embedding tok, pos;
    std::vector<std::shared_ptr<nn::TransformerBlock>> blocks;
    nn::LayerNorm ln_f;
    // ... constructor registers the modules ...

    Variable forward(const Variable & idx) override {          // idx: (B, T) token ids
        int B = idx.shape()[0], T = idx.shape()[1];
        TensorXd positions = np::broadcast_to(np::arange(T), {B, T});
        Variable h = tok(idx.value()) + pos(positions);
        for (auto & b : blocks) h = (*b)(h);                     // causal self-attention + MLP
        return ag::matmul(ln_f(h), ag::mT(tok.weight));          // logits, tied weights
    }
};
```

The training step is the usual loop. The logits `(batch, block, V)` are reshaped to
`(batch · block, V)` for `cross_entropy`:

```cpp
auto loss_on = [&](const TensorXd & x, const std::vector<int> & y) {
    Variable logits = model(Variable(x));
    return ag::cross_entropy(ag::reshape(logits, {batch * cfg.block, V}), y);
};
// ...
opt.zero_grad();
Variable loss = loss_on(x, y);
loss.backward();
optim::clip_grad_norm(model.parameters(), 1.0);
opt.step(); sched.step();
```

A typical run (`make gpt`, 4 CPU threads, about 25 s):

```
vocab 25, corpus 735 chars, parameters 59376
initial loss 3.218 (uniform guess = ln V = 3.219, unigram entropy = 2.707)
step  100  loss 1.593
step  300  loss 0.341
step  600  loss 0.196
final train loss 0.164, validation loss 1.082
sample: "the cat likes the mat. the bird likes the tree and the fish likes the sea. ..."
```

The corpus is deliberately tiny, so the model mostly memorizes it. The example exercises
the whole stack: embeddings, causal attention, LayerNorm, GELU MLPs, weight tying, AdamW,
warm-up + cosine schedule, gradient clipping and sampling. It exits with an error if the
loss does not fall well below the unigram entropy. To train on your own text, replace
`CORPUS` and scale `GPTConfig` up, or switch to `nn::LlamaModel` ([section 8](#8-language-model-building-blocks)).

---

## 16. Running on GPUs: NVIDIA, AMD and Apple

The GPU backends are plain C++ plus one backend source file, compiled with the GPU
vendor's compiler:

| GPU | Backend file | Compiler | Precision |
|-----|--------------|----------|-----------|
| NVIDIA | `cuda_backend.cu` | `nvcc` (CUDA toolkit), `-DTENSORLIB_CUDA` | float64 and float32 |
| AMD | `cuda_backend.cu` (the same file) | `hipcc` (ROCm), `-DTENSORLIB_HIP` | float64 and float32 |
| Apple M-series | `metal_backend.cpp` | `clang++` (Command Line Tools, no Xcode), `-DTENSORLIB_METAL` | float32 |

The kernels are written once (`gpu_kernels.inc`) and compiled for every GPU: as CUDA/HIP
code by nvcc and hipcc, and by the Metal framework when an Apple program starts.
The [installation guide](#c-headers-package-with-a-gpu-backend-you-build) has the build commands for Linux, macOS and Windows.

```bash
make test-cuda      # NVIDIA: builds cuda_backend.cu with nvcc, runs the GPU tests
make test-hip       # AMD:    the same file with hipcc (set HIP_ARCH=gfx1100 etc.)
make test-metal     # Apple:  metal_backend.cpp with clang++
make gpt-cuda       # trains the tiny GPT with GPU matrix products
```

There are two ways to use a GPU.

### 1. Device tensors, with autodiff

`DeviceTensor` (`device.hpp`) keeps its data in GPU memory. Operations, their gradients and
the optimizer updates run on the GPU, so a training step never copies intermediates back
to the host:

```cpp
namespace cu = tensorlib::cuda;
cu::DeviceTensor x = cu::DeviceTensor::from(host_x);               // copy to the GPU once
cu::DeviceTensor W = cu::DeviceTensor::from(host_W).requires_grad_();
cu::DeviceTensor loss = cu::mse_loss(cu::relu(cu::matmul(x, W)), cu::DeviceTensor::from(host_y));
loss.backward();                                                   // gradients on the GPU
TensorXd gW = W.grad().to_host();                                  // copy back when you need the values
```

It works like `Variable`: `requires_grad_()`, `backward()`, `grad()`, `zero_grad()`,
`detach()`, `retain_grad()`, and `NoGrad` to turn recording off. The operations, all
differentiable: `+ - * /` (broadcasting, up to 8 dimensions) and with scalars, `pow`,
`maximum`, `minimum`, `exp log sqrt tanh sigmoid relu gelu silu abs square sin cos`,
`sum`/`mean` over any axes, `max`/`min` over the last axis or all elements,
`softmax`/`log_softmax` over the last axis, batched `matmul` (cuBLAS / hipBLAS on NVIDIA and
AMD), `transpose` of the last two axes, `reshape`, and `mse_loss`, `cross_entropy` (class
labels or probabilities), `linear`, `layer_norm`, `dropout`.

Shape operations, also differentiable: `permute`, `swapaxes`, `unsqueeze`, `squeeze`,
`narrow`, `slice`, `cat`, `stack`, `chunk`, `pad` (constant), and `unfold` / `fold`
(im2col and its adjoint). On top of them: `conv` / `conv1d` / `conv2d` / `conv3d` (groups,
stride, padding, dilation) and `conv_transpose`, computed as im2col plus one matrix product
per group; `max_pool`, `avg_pool` (with or without counting the padding), `global_avg_pool`;
`batch_norm` (running statistics updated on the GPU), `group_norm`, `rms_norm`;
`embedding`; `causal_mask` and `scaled_dot_product_attention` (mask or `is_causal`).

`cu::nn` has `Linear`, `LayerNorm`, `Dropout`, `ReLU`, `GELU`, `SiLU`, `Tanh`, `Sigmoid`,
`Identity`, `Flatten` and `Sequential`, and the layers built on the operations above:
`Conv1d/2d/3d`, `ConvTranspose1d/2d/3d`, `MaxPool1d/2d/3d`, `AvgPool1d/2d/3d`,
`GlobalAvgPool2d`, `BatchNorm` (`1d/2d/3d`), `GroupNorm`, `RMSNorm`, `Embedding`,
`MultiheadAttention`, `FeedForward`, `TransformerBlock`, and `RNN`, `LSTM`, `GRU`
(multi-layer, bidirectional, initial states, `h_n` / `c_n`). Each takes the host layer it
copies or the host layer's constructor arguments. `cu::optim` has `SGD` (momentum,
Nesterov, weight decay), `Adam` (with AMSGrad) and `AdamW`. A host model built from these
layers moves to the GPU and back:

```cpp
nn::Sequential host; host.add<nn::Linear>(784, 128).add<nn::ReLU>().add<nn::Linear>(128, 10);
auto model = cu::nn::to_device(host);                  // the same weights, on the GPU
cu::optim::AdamW opt(model->parameters(), 1e-3);
for (...) {
    cu::DeviceTensor loss = cu::cross_entropy((*model)(cu::DeviceTensor::from(images)), labels);
    opt.zero_grad(); loss.backward(); opt.step();
}
cu::nn::copy_to_host(*model, host);                    // trained weights back into the host model
```

A convolutional network works the same way; `copy_to_host` also copies the BatchNorm
running statistics:

```cpp
nn::Sequential cnn;
cnn.add<nn::Conv2d>(1, 16, 3, 1, 1).add<nn::BatchNorm2d>(16).add<nn::ReLU>().add<nn::MaxPool2d>(2)
   .add<nn::Conv2d>(16, 32, 3, 1, 1).add<nn::ReLU>().add<nn::GlobalAvgPool2d>().add<nn::Linear>(32, 10);
auto gpu_cnn = cu::nn::to_device(cnn);                 // images (N, 1, H, W) as a DeviceTensor
```

On the GPU these are not available yet and run on the host only: padding modes other than
zeros, `ceil_mode`, adaptive and fractional pooling, `interpolate`, LSTM `proj_size` and
packed sequences, `EmbeddingBag`, the losses other than `mse_loss` and `cross_entropy`,
the `nn::Transformer` encoder/decoder classes and the LLM blocks of section 8.
`examples/api/10_device_layers.cpp` shows every device layer next to its host twin.

Where the data lives is decided when a `DeviceTensor` is created: in GPU memory in a build
with a GPU backend and a usable GPU, otherwise in host memory, where the same operations
run on the CPU. So code written against `DeviceTensor` runs everywhere; `on_gpu()` and
`device()` say where it ran. Memory is freed when the last `DeviceTensor` sharing it goes
away.

GPU memory is cached, as in PyTorch: when a `DeviceTensor` is freed, its block is kept and
handed to the next tensor of the same size instead of going back to the driver.
`cudaMalloc` is slow and `cudaFree` waits for the whole GPU, so without the cache every
temporary would stall the GPU; with it, a training step stops allocating after the first
one. The cache keeps, for each block size, as many blocks as were in use at once, so the
GPU memory held (`reserved`) can be more than tensors use (`allocated`).

```cpp
cu::MemoryStats s = cu::memory_stats();   // allocated (in tensors), reserved (allocated + cached), peaks
cu::empty_cache();                        // give the cached blocks back to the GPU
cu::set_caching(false);                   // or TENSORLIB_NO_CACHE=1: allocate and free every time
```

Element type: float64 by default; `cu::set_default_dtype(cu::Dtype::f32)` or
`DeviceTensor::from(t, true, cu::Dtype::f32)` for float32, which is much faster on
consumer NVIDIA cards. Apple GPUs have no float64, so on Metal every `DeviceTensor` is
float32. `cu::manual_seed(s)` seeds `rand`, `randn` and dropout.

### 2. Offloading host matrix products (NVIDIA and AMD, no code changes)

In a CUDA or HIP build, large matrix products of the host classes — `Linear`, batched
`matmul`, attention, and convolutions (computed as im2col + matmul) — go to the GPU through
cuBLAS / hipBLAS. Everything else, including `Variable` autodiff, runs on the CPU.

```cpp
tensorlib::cuda::is_available();       // a device was found
tensorlib::cuda::device_name();
tensorlib::cuda::set_enabled(false);   // force the CPU path
tensorlib::cuda::set_min_flops(1 << 20);   // offload products with M*N*K above this
tensorlib::cuda::offloaded_calls();    // how many products ran on the GPU
```

Each offloaded product copies its operands to the device and the result back (device
buffers are reused), so this pays off for large matrices only. For training on the GPU,
use `DeviceTensor`.

---

## 17. Performance and memory

* **Threads**: element-wise ops, reductions, transposes and matmuls are parallel with OpenMP.
  Set `OMP_NUM_THREADS`.
* **No hidden copies**: broadcasting reads through strides instead of materializing copies.
  Tensors move instead of copying. `+=`-style ops are in place.
* **Matmul** uses a cache-blocked, vectorized kernel: a 256³ product takes about 1.4 ms on 4 cores.
* **Inference**: wrap it in `NoGrad` so no graph or activations are kept.
* **Training**: autodiff keeps only the values each gradient needs, without copying them,
  and `backward()` frees them as soon as their gradient has been propagated. Convolutions
  use a compact 32-bit index map, one sample at a time.
* **Temporaries**: in `a * b + c - d * 2`, each step writes into the previous step's
  temporary instead of allocating a new tensor.
* **GPU memory**: freed `DeviceTensor` blocks are cached and reused (see section 16).
* Measured before and after: `tools/report/results/MEMORY.md`.
* **Decoding**: `LlamaModel::generate` keeps a key/value cache, so each new token costs
  one position, not the whole sequence.
* **Linear algebra**: factor once with `lu_factor`/`cho_factor` and reuse the factor for
  many right-hand sides; prefer `solve` to `inv(A) & b`, and `eigh` to `eig` for symmetric
  matrices.

---

## 18. Testing

`make test` builds and runs every suite. Each one checks results against an independent
reference rather than against the package itself.

| File                 | Checks                                                              |
|----------------------|---------------------------------------------------------------------|
| `tests.cpp`          | Tensor: batched matmul, broadcasting, reductions, copy/move semantics |
| `tests_numpy.cpp`    | every `np::` function against numpy-computed values                  |
| `tests_scalar.cpp`   | `Double`: every function and loss against finite differences         |
| `tests_autograd.cpp` | `Variable`: every op, activation and loss against finite differences; graph semantics |
| `tests_nn.cpp`       | gradients through every layer, train/eval, checkpoints, optimizer update rules, schedulers, a CNN that trains to 100% |
| `tests_ndarray.cpp`  | dtypes and type promotion, numpy indexing and views (write-through, views of views, overlap, strides), `np::fft` and `linalg::eig` against numpy |
| `tests_layers.cpp`   | the layer catalog and the LLM blocks: gradients against finite differences, shapes, values against PyTorch; tiny LLaMA and Mixtral models that learn |
| `tests_linalg.cpp`   | every `np::linalg` function, `einsum` and `cross`: values from numpy/scipy and identities (`A = QR`, `A = USVᴴ`, `expm(logm(A)) = A`, ...) checked with plain loops |
| `tests_nn_utils.cpp` | hooks, `nn::utils` (clipping, fusion, packed sequences on RNN/LSTM/GRU, parametrizations, `functional_call`): values and gradients from PyTorch in float64, generated by `tools/torch_reference.py` |
| `tests_float32.cpp`  | `f32::` autodiff, every layer, loss and optimizer in float32 against float64 from the same weights (values and gradients), checkpoints and `copy_parameters` across precisions |
| `tests_ml.cpp`       | `data::` (including `DataLoader` workers: same batches as without them, prefetch bound, overlap with training, errors, early exit), `metrics::`, `nn::init`, optimizer state and `train::`: values from scikit-learn, closed-form distribution moments, bit-for-bit resumed training, an end-to-end `fit()` |
| `tests_device.cpp`   | `DeviceTensor`: every operation and its gradients, the layers and the optimizers against `Variable`, `nn::` and `optim::`, on the CPU, on a GPU emulator that runs the GPU kernels with real thread groups and barriers (CUDA/ROCm rules in float64 and float32, Metal rules), and on the real GPU when one is compiled in |
| `tests_cuda.cpp`     | host matrix products on the GPU against the CPU (`make test-cuda`, `make test-hip`); without a GPU it checks the CPU fallback |

---

## 19. Reference: what is available

### `np::`

* **Creation**: `array zeros ones full empty *_like eye identity arange linspace logspace geomspace diag tri tril triu meshgrid`
* **Random** (`np::random::`): `seed rand randn uniform normal randint permutation shuffle choice`
* **Shape**: `reshape ravel flatten squeeze expand_dims transpose swapaxes moveaxis broadcast_to concatenate stack vstack hstack split split_at tile repeat flip roll pad atleast_2d`
* **Unary ufuncs**: `negative positive abs absolute fabs sign sqrt cbrt square reciprocal exp exp2 expm1 log log2 log10 log1p sin cos tan arcsin arccos arctan sinh cosh tanh arcsinh arccosh arctanh deg2rad rad2deg floor ceil trunc rint fix round around isnan isinf isfinite signbit logical_not sinc clip nan_to_num`
* **Binary ufuncs**: `add subtract multiply divide true_divide floor_divide power mod remainder fmod maximum minimum fmax fmin hypot arctan2 copysign greater greater_equal less less_equal equal not_equal logical_and logical_or logical_xor logaddexp where isclose`
* **Reductions**: `sum prod mean var std max min amax amin ptp argmax argmin any all count_nonzero quantile percentile median average logsumexp nansum nanmean cumsum cumprod diff allclose array_equal`
* **Sorting / indexing**: `sort argsort unique searchsorted flatnonzero argwhere take take_along_axis bincount histogram`, plus `t[{...}]` indexing, `np::mask`, `np::ix_`, `np::setitem`
* **Complex and dtypes**: `real imag absolute angle conj complex astype`
* **Products**: `matmul dot vdot inner outer kron trace tensordot einsum cross`
* **FFT** (`np::fft::`): `fft ifft rfft irfft hfft ihfft fft2 ifft2 rfft2 irfft2 fftn ifftn rfftn irfftn fftfreq rfftfreq fftshift ifftshift`

### `np::linalg::`

Every function takes stacks of matrices and any dtype.

* **numpy.linalg**: `cholesky cond cross det diagonal eig eigh eigvals eigvalsh inv lstsq matmul matrix_norm matrix_power matrix_rank matrix_transpose multi_dot norm outer pinv qr slogdet solve svd svdvals tensordot tensorinv tensorsolve trace vecdot vector_norm`
* **scipy.linalg**: `lu lu_factor lu_solve solve_triangular cho_factor cho_solve hessenberg schur polar null_space orth expm logm sqrtm fractional_matrix_power cosm sinm tanm coshm sinhm tanhm`

### `nn::`

* **Layers**: see [the layer catalog](#the-layer-catalog) and [section 8](#8-language-model-building-blocks)
* **`nn::init::`**: `uniform normal constant zeros ones eye dirac orthogonal trunc_normal sparse xavier_uniform xavier_normal kaiming_uniform kaiming_normal` (each also in-place with a trailing `_`), `calculate_gain calculate_fan_in_and_fan_out`
* **Module**: `parameters named_parameters buffers named_buffers children named_children modules named_modules get_submodule get_parameter get_buffer apply state_dict load_state_dict train eval requires_grad_ zero_grad save load`, hooks `register_forward_pre_hook register_forward_hook register_full_backward_pre_hook register_full_backward_hook`; `nn::Parameter`
* **Global hooks**: `register_module_forward_pre_hook register_module_forward_hook register_module_full_backward_pre_hook register_module_full_backward_hook register_module_backward_hook register_module_parameter_registration_hook register_module_buffer_registration_hook register_module_module_registration_hook`
* **`nn::utils::`**: `freeze unfreeze summary clip_grad_norm_ clip_grad_norm clip_grad_value_ clip_grads_with_norm_ get_total_norm parameters_to_vector vector_to_parameters weight_norm remove_weight_norm spectral_norm remove_spectral_norm skip_init fuse_conv_bn_eval fuse_conv_bn_weights fuse_linear_bn_eval fuse_linear_bn_weights convert_conv2d_weight_memory_format convert_conv3d_weight_memory_format`
* **`nn::utils::rnn::`**: `PackedSequence pack_padded_sequence pad_packed_sequence pad_sequence unpad_sequence pack_sequence unpack_sequence`
* **`nn::utils::parametrize::`**: `register_parametrization remove_parametrizations cached is_parametrized refresh parametrizations_of transfer_parametrizations_and_params type_before_parametrizations Parametrization`; **`parametrizations::`** `orthogonal spectral_norm weight_norm`
* **`nn::utils::stateless::`**: `functional_call`; **parallel**: `DataParallel DistributedDataParallel` (single process)

### `optim::`

* **Optimizers**: `SGD Adam AdamW Adamax NAdam RAdam RMSprop Adagrad Adadelta Lion`, each with `state_dict load_state_dict save load`
* **Schedulers**: `StepLR MultiStepLR ExponentialLR CosineAnnealingLR LinearLR WarmupCosineLR OneCycleLR ReduceLROnPlateau`, with `last_epoch set_last_epoch`
* **Clipping**: `clip_grad_norm clip_grad_value`

### `data::`

* **Datasets**: `Dataset TensorDataset FunctionDataset MapDataset Subset ConcatDataset random_split`
* **Loading**: `DataLoader get_worker_info batch_generator SequentialSampler RandomSampler SubsetRandomSampler WeightedRandomSampler class_balanced_weights collate take_rows`
* **Splits**: `train_test_split KFold StratifiedKFold`
* **Preprocessing**: `StandardScaler MinMaxScaler MaxAbsScaler RobustScaler normalize`
* **Labels**: `one_hot label_smoothing LabelEncoder to_labels from_labels`
* **Files**: `read_csv load_csv write_csv`

### `metrics::`

* **Classification**: `accuracy top_k_accuracy balanced_accuracy confusion_matrix precision recall f1 fbeta precision_recall_fscore_support classification_report matthews_corrcoef cohen_kappa jaccard hamming_loss`
* **Probabilities and ranking**: `log_loss brier_score roc_curve auc roc_auc precision_recall_curve average_precision`
* **Regression**: `mean_squared_error root_mean_squared_error mean_absolute_error mean_absolute_percentage_error median_absolute_error max_error r2 explained_variance`

### `train::`

`set_seed AverageMeter EarlyStopping ModelEMA gradcheck snapshot restore evaluate evaluate_metric predict accuracy_metric FitOptions History fit`

### Not covered

* Autodiff and the layers run in float64 and, with `float32.hpp`, in float32.
  * Integer tensors have no gradients, as in PyTorch: a derivative needs values that can
    change by small amounts. Convert first (`x.astype<double>()`) to differentiate
    through integer data; integer labels and indices are passed as they are.
  * Complex tensors have the array API, `np::linalg` and `np::fft`, but no gradients. To
    differentiate a function of complex numbers, write it in terms of the real and
    imaginary parts (two float64 `Variable`s). For a real loss L, the complex number
    dL/d(Re z) + i dL/d(Im z) is what PyTorch stores in `z.grad`.
* On a GPU, `DeviceTensor` covers the operations, layers and optimizers listed in
  [section 16](#16-running-on-gpus-nvidia-amd-and-apple), including convolutions,
  pooling, normalization, attention and RNNs. The layers listed there as host-only run
  on the CPU, with matrix products offloaded to the GPU on NVIDIA and AMD.
