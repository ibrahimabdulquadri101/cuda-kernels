# CUDA Kernels

A collection of CUDA C++ examples for learning GPU parallel programming, memory management, and kernel execution patterns.

## Kernels

### 1. Explicit Vector Addition

**File:** `kernel/explicit_vector_add.cu`

Adds two vectors using explicitly managed device memory:

- Allocates host and device memory
- Copies input arrays to the GPU
- Launches a 1D CUDA kernel
- Copies results back to the CPU
- Compares GPU output with a serial CPU implementation

Concepts demonstrated:

- `cudaMalloc`
- `cudaMemcpy`
- `cudaFree`
- 1D thread indexing

### 2. Unified Memory Vector Addition

**File:** `kernel/unified_vector_add.cu`

Adds two vectors using CUDA unified memory, allowing the same pointers to be accessed from host and device code.

Concepts demonstrated:

- `cudaMallocManaged`
- Unified-memory allocation
- CPU/GPU result verification

### 3. Elementwise ReLU

**File:** `kernel/elementwise.cu`

Applies the ReLU operation to a floating-point array:

```text
relu(x) = max(0, x)
```

The file also demonstrates random array initialization and CUDA timing events.

Concepts demonstrated:

- Elementwise kernels
- Random input generation
- Pinned host memory
- CUDA events and timing
- CPU/GPU result comparison

### 4. RGB to Grayscale Conversion

**File:** `kernel/colorToGrayScaleConversion.cu`

Converts RGB pixels to grayscale using weighted channel values:

```text
grayscale = 0.21R + 0.71G + 0.07B
```

Concepts demonstrated:

- 2D grid and block layouts
- 2D-to-1D pixel indexing
- Bounds checking
- RGB pixel processing

### 5. Distributed Block Histogram

**File:** `kernel/dbs_histogram_kernel.cu`

Uses CUDA Cooperative Groups and clusters to construct a distributed block histogram. Threads process input elements, aggregate values into shared-memory bins, and update global histogram storage.

Concepts demonstrated:

- Cooperative Groups
- Cluster-level synchronization
- Dynamic shared memory
- Atomic operations
- Distributed histogram aggregation

### 6. Matrix Multiplication

**File:** `kernel/MatriXMulKernel.cu`

Multiplies two square floating-point matrices using a 2D grid of CUDA threads. Each thread calculates one output element:

```text
P[row, col] = sum(M[row, i] * N[i, col])
```

Concepts demonstrated:

- 2D grid and block layouts
- 2D-to-1D matrix indexing
- Square-matrix multiplication
- Bounds checking
- Host/device memory management

### 7. Basic 2D Convolution

**File:** `kernel/Convolution_2D_Basic.cu`

Applies a square filter to a 2D floating-point input with zero-padding behavior at the image edges. The standalone program compares the GPU output with a CPU reference.

Concepts demonstrated:

- 2D grid and block layouts
- Filter-based neighborhood operations
- Boundary handling
- Host/device memory management and result verification

### 8. 3D Seven-Point Stencil

**File:** `kernel/stencil_kernel.cu`

Applies a weighted seven-point stencil to the interior of a cubic floating-point volume. Boundary cells are preserved, and the standalone program checks the GPU result against a CPU reference.

Concepts demonstrated:

- 3D grid and block layouts
- Neighborhood-based computation
- Boundary handling
- Host/device memory management and result verification

### 9. Privatized Image Histogram

**File:** `kernel/privatizatedHistogramKernel.cu`

Builds a 256-bin histogram of an 8-bit image using per-block private histograms, then merges those counts into the output. The standalone program compares the GPU result with a CPU reference.

Concepts demonstrated:

- Per-block histogram privatization
- Atomic updates and merging
- Host/device memory management and result verification

### 10. Simple Sum Reduction

**File:** `kernel/SimpleReductionKernel.cu`

Sums a floating-point array with a single CUDA block using shared-memory tree reduction. The standalone program verifies the GPU result against a CPU reference.

Concepts demonstrated:

- Per-thread partial sums
- Shared-memory reduction and synchronization
- Host/device memory management and result verification

### 11. Stream Compaction Filter

**File:** `kernel/filterKernel.cu`

Filters an array of unsigned integers on the GPU. The standalone program fills the input with values from `0` to `length - 1` and keeps even values:

```text
output = { value | value is even }
```

One thread handles each input element. A matching element reserves an output slot with `fetch_add` on a device-scope atomic counter:

```text
i = blockIdx.x * blockDim.x + threadIdx.x
j = atomic_output_size.fetch_add(1)
output[j] = input[i]
```

The output counter is initialized to zero and the reserved slots are written directly. Because atomic fetch-and-add assigns slots in nondeterministic execution order, the standalone program sorts both the GPU output and the CPU reference before comparing them.

This is the simple baseline: one thread per element, with coalesced input reads and a bounds check for the final partial block. Thread coarsening can be added later, but it does not reduce the number of atomic increments, which is the main cost of this kernel.

The default input length is `1,048,576` elements. An optional positive element count can be supplied on the command line:

```bash
nvcc -std=c++17 kernel/filterKernel.cu -o filter_kernel
./filter_kernel
./filter_kernel 1000000
```

Concepts demonstrated:

- Conditional stream compaction
- One-thread-per-element mapping
- `cuda::atomic_ref` with device scope
- Nondeterministic output ordering and order-independent verification
- Host/device memory management and result verification

### 12. Odd-Even Transposition Sort

**File:** `kernel/sortKernel.cu`

Sorts an array of unsigned integers with odd-even transposition sort. Each phase compares and swaps disjoint adjacent pairs: even pairs `(0,1), (2,3), ...` on even phases and odd pairs `(1,2), (3,4), ...` on odd phases. The host alternates phases until a full even+odd cycle makes no swaps, and verifies the result against `std::sort`.

Concepts demonstrated:

- Odd-even transposition sort phases
- Multi-kernel sorting with host-side coordination
- Device-side change flag with atomics
- Host/device memory management and result verification

The default input length is `1,024` elements. An optional positive element count can be supplied on the command line:

```bash
nvcc kernel/sortKernel.cu -o sort_kernel
./sort_kernel
./sort_kernel 2048
```

### 13. Floyd-Warshall Bottom-Up

**File:** `kernel/floydWarshallBottomUpl.cu`

Computes all-pairs shortest paths on a directed weighted graph with a bottom-up Floyd-Warshall kernel:

```text
dist[i][j] = min(dist[i][j], dist[i][k] + dist[k][j])
```

For each intermediate vertex `k`, one kernel launch updates the whole distance matrix. `blockIdx.y` chooses the source row, threads along `x` cover destination columns, and each block caches `dist[row][k]` in shared memory so it is loaded once per row instead of once per thread. Unreachable edges use a large integer sentinel (`INF`), and row/column `k` are skipped because they do not change when the diagonal is zero and weights are nonnegative.

The standalone program builds a deterministic graph with a guaranteed ring plus sparse extra edges, runs a CPU Floyd-Warshall reference, and compares every entry. Default size is `64` vertices; an optional positive vertex count can be supplied:

```bash
nvcc kernel/floydWarshallBottomUpl.cu -o floyd_warshall
./floyd_warshall
./floyd_warshall 128
```

Concepts demonstrated:

- Bottom-up Floyd-Warshall over all intermediate vertices
- One kernel launch per `k` iteration with host synchronization
- Shared-memory caching of a row-dependent value
- Host/device memory management and reference verification

## Requirements

- An NVIDIA GPU
- NVIDIA CUDA Toolkit
- A compiler supported by CUDA, such as `g++` or `clang++`
- `nvcc` available in your `PATH`

## Build and Run

Compile an individual kernel file with `nvcc`:

```bash
nvcc kernel/explicit_vector_add.cu -o explicit_vector_add
./explicit_vector_add

nvcc kernel/unified_vector_add.cu -o unified_vector_add
./unified_vector_add

nvcc kernel/elementwise.cu -o elementwise
./elementwise

nvcc kernel/colorToGrayScaleConversion.cu -o grayscale
./grayscale 640 480

nvcc kernel/MatriXMulKernel.cu -o matrix_multiply
./matrix_multiply 16

nvcc kernel/Convolution_2D_Basic.cu -o convolution_2d
./convolution_2d
./convolution_2d 640 480 1

nvcc kernel/stencil_kernel.cu -o stencil
./stencil
./stencil 64

nvcc kernel/privatizatedHistogramKernel.cu -o privatized_histogram
./privatized_histogram
./privatized_histogram 1920 1080

nvcc kernel/SimpleReductionKernel.cu -o simple_reduction
./simple_reduction
./simple_reduction 4096

nvcc -std=c++17 kernel/filterKernel.cu -o filter_kernel
./filter_kernel
./filter_kernel 1000000

nvcc kernel/sortKernel.cu -o sort_kernel
./sort_kernel
./sort_kernel 2048

nvcc kernel/floydWarshallBottomUpl.cu -o floyd_warshall
./floyd_warshall
./floyd_warshall 128
```

The filter kernel requires C++17 because it uses `cuda::atomic_ref`.

The distributed block histogram is a kernel implementation rather than a standalone executable and requires a compatible host launcher and a CUDA build that supports clusters.

## Profiling

Nsight Systems gives an application-level timeline; Nsight Compute gives per-kernel hardware metrics:

```bash
# Timeline of CPU/GPU activity
nsys profile --stats=true -o filter_profile ./filter_kernel

# Kernel-level metrics (source correlation with -lineinfo)
nvcc -std=c++17 -O2 -lineinfo kernel/filterKernel.cu -o filter_kernel
ncu --set full --kernel-name regex:filterKernel ./filter_kernel
```

Open the generated `.nsys-rep` / `.ncu-rep` files in the corresponding Nsight GUI. Profiling performance counters requires Linux or Windows with an NVIDIA GPU (and elevated permissions or `NVreg_RestrictProfilingToAdminUsers=0` on Linux); the tools are not available on macOS.

## Notes

Some files are learning examples and may still contain work-in-progress code or require adjustments for your CUDA toolkit, GPU architecture, and launch configuration. Compiling each file independently with `nvcc` is the simplest way to test an example.
