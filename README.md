# CUDA Kernels

A collection of **19 standalone CUDA C++ kernel examples** for learning GPU parallel programming, memory management, and kernel execution patterns.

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

Uses CUDA Cooperative Groups and thread block clusters to construct a distributed block histogram. Each block owns a 64-bin slice of dynamic shared memory; threads map input values to the owning block in their cluster with `map_shared_rank`, increment the remote shared bin with an atomic, and each block flushes its slice to the global histogram after `cluster.sync()`. The standalone program verifies the result against a CPU reference.

Requires CUDA 12.0 or newer and a Hopper-class GPU (compute capability 9.0+) because it uses thread block clusters and distributed shared memory. Default input length is `1,048,576` elements; an optional positive element count can be supplied:

```bash
nvcc -std=c++17 -arch=sm_90 kernel/dbs_histogram_kernel.cu -o dbs_histogram
./dbs_histogram
./dbs_histogram 1000000
```

Concepts demonstrated:

- Cooperative Groups
- Cluster-level synchronization and distributed shared memory
- Dynamic shared memory
- Atomic operations
- Distributed histogram aggregation
- Host/device memory management and reference verification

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

### 14. Lower-Triangular (Causal) Softmax

**File:** `kernel/softmaxKernel.cu`

Computes a row-wise masked softmax over an `N x N` score matrix using one thread block per row. Row `r` (`blockIdx.x == r`) normalizes only columns `0..r`:

```text
max_row = max(S[r][0..r])
sum_row = sum(exp(S[r][j] - max_row)) for j = 0..r
P[r][j] = exp(S[r][j] - max_row) / sum_row   for j <= r
P[r][j] = 0                                   for j > r
D[r] = sum_row
```

Each row performs two block-wide CUB `BlockReduce` operations (maximum, then sum), broadcasts the scalar result through shared memory, and writes `P` and the denominator `D`. Subtracting the row maximum before calling `expf` keeps the exponentials numerically stable.

The standalone program fills a deterministic `N x N` input, computes a CPU reference, and verifies both `P` and `D` (including exact zeroing of masked entries). Default size is `N = 512`; an optional positive size can be supplied:

```bash
nvcc kernel/softmaxKernel.cu -o softmax_kernel
./softmax_kernel
./softmax_kernel 256
```

Concepts demonstrated:

- One CUDA block per softmax row
- CUB `BlockReduce` for block-wide max and sum reductions
- Shared-memory broadcast of reduction results
- Numerically stable softmax via max subtraction
- Causal/lower-triangular masking in the output
- Host/device memory management and reference verification

### 15. Basic Image Histogram

**File:** `kernel/basicHistogramKernel.cu`

Builds a 256-bin histogram of an 8-bit image with one thread per pixel. Every pixel performs one global device-scope atomic increment on its bin:

```text
i = blockIdx.x * blockDim.x + threadIdx.x
bin = image[i]
atomic_fetch_add(bins[bin], 1)
```

This is the simple baseline histogram implementation; the privatized and distributed block histograms in this repository reduce global atomic contention for larger images. The standalone program fills a deterministic image and compares every bin against a CPU reference. Default size is `640x480`; optional positive `width height` arguments can be supplied:

```bash
nvcc -std=c++17 kernel/basicHistogramKernel.cu -o basic_histogram
./basic_histogram
./basic_histogram 800 600
```

Concepts demonstrated:

- One-thread-per-pixel mapping with a bounds check
- `cuda::atomic_ref` with device scope and relaxed memory ordering
- Global histogram atomics as a baseline
- Host/device memory management and reference verification

### 16. Stable Stream Compaction Filter

**File:** `kernel/stableFilterKernel.cu`

Filters an array of unsigned integers while preserving the original relative order of kept elements. For the standalone test, the input is `0, 1, 2, ..., length - 1` and the filter keeps even values:

```text
keep[i] = (input[i] is even)
offsets = exclusive_scan(keep)
output[offsets[i]] = input[i] when keep[i] == 1
outputSize = offsets[N - 1] + keep[N - 1]
```

A mark kernel writes 0/1 flags, CUB `DeviceScan::ExclusiveSum` computes each element's output position, and a scatter kernel writes the kept values. The output buffer is prefilled with a sentinel to verify that only compacted slots are written. Default input length is `1,048,576` elements; an optional positive element count can be supplied:

```bash
nvcc -std=c++17 kernel/stableFilterKernel.cu -o stable_filter
./stable_filter
./stable_filter 1000000
```

Concepts demonstrated:

- Stable stream compaction
- Decoupled mark/scan/scatter passes
- CUB device-wide exclusive prefix sum
- Output size computation on the device
- Host/device memory management and reference verification

### 17. Tiled Matrix Multiplication

**File:** `kernel/tiledMatrixMultiplication.cu`

Multiplies an `M x K` matrix by a `K x N` matrix using shared-memory tiling. Each block computes a `128 x 128` patch of `C` with 256 threads; each thread owns an `8 x 8` register tile. The `K` dimension is walked in `16`-wide chunks, with `A` and `B` tiles loaded cooperatively into shared memory and out-of-range elements zero-padded so partial tiles and edge blocks are handled correctly.

The standalone program computes a deterministic CPU reference and compares every output element. Default dimensions are `M=200, N=180, K=100`; optional positive `M N K` arguments can be supplied:

```bash
nvcc kernel/tiledMatrixMultiplication.cu -o tiled_matrix_multiply
./tiled_matrix_multiply
./tiled_matrix_multiply 256 256 256
```

Concepts demonstrated:

- Shared-memory tiling and cooperative tile loads
- Thread-level register blocking
- Tiled loops along the shared `K` dimension
- Boundary handling for non-multiple matrix sizes
- Host/device memory management and reference verification

### 18. Convolutional Layer Forward Pass

**File:** `kernel/convLayerForward_Kernel.cu`

Computes a direct stride-1, no-padding forward convolution for a batch of multi-channel 2D inputs:

```text
X: [N][C][H][W]
F: [M][C][K][K]
Y: [N][M][H_out][W_out], H_out = H - K + 1, W_out = W - K + 1
```

Each block covers a `16 x 16` output tile with 256 threads; `blockIdx.x` selects the output channel `m`, the flattened `blockIdx.y` selects the spatial tile, and `blockIdx.z` selects the batch item `n`. Bounds checks handle non-tile-aligned output sizes, and each thread accumulates over all input channels, filter rows, and filter columns. The standalone program verifies the result against a CPU reference. Default dimensions are `N=2, C=3, H=32, W=32, M=4, K=3`; optional positive `N C H W M K` arguments can be supplied:

```bash
nvcc kernel/convLayerForward_Kernel.cu -o conv_layer_forward
./conv_layer_forward
./conv_layer_forward 2 3 32 32 4 3
```

Concepts demonstrated:

- Multi-channel 2D convolution
- 3D grid mapping for batch, output channel, and spatial tiles
- Flattened NCHW tensor indexing
- Bounds checking for partial output tiles
- Host/device memory management and reference verification

### 19. Flash Attention Forward Pass

**File:** `kernel/flashAttention.cu`

Implements the fused, tiled causal flash-attention forward pass for one attention head from Chapter 20.5 of *Programming Massively Parallel Processors* (5th edition):

```text
S = (Q * K^T) / sqrt(d) + causal_mask
P = softmax(S)
O = P * V
```

The kernel follows the book's device functions: `load_Q`, `load_KT_and_V`, `compute_S_and_max`, `update_m_and_D`, `compute_P_and_update_D`, `compute_O`, and `store_O`. Each block owns a `32 x 128` panel of `Q`/`O`; each of its 16 warps owns two rows. `K^T` and `V` are streamed in `32`-token tiles through shared memory, while the online-softmax maximum and denominator rescale partial output tiles so `S` and `P` are never materialized in global memory. The standalone program compares both `O` and the denominator vector `D` with a CPU reference.

The default sequence length is `N = 256`; an optional positive `N` multiple of `B_r`/`B_c` (`32`) can be supplied. The head dimension is fixed to `d = 128` by the compile-time tiles.

```bash
nvcc -std=c++17 kernel/flashAttention.cu -o flash_attention
./flash_attention
./flash_attention 512
```

Concepts demonstrated:

- Fused tiled flash attention with online softmax rescaling
- Warp-shuffle broadcasts of register-tiled `Q`
- CUB `WarpReduce` for per-row max and sum
- Shared-memory bank-conflict padding for `K^T`
- Causal masking and host/device reference verification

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

nvcc kernel/softmaxKernel.cu -o softmax_kernel
./softmax_kernel
./softmax_kernel 256

nvcc -std=c++17 kernel/basicHistogramKernel.cu -o basic_histogram
./basic_histogram
./basic_histogram 800 600

nvcc -std=c++17 -arch=sm_90 kernel/dbs_histogram_kernel.cu -o dbs_histogram
./dbs_histogram
./dbs_histogram 1000000

nvcc -std=c++17 kernel/stableFilterKernel.cu -o stable_filter
./stable_filter
./stable_filter 1000000

nvcc kernel/tiledMatrixMultiplication.cu -o tiled_matrix_multiply
./tiled_matrix_multiply
./tiled_matrix_multiply 256 256 256

nvcc kernel/convLayerForward_Kernel.cu -o conv_layer_forward
./conv_layer_forward
./conv_layer_forward 2 3 32 32 4 3

nvcc -std=c++17 kernel/flashAttention.cu -o flash_attention
./flash_attention
./flash_attention 512
```

The filter and basic histogram kernels require C++17 because they use `cuda::atomic_ref`.

The distributed block histogram requires CUDA 12.0 or newer and a Hopper-class GPU (compute capability 9.0+) because it uses thread block clusters and distributed shared memory; compile it with `-arch=sm_90`.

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
