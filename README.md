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
```

The distributed block histogram is a kernel implementation rather than a standalone executable and requires a compatible host launcher and a CUDA build that supports clusters.

## Notes

Some files are learning examples and may still contain work-in-progress code or require adjustments for your CUDA toolkit, GPU architecture, and launch configuration. Compiling each file independently with `nvcc` is the simplest way to test an example.
