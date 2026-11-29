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
```

The distributed block histogram is a kernel implementation rather than a standalone executable and requires a compatible host launcher and a CUDA build that supports clusters.

## Notes

Some files are learning examples and may still contain work-in-progress code or require adjustments for your CUDA toolkit, GPU architecture, and launch configuration. Compiling each file independently with `nvcc` is the simplest way to test an example.
