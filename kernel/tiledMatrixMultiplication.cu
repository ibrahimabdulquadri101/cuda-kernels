#include <cuda_runtime.h>

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

constexpr unsigned int bM = 128;
constexpr unsigned int bN = 128;
constexpr unsigned int bK = 16;
constexpr unsigned int tM = 8;
constexpr unsigned int tN = 8;

__device__ void clear(float tile[][tN], unsigned int rows, unsigned int cols)
{
    for (unsigned int r = 0; r < rows; ++r)
    {
        for (unsigned int c = 0; c < cols; ++c)
        {
            tile[r][c] = 0.0f;
        }
    }
}

// Cooperatively copy a tile from a strided global matrix into shared memory,
// padding out-of-range elements with zero.
__device__ void loadTile(
    const float* src,
    unsigned int srcStride,
    unsigned int rowsRemaining,
    unsigned int colsRemaining,
    float* dst,
    unsigned int dstStride,
    unsigned int rows,
    unsigned int cols)
{
    const unsigned int total = rows * cols;
    for (unsigned int idx = threadIdx.x; idx < total; idx += blockDim.x)
    {
        const unsigned int r = idx / cols;
        const unsigned int c = idx % cols;
        dst[r * dstStride + c] =
            (r < rowsRemaining && c < colsRemaining)
                ? src[r * srcStride + c]
                : 0.0f;
    }
}

// Multiply one thread-owned strip: C_r += A_strip * B_strip.
__device__ void mm(
    unsigned int rows,
    unsigned int cols,
    unsigned int inner,
    const float* A,
    unsigned int aStride,
    const float* B,
    unsigned int bStride,
    float C_r[][tN])
{
    for (unsigned int r = 0; r < rows; ++r)
    {
        for (unsigned int c = 0; c < cols; ++c)
        {
            for (unsigned int k = 0; k < inner; ++k)
            {
                C_r[r][c] += A[r * aStride + k] * B[k * bStride + c];
            }
        }
    }
}

// Write the thread-owned tile back to global memory, clipping to bounds.
__device__ void writeTile(
    float* out,
    unsigned int outStride,
    unsigned int maxRows,
    unsigned int maxCols,
    float tile[][tN],
    unsigned int rows,
    unsigned int cols)
{
    for (unsigned int r = 0; r < rows; ++r)
    {
        for (unsigned int c = 0; c < cols; ++c)
        {
            if (r < maxRows && c < maxCols)
            {
                out[r * outStride + c] = tile[r][c];
            }
        }
    }
}

__global__ void mm_tiled_kernel(float* A, float* B, float* C,
                                unsigned int M, unsigned int N, unsigned int K) {
    // 05-06: which 128x128 patch of C this block owns
    unsigned int bRow = blockIdx.y*bM;
    unsigned int bCol = blockIdx.x*bN;

    // 09-13: which 8x8 patch inside the block this thread owns
    unsigned int tilesPerBlockX = bN/tN;
    unsigned int ty = threadIdx.x/tilesPerBlockX;
    unsigned int tx = threadIdx.x%tilesPerBlockX;
    unsigned int tRow = ty*tM;
    unsigned int tCol = tx*tN;

    // 16-17: the thread's accumulators, zeroed, living in registers
    float C_r[tM][tN];
    clear(C_r, tM, tN);

    // 20: walk along K, one bK-wide pair of input tiles at a time
    for(unsigned int tile = 0; tile < (K - 1)/bK + 1; ++tile) {
        // 23-27: cooperatively load the A and B tiles into shared memory
        __shared__ float A_s[bM*bK];
        __shared__ float B_s[bK*bN];
        loadTile(&A[bRow*K + tile*bK], K, M - bRow, K - tile*bK, &A_s[0], bK, bM, bK);
        loadTile(&B[tile*bK*N + bCol], N, K - tile*bK, N - bCol, &B_s[0], bN, bK, bN);
        __syncthreads();

        // 30-31: each thread multiplies its strips and accumulates into C_r
        mm(tM, tN, bK, &A_s[tRow*bK], bK, &B_s[tCol], bN, C_r);
        __syncthreads();
    }

    // 36-39: write the thread's tile from registers to global memory
    unsigned int maxRow = (bRow + tRow < M) ? (M - (bRow + tRow)) : 0;
    unsigned int maxCol = (bCol + tCol < N) ? (N - (bCol + tCol)) : 0;
    if (maxRow > 0 && maxCol > 0)
    {
        float* c = &C[(bRow + tRow)*N + bCol + tCol];
        writeTile(c, N, maxRow, maxCol, C_r, tM, tN);
    }
}

bool parsePositiveInt(const char* text, unsigned int* value)
{
    if (text[0] == '-')
    {
        return false;
    }

    errno = 0;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || parsed == 0 ||
        parsed > std::numeric_limits<unsigned int>::max())
    {
        return false;
    }

    *value = static_cast<unsigned int>(parsed);
    return true;
}

int main(int argc, char** argv)
{
    unsigned int M = 200;
    unsigned int N = 180;
    unsigned int K = 100;

    if (argc != 1 && argc != 4)
    {
        std::fprintf(stderr, "Usage: %s [M N K]\n", argv[0]);
        return EXIT_FAILURE;
    }
    if (argc == 4 &&
        (!parsePositiveInt(argv[1], &M) ||
         !parsePositiveInt(argv[2], &N) ||
         !parsePositiveInt(argv[3], &K)))
    {
        std::fprintf(stderr, "M, N, and K must be positive integers.\n");
        return EXIT_FAILURE;
    }

    const unsigned long long maxIndex = std::numeric_limits<unsigned int>::max();
    const unsigned long long aElementsLL = static_cast<unsigned long long>(M) * K;
    const unsigned long long bElementsLL = static_cast<unsigned long long>(K) * N;
    const unsigned long long cElementsLL = static_cast<unsigned long long>(M) * N;
    if (aElementsLL > maxIndex || bElementsLL > maxIndex || cElementsLL > maxIndex)
    {
        std::fprintf(stderr, "Matrices are too large for 32-bit kernel indexing.\n");
        return EXIT_FAILURE;
    }

    const unsigned int gridX = (N - 1) / bN + 1;
    const unsigned int gridY = (M - 1) / bM + 1;
    if (gridY > 65535)
    {
        std::fprintf(stderr, "M is too large for the CUDA grid y dimension.\n");
        return EXIT_FAILURE;
    }

    const size_t aElements = static_cast<size_t>(aElementsLL);
    const size_t bElements = static_cast<size_t>(bElementsLL);
    const size_t cElements = static_cast<size_t>(cElementsLL);

    std::vector<float> h_A(aElements);
    std::vector<float> h_B(bElements);
    std::vector<float> h_C(cElements);
    std::vector<float> expected(cElements);

    unsigned int state = 0x12345678u;
    for (size_t i = 0; i < aElements; ++i)
    {
        state = state * 1664525u + 1013904223u;
        h_A[i] = static_cast<float>((state >> 8) % 2001u) / 1000.0f - 1.0f;
    }
    for (size_t i = 0; i < bElements; ++i)
    {
        state = state * 1664525u + 1013904223u;
        h_B[i] = static_cast<float>((state >> 8) % 2001u) / 1000.0f - 1.0f;
    }

    for (unsigned int m = 0; m < M; ++m)
    {
        for (unsigned int n = 0; n < N; ++n)
        {
            float sum = 0.0f;
            for (unsigned int k = 0; k < K; ++k)
            {
                sum += h_A[static_cast<size_t>(m) * K + k] *
                       h_B[static_cast<size_t>(k) * N + n];
            }
            expected[static_cast<size_t>(m) * N + n] = sum;
        }
    }

    float* d_A = nullptr;
    float* d_B = nullptr;
    float* d_C = nullptr;
    auto cleanup = [&]()
    {
        if (d_A != nullptr)
        {
            cudaError_t error = cudaFree(d_A);
            if (error != cudaSuccess)
            {
                std::fprintf(stderr, "cudaFree A failed: %s\n",
                             cudaGetErrorString(error));
            }
        }
        if (d_B != nullptr)
        {
            cudaError_t error = cudaFree(d_B);
            if (error != cudaSuccess)
            {
                std::fprintf(stderr, "cudaFree B failed: %s\n",
                             cudaGetErrorString(error));
            }
        }
        if (d_C != nullptr)
        {
            cudaError_t error = cudaFree(d_C);
            if (error != cudaSuccess)
            {
                std::fprintf(stderr, "cudaFree C failed: %s\n",
                             cudaGetErrorString(error));
            }
        }
    };

    const size_t aBytes = aElements * sizeof(float);
    const size_t bBytes = bElements * sizeof(float);
    const size_t cBytes = cElements * sizeof(float);

    cudaError_t error = cudaMalloc(reinterpret_cast<void**>(&d_A), aBytes);
    if (error == cudaSuccess)
    {
        error = cudaMalloc(reinterpret_cast<void**>(&d_B), bBytes);
    }
    if (error == cudaSuccess)
    {
        error = cudaMalloc(reinterpret_cast<void**>(&d_C), cBytes);
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Device allocation failed: %s\n",
                     cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    error = cudaMemcpy(d_A, h_A.data(), aBytes, cudaMemcpyHostToDevice);
    if (error == cudaSuccess)
    {
        error = cudaMemcpy(d_B, h_B.data(), bBytes, cudaMemcpyHostToDevice);
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Host-to-device copy failed: %s\n",
                     cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    // 16 x 16 threads = 256 threads; each thread owns an 8x8 output tile.
    dim3 threadsPerBlock(256);
    dim3 blocksPerGrid(gridX, gridY);
    mm_tiled_kernel<<<blocksPerGrid, threadsPerBlock>>>(
        d_A, d_B, d_C, M, N, K);

    error = cudaGetLastError();
    if (error == cudaSuccess)
    {
        error = cudaDeviceSynchronize();
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Tiled matrix multiplication kernel failed: %s\n",
                     cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    error = cudaMemcpy(h_C.data(), d_C, cBytes, cudaMemcpyDeviceToHost);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Device-to-host copy failed: %s\n",
                     cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    for (size_t i = 0; i < cElements; ++i)
    {
        const float tolerance = 1e-4f * (1.0f + std::fabs(expected[i]));
        if (std::fabs(h_C[i] - expected[i]) > tolerance)
        {
            std::fprintf(stderr,
                         "Matrix multiplication mismatch at index %zu: GPU=%f, CPU=%f\n",
                         i, h_C[i], expected[i]);
            cleanup();
            return EXIT_FAILURE;
        }
    }

    std::printf(
        "Tiled matrix multiplication passed for (%ux%u) * (%ux%u). C[0] = %.4f\n",
        M, K, K, N, h_C[0]);
    cleanup();
    return EXIT_SUCCESS;
}
