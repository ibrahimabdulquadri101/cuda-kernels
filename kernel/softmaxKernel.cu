#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

constexpr int BLOCK_SIZE = 256;

// Row-wise lower-triangular (causal) softmax over an N x N matrix.
// Row r normalizes only columns 0..r; columns r+1..N-1 are written as zero.
// S: input scores [N][N], D: row denominators [N], P: probabilities [N][N].
__global__ void softmaxKernel(float* S, float* D, float* P, int N)
{
    typedef cub::BlockReduce<float, BLOCK_SIZE> BlockReduce;
    __shared__ typename BlockReduce::TempStorage temp_store;
    __shared__ float max_or_sum;

    const int row = static_cast<int>(blockIdx.x);
    float* S_ROW = &S[row * N];

    float max_val_thread = -INFINITY;
    for (int idx = threadIdx.x; idx <= row; idx += blockDim.x)
    {
        if (S_ROW[idx] > max_val_thread)
        {
            max_val_thread = S_ROW[idx];
        }
    }
    __syncthreads();

    float max_val_row = BlockReduce(temp_store).Reduce(max_val_thread, cub::Max());
    if (threadIdx.x == 0)
    {
        max_or_sum = max_val_row;
    }
    __syncthreads();
    max_val_row = max_or_sum;

    float thread_sum = 0.0f;
    for (int idx = threadIdx.x; idx <= row; idx += blockDim.x)
    {
        thread_sum += expf(S_ROW[idx] - max_val_row);
    }
    __syncthreads();

    float sum_row = BlockReduce(temp_store).Reduce(thread_sum, cub::Sum());
    if (threadIdx.x == 0)
    {
        max_or_sum = sum_row;
    }
    __syncthreads();
    sum_row = max_or_sum;

    for (int idx = threadIdx.x; idx < N; idx += blockDim.x)
    {
        P[row * N + idx] = (idx <= row)
            ? expf(S_ROW[idx] - max_val_row) / sum_row
            : 0.0f;
    }
    if (threadIdx.x == 0)
    {
        D[row] = sum_row;
    }
}

bool parsePositiveInt(const char* text, int* value)
{
    if (text[0] == '-')
    {
        return false;
    }

    errno = 0;
    char* end = nullptr;
    const long parsed = std::strtol(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || parsed <= 0 ||
        parsed > std::numeric_limits<int>::max())
    {
        return false;
    }

    *value = static_cast<int>(parsed);
    return true;
}

int main(int argc, char** argv)
{
    int N = 512;
    if (argc > 2)
    {
        std::fprintf(stderr, "Usage: %s [N]\n", argv[0]);
        return EXIT_FAILURE;
    }
    if (argc == 2 && !parsePositiveInt(argv[1], &N))
    {
        std::fprintf(stderr, "N must be a positive integer.\n");
        return EXIT_FAILURE;
    }
    if (static_cast<long long>(N) * N > std::numeric_limits<int>::max())
    {
        std::fprintf(stderr, "Matrix is too large for 32-bit kernel indexing.\n");
        return EXIT_FAILURE;
    }

    const size_t elements = static_cast<size_t>(N) * N;
    const size_t matrixBytes = elements * sizeof(float);
    const size_t vectorBytes = static_cast<size_t>(N) * sizeof(float);

    std::vector<float> h_S(elements);
    std::vector<float> h_D(N);
    std::vector<float> h_P(elements);
    std::vector<float> expected_D(N);
    std::vector<float> expected_P(elements);

    unsigned int state = 0x12345678u;
    for (size_t i = 0; i < elements; ++i)
    {
        state = state * 1664525u + 1013904223u;
        h_S[i] = static_cast<float>((state >> 8) % 4001u) / 1000.0f - 2.0f;
    }

    for (int row = 0; row < N; ++row)
    {
        const size_t base = static_cast<size_t>(row) * N;

        float maxVal = -INFINITY;
        for (int col = 0; col <= row; ++col)
        {
            if (h_S[base + col] > maxVal)
            {
                maxVal = h_S[base + col];
            }
        }

        float sum = 0.0f;
        for (int col = 0; col <= row; ++col)
        {
            sum += std::exp(h_S[base + col] - maxVal);
        }
        expected_D[row] = sum;

        for (int col = 0; col < N; ++col)
        {
            expected_P[base + col] = (col <= row)
                ? std::exp(h_S[base + col] - maxVal) / sum
                : 0.0f;
        }
    }

    float* d_S = nullptr;
    float* d_D = nullptr;
    float* d_P = nullptr;
    auto cleanup = [&]()
    {
        if (d_S != nullptr)
        {
            cudaError_t error = cudaFree(d_S);
            if (error != cudaSuccess)
            {
                std::fprintf(stderr, "cudaFree S failed: %s\n",
                             cudaGetErrorString(error));
            }
        }
        if (d_D != nullptr)
        {
            cudaError_t error = cudaFree(d_D);
            if (error != cudaSuccess)
            {
                std::fprintf(stderr, "cudaFree D failed: %s\n",
                             cudaGetErrorString(error));
            }
        }
        if (d_P != nullptr)
        {
            cudaError_t error = cudaFree(d_P);
            if (error != cudaSuccess)
            {
                std::fprintf(stderr, "cudaFree P failed: %s\n",
                             cudaGetErrorString(error));
            }
        }
    };

    cudaError_t error = cudaMalloc(reinterpret_cast<void**>(&d_S), matrixBytes);
    if (error == cudaSuccess)
    {
        error = cudaMalloc(reinterpret_cast<void**>(&d_D), vectorBytes);
    }
    if (error == cudaSuccess)
    {
        error = cudaMalloc(reinterpret_cast<void**>(&d_P), matrixBytes);
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Device allocation failed: %s\n",
                     cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    error = cudaMemcpy(d_S, h_S.data(), matrixBytes, cudaMemcpyHostToDevice);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Host-to-device copy failed: %s\n",
                     cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    dim3 grid(static_cast<unsigned int>(N));
    dim3 block(BLOCK_SIZE);
    softmaxKernel<<<grid, block>>>(d_S, d_D, d_P, N);

    error = cudaGetLastError();
    if (error == cudaSuccess)
    {
        error = cudaDeviceSynchronize();
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Softmax kernel failed: %s\n",
                     cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    error = cudaMemcpy(h_D.data(), d_D, vectorBytes, cudaMemcpyDeviceToHost);
    if (error == cudaSuccess)
    {
        error = cudaMemcpy(h_P.data(), d_P, matrixBytes, cudaMemcpyDeviceToHost);
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Device-to-host copy failed: %s\n",
                     cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    for (int row = 0; row < N; ++row)
    {
        const float denominatorTolerance =
            1e-4f * (1.0f + std::fabs(expected_D[row]));
        if (std::fabs(h_D[row] - expected_D[row]) > denominatorTolerance)
        {
            std::fprintf(stderr,
                         "Denominator mismatch at row %d: GPU=%f, CPU=%f\n",
                         row, h_D[row], expected_D[row]);
            cleanup();
            return EXIT_FAILURE;
        }

        const size_t base = static_cast<size_t>(row) * N;
        for (int col = 0; col < N; ++col)
        {
            const size_t index = base + col;
            if (col > row)
            {
                if (h_P[index] != 0.0f)
                {
                    std::fprintf(stderr,
                                 "Masked probability mismatch at (%d, %d): GPU=%f, expected=0\n",
                                 row, col, h_P[index]);
                    cleanup();
                    return EXIT_FAILURE;
                }
                continue;
            }

            const float tolerance =
                1e-4f * (1.0f + std::fabs(expected_P[index]));
            if (std::fabs(h_P[index] - expected_P[index]) > tolerance)
            {
                std::fprintf(stderr,
                             "Probability mismatch at (%d, %d): GPU=%f, CPU=%f\n",
                             row, col, h_P[index], expected_P[index]);
                cleanup();
                return EXIT_FAILURE;
            }
        }
    }

    std::printf(
        "Softmax passed for %d x %d lower-triangular rows. "
        "D[0] = %.6f, P[0][0] = %.6f\n",
        N, N, h_D[0], h_P[0]);
    cleanup();
    return EXIT_SUCCESS;
}
