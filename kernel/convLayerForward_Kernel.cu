#include <cuda_runtime.h>

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

constexpr int TILE_WIDTH = 16;

// Direct convolution forward pass: one thread computes one output element.
// X layout: [N][C][H][W]
// F layout: [M][C][K][K]
// Y layout: [N][M][H_out][W_out], where H_out = H - K + 1, W_out = W - K + 1.
// Assumes stride 1, no padding, square KxK filters, and no bias/activation.
__global__ void convLayerForwardKernel(
    int C,
    int W_grid,
    int K,
    const float* X,
    const float* F,
    float* Y,
    int N,
    int M,
    int H,
    int W)
{
    int m = blockIdx.x;
    int h = (blockIdx.y / W_grid) * TILE_WIDTH + threadIdx.y;
    int w = (blockIdx.y % W_grid) * TILE_WIDTH + threadIdx.x;
    int n = blockIdx.z;

    const int H_out = H - K + 1;
    const int W_out = W - K + 1;

    if (m >= M || n >= N || h >= H_out || w >= W_out)
    {
        return;
    }

    float acc = 0.0f;
    for (int c = 0; c < C; c++)
    {
        for (int p = 0; p < K; p++)
        {
            for (int q = 0; q < K; q++)
            {
                const int xIndex =
                    ((n * C + c) * H + (h + p)) * W + (w + q);
                const int fIndex =
                    ((m * C + c) * K + p) * K + q;
                acc += X[xIndex] * F[fIndex];
            }
        }
    }

    const int yIndex = ((n * M + m) * H_out + h) * W_out + w;
    Y[yIndex] = acc;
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
    int N = 2;
    int C = 3;
    int H = 32;
    int W = 32;
    int M = 4;
    int K = 3;

    if (argc != 1 && argc != 7)
    {
        std::fprintf(stderr, "Usage: %s [N C H W M K]\n", argv[0]);
        return EXIT_FAILURE;
    }

    if (argc == 7 &&
        (!parsePositiveInt(argv[1], &N) ||
         !parsePositiveInt(argv[2], &C) ||
         !parsePositiveInt(argv[3], &H) ||
         !parsePositiveInt(argv[4], &W) ||
         !parsePositiveInt(argv[5], &M) ||
         !parsePositiveInt(argv[6], &K)))
    {
        std::fprintf(stderr, "N, C, H, W, M, and K must all be positive integers.\n");
        return EXIT_FAILURE;
    }

    if (K > H || K > W)
    {
        std::fprintf(stderr, "Kernel size K must not exceed input height or width.\n");
        return EXIT_FAILURE;
    }

    const int H_out = H - K + 1;
    const int W_out = W - K + 1;
    const int H_grid = static_cast<int>(
        (static_cast<long long>(H_out) + TILE_WIDTH - 1) / TILE_WIDTH);
    const int W_grid = static_cast<int>(
        (static_cast<long long>(W_out) + TILE_WIDTH - 1) / TILE_WIDTH);

    const long long inputElementsLL =
        static_cast<long long>(N) * C * H * W;
    const long long filterElementsLL =
        static_cast<long long>(M) * C * K * K;
    const long long outputElementsLL =
        static_cast<long long>(N) * M * H_out * W_out;
    const long long maxInt = std::numeric_limits<int>::max();

    if (inputElementsLL > maxInt || filterElementsLL > maxInt ||
        outputElementsLL > maxInt)
    {
        std::fprintf(stderr, "Tensor is too large for 32-bit kernel indexing.\n");
        return EXIT_FAILURE;
    }

    if (static_cast<long long>(H_grid) * W_grid > 65535 || N > 65535)
    {
        std::fprintf(stderr, "Problem size exceeds CUDA grid dimension limits.\n");
        return EXIT_FAILURE;
    }

    const size_t inputElements = static_cast<size_t>(inputElementsLL);
    const size_t filterElements = static_cast<size_t>(filterElementsLL);
    const size_t outputElements = static_cast<size_t>(outputElementsLL);

    std::vector<float> h_X(inputElements);
    std::vector<float> h_F(filterElements);
    std::vector<float> h_Y(outputElements);
    std::vector<float> expected(outputElements);

    unsigned int state = 0x12345678u;
    for (size_t i = 0; i < inputElements; ++i)
    {
        state = state * 1664525u + 1013904223u;
        h_X[i] = static_cast<float>((state >> 8) % 2001u) / 1000.0f - 1.0f;
    }
    for (size_t i = 0; i < filterElements; ++i)
    {
        state = state * 1664525u + 1013904223u;
        h_F[i] = static_cast<float>((state >> 8) % 2001u) / 1000.0f - 1.0f;
    }

    for (int n = 0; n < N; ++n)
    {
        for (int m = 0; m < M; ++m)
        {
            for (int oh = 0; oh < H_out; ++oh)
            {
                for (int ow = 0; ow < W_out; ++ow)
                {
                    float acc = 0.0f;
                    for (int c = 0; c < C; ++c)
                    {
                        for (int p = 0; p < K; ++p)
                        {
                            for (int q = 0; q < K; ++q)
                            {
                                const size_t xIndex =
                                    ((static_cast<size_t>(n) * C + c) * H +
                                     (oh + p)) *
                                        W +
                                    (ow + q);
                                const size_t fIndex =
                                    ((static_cast<size_t>(m) * C + c) * K + p) *
                                        K +
                                    q;
                                acc += h_X[xIndex] * h_F[fIndex];
                            }
                        }
                    }
                    const size_t yIndex =
                        ((static_cast<size_t>(n) * M + m) * H_out + oh) *
                            W_out +
                        ow;
                    expected[yIndex] = acc;
                }
            }
        }
    }

    float* d_X = nullptr;
    float* d_F = nullptr;
    float* d_Y = nullptr;
    auto cleanup = [&]()
    {
        if (d_X != nullptr)
        {
            cudaError_t error = cudaFree(d_X);
            if (error != cudaSuccess)
            {
                std::fprintf(stderr, "cudaFree X failed: %s\n",
                             cudaGetErrorString(error));
            }
        }
        if (d_F != nullptr)
        {
            cudaError_t error = cudaFree(d_F);
            if (error != cudaSuccess)
            {
                std::fprintf(stderr, "cudaFree F failed: %s\n",
                             cudaGetErrorString(error));
            }
        }
        if (d_Y != nullptr)
        {
            cudaError_t error = cudaFree(d_Y);
            if (error != cudaSuccess)
            {
                std::fprintf(stderr, "cudaFree Y failed: %s\n",
                             cudaGetErrorString(error));
            }
        }
    };

    const size_t inputBytes = inputElements * sizeof(float);
    const size_t filterBytes = filterElements * sizeof(float);
    const size_t outputBytes = outputElements * sizeof(float);

    cudaError_t error = cudaMalloc(reinterpret_cast<void**>(&d_X), inputBytes);
    if (error == cudaSuccess)
    {
        error = cudaMalloc(reinterpret_cast<void**>(&d_F), filterBytes);
    }
    if (error == cudaSuccess)
    {
        error = cudaMalloc(reinterpret_cast<void**>(&d_Y), outputBytes);
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Device allocation failed: %s\n",
                     cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    error = cudaMemcpy(d_X, h_X.data(), inputBytes, cudaMemcpyHostToDevice);
    if (error == cudaSuccess)
    {
        error = cudaMemcpy(d_F, h_F.data(), filterBytes, cudaMemcpyHostToDevice);
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Host-to-device copy failed: %s\n",
                     cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    dim3 threadsPerBlock(TILE_WIDTH, TILE_WIDTH);
    dim3 blocksPerGrid(
        static_cast<unsigned int>(M),
        static_cast<unsigned int>(H_grid * W_grid),
        static_cast<unsigned int>(N));

    convLayerForwardKernel<<<blocksPerGrid, threadsPerBlock>>>(
        C, W_grid, K, d_X, d_F, d_Y, N, M, H, W);

    error = cudaGetLastError();
    if (error == cudaSuccess)
    {
        error = cudaDeviceSynchronize();
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Convolution kernel failed: %s\n",
                     cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    error = cudaMemcpy(h_Y.data(), d_Y, outputBytes, cudaMemcpyDeviceToHost);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Device-to-host copy failed: %s\n",
                     cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    for (size_t i = 0; i < outputElements; ++i)
    {
        const float tolerance = 1e-4f * (1.0f + std::fabs(expected[i]));
        if (std::fabs(h_Y[i] - expected[i]) > tolerance)
        {
            std::fprintf(stderr,
                         "Convolution mismatch at index %zu: GPU=%f, CPU=%f\n",
                         i, h_Y[i], expected[i]);
            cleanup();
            return EXIT_FAILURE;
        }
    }

    std::printf(
        "Convolution forward passed for N=%d C=%d H=%d W=%d M=%d K=%d "
        "(output %dx%d). Y[0] = %.4f\n",
        N, C, H, W, M, K, H_out, W_out, h_Y[0]);
    cleanup();
    return EXIT_SUCCESS;
}
