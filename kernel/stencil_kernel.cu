#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

__host__ __device__ inline float applyStencil(
    float center,
    float xMinus,
    float xPlus,
    float yMinus,
    float yPlus,
    float zMinus,
    float zPlus)
{
    return 0.5f * center +
           (xMinus + xPlus + yMinus + yPlus + zMinus + zPlus) / 12.0f;
}

__global__ void stencil_kernel(const float* in, float* out, unsigned int N)
{
    unsigned int i = blockIdx.z * blockDim.z + threadIdx.z;
    unsigned int j = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int k = blockIdx.x * blockDim.x + threadIdx.x;

    if (N < 3 || i == 0 || i >= N - 1 ||
        j == 0 || j >= N - 1 || k == 0 || k >= N - 1)
    {
        return;
    }

    const size_t index = static_cast<size_t>(i) * N * N +
                         static_cast<size_t>(j) * N + k;
    const size_t plane = static_cast<size_t>(N) * N;
    out[index] = applyStencil(
        in[index],
        in[index - 1],
        in[index + 1],
        in[index - N],
        in[index + N],
        in[index - plane],
        in[index + plane]);
}

int main(int argc, char** argv)
{
    unsigned int N = 32;
    if (argc > 2)
    {
        std::fprintf(stderr, "Usage: %s [dimension]\n", argv[0]);
        return EXIT_FAILURE;
    }

    if (argc == 2)
    {
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(argv[1], &end, 10);
        if (end == argv[1] || *end != '\0' || parsed < 3 ||
            parsed > std::numeric_limits<unsigned int>::max())
        {
            std::fprintf(stderr, "Dimension must be an integer of at least 3.\n");
            return EXIT_FAILURE;
        }
        N = static_cast<unsigned int>(parsed);
    }

    const size_t dimension = N;
    const size_t maxSize = std::numeric_limits<size_t>::max();
    if (dimension > maxSize / dimension ||
        dimension * dimension > maxSize / dimension)
    {
        std::fprintf(stderr, "Dimension is too large.\n");
        return EXIT_FAILURE;
    }

    const size_t elements = dimension * dimension * dimension;
    if (elements > maxSize / sizeof(float))
    {
        std::fprintf(stderr, "Input volume is too large.\n");
        return EXIT_FAILURE;
    }
    const size_t bytes = elements * sizeof(float);

    float* h_in = static_cast<float*>(std::malloc(bytes));
    float* h_out = static_cast<float*>(std::malloc(bytes));
    float* h_expected = static_cast<float*>(std::malloc(bytes));
    if (h_in == nullptr || h_out == nullptr || h_expected == nullptr)
    {
        std::fprintf(stderr, "Failed to allocate host memory.\n");
        std::free(h_in);
        std::free(h_out);
        std::free(h_expected);
        return EXIT_FAILURE;
    }

    for (size_t index = 0; index < elements; ++index)
    {
        h_in[index] = static_cast<float>(index % 101) / 101.0f;
    }
    std::memcpy(h_out, h_in, bytes);
    std::memcpy(h_expected, h_in, bytes);

    for (unsigned int i = 1; i < N - 1; ++i)
    {
        for (unsigned int j = 1; j < N - 1; ++j)
        {
            for (unsigned int k = 1; k < N - 1; ++k)
            {
                const size_t index = static_cast<size_t>(i) * N * N +
                                     static_cast<size_t>(j) * N + k;
                const size_t plane = static_cast<size_t>(N) * N;
                h_expected[index] = applyStencil(
                    h_in[index],
                    h_in[index - 1],
                    h_in[index + 1],
                    h_in[index - N],
                    h_in[index + N],
                    h_in[index - plane],
                    h_in[index + plane]);
            }
        }
    }

    float* d_in = nullptr;
    float* d_out = nullptr;
    auto cleanup = [&]()
    {
        if (d_in != nullptr)
        {
            cudaError_t error = cudaFree(d_in);
            if (error != cudaSuccess)
            {
                std::fprintf(stderr, "cudaFree input failed: %s\n", cudaGetErrorString(error));
            }
        }
        if (d_out != nullptr)
        {
            cudaError_t error = cudaFree(d_out);
            if (error != cudaSuccess)
            {
                std::fprintf(stderr, "cudaFree output failed: %s\n", cudaGetErrorString(error));
            }
        }
        std::free(h_in);
        std::free(h_out);
        std::free(h_expected);
    };

    cudaError_t error = cudaMalloc(reinterpret_cast<void**>(&d_in), bytes);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "cudaMalloc input failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    error = cudaMalloc(reinterpret_cast<void**>(&d_out), bytes);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "cudaMalloc output failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    error = cudaMemcpy(d_in, h_in, bytes, cudaMemcpyHostToDevice);
    if (error == cudaSuccess)
    {
        error = cudaMemcpy(d_out, h_out, bytes, cudaMemcpyHostToDevice);
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Host-to-device copy failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    constexpr unsigned int blockSize = 8;
    const dim3 threadsPerBlock(blockSize, blockSize, blockSize);
    const unsigned int gridSize = (N - 1) / blockSize + 1;
    const dim3 blocksPerGrid(gridSize, gridSize, gridSize);
    stencil_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_in, d_out, N);

    error = cudaGetLastError();
    if (error == cudaSuccess)
    {
        error = cudaDeviceSynchronize();
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Stencil kernel failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    error = cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Device-to-host copy failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    for (size_t index = 0; index < elements; ++index)
    {
        if (std::fabs(h_out[index] - h_expected[index]) > 1e-5f)
        {
            std::fprintf(stderr, "Result mismatch at index %zu: GPU=%f, CPU=%f\n",
                         index, h_out[index], h_expected[index]);
            cleanup();
            return EXIT_FAILURE;
        }
    }

    std::printf("3D stencil passed for %ux%ux%u input. out[0] = %.6f\n",
                N, N, N, h_out[0]);
    cleanup();
    return EXIT_SUCCESS;
}
