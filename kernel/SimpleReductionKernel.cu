#include <cuda_runtime.h>

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

constexpr unsigned int THREADS_PER_BLOCK = 256;

__global__ void simpleReductionKernel(
    float* output,
    const float* input,
    size_t length)
{
    extern __shared__ float partialSums[];

    float threadSum = 0.0f;
    for (size_t i = threadIdx.x; i < length; i += blockDim.x)
    {
        threadSum += input[i];
    }

    partialSums[threadIdx.x] = threadSum;
    __syncthreads();

    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (threadIdx.x < stride)
        {
            partialSums[threadIdx.x] += partialSums[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0)
    {
        output[0] = partialSums[0];
    }
}

bool parseLength(const char* text, size_t* length)
{
    if (text[0] == '-')
    {
        return false;
    }

    errno = 0;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || parsed == 0 ||
        parsed > std::numeric_limits<size_t>::max())
    {
        return false;
    }

    *length = static_cast<size_t>(parsed);
    return true;
}

int main(int argc, char** argv)
{
    size_t length = 1u << 20;
    if (argc > 2)
    {
        std::fprintf(stderr, "Usage: %s [element_count]\n", argv[0]);
        return EXIT_FAILURE;
    }
    if (argc == 2 && !parseLength(argv[1], &length))
    {
        std::fprintf(stderr, "Element count must be a positive integer.\n");
        return EXIT_FAILURE;
    }
    if (length > std::numeric_limits<size_t>::max() / sizeof(float))
    {
        std::fprintf(stderr, "Input is too large.\n");
        return EXIT_FAILURE;
    }

    const size_t bytes = length * sizeof(float);
    float* h_input = static_cast<float*>(std::malloc(bytes));
    if (h_input == nullptr)
    {
        std::fprintf(stderr, "Failed to allocate host input memory.\n");
        return EXIT_FAILURE;
    }

    double expected = 0.0;
    for (size_t i = 0; i < length; ++i)
    {
        h_input[i] = static_cast<float>(static_cast<int>(i % 101) - 50) * 0.125f;
        expected += h_input[i];
    }

    float* d_input = nullptr;
    float* d_output = nullptr;
    auto cleanup = [&]()
    {
        if (d_input != nullptr)
        {
            cudaError_t error = cudaFree(d_input);
            if (error != cudaSuccess)
            {
                std::fprintf(stderr, "cudaFree input failed: %s\n", cudaGetErrorString(error));
            }
        }
        if (d_output != nullptr)
        {
            cudaError_t error = cudaFree(d_output);
            if (error != cudaSuccess)
            {
                std::fprintf(stderr, "cudaFree output failed: %s\n",
                             cudaGetErrorString(error));
            }
        }
        std::free(h_input);
    };

    cudaError_t error = cudaMalloc(reinterpret_cast<void**>(&d_input), bytes);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "cudaMalloc input failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    error = cudaMalloc(reinterpret_cast<void**>(&d_output), sizeof(float));
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "cudaMalloc output failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    error = cudaMemcpy(d_input, h_input, bytes, cudaMemcpyHostToDevice);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Host-to-device copy failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    simpleReductionKernel<<<1, THREADS_PER_BLOCK, THREADS_PER_BLOCK * sizeof(float)>>>(
        d_output, d_input, length);
    error = cudaGetLastError();
    if (error == cudaSuccess)
    {
        error = cudaDeviceSynchronize();
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Reduction kernel failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    float actual = 0.0f;
    error = cudaMemcpy(&actual, d_output, sizeof(float), cudaMemcpyDeviceToHost);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Device-to-host copy failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    const double tolerance = 1e-3 + std::fabs(expected) * 1e-5;
    if (std::fabs(static_cast<double>(actual) - expected) > tolerance)
    {
        std::fprintf(stderr, "Reduction mismatch: GPU=%.9g, CPU=%.12g\n",
                     actual, expected);
        cleanup();
        return EXIT_FAILURE;
    }

    std::printf("Reduction passed for %zu elements. Sum = %.9g\n", length, actual);
    cleanup();
    return EXIT_SUCCESS;
}
