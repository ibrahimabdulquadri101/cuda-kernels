#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

constexpr unsigned int THREADS_PER_BLOCK = 256;

__host__ __device__ inline bool cond(unsigned int value)
{
    return (value & 1u) == 0u;
}

// Step 1: mark which input elements survive the filter.
__global__ void markKeepKernel(
    const unsigned int* input,
    unsigned int* keep,
    unsigned int N)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N)
    {
        keep[i] = cond(input[i]) ? 1u : 0u;
    }
}

// Step 2: scatter kept elements using the exclusive prefix-sum offsets.
// Input order is preserved, so this is a stable stream compaction.
__global__ void stable_filter_kernel(
    const unsigned int* input,
    const unsigned int* offsets,
    const unsigned int* keep,
    unsigned int* output,
    unsigned int N,
    unsigned int* outputSize)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N)
    {
        if (keep[i])
        {
            output[offsets[i]] = input[i];
        }
        if (i == N - 1)
        {
            *outputSize = offsets[i] + keep[i];
        }
    }
}

bool parseLength(const char* text, unsigned int* value)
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
    unsigned int length = 1u << 20;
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
    if (length > static_cast<unsigned int>(std::numeric_limits<int>::max()))
    {
        std::fprintf(stderr, "Element count must fit in a CUB int num_items argument.\n");
        return EXIT_FAILURE;
    }
    if (static_cast<size_t>(length) > std::numeric_limits<size_t>::max() /
                                           sizeof(unsigned int))
    {
        std::fprintf(stderr, "Input is too large.\n");
        return EXIT_FAILURE;
    }

    const size_t bytes = static_cast<size_t>(length) * sizeof(unsigned int);
    std::vector<unsigned int> h_input(length);
    std::vector<unsigned int> h_output(length);

    for (unsigned int i = 0; i < length; ++i)
    {
        h_input[i] = i;
    }

    unsigned int* d_input = nullptr;
    unsigned int* d_output = nullptr;
    unsigned int* d_keep = nullptr;
    unsigned int* d_offsets = nullptr;
    unsigned int* d_outputSize = nullptr;
    void* d_temp = nullptr;

    auto cleanup = [&]()
    {
        if (d_input != nullptr)
        {
            cudaError_t error = cudaFree(d_input);
            if (error != cudaSuccess)
            {
                std::fprintf(stderr, "cudaFree input failed: %s\n",
                             cudaGetErrorString(error));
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
        if (d_keep != nullptr)
        {
            cudaError_t error = cudaFree(d_keep);
            if (error != cudaSuccess)
            {
                std::fprintf(stderr, "cudaFree keep failed: %s\n",
                             cudaGetErrorString(error));
            }
        }
        if (d_offsets != nullptr)
        {
            cudaError_t error = cudaFree(d_offsets);
            if (error != cudaSuccess)
            {
                std::fprintf(stderr, "cudaFree offsets failed: %s\n",
                             cudaGetErrorString(error));
            }
        }
        if (d_outputSize != nullptr)
        {
            cudaError_t error = cudaFree(d_outputSize);
            if (error != cudaSuccess)
            {
                std::fprintf(stderr, "cudaFree outputSize failed: %s\n",
                             cudaGetErrorString(error));
            }
        }
        if (d_temp != nullptr)
        {
            cudaError_t error = cudaFree(d_temp);
            if (error != cudaSuccess)
            {
                std::fprintf(stderr, "cudaFree scan temporary storage failed: %s\n",
                             cudaGetErrorString(error));
            }
        }
    };

    cudaError_t error = cudaMalloc(reinterpret_cast<void**>(&d_input), bytes);
    if (error == cudaSuccess)
    {
        error = cudaMalloc(reinterpret_cast<void**>(&d_output), bytes);
    }
    if (error == cudaSuccess)
    {
        error = cudaMalloc(reinterpret_cast<void**>(&d_keep), bytes);
    }
    if (error == cudaSuccess)
    {
        error = cudaMalloc(reinterpret_cast<void**>(&d_offsets), bytes);
    }
    if (error == cudaSuccess)
    {
        error = cudaMalloc(reinterpret_cast<void**>(&d_outputSize),
                           sizeof(unsigned int));
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Device allocation failed: %s\n",
                     cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    error = cudaMemcpy(d_input, h_input.data(), bytes, cudaMemcpyHostToDevice);
    if (error == cudaSuccess)
    {
        error = cudaMemset(d_output, 0xFF, bytes);
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Preparing device data failed: %s\n",
                     cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    const unsigned int blockCount =
        length / THREADS_PER_BLOCK + (length % THREADS_PER_BLOCK != 0);

    markKeepKernel<<<blockCount, THREADS_PER_BLOCK>>>(d_input, d_keep, length);
    error = cudaGetLastError();
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Mark kernel failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    size_t tempBytes = 0;
    error = cub::DeviceScan::ExclusiveSum(
        nullptr, tempBytes, d_keep, d_offsets, static_cast<int>(length));
    if (error == cudaSuccess)
    {
        error = cudaMalloc(reinterpret_cast<void**>(&d_temp), tempBytes);
    }
    if (error == cudaSuccess)
    {
        error = cub::DeviceScan::ExclusiveSum(
            d_temp, tempBytes, d_keep, d_offsets, static_cast<int>(length));
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Exclusive scan failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    stable_filter_kernel<<<blockCount, THREADS_PER_BLOCK>>>(
        d_input, d_offsets, d_keep, d_output, length, d_outputSize);
    error = cudaGetLastError();
    if (error == cudaSuccess)
    {
        error = cudaDeviceSynchronize();
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Stable filter kernel failed: %s\n",
                     cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    unsigned int outputSize = 0;
    error = cudaMemcpy(&outputSize, d_outputSize, sizeof(unsigned int),
                       cudaMemcpyDeviceToHost);
    if (error == cudaSuccess)
    {
        error = cudaMemcpy(h_output.data(), d_output, bytes, cudaMemcpyDeviceToHost);
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Device-to-host copy failed: %s\n",
                     cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    const unsigned int expectedCount = (length + 1u) / 2u;
    if (outputSize != expectedCount)
    {
        std::fprintf(stderr, "Output size mismatch: GPU=%u, CPU=%u\n",
                     outputSize, expectedCount);
        cleanup();
        return EXIT_FAILURE;
    }
    for (unsigned int j = 0; j < expectedCount; ++j)
    {
        const unsigned int expectedValue = 2u * j;
        if (h_output[j] != expectedValue)
        {
            std::fprintf(stderr, "Stable output mismatch at index %u: GPU=%u, CPU=%u\n",
                         j, h_output[j], expectedValue);
            cleanup();
            return EXIT_FAILURE;
        }
    }
    for (unsigned int j = expectedCount; j < length; ++j)
    {
        if (h_output[j] != 0xFFFFFFFFu)
        {
            std::fprintf(stderr,
                         "Output sentinel overwritten at index %u: GPU=%u\n",
                         j, h_output[j]);
            cleanup();
            return EXIT_FAILURE;
        }
    }

    std::printf(
        "Stable filter passed for %u elements: kept %u (input order preserved).\n",
        length, outputSize);
    cleanup();
    return EXIT_SUCCESS;
}
