#include <cuda_runtime.h>
#include <cuda/atomic>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

constexpr unsigned int THREADS_PER_BLOCK = 256;

// Filter predicate: keep even values. __host__ lets the CPU reference use it too.
__host__ __device__ inline bool cond(unsigned int value)
{
    return (value & 1u) == 0u;
}

// One thread per input element. This is the simplest correct mapping:
// consecutive threads read consecutive elements, so a warp's loads are
// coalesced, and the bounds check only masks the final partial block.
//
// Note: the earlier `4 * (blockIdx.x * blockDim.x + threadIdx.x)` was not
// thread coarsening. It still did one element per thread; it just sampled
// every fourth index and skipped the other three quarters of the array.
__global__ void filterKernel(unsigned int* input , unsigned int* output , unsigned int* N , unsigned int* outputSize)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    if(i < *N)
    {
        unsigned int val = input[i];
        if(cond(val))
        {
            cuda::atomic_ref<unsigned int , cuda::thread_scope_device> outputSizeref(*outputSize);
            unsigned int j = outputSizeref.fetch_add(1,cuda::memory_order_relaxed);
            output[j] = val;
        }
    }
}

bool parseCount(const char* text, unsigned int* count)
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

    *count = static_cast<unsigned int>(parsed);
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
    if (argc == 2 && !parseCount(argv[1], &length))
    {
        std::fprintf(stderr, "Element count must be a positive integer that fits in 32 bits.\n");
        return EXIT_FAILURE;
    }

    const size_t bytes = static_cast<size_t>(length) * sizeof(unsigned int);
    unsigned int* h_input = static_cast<unsigned int*>(std::malloc(bytes));
    unsigned int* h_output = static_cast<unsigned int*>(std::malloc(bytes));
    if (h_input == nullptr || h_output == nullptr)
    {
        std::fprintf(stderr, "Failed to allocate host memory.\n");
        std::free(h_input);
        std::free(h_output);
        return EXIT_FAILURE;
    }

    std::vector<unsigned int> expected;
    expected.reserve(length);
    for (unsigned int i = 0; i < length; ++i)
    {
        h_input[i] = i;
        if (cond(h_input[i]))
        {
            expected.push_back(h_input[i]);
        }
    }

    unsigned int* d_input = nullptr;
    unsigned int* d_output = nullptr;
    unsigned int* d_N = nullptr;
    unsigned int* d_outputSize = nullptr;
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
        if (d_N != nullptr)
        {
            cudaError_t error = cudaFree(d_N);
            if (error != cudaSuccess)
            {
                std::fprintf(stderr, "cudaFree N failed: %s\n", cudaGetErrorString(error));
            }
        }
        if (d_outputSize != nullptr)
        {
            cudaError_t error = cudaFree(d_outputSize);
            if (error != cudaSuccess)
            {
                std::fprintf(stderr, "cudaFree output size failed: %s\n",
                             cudaGetErrorString(error));
            }
        }
        std::free(h_input);
        std::free(h_output);
    };

    cudaError_t error = cudaMalloc(reinterpret_cast<void**>(&d_input), bytes);
    if (error == cudaSuccess)
    {
        error = cudaMalloc(reinterpret_cast<void**>(&d_output), bytes);
    }
    if (error == cudaSuccess)
    {
        error = cudaMalloc(reinterpret_cast<void**>(&d_N), sizeof(unsigned int));
    }
    if (error == cudaSuccess)
    {
        error = cudaMalloc(reinterpret_cast<void**>(&d_outputSize), sizeof(unsigned int));
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Device allocation failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    error = cudaMemcpy(d_input, h_input, bytes, cudaMemcpyHostToDevice);
    if (error == cudaSuccess)
    {
        error = cudaMemcpy(d_N, &length, sizeof(unsigned int), cudaMemcpyHostToDevice);
    }
    if (error == cudaSuccess)
    {
        error = cudaMemset(d_outputSize, 0, sizeof(unsigned int));
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Preparing device data failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    const unsigned int blockCount =
        length / THREADS_PER_BLOCK + (length % THREADS_PER_BLOCK != 0);
    filterKernel<<<blockCount, THREADS_PER_BLOCK>>>(d_input, d_output, d_N, d_outputSize);
    error = cudaGetLastError();
    if (error == cudaSuccess)
    {
        error = cudaDeviceSynchronize();
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Filter kernel failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    unsigned int actualSize = 0;
    error = cudaMemcpy(&actualSize, d_outputSize, sizeof(unsigned int),
                       cudaMemcpyDeviceToHost);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Device-to-host copy failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }
    if (actualSize > length)
    {
        std::fprintf(stderr, "Kernel reported an invalid output size: %u (input %u).\n",
                     actualSize, length);
        cleanup();
        return EXIT_FAILURE;
    }
    if (actualSize != expected.size())
    {
        std::fprintf(stderr, "Filtered size mismatch: GPU=%u, CPU=%zu\n",
                     actualSize, expected.size());
        cleanup();
        return EXIT_FAILURE;
    }

    error = cudaMemcpy(h_output, d_output,
                       static_cast<size_t>(actualSize) * sizeof(unsigned int),
                       cudaMemcpyDeviceToHost);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Device-to-host copy failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    // The atomic fetch_add assigns output slots in a nondeterministic order, so
    // compare the two sets of values after sorting instead of comparing order.
    std::sort(h_output, h_output + actualSize);
    if (!std::equal(expected.begin(), expected.end(), h_output))
    {
        size_t index = 0;
        while (index < expected.size() && h_output[index] == expected[index])
        {
            ++index;
        }
        std::fprintf(stderr, "Filter mismatch at sorted index %zu: GPU=%u, CPU=%u\n",
                     index, h_output[index], expected[index]);
        cleanup();
        return EXIT_FAILURE;
    }

    std::printf("Filter passed for %u elements: kept %u (CPU reference %zu).\n",
                length, actualSize, expected.size());
    cleanup();
    return EXIT_SUCCESS;
}
