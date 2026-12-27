#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

constexpr unsigned int THREADS_PER_BLOCK = 256;

// One phase of odd-even transposition sort.
// oddStep == 0 compares pairs (0,1), (2,3), ...
// oddStep == 1 compares pairs (1,2), (3,4), ...
// The pairs within a phase are disjoint, so threads in the same phase never
// touch the same element. The host alternates phases and synchronizes between
// them.
__global__ void sortKernel(unsigned int* data , unsigned int* N , unsigned int* hasChanged , unsigned int oddStep)
{
    const unsigned int n = *N;
    unsigned int i = 2 * (blockIdx.x * blockDim.x + threadIdx.x) + (oddStep ? 1u : 0u);
    if(i < n && n - i > 1)
    {
        if(data[i] > data[i + 1])
        {
            unsigned int tmp = data[i];
            data[i] = data[i + 1];
            data[i + 1] = tmp;
            atomicExch(hasChanged, 1u);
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
    unsigned int length = 1u << 10;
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
    if (static_cast<size_t>(length) >
        std::numeric_limits<size_t>::max() / sizeof(unsigned int))
    {
        std::fprintf(stderr, "Input is too large.\n");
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

    unsigned int state = 0x12345678u;
    for (unsigned int i = 0; i < length; ++i)
    {
        state = state * 1664525u + 1013904223u;
        h_input[i] = state;
    }

    std::vector<unsigned int> expected(h_input, h_input + length);
    std::sort(expected.begin(), expected.end());

    unsigned int* d_data = nullptr;
    unsigned int* d_N = nullptr;
    unsigned int* d_hasChanged = nullptr;
    auto cleanup = [&]()
    {
        if (d_data != nullptr)
        {
            cudaError_t error = cudaFree(d_data);
            if (error != cudaSuccess)
            {
                std::fprintf(stderr, "cudaFree data failed: %s\n", cudaGetErrorString(error));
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
        if (d_hasChanged != nullptr)
        {
            cudaError_t error = cudaFree(d_hasChanged);
            if (error != cudaSuccess)
            {
                std::fprintf(stderr, "cudaFree change flag failed: %s\n",
                             cudaGetErrorString(error));
            }
        }
        std::free(h_input);
        std::free(h_output);
    };

    cudaError_t error = cudaMalloc(reinterpret_cast<void**>(&d_data), bytes);
    if (error == cudaSuccess)
    {
        error = cudaMalloc(reinterpret_cast<void**>(&d_N), sizeof(unsigned int));
    }
    if (error == cudaSuccess)
    {
        error = cudaMalloc(reinterpret_cast<void**>(&d_hasChanged), sizeof(unsigned int));
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Device allocation failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    error = cudaMemcpy(d_data, h_input, bytes, cudaMemcpyHostToDevice);
    if (error == cudaSuccess)
    {
        error = cudaMemcpy(d_N, &length, sizeof(unsigned int), cudaMemcpyHostToDevice);
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Host-to-device copy failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    // One thread per pair. Each parity needs at most ceil(length / 2) threads.
    const unsigned int pairThreads = length / 2 + (length % 2 != 0);
    const unsigned int blockCount =
        pairThreads / THREADS_PER_BLOCK + (pairThreads % THREADS_PER_BLOCK != 0);

    // N phases of odd-even transposition sort always suffice. Stop earlier once
    // a full even+odd cycle makes no swaps (two consecutive phases unchanged).
    unsigned int phase = 0;
    unsigned int noChangePhases = 0;
    const unsigned int maxPhases = length;
    while (phase < maxPhases && noChangePhases < 2)
    {
        error = cudaMemset(d_hasChanged, 0, sizeof(unsigned int));
        if (error != cudaSuccess)
        {
            std::fprintf(stderr, "Resetting change flag failed: %s\n",
                         cudaGetErrorString(error));
            cleanup();
            return EXIT_FAILURE;
        }

        const unsigned int oddStep = phase & 1u;
        sortKernel<<<blockCount, THREADS_PER_BLOCK>>>(
            d_data, d_N, d_hasChanged, oddStep);
        error = cudaGetLastError();
        if (error == cudaSuccess)
        {
            error = cudaDeviceSynchronize();
        }
        if (error != cudaSuccess)
        {
            std::fprintf(stderr, "Sort kernel failed: %s\n", cudaGetErrorString(error));
            cleanup();
            return EXIT_FAILURE;
        }

        unsigned int changed = 0;
        error = cudaMemcpy(&changed, d_hasChanged, sizeof(unsigned int),
                           cudaMemcpyDeviceToHost);
        if (error != cudaSuccess)
        {
            std::fprintf(stderr, "Device-to-host copy failed: %s\n",
                         cudaGetErrorString(error));
            cleanup();
            return EXIT_FAILURE;
        }

        if (changed != 0)
        {
            noChangePhases = 0;
        }
        else
        {
            ++noChangePhases;
        }
        ++phase;
    }

    error = cudaMemcpy(h_output, d_data, bytes, cudaMemcpyDeviceToHost);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Device-to-host copy failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    for (size_t i = 0; i < length; ++i)
    {
        if (h_output[i] != expected[i])
        {
            std::fprintf(stderr, "Sort mismatch at index %zu: GPU=%u, CPU=%u\n",
                         i, h_output[i], expected[i]);
            cleanup();
            return EXIT_FAILURE;
        }
    }

    std::printf("Sort passed for %u elements in %u phases. First=%u, Last=%u\n",
                length, phase, h_output[0], h_output[length - 1]);
    cleanup();
    return EXIT_SUCCESS;
}
