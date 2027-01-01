#include <cuda_runtime.h>

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

constexpr unsigned int THREADS_PER_BLOCK = 256;

__global__ void reluKernel(const float* input, float* output, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
    {
        output[idx] = input[idx] > 0.0f ? input[idx] : 0.0f;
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
    int length = 1 << 20;
    if (argc > 2)
    {
        std::fprintf(stderr, "Usage: %s [element_count]\n", argv[0]);
        return EXIT_FAILURE;
    }
    if (argc == 2 && !parsePositiveInt(argv[1], &length))
    {
        std::fprintf(stderr, "Element count must be a positive integer.\n");
        return EXIT_FAILURE;
    }

    const size_t elements = static_cast<size_t>(length);
    if (elements > std::numeric_limits<size_t>::max() / sizeof(float))
    {
        std::fprintf(stderr, "Input is too large.\n");
        return EXIT_FAILURE;
    }
    const size_t bytes = elements * sizeof(float);

    float* h_input = nullptr;
    float* h_output = nullptr;
    std::vector<float> expected(elements);

    cudaError_t error = cudaMallocHost(reinterpret_cast<void**>(&h_input), bytes);
    if (error == cudaSuccess)
    {
        error = cudaMallocHost(reinterpret_cast<void**>(&h_output), bytes);
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Pinned host allocation failed: %s\n",
                     cudaGetErrorString(error));
        if (h_input != nullptr)
        {
            cudaFreeHost(h_input);
        }
        if (h_output != nullptr)
        {
            cudaFreeHost(h_output);
        }
        return EXIT_FAILURE;
    }

    unsigned int state = 0x12345678u;
    for (size_t i = 0; i < elements; ++i)
    {
        state = state * 1664525u + 1013904223u;
        h_input[i] = static_cast<float>(
            static_cast<int>((state >> 8) % 21u) - 10) / 10.0f;
        expected[i] = h_input[i] > 0.0f ? h_input[i] : 0.0f;
    }

    float* d_input = nullptr;
    float* d_output = nullptr;
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    auto cleanup = [&]()
    {
        if (d_input != nullptr)
        {
            cudaFree(d_input);
        }
        if (d_output != nullptr)
        {
            cudaFree(d_output);
        }
        if (start != nullptr)
        {
            cudaEventDestroy(start);
        }
        if (stop != nullptr)
        {
            cudaEventDestroy(stop);
        }
        if (h_input != nullptr)
        {
            cudaFreeHost(h_input);
        }
        if (h_output != nullptr)
        {
            cudaFreeHost(h_output);
        }
    };

    error = cudaMalloc(reinterpret_cast<void**>(&d_input), bytes);
    if (error == cudaSuccess)
    {
        error = cudaMalloc(reinterpret_cast<void**>(&d_output), bytes);
    }
    if (error == cudaSuccess)
    {
        error = cudaEventCreate(&start);
    }
    if (error == cudaSuccess)
    {
        error = cudaEventCreate(&stop);
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Device setup failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    error = cudaMemcpy(d_input, h_input, bytes, cudaMemcpyHostToDevice);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Host-to-device copy failed: %s\n",
                     cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    const unsigned int blockCount =
        static_cast<unsigned int>(elements / THREADS_PER_BLOCK +
                                  (elements % THREADS_PER_BLOCK != 0));
    error = cudaEventRecord(start);
    if (error == cudaSuccess)
    {
        reluKernel<<<blockCount, THREADS_PER_BLOCK>>>(d_input, d_output, length);
        error = cudaGetLastError();
    }
    if (error == cudaSuccess)
    {
        error = cudaEventRecord(stop);
    }
    if (error == cudaSuccess)
    {
        error = cudaEventSynchronize(stop);
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "ReLU kernel failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    float elapsedMs = 0.0f;
    error = cudaEventElapsedTime(&elapsedMs, start, stop);
    if (error == cudaSuccess)
    {
        error = cudaMemcpy(h_output, d_output, bytes, cudaMemcpyDeviceToHost);
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Result copy failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    for (size_t i = 0; i < elements; ++i)
    {
        if (std::fabs(h_output[i] - expected[i]) > 1e-6f)
        {
            std::fprintf(stderr, "ReLU mismatch at index %zu: GPU=%f, CPU=%f\n",
                         i, h_output[i], expected[i]);
            cleanup();
            return EXIT_FAILURE;
        }
    }

    std::printf("ReLU passed for %d elements in %.3f ms. output[0] = %.2f\n",
                length, elapsedMs, h_output[0]);
    cleanup();
    return EXIT_SUCCESS;
}
