#include <cuda_runtime.h>
#include <cuda/atomic>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

constexpr unsigned int NUM_BINS = 256;
constexpr unsigned int THREADS_PER_BLOCK = 256;

// Basic histogram: one thread per pixel and one global atomic increment per pixel.
__global__ void basicHistogramKernel(
    unsigned int* bins,
    unsigned int width,
    unsigned int height,
    const unsigned char* image)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int pixelCount = width * height;
    if (i < pixelCount)
    {
        const unsigned char bin = image[i];
        cuda::atomic_ref<unsigned int, cuda::thread_scope_device> binRef(bins[bin]);
        binRef.fetch_add(1u, cuda::memory_order_relaxed);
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
    unsigned int width = 640;
    unsigned int height = 480;

    if (argc != 1 && argc != 3)
    {
        std::fprintf(stderr, "Usage: %s [width height]\n", argv[0]);
        return EXIT_FAILURE;
    }
    if (argc == 3 &&
        (!parsePositiveInt(argv[1], &width) || !parsePositiveInt(argv[2], &height)))
    {
        std::fprintf(stderr, "Width and height must be positive integers.\n");
        return EXIT_FAILURE;
    }

    const size_t maxSize = std::numeric_limits<size_t>::max();
    if (static_cast<size_t>(width) > maxSize / height)
    {
        std::fprintf(stderr, "Image dimensions are too large.\n");
        return EXIT_FAILURE;
    }
    const size_t pixelCount = static_cast<size_t>(width) * height;
    if (pixelCount > std::numeric_limits<unsigned int>::max() ||
        pixelCount > maxSize / sizeof(unsigned char))
    {
        std::fprintf(stderr, "Image contains too many pixels.\n");
        return EXIT_FAILURE;
    }

    const size_t imageBytes = pixelCount * sizeof(unsigned char);
    const size_t binsBytes = NUM_BINS * sizeof(unsigned int);
    const size_t blockCountSize =
        pixelCount / THREADS_PER_BLOCK + (pixelCount % THREADS_PER_BLOCK != 0);
    if (blockCountSize > std::numeric_limits<unsigned int>::max())
    {
        std::fprintf(stderr, "Image requires too many blocks.\n");
        return EXIT_FAILURE;
    }
    const unsigned int blockCount = static_cast<unsigned int>(blockCountSize);

    std::vector<unsigned char> h_image(pixelCount);
    std::vector<unsigned int> expected(NUM_BINS, 0);
    std::vector<unsigned int> actual(NUM_BINS, 0);

    for (size_t i = 0; i < pixelCount; ++i)
    {
        h_image[i] = static_cast<unsigned char>((i * 37u + i / width) % NUM_BINS);
        ++expected[h_image[i]];
    }

    unsigned char* d_image = nullptr;
    unsigned int* d_bins = nullptr;
    auto cleanup = [&]()
    {
        if (d_image != nullptr)
        {
            cudaError_t error = cudaFree(d_image);
            if (error != cudaSuccess)
            {
                std::fprintf(stderr, "cudaFree image failed: %s\n",
                             cudaGetErrorString(error));
            }
        }
        if (d_bins != nullptr)
        {
            cudaError_t error = cudaFree(d_bins);
            if (error != cudaSuccess)
            {
                std::fprintf(stderr, "cudaFree bins failed: %s\n",
                             cudaGetErrorString(error));
            }
        }
    };

    cudaError_t error = cudaMalloc(reinterpret_cast<void**>(&d_image), imageBytes);
    if (error == cudaSuccess)
    {
        error = cudaMalloc(reinterpret_cast<void**>(&d_bins), binsBytes);
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Device allocation failed: %s\n",
                     cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    error = cudaMemcpy(d_image, h_image.data(), imageBytes, cudaMemcpyHostToDevice);
    if (error == cudaSuccess)
    {
        error = cudaMemset(d_bins, 0, binsBytes);
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Preparing device data failed: %s\n",
                     cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    basicHistogramKernel<<<blockCount, THREADS_PER_BLOCK>>>(
        d_bins, width, height, d_image);
    error = cudaGetLastError();
    if (error == cudaSuccess)
    {
        error = cudaDeviceSynchronize();
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Histogram kernel failed: %s\n",
                     cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    error = cudaMemcpy(actual.data(), d_bins, binsBytes, cudaMemcpyDeviceToHost);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Device-to-host copy failed: %s\n",
                     cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    for (unsigned int bin = 0; bin < NUM_BINS; ++bin)
    {
        if (actual[bin] != expected[bin])
        {
            std::fprintf(stderr, "Bin %u mismatch: GPU=%u, CPU=%u\n",
                         bin, actual[bin], expected[bin]);
            cleanup();
            return EXIT_FAILURE;
        }
    }

    std::printf(
        "Basic histogram passed for %ux%u image (%zu pixels). Bin 0 count = %u\n",
        width, height, pixelCount, actual[0]);
    cleanup();
    return EXIT_SUCCESS;
}
