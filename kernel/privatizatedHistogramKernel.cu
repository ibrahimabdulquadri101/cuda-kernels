#include <cuda_runtime.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <limits>

constexpr unsigned int NUM_BINS = 256;
constexpr unsigned int THREADS_PER_BLOCK = 256;

__global__ void privatizedHistogramKernel(
    const unsigned char* image,
    unsigned int width,
    unsigned int height,
    unsigned int* bins,
    unsigned int* bins_pool)
{
    unsigned int* privateBins =
        bins_pool + static_cast<size_t>(blockIdx.x) * NUM_BINS;

    for (unsigned int bin = threadIdx.x; bin < NUM_BINS; bin += blockDim.x)
    {
        privateBins[bin] = 0;
    }
    __syncthreads();

    const size_t pixelCount = static_cast<size_t>(width) * height;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < pixelCount;
         index += stride)
    {
        atomicAdd(&privateBins[image[index]], 1u);
    }
    __syncthreads();

    for (unsigned int bin = threadIdx.x; bin < NUM_BINS; bin += blockDim.x)
    {
        unsigned int count = privateBins[bin];
        if (count != 0)
        {
            atomicAdd(&bins[bin], count);
        }
    }
}

bool parseDimension(const char* text, unsigned int* dimension)
{
    errno = 0;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || parsed == 0 ||
        parsed > std::numeric_limits<unsigned int>::max())
    {
        return false;
    }

    *dimension = static_cast<unsigned int>(parsed);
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
        (!parseDimension(argv[1], &width) || !parseDimension(argv[2], &height)))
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

    const size_t blockCountSize =
        pixelCount / THREADS_PER_BLOCK + (pixelCount % THREADS_PER_BLOCK != 0);
    if (blockCountSize > maxSize / NUM_BINS)
    {
        std::fprintf(stderr, "Private histogram storage is too large.\n");
        return EXIT_FAILURE;
    }
    const unsigned int blockCount = static_cast<unsigned int>(blockCountSize);
    const size_t binsBytes = NUM_BINS * sizeof(unsigned int);
    const size_t poolElements = blockCountSize * NUM_BINS;
    if (poolElements > maxSize / sizeof(unsigned int))
    {
        std::fprintf(stderr, "Private histogram storage is too large.\n");
        return EXIT_FAILURE;
    }
    const size_t poolBytes = poolElements * sizeof(unsigned int);

    unsigned char* h_image =
        static_cast<unsigned char*>(std::malloc(pixelCount * sizeof(unsigned char)));
    unsigned int expected[NUM_BINS] = {};
    unsigned int actual[NUM_BINS] = {};
    if (h_image == nullptr)
    {
        std::fprintf(stderr, "Failed to allocate host image memory.\n");
        return EXIT_FAILURE;
    }

    for (size_t index = 0; index < pixelCount; ++index)
    {
        h_image[index] = static_cast<unsigned char>((index * 37 + index / width) % NUM_BINS);
        ++expected[h_image[index]];
    }

    unsigned char* d_image = nullptr;
    unsigned int* d_bins = nullptr;
    unsigned int* d_bins_pool = nullptr;
    auto cleanup = [&]()
    {
        if (d_image != nullptr)
        {
            cudaError_t error = cudaFree(d_image);
            if (error != cudaSuccess)
            {
                std::fprintf(stderr, "cudaFree image failed: %s\n", cudaGetErrorString(error));
            }
        }
        if (d_bins != nullptr)
        {
            cudaError_t error = cudaFree(d_bins);
            if (error != cudaSuccess)
            {
                std::fprintf(stderr, "cudaFree bins failed: %s\n", cudaGetErrorString(error));
            }
        }
        if (d_bins_pool != nullptr)
        {
            cudaError_t error = cudaFree(d_bins_pool);
            if (error != cudaSuccess)
            {
                std::fprintf(stderr, "cudaFree bins pool failed: %s\n",
                             cudaGetErrorString(error));
            }
        }
        std::free(h_image);
    };

    cudaError_t error = cudaMalloc(
        reinterpret_cast<void**>(&d_image), pixelCount * sizeof(unsigned char));
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "cudaMalloc image failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }
    error = cudaMalloc(reinterpret_cast<void**>(&d_bins), binsBytes);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "cudaMalloc bins failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }
    error = cudaMalloc(reinterpret_cast<void**>(&d_bins_pool), poolBytes);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "cudaMalloc bins pool failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    error = cudaMemcpy(
        d_image, h_image, pixelCount * sizeof(unsigned char), cudaMemcpyHostToDevice);
    if (error == cudaSuccess)
    {
        error = cudaMemset(d_bins, 0, binsBytes);
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Preparing device data failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    privatizedHistogramKernel<<<blockCount, THREADS_PER_BLOCK>>>(
        d_image, width, height, d_bins, d_bins_pool);
    error = cudaGetLastError();
    if (error == cudaSuccess)
    {
        error = cudaDeviceSynchronize();
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Histogram kernel failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    error = cudaMemcpy(actual, d_bins, binsBytes, cudaMemcpyDeviceToHost);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Device-to-host copy failed: %s\n", cudaGetErrorString(error));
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

    std::printf("Histogram passed for %ux%u image (%zu pixels, %u bins).\n",
                width, height, pixelCount, NUM_BINS);
    cleanup();
    return EXIT_SUCCESS;
}
