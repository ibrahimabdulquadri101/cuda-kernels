#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

constexpr int CHANNELS = 3;

__global__ void colorToGrayConversion(
    const unsigned char* Pin,
    unsigned char* Pout,
    int width,
    int height)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= height || col >= width)
    {
        return;
    }

    int grayOffset = row * width + col;
    int rgbOffset = grayOffset * CHANNELS;

    unsigned char r = Pin[rgbOffset];
    unsigned char g = Pin[rgbOffset + 1];
    unsigned char b = Pin[rgbOffset + 2];

    Pout[grayOffset] = static_cast<unsigned char>(
        0.21f * r + 0.71f * g + 0.07f * b);
}

int main(int argc, char** argv)
{
    int width = 640;
    int height = 480;

    if (argc >= 3)
    {
        width = std::atoi(argv[1]);
        height = std::atoi(argv[2]);
    }

    if (width <= 0 || height <= 0)
    {
        std::fprintf(stderr, "Width and height must be positive.\n");
        return EXIT_FAILURE;
    }

    const size_t rgbBytes = static_cast<size_t>(width) * height * CHANNELS;
    const size_t grayBytes = static_cast<size_t>(width) * height;

    unsigned char* h_rgb = static_cast<unsigned char*>(std::malloc(rgbBytes));
    unsigned char* h_gray = static_cast<unsigned char*>(std::malloc(grayBytes));

    if (h_rgb == nullptr || h_gray == nullptr)
    {
        std::fprintf(stderr, "Failed to allocate host memory.\n");
        std::free(h_rgb);
        std::free(h_gray);
        return EXIT_FAILURE;
    }

    for (size_t i = 0; i < rgbBytes; ++i)
    {
        h_rgb[i] = static_cast<unsigned char>((i * 37) % 256);
    }

    unsigned char* d_rgb = nullptr;
    unsigned char* d_gray = nullptr;

    cudaError_t error = cudaMalloc(&d_rgb, rgbBytes);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "cudaMalloc rgb failed: %s\n", cudaGetErrorString(error));
        std::free(h_rgb);
        std::free(h_gray);
        return EXIT_FAILURE;
    }

    error = cudaMalloc(&d_gray, grayBytes);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "cudaMalloc gray failed: %s\n", cudaGetErrorString(error));
        cudaFree(d_rgb);
        std::free(h_rgb);
        std::free(h_gray);
        return EXIT_FAILURE;
    }

    error = cudaMemcpy(d_rgb, h_rgb, rgbBytes, cudaMemcpyHostToDevice);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Host-to-device copy failed: %s\n", cudaGetErrorString(error));
        cudaFree(d_rgb);
        cudaFree(d_gray);
        std::free(h_rgb);
        std::free(h_gray);
        return EXIT_FAILURE;
    }

    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid(
        (width + threadsPerBlock.x - 1) / threadsPerBlock.x,
        (height + threadsPerBlock.y - 1) / threadsPerBlock.y);

    colorToGrayConversion<<<blocksPerGrid, threadsPerBlock>>>(
        d_rgb, d_gray, width, height);

    error = cudaGetLastError();
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Kernel launch failed: %s\n", cudaGetErrorString(error));
        cudaFree(d_rgb);
        cudaFree(d_gray);
        std::free(h_rgb);
        std::free(h_gray);
        return EXIT_FAILURE;
    }

    error = cudaDeviceSynchronize();
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Kernel execution failed: %s\n", cudaGetErrorString(error));
        cudaFree(d_rgb);
        cudaFree(d_gray);
        std::free(h_rgb);
        std::free(h_gray);
        return EXIT_FAILURE;
    }

    error = cudaMemcpy(h_gray, d_gray, grayBytes, cudaMemcpyDeviceToHost);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Device-to-host copy failed: %s\n", cudaGetErrorString(error));
        cudaFree(d_rgb);
        cudaFree(d_gray);
        std::free(h_rgb);
        std::free(h_gray);
        return EXIT_FAILURE;
    }

    std::printf("Converted %dx%d image: gray[0] = %u\n",
                width, height, static_cast<unsigned int>(h_gray[0]));

    cudaFree(d_rgb);
    cudaFree(d_gray);
    std::free(h_rgb);
    std::free(h_gray);

    return EXIT_SUCCESS;
}

