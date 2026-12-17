#include <cuda_runtime.h>

#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

__global__ void convolutionBasicKernel(float *N , float *F , float *P , int r , int width , int height)
{
    int outCol = blockIdx.x * blockDim.x + threadIdx.x;
    int outRow = blockIdx.y * blockDim.y + threadIdx.y;

    if (outRow >= height || outCol >= width)
    {
        return;
    }

    float Pvalue = 0.0f;
    int filterWidth = 2 * r + 1;

    for(int fRow = 0; fRow < filterWidth; fRow++)
    {
        for(int fCol = 0; fCol < filterWidth; fCol++)
        {
            int inRow = outRow - r + fRow;
            int inCol = outCol - r + fCol;
            if(inRow >= 0 && inRow < height && inCol >= 0 && inCol < width)
            {
                Pvalue += F[fRow * filterWidth + fCol] * N[inRow * width + inCol];
            }
        }
    }

    P[outRow * width + outCol] = Pvalue;
}

bool parseInt(const char* text, int minimum, int* value)
{
    errno = 0;
    char* end = nullptr;
    long parsed = std::strtol(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' ||
        parsed < minimum || parsed > INT_MAX)
    {
        return false;
    }

    *value = static_cast<int>(parsed);
    return true;
}

int main(int argc, char** argv)
{
    int width = 16;
    int height = 16;
    int radius = 1;

    if (argc != 1 && argc != 4)
    {
        std::fprintf(stderr, "Usage: %s [width height radius]\n", argv[0]);
        return EXIT_FAILURE;
    }

    if (argc == 4 &&
        (!parseInt(argv[1], 1, &width) ||
         !parseInt(argv[2], 1, &height) ||
         !parseInt(argv[3], 0, &radius)))
    {
        std::fprintf(stderr, "Width and height must be positive; radius must be non-negative.\n");
        return EXIT_FAILURE;
    }

    if (static_cast<size_t>(width) * height > INT_MAX ||
        radius > (INT_MAX - 1) / 2)
    {
        std::fprintf(stderr, "Dimensions or radius are too large.\n");
        return EXIT_FAILURE;
    }

    const int filterWidth = 2 * radius + 1;
    if (static_cast<size_t>(filterWidth) * filterWidth > INT_MAX)
    {
        std::fprintf(stderr, "Filter is too large.\n");
        return EXIT_FAILURE;
    }

    const size_t imageElements = static_cast<size_t>(width) * height;
    const size_t filterElements = static_cast<size_t>(filterWidth) * filterWidth;
    const size_t imageBytes = imageElements * sizeof(float);
    const size_t filterBytes = filterElements * sizeof(float);

    std::vector<float> h_N(imageElements);
    std::vector<float> h_F(
        filterElements, 1.0f / static_cast<float>(filterElements));
    std::vector<float> h_P(imageElements);
    std::vector<float> expected(imageElements, 0.0f);

    for (int row = 0; row < height; ++row)
    {
        for (int col = 0; col < width; ++col)
        {
            h_N[static_cast<size_t>(row) * width + col] =
                static_cast<float>((row + 1) * (col + 1));
        }
    }

    float* d_N = nullptr;
    float* d_F = nullptr;
    float* d_P = nullptr;
    auto cleanup = [&]()
    {
        if (d_N != nullptr)
        {
            cudaError_t error = cudaFree(d_N);
            if (error != cudaSuccess)
            {
                std::fprintf(stderr, "cudaFree N failed: %s\n", cudaGetErrorString(error));
            }
        }
        if (d_F != nullptr)
        {
            cudaError_t error = cudaFree(d_F);
            if (error != cudaSuccess)
            {
                std::fprintf(stderr, "cudaFree F failed: %s\n", cudaGetErrorString(error));
            }
        }
        if (d_P != nullptr)
        {
            cudaError_t error = cudaFree(d_P);
            if (error != cudaSuccess)
            {
                std::fprintf(stderr, "cudaFree P failed: %s\n", cudaGetErrorString(error));
            }
        }
    };

    cudaError_t error = cudaMalloc(reinterpret_cast<void**>(&d_N), imageBytes);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "cudaMalloc N failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    error = cudaMalloc(reinterpret_cast<void**>(&d_F), filterBytes);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "cudaMalloc F failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    error = cudaMalloc(reinterpret_cast<void**>(&d_P), imageBytes);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "cudaMalloc P failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    error = cudaMemcpy(d_N, h_N.data(), imageBytes, cudaMemcpyHostToDevice);
    if (error == cudaSuccess)
    {
        error = cudaMemcpy(d_F, h_F.data(), filterBytes, cudaMemcpyHostToDevice);
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Host-to-device copy failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid(
        (width - 1) / threadsPerBlock.x + 1,
        (height - 1) / threadsPerBlock.y + 1);
    convolutionBasicKernel<<<blocksPerGrid, threadsPerBlock>>>(
        d_N, d_F, d_P, radius, width, height);

    error = cudaGetLastError();
    if (error == cudaSuccess)
    {
        error = cudaDeviceSynchronize();
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Convolution kernel failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    error = cudaMemcpy(h_P.data(), d_P, imageBytes, cudaMemcpyDeviceToHost);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Device-to-host copy failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    for (int outRow = 0; outRow < height; ++outRow)
    {
        for (int outCol = 0; outCol < width; ++outCol)
        {
            float value = 0.0f;
            for (int fRow = 0; fRow < filterWidth; ++fRow)
            {
                for (int fCol = 0; fCol < filterWidth; ++fCol)
                {
                    int inRow = outRow - radius + fRow;
                    int inCol = outCol - radius + fCol;
                    if (inRow >= 0 && inRow < height && inCol >= 0 && inCol < width)
                    {
                        value += h_F[static_cast<size_t>(fRow) * filterWidth + fCol] *
                                 h_N[static_cast<size_t>(inRow) * width + inCol];
                    }
                }
            }
            expected[static_cast<size_t>(outRow) * width + outCol] = value;
        }
    }

    for (size_t i = 0; i < imageElements; ++i)
    {
        if (std::fabs(h_P[i] - expected[i]) > 1e-4f)
        {
            std::fprintf(stderr, "Result mismatch at index %zu: GPU=%f, CPU=%f\n",
                         i, h_P[i], expected[i]);
            cleanup();
            return EXIT_FAILURE;
        }
    }

    std::printf("2D convolution passed for %dx%d input (radius %d). P[0] = %.4f\n",
                width, height, radius, h_P[0]);
    cleanup();
    return EXIT_SUCCESS;
}
