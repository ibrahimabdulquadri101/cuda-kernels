#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

__global__ void matrixMulKernel(
    const float* M,
    const float* N,
    float* P,
    int width)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < width && col < width)
    {
        float Pvalue = 0.0f;

        for (int i = 0; i < width; ++i)
        {
            Pvalue += M[row * width + i] * N[i * width + col];
        }

        P[row * width + col] = Pvalue;
    }
}

int main(int argc, char** argv)
{
    int width = 16;

    if (argc >= 2)
    {
        width = std::atoi(argv[1]);
    }

    if (width <= 0)
    {
        std::fprintf(stderr, "Matrix width must be positive.\n");
        return EXIT_FAILURE;
    }

    size_t bytes = static_cast<size_t>(width) * width * sizeof(float);

    float* h_M = static_cast<float*>(std::malloc(bytes));
    float* h_N = static_cast<float*>(std::malloc(bytes));
    float* h_P = static_cast<float*>(std::malloc(bytes));

    if (h_M == nullptr || h_N == nullptr || h_P == nullptr)
    {
        std::fprintf(stderr, "Failed to allocate host memory.\n");
        std::free(h_M);
        std::free(h_N);
        std::free(h_P);
        return EXIT_FAILURE;
    }

    for (int row = 0; row < width; ++row)
    {
        for (int col = 0; col < width; ++col)
        {
            h_M[row * width + col] = static_cast<float>(row + 1);
            h_N[row * width + col] = static_cast<float>(col + 1);
        }
    }

    float* d_M = nullptr;
    float* d_N = nullptr;
    float* d_P = nullptr;

    cudaError_t error = cudaMalloc(&d_M, bytes);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "cudaMalloc M failed: %s\n", cudaGetErrorString(error));
        std::free(h_M);
        std::free(h_N);
        std::free(h_P);
        return EXIT_FAILURE;
    }

    error = cudaMalloc(&d_N, bytes);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "cudaMalloc N failed: %s\n", cudaGetErrorString(error));
        cudaFree(d_M);
        std::free(h_M);
        std::free(h_N);
        std::free(h_P);
        return EXIT_FAILURE;
    }

    error = cudaMalloc(&d_P, bytes);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "cudaMalloc P failed: %s\n", cudaGetErrorString(error));
        cudaFree(d_M);
        cudaFree(d_N);
        std::free(h_M);
        std::free(h_N);
        std::free(h_P);
        return EXIT_FAILURE;
    }

    error = cudaMemcpy(d_M, h_M, bytes, cudaMemcpyHostToDevice);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Host-to-device copy M failed: %s\n", cudaGetErrorString(error));
        cudaFree(d_M);
        cudaFree(d_N);
        cudaFree(d_P);
        std::free(h_M);
        std::free(h_N);
        std::free(h_P);
        return EXIT_FAILURE;
    }

    error = cudaMemcpy(d_N, h_N, bytes, cudaMemcpyHostToDevice);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Host-to-device copy N failed: %s\n", cudaGetErrorString(error));
        cudaFree(d_M);
        cudaFree(d_N);
        cudaFree(d_P);
        std::free(h_M);
        std::free(h_N);
        std::free(h_P);
        return EXIT_FAILURE;
    }

    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid(
        (width + threadsPerBlock.x - 1) / threadsPerBlock.x,
        (width + threadsPerBlock.y - 1) / threadsPerBlock.y);

    matrixMulKernel<<<blocksPerGrid, threadsPerBlock>>>(d_M, d_N, d_P, width);

    error = cudaGetLastError();
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Kernel launch failed: %s\n", cudaGetErrorString(error));
        cudaFree(d_M);
        cudaFree(d_N);
        cudaFree(d_P);
        std::free(h_M);
        std::free(h_N);
        std::free(h_P);
        return EXIT_FAILURE;
    }

    error = cudaDeviceSynchronize();
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Kernel execution failed: %s\n", cudaGetErrorString(error));
        cudaFree(d_M);
        cudaFree(d_N);
        cudaFree(d_P);
        std::free(h_M);
        std::free(h_N);
        std::free(h_P);
        return EXIT_FAILURE;
    }

    error = cudaMemcpy(h_P, d_P, bytes, cudaMemcpyDeviceToHost);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Device-to-host copy failed: %s\n", cudaGetErrorString(error));
        cudaFree(d_M);
        cudaFree(d_N);
        cudaFree(d_P);
        std::free(h_M);
        std::free(h_N);
        std::free(h_P);
        return EXIT_FAILURE;
    }

    std::printf("Matrix multiplication completed for %dx%d matrices. P[0] = %.1f\n",
                width, width, h_P[0]);

    cudaFree(d_M);
    cudaFree(d_N);
    cudaFree(d_P);
    std::free(h_M);
    std::free(h_N);
    std::free(h_P);

    return EXIT_SUCCESS;
}