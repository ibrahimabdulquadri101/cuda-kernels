#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <curand_kernel.h>

#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d code=%d(%s) \"%s\"\n", \
                __FILE__, __LINE__, err, cudaGetErrorString(err), #call); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

__global__ void fillRandom(float* a , unsigned long long seed , int n , float low , float high)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < n)
    {
        curandState state;
        curand_init(seed, idx, 0, &state);
        float u = curand_uniform(&state);
        a[idx] = low + u * (high - low);
    }
}

bool approxEqual(const float* a , const float* b , float eps , int n)
{
        for(int i=0; i<n; i++)
    {
        if(fabs(a[i] -b[i]) > eps)
        {
            printf("Index %d mismatch: %f != %f", i, a[i], b[i]);
            return false;
        }
    }
    return true;
}

struct CudaTimer {
    cudaEvent_t start_event, stop_event;

    // 1. Create events
    CudaTimer() {
        cudaEventCreate(&start_event);
        cudaEventCreate(&stop_event);
    }

    // 5. Destroy events automatically on scope exit
    ~CudaTimer() {
        cudaEventDestroy(start_event);
        cudaEventDestroy(stop_event);
    }

    // 2. Record start
    void start() {
        cudaEventRecord(start_event, 0);
    }

    // 3. Record stop and 4. Synchronize
    void stop() {
        cudaEventRecord(stop_event, 0);
        cudaEventSynchronize(stop_event);
    }

    // 5. Get elapsed time in milliseconds
    float elapsed() {
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start_event, stop_event);
        return ms;
    }
};

void reluCPU(const float* in , float* out ,int n)
{
    for(const i = 0; i < n; i++)
    {
        out[i] = in[i] > 0 ? in[1]:0;
    }
}

__global__ void reluKernel(const float* in , float* out , int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < n)
    {
        out[i] = in[i] > 0 ? in[1]:0;
    }
}

void runRelu(int n , const float* custom_input = nullptr)
{
    size_t bytes = static_cast<size_t>(n) * sizeof(float);

    float *h_in_pinned = nullptr, *h_out_pinned = nullptr, *h_ref = nullptr;
    float *d_in = nullptr, *d_out = nullptr;

    cudaMallocHost(&h_in_pinned, bytes);
    cudaMallocHost(&h_out_pinned, bytes);
    h_ref = new float[n];

    cudaMalloc(&d_in, bytes);
    cudaMalloc(&d_out, bytes);

    int threads = 256;
    int blocks = (n + threads - 1) / threads;

    if (custom_input != nullptr) {
        for (int i = 0; i < n; i++) {
            h_in_pinned[i] = custom_input[i];
        }
        cudaMemcpy(d_in, h_in_pinned, bytes, cudaMemcpyHostToDevice);
    } else {
        fillRandom<<<blocks, threads>>>(d_in, n, -1.0f, 1.0f, 1234ULL);
        cudaMemcpy(h_in_pinned, d_in, bytes, cudaMemcpyDeviceToHost);
    }

    reluKernel<<<blocks, threads>>>(d_in, d_out, n);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("Kernel launch error: %s\n", cudaGetErrorString(err));
    }
    cudaDeviceSynchronize();

    cudaMemcpy(h_out_pinned, d_out, bytes, cudaMemcpyDeviceToHost);
    reluCPU(h_in_pinned, h_ref, n);

    if (custom_input != nullptr) {
        printf("Before: ");
        for (int i = 0; i < n; i++) printf("%.1f ", h_in_pinned[i]);
        printf("\nAfter:  ");
        for (int i = 0; i < n; i++) printf("%.1f ", h_out_pinned[i]);
        printf("\n");
    }

    bool passed = approxEqual(h_out_pinned, h_ref, 1e-6f, n);
    printf("ReLU (n=%d): %s\n", n, passed ? "PASS" : "FAIL");

    cudaFree(d_in);
    cudaFree(d_out);
    cudaFreeHost(h_in_pinned);
    cudaFreeHost(h_out_pinned);
    delete[] h_ref;
}

int main()
{
    float sample[8] = {-2.0f, -1.0f, 0.0f, 1.0f, 2.0f, -3.0f, 4.0f, -5.0f};
    runRelu(8, sample);
    runRelu(1 << 20);
    return 1;
}