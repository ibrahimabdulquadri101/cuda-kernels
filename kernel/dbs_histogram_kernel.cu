#include <cuda_runtime.h>
#include <cooperative_groups.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#if CUDART_VERSION < 12000
#error "dbs_histogram_kernel.cu requires CUDA 12.0 or newer."
#endif

constexpr int NUM_BINS = 256;
constexpr int CLUSTER_SIZE = 4;
constexpr int BINS_PER_BLOCK = NUM_BINS / CLUSTER_SIZE;
constexpr int THREADS_PER_BLOCK = 256;
constexpr int GRID_BLOCKS = 64;  // Must be a multiple of CLUSTER_SIZE.

// Distributed block shared histogram.
// Each block in a cluster owns one slice of shared-memory bins. Input elements
// map to a destination block in their cluster using cluster.map_shared_rank,
// are counted with shared-memory atomics, and each cluster flushes its slices
// to the global histogram. Multiple clusters merge via global atomics.
__global__ void clusterHist_kernel(
    int* bins,
    int nbin,
    int bins_per_block,
    const int* __restrict__ input,
    size_t arraySize)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    extern __shared__ int smem[];
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    const unsigned int blockRank = cluster.block_rank();
    const int cluster_size = static_cast<int>(cluster.dim_blocks().x);

    for (int i = threadIdx.x; i < bins_per_block; i += blockDim.x)
    {
        smem[i] = 0;
    }
    cluster.sync();

    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < arraySize; i += stride)
    {
        int ldata = input[i];
        int binid = ldata;
        if (binid < 0)
        {
            binid = 0;
        }
        else if (binid >= nbin)
        {
            binid = nbin - 1;
        }

        const int dst_block = binid / bins_per_block;
        const int dst_offset = binid % bins_per_block;
        if (dst_block >= cluster_size)
        {
            continue;
        }
        int* dst_smem = cluster.map_shared_rank(
            smem, static_cast<unsigned int>(dst_block));
        atomicAdd(dst_smem + dst_offset, 1);
    }
    cluster.sync();

    int* lbins = bins + static_cast<size_t>(blockRank) * bins_per_block;
    for (int i = threadIdx.x; i < bins_per_block; i += blockDim.x)
    {
        const int count = smem[i];
        if (count != 0)
        {
            atomicAdd(&lbins[i], count);
        }
    }
#endif
}

bool parseLength(const char* text, size_t* value)
{
    if (text[0] == '-')
    {
        return false;
    }

    errno = 0;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || parsed == 0 ||
        parsed > std::numeric_limits<size_t>::max())
    {
        return false;
    }

    *value = static_cast<size_t>(parsed);
    return true;
}

int main(int argc, char** argv)
{
    size_t arraySize = 1u << 20;
    if (argc > 2)
    {
        std::fprintf(stderr, "Usage: %s [element_count]\n", argv[0]);
        return EXIT_FAILURE;
    }
    if (argc == 2 && !parseLength(argv[1], &arraySize))
    {
        std::fprintf(stderr, "Element count must be a positive integer.\n");
        return EXIT_FAILURE;
    }
    if (arraySize > std::numeric_limits<size_t>::max() / sizeof(int))
    {
        std::fprintf(stderr, "Input is too large.\n");
        return EXIT_FAILURE;
    }

    int major = 0;
    cudaError_t error = cudaDeviceGetAttribute(
        &major, cudaDevAttrComputeCapabilityMajor, 0);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Failed to query compute capability: %s\n",
                     cudaGetErrorString(error));
        return EXIT_FAILURE;
    }
    if (major < 9)
    {
        std::fprintf(stderr,
                     "This kernel requires compute capability 9.0+ (Hopper or newer).\n");
        return EXIT_FAILURE;
    }

    const size_t inputBytes = arraySize * sizeof(int);
    const size_t binsBytes = static_cast<size_t>(NUM_BINS) * sizeof(int);
    std::vector<int> h_input(arraySize);
    std::vector<int> expected(NUM_BINS, 0);
    std::vector<int> actual(NUM_BINS, 0);

    unsigned int state = 0x12345678u;
    for (size_t i = 0; i < arraySize; ++i)
    {
        state = state * 1664525u + 1013904223u;
        const int value = static_cast<int>((state >> 8) % 320u) - 32;
        h_input[i] = value;

        int bin = value;
        if (bin < 0)
        {
            bin = 0;
        }
        else if (bin >= NUM_BINS)
        {
            bin = NUM_BINS - 1;
        }
        ++expected[bin];
    }

    int* d_input = nullptr;
    int* d_bins = nullptr;
    auto cleanup = [&]()
    {
        if (d_input != nullptr)
        {
            cudaError_t freeError = cudaFree(d_input);
            if (freeError != cudaSuccess)
            {
                std::fprintf(stderr, "cudaFree input failed: %s\n",
                             cudaGetErrorString(freeError));
            }
        }
        if (d_bins != nullptr)
        {
            cudaError_t freeError = cudaFree(d_bins);
            if (freeError != cudaSuccess)
            {
                std::fprintf(stderr, "cudaFree bins failed: %s\n",
                             cudaGetErrorString(freeError));
            }
        }
    };

    error = cudaMalloc(reinterpret_cast<void**>(&d_input), inputBytes);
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

    error = cudaMemcpy(d_input, h_input.data(), inputBytes, cudaMemcpyHostToDevice);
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

    dim3 grid(GRID_BLOCKS);
    dim3 block(THREADS_PER_BLOCK);
    cudaLaunchAttribute attrs[1] = {};
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = CLUSTER_SIZE;
    attrs[0].val.clusterDim.y = 1;
    attrs[0].val.clusterDim.z = 1;

    cudaLaunchConfig_t config = {};
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes =
        static_cast<size_t>(BINS_PER_BLOCK) * sizeof(int);
    config.stream = 0;
    config.attrs = attrs;
    config.numAttrs = 1;

    error = cudaLaunchKernelEx(
        &config, clusterHist_kernel, d_bins, NUM_BINS, BINS_PER_BLOCK,
        static_cast<const int*>(d_input), arraySize);
    if (error == cudaSuccess)
    {
        error = cudaDeviceSynchronize();
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Cluster histogram kernel failed: %s\n",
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

    for (int bin = 0; bin < NUM_BINS; ++bin)
    {
        if (actual[bin] != expected[bin])
        {
            std::fprintf(stderr, "Bin %d mismatch: GPU=%d, CPU=%d\n",
                         bin, actual[bin], expected[bin]);
            cleanup();
            return EXIT_FAILURE;
        }
    }

    std::printf(
        "Distributed block histogram passed for %zu elements. Bin 0 count = %d\n",
        arraySize, actual[0]);
    cleanup();
    return EXIT_SUCCESS;
}
