#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

// Constants and device functions follow Chapter 20.5 of
// "Programming Massively Parallel Processors" (PMPP), 5th edition.
// The kernel computes causal attention for one head:
//     O = softmax((Q * K^T) / sqrt(d) + causal_mask) * V
// Q, K, V, and O are row-major N x d matrices.

constexpr int WARP_SIZE = 32;
constexpr int BLOCK_SIZE = 512;
constexpr int N_WARPS = BLOCK_SIZE / WARP_SIZE;  // 16 warps per block
constexpr int B_r = 32;                          // Q/O rows per block tile
constexpr int B_r_warp = B_r / N_WARPS;          // 2 rows owned by each warp
constexpr int B_c = 32;                          // K/V columns per block tile
constexpr int d = 128;                           // attention head dimension
constexpr int d_size = (d > WARP_SIZE) ? (d / WARP_SIZE) : 1;
constexpr int LOG_NUM_BANKS = 5;                 // log2(32 shared-memory banks)

#define NEG_INFINITY (-INFINITY)

// PMPP's shared-memory padding helper: x + (x >> LOG_NUM_BANKS).
// For a 32-element row this changes the row stride from 32 to 33.
__device__ inline int addr(int x)
{
    return x + (x >> LOG_NUM_BANKS);
}

// Chapter 10 helper: which warp owns this thread?
__device__ inline int warpIdx()
{
    return static_cast<int>(threadIdx.x) / WARP_SIZE;
}

// Chapter 10 helper: which lane inside that warp owns this thread?
__device__ inline int laneIdx()
{
    return static_cast<int>(threadIdx.x) % WARP_SIZE;
}

// Exercise 3 from PMPP: initialize the online-softmax state.
// O_i and D_i must start at zero; m_i must start at -infinity.
__device__ inline void initialize(
    float O_i[B_r_warp][d_size],
    float D_i[B_r_warp],
    float m_i[B_r_warp])
{
    for (int ii = 0; ii < B_r_warp; ++ii)
    {
        D_i[ii] = 0.0f;
        m_i[ii] = NEG_INFINITY;
        for (int dd = 0; dd < d_size; ++dd)
        {
            O_i[ii][dd] = 0.0f;
        }
    }
}

// PMPP Fig. 20.10: load this warp's B_r_warp rows of Q into registers.
__device__ inline void load_Q(
    const float* __restrict__ Q,
    float Q_i[B_r_warp][d_size],
    int i)
{
    for (int ii = 0; ii < B_r_warp; ++ii)
    {
        for (int dd = laneIdx(), ddd = 0; dd < d; dd += WARP_SIZE, ++ddd)
        {
            const int row = B_r * i + B_r_warp * warpIdx() + ii;
            Q_i[ii][ddd] = Q[row * d + dd];
        }
    }
}

// PMPP Fig. 20.11: load one B_c-token tile of K^T and V into shared memory.
// K is loaded transposed into KT_j and padded with addr() to avoid bank conflicts.
__device__ inline void load_KT_and_V(
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ KT_j,
    float V_j[B_c][d],
    int j)
{
    for (int jj = 0; jj < B_c; ++jj)
    {
        for (int dd = static_cast<int>(threadIdx.x);
             dd < d;
             dd += static_cast<int>(blockDim.x))
        {
            const int token = B_c * j + jj;
            KT_j[addr(dd * B_c + jj)] = K[token * d + dd];
            V_j[jj][dd] = V[token * d + dd];
        }
    }
}

// PMPP Fig. 20.12: compute a B_r_warp x B_c tile of S = Q * K^T * scaling,
// apply the causal mask, and return this warp's row maximum.
__device__ inline float compute_S_and_max(
    const float Q_i[B_r_warp][d_size],
    const float* __restrict__ KT_j,
    float S_i[B_r][B_c],
    int i,
    int j,
    int ii,
    float scaling)
{
    typedef cub::WarpReduce<float> WarpReduce;
    // One scratch slot per warp; each warp reduces independently.
    __shared__ typename WarpReduce::TempStorage temp_store[N_WARPS];

    float curr_max = NEG_INFINITY;
    for (int jj = laneIdx(); jj < B_c; jj += WARP_SIZE)
    {
        float S_ij = 0.0f;
        for (int dd = 0; dd < d; ++dd)
        {
            const float q = __shfl_sync(
                0xFFFFFFFFu, Q_i[ii][dd / WARP_SIZE], dd % WARP_SIZE);
            S_ij += q * KT_j[addr(dd * B_c + jj)];
        }

        const int row = B_r * i + B_r_warp * warpIdx() + ii;
        const int col = B_c * j + jj;
        S_ij = (row < col) ? NEG_INFINITY : scaling * S_ij;

        const int local_row = B_r_warp * warpIdx() + ii;
        S_i[local_row][jj] = S_ij;
        if (S_ij > curr_max)
        {
            curr_max = S_ij;
        }
    }

    float curr_max_warp = WarpReduce(temp_store[warpIdx()]).Reduce(
        curr_max, cub::Max());
    curr_max_warp = __shfl_sync(0xFFFFFFFFu, curr_max_warp, 0);
    return curr_max_warp;
}

// PMPP Fig. 20.14: update the running row maximum m_i and denominator D_i.
// Returns the previous maximum (last_m) so compute_O can rescale old output.
__device__ inline float update_m_and_D(
    float* m_i,
    float* D_i,
    float curr_max_warp,
    int ii)
{
    const float last_m = m_i[ii];
    float D = D_i[ii];
    if (m_i[ii] < curr_max_warp)
    {
        m_i[ii] = curr_max_warp;
        D *= expf(last_m - m_i[ii]);
    }
    D_i[ii] = D;
    return last_m;
}

// PMPP Fig. 20.15: convert the S tile in shared memory to P = exp(S - m),
// mask future columns to zero, and add this tile's row sum to D_i.
__device__ inline float compute_P_and_update_D(
    float S_i[B_r][B_c],
    const float* m_i,
    float* D_i,
    int i,
    int j,
    int ii)
{
    typedef cub::WarpReduce<float> WarpReduce;
    __shared__ typename WarpReduce::TempStorage temp_store[N_WARPS];

    const int row = B_r * i + B_r_warp * warpIdx() + ii;
    const int local_row = B_r_warp * warpIdx() + ii;
    float curr_sum = 0.0f;

    for (int jj = laneIdx(); jj < B_c; jj += WARP_SIZE)
    {
        const int col = B_c * j + jj;
        const float P_ij = (row < col)
            ? 0.0f
            : expf(S_i[local_row][jj] - m_i[ii]);
        S_i[local_row][jj] = P_ij;
        curr_sum += P_ij;
    }

    float curr_sum_warp = WarpReduce(temp_store[warpIdx()]).Reduce(
        curr_sum, cub::Sum());
    curr_sum_warp = __shfl_sync(0xFFFFFFFFu, curr_sum_warp, 0);
    D_i[ii] += curr_sum_warp;

    // Make all lanes' writes to S_i visible before compute_O reads across lanes.
    __syncwarp();
    return curr_sum_warp;
}

// PMPP Fig. 20.13: rescale old O_i and accumulate P_tile * V_tile.
__device__ inline void compute_O(
    const float S_i[B_r][B_c],
    const float V_j[B_c][d],
    float O_i[B_r_warp][d_size],
    int ii,
    float last_m,
    const float* m_i)
{
    const int local_row = B_r_warp * warpIdx() + ii;
    for (int dd = laneIdx(), ddd = 0; dd < d; dd += WARP_SIZE, ++ddd)
    {
        O_i[ii][ddd] *= expf(last_m - m_i[ii]);
        float O_ij = 0.0f;
        for (int jj = 0; jj < B_c; ++jj)
        {
            O_ij += S_i[local_row][jj] * V_j[jj][dd];
        }
        O_i[ii][ddd] += O_ij;
    }
}

// PMPP Fig. 20.16: divide by the final denominator and store O and D.
__device__ inline void store_O(
    float* __restrict__ out_O,
    float* __restrict__ out_D,
    const float O_i[B_r_warp][d_size],
    const float D_i[B_r_warp],
    int i,
    int N)
{
    for (int ii = 0; ii < B_r_warp; ++ii)
    {
        const int row = B_r * i + B_r_warp * warpIdx() + ii;
        for (int dd = 0; dd < d_size; ++dd)
        {
            const int col = dd * WARP_SIZE + laneIdx();
            if (row < N && col < d)
            {
                out_O[row * d + col] = O_i[ii][dd] / D_i[ii];
            }
        }
        if (laneIdx() == 0 && row < N)
        {
            out_D[row] = D_i[ii];
        }
    }
}

// PMPP Fig. 20.9: fused flash-attention forward pass for one attention head.
__global__ void flashattention_forward_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    int N,
    float scaling,
    float* __restrict__ out_O,
    float* __restrict__ out_D)
{
    const int T_r = N / B_r;
    const int T_c = N / B_c;

    // Shared memory tiles:
    //   KT_j: padded d x B_c transposed K tile
    //   S_i:  B_r x B_c score tile, reused in place for P
    //   V_j:  B_c x d V tile
    __shared__ float KT_j[B_c * d + ((B_c * d) >> LOG_NUM_BANKS)];
    __shared__ float S_i[B_r][B_c];
    __shared__ float V_j[B_c][d];

    for (int i = blockIdx.x; i < T_r; i += gridDim.x)
    {
        float O_i[B_r_warp][d_size];
        float D_i[B_r_warp];
        float m_i[B_r_warp];
        initialize(O_i, D_i, m_i);

        float Q_i[B_r_warp][d_size];
        load_Q(Q, Q_i, i);

        for (int j = 0; j < T_c; ++j)
        {
            load_KT_and_V(K, V, KT_j, V_j, j);
            __syncthreads();

            for (int ii = 0; ii < B_r_warp; ++ii)
            {
                const float curr_max_warp =
                    compute_S_and_max(Q_i, KT_j, S_i, i, j, ii, scaling);
                const float last_m =
                    update_m_and_D(m_i, D_i, curr_max_warp, ii);
                compute_P_and_update_D(S_i, m_i, D_i, i, j, ii);
                compute_O(S_i, V_j, O_i, ii, last_m, m_i);
            }

            __syncthreads();
        }

        store_O(out_O, out_D, O_i, D_i, i, N);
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
    int N = 256;

    if (argc > 2)
    {
        std::fprintf(stderr, "Usage: %s [N]\n", argv[0]);
        return EXIT_FAILURE;
    }
    if (argc == 2 && !parsePositiveInt(argv[1], &N))
    {
        std::fprintf(stderr, "N must be a positive integer.\n");
        return EXIT_FAILURE;
    }
    if (N % B_r != 0 || N % B_c != 0)
    {
        std::fprintf(stderr,
                     "N must be a multiple of B_r and B_c (%d) for this tiled kernel.\n",
                     B_r);
        return EXIT_FAILURE;
    }
    if (static_cast<long long>(N) * d > std::numeric_limits<int>::max())
    {
        std::fprintf(stderr, "Matrix is too large for 32-bit kernel indexing.\n");
        return EXIT_FAILURE;
    }

    const size_t elements = static_cast<size_t>(N) * d;
    const size_t maxSize = std::numeric_limits<size_t>::max();
    if (elements > maxSize / sizeof(float) || static_cast<size_t>(N) > maxSize / sizeof(float))
    {
        std::fprintf(stderr, "Input is too large.\n");
        return EXIT_FAILURE;
    }

    const size_t matrixBytes = elements * sizeof(float);
    const size_t vectorBytes = static_cast<size_t>(N) * sizeof(float);
    const float scaling = 1.0f / std::sqrt(static_cast<float>(d));

    std::vector<float> h_Q(elements);
    std::vector<float> h_K(elements);
    std::vector<float> h_V(elements);
    std::vector<float> h_O(elements);
    std::vector<float> h_D(N);
    std::vector<float> expected_O(elements);
    std::vector<float> expected_D(N);

    unsigned int state = 0x12345678u;
    for (size_t idx = 0; idx < elements; ++idx)
    {
        state = state * 1664525u + 1013904223u;
        h_Q[idx] = static_cast<float>((state >> 8) % 2001u) / 1000.0f - 1.0f;
        state = state * 1664525u + 1013904223u;
        h_K[idx] = static_cast<float>((state >> 8) % 2001u) / 1000.0f - 1.0f;
        state = state * 1664525u + 1013904223u;
        h_V[idx] = static_cast<float>((state >> 8) % 2001u) / 1000.0f - 1.0f;
    }

    // CPU reference: causal softmax(Q K^T / sqrt(d)) V.
    std::vector<float> row_scores(N);
    for (int row = 0; row < N; ++row)
    {
        float maxScore = -INFINITY;
        for (int col = 0; col <= row; ++col)
        {
            double dot = 0.0;
            for (int k = 0; k < d; ++k)
            {
                dot += static_cast<double>(h_Q[static_cast<size_t>(row) * d + k]) *
                       static_cast<double>(h_K[static_cast<size_t>(col) * d + k]);
            }
            const float score = static_cast<float>(dot) * scaling;
            row_scores[col] = score;
            if (score > maxScore)
            {
                maxScore = score;
            }
        }

        double sumExp = 0.0;
        for (int col = 0; col <= row; ++col)
        {
            const float p = std::exp(row_scores[col] - maxScore);
            row_scores[col] = p;
            sumExp += p;
        }
        expected_D[row] = static_cast<float>(sumExp);

        for (int k = 0; k < d; ++k)
        {
            double outValue = 0.0;
            for (int col = 0; col <= row; ++col)
            {
                outValue += static_cast<double>(row_scores[col]) *
                            static_cast<double>(h_V[static_cast<size_t>(col) * d + k]);
            }
            expected_O[static_cast<size_t>(row) * d + k] =
                static_cast<float>(outValue / sumExp);
        }
    }

    float* d_Q = nullptr;
    float* d_K = nullptr;
    float* d_V = nullptr;
    float* d_O = nullptr;
    float* d_D = nullptr;
    auto cleanup = [&]()
    {
        if (d_Q != nullptr)
        {
            cudaFree(d_Q);
        }
        if (d_K != nullptr)
        {
            cudaFree(d_K);
        }
        if (d_V != nullptr)
        {
            cudaFree(d_V);
        }
        if (d_O != nullptr)
        {
            cudaFree(d_O);
        }
        if (d_D != nullptr)
        {
            cudaFree(d_D);
        }
    };

    cudaError_t error = cudaMalloc(reinterpret_cast<void**>(&d_Q), matrixBytes);
    if (error == cudaSuccess)
    {
        error = cudaMalloc(reinterpret_cast<void**>(&d_K), matrixBytes);
    }
    if (error == cudaSuccess)
    {
        error = cudaMalloc(reinterpret_cast<void**>(&d_V), matrixBytes);
    }
    if (error == cudaSuccess)
    {
        error = cudaMalloc(reinterpret_cast<void**>(&d_O), matrixBytes);
    }
    if (error == cudaSuccess)
    {
        error = cudaMalloc(reinterpret_cast<void**>(&d_D), vectorBytes);
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Device allocation failed: %s\n",
                     cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    error = cudaMemcpy(d_Q, h_Q.data(), matrixBytes, cudaMemcpyHostToDevice);
    if (error == cudaSuccess)
    {
        error = cudaMemcpy(d_K, h_K.data(), matrixBytes, cudaMemcpyHostToDevice);
    }
    if (error == cudaSuccess)
    {
        error = cudaMemcpy(d_V, h_V.data(), matrixBytes, cudaMemcpyHostToDevice);
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Host-to-device copy failed: %s\n",
                     cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    dim3 grid(static_cast<unsigned int>(N / B_r));
    dim3 block(BLOCK_SIZE);
    flashattention_forward_kernel<<<grid, block>>>(
        d_Q, d_K, d_V, N, scaling, d_O, d_D);

    error = cudaGetLastError();
    if (error == cudaSuccess)
    {
        error = cudaDeviceSynchronize();
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Flash attention kernel failed: %s\n",
                     cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    error = cudaMemcpy(h_O.data(), d_O, matrixBytes, cudaMemcpyDeviceToHost);
    if (error == cudaSuccess)
    {
        error = cudaMemcpy(h_D.data(), d_D, vectorBytes, cudaMemcpyDeviceToHost);
    }
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Device-to-host copy failed: %s\n",
                     cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    for (int row = 0; row < N; ++row)
    {
        const float toleranceD =
            1e-3f * (1.0f + std::fabs(expected_D[row]));
        if (std::fabs(h_D[row] - expected_D[row]) > toleranceD)
        {
            std::fprintf(stderr,
                         "Denominator mismatch at row %d: GPU=%f, CPU=%f\n",
                         row, h_D[row], expected_D[row]);
            cleanup();
            return EXIT_FAILURE;
        }

        for (int col = 0; col < d; ++col)
        {
            const size_t index = static_cast<size_t>(row) * d + col;
            const float toleranceO =
                1e-3f * (1.0f + std::fabs(expected_O[index]));
            if (std::fabs(h_O[index] - expected_O[index]) > toleranceO)
            {
                std::fprintf(stderr,
                             "Output mismatch at (%d, %d): GPU=%f, CPU=%f\n",
                             row, col, h_O[index], expected_O[index]);
                cleanup();
                return EXIT_FAILURE;
            }
        }
    }

    std::printf(
        "Flash attention passed for N=%d, d=%d (causal). "
        "D[0] = %.6f, O[0][0] = %.6f\n",
        N, d, h_D[0], h_O[0]);
    cleanup();
    return EXIT_SUCCESS;
}
