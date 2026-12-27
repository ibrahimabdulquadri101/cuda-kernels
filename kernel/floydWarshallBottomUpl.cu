#include <cuda_runtime.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

constexpr unsigned int THREADS_PER_BLOCK = 256;
constexpr int INF = 100000000;

// One Floyd-Warshall iteration for intermediate vertex k.
// blockIdx.y selects the source row; threads along x select destination columns.
// The source-to-k distance dist[row][k] is the same for every column in a row,
// so each block loads it once into shared memory.
__global__ void floydWarshallBottomUp(int k , int* dist , int n_vertices)
{
    const int row = blockIdx.y;
    if(row >= n_vertices)
    {
        return;
    }

    const int col = blockDim.x * blockIdx.x + threadIdx.x;

    __shared__ int dist_k_col;
    if(threadIdx.x == 0)
    {
        dist_k_col = dist[n_vertices * row + k];
    }
    __syncthreads();

    if(col >= n_vertices)
    {
        return;
    }

    // dist[k][j] and dist[i][k] do not change when dist[k][k] == 0 and
    // edge weights are nonnegative. Skipping them also avoids concurrent
    // reads and writes of row/column k while other blocks are running.
    if(row == k || col == k)
    {
        return;
    }
    if(dist_k_col >= INF)
    {
        return;
    }

    int dist_k_row = dist[k * n_vertices + col];
    if(dist_k_row >= INF)
    {
        return;
    }

    int new_distance = dist_k_row + dist_k_col;
    int distIndex = n_vertices * row + col;
    if(new_distance < dist[distIndex])
        dist[distIndex] = new_distance;
}

bool parseCount(const char* text, int* count)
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

    *count = static_cast<int>(parsed);
    return true;
}

int main(int argc, char** argv)
{
    int n_vertices = 64;
    if (argc > 2)
    {
        std::fprintf(stderr, "Usage: %s [vertex_count]\n", argv[0]);
        return EXIT_FAILURE;
    }
    if (argc == 2 && !parseCount(argv[1], &n_vertices))
    {
        std::fprintf(stderr, "Vertex count must be a positive integer.\n");
        return EXIT_FAILURE;
    }
    if (static_cast<long long>(n_vertices) * n_vertices >
        std::numeric_limits<int>::max())
    {
        std::fprintf(stderr, "Vertex count is too large for 32-bit matrix indexing.\n");
        return EXIT_FAILURE;
    }

    const size_t elementCount = static_cast<size_t>(n_vertices) * n_vertices;
    const size_t bytes = elementCount * sizeof(int);

    int* h_dist = static_cast<int*>(std::malloc(bytes));
    int* h_output = static_cast<int*>(std::malloc(bytes));
    if (h_dist == nullptr || h_output == nullptr)
    {
        std::fprintf(stderr, "Failed to allocate host memory.\n");
        std::free(h_dist);
        std::free(h_output);
        return EXIT_FAILURE;
    }

    for (int row = 0; row < n_vertices; ++row)
    {
        for (int col = 0; col < n_vertices; ++col)
        {
            h_dist[static_cast<size_t>(row) * n_vertices + col] =
                (row == col) ? 0 : INF;
        }
    }

    unsigned int state = 0x12345678u;
    for (int row = 0; row < n_vertices; ++row)
    {
        // The ring guarantees that every vertex can reach every other vertex.
        const int next = (row + 1) % n_vertices;
        if (next != row)
        {
            state = state * 1664525u + 1013904223u;
            h_dist[static_cast<size_t>(row) * n_vertices + next] =
                1 + static_cast<int>((state >> 8) % 50u);
        }

        // Add sparse deterministic extra edges so shortest paths can take
        // multiple hops and bypass heavier direct edges.
        for (int col = 0; col < n_vertices; ++col)
        {
            if (row == col)
            {
                continue;
            }
            state = state * 1664525u + 1013904223u;
            if ((state % 5u) == 0)
            {
                const int weight = 1 + static_cast<int>((state >> 8) % 100u);
                int& cell = h_dist[static_cast<size_t>(row) * n_vertices + col];
                if (weight < cell)
                {
                    cell = weight;
                }
            }
        }
    }

    std::vector<int> expected(h_dist, h_dist + elementCount);
    for (int k = 0; k < n_vertices; ++k)
    {
        for (int row = 0; row < n_vertices; ++row)
        {
            const int distRowK = expected[static_cast<size_t>(row) * n_vertices + k];
            if (distRowK >= INF)
            {
                continue;
            }
            for (int col = 0; col < n_vertices; ++col)
            {
                const int distKCol = expected[static_cast<size_t>(k) * n_vertices + col];
                if (distKCol >= INF)
                {
                    continue;
                }
                const int candidate = distRowK + distKCol;
                int& cell = expected[static_cast<size_t>(row) * n_vertices + col];
                if (candidate < cell)
                {
                    cell = candidate;
                }
            }
        }
    }

    int* d_dist = nullptr;
    auto cleanup = [&]()
    {
        if (d_dist != nullptr)
        {
            cudaError_t freeError = cudaFree(d_dist);
            if (freeError != cudaSuccess)
            {
                std::fprintf(stderr, "cudaFree dist failed: %s\n",
                             cudaGetErrorString(freeError));
            }
        }
        std::free(h_dist);
        std::free(h_output);
    };

    cudaError_t error = cudaMalloc(reinterpret_cast<void**>(&d_dist), bytes);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Device allocation failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    error = cudaMemcpy(d_dist, h_dist, bytes, cudaMemcpyHostToDevice);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Host-to-device copy failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    dim3 dimBlock(THREADS_PER_BLOCK);
    dim3 dimGrid((n_vertices + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK,
                 n_vertices);
    for (int k = 0; k < n_vertices; ++k)
    {
        floydWarshallBottomUp<<<dimGrid, dimBlock>>>(k, d_dist, n_vertices);
        error = cudaGetLastError();
        if (error == cudaSuccess)
        {
            error = cudaDeviceSynchronize();
        }
        if (error != cudaSuccess)
        {
            std::fprintf(stderr, "Floyd-Warshall kernel failed at k=%d: %s\n",
                         k, cudaGetErrorString(error));
            cleanup();
            return EXIT_FAILURE;
        }
    }

    error = cudaMemcpy(h_output, d_dist, bytes, cudaMemcpyDeviceToHost);
    if (error != cudaSuccess)
    {
        std::fprintf(stderr, "Device-to-host copy failed: %s\n", cudaGetErrorString(error));
        cleanup();
        return EXIT_FAILURE;
    }

    for (int row = 0; row < n_vertices; ++row)
    {
        for (int col = 0; col < n_vertices; ++col)
        {
            const size_t index = static_cast<size_t>(row) * n_vertices + col;
            if (h_output[index] != expected[index])
            {
                std::fprintf(stderr,
                             "Shortest-path mismatch at (%d, %d): GPU=%d, CPU=%d\n",
                             row, col, h_output[index], expected[index]);
                cleanup();
                return EXIT_FAILURE;
            }
        }
    }

    std::printf("Floyd-Warshall passed for %d vertices. dist[0][%d] = %d\n",
                n_vertices, n_vertices - 1,
                h_output[static_cast<size_t>(n_vertices) - 1]);
    cleanup();
    return EXIT_SUCCESS;
}
