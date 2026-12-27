__global__ void mm_tiled_kernel(float* A, float* B, float* C,
                                unsigned int M, unsigned int N, unsigned int K) {
    // 05-06: which 128x128 patch of C this block owns
    unsigned int bRow = blockIdx.y*bM;
    unsigned int bCol = blockIdx.x*bN;

    // 09-13: which 8x8 patch inside the block this thread owns
    unsigned int tilesPerBlockX = bN/tN;
    unsigned int ty = threadIdx.x/tilesPerBlockX;
    unsigned int tx = threadIdx.x%tilesPerBlockX;
    unsigned int tRow = ty*tM;
    unsigned int tCol = tx*tN;

    // 16-17: the thread's accumulators, zeroed, living in registers
    float C_r[tM][tN];
    clear(C_r, tM, tN);

    // 20: walk along K, one bK-wide pair of input tiles at a time
    for(unsigned int tile = 0; tile < (K + bK - 1)/bK; ++tile) {
        // 23-27: cooperatively load the A and B tiles into shared memory
        __shared__ float A_s[bM*bK];
        __shared__ float B_s[bK*bN];
        loadTile(&A[bRow*K + tile*bK], K, M - bRow, K - tile*bK, &A_s[0], bK, bM, bK);
        loadTile(&B[tile*bK*N + bCol], N, K - tile*bK, N - bCol, &B_s[0], bN, bK, bN);
        __syncthreads();

        // 30-31: each thread multiplies its strips and accumulates into C_r
        mm(tM, tN, bK, &A_s[tRow*bK], bK, &B_s[tCol], bN, C_r);
        __syncthreads();
    }

    // 36-39: write the thread's tile from registers to global memory
    float* c = &C[(bRow + tRow)*N + bCol + tCol];
    unsigned int maxRow = (bRow + tRow < M) ? (M - (bRow + tRow)) : 0;
    unsigned int maxCol = (bCol + tCol < N) ? (N - (bCol + tCol)) : 0;
    writeTile(c, N, maxRow, maxCol, C_r, tM, tN);
}