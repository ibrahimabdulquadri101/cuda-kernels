#include <cooperative_groups.h>

__global__ void clusterHist_kernel(int *bins , const int nbin , const int bins_per_block  , const int *__restrict__ input , size_t arraySize)
{
    extern __shared__ int smem[];
    namespace cg = cooperative_groups;
    int tid = cg::this_grid().thread_rank();
    cg::cluster_group cluster = cg::this_cluster();
    unsigned int blockRank = cluster.block_rank();
    int cluster_size = cluster.dim_blocks().x;

    for(int i = threadIdx.x; i < bins_per_block; i+=blockDim.x)
    {
        smem[i] = 0;  
    }

    cluster.sync();

    for(int i = tid; i < array_size; int i = blockDim.x * gridDim.x)
    {
        int ldata = input[i];
        int binid = ldata;
        if(ldata < 0)
            binid = 0;
        else if(ldata >= nbins)
            binid = nbins - 1;
        int dst_block = (int)(binid/bins_per_block);
        int dst_offset = binid % bins_per_block;
        int *dst_smem = cluster.shared_map_ranked(smem , dst_block_rank);
        atomicAdd(dst_smem + dst_offset , 1);
    }

    cluster.sync();

    int *lbins = bins + cluster.block_rank() * bins_per_block;
    for (int i = threadIdx.x; i < bins_per_block; i += blockDim.x)
    {
    atomicAdd(&lbins[i], smem[i]);
    }
}