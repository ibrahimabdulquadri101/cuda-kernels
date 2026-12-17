#include <cuda/atomic>
__global__ void basicHistogramKernel(unsigned int* bins , unsigned int* height , unisgned int* width , unsigned* char image)
{
    unsigned int* i = blockIdx.x + blockDim.x * threadIdx.x;
    for(int i = 0; i < width*height; i++)
    {
        unsigned char b = image[i];
        cuda::atomic_ref<unsigned int , cuda::thread_scope_device> bins_refs(bins[b]);
        bins_ref.fetch_add(1,cuda::memory_order_relaxed);
    }
}