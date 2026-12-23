__global__ void stable_filter_kernel(unsigned int* input , unsigned int* output , unsigned int N , unsigned int* outputSize)
{
    unsigned int i = blockDim.x * blockIdx.x + threadIdx.x;
    if(i < N)
    {
        unsigned int val = input[i];
        unsigned int keep = (cond(val)) ? 1 : 0;
        unsigned int offset = gridExclusiveScan(keep);
        if(keep)
        {
            output[offset] = val;
        }
        if(i == N - 1 )
        {
            *outputSize = offset + keep;
        }
    }
}