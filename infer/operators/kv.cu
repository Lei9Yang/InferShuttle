// One CUDA block moves one tile of a (logical page, layer) pair.
// Each row in the host arena stores one complete multi-layer KV page.
using u16 = unsigned short;
using u64 = unsigned long long;
struct Row { u64 base, stride; };
struct Pair { int device, host; };

__device__ float decode_bf16(u16 v) {
    return __uint_as_float(unsigned(v) << 16);
}
__device__ u16 as_bf16(float x) {
    u16 out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
}

extern "C" __global__ void fused_copy(const Row* rows, const Pair* pages,
        u16* arena, int layers, int elems, int read_host) {
    const int tiles=(elems+2047)/2048;
    const int row=blockIdx.x/tiles;
    const int idx=(blockIdx.x%tiles)*256+threadIdx.x;
    if (idx>=elems/8) return;
    const Row layer=rows[row%layers];
    const Pair page=pages[row/layers];
    auto gpu=(uint4*)(layer.base+layer.stride*page.device);
    auto cpu=(uint4*)(arena+(u64(page.host)*layers+row%layers)*elems);
    if (read_host) gpu[idx]=cpu[idx];
    else cpu[idx]=gpu[idx];
}

// The wire record stores N signed bytes and N/256 little-endian FP32 scales.
// Each tile owns its scale. All-zero tiles round-trip exactly.
extern "C" __global__ void quant_copy(const Row* rows, const Pair* pages,
        u16* arena, int layers, int elems, int read_host) {
    const int tiles=elems/256;
    const int row=blockIdx.x/tiles, tile=blockIdx.x%tiles;
    const int lane=threadIdx.x, idx=tile*256+lane;
    const Row layer=rows[row%layers];
    const Pair page=pages[row/layers];
    auto gpu=(u16*)(layer.base+layer.stride*page.device);
    const u64 record_bytes=elems+tiles*sizeof(float);
    auto packet=(signed char*)arena+(u64(page.host)*layers+row%layers)*record_bytes;
    auto scales=(float*)(packet+elems);
    __shared__ float group[8];
    __shared__ float scale;
    if (read_host) {
        if (lane==0) scale=scales[tile];
        __syncthreads();
        gpu[idx]=as_bf16(float(packet[idx])*scale);
        return;
    }
    float x=decode_bf16(gpu[idx]), m=fabsf(x);
    for(int step=16;step;step>>=1) m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,step));
    if ((lane&31)==0) group[lane/32]=m;
    __syncthreads();
    if (lane==0) {
        float peak=0.f;
        for(int j=0;j<8;j++) peak=fmaxf(peak,group[j]);
        // Match PyTorch's FP32 division by a scalar (multiply by its
        // rounded reciprocal), including values exactly at INT8 ties.
        scale=peak==0.f?1.f:__fmul_rn(peak,1.f/127.f);
        scales[tile]=scale;
    }
    __syncthreads();
    packet[idx]=(signed char)max(-127,min(127,__float2int_rn(x/scale)));
}
