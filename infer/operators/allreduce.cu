// Four ranks with independent, single-writer generation counters.
// The next invocation cannot finish its barrier until every rank has
// consumed this generation, so alternate banks suffice on a serial stream.
constexpr int SLOT=2048;    // uint4 in one sender's bank
constexpr int M=4;
constexpr int WRAP=2*M*SLOT;
__device__ __forceinline__ void tell(unsigned* addr,unsigned gen) {
    asm volatile("st.release.sys.global.u32 [%0], %1;"::"l"(addr),"r"(gen):"memory");
}
__device__ __forceinline__ unsigned seen(const unsigned* addr) {
    unsigned n;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];":"=r"(n):"l"(addr):"memory");
    return n;
}
__device__ __forceinline__ unsigned* sig(uint4* peer,int block,int writer,int phase=0) {
    return (unsigned*)(peer+WRAP)+((phase*8+block)*M+writer)*32;
}
__device__ __forceinline__ void waitfor(unsigned* addr, unsigned gen, unsigned *err) {
   auto begin=clock64();
   while (int(seen(addr)-gen)<0) {
       if(clock64()-begin>4000000000ULL){ *err=0xbad; asm volatile("trap;"); }
   }
}
__device__ __forceinline__ float val(unsigned x){return __uint_as_float(x<<16);}
__device__ __forceinline__ unsigned pack(float lo,float hi) {
    unsigned v;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;":"=r"(v):"f"(hi),"f"(lo));
    return v;
}
__device__ __forceinline__ unsigned reduceWord(unsigned w0,unsigned w1,unsigned w2,unsigned w3){
    float a=val(w0)+val(w1),b=val(w2)+val(w3);
    float c=val(w0>>16)+val(w1>>16),d=val(w2>>16)+val(w3>>16);
    return pack(a+b,c+d);
}
__device__ __forceinline__ uint4 combine(uint4 a,uint4 b,uint4 c,uint4 d){
    return make_uint4(reduceWord(a.x,b.x,c.x,d.x),reduceWord(a.y,b.y,c.y,d.y),
                      reduceWord(a.z,b.z,c.z,d.z),reduceWord(a.w,b.w,c.w,d.w));
}
// Push to three peers, then accumulate in fixed global rank order in FP32.
extern "C" __global__ void push4(uint4 *a,uint4 *b,uint4 *c,uint4 *d,int rank,
  const uint4* __restrict__ src,uint4* __restrict__ dst,int count,unsigned* error) {
    uint4* peers[4]={a,b,c,d};
    const int t=threadIdx.x, z=blockIdx.x, i=z*blockDim.x+t,step=gridDim.x*blockDim.x;
    uint4 *self=peers[rank];
    __shared__ unsigned epoch;
    if(!t)epoch=*((volatile unsigned*)sig(self,z,rank))+1u;
    __syncthreads();
    unsigned gen=epoch; int offset=(gen&1)*M*SLOT;
    for(int j=i;j<count;j+=step) {
        uint4 q=src[j];
        #pragma unroll
        for(int k=1;k<4;k++) peers[(rank+k)&3][offset+rank*SLOT+j]=q;
    }
    __syncthreads();
    if(t<4) {
        tell(sig(peers[t],z,rank),gen);
        if(t!=rank)waitfor(sig(self,z,t),gen,error+(z*4+t));
    }
    __syncthreads();
    for(int j=i;j<count;j+=step){
        uint4 r[4];
        #pragma unroll
        for(int k=0;k<4;k++) r[k]=(k==rank)? src[j]: self[offset+k*SLOT+j];
        dst[j]=combine(r[0],r[1],r[2],r[3]);
    }
}
// Each rank publishes the FP32
// pair sum to its counterpart in the other pair. No intermediate BF16 round.
extern "C" __global__ void pair4(uint4 *a,uint4 *b,uint4 *c,uint4 *d,int rank,
  const uint4* src,uint4* dst,int count,unsigned* error,int pair_mask,int cross_mask) {
    uint4* peers[4]={a,b,c,d};
    int t=threadIdx.x, z=blockIdx.x, i=z*blockDim.x+t,step=gridDim.x*blockDim.x;
    uint4 *self=peers[rank];
    int pair=rank^pair_mask, cross=rank^cross_mask;
    __shared__ unsigned epoch;
    if(!t)epoch=*((volatile unsigned*)sig(self,z,rank))+1u;
    __syncthreads();
    unsigned gen=epoch;int offset=(gen&1)*M*SLOT;
    for(int j=i;j<count;j+=step)peers[pair][offset+j]=src[j];
    __syncthreads();
    if(!t){
        tell(sig(self,z,rank),gen);tell(sig(peers[pair],z,rank),gen);
        waitfor(sig(self,z,pair),gen,error+z*4+pair);
    }
    __syncthreads();
    for(int j=i;j<count;j+=step) {
        uint4 r=src[j],s=self[offset+j];
        unsigned *u=(unsigned*)&r,*v=(unsigned*)&s;
        float4 *to=(float4*)(peers[cross]+offset+SLOT);
        #pragma unroll
        for(int h=0;h<2;h++){
            int l=h*2;
            float4 w=make_float4(val(u[l])+val(v[l]),val(u[l]>>16)+val(v[l]>>16),
                                 val(u[l+1])+val(v[l+1]),val(u[l+1]>>16)+val(v[l+1]>>16));
            to[2*j+h]=w;
        }
    }
    __syncthreads();
    if(!t){
        tell(sig(peers[cross],z,rank,1),gen);
        waitfor(sig(self,z,cross,1),gen,error+z*4+cross);
    }
    __syncthreads();
    for(int j=i;j<count;j+=step){
        uint4 r=src[j],s=self[offset+j],out;
        unsigned *u=(unsigned*)&r,*v=(unsigned*)&s,*o=(unsigned*)&out;
        float4 *from=(float4*)(self+offset+SLOT);
        #pragma unroll
        for(int h=0;h<2;h++){
            int l=h*2;float4 y=from[2*j+h];
            o[l]=pack((val(u[l])+val(v[l]))+y.x,(val(u[l]>>16)+val(v[l]>>16))+y.y);
            o[l+1]=pack((val(u[l+1])+val(v[l+1]))+y.z,(val(u[l+1]>>16)+val(v[l+1]>>16))+y.w);
        }
        dst[j]=out;
    }
}

// Measure directed peer writes separately from the reduction. The probe
// uses a reserved scratch range which never overlaps data or doorbells.
extern "C" __global__ void probe_write(uint4* peer) {
    const unsigned j=blockIdx.x*blockDim.x+threadIdx.x;
    #pragma unroll 1
    for(unsigned k=0;k<16;k++){
        asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(peer+j),"r"(j),"r"(k),"r"(j),"r"(k):"memory");
    }
    __threadfence_system();
}

// One lane owns a naturally aligned uint32 (two BF16 values). Zero denotes
// an empty mailbox. The complement of any finite input is nonzero; the
// sole collision 0xffffffff (two NaNs) maps to another pair of NaNs.
// Both signed zeros survive. NaN payloads are not part of the API.
//
// One serial stream per rank, fixed extent per IPC ring. A sender cannot
// reach round n+2 until every receiver sent round n+1, which follows its
// local clears in round n. Thus an uncleared word can never be overwritten.
// Rotating the peer arguments by XOR keeps the (01)(23) reduction tree.
__device__ __forceinline__ void publish(unsigned* addr, unsigned value) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;"::"l"(addr),"r"(value):"memory");
}
__device__ __forceinline__ unsigned observe(const unsigned* addr) {
    unsigned value;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];":"=r"(value):"l"(addr):"memory");
    return value;
}
extern "C" __global__ void push_ready4(
    unsigned* self,unsigned* p1,unsigned* p2,unsigned* p3,int rank,
    const unsigned* __restrict__ src,unsigned* __restrict__ dst,
    int count,unsigned* err) {
    constexpr int pitch=32768/sizeof(unsigned);
    unsigned t=blockIdx.x*blockDim.x+threadIdx.x;
    if (t>=count*4) return;
    volatile unsigned* flags=self+8*pitch;
    unsigned phase=flags[t]^1u;
    unsigned x=src[t];
    unsigned base=phase*4*pitch+t;
    unsigned pos=base+rank*pitch;
    unsigned msg=(~x) ? ~x : 1u;
    // PTX ISA 8.8: release fence followed by strong writes; strong
    // reads followed by an acquire fence. All scopes are system-wide.
    asm volatile("fence.release.sys;":::"memory");
    publish(p1+pos,msg);
    publish(p2+pos,msg);
    publish(p3+pos,msg);
    flags[t]=phase;
    unsigned* a=self+base+(rank^1)*pitch;
    unsigned* b=self+base+(rank^2)*pitch;
    unsigned* c=self+base+(rank^3)*pitch;
    unsigned u,v,w;
    auto begin=clock64();
    while(true){
        u=observe(a);
        v=observe(b);
        w=observe(c);
        if(u && v && w) break;
        if(clock64()-begin>4000000000ULL){ *err=0xbad; asm volatile("trap;"); }
    }
    asm volatile("fence.acquire.sys;":::"memory");
    publish(a,0);
    publish(b,0);
    publish(c,0);
    dst[t]=reduceWord(x,~u,~v,~w);
}
