// Experimental variants compiled only by the search driver.
// The caller rotates peer pointers by XOR. This preserves the (01)(23)
// pairing while eliminating per-word rank selection and dynamic indexing.
__device__ __forceinline__ uint2 combine(uint2 a,uint2 b,uint2 c,uint2 d) {
    return make_uint2(reduceWord(a.x,b.x,c.x,d.x),reduceWord(a.y,b.y,c.y,d.y));
}

template<class Vec, bool Warp, int Unroll>
__device__ __forceinline__ void send_shard(
    uint4* self,uint4* p1,uint4* p2,uint4* p3,int rank,
    const Vec* __restrict__ src,Vec* __restrict__ dst,int count,unsigned* error) {
    const int t=threadIdx.x, i=blockIdx.x*blockDim.x+t, step=gridDim.x*blockDim.x;
    const int lane=Warp ? (t&31) : t;
    const int z=Warp ? (i>>5) : blockIdx.x;
    const int width=SLOT*(16/sizeof(Vec));
    // Each warp owns a different strided slice in Warp mode. In CTA mode
    // every warp reads the same local epoch *before* the publication barrier.
    unsigned gen=0;
    Vec local[Unroll];
    if ((t&31)==0) gen=*((volatile unsigned*)sig(self,z,rank))+1u;
    #pragma unroll
    for(int v=0;v<Unroll;v++){
        int j=i+v*step;
        if(j<count) local[v]=src[j];
    }
    gen=__shfl_sync(0xffffffff,gen,0);
    const int base=((gen&1)*M+rank)*width;
    #pragma unroll
    for(int v=0;v<Unroll;v++){
        int j=i+v*step;
        if(j<count){
            ((Vec*)p1)[base+j]=local[v];
            ((Vec*)p2)[base+j]=local[v];
            ((Vec*)p3)[base+j]=local[v];
        }
    }
    if constexpr(Warp) __syncwarp(); else __syncthreads();
    if(lane<4) {
        uint4* peer=(lane==0 ? self : lane==1 ? p1 : lane==2 ? p2 : p3);
        tell(sig(peer,z,rank),gen);
        if(lane) waitfor(sig(self,z,rank^lane),gen,error+z*4+lane);
    }
    if constexpr(Warp) __syncwarp(); else __syncthreads();
    const Vec* in=(Vec*)self+(gen&1)*M*width;
    #pragma unroll
    for(int v=0;v<Unroll;v++){
        int j=i+v*step;
        if(j<count)
            dst[j]=combine(local[v],in[(rank^1)*width+j],in[(rank^2)*width+j],
                           in[(rank^3)*width+j]);
    }
}

#define SHARD(NAME,VEC,WARP,UNROLL) \
extern "C" __global__ void NAME(uint4* a,uint4* b,uint4* c,uint4* d,int rank, \
  const VEC* src,VEC* dst,int count,unsigned* error) { \
    send_shard<VEC,WARP,UNROLL>(a,b,c,d,rank,src,dst,count*(16/sizeof(VEC)),error); \
}
SHARD(shard_w4x1,uint4,true,1)
SHARD(shard_w4x2,uint4,true,2)
SHARD(shard_w4x4,uint4,true,4)
SHARD(shard_w2x1,uint2,true,1)
SHARD(shard_c4x1,uint4,false,1)
SHARD(shard_c4x2,uint4,false,2)
SHARD(shard_c2x1,uint2,false,1)

// In-band generation experiment. Each naturally aligned 64-bit *scalar*
// carries its own epoch. No vector-store atomicity or sentinel BF16 is
// assumed. Use only with peer access and system-scope peer atomics.
// Exactly one fixed message extent per ring, serialized launches on all
// ranks. Every used word in bank g%2 was last tagged g-2, even at wrap.
using U64=unsigned long long;
constexpr int WORDS=8192;
template<bool Group>
__device__ __forceinline__ void put_word(U64* addr, U64 word) {
    if constexpr(Group)
        asm volatile("st.relaxed.sys.global.u64 [%0], %1;"::"l"(addr),"l"(word):"memory");
    else asm volatile("st.release.sys.global.u64 [%0], %1;"::"l"(addr),"l"(word):"memory");
}
template<bool Group>
__device__ __forceinline__ U64 get_word(const U64* addr){
    U64 value;
    if constexpr(Group)
        asm volatile("ld.relaxed.sys.global.u64 %0, [%1];":"=l"(value):"l"(addr):"memory");
    else asm volatile("ld.acquire.sys.global.u64 %0, [%1];":"=l"(value):"l"(addr):"memory");
    return value;
}
template<int N,bool Split,bool Group>
__device__ __forceinline__ void tagged(
    U64* self,U64* p1,U64* p2,U64* p3,int rank,
    const unsigned short* src,unsigned short* dst,int count,unsigned* err) {
    constexpr int bits=16*N;
    unsigned lane=threadIdx.x&31,warp=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    unsigned j=(Split ? warp/3 : warp)*32+lane;
    unsigned k=j*N;
    // A rank never writes its own payload slot. Reuse that space for
    // single-writer local warp epochs, one per 64-bit location.
    volatile unsigned* counter=(volatile unsigned*)(self+rank*WORDS+warp);
    unsigned gen=lane ? 0 : *counter+1;
    U64 x=0;
    if(k<count){
        if constexpr(N==2) x=((const unsigned*)src)[j];
        else {
            x=src[k];
            if(k+1<count) x|=U64(src[k+1])<<16;
            if(k+2<count) x|=U64(src[k+2])<<32;
        }
    }
    gen=__shfl_sync(0xffffffff,gen,0);
    const unsigned base=(gen&1)*M*WORDS+j;
    if(k<count){
        U64 msg=x|(U64(gen)<<bits);
        int pos=base+rank*WORDS;
        if constexpr(Group) asm volatile("fence.acq_rel.sys;":::"memory");
        if constexpr(Split){
            U64* peer=(warp%3==0 ? p1 : warp%3==1 ? p2 : p3);
            put_word<Group>(peer+pos,msg);
        } else {
            put_word<Group>(p1+pos,msg);
            put_word<Group>(p2+pos,msg);
            put_word<Group>(p3+pos,msg);
        }
    }
    if(!lane) *counter=gen;
    if(k>=count || (Split && warp%3!=0)) return;
    auto begin=clock64();
    U64 a,b,c;
    const U64 epoch=(U64(gen)<<bits)>>bits;
    do {
        a=get_word<Group>(self+base+(rank^1)*WORDS);
        b=get_word<Group>(self+base+(rank^2)*WORDS);
        c=get_word<Group>(self+base+(rank^3)*WORDS);
        if(clock64()-begin>4000000000ULL){ *err=0xbad; asm volatile("trap;"); }
    } while((a>>bits)!=epoch || (b>>bits)!=epoch || (c>>bits)!=epoch);
    if constexpr(Group) asm volatile("fence.acq_rel.sys;":::"memory");
    unsigned sum=reduceWord(unsigned(x),unsigned(a),unsigned(b),unsigned(c));
    if constexpr(N==2) ((unsigned*)dst)[j]=sum;
    else {
        dst[k]=sum;
        if(k+1<count) dst[k+1]=sum>>16;
        if(k+2<count) dst[k+2]=reduceWord(x>>32,a>>32,b>>32,c>>32);
    }
}
#define TAGGED(NAME,N,SPLIT,GROUP) \
extern "C" __global__ void NAME(U64* a,U64* b,U64* c,U64* d,int rank, \
  const unsigned short* src,unsigned short* dst,int count,unsigned* error){ \
    tagged<N,SPLIT,GROUP>(a,b,c,d,rank,src,dst,count*8,error); \
}
TAGGED(tag2,2,false,false)
TAGGED(tag3,3,false,false)
TAGGED(tag2_split,2,true,false)
TAGGED(tag3_split,3,true,false)
TAGGED(tag2_group,2,false,true)
TAGGED(tag3_group,3,false,true)
TAGGED(tag2_group_split,2,true,true)
TAGGED(tag3_group_split,3,true,true)

// Ready-word variants. The empty value is zero in IPC memory. Complement
// before transmission, mapping the single all-ones collision to another
// NaN payload. This preserves every finite BF16, including both zeros.
// Neither PCIe packet ordering nor atomic 16-byte vector stores are used.
template<class T> __device__ __forceinline__ T encode(T x) {
    T y=~x;
    return y ? y : T(1);
}
template<class T> __device__ __forceinline__ void send_ready(T* p,T x) {
    if constexpr(sizeof(T)==4)
        asm volatile("st.relaxed.sys.global.u32 [%0], %1;"::"l"(p),"r"(x):"memory");
    else asm volatile("st.relaxed.sys.global.u64 [%0], %1;"::"l"(p),"l"(x):"memory");
}
template<class T> __device__ __forceinline__ T read_ready(const T* p) {
    T x;
    if constexpr(sizeof(T)==4)
        asm volatile("ld.relaxed.sys.global.u32 %0, [%1];":"=r"(x):"l"(p):"memory");
    else asm volatile("ld.relaxed.sys.global.u64 %0, [%1];":"=l"(x):"l"(p):"memory");
    return x;
}
template<class T,bool Split,bool PerThread>
__device__ __forceinline__ void ready(
    T* self,T* p1,T* p2,T* p3,int rank,const T* __restrict__ src,
    T* __restrict__ dst,int n,unsigned* err) {
    constexpr int pitch=32768/sizeof(T);
    unsigned t=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned warp=t>>5,lane=t&31;
    unsigned j=Split ? warp/3*32+lane : t;
    volatile unsigned* flags=(volatile unsigned*)(self+8*pitch);
    unsigned ix=PerThread ? t : warp;
    unsigned phase=(PerThread || !lane) ? flags[ix]^1u : 0;
    T x=j<n ? src[j] : 0;
    if constexpr(!PerThread) phase=__shfl_sync(0xffffffff,phase,0);
    if(j>=n) return;
    unsigned base=phase*4*pitch+j;
    int pos=base+rank*pitch;
    T msg=encode(x);
    // PTX release/acquire patterns: a single system-scope fence covers
    // the three subsequent strong stores / preceding strong reads.
    asm volatile("fence.release.sys;":::"memory");
    if constexpr(Split) {
        T* peer=warp%3==0?p1:warp%3==1?p2:p3;
        send_ready(peer+pos,msg);
    } else {
        send_ready(p1+pos,msg);
        send_ready(p2+pos,msg);
        send_ready(p3+pos,msg);
    }
    if(PerThread || !lane) flags[ix]=phase;
    if(Split && warp%3!=0) return;
    T* a=self+base+(rank^1)*pitch;
    T* b=self+base+(rank^2)*pitch;
    T* c=self+base+(rank^3)*pitch;
    T u,v,w;
    auto begin=clock64();
    while(true){
        u=read_ready(a);
        v=read_ready(b);
        w=read_ready(c);
        if(u && v && w) break;
        if(clock64()-begin>4000000000ULL){ *err=0xbad; asm volatile("trap;"); }
    }
    asm volatile("fence.acquire.sys;":::"memory");
    send_ready(a,T(0));
    send_ready(b,T(0));
    send_ready(c,T(0));
    T sum=reduceWord(unsigned(x),unsigned(~u),unsigned(~v),unsigned(~w));
    if constexpr(sizeof(T)==8)
        sum|=U64(reduceWord(x>>32,(~u)>>32,(~v)>>32,(~w)>>32))<<32;
    dst[j]=sum;
}
#define READY(NAME,TYPE,SPLIT,INDIVIDUAL) \
extern "C" __global__ void NAME(TYPE* a,TYPE* b,TYPE* c,TYPE* d,int rank, \
  const TYPE* src,TYPE* dst,int count,unsigned* error){ \
    ready<TYPE,SPLIT,INDIVIDUAL>(a,b,c,d,rank,src,dst,count*(16/sizeof(TYPE)),error); \
}
READY(ready4,unsigned,false,false)
READY(ready8,U64,false,false)
READY(ready4_ind,unsigned,false,true)
READY(ready8_ind,U64,false,true)
READY(ready4_split,unsigned,true,false)
READY(ready8_split,U64,true,false)
