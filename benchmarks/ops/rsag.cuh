
// Experimental TP4 BF16 ReduceScatter + AllGather. One lane handles one
// uint32 (two BF16) in each of four contiguous shards. Arguments use XOR
// peer order, preserving the (01)(23) FP32 reduction tree on every owner.
//
// Phase 1 uses one input column per sender. Only send the phase 2 result
// after clearing all three inputs. The next invocation's inputs cannot
// arrive until that sender has acquired and cleared every phase 2 result.
// Conversely, phase 2 cannot be reused until all new inputs have arrived.
// This handshake suffices with one bank per phase, one serial stream/rank,
// fixed extents, and independent mailboxes per launch configuration.
__device__ __forceinline__ unsigned rs_msg(unsigned x) {
    return ~x ? ~x : 1u;  // same double-NaN collision as push_ready4
}

__device__ __forceinline__ void rs_consume(
    unsigned* a, unsigned* b, unsigned* c, unsigned* err,
    unsigned& u, unsigned& v, unsigned& w) {
    auto begin = clock64();
    while (true) {
        u = observe(a);
        v = observe(b);
        w = observe(c);
        if (u && v && w) break;
        if (clock64() - begin > 4000000000ULL) {
            *err = 0xbad;
            asm volatile("trap;");
        }
    }
    asm volatile("fence.acquire.sys;" ::: "memory");
    publish(a, 0);
    publish(b, 0);
    publish(c, 0);
}

extern "C" __global__ void rsag_word4(
    unsigned* self, unsigned* p1, unsigned* p2, unsigned* p3, int rank,
    const unsigned* __restrict__ src, unsigned* __restrict__ dst,
    int count, unsigned* err) {
    // count is the number of 16-byte vectors, hence words per shard.
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    unsigned a = t + rank * count, b = t + (rank ^ 1) * count;
    unsigned c = t + (rank ^ 2) * count, d = t + (rank ^ 3) * count;
    unsigned x = src[a], y = src[b], z = src[c], h = src[d];
    asm volatile("fence.release.sys;" ::: "memory");
    publish(p1 + a, rs_msg(y));
    publish(p2 + a, rs_msg(z));
    publish(p3 + a, rs_msg(h));
    unsigned u, v, w;
    rs_consume(self + b, self + c, self + d, err, u, v, w);
    unsigned value = reduceWord(x, ~u, ~v, ~w);
    unsigned offset = 4 * count;
    unsigned msg = rs_msg(value);
    asm volatile("fence.release.sys;" ::: "memory");
    publish(p1 + offset + a, msg);
    publish(p2 + offset + a, msg);
    publish(p3 + offset + a, msg);
    dst[a] = value;
    self += offset;
    rs_consume(self + b, self + c, self + d, err, u, v, w);
    dst[b] = ~u;
    dst[c] = ~v;
    dst[d] = ~w;
}
