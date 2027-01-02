// Project Neo: values that one part of a launch leaves for another in a buffer full of a pattern that no result has, and loads under a condition; used by ops.cu and exlow.cu, inside their namespaces
#pragma once
constexpr uint32_t XO_HOLE = 0xffffffffu;
__device__ __forceinline__ uint4 xo_vol4(const float* p) {
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ float4 xo_get(const float* p, uint4 v, unsigned tag, unsigned* err) {
    for (unsigned n = 0; v.x == XO_HOLE || v.y == XO_HOLE || v.z == XO_HOLE || v.w == XO_HOLE; ++n) {
        if (n > 1u << 24) {
            *err = tag;
            break;
        }
        v = xo_vol4(p);
    }
    return make_float4(__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z), __uint_as_float(v.w));
}
__device__ __forceinline__ float xo_sum(float v) {
#pragma unroll
    for (int k = 1; k < 32; k <<= 1) v += __shfl_xor_sync(0xffffffffu, v, k);
    return v;
}
// a load that only some lanes make, without a branch (the compiler waits for every load before one), and without the others asking for anything: many
// warps that ask for one address stand in line there (10 us for 700 of them)
__device__ __forceinline__ float4 xo_ldif(const float4* p, bool is) {
    float4 v;
    asm volatile("{ .reg .pred q; setp.ne.s32 q, %5, 0; mov.f32 %0, 0f00000000; mov.f32 %1, 0f00000000; mov.f32 %2, 0f00000000; mov.f32 %3, 0f00000000;\n"
                 "@q ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4]; }" : "=&f"(v.x), "=&f"(v.y), "=&f"(v.z), "=&f"(v.w) : "l"(p), "r"((int)is));
    return v;
}
__device__ __forceinline__ int xo_ldif(const int* p, bool is) {
    int v;
    asm volatile("{ .reg .pred q; setp.ne.s32 q, %2, 0; mov.b32 %0, 0; @q ld.global.cg.s32 %0, [%1]; }" : "=&r"(v) : "l"(p), "r"((int)is));
    return v;
}

