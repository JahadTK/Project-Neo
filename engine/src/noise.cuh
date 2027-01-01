// Project Neo: the noise of a sampled draw (k_sample, sample.cu) for a draft: key: noise_seed(seed, the word's place in the text)
#pragma once
#include <cstdint>
namespace neo {
__device__ __forceinline__ uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return x;
}
__device__ __forceinline__ double draft_noise(uint64_t key, int tok) {
    const uint64_t h = mix64(key * 0x9E3779B97F4A7C15ull + (uint64_t)tok);
    return -log(-log(((double)(h >> 12) + 0.5) * (1.0 / 4503599627370496.0)));
}
}  // namespace neo
