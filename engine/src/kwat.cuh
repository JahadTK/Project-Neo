// Project Neo: where entry i of a staged column lies (kqwin.cuh)
#pragma once
template <int NS> __host__ __device__ constexpr int kw_at(int i) { return (i % 8) * (NS / 8) + i / 8; }
