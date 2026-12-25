// Project Neo: how the index keys (idx.cu) are stored: 32 = fp32, 16 = fp16, 8 = signed bytes with one fp32 scale a key.
// Keys lie in groups of 1,024 blocks (4,096 tokens) of one layer: the keys, then with 8 bits their scales. The card, the pages in
// system memory and the files of stored conversations hold the same bytes.
#pragma once
#include <cstddef>

namespace neo {
constexpr size_t pk_key_bytes(int bits) { return (size_t)128 * bits / 8; }  // a key without its scale
constexpr size_t PK_SCALES = (size_t)1024 * 128;                             // 8 bits: where a group's scales start
constexpr size_t pk_group_bytes(int bits) { return 1024 * (pk_key_bytes(bits) + (bits == 8 ? 4 : 0)); }
int pk_bits();  // NEO_INDEX_BITS: 32 (the default), 16 or 8; one for the process, part of a stored conversation's fingerprint
}  // namespace neo
