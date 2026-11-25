// Scrambled instruction codec (mirrors layout.scatter_field / gather_field,
// randomized.numeric_code / numeric_value and transform.encode_scrambled /
// decode_scrambled / _match / _parcels). Owner: worker "scrambled".
//
// Every function is pure C++ over the tables in common.hpp and returns false exactly
// where the Python function raises ValueError (callers then rerun Python for the
// message). No CPython API here.
#pragma once

#include <cstddef>
#include <cstdint>

#include "common.hpp"

namespace ad {

// layout.scatter_field(fp, encoded): logical output bits of a source-encoded value.
bool scatter_field(const Placement& fp, std::int64_t encoded, std::uint64_t& word);

// layout.gather_field(fp, word): source-encoded value stored in a logical word
// (codebook inverse = first index holding the code, like tuple.index).
bool gather_field(const Placement& fp, std::uint64_t word, std::int64_t& encoded);

// randomized.numeric_code(fs, width, value, pcrel).
bool numeric_code(const SourceField& fs, int width, std::int64_t value, bool pcrel,
                  std::int64_t& code);

// randomized.numeric_value(fs, width, raw, pcrel).
bool numeric_value(const SourceField& fs, int width, std::int64_t raw, bool pcrel,
                   std::int64_t& value);

// transform._match(mapping, bits, word): spec index (Codec::padding_spec for padding)
// of the first matching cube, or -1 for None.
int match_scrambled(const Codec& codec, int bits, std::uint64_t word);

// transform.encode_scrambled(spec_id, values, mapping) for a source spec (not padding)
// whose values[] holds every field of its source format, in field order, as plain
// integers. Produces the logical word and its length in bits.
bool encode_scrambled(const Isa& isa, const Codec& codec, int spec,
                      const std::int64_t* values, std::uint64_t& word, int& bits);

// transform._parcels(word, bits, endian): writes 2 * (bits / 16) bytes to `out`
// (bits/8 for every real length: 16, 32, 48, 64).
void write_parcels(const Codec& codec, std::uint64_t word, int bits, std::uint8_t* out);

// transform.decode_scrambled(data, offset, end, mapping) after its argument checks.
// out.values follows the source format field order (padding: no values).
bool decode_scrambled(const Isa& isa, const Codec& codec, const std::uint8_t* data,
                      std::size_t size, std::size_t offset, std::size_t end, Decoded& out);

}  // namespace ad
