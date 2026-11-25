// Source RV32IMC codec (mirrors isa.py). Owner: lead.
#pragma once

#include <cstddef>
#include <cstdint>

#include "common.hpp"

namespace ad {

// isa.field_value(field, code): semantic value of encoded `code`. False where Python
// raises ValueError (code outside the field width).
bool field_value(const SourceField& field, std::int64_t code, std::int64_t& value);

// isa.field_code(field, value): encoded integer of semantic `value`. False where Python
// raises ValueError (not representable, register outside the domain, ...).
bool field_code(const SourceField& field, std::int64_t value, std::int64_t& code);

// isa.decode_instruction(data, offset, end) on a byte buffer. On success fills `out`
// (offset, spec, length, raw, values) and returns DecodeError::None.
DecodeError decode_source(const Isa& isa, const std::uint8_t* data, std::size_t size,
                          std::size_t offset, std::size_t end, Decoded& out);

// isa.encode_instruction(spec_id, values) with every field value given (values[] in
// source format field order). Writes length_bits/8 little-endian bytes to `out`.
// False where Python raises.
bool encode_source(const Isa& isa, int spec, const std::int64_t* values, std::uint8_t* out);

}  // namespace ad
