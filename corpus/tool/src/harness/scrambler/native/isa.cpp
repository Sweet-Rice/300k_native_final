// Source RV32IMC codec (mirrors isa.py: field_value, field_code, _gather, _scatter,
// decode_instruction, encode_instruction).
#include "isa.hpp"

#include <algorithm>

namespace ad {

namespace {

// isa._gather: encoded bit i comes from instruction bit positions[i].
std::uint32_t gather(std::uint32_t raw, const std::vector<int>& positions) {
    std::uint32_t code = 0;
    for (std::size_t i = 0; i < positions.size(); ++i) {
        code |= ((raw >> positions[i]) & 1u) << i;
    }
    return code;
}

// isa._scatter: inverse of gather.
std::uint32_t scatter(std::uint64_t code, const std::vector<int>& positions) {
    std::uint32_t raw = 0;
    for (std::size_t i = 0; i < positions.size(); ++i) {
        raw |= static_cast<std::uint32_t>((code >> i) & 1u) << positions[i];
    }
    return raw;
}

}  // namespace

bool field_value(const SourceField& field, std::int64_t code, std::int64_t& value) {
    const int width = field.width();
    if (code < 0 || code >= (std::int64_t{1} << width)) return false;
    if (field.kind == FieldKind::Register) {
        value = field.register_domain[static_cast<std::size_t>(code)];
        return true;
    }
    if (field.kind == FieldKind::Immediate) {
        // Two's-complement sign extension of a `width`-bit code, then the implicit low
        // zero bits (Python: `code -= 1 << width; code << implicit_low`).
        if (field.is_signed && (code >> (width - 1))) code -= std::int64_t{1} << width;
        value = code * (std::int64_t{1} << field.implicit_low);
        return true;
    }
    value = code;
    return true;
}

bool field_code(const SourceField& field, std::int64_t value, std::int64_t& code) {
    const int width = field.width();
    if (field.kind == FieldKind::Register) {
        // register_domain.index(value): first position holding the register.
        const auto& domain = field.register_domain;
        auto it = std::find(domain.begin(), domain.end(), value);
        if (it == domain.end()) return false;
        code = it - domain.begin();
        return true;
    }
    if (field.kind == FieldKind::Immediate) {
        if (has_low_bits(value, field.implicit_low)) return false;  // value % scale
        const std::int64_t stored = floor_shift_right(value, field.implicit_low);
        std::int64_t low = 0, high = (std::int64_t{1} << width) - 1;
        if (field.is_signed) {
            low = -(std::int64_t{1} << (width - 1));
            high = (std::int64_t{1} << (width - 1)) - 1;
        }
        if (stored < low || stored > high) return false;
        // stored & ((1 << width) - 1) on the two's-complement representation.
        code = static_cast<std::int64_t>(static_cast<std::uint64_t>(stored) &
                                         ((std::uint64_t{1} << width) - 1));
        return true;
    }
    if (value < 0 || value >= (std::int64_t{1} << width)) return false;
    code = value;
    return true;
}

DecodeError decode_source(const Isa& isa, const std::uint8_t* data, std::size_t size,
                          std::size_t offset, std::size_t end, Decoded& out) {
    if (!(offset <= end && end <= size)) return DecodeError::Window;
    if (offset % 2) return DecodeError::Misaligned;
    const std::size_t available = end - offset;
    if (available < 2) return DecodeError::Truncated;
    const std::uint32_t parcel = data[offset] | (static_cast<std::uint32_t>(data[offset + 1]) << 8);
    int length;
    std::uint32_t raw;
    if ((parcel & 0b11u) != 0b11u) {
        length = 2;
        raw = parcel;
    } else if ((parcel & 0b11111u) == 0b11111u) {
        return DecodeError::Wide48;
    } else if (available < 4) {
        return DecodeError::Truncated32;
    } else {
        length = 4;
        raw = parcel | (static_cast<std::uint32_t>(data[offset + 2]) << 16) |
              (static_cast<std::uint32_t>(data[offset + 3]) << 24);
    }
    const int length_bits = length * 8;
    const std::uint32_t common = length_bits == 16 ? isa.common_mask16 : isa.common_mask32;
    const auto bucket = isa.buckets.find((static_cast<std::uint64_t>(length_bits) << 32) | (raw & common));
    if (bucket == isa.buckets.end()) return DecodeError::Unsupported;

    // Field values are computed once per format, like format_values in Python.
    int matched = -1, matches = 0;
    int values_format = -1;
    std::array<std::int64_t, kMaxFields> values{};
    std::array<std::int64_t, kMaxFields> matched_values{};
    for (const SourceMatcher& matcher : bucket->second) {
        if ((raw & matcher.mask) != matcher.value) continue;
        const Spec& spec = isa.specs[static_cast<std::size_t>(matcher.spec)];
        const SourceFormat& fmt = isa.formats[static_cast<std::size_t>(spec.format)];
        if (values_format != spec.format) {
            for (std::size_t i = 0; i < fmt.fields.size(); ++i) {
                // A gathered code always fits its field, so field_value cannot fail.
                field_value(fmt.fields[i], gather(raw, fmt.fields[i].positions), values[i]);
            }
            values_format = spec.format;
        }
        bool rejected = false;
        for (int field : spec.nonzero) {
            if (values[static_cast<std::size_t>(field)] == 0) rejected = true;
        }
        for (const auto& [field, excluded] : spec.excluded) {
            const std::int64_t v = values[static_cast<std::size_t>(field)];
            if (std::find(excluded.begin(), excluded.end(), v) != excluded.end()) rejected = true;
        }
        if (rejected) continue;
        if (++matches == 1) {
            matched = matcher.spec;
            matched_values = values;
        }
    }
    if (matches == 0) return DecodeError::Unsupported;
    if (matches > 1) return DecodeError::Ambiguous;
    out.offset = static_cast<std::uint32_t>(offset);
    out.spec = matched;
    out.length = length;
    out.raw = raw;
    out.values = matched_values;
    return DecodeError::None;
}

bool encode_source(const Isa& isa, int spec_index, const std::int64_t* values, std::uint8_t* out) {
    const Spec& spec = isa.specs[static_cast<std::size_t>(spec_index)];
    const SourceFormat& fmt = isa.formats[static_cast<std::size_t>(spec.format)];
    std::uint32_t raw = 0;
    for (std::size_t i = 0; i < fmt.fields.size(); ++i) {
        const std::int64_t value = values[i];
        std::int64_t code;
        if (!field_code(fmt.fields[i], value, code)) return false;
        if (spec.fixed[i].has && value != spec.fixed[i].value) return false;
        for (int field : spec.nonzero) {
            if (static_cast<std::size_t>(field) == i && value == 0) return false;
        }
        for (const auto& [field, excluded] : spec.excluded) {
            if (static_cast<std::size_t>(field) == i &&
                std::find(excluded.begin(), excluded.end(), value) != excluded.end()) {
                return false;
            }
        }
        raw |= scatter(static_cast<std::uint64_t>(code), fmt.fields[i].positions);
    }
    for (int b = 0; b < fmt.length_bits / 8; ++b) out[b] = static_cast<std::uint8_t>(raw >> (8 * b));
    return true;
}

}  // namespace ad
