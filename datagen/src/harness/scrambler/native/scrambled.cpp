// Scrambled instruction codec (mirrors layout.scatter_field / gather_field,
// randomized.numeric_code / numeric_value and transform._match / encode_scrambled /
// _parcels / decode_scrambled). See scrambled.hpp for the contract.
//
// Integer model. Python ints are unbounded; here field values and codes are int64_t and
// logical words uint64_t (output lengths are at most 64 bits). Every place where the
// Python result could leave those ranges (a shift count of 63 or more, a stored code with
// bit 63 set, a byte offset beyond uint32_t) returns false: the binding then reruns the
// Python reference, which either raises or produces the result the fixed-width code could
// not represent. On real mappings (widths <= 26, positions < 64) these guards never fire.
#include "scrambled.hpp"

#include <limits>

#include "isa.hpp"

namespace ad {

namespace {

constexpr std::int64_t kInt64Max = std::numeric_limits<std::int64_t>::max();

// (1 << width) - 1 as uint64 for 0 <= width <= 64.
std::uint64_t low_mask(int width) {
    return width >= 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << width) - 1;
}

// Bit `index` of a non-negative Python int held in uint64: bits >= 64 are zero.
bool bit_of(std::uint64_t value, int index) {
    return index < 64 && ((value >> index) & 1u);
}

// Python `value << shift` (shift >= 0) when the result fits int64; false otherwise.
// Left shift of a negative value is undefined in C++17, so the range is checked with
// floor_shift_right and the shift itself is done on the unsigned representation.
bool shift_left(std::int64_t value, int shift, std::int64_t& out) {
    if (shift < 0) return false;  // Python: ValueError("negative shift count")
    if (value == 0) {
        out = 0;
        return true;
    }
    if (shift >= 64) return false;
    const std::int64_t high = floor_shift_right(kInt64Max, shift);
    const std::int64_t low = floor_shift_right(std::numeric_limits<std::int64_t>::min(), shift);
    if (value > high || value < low) return false;
    out = static_cast<std::int64_t>(static_cast<std::uint64_t>(value) << shift);
    return true;
}

// Python `value >> shift` for any shift >= 0, including shifts past 63 (result 0 or -1).
std::int64_t shift_right(std::int64_t value, int shift) {
    if (shift >= 63) return value < 0 ? -1 : 0;
    return floor_shift_right(value, shift);
}

std::uint64_t read_parcel(const std::uint8_t* p, bool big_endian) {
    // int.from_bytes(data[k:k + 2], parcel_endian): only the two bytes of one parcel swap.
    return big_endian ? (std::uint64_t{p[0]} << 8) | p[1] : (std::uint64_t{p[1]} << 8) | p[0];
}

}  // namespace

bool scatter_field(const Placement& fp, std::int64_t encoded, std::uint64_t& word) {
    // domain_size = len(codebook) if codebook else 1 << width; 0 <= encoded < domain_size.
    if (encoded < 0) return false;
    if (!fp.codebook.empty()) {
        if (static_cast<std::uint64_t>(encoded) >= fp.codebook.size()) return false;
    } else {
        // `1 << width` with a negative width raises ValueError in Python, as does the
        // range check failing; widths >= 63 admit every non-negative int64.
        if (fp.width < 0) return false;
        if (fp.width < 63 && encoded >= (std::int64_t{1} << fp.width)) return false;
    }
    std::int64_t code = encoded;
    if (!fp.codebook.empty()) {
        code = fp.codebook[static_cast<std::size_t>(encoded)];
        if (code < 0) return false;  // -1 marks an unassigned input
    }
    // Both operands are non-negative, so the XOR of their two's-complement words equals
    // Python's XOR of unbounded ints.
    const std::uint64_t stored = static_cast<std::uint64_t>(code) ^ fp.mask;
    std::uint64_t out = 0;
    for (std::size_t i = 0; i < fp.positions.size(); ++i) {
        if (!bit_of(stored, static_cast<int>(i))) continue;
        const int pos = fp.positions[i];
        if (pos < 0) return false;    // Python: negative shift count
        if (pos >= 64) return false;  // word would exceed 64 bits (fallback)
        out |= std::uint64_t{1} << pos;
    }
    word = out;
    return true;
}

bool gather_field(const Placement& fp, std::uint64_t word, std::int64_t& encoded) {
    // The Python "word must be non-negative" check cannot fail on a uint64 word.
    std::uint64_t stored = 0;
    for (std::size_t i = 0; i < fp.positions.size(); ++i) {
        const int pos = fp.positions[i];
        if (pos < 0) return false;  // Python: negative shift count
        if (!bit_of(word, pos)) continue;
        if (i >= 64) return false;  // stored code beyond 64 bits (fallback)
        stored |= std::uint64_t{1} << i;
    }
    const std::uint64_t code = stored ^ fp.mask;
    if (code > static_cast<std::uint64_t>(kInt64Max)) return false;  // beyond int64 (fallback)
    const std::int64_t value = static_cast<std::int64_t>(code);
    if (fp.codebook.empty()) {
        encoded = value;
        return true;
    }
    // tuple.index: the FIRST position holding the code; ValueError when absent.
    for (std::size_t i = 0; i < fp.codebook.size(); ++i) {
        if (fp.codebook[i] == value) {
            encoded = static_cast<std::int64_t>(i);
            return true;
        }
    }
    return false;
}

bool numeric_code(const SourceField& fs, int width, std::int64_t value, bool pcrel,
                  std::int64_t& code) {
    if (pcrel) {
        // value % (1 << implicit_low): Python's modulo by a positive power of two is zero
        // exactly when the low bits of the two's-complement value are zero.
        if (fs.implicit_low < 0) return false;  // negative shift count
        if (fs.implicit_low >= 63) return false;  // fallback: modulus beyond int64
        if (has_low_bits(value, fs.implicit_low)) return false;
        // raw = value >> implicit_low (floor shift for negative values).
        const std::int64_t raw = floor_shift_right(value, fs.implicit_low);
        // -(1 << (width - 1)) <= raw < 1 << (width - 1); width < 1 is a negative shift.
        if (width < 1) return false;
        if (width - 1 < 63) {
            const std::int64_t half = std::int64_t{1} << (width - 1);
            if (raw < -half || raw >= half) return false;
        }
        // raw & ((1 << width) - 1): two's-complement truncation to `width` bits. For
        // width >= 64 a negative raw would become a positive int of 64+ bits (fallback).
        if (width >= 64 && raw < 0) return false;
        code = static_cast<std::int64_t>(static_cast<std::uint64_t>(raw) & low_mask(width));
        return true;
    }
    std::int64_t raw;
    if (!field_code(fs, value, raw)) return false;
    const int source_width = fs.width();
    // `fs.signed and raw >> (source_width - 1)`: evaluated only for signed fields; raw is
    // a non-negative code from field_code, so >> is a plain shift.
    if (fs.is_signed) {
        if (source_width < 1) return false;  // negative shift count
        if (shift_right(raw, source_width - 1) != 0) {
            // raw |= ((1 << width) - 1) ^ ((1 << source_width) - 1): sign-extend the code
            // from source_width to width bits (empty when width <= source_width; for
            // width < source_width the XOR yields the bits in between, as in Python).
            if (width < 0) return false;  // negative shift count
            if (source_width >= 64) return false;  // fallback (field_code cannot get here)
            const std::uint64_t extension = low_mask(width) ^ low_mask(source_width);
            const std::uint64_t result = static_cast<std::uint64_t>(raw) | extension;
            if (result > static_cast<std::uint64_t>(kInt64Max)) return false;  // fallback
            raw = static_cast<std::int64_t>(result);
        }
    }
    code = raw;
    return true;
}

bool numeric_value(const SourceField& fs, int width, std::int64_t raw, bool pcrel,
                   std::int64_t& value) {
    if (pcrel) {
        // value = raw - (1 << width) if raw >> (width - 1) else raw (floor shift: a
        // negative raw is truthy), then value << implicit_low.
        if (width < 1) return false;  // negative shift count
        std::int64_t v = raw;
        if (shift_right(raw, width - 1) != 0) {
            if (width >= 63) return false;  // 1 << width beyond int64 (fallback)
            const std::int64_t span = std::int64_t{1} << width;
            if (raw < std::numeric_limits<std::int64_t>::min() + span) return false;  // fallback
            v = raw - span;
        }
        return shift_left(v, fs.implicit_low, value);
    }
    // field_value(fs, raw & ((1 << source_width) - 1)): & with a positive mask takes the
    // low bits of the two's-complement value, also for a negative raw.
    const int source_width = fs.width();
    if (source_width >= 63) return false;  // fallback
    const std::int64_t low = static_cast<std::int64_t>(static_cast<std::uint64_t>(raw) &
                                                       low_mask(source_width));
    std::int64_t v;
    if (!field_value(fs, low, v)) return false;
    // Canonical extension check: re-encoding must reproduce raw exactly.
    std::int64_t check;
    if (!numeric_code(fs, width, v, false, check)) return false;
    if (check != raw) return false;
    value = v;
    return true;
}

int match_scrambled(const Codec& codec, int bits, std::uint64_t word) {
    // _decoder(mapping)[1].get(bits, ()): mask groups in first-seen order; the first
    // group whose value table holds word & mask wins.
    for (const auto& entry : codec.groups) {
        if (entry.first != bits) continue;
        for (const MaskGroup& group : entry.second) {
            const auto it = group.values.find(word & group.mask);
            if (it != group.values.end()) return it->second;
        }
        return -1;
    }
    return -1;
}

bool encode_scrambled(const Isa& isa, const Codec& codec, int spec_index,
                      const std::int64_t* values, std::uint64_t& word, int& bits) {
    if (spec_index < 0 || static_cast<std::size_t>(spec_index) >= isa.specs.size() ||
        static_cast<std::size_t>(spec_index) >= codec.specs.size()) {
        return false;  // unknown instruction
    }
    const Spec& spec = isa.specs[static_cast<std::size_t>(spec_index)];
    const SpecCodec& sc = codec.specs[static_cast<std::size_t>(spec_index)];
    if (!sc.enabled) return false;  // disabled by the selected register architecture
    const SourceFormat& source = isa.formats[static_cast<std::size_t>(spec.format)];
    const Layout& layout = codec.layouts[static_cast<std::size_t>(sc.layout)];
    std::uint64_t out = layout.fixed_value;
    // Source field order (FormatSpec.fields), as the Python loop.
    for (std::size_t i = 0; i < source.fields.size(); ++i) {
        const SourceField& fs = source.fields[i];
        const std::int64_t value = values[i];
        // fixed_constraints(spec), checked before the layout skips an omitted field.
        if (spec.fixed_constraints[i].has && value != spec.fixed_constraints[i].value) return false;
        const Placement& fp = sc.placements[i];
        if (!fp.present) continue;
        std::int64_t encoded;
        if (codec.randomize && fs.kind == FieldKind::Immediate) {
            if (!numeric_code(fs, fp.width, value, spec.pcrel && fs.is_imm, encoded)) return false;
        } else if (codec.randomize && fs.kind == FieldKind::Register) {
            encoded = value;  // architectural number indexes the register codebook
        } else {
            if (!field_code(fs, value, encoded)) return false;  // layout.encode_field
        }
        std::uint64_t placed;
        if (!scatter_field(fp, encoded, placed)) return false;
        out |= placed;
    }
    // The word must match exactly this constructor's dispatch cubes.
    if (match_scrambled(codec, layout.length_bits, out) != spec_index) return false;
    word = out;
    bits = layout.length_bits;
    return true;
}

void write_parcels(const Codec& codec, std::uint64_t word, int bits, std::uint8_t* out) {
    // b"".join(((word >> 16k) & 0xffff).to_bytes(2, endian) for k in range(bits // 16)):
    // parcel k (logical bits 16k..16k+15) at bytes 2k, 2k+1 in increasing address order;
    // only the two bytes inside each parcel follow the parcel byte order. bits // 16 is a
    // floor division (bits < 16 writes nothing); words have no bits past 63.
    for (int k = 0; k < bits / 16; ++k) {
        const std::uint64_t parcel = 16 * k < 64 ? (word >> (16 * k)) & 0xffffu : 0;
        const std::uint8_t lo = static_cast<std::uint8_t>(parcel & 0xffu);
        const std::uint8_t hi = static_cast<std::uint8_t>(parcel >> 8);
        out[2 * k] = codec.big_endian ? hi : lo;
        out[2 * k + 1] = codec.big_endian ? lo : hi;
    }
}

bool decode_scrambled(const Isa& isa, const Codec& codec, const std::uint8_t* data,
                      std::size_t size, std::size_t offset, std::size_t end, Decoded& out) {
    // 0 <= offset <= end <= len(data) and offset even (size_t is never negative).
    if (!(offset <= end && end <= size) || offset % 2) return false;
    if (end - offset < 2) return false;  // truncated instruction
    const std::uint64_t first = read_parcel(data + offset, codec.big_endian);
    // dict(dispatch["length"]["codes"])[first & 3]: logical bits 0,1 of parcel 0.
    const int bits = codec.length_bits_by_code[static_cast<std::size_t>(first & 3u)];
    if (bits <= 0 || bits > 64) return false;  // fallback (no real length is outside 16..64)
    const std::size_t nbytes = static_cast<std::size_t>(bits / 8);
    if (nbytes > end - offset) return false;  // offset + size > end, without overflow
    // word = sum(parcel_k << 16k): parcels are disjoint so the sum is an OR.
    std::uint64_t word = 0;
    for (int k = 0; k < bits / 16; ++k) {
        word |= read_parcel(data + offset + 2 * static_cast<std::size_t>(k), codec.big_endian)
                << (16 * k);
    }
    const int spec_index = match_scrambled(codec, bits, word);
    if (spec_index < 0) return false;  // invalid scrambled instruction
    if (offset > std::numeric_limits<std::uint32_t>::max()) return false;  // fallback
    Decoded result;
    result.offset = static_cast<std::uint32_t>(offset);
    result.spec = spec_index;
    result.length = static_cast<int>(nbytes);
    result.raw = word;
    if (spec_index == codec.padding_spec) {  // padding.nop: no operand values
        out = result;
        return true;
    }
    const Spec& spec = isa.specs[static_cast<std::size_t>(spec_index)];
    const SpecCodec& sc = codec.specs[static_cast<std::size_t>(spec_index)];
    const SourceFormat& source = isa.formats[static_cast<std::size_t>(spec.format)];
    for (std::size_t i = 0; i < source.fields.size(); ++i) {
        const SourceField& fs = source.fields[i];
        const Placement& fp = sc.placements[i];
        if (!fp.present) {
            // values[name] = fixed[name]; Python raises KeyError when the omitted field
            // has no fixed value (never on a validated mapping).
            if (!spec.fixed_constraints[i].has) return false;
            result.values[i] = spec.fixed_constraints[i].value;
            continue;
        }
        std::int64_t encoded;
        if (!gather_field(fp, word, encoded)) return false;
        std::int64_t value;
        if (codec.randomize && fs.kind == FieldKind::Immediate) {
            if (!numeric_value(fs, fp.width, encoded, spec.pcrel && fs.is_imm, value)) return false;
        } else if (codec.randomize && fs.kind == FieldKind::Register) {
            value = encoded;
        } else {
            if (!field_value(fs, encoded, value)) return false;  // layout.decode_field
        }
        result.values[i] = value;
    }
    out = result;
    return true;
}

}  // namespace ad
