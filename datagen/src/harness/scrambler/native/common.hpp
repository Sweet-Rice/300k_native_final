// Shared data structures of the native scrambler core (harness.scrambler._native).
//
// The C++ core never owns ISA or mapping knowledge of its own: every table below is
// loaded once from the Python objects that define it (isa.FORMATS / isa.INSTRUCTIONS,
// isa._COMMON_MASKS / isa._BUCKETS, and a Mapping's FormatLayouts plus its validated
// constructor pattern table), so the Python modules stay the single source of truth.
// Loading lives in module.cpp; the other components only read these structs.
//
// Error model. Native code never formats a user-facing error. Every fallible function
// returns false (or a DecodeError other than None) when Python would raise; the binding
// then reruns the reference Python implementation on the same input, which raises the
// exact exception type and message. The happy path is therefore the only behaviour the
// native code has to reproduce bit for bit.
//
// Integers. Python ints are unbounded; here every semantic field value is int64_t and
// every instruction word uint64_t (scrambled randomized instructions reach 64 bits).
// Values that do not fit int64_t are rejected while converting from Python (fallback).
// Shifts of negative numbers go through floor_shift_right() so they keep Python's
// floor semantics without relying on implementation-defined behaviour.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ad {

// Largest number of fields in one source format (R and CA have 7).
constexpr int kMaxFields = 8;

// ---------------------------------------------------------------------------------
// Source ISA (mirrors isa.FieldSpec / FormatSpec / InstructionSpec).

enum class FieldKind : std::uint8_t { Selector, Register, Immediate, Reserved };

struct SourceField {
    std::string name;
    FieldKind kind = FieldKind::Selector;
    std::vector<int> positions;           // positions[i] = instruction bit of encoded bit i
    bool is_signed = false;
    int implicit_low = 0;
    std::vector<int> register_domain;     // encoded code -> architectural register
    bool is_imm = false;                  // name == "imm" (PC-relative widening applies)
    int width() const { return static_cast<int>(positions.size()); }
};

struct SourceFormat {
    std::string name;
    int length_bits = 0;                  // 16 or 32
    std::vector<SourceField> fields;      // FormatSpec.fields order; fields[0] is quadrant
};

// One optional semantic value per field of the spec's format, by field index.
struct FieldConstraint {
    bool has = false;
    std::int64_t value = 0;
};

struct Spec {
    std::string spec_id;
    int format = -1;                                      // index into Isa::formats
    std::array<FieldConstraint, kMaxFields> fixed{};      // InstructionSpec.fixed_values
    std::array<FieldConstraint, kMaxFields> fixed_constraints{};  // layout.fixed_constraints()
                                                          // (fixed_values + quadrant=3 at 32 bits)
    std::vector<int> nonzero;                             // field indices, spec order
    std::vector<std::pair<int, std::vector<std::int64_t>>> excluded;  // (field, values)
    std::vector<int> implicit_registers;
    bool pcrel = false;                                   // format in randomized.PCREL_FORMATS
};

// One entry of isa._BUCKETS: an InstructionSpec with its fixed-bit (mask, value).
struct SourceMatcher {
    std::uint32_t mask = 0;
    std::uint32_t value = 0;
    int spec = -1;
};

struct Isa {
    std::vector<SourceFormat> formats;
    std::vector<Spec> specs;                              // INSTRUCTIONS order
    std::uint32_t common_mask16 = 0, common_mask32 = 0;   // isa._COMMON_MASKS
    // isa._BUCKETS keyed by (length_bits << 32) | (raw & common mask); entry order kept.
    std::unordered_map<std::uint64_t, std::vector<SourceMatcher>> buckets;
};

// ---------------------------------------------------------------------------------
// One decoded instruction (source or scrambled). values[] follows the field order of
// the spec's SOURCE format; entries past the format's field count are unused.

struct Decoded {
    std::uint32_t offset = 0;
    int spec = -1;                                        // index into Isa::specs,
                                                          // or Codec::padding_spec
    int length = 0;                                       // bytes
    std::uint64_t raw = 0;                                // instruction word as integer
    std::array<std::int64_t, kMaxFields> values{};
};

// Why a source decode failed; mirrors the ValueError/RuntimeError branches of
// isa.decode_instruction (the message itself always comes from Python).
enum class DecodeError : std::uint8_t {
    None = 0,
    Window,        // offset/end outside the data
    Misaligned,    // odd offset
    Truncated,     // fewer than 2 bytes before end
    Wide48,        // >=48-bit instruction prefix
    Truncated32,   // 32-bit instruction crossing end
    Unsupported,   // no InstructionSpec matches
    Ambiguous,     // more than one matches (RuntimeError in Python)
};

// ---------------------------------------------------------------------------------
// Scrambled geometry of one Mapping (mirrors layout.FieldPlacement / FormatLayout and
// the dispatch tables transform._decoder builds from constructor_pattern_table()).

struct Placement {
    bool present = false;                 // field name is in FormatLayout.fields
    int width = 0;
    std::vector<int> positions;           // logical output bit of stored bit i
    std::uint64_t mask = 0;               // XOR applied to stored bits
    std::vector<std::int64_t> codebook;   // empty = identity, -1 = unassigned input
};

struct Layout {
    std::string name;                     // FORMATS id or C_NOP / C_EBREAK / PADDING_NOP
    int length_bits = 0;                  // 16, 32, 48 or 64
    std::uint64_t fixed_mask = 0, fixed_value = 0;
};

// Per-spec view of the mapping: the layout format_id_for_spec() selects and one
// Placement per field of the spec's SOURCE format (absent when the layout omits it).
struct SpecCodec {
    int layout = -1;                      // index into Codec::layouts
    bool enabled = false;                 // transform.enabled_spec_ids()
    std::array<Placement, kMaxFields> placements{};
};

// transform._decoder(): for each output length, the cube masks in first-seen order,
// each with value -> spec. Spec index Codec::padding_spec stands for "padding.nop".
struct MaskGroup {
    std::uint64_t mask = 0;
    std::unordered_map<std::uint64_t, int> values;
};

struct Codec {
    bool randomize = false;
    bool big_endian = false;              // Mapping.parcel_endian == "big"
    std::array<int, 4> length_bits_by_code{};   // dispatch["length"]["codes"]
    std::vector<Layout> layouts;
    std::vector<SpecCodec> specs;         // parallel to Isa::specs
    int padding_spec = -1;                // == Isa::specs.size() when randomized
    int padding_layout = -1;              // index of PADDING_NOP when randomized
    // Output length in bits -> mask groups, in transform._decoder order.
    std::vector<std::pair<int, std::vector<MaskGroup>>> groups;
};

// ---------------------------------------------------------------------------------
// Whole-image analysis (image.analyze_image). Instructions are stored in image order.

struct Analysis {
    std::vector<Decoded> instructions;
    std::uint32_t used_registers = 0;     // bit r set = xr used (x0 always set)
};

// ---------------------------------------------------------------------------------
// Small helpers shared by every component.

// Python's `value >> shift` for a possibly negative value (floor division by 2**shift).
inline std::int64_t floor_shift_right(std::int64_t value, int shift) {
    if (value >= 0) return value >> shift;
    return -((-(value + 1)) >> shift) - 1;
}

// Python's `value % (1 << shift) != 0` for a power-of-two modulus (two's complement).
inline bool has_low_bits(std::int64_t value, int shift) {
    return (static_cast<std::uint64_t>(value) & ((std::uint64_t{1} << shift) - 1)) != 0;
}

}  // namespace ad
