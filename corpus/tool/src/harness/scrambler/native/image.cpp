// Whole-image loops (mirrors image.analyze_image, image.transform_image,
// image._transform_randomized, image.restore_image and image._restore_randomized).
#include "image.hpp"

#include <cstring>

#include "isa.hpp"
#include "records.hpp"
#include "scrambled.hpp"

namespace ad {

bool analyze_image(const Isa& isa, const std::uint8_t* data, std::size_t size,
                   const std::vector<Range>& ranges, Analysis& out) {
    out.instructions.clear();
    out.used_registers = 1u;  // x0 is always included
    for (const auto& [start, end] : ranges) {
        if (start < 0 || end < start || static_cast<std::uint64_t>(end) > size) return false;
        std::size_t offset = static_cast<std::size_t>(start);
        const std::size_t stop = static_cast<std::size_t>(end);
        while (offset < stop) {
            Decoded inst;
            if (decode_source(isa, data, size, offset, stop, inst) != DecodeError::None) return false;
            const Spec& spec = isa.specs[static_cast<std::size_t>(inst.spec)];
            for (int reg : spec.implicit_registers) out.used_registers |= 1u << reg;
            const SourceFormat& fmt = isa.formats[static_cast<std::size_t>(spec.format)];
            for (std::size_t i = 0; i < fmt.fields.size(); ++i) {
                if (fmt.fields[i].kind == FieldKind::Register) {
                    out.used_registers |= 1u << static_cast<unsigned>(inst.values[i]);
                }
            }
            out.instructions.push_back(inst);
            offset += static_cast<std::size_t>(inst.length);
        }
        // decode_source never crosses `stop`, so the loop ends exactly on it.
    }
    return true;
}

bool transform_ordinary(const Isa& isa, const Codec& codec, const Analysis& analysis,
                        std::vector<std::uint8_t>& out) {
    for (const Decoded& inst : analysis.instructions) {
        std::uint64_t word;
        int bits;
        if (!encode_scrambled(isa, codec, inst.spec, inst.values.data(), word, bits)) return false;
        if (2 * (bits / 16) != inst.length || inst.offset + static_cast<std::size_t>(inst.length) > out.size()) return false;
        write_parcels(codec, word, bits, out.data() + inst.offset);
    }
    return true;
}

bool encode_instructions(const Isa& isa, const Codec& codec, const Analysis& analysis,
                         const std::unordered_map<std::uint32_t, std::int64_t>& imm_overrides,
                         std::vector<std::vector<std::uint8_t>>& out) {
    out.clear();
    out.reserve(analysis.instructions.size());
    for (const Decoded& inst : analysis.instructions) {
        std::array<std::int64_t, kMaxFields> values = inst.values;
        const auto override_it = imm_overrides.find(inst.offset);
        if (override_it != imm_overrides.end()) {
            // {**values, "imm": immediates[offset]}: only formats with an "imm" field
            // carry relocations; anything else is left to Python.
            const Spec& spec = isa.specs[static_cast<std::size_t>(inst.spec)];
            const SourceFormat& fmt = isa.formats[static_cast<std::size_t>(spec.format)];
            int imm = -1;
            for (std::size_t i = 0; i < fmt.fields.size(); ++i) {
                if (fmt.fields[i].is_imm) imm = static_cast<int>(i);
            }
            if (imm < 0) return false;
            values[static_cast<std::size_t>(imm)] = override_it->second;
        }
        std::uint64_t word;
        int bits;
        if (!encode_scrambled(isa, codec, inst.spec, values.data(), word, bits)) return false;
        std::vector<std::uint8_t> bytes(static_cast<std::size_t>(2 * (bits / 16)));  // len(_parcels(...))
        write_parcels(codec, word, bits, bytes.data());
        out.push_back(std::move(bytes));
    }
    return true;
}

bool restore_ordinary(const Isa& isa, const Codec& codec, const std::uint8_t* data, std::size_t size,
                      const std::vector<InstructionRecord>& records, std::vector<std::uint8_t>& out) {
    for (const InstructionRecord& rec : records) {
        const std::size_t pos = static_cast<std::size_t>(rec.output_offset);
        const std::size_t length = static_cast<std::size_t>(rec.output_length);
        Decoded decoded;
        if (!decode_scrambled(isa, codec, data, size, pos, pos + length, decoded)) return false;
        if (static_cast<std::size_t>(decoded.length) != length || decoded.spec != rec.spec) return false;
        if (decoded.spec < 0 || decoded.spec >= static_cast<int>(isa.specs.size())) return false;
        const Spec& spec = isa.specs[static_cast<std::size_t>(decoded.spec)];
        if (static_cast<std::size_t>(isa.formats[static_cast<std::size_t>(spec.format)].length_bits / 8) != length) {
            return false;
        }
        if (pos + length > out.size()) return false;
        if (!encode_source(isa, decoded.spec, decoded.values.data(), out.data() + pos)) return false;
    }
    return true;
}

bool restore_randomized(const Isa& isa, const Codec& codec, const std::uint8_t* data, std::size_t size,
                        const std::vector<RestoreRecord>& records, std::uint8_t* out, std::size_t out_size) {
    // Validate and encode everything first; `out` is written only when all records pass,
    // so a fallback to Python starts from untouched state.
    std::vector<std::pair<std::size_t, std::array<std::uint8_t, 4>>> writes;
    writes.reserve(records.size());
    for (const RestoreRecord& rec : records) {
        if (rec.output_offset < 0 || rec.output_length < 0 || rec.input_offset < 0) return false;
        const std::size_t output = static_cast<std::size_t>(rec.output_offset);
        Decoded decoded;
        if (!decode_scrambled(isa, codec, data, size, output, output + static_cast<std::size_t>(rec.output_length),
                              decoded)) {
            return false;
        }
        if (decoded.spec != rec.spec || decoded.length != rec.output_length) return false;
        if (decoded.spec < 0 || decoded.spec >= static_cast<int>(isa.specs.size())) return false;
        const Spec& spec = isa.specs[static_cast<std::size_t>(decoded.spec)];
        const SourceFormat& fmt = isa.formats[static_cast<std::size_t>(spec.format)];
        std::array<std::int64_t, kMaxFields> values = decoded.values;
        if (rec.has_patch) {
            int imm = -1;
            for (std::size_t i = 0; i < fmt.fields.size(); ++i) {
                if (fmt.fields[i].is_imm) imm = static_cast<int>(i);
            }
            if (imm < 0) return false;                                     // values["imm"] KeyError
            if (values[static_cast<std::size_t>(imm)] == rec.patch_imm) return false;  // redundant patch
            values[static_cast<std::size_t>(imm)] = rec.patch_imm;
        }
        std::array<std::uint8_t, 4> bytes{};
        if (!encode_source(isa, decoded.spec, values.data(), bytes.data())) return false;
        const int length = fmt.length_bits / 8;
        if (length != rec.input_length) return false;
        const std::size_t source = static_cast<std::size_t>(rec.input_offset);
        if (source + static_cast<std::size_t>(length) > out_size) return false;
        writes.emplace_back(source, bytes);
    }
    for (std::size_t i = 0; i < records.size(); ++i) {
        const int length = static_cast<int>(records[i].input_length);
        std::memcpy(out + writes[i].first, writes[i].second.data(), static_cast<std::size_t>(length));
    }
    return true;
}

}  // namespace ad
