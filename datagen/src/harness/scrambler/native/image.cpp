// Whole-image loops (mirrors image.analyze_image, image.transform_image,
// image._transform_randomized).
#include "image.hpp"

#include <cstring>

#include "isa.hpp"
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

}  // namespace ad
