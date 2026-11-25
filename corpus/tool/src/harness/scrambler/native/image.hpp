// Whole-image loops (mirrors the per-instruction loops of image.py). Owner: lead.
// Pure C++: each function returns false where the Python loop would raise.
#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common.hpp"

namespace ad {

using Range = std::pair<std::int64_t, std::int64_t>;

// image.analyze_image decode loop over validated, sorted code ranges.
bool analyze_image(const Isa& isa, const std::uint8_t* data, std::size_t size,
                   const std::vector<Range>& ranges, Analysis& out);

// image.transform_image (ordinary geometry): encodes every analysed instruction in
// place into `out` (a copy of the source image).
bool transform_ordinary(const Isa& isa, const Codec& codec, const Analysis& analysis,
                        std::vector<std::uint8_t>& out);

// The encode loop of image._transform_randomized: encode_scrambled of every analysed
// instruction, with "imm" replaced by imm_overrides[offset] where present.
bool encode_instructions(const Isa& isa, const Codec& codec, const Analysis& analysis,
                         const std::unordered_map<std::uint32_t, std::int64_t>& imm_overrides,
                         std::vector<std::vector<std::uint8_t>>& out);

// image.restore_image (ordinary) after record validation: decode each scrambled
// instruction, check its spec and length, re-encode the source bytes into `out`.
struct InstructionRecord;
bool restore_ordinary(const Isa& isa, const Codec& codec, const std::uint8_t* data, std::size_t size,
                      const std::vector<InstructionRecord>& records, std::vector<std::uint8_t>& out);

// One record of image._restore_randomized's instruction loop.
struct RestoreRecord {
    std::int64_t input_offset = 0, output_offset = 0, output_length = 0, input_length = 0;
    int spec = -1;
    bool has_patch = false;
    std::int64_t patch_imm = 0;
};

bool restore_randomized(const Isa& isa, const Codec& codec, const std::uint8_t* data, std::size_t size,
                        const std::vector<RestoreRecord>& records, std::uint8_t* out, std::size_t out_size);

}  // namespace ad
