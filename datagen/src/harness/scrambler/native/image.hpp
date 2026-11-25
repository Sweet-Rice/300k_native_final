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

}  // namespace ad
