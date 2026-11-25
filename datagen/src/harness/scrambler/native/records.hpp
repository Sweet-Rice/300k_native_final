// Happy-path checks of image metadata held in Python objects. Owner: worker "records".
//
// Each function returns 1 when the mirrored Python code would complete without raising,
// 0 when it would raise or when an input is unusual (non-exact dict/list/int/str types,
// ints beyond int64) so that the caller reruns the Python reference, and -1 with a
// Python exception set only on an internal failure (e.g. MemoryError).
#pragma once

#include <Python.h>

#include <cstdint>
#include <utility>
#include <vector>

#include "common.hpp"

namespace ad {

using Range = std::pair<std::int64_t, std::int64_t>;

// One record of image["instructions"].
struct InstructionRecord {
    std::int64_t input_offset = 0, output_offset = 0, input_length = 0, output_length = 0;
    int spec = -1;                        // index into Isa::specs
};

// Mirrors the instruction loop of mapping._validate_image (from `records = image[
// "instructions"]` through `if index != len(records)`), given the already validated
// input ranges. `spec_index` maps spec_id str -> int index (isa.INSTRUCTIONS order).
int check_ordinary_records(const Isa& isa, PyObject* records, const std::vector<Range>& input_ranges,
                           PyObject* spec_index);

// Parses image["instructions"] for image.restore_image (ordinary) into `out` while
// checking exactly what restore_image checks per record before decoding: exact key
// set, non-bool ints, offsets == running position, lengths 2/4 and equal, known
// spec_id, record within its code range, full coverage of `code_ranges` and no extra
// records. Decoding itself is not done here.
int parse_restore_records(const Isa& isa, PyObject* records, const std::vector<Range>& code_ranges,
                          PyObject* spec_index, std::vector<InstructionRecord>& out);

}  // namespace ad
