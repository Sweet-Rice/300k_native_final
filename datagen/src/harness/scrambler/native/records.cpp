// Happy-path checks of image["instructions"] (mirrors the per-record checks of
// mapping._validate_image and image.restore_image for ordinary geometry).
//
// Status values: 1 = the Python code accepts every record, 0 = fall back to Python
// (it would raise, or an input is not of an exact expected type), -1 = internal
// failure with a Python exception set. No Python code runs here: every object is
// touched only through exact-type C API accessors, so nothing can mutate the inputs
// mid-loop and every reference taken is borrowed.
#include "records.hpp"

#include <new>

namespace ad {

namespace {

constexpr int kStatusOk = 1;
constexpr int kFallback = 0;
constexpr int kInternal = -1;

// _INSTRUCTION_KEYS; the four integer keys come first.
enum Slot { kInputOffset = 0, kOutputOffset, kInputLength, kOutputLength, kSpecId, kSlotCount };
const char* const kKeys[kSlotCount] = {
    "input_offset", "output_offset", "input_length", "output_length", "spec_id",
};

// Exact int (never bool or an int subclass) that fits int64.
bool exact_int64(PyObject* value, std::int64_t& out) {
    if (!PyLong_CheckExact(value)) return false;
    int overflow = 0;
    long long v = PyLong_AsLongLongAndOverflow(value, &overflow);
    if (overflow != 0) return false;
    if (v == -1 && PyErr_Occurred()) {
        PyErr_Clear();
        return false;
    }
    out = static_cast<std::int64_t>(v);
    return true;
}

// One record: an exact dict whose keys are exactly the five exact-str names of
// _INSTRUCTION_KEYS, four exact ints fitting int64 and an exact-str spec_id present
// in spec_index. Mirrors `_object(records[i], label, _INSTRUCTION_KEYS)`, the `_int`
// calls and the INSTRUCTION_BY_ID lookup (mapping.py), and the isinstance(dict), key
// set, non-bool int and `spec_id in INSTRUCTION_BY_ID` checks of restore_image.
int read_record(const Isa& isa, PyObject* record, PyObject* spec_index, InstructionRecord& out) {
    if (!PyDict_CheckExact(record) || PyDict_GET_SIZE(record) != kSlotCount) return kFallback;
    std::int64_t ints[4] = {0, 0, 0, 0};
    PyObject* spec_id = nullptr;
    unsigned seen = 0;
    Py_ssize_t it = 0;
    PyObject* key = nullptr;
    PyObject* value = nullptr;
    while (PyDict_Next(record, &it, &key, &value)) {
        if (!PyUnicode_CheckExact(key)) return kFallback;
        int slot = -1;
        for (int s = 0; s < kSlotCount; ++s) {
            // Does not raise; non-ASCII keys simply compare unequal.
            if (PyUnicode_CompareWithASCIIString(key, kKeys[s]) == 0) {
                slot = s;
                break;
            }
        }
        if (slot < 0 || (seen & (1u << slot)) != 0) return kFallback;
        seen |= 1u << slot;
        if (slot == kSpecId) {
            spec_id = value;
        } else if (!exact_int64(value, ints[slot])) {
            return kFallback;
        }
    }
    if (seen != (1u << kSlotCount) - 1 || spec_id == nullptr) return kFallback;

    if (!PyUnicode_CheckExact(spec_id) || !PyDict_CheckExact(spec_index)) return kFallback;
    PyObject* index_obj = PyDict_GetItemWithError(spec_index, spec_id);  // borrowed
    if (index_obj == nullptr) return PyErr_Occurred() ? kInternal : kFallback;
    std::int64_t index = 0;
    if (!exact_int64(index_obj, index) || index < 0 ||
        index >= static_cast<std::int64_t>(isa.specs.size())) {
        return kFallback;
    }
    int format = isa.specs[static_cast<std::size_t>(index)].format;
    if (format < 0 || static_cast<std::size_t>(format) >= isa.formats.size()) return kFallback;

    out.input_offset = ints[kInputOffset];
    out.output_offset = ints[kOutputOffset];
    out.input_length = ints[kInputLength];
    out.output_length = ints[kOutputLength];
    out.spec = static_cast<int>(index);
    return kStatusOk;
}

}  // namespace

// mapping._validate_image, from `records = image["instructions"]` to
// `if index != len(records)`:
//   isinstance(records, list)                         -> exact list
//   index >= len(records)                             -> ends before a code offset
//   _object(record, ..., _INSTRUCTION_KEYS), _int(...) -> read_record
//   INSTRUCTION_BY_ID.get(spec_id)                     -> read_record (spec_index)
//   input_offset == output_offset == pos
//   input_length == output_length == FORMATS[spec.format_id].length_bits // 8
//   pos == end after each range; index == len(records) at the end.
int check_ordinary_records(const Isa& isa, PyObject* records, const std::vector<Range>& input_ranges,
                           PyObject* spec_index) {
    if (!PyList_CheckExact(records)) return kFallback;
    const Py_ssize_t count = PyList_GET_SIZE(records);
    Py_ssize_t index = 0;
    for (const Range& range : input_ranges) {
        const std::int64_t start = range.first, end = range.second;
        std::int64_t pos = start;
        while (pos < end) {
            if (index >= count) return kFallback;
            InstructionRecord rec;
            int status = read_record(isa, PyList_GET_ITEM(records, index), spec_index, rec);
            if (status != kStatusOk) return status;
            ++index;
            const std::int64_t length = isa.formats[static_cast<std::size_t>(isa.specs[rec.spec].format)].length_bits / 8;
            if (length <= 0) return kFallback;  // cannot happen with the real ISA tables
            if (rec.input_offset != pos || rec.output_offset != pos) return kFallback;
            if (rec.input_length != length || rec.output_length != length) return kFallback;
            pos += length;
        }
        if (pos != end) return kFallback;
    }
    return index == count ? kStatusOk : kFallback;
}

// image.restore_image (ordinary), per record of the `for cr_start, cr_end in
// code_ranges` loop, before decode_scrambled:
//   isinstance(raw_insts, (list, tuple))              -> exact list only (tuple falls back)
//   inst_idx >= len(raw_insts)                         -> not fully covered
//   isinstance(inst_rec, dict), exact key set, non-bool ints, str spec_id in
//   INSTRUCTION_BY_ID                                  -> read_record
//   out_off == pos and in_off == pos
//   out_len in (2, 4) and in_len == out_len
//   pos + out_len <= cr_end
//   pos == cr_end after each range; inst_idx == len(raw_insts) at the end.
// The record length is NOT compared with the spec's format length here (restore_image
// leaves that to the decode that follows).
int parse_restore_records(const Isa& isa, PyObject* records, const std::vector<Range>& code_ranges,
                          PyObject* spec_index, std::vector<InstructionRecord>& out) {
    out.clear();
    if (!PyList_CheckExact(records)) return kFallback;
    const Py_ssize_t count = PyList_GET_SIZE(records);
    try {
        out.reserve(static_cast<std::size_t>(count));
    } catch (const std::bad_alloc&) {
        PyErr_NoMemory();
        return kInternal;
    }
    Py_ssize_t index = 0;
    for (const Range& range : code_ranges) {
        const std::int64_t start = range.first, end = range.second;
        std::int64_t pos = start;
        while (pos < end) {
            if (index >= count) {
                out.clear();
                return kFallback;
            }
            InstructionRecord rec;
            int status = read_record(isa, PyList_GET_ITEM(records, index), spec_index, rec);
            ++index;
            bool ok = status == kStatusOk && rec.output_offset == pos && rec.input_offset == pos &&
                      (rec.output_length == 2 || rec.output_length == 4) &&
                      rec.input_length == rec.output_length && pos + rec.output_length <= end;
            if (!ok) {
                out.clear();
                return status == kInternal ? kInternal : kFallback;
            }
            out.push_back(rec);  // capacity reserved above: cannot throw
            pos += rec.output_length;
        }
        if (pos != end) {
            out.clear();
            return kFallback;
        }
    }
    if (index != count) {
        out.clear();
        return kFallback;
    }
    return kStatusOk;
}

}  // namespace ad
