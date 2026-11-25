// CPython bindings of the native scrambler core: harness.scrambler._native.
//
// Python flattens its tables (isa.FORMATS/INSTRUCTIONS/_BUCKETS and each Mapping's
// layouts and dispatch) into plain tuples in _native_setup.py; this file converts them
// into the structs of common.hpp and exposes whole-image entry points. Every entry
// point returns None when it cannot reproduce the Python result exactly (an input that
// Python would reject, or an unusual container type); the Python caller then runs the
// reference implementation, which raises the exact exception.
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <cstring>
#include <memory>
#include <new>
#include <vector>

#include "common.hpp"
#include "corpus_native.hpp"  // corpus port: dataset-builder helpers
#include "image.hpp"
#include "isa.hpp"
#include "json_writer.hpp"
#include "records.hpp"
#include "ordinary.hpp"
#include "scrambled.hpp"
#include "randomized.hpp"  // randomized port

namespace {

using namespace ad;

// ---------------------------------------------------------------------------------
// Module state, filled once by configure_isa().

struct State {
    bool configured = false;
    Isa isa;
    PyObject* decoded_class = nullptr;              // isa.DecodedInstruction
    PyObject* spec_index = nullptr;                 // dict spec_id -> index
    std::vector<PyObject*> spec_ids;                // spec_id str per spec
    PyObject* padding_id = nullptr;                 // "padding.nop"
    std::vector<std::vector<PyObject*>> field_names;  // per format, field name strs
    // Keys of DecodedInstruction.__dict__ and of image["instructions"] records.
    PyObject* k_offset = nullptr;
    PyObject* k_spec_id = nullptr;
    PyObject* k_values = nullptr;
    PyObject* k_raw = nullptr;
    PyObject* k_length = nullptr;
    PyObject* k_input_offset = nullptr;
    PyObject* k_output_offset = nullptr;
    PyObject* k_input_length = nullptr;
    PyObject* k_output_length = nullptr;
};

State g;

// Converters from our own flattened tuples. A malformed table is a programming error
// on the Python side and raises TypeError/ValueError from the C API helpers.
bool get_i64(PyObject* obj, std::int64_t& out) {
    int overflow = 0;
    long long v = PyLong_AsLongLongAndOverflow(obj, &overflow);
    if (overflow) {
        PyErr_SetString(PyExc_OverflowError, "native table integer out of range");
        return false;
    }
    if (v == -1 && PyErr_Occurred()) return false;
    out = v;
    return true;
}

bool get_u64(PyObject* obj, std::uint64_t& out) {
    unsigned long long v = PyLong_AsUnsignedLongLong(obj);
    if (v == static_cast<unsigned long long>(-1) && PyErr_Occurred()) return false;
    out = v;
    return true;
}

bool get_int(PyObject* obj, int& out) {
    std::int64_t v;
    if (!get_i64(obj, v)) return false;
    out = static_cast<int>(v);
    return true;
}

PyObject* item(PyObject* tuple, Py_ssize_t i) {
    if (!PyTuple_Check(tuple) || i >= PyTuple_GET_SIZE(tuple)) {
        PyErr_SetString(PyExc_TypeError, "malformed native table");
        return nullptr;
    }
    return PyTuple_GET_ITEM(tuple, i);
}

bool int_list(PyObject* tuple, std::vector<int>& out) {
    if (!PyTuple_Check(tuple)) {
        PyErr_SetString(PyExc_TypeError, "malformed native table");
        return false;
    }
    out.clear();
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(tuple); ++i) {
        int v;
        if (!get_int(PyTuple_GET_ITEM(tuple, i), v)) return false;
        out.push_back(v);
    }
    return true;
}

bool i64_list(PyObject* tuple, std::vector<std::int64_t>& out) {
    if (!PyTuple_Check(tuple)) {
        PyErr_SetString(PyExc_TypeError, "malformed native table");
        return false;
    }
    out.clear();
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(tuple); ++i) {
        std::int64_t v;
        if (!get_i64(PyTuple_GET_ITEM(tuple, i), v)) return false;
        out.push_back(v);
    }
    return true;
}

bool constraints(PyObject* pairs, std::array<FieldConstraint, kMaxFields>& out) {
    if (!PyTuple_Check(pairs)) {
        PyErr_SetString(PyExc_TypeError, "malformed native table");
        return false;
    }
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(pairs); ++i) {
        PyObject* pair = PyTuple_GET_ITEM(pairs, i);
        int field;
        std::int64_t value;
        PyObject* a = item(pair, 0);
        PyObject* b = item(pair, 1);
        if (!a || !b || !get_int(a, field) || !get_i64(b, value)) return false;
        out[static_cast<std::size_t>(field)] = FieldConstraint{true, value};
    }
    return true;
}

// Exact Python int that fits int64_t; anything else means "let Python decide".
bool exact_i64(PyObject* obj, std::int64_t& out) {
    if (!PyLong_CheckExact(obj)) return false;
    int overflow = 0;
    long long v = PyLong_AsLongLongAndOverflow(obj, &overflow);
    if (overflow || (v == -1 && PyErr_Occurred())) {
        PyErr_Clear();
        return false;
    }
    out = v;
    return true;
}

bool ranges_from(PyObject* seq, std::vector<Range>& out) {
    PyObject* fast = PySequence_Fast(seq, "ranges must be a sequence");
    if (!fast) return false;
    out.clear();
    for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(fast); ++i) {
        PyObject* pair = PySequence_Fast_GET_ITEM(fast, i);
        PyObject* p = PySequence_Fast(pair, "range must be a pair");
        if (!p || PySequence_Fast_GET_SIZE(p) != 2) {
            Py_XDECREF(p);
            Py_DECREF(fast);
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "range must be a pair");
            return false;
        }
        std::int64_t s, e;
        bool ok = get_i64(PySequence_Fast_GET_ITEM(p, 0), s) && get_i64(PySequence_Fast_GET_ITEM(p, 1), e);
        Py_DECREF(p);
        if (!ok) {
            Py_DECREF(fast);
            return false;
        }
        out.emplace_back(s, e);
    }
    Py_DECREF(fast);
    return true;
}

bool require_configured() {
    if (!g.configured) {
        PyErr_SetString(PyExc_RuntimeError, "harness.scrambler._native is not configured");
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------------
// DecodedInstruction materialisation. The frozen dataclass has a plain instance
// __dict__, so we fill it directly (what its __init__ does via object.__setattr__),
// keeping the field order offset, spec_id, values, raw, length.

PyObject* values_dict(int spec, const Decoded& d) {
    PyObject* values = PyDict_New();
    if (!values || spec < 0) return values;
    const Spec& s = g.isa.specs[static_cast<std::size_t>(spec)];
    const auto& names = g.field_names[static_cast<std::size_t>(s.format)];
    for (std::size_t i = 0; i < names.size(); ++i) {
        PyObject* v = PyLong_FromLongLong(d.values[i]);
        if (!v || PyDict_SetItem(values, names[i], v) < 0) {
            Py_XDECREF(v);
            Py_DECREF(values);
            return nullptr;
        }
        Py_DECREF(v);
    }
    return values;
}

PyObject* make_decoded(const Decoded& d, bool padding) {
    PyTypeObject* cls = reinterpret_cast<PyTypeObject*>(g.decoded_class);
    PyObject* empty = PyTuple_New(0);
    if (!empty) return nullptr;
    PyObject* obj = PyBaseObject_Type.tp_new(cls, empty, nullptr);
    Py_DECREF(empty);
    if (!obj) return nullptr;
    PyObject* dict = PyObject_GenericGetDict(obj, nullptr);
    if (!dict) {
        Py_DECREF(obj);
        return nullptr;
    }
    PyObject* offset = PyLong_FromUnsignedLong(d.offset);
    PyObject* values = padding ? PyDict_New() : values_dict(d.spec, d);
    PyObject* raw = PyLong_FromUnsignedLongLong(d.raw);
    PyObject* length = PyLong_FromLong(d.length);
    PyObject* spec_id = padding ? g.padding_id : g.spec_ids[static_cast<std::size_t>(d.spec)];
    bool ok = offset && values && raw && length && spec_id &&
              PyDict_SetItem(dict, g.k_offset, offset) == 0 &&
              PyDict_SetItem(dict, g.k_spec_id, spec_id) == 0 &&
              PyDict_SetItem(dict, g.k_values, values) == 0 &&
              PyDict_SetItem(dict, g.k_raw, raw) == 0 &&
              PyDict_SetItem(dict, g.k_length, length) == 0;
    Py_XDECREF(offset);
    Py_XDECREF(values);
    Py_XDECREF(raw);
    Py_XDECREF(length);
    Py_DECREF(dict);
    if (!ok) {
        Py_DECREF(obj);
        return nullptr;
    }
    return obj;
}

// ---------------------------------------------------------------------------------
// _native.Analysis: the result of analyze(); owns the decoded instruction buffer.

struct AnalysisObject {
    PyObject_HEAD
    Analysis* analysis;
};

void analysis_dealloc(PyObject* self) {
    PyTypeObject* type = Py_TYPE(self);
    delete reinterpret_cast<AnalysisObject*>(self)->analysis;
    PyObject_Free(self);
    Py_DECREF(type);  // heap type instances own a type reference
}

Py_ssize_t analysis_len(PyObject* self) {
    return static_cast<Py_ssize_t>(reinterpret_cast<AnalysisObject*>(self)->analysis->instructions.size());
}

PyObject* analysis_used_registers(PyObject* self, PyObject*) {
    const std::uint32_t used = reinterpret_cast<AnalysisObject*>(self)->analysis->used_registers;
    PyObject* out = PyList_New(0);
    if (!out) return nullptr;
    for (int r = 0; r < 32; ++r) {
        if (!(used >> r & 1u)) continue;
        PyObject* v = PyLong_FromLong(r);
        if (!v || PyList_Append(out, v) < 0) {
            Py_XDECREF(v);
            Py_DECREF(out);
            return nullptr;
        }
        Py_DECREF(v);
    }
    PyObject* tuple = PyList_AsTuple(out);
    Py_DECREF(out);
    return tuple;
}

PyObject* analysis_instructions(PyObject* self, PyObject*) {
    const auto& insts = reinterpret_cast<AnalysisObject*>(self)->analysis->instructions;
    PyObject* out = PyTuple_New(static_cast<Py_ssize_t>(insts.size()));
    if (!out) return nullptr;
    for (std::size_t i = 0; i < insts.size(); ++i) {
        PyObject* obj = make_decoded(insts[i], false);
        if (!obj) {
            Py_DECREF(out);
            return nullptr;
        }
        PyTuple_SET_ITEM(out, static_cast<Py_ssize_t>(i), obj);
    }
    return out;
}

// --- corpus port (corpus_native.cpp) ---
PyObject* analysis_spans(PyObject* self, PyObject*) {
    return ad_analysis_spans(*reinterpret_cast<AnalysisObject*>(self)->analysis);
}
// --- end corpus port ---

PyMethodDef analysis_methods[] = {
    {"used_registers", analysis_used_registers, METH_NOARGS,
     "Sorted architectural registers used, including x0 (ImageAnalysis.used_registers)."},
    {"instructions", analysis_instructions, METH_NOARGS,
     "Tuple of isa.DecodedInstruction, built on each call."},
    // --- corpus port (corpus_native.cpp) ---
    {"spans", analysis_spans, METH_NOARGS,
     "(offsets, lengths): bytes of native int64 per instruction, analysis order."},
    // --- end corpus port ---
    {nullptr, nullptr, 0, nullptr},
};

PyType_Slot analysis_slots[] = {
    {Py_tp_dealloc, reinterpret_cast<void*>(analysis_dealloc)},
    {Py_tp_methods, analysis_methods},
    {Py_sq_length, reinterpret_cast<void*>(analysis_len)},
    {Py_tp_doc, const_cast<char*>("Decoded instructions of one image (native buffer).")},
    {0, nullptr},
};

PyType_Spec analysis_spec = {"harness.scrambler._native.Analysis", sizeof(AnalysisObject), 0,
                             Py_TPFLAGS_DEFAULT, analysis_slots};

// Heap types created in PyInit__native.
PyTypeObject* AnalysisType = nullptr;

// ---------------------------------------------------------------------------------
// _native.Codec: one Mapping's scrambled geometry.

struct CodecObject {
    PyObject_HEAD
    Codec* codec;
};

void codec_dealloc(PyObject* self) {
    PyTypeObject* type = Py_TYPE(self);
    delete reinterpret_cast<CodecObject*>(self)->codec;
    PyObject_Free(self);
    Py_DECREF(type);
}

PyType_Slot codec_slots[] = {
    {Py_tp_dealloc, reinterpret_cast<void*>(codec_dealloc)},
    {Py_tp_doc, const_cast<char*>("Scrambled geometry of one Mapping.")},
    {0, nullptr},
};

PyType_Spec codec_spec = {"harness.scrambler._native.Codec", sizeof(CodecObject), 0, Py_TPFLAGS_DEFAULT,
                          codec_slots};

PyTypeObject* CodecType = nullptr;

Analysis* analysis_of(PyObject* obj) {
    if (!PyObject_TypeCheck(obj, AnalysisType)) {
        PyErr_SetString(PyExc_TypeError, "expected a _native.Analysis");
        return nullptr;
    }
    return reinterpret_cast<AnalysisObject*>(obj)->analysis;
}

Codec* codec_of(PyObject* obj) {
    if (!PyObject_TypeCheck(obj, CodecType)) {
        PyErr_SetString(PyExc_TypeError, "expected a _native.Codec");
        return nullptr;
    }
    return reinterpret_cast<CodecObject*>(obj)->codec;
}

// ---------------------------------------------------------------------------------
// configure_isa(formats, specs, common_masks, buckets, decoded_class, spec_index,
//               padding_id)
//
// formats: ((name, length_bits, ((fname, kind, positions, signed, implicit_low,
//            register_domain), ...)), ...)        kind: 0 selector 1 register
//                                                       2 immediate 3 reserved
// specs:   ((spec_id, format_index, fixed ((field, value), ...), fixed_constraints,
//            nonzero (field, ...), excluded ((field, (value, ...)), ...),
//            implicit_registers, pcrel), ...)
// common_masks: (mask16, mask32)
// buckets: ((length_bits, key, ((mask, value, spec_index), ...)), ...)

PyObject* configure_isa(PyObject*, PyObject* args) {
    PyObject *formats, *specs, *masks, *buckets, *decoded_class, *spec_index, *padding_id;
    if (!PyArg_ParseTuple(args, "O!O!O!O!OO!U:configure_isa", &PyTuple_Type, &formats, &PyTuple_Type,
                          &specs, &PyTuple_Type, &masks, &PyTuple_Type, &buckets, &decoded_class,
                          &PyDict_Type, &spec_index, &padding_id)) {
        return nullptr;
    }
    if (!PyType_Check(decoded_class)) {
        PyErr_SetString(PyExc_TypeError, "decoded_class must be a type");
        return nullptr;
    }
    Isa isa;
    std::vector<std::vector<PyObject*>> field_names;
    for (Py_ssize_t f = 0; f < PyTuple_GET_SIZE(formats); ++f) {
        PyObject* rec = PyTuple_GET_ITEM(formats, f);
        SourceFormat fmt;
        PyObject *name = item(rec, 0), *bits = item(rec, 1), *fields = item(rec, 2);
        if (!name || !bits || !fields || !get_int(bits, fmt.length_bits)) return nullptr;
        fmt.name = PyUnicode_AsUTF8(name);
        std::vector<PyObject*> names;
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(fields); ++i) {
            PyObject* fr = PyTuple_GET_ITEM(fields, i);
            SourceField field;
            int kind;
            PyObject* fname = item(fr, 0);
            if (!fname || !get_int(item(fr, 1), kind) || !int_list(item(fr, 2), field.positions) ||
                !get_int(item(fr, 4), field.implicit_low) || !int_list(item(fr, 5), field.register_domain)) {
                return nullptr;
            }
            field.name = PyUnicode_AsUTF8(fname);
            field.kind = static_cast<FieldKind>(kind);
            field.is_signed = PyObject_IsTrue(item(fr, 3)) == 1;
            field.is_imm = field.name == "imm";
            fmt.fields.push_back(field);
            names.push_back(fname);
        }
        if (fmt.fields.size() > static_cast<std::size_t>(kMaxFields)) {
            PyErr_SetString(PyExc_ValueError, "source format has more fields than kMaxFields");
            return nullptr;
        }
        isa.formats.push_back(fmt);
        field_names.push_back(names);
    }
    std::vector<PyObject*> spec_ids;
    for (Py_ssize_t s = 0; s < PyTuple_GET_SIZE(specs); ++s) {
        PyObject* rec = PyTuple_GET_ITEM(specs, s);
        Spec spec;
        PyObject* sid = item(rec, 0);
        if (!sid || !get_int(item(rec, 1), spec.format) || !constraints(item(rec, 2), spec.fixed) ||
            !constraints(item(rec, 3), spec.fixed_constraints) || !int_list(item(rec, 4), spec.nonzero) ||
            !int_list(item(rec, 6), spec.implicit_registers)) {
            return nullptr;
        }
        spec.spec_id = PyUnicode_AsUTF8(sid);
        PyObject* excluded = item(rec, 5);
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(excluded); ++i) {
            PyObject* pair = PyTuple_GET_ITEM(excluded, i);
            int field;
            std::vector<std::int64_t> values;
            if (!get_int(item(pair, 0), field) || !i64_list(item(pair, 1), values)) return nullptr;
            spec.excluded.emplace_back(field, values);
        }
        spec.pcrel = PyObject_IsTrue(item(rec, 7)) == 1;
        isa.specs.push_back(spec);
        spec_ids.push_back(sid);
    }
    std::uint64_t m16, m32;
    if (!get_u64(item(masks, 0), m16) || !get_u64(item(masks, 1), m32)) return nullptr;
    isa.common_mask16 = static_cast<std::uint32_t>(m16);
    isa.common_mask32 = static_cast<std::uint32_t>(m32);
    for (Py_ssize_t b = 0; b < PyTuple_GET_SIZE(buckets); ++b) {
        PyObject* rec = PyTuple_GET_ITEM(buckets, b);
        std::uint64_t bits, key;
        if (!get_u64(item(rec, 0), bits) || !get_u64(item(rec, 1), key)) return nullptr;
        PyObject* entries = item(rec, 2);
        if (!entries) return nullptr;
        auto& bucket = isa.buckets[(bits << 32) | key];
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(entries); ++i) {
            PyObject* e = PyTuple_GET_ITEM(entries, i);
            std::uint64_t mask, value;
            int spec;
            if (!get_u64(item(e, 0), mask) || !get_u64(item(e, 1), value) || !get_int(item(e, 2), spec)) {
                return nullptr;
            }
            bucket.push_back(SourceMatcher{static_cast<std::uint32_t>(mask), static_cast<std::uint32_t>(value), spec});
        }
    }
    // Keep strong references to every Python object we hand out later.
    for (PyObject* o : spec_ids) Py_INCREF(o);
    for (auto& names : field_names) {
        for (PyObject* o : names) Py_INCREF(o);
    }
    Py_INCREF(decoded_class);
    Py_INCREF(spec_index);
    Py_INCREF(padding_id);
    g.isa = std::move(isa);
    g.spec_ids = std::move(spec_ids);
    g.field_names = std::move(field_names);
    g.decoded_class = decoded_class;
    g.spec_index = spec_index;
    g.padding_id = padding_id;
    g.configured = true;
    Py_RETURN_NONE;
}

// make_codec(randomize, big_endian, length_codes, layouts, specs, padding_layout, groups)
//
// length_codes: (bits for code 0, 1, 2, 3)
// layouts: ((name, length_bits, fixed_mask, fixed_value), ...)
// specs:   per isa spec: (layout_index, enabled, placements) where placements has one
//          entry per source field: None or (width, positions, mask, codebook)
// groups:  ((bits, ((mask, ((value, spec_index), ...)), ...)), ...)  spec_index of
//          padding.nop is len(isa specs)
PyObject* make_codec(PyObject*, PyObject* args) {
    if (!require_configured()) return nullptr;
    int randomize, big_endian, padding_layout;
    PyObject *length_codes, *layouts, *specs, *groups;
    if (!PyArg_ParseTuple(args, "ppO!O!O!iO!:make_codec", &randomize, &big_endian, &PyTuple_Type,
                          &length_codes, &PyTuple_Type, &layouts, &PyTuple_Type, &specs, &padding_layout,
                          &PyTuple_Type, &groups)) {
        return nullptr;
    }
    auto codec = std::make_unique<Codec>();
    codec->randomize = randomize != 0;
    codec->big_endian = big_endian != 0;
    codec->padding_layout = padding_layout;
    codec->padding_spec = randomize ? static_cast<int>(g.isa.specs.size()) : -1;
    for (int i = 0; i < 4; ++i) {
        if (!get_int(item(length_codes, i), codec->length_bits_by_code[static_cast<std::size_t>(i)])) return nullptr;
    }
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(layouts); ++i) {
        PyObject* rec = PyTuple_GET_ITEM(layouts, i);
        Layout layout;
        PyObject* name = item(rec, 0);
        if (!name || !get_int(item(rec, 1), layout.length_bits) || !get_u64(item(rec, 2), layout.fixed_mask) ||
            !get_u64(item(rec, 3), layout.fixed_value)) {
            return nullptr;
        }
        layout.name = PyUnicode_AsUTF8(name);
        codec->layouts.push_back(layout);
    }
    if (static_cast<std::size_t>(PyTuple_GET_SIZE(specs)) != g.isa.specs.size()) {
        PyErr_SetString(PyExc_ValueError, "codec spec table does not match the ISA");
        return nullptr;
    }
    for (Py_ssize_t s = 0; s < PyTuple_GET_SIZE(specs); ++s) {
        PyObject* rec = PyTuple_GET_ITEM(specs, s);
        SpecCodec sc;
        if (!get_int(item(rec, 0), sc.layout)) return nullptr;
        sc.enabled = PyObject_IsTrue(item(rec, 1)) == 1;
        PyObject* placements = item(rec, 2);
        if (!placements) return nullptr;
        for (Py_ssize_t f = 0; f < PyTuple_GET_SIZE(placements) && f < kMaxFields; ++f) {
            PyObject* p = PyTuple_GET_ITEM(placements, f);
            if (p == Py_None) continue;
            Placement& fp = sc.placements[static_cast<std::size_t>(f)];
            fp.present = true;
            if (!get_int(item(p, 0), fp.width) || !int_list(item(p, 1), fp.positions) ||
                !get_u64(item(p, 2), fp.mask) || !i64_list(item(p, 3), fp.codebook)) {
                return nullptr;
            }
        }
        codec->specs.push_back(sc);
    }
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(groups); ++i) {
        PyObject* rec = PyTuple_GET_ITEM(groups, i);
        int bits;
        if (!get_int(item(rec, 0), bits)) return nullptr;
        std::vector<MaskGroup> list;
        PyObject* masks = item(rec, 1);
        for (Py_ssize_t m = 0; m < PyTuple_GET_SIZE(masks); ++m) {
            PyObject* mg = PyTuple_GET_ITEM(masks, m);
            MaskGroup group;
            if (!get_u64(item(mg, 0), group.mask)) return nullptr;
            PyObject* values = item(mg, 1);
            for (Py_ssize_t v = 0; v < PyTuple_GET_SIZE(values); ++v) {
                PyObject* pair = PyTuple_GET_ITEM(values, v);
                std::uint64_t value;
                int spec;
                if (!get_u64(item(pair, 0), value) || !get_int(item(pair, 1), spec)) return nullptr;
                group.values[value] = spec;  // later duplicates overwrite, like dict assignment
            }
            list.push_back(std::move(group));
        }
        codec->groups.emplace_back(bits, std::move(list));
    }
    CodecObject* obj = PyObject_New(CodecObject, CodecType);
    if (!obj) return nullptr;
    obj->codec = codec.release();
    return reinterpret_cast<PyObject*>(obj);
}

// ---------------------------------------------------------------------------------
// Buffer helper: a read-only contiguous view of bytes-like `obj`.

struct View {
    Py_buffer buf{};
    bool ok = false;
    explicit View(PyObject* obj) { ok = PyObject_GetBuffer(obj, &buf, PyBUF_SIMPLE) == 0; }
    ~View() {
        if (ok) PyBuffer_Release(&buf);
    }
    const std::uint8_t* data() const { return static_cast<const std::uint8_t*>(buf.buf); }
    std::size_t size() const { return static_cast<std::size_t>(buf.len); }
};

// decode_source(data, offset, end) -> DecodedInstruction, or the int DecodeError code.
PyObject* py_decode_source(PyObject*, PyObject* args) {
    if (!require_configured()) return nullptr;
    PyObject* data;
    Py_ssize_t offset, end;
    if (!PyArg_ParseTuple(args, "Onn:decode_source", &data, &offset, &end)) return nullptr;
    View view(data);
    if (!view.ok) return nullptr;
    if (offset < 0 || end < 0) return PyLong_FromLong(static_cast<long>(DecodeError::Window));
    Decoded d;
    DecodeError err = decode_source(g.isa, view.data(), view.size(), static_cast<std::size_t>(offset),
                                    static_cast<std::size_t>(end), d);
    if (err != DecodeError::None) return PyLong_FromLong(static_cast<long>(err));
    return make_decoded(d, false);
}

// analyze(data, code_ranges) -> Analysis, or None when Python would raise.
PyObject* py_analyze(PyObject*, PyObject* args) {
    if (!require_configured()) return nullptr;
    PyObject *data, *ranges_obj;
    if (!PyArg_ParseTuple(args, "OO:analyze", &data, &ranges_obj)) return nullptr;
    std::vector<Range> ranges;
    if (!ranges_from(ranges_obj, ranges)) return nullptr;
    View view(data);
    if (!view.ok) return nullptr;
    auto analysis = std::make_unique<Analysis>();
    bool ok;
    Py_BEGIN_ALLOW_THREADS
    ok = analyze_image(g.isa, view.data(), view.size(), ranges, *analysis);
    Py_END_ALLOW_THREADS
    if (!ok) Py_RETURN_NONE;
    AnalysisObject* obj = PyObject_New(AnalysisObject, AnalysisType);
    if (!obj) return nullptr;
    obj->analysis = analysis.release();
    return reinterpret_cast<PyObject*>(obj);
}

PyObject* new_record(std::int64_t in_off, std::int64_t out_off, int in_len, int out_len, PyObject* spec_id) {
    PyObject* rec = PyDict_New();
    if (!rec) return nullptr;
    PyObject* a = PyLong_FromLongLong(in_off);
    PyObject* b = PyLong_FromLongLong(out_off);
    PyObject* c = PyLong_FromLong(in_len);
    PyObject* d = PyLong_FromLong(out_len);
    bool ok = a && b && c && d && PyDict_SetItem(rec, g.k_input_offset, a) == 0 &&
              PyDict_SetItem(rec, g.k_output_offset, b) == 0 && PyDict_SetItem(rec, g.k_input_length, c) == 0 &&
              PyDict_SetItem(rec, g.k_output_length, d) == 0 && PyDict_SetItem(rec, g.k_spec_id, spec_id) == 0;
    Py_XDECREF(a);
    Py_XDECREF(b);
    Py_XDECREF(c);
    Py_XDECREF(d);
    if (!ok) {
        Py_DECREF(rec);
        return nullptr;
    }
    return rec;
}

// transform_ordinary(codec, analysis, data) -> (bytes, instruction records) or None.
PyObject* py_transform_ordinary(PyObject*, PyObject* args) {
    if (!require_configured()) return nullptr;
    PyObject *codec_obj, *analysis_obj, *data;
    if (!PyArg_ParseTuple(args, "OOO:transform_ordinary", &codec_obj, &analysis_obj, &data)) return nullptr;
    Codec* codec = codec_of(codec_obj);
    Analysis* analysis = analysis_of(analysis_obj);
    if (!codec || !analysis) return nullptr;
    View view(data);
    if (!view.ok) return nullptr;
    std::vector<std::uint8_t> out(view.data(), view.data() + view.size());
    bool ok;
    Py_BEGIN_ALLOW_THREADS
    ok = transform_ordinary(g.isa, *codec, *analysis, out);
    Py_END_ALLOW_THREADS
    if (!ok) Py_RETURN_NONE;
    const auto& insts = analysis->instructions;
    PyObject* records = PyList_New(static_cast<Py_ssize_t>(insts.size()));
    if (!records) return nullptr;
    for (std::size_t i = 0; i < insts.size(); ++i) {
        const Decoded& d = insts[i];
        PyObject* rec = new_record(d.offset, d.offset, d.length, d.length, g.spec_ids[static_cast<std::size_t>(d.spec)]);
        if (!rec) {
            Py_DECREF(records);
            return nullptr;
        }
        PyList_SET_ITEM(records, static_cast<Py_ssize_t>(i), rec);
    }
    PyObject* bytes = PyBytes_FromStringAndSize(reinterpret_cast<const char*>(out.data()),
                                                static_cast<Py_ssize_t>(out.size()));
    if (!bytes) {
        Py_DECREF(records);
        return nullptr;
    }
    return Py_BuildValue("(NN)", bytes, records);
}

// encode_instructions(codec, analysis, overrides) -> tuple of bytes, one per analysed
// instruction, or None. `overrides` maps source offset -> replacement "imm" value
// (image._transform_randomized: the repaired relocation immediates).
PyObject* py_encode_instructions(PyObject*, PyObject* args) {
    if (!require_configured()) return nullptr;
    PyObject *codec_obj, *analysis_obj, *overrides;
    if (!PyArg_ParseTuple(args, "OOO!:encode_instructions", &codec_obj, &analysis_obj, &PyDict_Type, &overrides)) {
        return nullptr;
    }
    Codec* codec = codec_of(codec_obj);
    Analysis* analysis = analysis_of(analysis_obj);
    if (!codec || !analysis) return nullptr;
    std::unordered_map<std::uint32_t, std::int64_t> imm;
    PyObject *key, *value;
    Py_ssize_t pos = 0;
    while (PyDict_Next(overrides, &pos, &key, &value)) {
        std::int64_t k, v;
        if (!exact_i64(key, k) || !exact_i64(value, v) || k < 0 || k > 0xffffffffLL) Py_RETURN_NONE;
        imm[static_cast<std::uint32_t>(k)] = v;
    }
    std::vector<std::vector<std::uint8_t>> encoded;
    bool ok;
    Py_BEGIN_ALLOW_THREADS
    ok = encode_instructions(g.isa, *codec, *analysis, imm, encoded);
    Py_END_ALLOW_THREADS
    if (!ok) Py_RETURN_NONE;
    PyObject* out = PyTuple_New(static_cast<Py_ssize_t>(encoded.size()));
    if (!out) return nullptr;
    for (std::size_t i = 0; i < encoded.size(); ++i) {
        PyObject* b = PyBytes_FromStringAndSize(reinterpret_cast<const char*>(encoded[i].data()),
                                                static_cast<Py_ssize_t>(encoded[i].size()));
        if (!b) {
            Py_DECREF(out);
            return nullptr;
        }
        PyTuple_SET_ITEM(out, static_cast<Py_ssize_t>(i), b);
    }
    return out;
}

// decode_scrambled(codec, data, offset, end) -> DecodedInstruction or None.
PyObject* py_decode_scrambled(PyObject*, PyObject* args) {
    if (!require_configured()) return nullptr;
    PyObject *codec_obj, *data;
    Py_ssize_t offset, end;
    if (!PyArg_ParseTuple(args, "OOnn:decode_scrambled", &codec_obj, &data, &offset, &end)) return nullptr;
    Codec* codec = codec_of(codec_obj);
    if (!codec) return nullptr;
    View view(data);
    if (!view.ok) return nullptr;
    if (offset < 0 || end < 0) Py_RETURN_NONE;
    Decoded d;
    if (!decode_scrambled(g.isa, *codec, view.data(), view.size(), static_cast<std::size_t>(offset),
                          static_cast<std::size_t>(end), d)) {
        Py_RETURN_NONE;
    }
    return make_decoded(d, d.spec == codec->padding_spec);
}

// restore_ordinary(codec, data, code_ranges, records) -> bytes or None
// (image.restore_image's instruction loop for ordinary geometry).
PyObject* py_restore_ordinary(PyObject*, PyObject* args) {
    if (!require_configured()) return nullptr;
    PyObject *codec_obj, *data, *ranges_obj, *records;
    if (!PyArg_ParseTuple(args, "OOOO:restore_ordinary", &codec_obj, &data, &ranges_obj, &records)) return nullptr;
    Codec* codec = codec_of(codec_obj);
    if (!codec) return nullptr;
    std::vector<Range> ranges;
    if (!ranges_from(ranges_obj, ranges)) return nullptr;
    std::vector<InstructionRecord> parsed;
    int status = parse_restore_records(g.isa, records, ranges, g.spec_index, parsed);
    if (status < 0) return nullptr;
    if (status == 0) Py_RETURN_NONE;
    View view(data);
    if (!view.ok) return nullptr;
    std::vector<std::uint8_t> out(view.data(), view.data() + view.size());
    bool ok;
    Py_BEGIN_ALLOW_THREADS
    ok = restore_ordinary(g.isa, *codec, view.data(), view.size(), parsed, out);
    Py_END_ALLOW_THREADS
    if (!ok) Py_RETURN_NONE;
    return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(out.data()), static_cast<Py_ssize_t>(out.size()));
}

// restore_randomized(codec, data, records, imm_patches, input_size) -> bytearray or None.
// records: ((input_offset, output_offset, output_length, spec_index, input_length), ...)
// imm_patches: dict source offset -> original imm. Mirrors the per-record loop of
// image._restore_randomized (data segments and data patches stay in Python).
PyObject* py_restore_randomized(PyObject*, PyObject* args) {
    if (!require_configured()) return nullptr;
    PyObject *codec_obj, *data, *records, *patches, *restored;
    if (!PyArg_ParseTuple(args, "OOO!O!O!:restore_randomized", &codec_obj, &data, &PyTuple_Type, &records,
                          &PyDict_Type, &patches, &PyByteArray_Type, &restored)) {
        return nullptr;
    }
    Codec* codec = codec_of(codec_obj);
    if (!codec) return nullptr;
    std::vector<RestoreRecord> parsed;
    parsed.reserve(static_cast<std::size_t>(PyTuple_GET_SIZE(records)));
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(records); ++i) {
        PyObject* rec = PyTuple_GET_ITEM(records, i);
        RestoreRecord r;
        std::int64_t spec;
        if (!PyTuple_Check(rec) || PyTuple_GET_SIZE(rec) != 5 || !exact_i64(PyTuple_GET_ITEM(rec, 0), r.input_offset) ||
            !exact_i64(PyTuple_GET_ITEM(rec, 1), r.output_offset) ||
            !exact_i64(PyTuple_GET_ITEM(rec, 2), r.output_length) || !exact_i64(PyTuple_GET_ITEM(rec, 3), spec) ||
            !exact_i64(PyTuple_GET_ITEM(rec, 4), r.input_length)) {
            Py_RETURN_NONE;
        }
        r.spec = static_cast<int>(spec);
        PyObject* key = PyTuple_GET_ITEM(rec, 0);
        PyObject* patch = PyDict_GetItemWithError(patches, key);
        if (!patch && PyErr_Occurred()) return nullptr;
        if (patch) {
            if (!exact_i64(patch, r.patch_imm)) Py_RETURN_NONE;
            r.has_patch = true;
        }
        parsed.push_back(r);
    }
    View view(data);
    if (!view.ok) return nullptr;
    std::uint8_t* target = reinterpret_cast<std::uint8_t*>(PyByteArray_AS_STRING(restored));
    const std::size_t target_size = static_cast<std::size_t>(PyByteArray_GET_SIZE(restored));
    bool ok = restore_randomized(g.isa, *codec, view.data(), view.size(), parsed, target, target_size);
    if (!ok) Py_RETURN_NONE;
    Py_RETURN_TRUE;
}

// check_ordinary_records(records, input_ranges) -> bool (True = Python loop passes).
PyObject* py_check_ordinary_records(PyObject*, PyObject* args) {
    if (!require_configured()) return nullptr;
    PyObject *records, *ranges_obj;
    if (!PyArg_ParseTuple(args, "OO:check_ordinary_records", &records, &ranges_obj)) return nullptr;
    std::vector<Range> ranges;
    if (!ranges_from(ranges_obj, ranges)) return nullptr;
    int status = check_ordinary_records(g.isa, records, ranges, g.spec_index);
    if (status < 0) return nullptr;
    return PyBool_FromLong(status);
}

// Whether `obj` holds only exact dict (str keys), list, str, int, bool, float, None:
// then json.loads(json.dumps(obj)) rebuilds an equal object with identical types.
// Tuples (which json writes as lists) and anything else return 0.
int pure_json(PyObject* obj, int depth) {
    if (depth > 512) return 0;
    if (obj == Py_None || PyBool_Check(obj) || PyLong_CheckExact(obj) || PyFloat_CheckExact(obj) ||
        PyUnicode_CheckExact(obj)) {
        return 1;
    }
    if (PyList_CheckExact(obj)) {
        for (Py_ssize_t i = 0; i < PyList_GET_SIZE(obj); ++i) {
            if (!pure_json(PyList_GET_ITEM(obj, i), depth + 1)) return 0;
        }
        return 1;
    }
    if (PyDict_CheckExact(obj)) {
        PyObject *key, *value;
        Py_ssize_t pos = 0;
        while (PyDict_Next(obj, &pos, &key, &value)) {
            if (!PyUnicode_CheckExact(key) || !pure_json(value, depth + 1)) return 0;
        }
        return 1;
    }
    return 0;
}

PyObject* py_is_pure_json(PyObject*, PyObject* obj) { return PyBool_FromLong(pure_json(obj, 0)); }

PyObject* py_dumps_indent2(PyObject*, PyObject* obj) { return ad_json_dumps_indent2(obj); }

// ---------------------------------------------------------------------------------
// Ordinary mapping generation (ordinary.cpp). Tables come from
// _native_setup.configure_ordinary; every entry point returns None whenever it cannot
// reproduce the reference exactly (the reference then runs and raises).

struct OrdinaryState {
    bool configured = false;
    OrdinaryTables tables;
    std::vector<PyObject*> format_ids;          // FORMATS keys
    std::vector<PyObject*> value_names, bit_names;
    PyObject* quadrant_fn = nullptr;            // mapping.QUADRANT_FUNCTION
    PyObject* layout_class = nullptr;           // layout.FormatLayout
    PyObject* placement_class = nullptr;        // layout.FieldPlacement
    PyObject *k_value = nullptr, *k_bits = nullptr, *k_k = nullptr, *k_order = nullptr, *k_mask = nullptr;
    PyObject *k_name = nullptr, *k_length_bits = nullptr, *k_fields = nullptr, *k_fixed_mask = nullptr,
             *k_fixed_value = nullptr, *k_width = nullptr, *k_positions = nullptr, *k_codebook = nullptr;
};

OrdinaryState go;

bool str_tuple(PyObject* tuple, std::vector<PyObject*>& out) {
    if (!PyTuple_Check(tuple)) {
        PyErr_SetString(PyExc_TypeError, "malformed native table");
        return false;
    }
    out.clear();
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(tuple); ++i) {
        PyObject* s = PyTuple_GET_ITEM(tuple, i);
        if (!PyUnicode_Check(s)) {
            PyErr_SetString(PyExc_TypeError, "malformed native table");
            return false;
        }
        out.push_back(s);
    }
    return true;
}

bool pair_list(PyObject* tuple, std::vector<std::pair<int, std::int64_t>>& out) {
    if (!PyTuple_Check(tuple)) {
        PyErr_SetString(PyExc_TypeError, "malformed native table");
        return false;
    }
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(tuple); ++i) {
        PyObject* p = PyTuple_GET_ITEM(tuple, i);
        int a;
        std::int64_t b;
        PyObject *x = item(p, 0), *y = item(p, 1);
        if (!x || !y || !get_int(x, a) || !get_i64(y, b)) return false;
        out.emplace_back(a, b);
    }
    return true;
}

// configure_ordinary(format_ids, units, value_functions, bit_functions, quadrant_function,
//                    global_blocks, length_prefix, length_field, pinned, distinct, r_format,
//                    per_format_ok, specs, layout_class, placement_class)
//
// units: None (disabled) or ((mode, function_label, params_label, width), ...)
//        mode 0 quadrant, 1 bits, 2 value; mapping._unit_uses() order.
// value_functions / bit_functions: functions.VALUE_FUNCTIONS / BIT_FUNCTIONS
// global_blocks: None (disabled) or ((length, ((lo, hi), ...)), ...) sorted by length
// length_field: per format, index of LENGTH_FIELD (-1 if absent)
// pinned: per format, field indices in pinned_fields()
// distinct: per format, None or field indices of _DISTINCT_FROM_R
// specs: None (disabled) or per isa spec ((fixed (field, encoded)...), (forbidden ...),
//        (superset spec indices ...))
PyObject* configure_ordinary(PyObject*, PyObject* args) {
    if (!require_configured()) return nullptr;
    PyObject *format_ids, *units, *vfns, *bfns, *quadrant_fn, *blocks, *length_field, *pinned, *distinct, *specs,
        *layout_class, *placement_class;
    int length_prefix, r_format, per_format_ok;
    if (!PyArg_ParseTuple(args, "O!OO!O!UOiO!O!O!ipOOO:configure_ordinary", &PyTuple_Type, &format_ids, &units,
                          &PyTuple_Type, &vfns, &PyTuple_Type, &bfns, &quadrant_fn, &blocks, &length_prefix,
                          &PyTuple_Type, &length_field, &PyTuple_Type, &pinned, &PyTuple_Type, &distinct,
                          &r_format, &per_format_ok, &specs, &layout_class, &placement_class)) {
        return nullptr;
    }
    if (!PyType_Check(layout_class) || !PyType_Check(placement_class)) {
        PyErr_SetString(PyExc_TypeError, "layout classes must be types");
        return nullptr;
    }
    const std::size_t nformats = g.isa.formats.size();
    OrdinaryTables t;
    std::vector<PyObject*> fids, vnames, bnames;
    if (!str_tuple(format_ids, fids) || !str_tuple(vfns, vnames) || !str_tuple(bfns, bnames)) return nullptr;
    if (fids.size() != nformats || PyTuple_GET_SIZE(length_field) != static_cast<Py_ssize_t>(nformats) ||
        PyTuple_GET_SIZE(pinned) != static_cast<Py_ssize_t>(nformats) ||
        PyTuple_GET_SIZE(distinct) != static_cast<Py_ssize_t>(nformats)) {
        PyErr_SetString(PyExc_ValueError, "ordinary tables do not match the configured ISA");
        return nullptr;
    }
    // Function catalogs: names the native code knows; anything else disables units.
    bool catalogs_ok = !vnames.empty() && !bnames.empty();
    for (PyObject* n : vnames) {
        const char* s = PyUnicode_AsUTF8(n);
        if (!s) return nullptr;
        if (!std::strcmp(s, "xor")) t.value_functions.push_back(ValueFn::Xor);
        else if (!std::strcmp(s, "add")) t.value_functions.push_back(ValueFn::Add);
        else if (!std::strcmp(s, "permute")) t.value_functions.push_back(ValueFn::Permute);
        else catalogs_ok = false;
    }
    for (PyObject* n : bnames) {
        const char* s = PyUnicode_AsUTF8(n);
        if (!s) return nullptr;
        if (!std::strcmp(s, "bit_permute")) t.bit_functions.push_back(BitFn::Permute);
        else if (!std::strcmp(s, "bit_reverse")) t.bit_functions.push_back(BitFn::Reverse);
        else if (!std::strcmp(s, "bit_xor")) t.bit_functions.push_back(BitFn::Xor);
        else catalogs_ok = false;
    }
    if (units != Py_None && catalogs_ok) {
        if (!PyTuple_Check(units)) {
            PyErr_SetString(PyExc_TypeError, "malformed native table");
            return nullptr;
        }
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(units); ++i) {
            PyObject* rec = PyTuple_GET_ITEM(units, i);
            OrdinaryUnitDef def;
            int mode;
            PyObject *fl = item(rec, 1), *pl = item(rec, 2);
            if (!fl || !pl || !get_int(item(rec, 0), mode) || !get_int(item(rec, 3), def.width)) return nullptr;
            const char *fs = PyUnicode_AsUTF8(fl), *ps = PyUnicode_AsUTF8(pl);
            if (!fs || !ps) return nullptr;
            def.mode = static_cast<UnitMode>(mode);
            def.function_label = fs;
            def.params_label = ps;
            t.units.push_back(def);
        }
        t.units_ok = true;
    }
    t.length_prefix = length_prefix;
    for (std::size_t f = 0; f < nformats; ++f) {
        int lf;
        if (!get_int(PyTuple_GET_ITEM(length_field, f), lf)) return nullptr;
        t.length_field.push_back(lf);
        std::vector<int> pins;
        if (!int_list(PyTuple_GET_ITEM(pinned, f), pins)) return nullptr;
        std::vector<char> flags(g.isa.formats[f].fields.size(), 0);
        for (int p : pins) {
            if (p < 0 || static_cast<std::size_t>(p) >= flags.size()) {
                PyErr_SetString(PyExc_ValueError, "pinned field index out of range");
                return nullptr;
            }
            flags[static_cast<std::size_t>(p)] = 1;
        }
        t.pinned.push_back(flags);
        PyObject* d = PyTuple_GET_ITEM(distinct, f);
        std::vector<int> names;
        if (d != Py_None && !int_list(d, names)) return nullptr;
        t.distinct_from_r.push_back(names);
        t.has_distinct.push_back(d != Py_None);
    }
    t.r_format = r_format;
    t.per_format_ok = per_format_ok != 0;
    if (blocks != Py_None) {
        if (!PyTuple_Check(blocks)) {
            PyErr_SetString(PyExc_TypeError, "malformed native table");
            return nullptr;
        }
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(blocks); ++i) {
            PyObject* rec = PyTuple_GET_ITEM(blocks, i);
            int length;
            PyObject* list = item(rec, 1);
            if (!list || !get_int(item(rec, 0), length)) return nullptr;
            std::vector<std::pair<int, int>> bl;
            for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(list); ++j) {
                PyObject* p = PyTuple_GET_ITEM(list, j);
                int lo, hi;
                if (!get_int(item(p, 0), lo) || !get_int(item(p, 1), hi)) return nullptr;
                bl.emplace_back(lo, hi);
            }
            t.global_blocks.emplace_back(length, bl);
        }
        bool lf_ok = true;
        for (int lf : t.length_field) lf_ok = lf_ok && lf >= 0;
        t.maps_ok = lf_ok;
    }
    if (specs != Py_None) {
        if (!PyTuple_Check(specs) || PyTuple_GET_SIZE(specs) != static_cast<Py_ssize_t>(g.isa.specs.size())) {
            PyErr_SetString(PyExc_ValueError, "ordinary spec table does not match the configured ISA");
            return nullptr;
        }
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(specs); ++i) {
            PyObject* rec = PyTuple_GET_ITEM(specs, i);
            OrdinarySpec os;
            PyObject *a = item(rec, 0), *b = item(rec, 1), *c = item(rec, 2);
            if (!a || !b || !c || !pair_list(a, os.fixed) || !pair_list(b, os.forbidden) || !int_list(c, os.supersets)) {
                return nullptr;
            }
            t.specs.push_back(os);
        }
        t.patterns_ok = true;
    }
    for (PyObject* o : fids) Py_INCREF(o);
    for (PyObject* o : vnames) Py_INCREF(o);
    for (PyObject* o : bnames) Py_INCREF(o);
    Py_INCREF(quadrant_fn);
    Py_INCREF(layout_class);
    Py_INCREF(placement_class);
    go.tables = std::move(t);
    go.format_ids = std::move(fids);
    go.value_names = std::move(vnames);
    go.bit_names = std::move(bnames);
    go.quadrant_fn = quadrant_fn;
    go.layout_class = layout_class;
    go.placement_class = placement_class;
    go.configured = true;
    Py_RETURN_NONE;
}

// Decimal text of an exact non-negative int (what f"{seed}" gives), or false.
bool seed_text(PyObject* seed, std::string& out) {
    if (!PyLong_CheckExact(seed)) return false;
    int overflow = 0;
    long long v = PyLong_AsLongLongAndOverflow(seed, &overflow);
    if (v == -1 && PyErr_Occurred()) {
        PyErr_Clear();
        return false;
    }
    if (overflow < 0 || (overflow == 0 && v < 0)) return false;
    PyObject* s = PyObject_Str(seed);   // may raise for huge ints, as the f-string would
    if (!s) {
        PyErr_Clear();
        return false;
    }
    Py_ssize_t n;
    const char* c = PyUnicode_AsUTF8AndSize(s, &n);
    if (!c) {
        Py_DECREF(s);
        PyErr_Clear();
        return false;
    }
    out.assign(c, static_cast<std::size_t>(n));
    Py_DECREF(s);
    return true;
}

PyObject* int_tuple(const std::vector<std::int64_t>& v) {
    PyObject* t = PyTuple_New(static_cast<Py_ssize_t>(v.size()));
    if (!t) return nullptr;
    for (std::size_t i = 0; i < v.size(); ++i) {
        PyObject* x = PyLong_FromLongLong(v[i]);
        if (!x) {
            Py_DECREF(t);
            return nullptr;
        }
        PyTuple_SET_ITEM(t, static_cast<Py_ssize_t>(i), x);
    }
    return t;
}

// ordinary_units(seed) -> ((kind, function, params, width, table, order, mask), ...) in
// mapping._unit_uses() order (the positional Unit fields minus name/fields), or None.
PyObject* py_ordinary_units(PyObject*, PyObject* seed) {
    std::string text;
    std::vector<UnitResult> results;
    if (!go.configured || !seed_text(seed, text) || !ordinary_units(go.tables, text, results)) Py_RETURN_NONE;
    PyObject* out = PyTuple_New(static_cast<Py_ssize_t>(results.size()));
    if (!out) return nullptr;
    for (std::size_t u = 0; u < results.size(); ++u) {
        const UnitResult& r = results[u];
        const OrdinaryUnitDef& def = go.tables.units[u];
        PyObject* function;
        if (r.function < 0) {
            function = go.quadrant_fn;
        } else if (r.bits) {
            function = go.bit_names[static_cast<std::size_t>(r.function)];
        } else {
            function = go.value_names[static_cast<std::size_t>(r.function)];
        }
        PyObject* params = PyDict_New();
        bool ok = params != nullptr;
        if (ok && r.function >= 0) {
            if (r.bits) {
                BitFn fn = go.tables.bit_functions[static_cast<std::size_t>(r.function)];
                if (fn == BitFn::Permute) {
                    PyObject* list = PyList_New(static_cast<Py_ssize_t>(r.order.size()));
                    ok = list != nullptr;
                    for (std::size_t i = 0; ok && i < r.order.size(); ++i) {
                        PyObject* x = PyLong_FromLongLong(r.order[i]);
                        ok = x != nullptr;
                        if (ok) PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), x);
                    }
                    ok = ok && PyDict_SetItem(params, go.k_order, list) == 0;
                    Py_XDECREF(list);
                } else if (fn == BitFn::Xor) {
                    PyObject* x = PyLong_FromUnsignedLongLong(r.mask);
                    ok = x && PyDict_SetItem(params, go.k_mask, x) == 0;
                    Py_XDECREF(x);
                }
            } else {
                ValueFn fn = go.tables.value_functions[static_cast<std::size_t>(r.function)];
                if (fn == ValueFn::Xor || fn == ValueFn::Add) {
                    PyObject* x = PyLong_FromLongLong(r.k);
                    ok = x && PyDict_SetItem(params, go.k_k, x) == 0;
                    Py_XDECREF(x);
                }
            }
        }
        PyObject* width = ok ? PyLong_FromLong(def.width) : nullptr;
        PyObject* table = width ? int_tuple(r.table) : nullptr;
        PyObject* order = table ? int_tuple(r.order) : nullptr;
        PyObject* mask = order ? PyLong_FromUnsignedLongLong(r.mask) : nullptr;
        PyObject* rec = nullptr;
        if (mask) {
            rec = PyTuple_Pack(7, r.bits ? go.k_bits : go.k_value, function, params, width, table, order, mask);
        }
        Py_XDECREF(params);
        Py_XDECREF(width);
        Py_XDECREF(table);
        Py_XDECREF(order);
        Py_XDECREF(mask);
        if (!rec) {
            Py_DECREF(out);
            return nullptr;
        }
        PyTuple_SET_ITEM(out, static_cast<Py_ssize_t>(u), rec);
    }
    return out;
}

// ordinary_bit_maps(global_move, per_format_move, scatter, seed) -> one tuple per
// format (FORMATS order), or None.
PyObject* py_ordinary_bit_maps(PyObject*, PyObject* args) {
    int gm, pfm, sc;
    PyObject* seed;
    if (!PyArg_ParseTuple(args, "pppO:ordinary_bit_maps", &gm, &pfm, &sc, &seed)) return nullptr;
    std::string text;
    if (!go.configured || !seed_text(seed, text)) Py_RETURN_NONE;
    std::vector<std::vector<int>> maps;
    // The GIL stays held: the call may fill the shared seed-independent order-pool cache.
    bool ok = ordinary_bit_maps(go.tables, g.isa, gm != 0, pfm != 0, sc != 0, text, maps);
    if (!ok) Py_RETURN_NONE;
    PyObject* out = PyTuple_New(static_cast<Py_ssize_t>(maps.size()));
    if (!out) return nullptr;
    for (std::size_t f = 0; f < maps.size(); ++f) {
        std::vector<std::int64_t> v(maps[f].begin(), maps[f].end());
        PyObject* t = int_tuple(v);
        if (!t) {
            Py_DECREF(out);
            return nullptr;
        }
        PyTuple_SET_ITEM(out, static_cast<Py_ssize_t>(f), t);
    }
    return out;
}

// Attribute `key` of an exact-type dataclass instance, read from its __dict__
// (borrowed into `out` while `dict` is held), or false.
bool exact_int_list(PyObject* obj, std::vector<std::int64_t>& out) {
    if (!PyTuple_CheckExact(obj)) return false;
    out.clear();
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(obj); ++i) {
        std::int64_t v;
        if (!exact_i64(PyTuple_GET_ITEM(obj, i), v)) return false;
        out.push_back(v);
    }
    return true;
}

// Every key of `dict` is an exact str, so lookups by our exact-str keys run no Python code.
bool exact_str_keys(PyObject* dict) {
    Py_ssize_t pos = 0;
    PyObject *key, *value;
    while (PyDict_Next(dict, &pos, &key, &value)) {
        if (!PyUnicode_CheckExact(key)) return false;
    }
    return true;
}

bool read_placement(PyObject* fp, PlacementIn& out) {
    if (Py_TYPE(fp) != reinterpret_cast<PyTypeObject*>(go.placement_class)) return false;
    PyObject* dict = PyObject_GenericGetDict(fp, nullptr);
    if (!dict) {
        PyErr_Clear();
        return false;
    }
    bool ok = PyDict_CheckExact(dict);
    PyObject *w = nullptr, *p = nullptr, *m = nullptr, *c = nullptr;
    if (ok) {
        w = PyDict_GetItemWithError(dict, go.k_width);
        p = w ? PyDict_GetItemWithError(dict, go.k_positions) : nullptr;
        m = p ? PyDict_GetItemWithError(dict, go.k_mask) : nullptr;
        c = m ? PyDict_GetItemWithError(dict, go.k_codebook) : nullptr;
        ok = c && exact_i64(w, out.width) && exact_int_list(p, out.positions) && exact_i64(m, out.mask) &&
             exact_int_list(c, out.codebook);
    }
    if (PyErr_Occurred()) PyErr_Clear();
    Py_DECREF(dict);
    return ok;
}

bool read_layout(PyObject* layout, std::size_t f, LayoutIn& out) {
    if (Py_TYPE(layout) != reinterpret_cast<PyTypeObject*>(go.layout_class)) return false;
    PyObject* dict = PyObject_GenericGetDict(layout, nullptr);
    if (!dict) {
        PyErr_Clear();
        return false;
    }
    bool ok = PyDict_CheckExact(dict);
    if (ok) {
        PyObject* name = PyDict_GetItemWithError(dict, go.k_name);
        PyObject* bits = name ? PyDict_GetItemWithError(dict, go.k_length_bits) : nullptr;
        PyObject* fields = bits ? PyDict_GetItemWithError(dict, go.k_fields) : nullptr;
        PyObject* fm = fields ? PyDict_GetItemWithError(dict, go.k_fixed_mask) : nullptr;
        PyObject* fv = fm ? PyDict_GetItemWithError(dict, go.k_fixed_value) : nullptr;
        ok = fv && PyUnicode_CheckExact(name) && PyUnicode_Compare(name, go.format_ids[f]) == 0 &&
             exact_i64(bits, out.length_bits) && exact_i64(fm, out.fixed_mask) && exact_i64(fv, out.fixed_value) &&
             PyDict_CheckExact(fields) && exact_str_keys(fields);
        const auto& names = g.field_names[f];
        ok = ok && PyDict_GET_SIZE(fields) == static_cast<Py_ssize_t>(names.size());
        out.fields.assign(names.size(), PlacementIn{});
        for (std::size_t i = 0; ok && i < names.size(); ++i) {
            PyObject* fp = PyDict_GetItemWithError(fields, names[i]);
            ok = fp && read_placement(fp, out.fields[i]);
        }
    }
    if (PyErr_Occurred()) PyErr_Clear();
    Py_DECREF(dict);
    return ok;
}

// compile_ordinary_patterns(formats) -> layout.compile_patterns(formats), or None.
PyObject* py_compile_ordinary_patterns(PyObject*, PyObject* formats) {
    if (!go.configured || !PyDict_CheckExact(formats) ||
        PyDict_GET_SIZE(formats) != static_cast<Py_ssize_t>(go.format_ids.size()) || !exact_str_keys(formats)) {
        Py_RETURN_NONE;
    }
    std::vector<LayoutIn> layouts(go.format_ids.size());
    for (std::size_t f = 0; f < go.format_ids.size(); ++f) {
        PyObject* layout = PyDict_GetItemWithError(formats, go.format_ids[f]);
        if (!layout) {
            PyErr_Clear();
            Py_RETURN_NONE;
        }
        if (!read_layout(layout, f, layouts[f])) Py_RETURN_NONE;
    }
    std::vector<std::vector<Cube>> patterns;
    bool ok;
    Py_BEGIN_ALLOW_THREADS
    ok = ordinary_patterns(go.tables, g.isa, layouts, patterns);
    Py_END_ALLOW_THREADS
    if (!ok) Py_RETURN_NONE;
    PyObject* out = PyDict_New();
    if (!out) return nullptr;
    for (std::size_t s = 0; s < patterns.size(); ++s) {
        PyObject* cubes = PyTuple_New(static_cast<Py_ssize_t>(patterns[s].size()));
        bool ok2 = cubes != nullptr;
        for (std::size_t i = 0; ok2 && i < patterns[s].size(); ++i) {
            PyObject* m = PyLong_FromUnsignedLongLong(patterns[s][i].first);
            PyObject* v = PyLong_FromUnsignedLongLong(patterns[s][i].second);
            PyObject* c = (m && v) ? PyTuple_Pack(2, m, v) : nullptr;
            Py_XDECREF(m);
            Py_XDECREF(v);
            ok2 = c != nullptr;
            if (ok2) PyTuple_SET_ITEM(cubes, static_cast<Py_ssize_t>(i), c);
        }
        ok2 = ok2 && PyDict_SetItem(out, g.spec_ids[s], cubes) == 0;
        Py_XDECREF(cubes);
        if (!ok2) {
            Py_DECREF(out);
            return nullptr;
        }
    }
    return out;
}


// ---------------------------------------------------------------------------------
// Unit-driven layouts (mapping.build_mapping's placement loop + layout.build_layouts)
// and mapping._validate_units. Inputs are read only through exact-type accessors.

struct UnitsState {
    bool configured = false;
    PyObject* unit_class = nullptr;
    std::vector<PyObject*> names;                       // _unit_uses() names
    std::vector<std::vector<std::pair<int, int>>> uses; // (format, field) per unit
    PyObject *k_kind = nullptr, *k_function = nullptr, *k_params = nullptr, *k_table = nullptr;
};

UnitsState gu;

// configure_ordinary_units(unit_class, ((name, ((format_index, field_index), ...)), ...))
PyObject* configure_ordinary_units(PyObject*, PyObject* args) {
    PyObject *cls, *table;
    if (!PyArg_ParseTuple(args, "OO!:configure_ordinary_units", &cls, &PyTuple_Type, &table)) return nullptr;
    if (!PyType_Check(cls)) {
        PyErr_SetString(PyExc_TypeError, "unit_class must be a type");
        return nullptr;
    }
    std::vector<PyObject*> names;
    std::vector<std::vector<std::pair<int, int>>> uses;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(table); ++i) {
        PyObject* rec = PyTuple_GET_ITEM(table, i);
        PyObject *name = item(rec, 0), *list = item(rec, 1);
        if (!name || !list || !PyUnicode_CheckExact(name) || !PyTuple_Check(list)) {
            PyErr_SetString(PyExc_TypeError, "malformed native table");
            return nullptr;
        }
        std::vector<std::pair<int, int>> u;
        for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(list); ++j) {
            int f, k;
            PyObject* p = PyTuple_GET_ITEM(list, j);
            if (!get_int(item(p, 0), f) || !get_int(item(p, 1), k)) return nullptr;
            if (f < 0 || static_cast<std::size_t>(f) >= g.isa.formats.size() || k < 0 ||
                static_cast<std::size_t>(k) >= g.isa.formats[static_cast<std::size_t>(f)].fields.size()) {
                PyErr_SetString(PyExc_ValueError, "unit use out of range");
                return nullptr;
            }
            u.emplace_back(f, k);
        }
        names.push_back(name);
        uses.push_back(u);
    }
    for (PyObject* o : names) Py_INCREF(o);
    Py_INCREF(cls);
    gu.unit_class = cls;
    gu.names = std::move(names);
    gu.uses = std::move(uses);
    gu.configured = true;
    Py_RETURN_NONE;
}

// Borrowed attribute values of an exact-class dataclass instance (its __dict__ holds them).
bool attrs_of(PyObject* obj, PyObject* cls, std::initializer_list<PyObject*> keys, PyObject** out) {
    if (Py_TYPE(obj) != reinterpret_cast<PyTypeObject*>(cls)) return false;
    PyObject* dict = PyObject_GenericGetDict(obj, nullptr);
    if (!dict) {
        PyErr_Clear();
        return false;
    }
    bool ok = PyDict_CheckExact(dict) && exact_str_keys(dict);
    std::size_t i = 0;
    for (PyObject* key : keys) {
        if (!ok) break;
        out[i] = PyDict_GetItemWithError(dict, key);
        ok = out[i] != nullptr;
        ++i;
    }
    if (PyErr_Occurred()) PyErr_Clear();
    Py_DECREF(dict);   // the instance keeps its __dict__ (and so the values) alive
    return ok;
}

bool is_ascii(PyObject* s, const char* text) {
    return PyUnicode_CheckExact(s) && PyUnicode_CompareWithASCIIString(s, text) == 0;
}

// (format, field) of an exact ("fid", "fname") tuple via _field_spec's lookup, or false.
bool use_of(PyObject* pair, int& f, int& k) {
    if (!PyTuple_CheckExact(pair) || PyTuple_GET_SIZE(pair) != 2) return false;
    PyObject *fid = PyTuple_GET_ITEM(pair, 0), *fname = PyTuple_GET_ITEM(pair, 1);
    if (!PyUnicode_CheckExact(fid) || !PyUnicode_CheckExact(fname)) return false;
    // Identity first (the names are normally the very FORMATS / FieldSpec objects), then by value.
    std::size_t start = go.format_ids.size();
    for (std::size_t i = 0; i < go.format_ids.size(); ++i) {
        if (go.format_ids[i] == fid) {
            start = i;
            break;
        }
    }
    for (std::size_t n = 0; n < go.format_ids.size(); ++n) {
        std::size_t i = start < go.format_ids.size() ? start : n;
        if (start >= go.format_ids.size() && PyUnicode_Compare(fid, go.format_ids[i]) != 0) continue;
        const auto& names = g.field_names[i];
        for (std::size_t j = 0; j < names.size(); ++j) {
            if (names[j] == fname || PyUnicode_Compare(fname, names[j]) == 0) {
                f = static_cast<int>(i);
                k = static_cast<int>(j);
                return true;
            }
        }
        return false;
    }
    return false;
}

// Exact tuple of exact ints out of a MappingProxy of bit maps, per format; or false.
bool read_bit_maps(PyObject* bit_maps, std::vector<std::vector<std::int64_t>>& out) {
    if (!Py_IS_TYPE(bit_maps, &PyDictProxy_Type)) return false;
    out.assign(go.format_ids.size(), {});
    for (std::size_t f = 0; f < go.format_ids.size(); ++f) {
        PyObject* v = PyObject_GetItem(bit_maps, go.format_ids[f]);
        if (!v) {
            PyErr_Clear();
            return false;
        }
        bool ok = exact_int_list(v, out[f]);
        Py_DECREF(v);
        if (!ok) return false;
    }
    return true;
}

PyObject* new_instance(PyObject* cls, std::initializer_list<std::pair<PyObject*, PyObject*>> attrs) {
    PyTypeObject* type = reinterpret_cast<PyTypeObject*>(cls);
    PyObject* empty = PyTuple_New(0);
    if (!empty) return nullptr;
    PyObject* obj = PyBaseObject_Type.tp_new(type, empty, nullptr);
    Py_DECREF(empty);
    if (!obj) return nullptr;
    PyObject* dict = PyObject_GenericGetDict(obj, nullptr);
    if (!dict) {
        Py_DECREF(obj);
        return nullptr;
    }
    bool ok = true;
    for (const auto& kv : attrs) ok = ok && kv.second && PyDict_SetItem(dict, kv.first, kv.second) == 0;
    Py_DECREF(dict);
    if (!ok) {
        Py_DECREF(obj);
        return nullptr;
    }
    return obj;
}

// Expected placement of one unit use (mapping._placement), as values.
struct UnitView {
    bool value = false;             // kind == "value"
    PyObject* table = nullptr;      // value units: the table object (used as the codebook)
    PyObject* mask = nullptr;       // bit units: the mask object
    std::vector<std::int64_t> order;
    PyObject* fields = nullptr;
};

bool read_unit_for_placement(PyObject* unit, UnitView& v) {
    PyObject* a[4];
    if (!attrs_of(unit, gu.unit_class, {gu.k_kind, gu.k_table, go.k_order, go.k_mask}, a)) return false;
    if (!PyUnicode_CheckExact(a[0])) return false;
    v.value = PyUnicode_CompareWithASCIIString(a[0], "value") == 0;
    v.table = a[1];
    v.mask = a[3];
    if (!v.value && !exact_int_list(a[2], v.order)) return false;
    PyObject* f[1];
    if (!attrs_of(unit, gu.unit_class, {go.k_fields}, f)) return false;
    v.fields = f[0];
    return PyTuple_CheckExact(v.fields);
}

// ordinary_formats(units, bit_maps) -> build_layouts(placements) of build_mapping's
// placement loop, or None.
PyObject* py_ordinary_formats(PyObject*, PyObject* args) {
    PyObject *units, *bit_maps;
    if (!PyArg_ParseTuple(args, "OO:ordinary_formats", &units, &bit_maps)) return nullptr;
    if (!go.configured || !gu.configured || !PyDict_CheckExact(units)) Py_RETURN_NONE;
    std::vector<std::vector<std::int64_t>> maps;
    if (!read_bit_maps(bit_maps, maps)) Py_RETURN_NONE;
    const std::size_t nf = go.format_ids.size();
    // placements[f][k]: (unit view index) of the last unit writing it, as in the loop.
    std::vector<std::vector<int>> writer(nf);
    for (std::size_t f = 0; f < nf; ++f) writer[f].assign(g.field_names[f].size(), -1);
    std::vector<UnitView> views;
    Py_ssize_t pos = 0;
    PyObject *key, *unit;
    while (PyDict_Next(units, &pos, &key, &unit)) {
        UnitView v;
        if (!read_unit_for_placement(unit, v)) Py_RETURN_NONE;
        views.push_back(v);
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(v.fields); ++i) {
            int f, k;
            if (!use_of(PyTuple_GET_ITEM(v.fields, i), f, k)) Py_RETURN_NONE;
            const auto& positions = g.isa.formats[static_cast<std::size_t>(f)].fields[static_cast<std::size_t>(k)].positions;
            for (int p : positions) {
                if (static_cast<std::size_t>(p) >= maps[static_cast<std::size_t>(f)].size()) Py_RETURN_NONE;
            }
            if (!v.value) {
                for (std::int64_t slot : v.order) {
                    if (slot < 0 || slot >= static_cast<std::int64_t>(positions.size())) Py_RETURN_NONE;
                }
            }
            writer[static_cast<std::size_t>(f)][static_cast<std::size_t>(k)] = static_cast<int>(views.size() - 1);
        }
    }
    for (std::size_t f = 0; f < nf; ++f) {
        for (int w : writer[f]) {
            if (w < 0) Py_RETURN_NONE;   // build_layouts would raise KeyError
        }
    }
    PyObject* zero = PyLong_FromLong(0);
    PyObject* empty = PyTuple_New(0);
    PyObject* out = PyDict_New();
    bool ok = zero && empty && out;
    for (std::size_t f = 0; ok && f < nf; ++f) {
        const SourceFormat& src = g.isa.formats[f];
        PyObject* fields = PyDict_New();
        ok = fields != nullptr;
        for (std::size_t k = 0; ok && k < src.fields.size(); ++k) {
            const UnitView& v = views[static_cast<std::size_t>(writer[f][k])];
            const auto& sp = src.fields[k].positions;
            std::vector<std::int64_t> mapped;
            for (int p : sp) mapped.push_back(maps[f][static_cast<std::size_t>(p)]);
            std::vector<std::int64_t> positions;
            if (v.value) {
                positions = mapped;
            } else {
                for (std::int64_t slot : v.order) positions.push_back(mapped[static_cast<std::size_t>(slot)]);
            }
            PyObject* width = PyLong_FromSize_t(positions.size());
            PyObject* ptuple = int_tuple(positions);
            PyObject* fp = new_instance(go.placement_class, {{go.k_width, width}, {go.k_positions, ptuple},
                                                              {go.k_mask, v.value ? zero : v.mask},
                                                              {go.k_codebook, v.value ? v.table : empty}});
            Py_XDECREF(width);
            Py_XDECREF(ptuple);
            ok = fp && PyDict_SetItem(fields, g.field_names[f][k], fp) == 0;
            Py_XDECREF(fp);
        }
        PyObject* bits = ok ? PyLong_FromLong(src.length_bits) : nullptr;
        PyObject* layout = bits ? new_instance(go.layout_class, {{go.k_name, go.format_ids[f]}, {go.k_length_bits, bits},
                                                                  {go.k_fields, fields}, {go.k_fixed_mask, zero},
                                                                  {go.k_fixed_value, zero}})
                                : nullptr;
        Py_XDECREF(bits);
        Py_XDECREF(fields);
        ok = layout && PyDict_SetItem(out, go.format_ids[f], layout) == 0;
        Py_XDECREF(layout);
    }
    Py_XDECREF(zero);
    Py_XDECREF(empty);
    if (!ok) {
        Py_XDECREF(out);
        return nullptr;
    }
    return out;
}

bool exact_list_equals(PyObject* list, const std::vector<std::int64_t>& v) {
    if (!PyList_CheckExact(list) || PyList_GET_SIZE(list) != static_cast<Py_ssize_t>(v.size())) return false;
    for (std::size_t i = 0; i < v.size(); ++i) {
        std::int64_t x;
        if (!exact_i64(PyList_GET_ITEM(list, static_cast<Py_ssize_t>(i)), x) || x != v[i]) return false;
    }
    return true;
}

// Single-key exact dict {key: value}: the value, else nullptr.
PyObject* only_item(PyObject* dict, const char* key) {
    if (!PyDict_CheckExact(dict) || PyDict_GET_SIZE(dict) != 1) return nullptr;
    Py_ssize_t pos = 0;
    PyObject *k, *v;
    PyDict_Next(dict, &pos, &k, &v);
    return is_ascii(k, key) ? v : nullptr;
}

bool is_permutation(const std::vector<std::int64_t>& v) {
    std::vector<char> seen(v.size(), 0);
    for (std::int64_t x : v) {
        if (x < 0 || x >= static_cast<std::int64_t>(v.size()) || seen[static_cast<std::size_t>(x)]) return false;
        seen[static_cast<std::size_t>(x)] = 1;
    }
    return true;
}

// One unit against mapping._validate_unit and its loop body in _validate_units.
bool unit_ok(std::size_t u, PyObject* unit, PyObject* formats, const std::vector<std::vector<std::int64_t>>& maps) {
    PyObject* a[9];
    if (!attrs_of(unit, gu.unit_class,
                  {go.k_name, gu.k_kind, gu.k_function, gu.k_params, go.k_width, go.k_fields, gu.k_table, go.k_order,
                   go.k_mask},
                  a)) {
        return false;
    }
    PyObject *name = a[0], *kind = a[1], *function = a[2], *params = a[3], *fields = a[5], *table_obj = a[6],
             *order_obj = a[7], *mask_obj = a[8];
    if (!PyUnicode_CheckExact(name) || PyUnicode_Compare(name, gu.names[u]) != 0) return false;
    // unit.fields == uses
    const auto& uses = gu.uses[u];
    if (!PyTuple_CheckExact(fields) || PyTuple_GET_SIZE(fields) != static_cast<Py_ssize_t>(uses.size())) return false;
    for (std::size_t i = 0; i < uses.size(); ++i) {
        int f, k;
        if (!use_of(PyTuple_GET_ITEM(fields, static_cast<Py_ssize_t>(i)), f, k) || f != uses[i].first ||
            k != uses[i].second) {
            return false;
        }
    }
    if (uses.empty()) return false;
    std::int64_t width;
    const SourceField& first = g.isa.formats[static_cast<std::size_t>(uses[0].first)].fields[static_cast<std::size_t>(uses[0].second)];
    if (!exact_i64(a[4], width) || width != first.width() || width < 1 || width > 30) return false;
    if (!PyDict_CheckExact(params) || !exact_str_keys(params) || !PyUnicode_CheckExact(function) ||
        !PyUnicode_CheckExact(kind)) {
        return false;
    }
    const bool quadrant_unit = PyUnicode_CompareWithASCIIString(name, "quadrant") == 0;
    const bool quadrant_fn = is_ascii(function, "quadrant");
    if (quadrant_unit != quadrant_fn) return false;
    std::vector<std::int64_t> table, order;
    std::int64_t mask = 0;
    bool value;
    if (is_ascii(kind, "value")) {
        value = true;
        const std::int64_t size = std::int64_t{1} << width;
        // `if unit.order or unit.mask`: exact empty tuple and exact 0 only.
        if (!PyTuple_CheckExact(order_obj) || PyTuple_GET_SIZE(order_obj) != 0) return false;
        if (!exact_i64(mask_obj, mask) || mask != 0) return false;
        if (!exact_int_list(table_obj, table) || static_cast<std::int64_t>(table.size()) != size) return false;
        if (!is_permutation(table)) return false;
        if (quadrant_fn) {
            if (width != 2 || PyDict_GET_SIZE(params) != 0 || table[3] != 3) return false;
        } else if (is_ascii(function, "xor") || is_ascii(function, "add")) {
            const bool xr = is_ascii(function, "xor");
            PyObject* kobj = only_item(params, "k");
            std::int64_t k;
            if (!kobj || !exact_i64(kobj, k) || k < 1 || k >= size) return false;
            for (std::int64_t v = 0; v < size; ++v) {
                if (table[static_cast<std::size_t>(v)] != (xr ? (v ^ k) : (v + k) % size)) return false;
            }
        } else if (is_ascii(function, "permute")) {
            if (PyDict_GET_SIZE(params) != 0) return false;
        } else {
            return false;
        }
    } else if (is_ascii(kind, "bits")) {
        value = false;
        if (!PyTuple_CheckExact(table_obj) || PyTuple_GET_SIZE(table_obj) != 0) return false;
        if (!exact_int_list(order_obj, order) || static_cast<std::int64_t>(order.size()) != width) return false;
        if (!is_permutation(order)) return false;
        if (!exact_i64(mask_obj, mask) || mask < 0 || (mask >> width)) return false;
        if (is_ascii(function, "bit_permute")) {
            PyObject* o = only_item(params, "order");
            if (mask != 0 || !o || !exact_list_equals(o, order)) return false;
        } else if (is_ascii(function, "bit_reverse")) {
            if (mask != 0 || PyDict_GET_SIZE(params) != 0) return false;
            for (std::int64_t i = 0; i < width; ++i) {
                if (order[static_cast<std::size_t>(i)] != width - 1 - i) return false;
            }
        } else if (is_ascii(function, "bit_xor")) {
            PyObject* m = only_item(params, "mask");
            std::int64_t pm;
            if (mask < 1 || !m || !exact_i64(m, pm) || pm != mask) return false;
            for (std::int64_t i = 0; i < width; ++i) {
                if (order[static_cast<std::size_t>(i)] != i) return false;
            }
        } else {
            return false;
        }
    } else {
        return false;
    }
    for (auto [f, k] : uses) {
        const SourceField& fs = g.isa.formats[static_cast<std::size_t>(f)].fields[static_cast<std::size_t>(k)];
        if (fs.width() != width) return false;
        if (fs.kind == FieldKind::Immediate && value) return false;
        if (fs.kind == FieldKind::Register && !value) return false;
        if (value) {
            const std::int64_t domain = fs.kind == FieldKind::Register
                                            ? static_cast<std::int64_t>(fs.register_domain.size())
                                            : (std::int64_t{1} << fs.width());
            if (static_cast<std::int64_t>(table.size()) != domain) return false;
        }
        // formats[fid].fields[fname] == _placement(unit, fs, bit_maps[fid])
        PyObject* layout = PyDict_GetItemWithError(formats, go.format_ids[static_cast<std::size_t>(f)]);
        if (!layout) {
            PyErr_Clear();
            return false;
        }
        PyObject* lf[1];
        if (!attrs_of(layout, go.layout_class, {go.k_fields}, lf) || !PyDict_CheckExact(lf[0]) ||
            !exact_str_keys(lf[0])) {
            return false;
        }
        PyObject* fp = PyDict_GetItemWithError(lf[0], g.field_names[static_cast<std::size_t>(f)][static_cast<std::size_t>(k)]);
        if (!fp) {
            PyErr_Clear();
            return false;
        }
        PlacementIn have;
        if (!read_placement(fp, have)) return false;
        std::vector<std::int64_t> mapped;
        for (int p : fs.positions) {
            if (static_cast<std::size_t>(p) >= maps[static_cast<std::size_t>(f)].size()) return false;
            mapped.push_back(maps[static_cast<std::size_t>(f)][static_cast<std::size_t>(p)]);
        }
        if (have.width != static_cast<std::int64_t>(mapped.size())) return false;
        if (value) {
            if (have.positions != mapped || have.mask != 0 || have.codebook != table) return false;
        } else {
            std::vector<std::int64_t> expect;
            for (std::int64_t slot : order) expect.push_back(mapped[static_cast<std::size_t>(slot)]);
            if (have.positions != expect || have.mask != mask || !have.codebook.empty()) return false;
        }
    }
    return true;
}

// check_ordinary_units(units, formats, bit_maps) -> True exactly when
// mapping._validate_units(units, formats, bit_maps) would return; else None.
PyObject* py_check_ordinary_units(PyObject*, PyObject* args) {
    PyObject *units, *formats, *bit_maps;
    if (!PyArg_ParseTuple(args, "OOO:check_ordinary_units", &units, &formats, &bit_maps)) return nullptr;
    if (!go.configured || !gu.configured || !PyDict_CheckExact(units) || !exact_str_keys(units) ||
        PyDict_GET_SIZE(units) != static_cast<Py_ssize_t>(gu.names.size()) || !PyDict_CheckExact(formats) ||
        !exact_str_keys(formats)) {
        Py_RETURN_NONE;
    }
    std::vector<std::vector<std::int64_t>> maps;
    if (!read_bit_maps(bit_maps, maps)) Py_RETURN_NONE;
    for (std::size_t u = 0; u < gu.names.size(); ++u) {
        PyObject* unit = PyDict_GetItemWithError(units, gu.names[u]);
        if (!unit) {
            PyErr_Clear();
            Py_RETURN_NONE;
        }
        if (!unit_ok(u, unit, formats, maps)) Py_RETURN_NONE;
    }
    Py_RETURN_TRUE;
}


// ---------------------------------------------------------------------------------
// mapping._same_json(a, b): canonical-JSON equality. Answered natively only when both
// trees hold exact dict (exact-str keys) / list / tuple / str / int / bool / None and no
// float: json.dumps encodes that domain injectively (list and tuple alike), so equal
// text means structural equality. Anything else (floats, other key types, other
// objects, deep or circular nesting, where dumps may raise) returns None.
// Two more exclusions keep that injectivity/no-raise argument true: ints outside int64
// (json.dumps raises past sys.get_int_max_str_digits()), and str holding surrogate code
// points (ensure_ascii writes chr(0xd83d)+chr(0xde00) and chr(0x1f600) both as
// "😀", so the texts can be equal while the strings differ).

bool canonical_str(PyObject* s) {
    if (PyUnicode_KIND(s) != PyUnicode_2BYTE_KIND && PyUnicode_KIND(s) != PyUnicode_4BYTE_KIND) return true;
    const Py_ssize_t n = PyUnicode_GET_LENGTH(s);
    const int kind = PyUnicode_KIND(s);
    const void* data = PyUnicode_DATA(s);
    for (Py_ssize_t i = 0; i < n; ++i) {
        const Py_UCS4 c = PyUnicode_READ(kind, data, i);
        if (c >= 0xd800 && c <= 0xdfff) return false;
    }
    return true;
}

bool canonical_domain(PyObject* o, int depth) {
    if (depth > 100) return false;
    if (o == Py_None || PyBool_Check(o)) return true;
    if (PyLong_CheckExact(o)) {
        int overflow = 0;
        long long v = PyLong_AsLongLongAndOverflow(o, &overflow);
        if (v == -1 && PyErr_Occurred()) {
            PyErr_Clear();
            return false;
        }
        return overflow == 0;
    }
    if (PyUnicode_CheckExact(o)) return canonical_str(o);
    if (PyList_CheckExact(o) || PyTuple_CheckExact(o)) {
        PyObject* fast = o;
        Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
        for (Py_ssize_t i = 0; i < n; ++i) {
            if (!canonical_domain(PySequence_Fast_GET_ITEM(fast, i), depth + 1)) return false;
        }
        return true;
    }
    if (PyDict_CheckExact(o)) {
        Py_ssize_t pos = 0;
        PyObject *k, *v;
        while (PyDict_Next(o, &pos, &k, &v)) {
            if (!PyUnicode_CheckExact(k) || !canonical_str(k) || !canonical_domain(v, depth + 1)) return false;
        }
        return true;
    }
    return false;
}

// Structural equality on canonical_domain trees; -1 on an internal error.
int canonical_equal(PyObject* a, PyObject* b) {
    if (a == Py_None || b == Py_None) return a == b;
    if (PyBool_Check(a) || PyBool_Check(b)) return a == b;
    if (PyLong_CheckExact(a) || PyLong_CheckExact(b)) {
        if (!PyLong_CheckExact(a) || !PyLong_CheckExact(b)) return 0;
        return PyObject_RichCompareBool(a, b, Py_EQ);
    }
    if (PyUnicode_CheckExact(a) || PyUnicode_CheckExact(b)) {
        if (!PyUnicode_CheckExact(a) || !PyUnicode_CheckExact(b)) return 0;
        int c = PyUnicode_Compare(a, b);
        if (c == -1 && PyErr_Occurred()) return -1;
        return c == 0;
    }
    const bool seq_a = PyList_CheckExact(a) || PyTuple_CheckExact(a);
    const bool seq_b = PyList_CheckExact(b) || PyTuple_CheckExact(b);
    if (seq_a || seq_b) {
        if (!seq_a || !seq_b) return 0;
        Py_ssize_t n = PySequence_Fast_GET_SIZE(a);
        if (n != PySequence_Fast_GET_SIZE(b)) return 0;
        for (Py_ssize_t i = 0; i < n; ++i) {
            int r = canonical_equal(PySequence_Fast_GET_ITEM(a, i), PySequence_Fast_GET_ITEM(b, i));
            if (r != 1) return r;
        }
        return 1;
    }
    // both exact dicts with exact-str keys
    if (!PyDict_CheckExact(a) || !PyDict_CheckExact(b)) return 0;
    if (PyDict_GET_SIZE(a) != PyDict_GET_SIZE(b)) return 0;
    Py_ssize_t pos = 0;
    PyObject *k, *v;
    while (PyDict_Next(a, &pos, &k, &v)) {
        PyObject* w = PyDict_GetItemWithError(b, k);
        if (!w) return PyErr_Occurred() ? -1 : 0;
        int r = canonical_equal(v, w);
        if (r != 1) return r;
    }
    return 1;
}

PyObject* py_same_json(PyObject*, PyObject* args) {
    PyObject *a, *b;
    if (!PyArg_ParseTuple(args, "OO:same_json", &a, &b)) return nullptr;
    if (!canonical_domain(a, 0) || !canonical_domain(b, 0)) Py_RETURN_NONE;
    int r = canonical_equal(a, b);
    if (r < 0) {
        PyErr_Clear();
        Py_RETURN_NONE;
    }
    return PyBool_FromLong(r);
}

PyObject* py_canonical_sha256(PyObject*, PyObject* obj) { return ad_json_canonical_sha256(obj); }

// sha256_digest(data, portable=False) -> bytes; a self-test hook for the native SHA-256.
PyObject* py_sha256_digest(PyObject*, PyObject* args) {
    Py_buffer buf;
    if (!PyArg_ParseTuple(args, "y*:sha256_digest", &buf)) return nullptr;
    unsigned char out[32];
    sha256(static_cast<const unsigned char*>(buf.buf), static_cast<std::size_t>(buf.len), out);
    PyBuffer_Release(&buf);
    return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(out), 32);
}

PyObject* py_sha256_uses_shani(PyObject*, PyObject*) { return PyBool_FromLong(sha256_uses_shani()); }

PyMethodDef module_methods[] = {
    {"sha256_digest", py_sha256_digest, METH_VARARGS, "Native SHA-256 of bytes (self-test)."},
    {"sha256_uses_shani", py_sha256_uses_shani, METH_NOARGS, "Whether native SHA-256 uses SHA-NI."},
    {"canonical_sha256", py_canonical_sha256, METH_O,
     "sha256 hex of mapping._canonical(obj), or NotImplemented."},
    {"same_json", py_same_json, METH_VARARGS, "mapping._same_json(a, b) as a bool, or None."},
    {"configure_ordinary_units", configure_ordinary_units, METH_VARARGS, "Load mapping._unit_uses()."},
    {"ordinary_formats", py_ordinary_formats, METH_VARARGS, "build_mapping's layouts from units and bit maps, or None."},
    {"check_ordinary_units", py_check_ordinary_units, METH_VARARGS, "True when mapping._validate_units passes, else None."},
    {"configure_ordinary", configure_ordinary, METH_VARARGS, "Load the ordinary-geometry tables (see _native_setup.py)."},
    {"ordinary_units", py_ordinary_units, METH_O, "mapping._build_unit for every unit, or None."},
    {"ordinary_bit_maps", py_ordinary_bit_maps, METH_VARARGS, "layout.format_bit_maps maps, or None."},
    {"compile_ordinary_patterns", py_compile_ordinary_patterns, METH_O, "layout.compile_patterns, or None."},
    {"configure_isa", configure_isa, METH_VARARGS, "Load the source ISA tables (see _native_setup.py)."},
    {"make_codec", make_codec, METH_VARARGS, "Build a Codec from a mapping's flattened geometry."},
    {"decode_source", py_decode_source, METH_VARARGS,
     "isa.decode_instruction core: DecodedInstruction or an int DecodeError code."},
    {"analyze", py_analyze, METH_VARARGS, "image.analyze_image decode loop: Analysis or None."},
    {"transform_ordinary", py_transform_ordinary, METH_VARARGS,
     "image.transform_image (ordinary) loop: (bytes, records) or None."},
    {"encode_instructions", py_encode_instructions, METH_VARARGS,
     "encode_scrambled for every analysed instruction: tuple of bytes or None."},
    {"decode_scrambled", py_decode_scrambled, METH_VARARGS, "transform.decode_scrambled core or None."},
    {"restore_ordinary", py_restore_ordinary, METH_VARARGS,
     "image.restore_image (ordinary) instruction loop: bytes or None."},
    {"restore_randomized", py_restore_randomized, METH_VARARGS,
     "image._restore_randomized instruction loop into a bytearray: True or None."},
    {"check_ordinary_records", py_check_ordinary_records, METH_VARARGS,
     "Whether mapping._validate_image's instruction loop passes."},
    {"is_pure_json", py_is_pure_json, METH_O, "Whether json.loads(json.dumps(obj)) == obj with equal types."},
    {"dumps_indent2", py_dumps_indent2, METH_O,
     "json.dumps(obj, indent=2, sort_keys=True, allow_nan=False), or NotImplemented."},
    // --- corpus port (corpus_native.cpp) ---
    {"code_rows", ad_code_rows, METH_VARARGS, "plain_code_rows row loop into a bool array: True or None."},
    {"sampler_tables", ad_sampler_tables, METH_VARARGS,
     "windows.WindowSampler prefix arrays into int64 arrays: True or None."},
    {"disjoint_random_phase", ad_disjoint_random_phase, METH_VARARGS,
     "Random phase of WindowSampler.sample_disjoint (draws through the given Generator) or None."},
    {"instruction_label_bits", ad_instruction_label_bits, METH_VARARGS,
     "labels.instruction_labels claim loop into uint8/int16 arrays: True or None."},
    {"scatter_bit_labels", ad_scatter_bit_labels, METH_VARARGS,
     "labels._label_arrays bit-label loop into uint8/int16 arrays: True or None."},
    // --- end corpus port ---
    // --- randomized port (native-work/C) ---
    {"randomized_shared_search", py_randomized_shared_search, METH_VARARGS,
     "randomized._shared DFS: (found, starts, blocking fid indices) or None."},
    {"randomized_cubes_disjoint", py_randomized_cubes_disjoint, METH_O,
     "layout._check_disjoint verdict: True (disjoint), False (overlap; run the reference) or None."},
    // --- end randomized port ---
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module_def = {PyModuleDef_HEAD_INIT, "_native", "Native scrambler core (see backend.py).", -1,
                          module_methods, nullptr, nullptr, nullptr, nullptr};

bool intern_key(PyObject*& slot, const char* text) {
    slot = PyUnicode_InternFromString(text);
    return slot != nullptr;
}

}  // namespace

PyMODINIT_FUNC PyInit__native(void) {
    AnalysisType = reinterpret_cast<PyTypeObject*>(PyType_FromSpec(&analysis_spec));
    CodecType = reinterpret_cast<PyTypeObject*>(PyType_FromSpec(&codec_spec));
    if (!AnalysisType || !CodecType) return nullptr;
    if (!intern_key(g.k_offset, "offset") || !intern_key(g.k_spec_id, "spec_id") ||
        !intern_key(g.k_values, "values") || !intern_key(g.k_raw, "raw") || !intern_key(g.k_length, "length") ||
        !intern_key(g.k_input_offset, "input_offset") || !intern_key(g.k_output_offset, "output_offset") ||
        !intern_key(g.k_input_length, "input_length") || !intern_key(g.k_output_length, "output_length") ||
        !intern_key(go.k_value, "value") || !intern_key(go.k_bits, "bits") || !intern_key(go.k_k, "k") ||
        !intern_key(go.k_order, "order") || !intern_key(go.k_mask, "mask") || !intern_key(go.k_name, "name") ||
        !intern_key(go.k_length_bits, "length_bits") || !intern_key(go.k_fields, "fields") ||
        !intern_key(go.k_fixed_mask, "fixed_mask") || !intern_key(go.k_fixed_value, "fixed_value") ||
        !intern_key(go.k_width, "width") || !intern_key(go.k_positions, "positions") ||
        !intern_key(go.k_codebook, "codebook") || !intern_key(gu.k_kind, "kind") ||
        !intern_key(gu.k_function, "function") || !intern_key(gu.k_params, "params") ||
        !intern_key(gu.k_table, "table")) {
        return nullptr;
    }
    PyObject* module = PyModule_Create(&module_def);
    if (!module) return nullptr;
    Py_INCREF(AnalysisType);
    Py_INCREF(CodecType);
    if (PyModule_AddObject(module, "Analysis", reinterpret_cast<PyObject*>(AnalysisType)) < 0 ||
        PyModule_AddObject(module, "Codec", reinterpret_cast<PyObject*>(CodecType)) < 0) {
        Py_DECREF(module);
        return nullptr;
    }
    return module;
}
