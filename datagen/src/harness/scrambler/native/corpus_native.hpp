// Native helpers of the dataset builder's per-image and per-window paths
// (harness.corpus.windows / labels, scripts/make_training_data.py). Owner: corpus port.
//
// Same rule as the rest of _native: every entry point either fills its outputs with
// exactly what the reference numpy/Python code computes, or returns None (nothing
// promised about the outputs) so the caller runs the reference code. Outputs are numpy
// arrays the caller allocates (np.empty) and passes in; this file never imports numpy
// and only checks the buffer format, item size and length of what it is given.
//
// The caller must hold the GIL.
#pragma once

#ifndef PY_SSIZE_T_CLEAN
#define PY_SSIZE_T_CLEAN
#endif
#include <Python.h>

#include "common.hpp"

// code_rows(code_ranges, out) -> True or None.
//   make_training_data.plain_code_rows / labels._ordinary_code_rows row loop:
//   out (bool [rows]) = cumsum(mark)[:-1] > 0 with mark[start // 2] += 1, mark[end // 2] -= 1.
PyObject* ad_code_rows(PyObject* self, PyObject* args);

// sampler_tables(size, code_rows, excluded, groups, blocked, code, origin, labels, eligible)
//   -> True or None.  The prefix arrays of windows.WindowSampler.__init__ (see windows.py).
PyObject* ad_sampler_tables(PyObject* self, PyObject* args);

// (offsets, lengths): two bytes objects of native int64, one entry per analysed
// instruction in analysis order (ImageAnalysis.instructions[i].offset / .length).
PyObject* ad_analysis_spans(const ad::Analysis& analysis);

// disjoint_random_phase(...) -> (windows, no_position, low_code, label_counts) or None.
//   The random phase of windows.WindowSampler.sample_disjoint; see corpus_native.cpp.
PyObject* ad_disjoint_random_phase(PyObject* self, PyObject* args);

// instruction_label_bits(length, big_endian, fixed_mask, fields, ftype_out, fid_out)
//   -> True or None.  The claim loop of labels.instruction_labels; see corpus_native.cpp.
PyObject* ad_instruction_label_bits(PyObject* self, PyObject* args);

// scatter_bit_labels(offsets, codes, tables, ftype_out, fid_out) -> True or None.
//   The bit_labels loop of labels._label_arrays; see corpus_native.cpp.
PyObject* ad_scatter_bit_labels(PyObject* self, PyObject* args);
