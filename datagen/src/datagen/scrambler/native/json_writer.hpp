// Native mapping._canonical + sha256: ad_json_canonical_sha256(obj) returns a new str equal to
//
//     sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
//
// It returns NULL with an exception set where json.dumps would raise the same exception, and a new
// reference to Py_NotImplemented whenever it meets anything it does not reproduce exactly (types other
// than exact str/int/float/bool/None/list/tuple/dict, non-str dict keys, non-finite floats, nesting
// deeper than kMaxDepth), so the caller can fall back to Python. The caller must hold the GIL.
#pragma once

#ifndef PY_SSIZE_T_CLEAN
#define PY_SSIZE_T_CLEAN
#endif
#include <Python.h>

PyObject* ad_json_canonical_sha256(PyObject* obj);
