// Native replacement for the json.dumps call in harness.scrambler.mapping.mapping_to_json.
//
// ad_json_dumps_indent2(obj) returns a new reference to a str byte-identical to
//
//     json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)
//
// (default ensure_ascii=True, separators (",", ": ") as implied by indent, no trailing newline:
// mapping_to_json appends "\n" itself). It returns NULL with an exception set where json.dumps
// would raise the same exception (an int too large for str() under the int max-str-digits limit,
// or out of memory), and a new reference to Py_NotImplemented whenever it meets anything it does
// not reproduce exactly, so the caller can fall back to json.dumps:
//   - any type other than exact str, int, float, bool, None, list, tuple, dict (subclasses included,
//     e.g. IntEnum, OrderedDict, str subclasses);
//   - dict keys that are not exact str (json.dumps would convert or reject them);
//   - non-finite floats (json.dumps raises ValueError with allow_nan=False);
//   - containers nested deeper than kMaxDepth (also catches circular references).
//
// The caller must hold the GIL. The function runs no Python code while it walks the input.
#pragma once

#ifndef PY_SSIZE_T_CLEAN
#define PY_SSIZE_T_CLEAN
#endif
#include <Python.h>

PyObject* ad_json_dumps_indent2(PyObject* obj);

// sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
// .hexdigest() as a new str (mapping._canonical + hashlib), with the same NotImplemented /
// exception contract as ad_json_dumps_indent2.
PyObject* ad_json_canonical_sha256(PyObject* obj);
