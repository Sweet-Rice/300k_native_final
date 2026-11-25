// Randomized-geometry port: randomized._shared's shared-start DFS (see randomized.cpp).
#pragma once
#include <Python.h>

PyObject* py_randomized_shared_search(PyObject* self, PyObject* args);
PyObject* py_randomized_cubes_disjoint(PyObject* self, PyObject* groups);  // layout._check_disjoint verdict
