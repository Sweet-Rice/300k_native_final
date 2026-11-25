// Randomized-geometry port (native-work/C): the DFS of randomized._shared.
//
// Exact-or-decline: the search below visits candidate starts in exactly the order of the
// Python reference (names in the given order, each name's starts in its shuffled order),
// accumulates the same `blocking` set (every format that collided at any visited start) and
// returns the same first solution. Inputs it cannot represent (more than 64 formats, a field
// reaching past bit 63) make it return None so the Python search runs instead.
#include "randomized.hpp"

#include <cstdint>
#include <vector>

namespace {

struct Use {
    int fid;
    int width;
};

struct Name {
    std::vector<int> starts;
    std::vector<Use> uses;
};

struct Search {
    const std::vector<Name>& names;
    std::vector<std::uint64_t> occupancy;
    std::vector<int> chosen;
    std::uint64_t blocking = 0;

    static std::uint64_t mask_of(int width, int start) {
        return ((width >= 64 ? ~0ULL : ((1ULL << width) - 1ULL))) << start;
    }

    bool run(std::size_t index) {
        if (index == names.size()) return true;
        const Name& name = names[index];
        for (int start : name.starts) {
            std::uint64_t collisions = 0;
            for (const Use& u : name.uses) {
                if (occupancy[u.fid] & mask_of(u.width, start)) collisions |= 1ULL << u.fid;
            }
            if (collisions) {
                blocking |= collisions;
                continue;
            }
            chosen[index] = start;
            for (const Use& u : name.uses) occupancy[u.fid] |= mask_of(u.width, start);
            if (run(index + 1)) return true;
            for (const Use& u : name.uses) occupancy[u.fid] ^= mask_of(u.width, start);
        }
        return false;
    }
};

bool as_int(PyObject* o, long& out) {
    if (!PyLong_CheckExact(o)) return false;
    int overflow = 0;
    out = PyLong_AsLongAndOverflow(o, &overflow);
    if (overflow || (out == -1 && PyErr_Occurred())) {
        PyErr_Clear();
        return false;
    }
    return true;
}

}  // namespace

// randomized_shared_search(nfids, names) -> (found, starts, blocking_fid_indices) or None.
// names: sequence of (starts, uses), starts a sequence of ints, uses a sequence of (fid index,
// width) pairs; the initial occupancy of every format is 0x7f.
PyObject* py_randomized_shared_search(PyObject*, PyObject* args) {
    int nfids = 0;
    PyObject* names_obj = nullptr;
    if (!PyArg_ParseTuple(args, "iO:randomized_shared_search", &nfids, &names_obj)) return nullptr;
    if (nfids <= 0 || nfids > 64 || !PyList_CheckExact(names_obj)) Py_RETURN_NONE;
    std::vector<Name> names;
    Py_ssize_t n = PyList_GET_SIZE(names_obj);
    names.resize(static_cast<std::size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* item = PyList_GET_ITEM(names_obj, i);
        if (!PyTuple_CheckExact(item) || PyTuple_GET_SIZE(item) != 2) Py_RETURN_NONE;
        PyObject* starts = PyTuple_GET_ITEM(item, 0);
        PyObject* uses = PyTuple_GET_ITEM(item, 1);
        if (!PyList_CheckExact(starts) || !PyList_CheckExact(uses)) Py_RETURN_NONE;
        Name& name = names[static_cast<std::size_t>(i)];
        int max_width = 0;
        for (Py_ssize_t j = 0; j < PyList_GET_SIZE(uses); ++j) {
            PyObject* u = PyList_GET_ITEM(uses, j);
            long fid, width;
            if (!PyTuple_CheckExact(u) || PyTuple_GET_SIZE(u) != 2 || !as_int(PyTuple_GET_ITEM(u, 0), fid) ||
                !as_int(PyTuple_GET_ITEM(u, 1), width) || fid < 0 || fid >= nfids || width < 1 || width > 64) {
                Py_RETURN_NONE;
            }
            name.uses.push_back({static_cast<int>(fid), static_cast<int>(width)});
            if (width > max_width) max_width = static_cast<int>(width);
        }
        for (Py_ssize_t j = 0; j < PyList_GET_SIZE(starts); ++j) {
            long s;
            if (!as_int(PyList_GET_ITEM(starts, j), s) || s < 0 || s + max_width > 64) Py_RETURN_NONE;
            name.starts.push_back(static_cast<int>(s));
        }
    }
    Search search{names, std::vector<std::uint64_t>(static_cast<std::size_t>(nfids), 0x7fULL),
                  std::vector<int>(names.size(), -1)};
    bool found;
    Py_BEGIN_ALLOW_THREADS
    found = search.run(0);
    Py_END_ALLOW_THREADS
    PyObject* starts_out = PyList_New(found ? n : 0);
    if (!starts_out) return nullptr;
    if (found) {
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* v = PyLong_FromLong(search.chosen[static_cast<std::size_t>(i)]);
            if (!v) { Py_DECREF(starts_out); return nullptr; }
            PyList_SET_ITEM(starts_out, i, v);
        }
    }
    PyObject* blocking = PyList_New(0);
    if (!blocking) { Py_DECREF(starts_out); return nullptr; }
    for (int f = 0; f < nfids; ++f) {
        if (search.blocking >> f & 1ULL) {
            PyObject* v = PyLong_FromLong(f);
            if (!v || PyList_Append(blocking, v) < 0) { Py_XDECREF(v); Py_DECREF(starts_out); Py_DECREF(blocking); return nullptr; }
            Py_DECREF(v);
        }
    }
    return Py_BuildValue("(ONN)", found ? Py_True : Py_False, starts_out, blocking);
}
