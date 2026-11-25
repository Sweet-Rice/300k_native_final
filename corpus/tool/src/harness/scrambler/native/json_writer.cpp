// See json_writer.hpp. Reproduces CPython 3.12's pure-Python encoder (json.encoder._make_iterencode)
// with indent=2, sort_keys=True, allow_nan=False, ensure_ascii=True, item separator "," and key
// separator ": ", and the escaping of _json.encode_basestring_ascii.
#include "json_writer.hpp"
#include "ordinary.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <utility>
#include <vector>

namespace {

// Deepest container nesting written natively. CPython's encoder uses about one Python frame per
// level, so with the default recursion limit (1000) it succeeds well past this depth; deeper input
// (including circular references) is left to json.dumps, which raises RecursionError or ValueError.
constexpr int kMaxDepth = 100;

enum Status { kOk = 0, kNotImplemented = 1, kError = -1 };

const char kHex[] = "0123456789abcdef";

// Output bytes for each code point below 256 under ensure_ascii escaping.
struct EscapeTable {
    unsigned char len[256];
    EscapeTable() {
        for (int c = 0; c < 256; ++c) {
            if (c >= 0x20 && c <= 0x7e && c != '\\' && c != '"') {
                len[c] = 1;
            } else if (c == '\\' || c == '"' || c == '\b' || c == '\f' || c == '\n' || c == '\r' ||
                       c == '\t') {
                len[c] = 2;
            } else {
                len[c] = 6;
            }
        }
    }
};
const EscapeTable kEscape;

// Growing byte buffer; the output is pure ASCII.
class Buffer {
public:
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { std::free(data_); }

    // Ensures room for `extra` more bytes; sets MemoryError and returns false on failure.
    bool reserve(size_t extra) {
        if (extra <= cap_ - size_) {
            return true;
        }
        if (extra > PY_SSIZE_T_MAX - size_) {
            PyErr_NoMemory();
            return false;
        }
        size_t want = size_ + extra;
        size_t cap = cap_ < 4096 ? 4096 : cap_;
        while (cap < want) {
            cap = cap > PY_SSIZE_T_MAX / 2 ? want : cap * 2;
        }
        char* grown = static_cast<char*>(std::realloc(data_, cap));
        if (grown == nullptr) {
            PyErr_NoMemory();
            return false;
        }
        data_ = grown;
        cap_ = cap;
        return true;
    }
    // Unchecked writes: call reserve() first.
    void put(char c) { data_[size_++] = c; }
    void put(const char* s, size_t n) {
        std::memcpy(data_ + size_, s, n);
        size_ += n;
    }
    bool append(const char* s, size_t n) {
        if (!reserve(n)) {
            return false;
        }
        put(s, n);
        return true;
    }
    char* tail() { return data_ + size_; }
    void advance(size_t n) { size_ += n; }
    const char* data() const { return data_; }
    size_t size() const { return size_; }

private:
    char* data_ = nullptr;
    size_t size_ = 0;
    size_t cap_ = 0;
};

using Item = std::pair<PyObject*, PyObject*>;  // borrowed (key, value)

class Writer {
public:
    explicit Writer(bool compact = false) : compact_(compact), scratch_(kMaxDepth + 1) {}

    int value(PyObject* o, int level) {
        // Same order of checks as _iterencode; only exact types are handled.
        if (PyUnicode_CheckExact(o)) {
            return string(o) ? kOk : kError;
        }
        if (o == Py_None) {
            return out_.append("null", 4) ? kOk : kError;
        }
        if (o == Py_True) {
            return out_.append("true", 4) ? kOk : kError;
        }
        if (o == Py_False) {
            return out_.append("false", 5) ? kOk : kError;
        }
        if (PyLong_CheckExact(o)) {
            return integer(o);
        }
        if (PyFloat_CheckExact(o)) {
            return floating(o);
        }
        if (PyList_CheckExact(o) || PyTuple_CheckExact(o)) {
            return sequence(o, level);
        }
        if (PyDict_CheckExact(o)) {
            return mapping(o, level);
        }
        return kNotImplemented;
    }

    Buffer& out() { return out_; }

private:
    bool newline_indent(int level) {
        if (compact_) {
            return true;
        }
        size_t n = 1 + 2 * static_cast<size_t>(level);
        if (!out_.reserve(n)) {
            return false;
        }
        char* p = out_.tail();
        p[0] = '\n';
        std::memset(p + 1, ' ', n - 1);
        out_.advance(n);
        return true;
    }

    template <typename CharT>
    bool chars(const CharT* p, Py_ssize_t n) {
        size_t need = 2;
        for (Py_ssize_t i = 0; i < n; ++i) {
            Py_UCS4 c = p[i];
            need += c < 256 ? kEscape.len[c] : (c >= 0x10000 ? 12 : 6);
        }
        if (!out_.reserve(need)) {
            return false;
        }
        out_.put('"');
        if (sizeof(CharT) == 1 && need == static_cast<size_t>(n) + 2) {
            out_.put(reinterpret_cast<const char*>(p), static_cast<size_t>(n));
            out_.put('"');
            return true;
        }
        char* w = out_.tail();
        for (Py_ssize_t i = 0; i < n; ++i) {
            Py_UCS4 c = p[i];
            if (c < 256 && kEscape.len[c] == 1) {
                *w++ = static_cast<char>(c);
                continue;
            }
            *w++ = '\\';
            switch (c) {
                case '\\': *w++ = '\\'; continue;
                case '"': *w++ = '"'; continue;
                case '\b': *w++ = 'b'; continue;
                case '\f': *w++ = 'f'; continue;
                case '\n': *w++ = 'n'; continue;
                case '\r': *w++ = 'r'; continue;
                case '\t': *w++ = 't'; continue;
                default: break;
            }
            if (c >= 0x10000) {
                Py_UCS4 v = c - 0x10000;
                Py_UCS4 hi = 0xd800 | ((v >> 10) & 0x3ff);
                *w++ = 'u';
                *w++ = kHex[(hi >> 12) & 0xf];
                *w++ = kHex[(hi >> 8) & 0xf];
                *w++ = kHex[(hi >> 4) & 0xf];
                *w++ = kHex[hi & 0xf];
                *w++ = '\\';
                c = 0xdc00 | (v & 0x3ff);
            }
            *w++ = 'u';
            *w++ = kHex[(c >> 12) & 0xf];
            *w++ = kHex[(c >> 8) & 0xf];
            *w++ = kHex[(c >> 4) & 0xf];
            *w++ = kHex[c & 0xf];
        }
        out_.advance(static_cast<size_t>(w - out_.tail()));
        out_.put('"');
        return true;
    }

    bool string(PyObject* s) {
        Py_ssize_t n = PyUnicode_GET_LENGTH(s);
        const void* data = PyUnicode_DATA(s);
        switch (PyUnicode_KIND(s)) {
            case PyUnicode_1BYTE_KIND: return chars(static_cast<const Py_UCS1*>(data), n);
            case PyUnicode_2BYTE_KIND: return chars(static_cast<const Py_UCS2*>(data), n);
            default: return chars(static_cast<const Py_UCS4*>(data), n);
        }
    }

    int integer(PyObject* o) {
        int overflow = 0;
        long long v = PyLong_AsLongLongAndOverflow(o, &overflow);
        if (overflow == 0) {
            if (v == -1 && PyErr_Occurred()) {
                return kError;
            }
            char tmp[24];
            auto res = std::to_chars(tmp, tmp + sizeof tmp, v);
            return out_.append(tmp, static_cast<size_t>(res.ptr - tmp)) ? kOk : kError;
        }
        // Beyond 64 bits: int.__repr__ itself, which also raises json.dumps's ValueError past
        // sys.get_int_max_str_digits().
        PyObject* text = PyObject_Repr(o);
        if (text == nullptr) {
            return kError;
        }
        Py_ssize_t n = 0;
        const char* s = PyUnicode_AsUTF8AndSize(text, &n);
        bool ok = s != nullptr && out_.append(s, static_cast<size_t>(n));
        Py_DECREF(text);
        return ok ? kOk : kError;
    }

    int floating(PyObject* o) {
        double v = PyFloat_AS_DOUBLE(o);
        if (!std::isfinite(v)) {
            return kNotImplemented;
        }
        // Exactly float.__repr__ (Objects/floatobject.c: float_repr).
        char* s = PyOS_double_to_string(v, 'r', 0, Py_DTSF_ADD_DOT_0, nullptr);
        if (s == nullptr) {
            return kError;
        }
        bool ok = out_.append(s, std::strlen(s));
        PyMem_Free(s);
        return ok ? kOk : kError;
    }

    int sequence(PyObject* o, int level) {
        bool is_list = PyList_CheckExact(o);
        Py_ssize_t n = is_list ? PyList_GET_SIZE(o) : PyTuple_GET_SIZE(o);
        if (n == 0) {
            return out_.append("[]", 2) ? kOk : kError;
        }
        if (level + 1 > kMaxDepth) {
            return kNotImplemented;
        }
        if (!out_.append("[", 1)) {
            return kError;
        }
        for (Py_ssize_t i = 0; i < n; ++i) {
            if (i != 0 && !out_.append(",", 1)) {
                return kError;
            }
            if (!newline_indent(level + 1)) {
                return kError;
            }
            PyObject* item = is_list ? PyList_GET_ITEM(o, i) : PyTuple_GET_ITEM(o, i);
            int st = value(item, level + 1);
            if (st != kOk) {
                return st;
            }
        }
        if (!newline_indent(level)) {
            return kError;
        }
        return out_.append("]", 1) ? kOk : kError;
    }

    int mapping(PyObject* o, int level) {
        if (PyDict_GET_SIZE(o) == 0) {
            return out_.append("{}", 2) ? kOk : kError;
        }
        if (level + 1 > kMaxDepth) {
            return kNotImplemented;
        }
        // sorted(dct.items()): keys are distinct exact str, so this is a sort by code points.
        std::vector<Item>& items = scratch_[static_cast<size_t>(level)];
        items.clear();
        Py_ssize_t pos = 0;
        PyObject* key = nullptr;
        PyObject* val = nullptr;
        while (PyDict_Next(o, &pos, &key, &val)) {
            if (!PyUnicode_CheckExact(key)) {
                return kNotImplemented;
            }
            items.emplace_back(key, val);
        }
        std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
            return PyUnicode_Compare(a.first, b.first) < 0;
        });
        if (!out_.append("{", 1)) {
            return kError;
        }
        // Index, not iterator: the recursive call uses deeper scratch vectors only.
        for (size_t i = 0; i < items.size(); ++i) {
            if (i != 0 && !out_.append(",", 1)) {
                return kError;
            }
            if (!newline_indent(level + 1) || !string(items[i].first) ||
                !(compact_ ? out_.append(":", 1) : out_.append(": ", 2))) {
                return kError;
            }
            int st = value(items[i].second, level + 1);
            if (st != kOk) {
                return st;
            }
        }
        if (!newline_indent(level)) {
            return kError;
        }
        return out_.append("}", 1) ? kOk : kError;
    }

    bool compact_ = false;
    Buffer out_;
    std::vector<std::vector<Item>> scratch_;
};

PyObject* dumps(PyObject* obj) {
    Writer writer;
    int st = writer.value(obj, 0);
    if (st == kError) {
        return nullptr;
    }
    if (st == kNotImplemented) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    Buffer& out = writer.out();
    PyObject* result = PyUnicode_New(static_cast<Py_ssize_t>(out.size()), 127);
    if (result == nullptr) {
        return nullptr;
    }
    if (out.size() != 0) {
        std::memcpy(PyUnicode_1BYTE_DATA(result), out.data(), out.size());
    }
    return result;
}

PyObject* canonical_sha256(PyObject* obj) {
    Writer writer(true);
    int st = writer.value(obj, 0);
    if (st == kError) {
        return nullptr;
    }
    if (st == kNotImplemented) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    Buffer& out = writer.out();
    unsigned char digest[32];
    ad::sha256(reinterpret_cast<const unsigned char*>(out.data()), out.size(), digest);
    char hex[64];
    for (int i = 0; i < 32; ++i) {
        hex[2 * i] = kHex[digest[i] >> 4];
        hex[2 * i + 1] = kHex[digest[i] & 0xf];
    }
    return PyUnicode_FromStringAndSize(hex, 64);
}

}  // namespace

PyObject* ad_json_canonical_sha256(PyObject* obj) {
    if (obj == nullptr) {
        PyErr_SetString(PyExc_SystemError, "ad_json_canonical_sha256: NULL argument");
        return nullptr;
    }
    try {
        return canonical_sha256(obj);
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    }
}

PyObject* ad_json_dumps_indent2(PyObject* obj) {
    if (obj == nullptr) {
        PyErr_SetString(PyExc_SystemError, "ad_json_dumps_indent2: NULL argument");
        return nullptr;
    }
    try {
        return dumps(obj);
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    }
}
