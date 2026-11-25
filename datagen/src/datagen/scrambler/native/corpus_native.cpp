// Native helpers of the dataset builder (see corpus_native.hpp for the contract).
//
// Every function mirrors one numpy expression sequence of the reference code exactly,
// including its integer types, and declines (returns None) on anything outside the
// inputs it was written for: non-int interval ends, values outside int64, buffers of
// an unexpected format or length, or shapes for which the reference would raise.
#include "corpus_native.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace {

// A contiguous buffer of one expected item kind, released on scope exit.
struct Buf {
    Py_buffer view{};
    bool ok = false;
    Buf(PyObject* obj, bool writable) {
        int flags = (writable ? PyBUF_WRITABLE : 0) | PyBUF_FORMAT | PyBUF_C_CONTIGUOUS;
        if (PyObject_GetBuffer(obj, &view, flags) == 0) {
            ok = true;
        } else {
            PyErr_Clear();
        }
    }
    ~Buf() {
        if (ok) PyBuffer_Release(&view);
    }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    Py_ssize_t count() const { return view.itemsize ? view.len / view.itemsize : 0; }
    bool one_dim() const { return view.ndim == 1; }
    // numpy int64 on LP64 Linux is 'l'; 'q' is accepted too.
    bool is_i64() const {
        if (!ok || view.itemsize != 8 || !view.format || !one_dim()) return false;
        const char* f = view.format;
        if (*f == '<' || *f == '=' || *f == '@') ++f;
        return (f[0] == 'l' || f[0] == 'q') && f[1] == '\0';
    }
    bool is_bool() const {
        if (!ok || view.itemsize != 1 || !view.format || !one_dim()) return false;
        const char* f = view.format;
        if (*f == '<' || *f == '=' || *f == '@' || *f == '|') ++f;
        return f[0] == '?' && f[1] == '\0';
    }
    std::int64_t* i64() const { return static_cast<std::int64_t*>(view.buf); }
    std::uint8_t* u8() const { return static_cast<std::uint8_t*>(view.buf); }
};

bool is_format(const Buf& b, const char* fmt) {
    if (!b.view.format) return false;
    const char* f = b.view.format;
    if (*f == '<' || *f == '=' || *f == '@' || *f == '|') ++f;
    return std::strcmp(f, fmt) == 0;
}

// An exact Python int (bool included: it indexes and compares like an int) that fits int64.
bool exact_int(PyObject* obj, std::int64_t& out) {
    if (!PyLong_Check(obj)) return false;
    int overflow = 0;
    long long v = PyLong_AsLongLongAndOverflow(obj, &overflow);
    if (overflow || (v == -1 && PyErr_Occurred())) {
        PyErr_Clear();
        return false;
    }
    out = v;
    return true;
}

using Interval = std::pair<std::int64_t, std::int64_t>;

// A list or tuple of 2-item lists/tuples of exact ints.
bool intervals_from(PyObject* obj, std::vector<Interval>& out) {
    if (!PyList_Check(obj) && !PyTuple_Check(obj)) return false;
    PyObject* fast = PySequence_Fast(obj, "");
    if (!fast) {
        PyErr_Clear();
        return false;
    }
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
    out.clear();
    out.reserve(static_cast<std::size_t>(n));
    bool ok = true;
    for (Py_ssize_t i = 0; i < n && ok; ++i) {
        PyObject* item = PySequence_Fast_GET_ITEM(fast, i);
        if ((!PyList_Check(item) && !PyTuple_Check(item)) || PySequence_Size(item) != 2) {
            ok = false;
            break;
        }
        PyObject* a = PyList_Check(item) ? PyList_GET_ITEM(item, 0) : PyTuple_GET_ITEM(item, 0);
        PyObject* b = PyList_Check(item) ? PyList_GET_ITEM(item, 1) : PyTuple_GET_ITEM(item, 1);
        Interval iv;
        if (!exact_int(a, iv.first) || !exact_int(b, iv.second)) ok = false;
        out.push_back(iv);
    }
    Py_DECREF(fast);
    return ok;
}

// windows._interval_prefix(n, intervals) without the prefix: per byte, whether any interval
// (clamped to [0, n)) covers it. `cover` must hold n zero bytes. The reference counts
// covering intervals with a +1/-1 difference array and tests count > 0; every clamped
// interval with a < b adds +1 on exactly [a, b), so that test is the union of the intervals.
void byte_cover(std::int64_t n, const std::vector<Interval>& intervals, std::uint8_t* cover) {
    for (const auto& iv : intervals) {
        const std::int64_t a = std::max<std::int64_t>(0, iv.first);
        const std::int64_t b = std::min<std::int64_t>(n, iv.second);
        if (a < b) std::memset(cover + a, 1, static_cast<std::size_t>(b - a));
    }
}

// windows.WindowSampler._row_mask straight from the intervals: 1 on rows holding any byte
// of the union of the clamped intervals (byte i lies in row i // 2). `mask` must hold
// `rows` zero bytes, rows * 2 >= n.
void row_mask(std::int64_t n, const std::vector<Interval>& intervals, std::uint8_t* mask) {
    for (const auto& iv : intervals) {
        const std::int64_t a = std::max<std::int64_t>(0, iv.first);
        const std::int64_t b = std::min<std::int64_t>(n, iv.second);
        if (a < b) std::memset(mask + (a >> 1), 1, static_cast<std::size_t>(((b - 1) >> 1) - (a >> 1) + 1));
    }
}

}  // namespace

PyObject* ad_code_rows(PyObject*, PyObject* args) {
    PyObject *ranges_obj, *out_obj;
    if (!PyArg_ParseTuple(args, "OO:code_rows", &ranges_obj, &out_obj)) return nullptr;
    std::vector<Interval> ranges;
    if (!intervals_from(ranges_obj, ranges)) Py_RETURN_NONE;
    Buf out(out_obj, true);
    if (!out.is_bool()) Py_RETURN_NONE;
    const std::int64_t rows = out.count();
    // The reference adds +1 at row start // 2 and -1 at end // 2 and tests the running sum
    // > 0: with start // 2 <= end // 2 for every range that is the union of the row ranges
    // [start // 2, end // 2). Python indexes mark (rows + 1 entries) there, where a negative
    // index would wrap: decline anything outside [0, rows] and any reversed range.
    std::vector<Interval> rows_of;
    rows_of.reserve(ranges.size());
    for (const auto& r : ranges) {
        const std::int64_t i = ad::floor_shift_right(r.first, 1);
        const std::int64_t j = ad::floor_shift_right(r.second, 1);
        if (i < 0 || i > rows || j < 0 || j > rows || i > j) Py_RETURN_NONE;
        rows_of.emplace_back(i, j);
    }
    std::uint8_t* o = out.u8();
    std::memset(o, 0, static_cast<std::size_t>(rows));
    for (const auto& r : rows_of) {
        if (r.first < r.second) std::memset(o + r.first, 1, static_cast<std::size_t>(r.second - r.first));
    }
    Py_RETURN_TRUE;
}

// sampler_tables(size, code_rows, excluded, groups, blocked, code, origin, labels, eligible)
//
//   size       len(labels.data) (> 0)
//   code_rows  bool [rows], rows * 2 >= size
//   excluded   merge_intervals(excluded)
//   groups     [merge_intervals(intervals) for each share-test group], >= 1, in group order
//   blocked    int64 [size + 1]   <- _interval_prefix(size, excluded)
//   code       int64 [rows + 1]   <- prefix of code
//   origin     int64 [rows + 1]   <- prefix of code * union(group row masks)
//   labels     None (one group) or a list of int64 [rows + 1], one per group
//                                 <- prefix of code * group row mask
//   eligible   int64 [rows + 1]   <- prefix of code * (1 - union) * (1 - row_blocked)
PyObject* ad_sampler_tables(PyObject*, PyObject* args) {
    PyObject *size_obj, *code_obj, *excluded_obj, *groups_obj, *blocked_obj, *code_out_obj, *origin_obj, *labels_obj,
        *eligible_obj;
    if (!PyArg_ParseTuple(args, "OOOOOOOOO:sampler_tables", &size_obj, &code_obj, &excluded_obj, &groups_obj,
                          &blocked_obj, &code_out_obj, &origin_obj, &labels_obj, &eligible_obj)) {
        return nullptr;
    }
    std::int64_t size;
    if (!exact_int(size_obj, size) || size <= 0) Py_RETURN_NONE;
    Buf code(code_obj, false);
    if (!code.is_bool()) Py_RETURN_NONE;
    const std::int64_t rows = code.count();
    if (rows * 2 < size) Py_RETURN_NONE;
    std::vector<Interval> excluded;
    if (!intervals_from(excluded_obj, excluded)) Py_RETURN_NONE;
    if (!PyList_Check(groups_obj) || PyList_GET_SIZE(groups_obj) < 1) Py_RETURN_NONE;
    const Py_ssize_t ngroups = PyList_GET_SIZE(groups_obj);
    std::vector<std::vector<Interval>> groups(static_cast<std::size_t>(ngroups));
    for (Py_ssize_t g = 0; g < ngroups; ++g) {
        if (!intervals_from(PyList_GET_ITEM(groups_obj, g), groups[static_cast<std::size_t>(g)])) Py_RETURN_NONE;
    }
    Buf blocked(blocked_obj, true), code_out(code_out_obj, true), origin(origin_obj, true),
        eligible(eligible_obj, true);
    if (!blocked.is_i64() || blocked.count() != size + 1 || !code_out.is_i64() || code_out.count() != rows + 1 ||
        !origin.is_i64() || origin.count() != rows + 1 || !eligible.is_i64() || eligible.count() != rows + 1) {
        Py_RETURN_NONE;
    }
    std::vector<std::int64_t*> label_out;
    std::vector<std::unique_ptr<Buf>> label_bufs;
    if (labels_obj != Py_None) {
        if (!PyList_Check(labels_obj) || PyList_GET_SIZE(labels_obj) != ngroups || ngroups < 2) Py_RETURN_NONE;
        for (Py_ssize_t g = 0; g < ngroups; ++g) {
            label_bufs.emplace_back(new Buf(PyList_GET_ITEM(labels_obj, g), true));
            if (!label_bufs.back()->is_i64() || label_bufs.back()->count() != rows + 1) Py_RETURN_NONE;
            label_out.push_back(label_bufs.back()->i64());
        }
    } else if (ngroups != 1) {
        Py_RETURN_NONE;
    }

    const std::uint8_t* c = code.u8();
    std::int64_t* bl = blocked.i64();
    std::int64_t* co = code_out.i64();
    std::int64_t* orr = origin.i64();
    std::int64_t* el = eligible.i64();
    Py_BEGIN_ALLOW_THREADS
    // _blocked: prefix of the excluded byte cover; row_blocked: its per-row maximum.
    std::vector<std::uint8_t> cover(static_cast<std::size_t>(size), 0);
    byte_cover(size, excluded, cover.data());
    bl[0] = 0;
    std::int64_t run = 0;
    for (std::int64_t i = 0; i < size; ++i) bl[i + 1] = (run += cover[static_cast<std::size_t>(i)]);
    std::vector<std::uint8_t> row_blocked(static_cast<std::size_t>(rows), 0);
    row_mask(size, excluded, row_blocked.data());
    // Group row masks, their union and the per-group prefixes.
    std::vector<std::uint8_t> uni(static_cast<std::size_t>(rows), 0), mask;
    for (Py_ssize_t g = 0; g < ngroups; ++g) {
        std::uint8_t* m = uni.data();
        if (!label_out.empty() || ngroups > 1) {
            mask.assign(static_cast<std::size_t>(rows), 0);
            m = mask.data();
        }
        row_mask(size, groups[static_cast<std::size_t>(g)], m);
        if (m != uni.data()) {
            for (std::int64_t r = 0; r < rows; ++r) uni[static_cast<std::size_t>(r)] |= m[r];
        }
        if (!label_out.empty()) {
            std::int64_t* lo = label_out[static_cast<std::size_t>(g)];
            std::int64_t acc = 0;
            lo[0] = 0;
            for (std::int64_t r = 0; r < rows; ++r) lo[r + 1] = (acc += (c[r] && m[r]) ? 1 : 0);
        }
    }
    std::int64_t nc = 0, no = 0, ne = 0;
    co[0] = orr[0] = el[0] = 0;
    for (std::int64_t r = 0; r < rows; ++r) {
        const std::int64_t cr = c[r] ? 1 : 0;
        const std::int64_t u = uni[static_cast<std::size_t>(r)];
        co[r + 1] = (nc += cr);
        orr[r + 1] = (no += cr * u);
        el[r + 1] = (ne += cr * (1 - u) * (1 - row_blocked[static_cast<std::size_t>(r)]));
    }
    Py_END_ALLOW_THREADS
    Py_RETURN_TRUE;
}

PyObject* ad_analysis_spans(const ad::Analysis& analysis) {
    const auto& insts = analysis.instructions;
    const Py_ssize_t n = static_cast<Py_ssize_t>(insts.size());
    PyObject* offs = PyBytes_FromStringAndSize(nullptr, n * 8);
    PyObject* lens = offs ? PyBytes_FromStringAndSize(nullptr, n * 8) : nullptr;
    if (!offs || !lens) {
        Py_XDECREF(offs);
        Py_XDECREF(lens);
        return nullptr;
    }
    auto* o = reinterpret_cast<std::int64_t*>(PyBytes_AS_STRING(offs));
    auto* l = reinterpret_cast<std::int64_t*>(PyBytes_AS_STRING(lens));
    for (Py_ssize_t i = 0; i < n; ++i) {
        o[i] = insts[static_cast<std::size_t>(i)].offset;
        l[i] = insts[static_cast<std::size_t>(i)].length;
    }
    return Py_BuildValue("(NN)", offs, lens);
}

// ---------------------------------------------------------------------------------
// windows.WindowSampler.sample_disjoint, random phase.
//
// The draws are made by calling the very Generator methods the reference calls, with
// the same arguments, in the same order (rng.integers(1, kmax + 1), rng.choice(arange,
// size=k - 1, replace=False), rng.integers(total)), so the stream and every result are
// the reference's; only _pick / _cut / window_ok run in C++. Input checks happen before
// the first draw; once drawing has started the function never declines (an exception
// raised by the generator propagates, as it would from the reference loop).

namespace {

bool call_index(PyObject* result, std::int64_t& out) {
    if (!result) return false;
    PyObject* idx = PyNumber_Index(result);
    Py_DECREF(result);
    if (!idx) return false;
    int overflow = 0;
    long long v = PyLong_AsLongLongAndOverflow(idx, &overflow);
    Py_DECREF(idx);
    if (overflow) {
        PyErr_SetString(PyExc_OverflowError, "sample_disjoint: draw out of int64 range");
        return false;
    }
    if (v == -1 && PyErr_Occurred()) return false;
    out = v;
    return true;
}

struct Prefix {
    const std::int64_t* p = nullptr;
    // WindowSampler._rows(prefix, offset, size) for in-image, non-negative offsets.
    std::int64_t rows(std::int64_t offset, std::int64_t size) const { return p[(offset + size) >> 1] - p[offset >> 1]; }
};

}  // namespace

// disjoint_random_phase(rng, starts, lengths, limit, patience, kmax, wu, align, arange,
//                       code, origin, labels, min_code_frac, window_rows, max_share)
//   -> (windows, no_position, low_code, label_counts) or None (declined before any draw).
//   limit: int, or -1 for no limit. labels: list of int64 prefix arrays in _label_code order.
//   windows: list of lists of (offset, size) int tuples. label_counts: rejections per label.
PyObject* ad_disjoint_random_phase(PyObject*, PyObject* args) {
    PyObject *rng, *starts_obj, *lengths_obj, *arange, *code_obj, *origin_obj, *labels_obj, *frac_obj, *share_obj;
    long long limit, patience, kmax, wu, align, window_rows;
    if (!PyArg_ParseTuple(args, "OOOLLLLLOOOOOLO:disjoint_random_phase", &rng, &starts_obj, &lengths_obj, &limit,
                          &patience, &kmax, &wu, &align, &arange, &code_obj, &origin_obj, &labels_obj, &frac_obj,
                          &window_rows, &share_obj)) {
        return nullptr;
    }
    if (!(PyFloat_CheckExact(frac_obj) || PyLong_CheckExact(frac_obj)) || !PyFloat_CheckExact(share_obj)) {
        Py_RETURN_NONE;
    }
    const double frac = PyFloat_CheckExact(frac_obj) ? PyFloat_AS_DOUBLE(frac_obj) : PyLong_AsDouble(frac_obj);
    if (frac == -1.0 && PyErr_Occurred()) {
        PyErr_Clear();
        Py_RETURN_NONE;
    }
    const double share = PyFloat_AS_DOUBLE(share_obj);
    if (align <= 0 || wu <= 0 || kmax < 1 || patience < 0) Py_RETURN_NONE;
    Buf sb(starts_obj, false), lb(lengths_obj, false), cb(code_obj, false), ob(origin_obj, false);
    if (!sb.is_i64() || !lb.is_i64() || sb.count() != lb.count() || !cb.is_i64() || !ob.is_i64()) Py_RETURN_NONE;
    if (!PyList_Check(labels_obj) || PyList_GET_SIZE(labels_obj) < 1) Py_RETURN_NONE;
    std::vector<std::unique_ptr<Buf>> label_bufs;
    std::vector<Prefix> label_prefix;
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(labels_obj); ++i) {
        label_bufs.emplace_back(new Buf(PyList_GET_ITEM(labels_obj, i), false));
        if (!label_bufs.back()->is_i64() || label_bufs.back()->count() != cb.count()) Py_RETURN_NONE;
        label_prefix.push_back(Prefix{label_bufs.back()->i64()});
    }
    // Every chunk lies inside the unit grid: units * align <= size <= 2 * rows.
    const std::int64_t prefix_len = cb.count();
    if (ob.count() != prefix_len) Py_RETURN_NONE;
    std::vector<std::int64_t> starts(sb.i64(), sb.i64() + sb.count()), lengths(lb.i64(), lb.i64() + lb.count());
    for (std::size_t i = 0; i < starts.size(); ++i) {
        if (starts[i] < 0 || lengths[i] <= 0 || (i && starts[i] < starts[i - 1] + lengths[i - 1]) ||
            (starts[i] + lengths[i]) * align > 2 * (prefix_len - 1)) {
            Py_RETURN_NONE;
        }
    }
    if (kmax > 1 && arange == Py_None) Py_RETURN_NONE;
    const Prefix code{cb.i64()}, origin{ob.i64()};
    const bool many_labels = label_prefix.size() > 1;

    PyObject* integers = PyObject_GetAttrString(rng, "integers");
    PyObject* choice = integers ? PyObject_GetAttrString(rng, "choice") : nullptr;
    PyObject* windows = PyList_New(0);
    if (!integers || !choice || !windows) {
        Py_XDECREF(integers);
        Py_XDECREF(choice);
        Py_XDECREF(windows);
        return nullptr;
    }
    std::int64_t no_position = 0, low_code = 0;
    std::vector<std::int64_t> label_counts(label_prefix.size(), 0);
    std::int64_t fails = 0;
    bool error = false;
    std::vector<std::int64_t> s2, l2, sizes, cuts, weights;
    std::vector<std::pair<std::int64_t, std::int64_t>> chunks;
    while (!error && (limit < 0 || PyList_GET_SIZE(windows) < limit) && fails < patience && !starts.empty()) {
        std::int64_t k;
        if (!call_index(PyObject_CallFunction(integers, "LL", 1LL, kmax + 1), k)) {
            error = true;
            break;
        }
        sizes.clear();
        if (k == 1) {
            sizes.push_back(wu);
        } else {
            PyObject* kwargs = Py_BuildValue("{s:L,s:O}", "size", static_cast<long long>(k - 1), "replace", Py_False);
            PyObject* posargs = kwargs ? PyTuple_Pack(1, arange) : nullptr;
            PyObject* drawn = posargs ? PyObject_Call(choice, posargs, kwargs) : nullptr;
            Py_XDECREF(kwargs);
            Py_XDECREF(posargs);
            PyObject* fast = drawn ? PySequence_Fast(drawn, "choice result") : nullptr;
            Py_XDECREF(drawn);
            if (!fast) {
                error = true;
                break;
            }
            cuts.clear();
            for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(fast); ++i) {
                PyObject* item = PySequence_Fast_GET_ITEM(fast, i);
                Py_INCREF(item);
                std::int64_t v;
                if (!call_index(item, v)) {
                    error = true;
                    break;
                }
                cuts.push_back(v);
            }
            Py_DECREF(fast);
            if (error) break;
            std::sort(cuts.begin(), cuts.end());
            std::int64_t prev = 0;
            for (std::int64_t c : cuts) {
                sizes.push_back(c - prev);
                prev = c;
            }
            sizes.push_back(wu - prev);
        }
        s2 = starts;
        l2 = lengths;
        chunks.clear();
        for (std::int64_t size : sizes) {
            // _pick
            if (s2.empty()) break;
            weights.resize(s2.size());
            std::int64_t total = 0;
            for (std::size_t i = 0; i < s2.size(); ++i) {
                weights[i] = std::max<std::int64_t>(l2[i] - size + 1, 0);
                total += weights[i];
            }
            if (total == 0) break;
            std::int64_t r;
            if (!call_index(PyObject_CallFunction(integers, "L", static_cast<long long>(total)), r)) {
                error = true;
                break;
            }
            // searchsorted(cum, r, side="right"): first i with cum[i] > r
            std::size_t i = 0;
            std::int64_t before = 0;
            while (i < s2.size() && before + weights[i] <= r) before += weights[i++];
            if (i == s2.size()) {
                PyErr_SetString(PyExc_RuntimeError, "sample_disjoint: draw outside the run weights");
                error = true;
                break;
            }
            const std::int64_t pos = s2[i] + r - before;
            // _cut: the run holding pos is the last start <= pos
            std::size_t j = static_cast<std::size_t>(std::upper_bound(s2.begin(), s2.end(), pos) - s2.begin()) - 1;
            const std::int64_t s = s2[j], len = l2[j];
            std::int64_t ns[2], nl[2];
            int m = 0;
            if (pos > s) {
                ns[m] = s;
                nl[m++] = pos - s;
            }
            if (s + len > pos + size) {
                ns[m] = pos + size;
                nl[m++] = s + len - pos - size;
            }
            s2.erase(s2.begin() + static_cast<std::ptrdiff_t>(j));
            l2.erase(l2.begin() + static_cast<std::ptrdiff_t>(j));
            s2.insert(s2.begin() + static_cast<std::ptrdiff_t>(j), ns, ns + m);
            l2.insert(l2.begin() + static_cast<std::ptrdiff_t>(j), nl, nl + m);
            chunks.emplace_back(pos * align, size * align);
        }
        if (error) break;
        if (static_cast<std::int64_t>(chunks.size()) != k) {
            ++no_position;
            ++fails;
            continue;
        }
        // window_ok
        std::int64_t c = 0, o = 0;
        for (const auto& ch : chunks) {
            c += code.rows(ch.first, ch.second);
            o += origin.rows(ch.first, ch.second);
        }
        if (static_cast<double>(c) < frac * static_cast<double>(window_rows)) {
            ++low_code;
            ++fails;
            continue;
        }
        if (c && static_cast<double>(o) > share * static_cast<double>(c)) {
            std::size_t worst = 0;
            if (many_labels) {
                std::int64_t best = -1;
                for (std::size_t li = 0; li < label_prefix.size(); ++li) {
                    std::int64_t sh = 0;
                    for (const auto& ch : chunks) sh += label_prefix[li].rows(ch.first, ch.second);
                    if (sh > best) {  // max() keeps the first of equal shares
                        best = sh;
                        worst = li;
                    }
                }
            }
            ++label_counts[worst];
            ++fails;
            continue;
        }
        fails = 0;
        starts.swap(s2);
        lengths.swap(l2);
        PyObject* win = PyList_New(static_cast<Py_ssize_t>(chunks.size()));
        if (!win) {
            error = true;
            break;
        }
        for (std::size_t i = 0; i < chunks.size(); ++i) {
            PyObject* t = Py_BuildValue("(LL)", static_cast<long long>(chunks[i].first),
                                        static_cast<long long>(chunks[i].second));
            if (!t) {
                error = true;
                break;
            }
            PyList_SET_ITEM(win, static_cast<Py_ssize_t>(i), t);
        }
        if (error || PyList_Append(windows, win) < 0) {
            Py_DECREF(win);
            error = true;
            break;
        }
        Py_DECREF(win);
    }
    Py_DECREF(integers);
    Py_DECREF(choice);
    if (error) {
        Py_DECREF(windows);
        return nullptr;
    }
    PyObject* counts = PyList_New(static_cast<Py_ssize_t>(label_counts.size()));
    if (!counts) {
        Py_DECREF(windows);
        return nullptr;
    }
    for (std::size_t i = 0; i < label_counts.size(); ++i) {
        PyList_SET_ITEM(counts, static_cast<Py_ssize_t>(i), PyLong_FromLongLong(label_counts[i]));
    }
    return Py_BuildValue("(NLLN)", windows, static_cast<long long>(no_position), static_cast<long long>(low_code),
                         counts);
}

// ---------------------------------------------------------------------------------
// labels.instruction_labels / labels._label_arrays bit tables.

// instruction_label_bits(length, big_endian, fixed_mask, fields, ftype_out, fid_out)
//   -> True or None.
//   fields: tuple of (field_type, positions) in source field order (field id = index);
//   ftype_out uint8 [length], fid_out int16 [length]. Fills what instruction_labels'
//   claim loop writes; None whenever that loop (or the coverage check) would raise.
PyObject* ad_instruction_label_bits(PyObject*, PyObject* args) {
    PyObject *fields, *fixed_obj, *ftype_obj, *fid_obj;
    long long length;
    int big;
    if (!PyArg_ParseTuple(args, "LpOOOO:instruction_label_bits", &length, &big, &fixed_obj, &fields, &ftype_obj,
                          &fid_obj)) {
        return nullptr;
    }
    if (length <= 0 || length > 64 || !PyLong_CheckExact(fixed_obj) || !PyTuple_Check(fields)) Py_RETURN_NONE;
    const unsigned long long fixed = PyLong_AsUnsignedLongLong(fixed_obj);
    if (fixed == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
        PyErr_Clear();
        Py_RETURN_NONE;
    }
    Buf ft(ftype_obj, true), fi(fid_obj, true);
    if (!ft.ok || !fi.ok || !ft.one_dim() || !fi.one_dim() || ft.view.itemsize != 1 || fi.view.itemsize != 2 ||
        ft.count() != length || fi.count() != length || !is_format(ft, "B") || !is_format(fi, "h")) {
        Py_RETURN_NONE;
    }
    std::uint8_t* ftype = ft.u8();
    auto* fid = static_cast<std::int16_t*>(fi.view.buf);
    const Py_ssize_t nfields = PyTuple_GET_SIZE(fields);
    if (nfields > 32000) Py_RETURN_NONE;
    std::fill(ftype, ftype + length, std::uint8_t{255});
    std::fill(fid, fid + length, std::int16_t{-1});
    auto claim = [&](std::int64_t logical, std::uint8_t type, std::int16_t ident) {
        if (logical < 0 || logical >= length) return false;
        const std::int64_t parcel = logical >> 4, bit = logical & 15;
        const std::int64_t g = 16 * parcel + (big ? (bit ^ 8) : bit);
        if (g >= length || fid[g] != -1) return false;  // g >= length: numpy would raise IndexError
        ftype[g] = type;
        fid[g] = ident;
        return true;
    };
    for (Py_ssize_t index = 0; index < nfields; ++index) {
        PyObject* item = PyTuple_GET_ITEM(fields, index);
        if (!PyTuple_Check(item) || PyTuple_GET_SIZE(item) != 2) Py_RETURN_NONE;
        std::int64_t type;
        if (!exact_int(PyTuple_GET_ITEM(item, 0), type) || type < 0 || type > 255) Py_RETURN_NONE;
        PyObject* positions = PyTuple_GET_ITEM(item, 1);
        if (!PyTuple_Check(positions) && !PyList_Check(positions)) Py_RETURN_NONE;
        const Py_ssize_t np = PySequence_Fast_GET_SIZE(positions);
        for (Py_ssize_t k = 0; k < np; ++k) {
            std::int64_t logical;
            if (!exact_int(PySequence_Fast_GET_ITEM(positions, k), logical) ||
                !claim(logical, static_cast<std::uint8_t>(type), static_cast<std::int16_t>(index))) {
                Py_RETURN_NONE;
            }
        }
    }
    for (std::int64_t logical = 0; logical < length; ++logical) {
        if ((fixed >> logical) & 1ULL) {
            if (!claim(logical, 0, static_cast<std::int16_t>(nfields))) Py_RETURN_NONE;
        }
    }
    for (std::int64_t g = 0; g < length; ++g) {
        if (fid[g] < 0) Py_RETURN_NONE;
    }
    Py_RETURN_TRUE;
}

// scatter_bit_labels(offsets, codes, tables, ftype_out, fid_out) -> True or None.
//   The bit_labels loop of labels._label_arrays for records already checked there (sorted,
//   even, non-overlapping, inside the image, record size * 8 == table length):
//   for record i, ftype_out[8 * offsets[i] + j] = ftype_table[j] and likewise fid_out.
//   tables: dict code -> (ftype uint8 array, fid int16 array).
PyObject* ad_scatter_bit_labels(PyObject*, PyObject* args) {
    PyObject *offs_obj, *codes_obj, *tables, *ftype_obj, *fid_obj;
    if (!PyArg_ParseTuple(args, "OOO!OO:scatter_bit_labels", &offs_obj, &codes_obj, &PyDict_Type, &tables, &ftype_obj,
                          &fid_obj)) {
        return nullptr;
    }
    Buf ob(offs_obj, false), cb(codes_obj, false), ft(ftype_obj, true), fi(fid_obj, true);
    if (!ob.is_i64() || !cb.is_i64() || ob.count() != cb.count() || !ft.ok || !fi.ok || !ft.one_dim() ||
        !fi.one_dim() || ft.view.itemsize != 1 || fi.view.itemsize != 2 || ft.count() != fi.count() ||
        !is_format(ft, "B") || !is_format(fi, "h")) {
        Py_RETURN_NONE;
    }
    struct Table {
        std::vector<std::uint8_t> ftype;
        std::vector<std::int16_t> fid;
        bool present = false;
    };
    std::vector<Table> by_code;
    PyObject *key, *value;
    Py_ssize_t pos = 0;
    while (PyDict_Next(tables, &pos, &key, &value)) {
        std::int64_t code;
        if (!exact_int(key, code) || code < 0 || code > 4096 || !PyTuple_Check(value) || PyTuple_GET_SIZE(value) != 2) {
            Py_RETURN_NONE;
        }
        Buf tf(PyTuple_GET_ITEM(value, 0), false), ti(PyTuple_GET_ITEM(value, 1), false);
        if (!tf.ok || !ti.ok || !tf.one_dim() || !ti.one_dim() || tf.view.itemsize != 1 || ti.view.itemsize != 2 ||
            tf.count() != ti.count() || !is_format(tf, "B") || !is_format(ti, "h")) {
            Py_RETURN_NONE;
        }
        if (by_code.size() <= static_cast<std::size_t>(code)) by_code.resize(static_cast<std::size_t>(code) + 1);
        Table& t = by_code[static_cast<std::size_t>(code)];
        t.present = true;
        t.ftype.assign(tf.u8(), tf.u8() + tf.count());
        const auto* src = static_cast<const std::int16_t*>(ti.view.buf);
        t.fid.assign(src, src + ti.count());
    }
    const std::int64_t n = ob.count(), bits = ft.count();
    const std::int64_t* offs = ob.i64();
    const std::int64_t* codes = cb.i64();
    // Validate everything before writing anything.
    for (std::int64_t i = 0; i < n; ++i) {
        const std::int64_t c = codes[i];
        if (c < 0 || c >= static_cast<std::int64_t>(by_code.size()) || !by_code[static_cast<std::size_t>(c)].present) {
            Py_RETURN_NONE;
        }
        const std::int64_t len = static_cast<std::int64_t>(by_code[static_cast<std::size_t>(c)].ftype.size());
        if (offs[i] < 0 || offs[i] > bits / 8 || offs[i] * 8 + len > bits) Py_RETURN_NONE;
    }
    std::uint8_t* ftype = ft.u8();
    auto* fid = static_cast<std::int16_t*>(fi.view.buf);
    for (std::int64_t i = 0; i < n; ++i) {
        const Table& t = by_code[static_cast<std::size_t>(codes[i])];
        const std::int64_t b0 = offs[i] * 8;
        std::memcpy(ftype + b0, t.ftype.data(), t.ftype.size());
        std::memcpy(fid + b0, t.fid.data(), t.fid.size() * sizeof(std::int16_t));
    }
    Py_RETURN_TRUE;
}
