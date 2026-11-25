// CPython extension harness.vit._native_metrics: the hot loops of harness.vit.metrics.
//
// Exact-or-decline: every entry point either produces exactly what the numpy reference in
// metrics.py produces, or returns None (the caller then runs the reference code). Arrays come in
// through the buffer protocol (C-contiguous, checked format and itemsize), so no numpy C API.
//
// Floating-point thresholds (field decoding, embedding clustering): the reference compares
// float32 / BLAS results against a threshold. Here each distance is computed in double from the
// same inputs (error ~1e-15 relative); a pair whose value lies within a bound of the reference's
// own rounding error of the threshold is "ambiguous" and its instruction (or window) is handed
// back to the reference code, so the decided comparisons agree with numpy's.
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

constexpr int PARCEL_BITS = 16;
constexpr int MAX_PARCELS = 4;
constexpr int MAX_BITS = 64;
constexpr int NONE = MAX_BITS;
constexpr int TYPES = 5;
constexpr int FIXED = 0;
constexpr int NOT_CODE = 4;
constexpr int KEY = 1 + 2 * MAX_BITS;       // layout key: length, canonical partition, types
constexpr std::int64_t GROUP_LIMIT = std::int64_t(1) << 20;

// ------------------------------------------------------------------------------- buffers

struct Buf {
    Py_buffer view{};
    bool ok = false;
    ~Buf() {
        if (ok) PyBuffer_Release(&view);
    }
};

bool is_int64(const Py_buffer& v) {
    if (v.itemsize != 8 || v.format == nullptr) return false;
    const char* f = v.format;
    if (*f == '<' || *f == '=' || *f == '@') ++f;
    return (std::strcmp(f, "l") == 0 || std::strcmp(f, "q") == 0);
}

bool is_kind(const Py_buffer& v, char kind, Py_ssize_t size) {
    if (v.itemsize != size || v.format == nullptr) return false;
    const char* f = v.format;
    if (*f == '<' || *f == '=' || *f == '@') ++f;
    return f[0] == kind && f[1] == '\0';
}

// Get a C-contiguous buffer; returns false (no exception set) when the object does not fit.
bool get(PyObject* obj, Buf& b, bool writable = false) {
    int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | (writable ? PyBUF_WRITABLE : 0);
    if (PyObject_GetBuffer(obj, &b.view, flags) != 0) {
        PyErr_Clear();
        return false;
    }
    b.ok = true;
    return true;
}

bool get_i64(PyObject* obj, Buf& b, Py_ssize_t n, bool writable = false) {
    return get(obj, b, writable) && is_int64(b.view) && b.view.len == n * 8;
}

const std::int64_t* i64(const Buf& b) { return static_cast<const std::int64_t*>(b.view.buf); }

// --------------------------------------------------------------------------- union-find

struct UF {
    int p[MAX_BITS];
    void reset(int n) {
        for (int i = 0; i < n; ++i) p[i] = i;
    }
    int find(int x) {
        while (p[x] != x) {
            p[x] = p[p[x]];
            x = p[x];
        }
        return x;
    }
    void unite(int a, int b) {      // root = smallest index of the component
        a = find(a);
        b = find(b);
        if (a < b) p[b] = a;
        else if (b < a) p[a] = b;
    }
};

// ------------------------------------------------------------------------- float kernels

// 8 independent accumulators so the compiler vectorizes without reassociation flags.
float sqdist_f(const float* a, const float* b, Py_ssize_t n) {
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    Py_ssize_t c = 0;
    for (; c + 8 <= n; c += 8)
        for (int k = 0; k < 8; ++k) {
            const float d = a[c + k] - b[c + k];
            acc[k] += d * d;
        }
    float s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for (; c < n; ++c) {
        const float d = a[c] - b[c];
        s += d * d;
    }
    return s;
}

inline float sqdist16(const float* a, const float* b) {
    float acc[8];
    for (int k = 0; k < 8; ++k) {
        const float d0 = a[k] - b[k], d1 = a[k + 8] - b[k + 8];
        acc[k] = d0 * d0 + d1 * d1;
    }
    return ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
}

float dot_f(const float* a, const float* b, Py_ssize_t n) {
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    Py_ssize_t c = 0;
    for (; c + 8 <= n; c += 8)
        for (int k = 0; k < 8; ++k) acc[k] += a[c + k] * b[c + k];
    float s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for (; c < n; ++c) s += a[c] * b[c];
    return s;
}

// ------------------------------------------------------------------------- decode_labels

// decode_labels(grouping, w, s, nrows, threshold, lab, amb) -> True or None
//   grouping: float32 B x R x 16 x G (C-contiguous); w, s, nrows: int64 n (one instruction each,
//   as metrics._instruction_rows gives them); lab: int64 n x 64 output; amb: bool n output.
// lab[i] is what metrics' numpy chunk code gives instruction i (component labels of the 64 bits,
// bits past the instruction's rows singletons); amb[i] set means a pair of its bits lies too
// close to the threshold to decide in double, and lab[i] must come from the reference.
PyObject* decode_labels(PyObject*, PyObject* args) {
    PyObject *og, *ow, *os, *on, *olab, *oamb;
    double threshold;
    if (!PyArg_ParseTuple(args, "OOOOdOO", &og, &ow, &os, &on, &threshold, &olab, &oamb))
        return nullptr;
    if (!(threshold > 0.0) || !std::isfinite(threshold)) Py_RETURN_NONE;
    Buf g, w, s, nr, lab, amb;
    if (!get(og, g) || !is_kind(g.view, 'f', 4) || g.view.ndim != 4 ||
        g.view.shape[2] != PARCEL_BITS)
        Py_RETURN_NONE;
    const Py_ssize_t B = g.view.shape[0], R = g.view.shape[1], G = g.view.shape[3];
    if (!get(ow, w) || !is_int64(w.view)) Py_RETURN_NONE;
    const Py_ssize_t n = w.view.len / 8;
    if (!get_i64(os, s, n) || !get_i64(on, nr, n) || !get_i64(olab, lab, n * MAX_BITS, true) ||
        !get(oamb, amb, true) || !is_kind(amb.view, '?', 1) || amb.view.len != n)
        Py_RETURN_NONE;
    const float* gp = static_cast<const float*>(g.view.buf);
    const std::int64_t *wp = i64(w), *sp = i64(s), *np_ = i64(nr);
    for (Py_ssize_t i = 0; i < n; ++i)
        if (wp[i] < 0 || wp[i] >= B || sp[i] < 0 || sp[i] >= R) Py_RETURN_NONE;
    auto* lp = static_cast<std::int64_t*>(lab.view.buf);
    auto* ap = static_cast<bool*>(amb.view.buf);
    const double th2 = threshold * threshold;
    // numpy: d2 = sq_i + sq_j - 2 * dot, all float32 (sums of G = 16 products). Its error is
    // below ~40 * 2^-24 * (sq_i + sq_j); 1e-5 * (sq_i + sq_j) leaves a wide margin.
    const double rel_margin = 1e-5;
    bool bad = false;
    Py_BEGIN_ALLOW_THREADS
    std::vector<double> vec(MAX_BITS * G);
    std::vector<float> vf(MAX_BITS * G);
    double sq[MAX_BITS];
    UF uf;
    for (Py_ssize_t i = 0; i < n && !bad; ++i) {
        const std::int64_t m = std::min<std::int64_t>(np_[i], MAX_PARCELS);
        const int nb = m > 0 ? int(m) * PARCEL_BITS : 0;
        for (int k = 0; k < m; ++k) {
            const Py_ssize_t r = std::min<Py_ssize_t>(sp[i] + k, R - 1);
            const float* src = gp + ((wp[i] * R + r) * PARCEL_BITS) * G;
            for (int b = 0; b < PARCEL_BITS * G; ++b) {
                const double x = src[b];
                if (!std::isfinite(x)) bad = true;
                vec[k * PARCEL_BITS * G + b] = x;
                vf[k * PARCEL_BITS * G + b] = src[b];
            }
        }
        for (int a = 0; a < nb; ++a) {
            double t = 0.0;
            for (Py_ssize_t c = 0; c < G; ++c) t += vec[a * G + c] * vec[a * G + c];
            sq[a] = t;
        }
        uf.reset(MAX_BITS);
        bool ambiguous = false;
        for (int a = 0; a < nb && !ambiguous; ++a) {
            const double* va = &vec[a * G];
            for (int b = a + 1; b < nb; ++b) {
                if (uf.find(a) == uf.find(b)) continue;
                const double margin = rel_margin * (sq[a] + sq[b]) + 1e-300;
                // float32 screen: sum of squared differences, relative error < 1e-6 for G <= 64
                const float d2f = G == 16 ? sqdist16(&vf[a * G], &vf[b * G])
                                          : sqdist_f(&vf[a * G], &vf[b * G], G);
                if (G <= 64 && std::fabs(double(d2f) - th2) > margin + 1e-5 * double(d2f)) {
                    if (double(d2f) < th2) uf.unite(a, b);
                    continue;
                }
                const double* vb = &vec[b * G];
                double d2 = 0.0;
                for (Py_ssize_t c = 0; c < G; ++c) {
                    const double d = va[c] - vb[c];
                    d2 += d * d;
                }
                if (std::fabs(d2 - th2) <= margin) {
                    ambiguous = true;
                    break;
                }
                if (d2 < th2) uf.unite(a, b);
            }
        }
        ap[i] = ambiguous;
        std::int64_t* out = lp + i * MAX_BITS;
        for (int a = 0; a < MAX_BITS; ++a) out[a] = a < nb ? uf.find(a) : a;
    }
    Py_END_ALLOW_THREADS
    if (bad) Py_RETURN_NONE;
    Py_RETURN_TRUE;
}

// --------------------------------------------------------------------- score_instructions

void canon(const std::int64_t* lab, int nb, int* out) {
    for (int i = 0; i < MAX_BITS; ++i) {
        if (i >= nb) {
            out[i] = NONE;
            continue;
        }
        int j = 0;
        while (lab[j] != lab[i]) ++j;
        out[i] = j;
    }
}

void canon_int(const int* lab, int nb, int* out) {
    std::int64_t tmp[MAX_BITS];
    for (int i = 0; i < MAX_BITS; ++i) tmp[i] = lab[i];
    canon(tmp, nb, out);
}

// (tp, pred, true) of one instruction, as metrics._field_scores.
void field_scores(const int* ct, const int* tt, const int* cp, const int* pt, int nb,
                  std::int64_t& tp, std::int64_t& np_, std::int64_t& nt) {
    tp = np_ = nt = 0;
    for (int c = 0; c < nb; ++c) {
        const bool ts = ct[c] == c, ps = cp[c] == c;
        nt += ts;
        np_ += ps;
        if (!ts || tt[c] != pt[c]) continue;
        bool same = true;
        for (int j = 0; j < nb && same; ++j) same = (ct[j] == c) == (cp[j] == c);
        tp += same;
    }
}

struct Votes {
    std::int64_t formats = 0, correct = 0, multi = 0, correct_multi = 0, conflicts = 0;
};

// metrics._votes over items given as (group, true id, pred id); groups are (a, b) pairs.
Votes votes(const std::vector<std::int64_t>& ga, const std::vector<std::int64_t>& gb,
            const std::vector<std::int64_t>& tid, const std::vector<std::int64_t>& pid) {
    Votes v;
    const std::size_t n = ga.size();
    std::vector<std::size_t> order(n);
    for (std::size_t i = 0; i < n; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](std::size_t x, std::size_t y) {
        if (ga[x] != ga[y]) return ga[x] < ga[y];
        return gb[x] < gb[y];
    });
    std::vector<std::int64_t> ts, ps;
    // Most common id, ties -> smallest id; strict = no tie. Returns distinct-id count.
    auto mode = [](std::vector<std::int64_t>& ids, std::int64_t& best, bool& strict) {
        std::sort(ids.begin(), ids.end());
        std::int64_t best_n = 0, distinct = 0;
        strict = true;
        for (std::size_t i = 0; i < ids.size();) {
            std::size_t j = i;
            while (j < ids.size() && ids[j] == ids[i]) ++j;
            const std::int64_t c = std::int64_t(j - i);
            ++distinct;
            if (c > best_n) {
                best_n = c;
                best = ids[i];
                strict = true;
            } else if (c == best_n) {
                strict = false;
            }
            i = j;
        }
        return distinct;
    };
    for (std::size_t i = 0; i < n;) {
        std::size_t j = i;
        ts.clear();
        ps.clear();
        while (j < n && ga[order[j]] == ga[order[i]] && gb[order[j]] == gb[order[i]]) {
            ts.push_back(tid[order[j]]);
            ps.push_back(pid[order[j]]);
            ++j;
        }
        std::int64_t tm = 0, pm = 0;
        bool tstrict, pstrict;
        const std::int64_t distinct = mode(ts, tm, tstrict);
        mode(ps, pm, pstrict);
        const bool correct = pstrict && pm == tm;
        const bool multi = (j - i) >= 2;
        v.formats += 1;
        v.correct += correct;
        v.multi += multi;
        v.correct_multi += correct && multi;
        v.conflicts += distinct - 1;
        i = j;
    }
    return v;
}

PyObject* votes_tuple(const Votes& v) {
    return Py_BuildValue("(LLLLL)", (long long)v.formats, (long long)v.correct,
                         (long long)v.multi, (long long)v.correct_multi, (long long)v.conflicts);
}

// Dense ids of 2n keys (KEY bytes each) in sorted (memcmp) order, as np.unique's inverse.
void key_ids(const std::vector<std::uint8_t>& keys, std::size_t count,
             std::vector<std::int64_t>& ids) {
    std::vector<std::uint32_t> order(count);
    for (std::size_t i = 0; i < count; ++i) order[i] = std::uint32_t(i);
    const std::uint8_t* base = keys.data();
    std::sort(order.begin(), order.end(), [base](std::uint32_t a, std::uint32_t b) {
        return std::memcmp(base + std::size_t(a) * KEY, base + std::size_t(b) * KEY, KEY) < 0;
    });
    ids.assign(count, 0);
    std::int64_t id = -1;
    for (std::size_t i = 0; i < count; ++i) {
        if (i == 0 || std::memcmp(base + std::size_t(order[i - 1]) * KEY,
                                  base + std::size_t(order[i]) * KEY, KEY) != 0)
            ++id;
        ids[order[i]] = id;
    }
}

// score_instructions(ft, fid, pt, pf, w, s, L, klass) -> tuple or None
//   ft, fid, pt, pf: int64 B x R x 16 (true type, true field id, predicted type, predicted
//   field); w, s, L, klass: int64 n, the non-cut true instructions (window, start row, length,
//   instr_class) in score_batch's order.
// Returns ((tp0, tp1), (pred0, pred1), (true0, true1), instr_exact, exact_format,
//          exact_format_fixed_merged, exact_format_by_class), the vote tuples as _votes.
PyObject* score_instructions(PyObject*, PyObject* args) {
    PyObject *oft, *ofid, *opt, *opf, *ow, *os, *oL, *ok;
    if (!PyArg_ParseTuple(args, "OOOOOOOO", &oft, &ofid, &opt, &opf, &ow, &os, &oL, &ok))
        return nullptr;
    Buf ft, fid, pt, pf, w, s, L, kl;
    if (!get(oft, ft) || !is_int64(ft.view) || ft.view.ndim != 3 ||
        ft.view.shape[2] != PARCEL_BITS)
        Py_RETURN_NONE;
    const Py_ssize_t B = ft.view.shape[0], R = ft.view.shape[1];
    const Py_ssize_t cells = B * R * PARCEL_BITS;
    if (!get_i64(ofid, fid, cells) || !get_i64(opt, pt, cells) || !get_i64(opf, pf, cells))
        Py_RETURN_NONE;
    if (!get(ow, w) || !is_int64(w.view)) Py_RETURN_NONE;
    const Py_ssize_t n = w.view.len / 8;
    if (!get_i64(os, s, n) || !get_i64(oL, L, n) || !get_i64(ok, kl, n)) Py_RETURN_NONE;
    if (2 * std::int64_t(n) >= GROUP_LIMIT) Py_RETURN_NONE;
    const std::int64_t *ftp = i64(ft), *fidp = i64(fid), *ptp = i64(pt), *pfp = i64(pf);
    const std::int64_t *wp = i64(w), *sp = i64(s), *Lp = i64(L), *kp = i64(kl);
    for (Py_ssize_t i = 0; i < cells; ++i)
        if (ftp[i] < 0 || ftp[i] >= TYPES || ptp[i] < 0 || ptp[i] >= TYPES) Py_RETURN_NONE;
    for (Py_ssize_t i = 0; i < n; ++i)
        if (wp[i] < 0 || wp[i] >= B || sp[i] < 0 || sp[i] >= R || Lp[i] < 0 || Lp[i] > 255 ||
            kp[i] < 0 || kp[i] >= GROUP_LIMIT)
            Py_RETURN_NONE;

    std::int64_t tp[2] = {0, 0}, npred[2] = {0, 0}, ntrue[2] = {0, 0}, instr_exact = 0;
    std::vector<std::uint8_t> keys[2];
    keys[0].resize(std::size_t(2 * n) * KEY);
    keys[1].resize(std::size_t(2 * n) * KEY);
    Votes vt[3];
    Py_BEGIN_ALLOW_THREADS
    std::int64_t tid[MAX_BITS], pfl[MAX_BITS];
    int tt[MAX_BITS], pty[MAX_BITS], ct[MAX_BITS], cp[MAX_BITS], ptf[MAX_BITS];
    int tmp[MAX_BITS], ct1[MAX_BITS], cp1[MAX_BITS];
    for (Py_ssize_t i = 0; i < n; ++i) {
        const int m = int(std::min<std::int64_t>(Lp[i], MAX_PARCELS));
        const int nb = m * PARCEL_BITS;
        for (int k = 0; k < MAX_PARCELS; ++k) {
            const Py_ssize_t r = std::min<Py_ssize_t>(sp[i] + k, R - 1);
            const Py_ssize_t base = (wp[i] * R + r) * PARCEL_BITS;
            for (int b = 0; b < PARCEL_BITS; ++b) {
                const int j = k * PARCEL_BITS + b;
                if (k < m) {
                    tt[j] = int(ftp[base + b]);
                    tid[j] = fidp[base + b];
                    pty[j] = int(ptp[base + b]);
                    pfl[j] = pfp[base + b];
                } else {
                    tt[j] = NOT_CODE;
                    tid[j] = -1;
                    pty[j] = NOT_CODE;
                    pfl[j] = -1;
                }
            }
        }
        canon(tid, nb, ct);
        canon(pfl, nb, cp);
        // majority predicted type per predicted field (ties -> lowest type)
        int counts[MAX_BITS][TYPES];
        for (int a = 0; a < nb; ++a)
            for (int t = 0; t < TYPES; ++t) counts[a][t] = 0;
        for (int a = 0; a < nb; ++a) counts[cp[a]][pty[a]] += 1;
        for (int a = 0; a < MAX_BITS; ++a) {
            if (a >= nb) {
                ptf[a] = NOT_CODE;
                continue;
            }
            const int* c = counts[cp[a]];
            int best = 0;
            for (int t = 1; t < TYPES; ++t)
                if (c[t] > c[best]) best = t;
            ptf[a] = best;
        }
        for (int v = 0; v < 2; ++v) {
            const int *cT = ct, *cP = cp;
            if (v == 1) {
                for (int a = 0; a < MAX_BITS; ++a) tmp[a] = (a < nb && tt[a] == FIXED) ? -1 : ct[a];
                canon_int(tmp, nb, ct1);
                for (int a = 0; a < MAX_BITS; ++a)
                    tmp[a] = (a < nb && ptf[a] == FIXED) ? -1 : cp[a];
                canon_int(tmp, nb, cp1);
                cT = ct1;
                cP = cp1;
            }
            std::int64_t t, p, nt;
            field_scores(cT, tt, cP, ptf, nb, t, p, nt);
            tp[v] += t;
            npred[v] += p;
            ntrue[v] += nt;
            if (v == 0 && t == nt && p == nt) ++instr_exact;
            std::uint8_t* kt = keys[v].data() + std::size_t(i) * KEY;
            std::uint8_t* kq = keys[v].data() + std::size_t(n + i) * KEY;
            kt[0] = kq[0] = std::uint8_t(Lp[i]);
            for (int a = 0; a < MAX_BITS; ++a) {
                kt[1 + a] = std::uint8_t(cT[a]);
                kt[1 + MAX_BITS + a] = std::uint8_t(tt[a]);
                kq[1 + a] = std::uint8_t(cP[a]);
                kq[1 + MAX_BITS + a] = std::uint8_t(ptf[a]);
            }
        }
    }
    std::vector<std::int64_t> ids, ga(wp, wp + n), gb(n), t_id(n), p_id(n);
    for (int v = 0; v < 2; ++v) {
        key_ids(keys[v], std::size_t(2 * n), ids);
        for (Py_ssize_t i = 0; i < n; ++i) {
            t_id[i] = ids[i];
            p_id[i] = ids[n + i];
        }
        vt[v] = votes(ga, t_id, t_id, p_id);
        if (v == 0) {
            for (Py_ssize_t i = 0; i < n; ++i) gb[i] = kp[i];
            vt[2] = votes(ga, gb, t_id, p_id);
        }
    }
    Py_END_ALLOW_THREADS
    PyObject* f0 = votes_tuple(vt[0]);
    PyObject* f1 = votes_tuple(vt[1]);
    PyObject* f2 = votes_tuple(vt[2]);
    if (!f0 || !f1 || !f2) {
        Py_XDECREF(f0);
        Py_XDECREF(f1);
        Py_XDECREF(f2);
        return nullptr;
    }
    return Py_BuildValue("((LL)(LL)(LL)LNNN)", (long long)tp[0], (long long)tp[1],
                         (long long)npred[0], (long long)npred[1], (long long)ntrue[0],
                         (long long)ntrue[1], (long long)instr_exact, f0, f1, f2);
}

// ------------------------------------------------------------------------------ ari_sum

void dense_ranks(const std::int64_t* x, std::size_t n, std::vector<std::int64_t>& out,
                 std::int64_t& count) {
    std::vector<std::size_t> o(n);
    for (std::size_t i = 0; i < n; ++i) o[i] = i;
    std::sort(o.begin(), o.end(), [x](std::size_t a, std::size_t b) { return x[a] < x[b]; });
    out.assign(n, 0);
    std::int64_t r = -1;
    for (std::size_t i = 0; i < n; ++i) {
        if (i == 0 || x[o[i]] != x[o[i - 1]]) ++r;
        out[o[i]] = r;
    }
    count = r + 1;
}

double c2(double v) { return v * (v - 1) / 2; }

// metrics.adjusted_rand_index for n >= 2 items.
double ari(const std::int64_t* x, const std::int64_t* y, std::size_t n) {
    std::vector<std::int64_t> xi, yi;
    std::int64_t nx, ny;
    dense_ranks(x, n, xi, nx);
    dense_ranks(y, n, yi, ny);
    std::vector<std::int64_t> pair(n), bx(nx, 0), by(ny, 0);
    for (std::size_t i = 0; i < n; ++i) {
        pair[i] = xi[i] * ny + yi[i];
        bx[xi[i]] += 1;
        by[yi[i]] += 1;
    }
    std::sort(pair.begin(), pair.end());
    double index = 0.0, sa = 0.0, sb = 0.0;   // sums of integers: exact in any order
    for (std::size_t i = 0; i < n;) {
        std::size_t j = i;
        while (j < n && pair[j] == pair[i]) ++j;
        index += c2(double(j - i));
        i = j;
    }
    for (auto c : bx) sa += c2(double(c));
    for (auto c : by) sb += c2(double(c));
    const double expected = sa * sb / c2(double(n));
    const double top = (sa + sb) / 2;
    if (top == expected) return 1.0;
    return (index - expected) / (top - expected);
}

// ari_sum(pc, klass, w, b) -> (total, used, skipped): score_batch's ARI loop. pc, klass, w:
// int64 n, per non-cut instruction (w ascending); b windows.
PyObject* ari_sum(PyObject*, PyObject* args) {
    PyObject *opc, *okl, *ow;
    Py_ssize_t b;
    if (!PyArg_ParseTuple(args, "OOOn", &opc, &okl, &ow, &b)) return nullptr;
    Buf pc, kl, w;
    if (!get(ow, w) || !is_int64(w.view)) Py_RETURN_NONE;
    const Py_ssize_t n = w.view.len / 8;
    if (!get_i64(opc, pc, n) || !get_i64(okl, kl, n)) Py_RETURN_NONE;
    const std::int64_t *pp = i64(pc), *kp = i64(kl), *wp = i64(w);
    for (Py_ssize_t i = 0; i < n; ++i)
        if (wp[i] < 0 || wp[i] >= b || (i && wp[i] < wp[i - 1])) Py_RETURN_NONE;
    double total = 0.0;
    long long used = 0, skipped = 0;
    Py_ssize_t lo = 0;
    for (Py_ssize_t win = 0; win < b; ++win) {
        Py_ssize_t hi = lo;
        while (hi < n && wp[hi] == win) ++hi;
        if (hi - lo < 2) {
            ++skipped;
        } else {
            total += ari(pp + lo, kp + lo, std::size_t(hi - lo));
            ++used;
        }
        lo = hi;
    }
    return Py_BuildValue("(dLL)", total, used, skipped);
}

// --------------------------------------------------------------------- threshold_clusters

// cluster_windows(emb, wi, ri, out, min_cos) -> list of windows left to the reference, or None
//   emb: float32 or float64 N x D; wi, ri: int64 N; out: int64 B x R (written for every
//   window not in the returned list). As clusters_from_embeddings with threshold_clusters.
PyObject* cluster_windows(PyObject*, PyObject* args) {
    PyObject *oe, *ow, *orr, *oo;
    double min_cos;
    if (!PyArg_ParseTuple(args, "OOOOd", &oe, &ow, &orr, &oo, &min_cos)) return nullptr;
    if (!std::isfinite(min_cos)) Py_RETURN_NONE;
    Buf e, w, r, o;
    if (!get(oe, e) || e.view.ndim != 2) Py_RETURN_NONE;
    const bool f32 = is_kind(e.view, 'f', 4);
    if (!f32 && !is_kind(e.view, 'd', 8)) Py_RETURN_NONE;
    const Py_ssize_t N = e.view.shape[0], D = e.view.shape[1];
    if (!get_i64(ow, w, N) || !get_i64(orr, r, N) || !get(oo, o, true) || !is_int64(o.view) ||
        o.view.ndim != 2)
        Py_RETURN_NONE;
    const Py_ssize_t B = o.view.shape[0], R = o.view.shape[1];
    const std::int64_t *wp = i64(w), *rp = i64(r);
    for (Py_ssize_t i = 0; i < N; ++i)
        if (wp[i] < 0 || wp[i] >= B || rp[i] < 0 || rp[i] >= R) Py_RETURN_NONE;
    auto* op = static_cast<std::int64_t*>(o.view.buf);
    std::vector<double> z(std::size_t(N) * D);
    for (Py_ssize_t i = 0; i < N * D; ++i) {
        z[i] = f32 ? double(static_cast<const float*>(e.view.buf)[i])
                   : static_cast<const double*>(e.view.buf)[i];
        if (!std::isfinite(z[i])) Py_RETURN_NONE;
    }
    // BLAS dot of unit vectors: error << 1e-12 for any D used here.
    const double margin = 1e-10 + 1e-14 * double(D);
    std::vector<char> leftover(B, 0);
    Py_BEGIN_ALLOW_THREADS
    // windows in order of first appearance; members in order of appearance
    std::vector<std::vector<Py_ssize_t>> members(B);
    for (Py_ssize_t i = 0; i < N; ++i) members[wp[i]].push_back(i);
    std::vector<double> zn;
    std::vector<float> zf;
    std::vector<int> parent;
    // float32 screen of the cosine: |error| < D * 2^-23 for unit vectors (plus their rounding)
    const double screen = 4e-7 * double(D) + 1e-5;
    for (Py_ssize_t win = 0; win < B; ++win) {
        const auto& mem = members[win];
        const std::size_t m = mem.size();
        if (m == 0) continue;
        zn.assign(m * D, 0.0);
        zf.assign(m * D, 0.0f);
        for (std::size_t a = 0; a < m; ++a) {
            const double* src = &z[std::size_t(mem[a]) * D];
            double s = 0.0;
            for (Py_ssize_t c = 0; c < D; ++c) s += src[c] * src[c];
            const double nrm = std::max(std::sqrt(s), 1e-12);
            for (Py_ssize_t c = 0; c < D; ++c) {
                zn[a * D + c] = src[c] / nrm;
                zf[a * D + c] = float(zn[a * D + c]);
            }
        }
        parent.resize(m);
        for (std::size_t a = 0; a < m; ++a) parent[a] = int(a);
        auto find = [&](int x) {
            while (parent[x] != x) {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            return x;
        };
        bool ambiguous = false;
        for (std::size_t a = 0; a < m && !ambiguous; ++a) {
            const double* va = &zn[a * D];
            for (std::size_t b2 = a + 1; b2 < m; ++b2) {
                int ra = find(int(a)), rb = find(int(b2));
                if (ra == rb) continue;
                const double df = dot_f(&zf[a * D], &zf[b2 * D], D);
                if (std::fabs(df - min_cos) > screen) {
                    if (df >= min_cos) {
                        if (ra < rb) parent[rb] = ra;
                        else parent[ra] = rb;
                    }
                    continue;
                }
                const double* vb = &zn[b2 * D];
                double dot = 0.0;
                for (Py_ssize_t c = 0; c < D; ++c) dot += va[c] * vb[c];
                if (std::fabs(dot - min_cos) <= margin) {
                    ambiguous = true;
                    break;
                }
                if (dot >= min_cos) {
                    if (ra < rb) parent[rb] = ra;
                    else parent[ra] = rb;
                }
            }
        }
        if (ambiguous) {
            leftover[win] = 1;
            continue;
        }
        for (std::size_t a = 0; a < m; ++a) op[wp[mem[a]] * R + rp[mem[a]]] = find(int(a));
    }
    Py_END_ALLOW_THREADS
    PyObject* lst = PyList_New(0);
    if (!lst) return nullptr;
    for (Py_ssize_t win = 0; win < B; ++win) {
        if (!leftover[win]) continue;
        PyObject* v = PyLong_FromSsize_t(win);
        if (!v || PyList_Append(lst, v) != 0) {
            Py_XDECREF(v);
            Py_DECREF(lst);
            return nullptr;
        }
        Py_DECREF(v);
    }
    return lst;
}

PyMethodDef methods[] = {
    {"decode_labels", decode_labels, METH_VARARGS,
     "Per-instruction field labels from grouping vectors (see metrics.decode_fields)."},
    {"score_instructions", score_instructions, METH_VARARGS,
     "Instruction-level counts of metrics.score_batch, or None."},
    {"ari_sum", ari_sum, METH_VARARGS, "score_batch's ARI (total, used, skipped), or None."},
    {"cluster_windows", cluster_windows, METH_VARARGS,
     "clusters_from_embeddings with threshold_clusters; returns windows left to Python."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module = {PyModuleDef_HEAD_INIT, "_native_metrics",
                      "Native hot loops of harness.vit.metrics (exact or decline).", -1, methods,
                      nullptr, nullptr, nullptr, nullptr};

}  // namespace

PyMODINIT_FUNC PyInit__native_metrics(void) { return PyModule_Create(&module); }
