// Ordinary mapping generation; see ordinary.hpp. Each function mirrors the Python
// function named in its comment, statement for statement where order matters.
#include "ordinary.hpp"

#include <algorithm>
#include <cstring>
#include <functional>
#include <map>

#if defined(__x86_64__) && defined(__GNUC__)
#include <cpuid.h>
#include <immintrin.h>
#define AD_HAVE_SHANI 1
#endif

namespace ad {

// ---------------------------------------------------------------------------------
// SHA-256 (FIPS 180-4).

namespace {

constexpr std::uint32_t kK[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
};

inline std::uint32_t rotr(std::uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

void compress(std::uint32_t h[8], const unsigned char* block) {
    std::uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (std::uint32_t(block[4 * i]) << 24) | (std::uint32_t(block[4 * i + 1]) << 16) |
               (std::uint32_t(block[4 * i + 2]) << 8) | std::uint32_t(block[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
        std::uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        std::uint32_t ch = (e & f) ^ (~e & g);
        std::uint32_t t1 = hh + S1 + ch + kK[i] + w[i];
        std::uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        std::uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
        std::uint32_t t2 = S0 + mj;
        hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

#ifdef AD_HAVE_SHANI
// The same compression with the x86 SHA extensions (FIPS 180-4 schedule in 4-word groups).
__attribute__((target("sha,ssse3,sse4.1"))) void compress_shani(std::uint32_t h[8], const unsigned char* block) {
    const __m128i kSwap = _mm_set_epi64x(0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL);
    __m128i tmp = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&h[0]));
    __m128i state1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&h[4]));
    tmp = _mm_shuffle_epi32(tmp, 0xB1);           // CDAB
    state1 = _mm_shuffle_epi32(state1, 0x1B);     // EFGH
    __m128i state0 = _mm_alignr_epi8(tmp, state1, 8);   // ABEF
    state1 = _mm_blend_epi16(state1, tmp, 0xF0);         // CDGH
    const __m128i abef = state0, cdgh = state1;
    __m128i w[16];
    for (int t = 0; t < 16; ++t) {
        if (t < 4) {
            w[t] = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 16 * t)), kSwap);
        } else {
            __m128i x = _mm_sha256msg1_epu32(w[t - 4], w[t - 3]);
            x = _mm_add_epi32(x, _mm_alignr_epi8(w[t - 1], w[t - 2], 4));
            w[t] = _mm_sha256msg2_epu32(x, w[t - 1]);
        }
        __m128i msg = _mm_add_epi32(w[t], _mm_loadu_si128(reinterpret_cast<const __m128i*>(&kK[4 * t])));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
    }
    state0 = _mm_add_epi32(state0, abef);
    state1 = _mm_add_epi32(state1, cdgh);
    tmp = _mm_shuffle_epi32(state0, 0x1B);        // FEBA
    state1 = _mm_shuffle_epi32(state1, 0xB1);     // DCHG
    state0 = _mm_blend_epi16(tmp, state1, 0xF0);  // DCBA
    state1 = _mm_alignr_epi8(state1, tmp, 8);     // HGFE
    _mm_storeu_si128(reinterpret_cast<__m128i*>(&h[0]), state0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(&h[4]), state1);
}

bool cpu_has_shani() {
    unsigned a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d)) return false;
    const bool ssse3 = c & (1u << 9), sse41 = c & (1u << 19);
    if (__get_cpuid_max(0, nullptr) < 7) return false;
    __cpuid_count(7, 0, a, b, c, d);
    return ssse3 && sse41 && (b & (1u << 29));
}

using CompressFn = void (*)(std::uint32_t*, const unsigned char*);
const CompressFn kCompress = cpu_has_shani() ? compress_shani : compress;
#else
using CompressFn = void (*)(std::uint32_t*, const unsigned char*);
const CompressFn kCompress = compress;
#endif

}  // namespace

bool sha256_uses_shani() { return kCompress != compress; }

void sha256(const unsigned char* data, std::size_t size, unsigned char out[32]) {
    std::uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                          0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::size_t full = size / 64;
    for (std::size_t i = 0; i < full; ++i) kCompress(h, data + 64 * i);
    unsigned char tail[128];
    std::size_t rest = size - 64 * full;
    std::memcpy(tail, data + 64 * full, rest);
    tail[rest] = 0x80;
    std::size_t total = rest + 1 + 8 <= 64 ? 64 : 128;
    std::memset(tail + rest + 1, 0, total - rest - 1);
    std::uint64_t bits = static_cast<std::uint64_t>(size) * 8;
    for (int i = 0; i < 8; ++i) tail[total - 1 - i] = static_cast<unsigned char>(bits >> (8 * i));
    kCompress(h, tail);
    if (total == 128) kCompress(h, tail + 64);
    for (int i = 0; i < 8; ++i) {
        out[4 * i] = static_cast<unsigned char>(h[i] >> 24);
        out[4 * i + 1] = static_cast<unsigned char>(h[i] >> 16);
        out[4 * i + 2] = static_cast<unsigned char>(h[i] >> 8);
        out[4 * i + 3] = static_cast<unsigned char>(h[i]);
    }
}

// ---------------------------------------------------------------------------------
// rng.SeedStream

SeedStream::SeedStream(const std::string& seed_decimal, const std::string& label)
    : prefix_("ad-scrambler-v2:" + seed_decimal + ":" + label + ":"), message_(prefix_) {}

std::uint64_t SeedStream::next64() {
    // A digest is 32 bytes and draws take 8, so the buffer is refilled exactly when empty.
    if (pos_ >= 32) {
        char digits[24];
        int n = 0;
        std::uint64_t c = counter_;
        do {
            digits[n++] = static_cast<char>('0' + c % 10);
            c /= 10;
        } while (c);
        message_.resize(prefix_.size());
        while (n) message_.push_back(digits[--n]);
        sha256(reinterpret_cast<const unsigned char*>(message_.data()), message_.size(), buffer_);
        ++counter_;
        pos_ = 0;
    }
    std::uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v = (v << 8) | buffer_[pos_ + i];
    pos_ += 8;
    return v;
}

std::uint64_t SeedStream::randbelow(std::uint64_t n) {
    if (n <= 1) return 0;
    unsigned __int128 two64 = static_cast<unsigned __int128>(1) << 64;
    unsigned __int128 limit = (two64 / n) * n;
    while (true) {
        std::uint64_t v = next64();
        if (static_cast<unsigned __int128>(v) < limit) return v % n;
    }
}

// ---------------------------------------------------------------------------------
// mapping._build_unit / functions.build_value / functions.build_bits

bool ordinary_units(const OrdinaryTables& t, const std::string& seed, std::vector<UnitResult>& out) {
    if (!t.units_ok) return false;
    out.clear();
    out.reserve(t.units.size());
    for (const OrdinaryUnitDef& def : t.units) {
        UnitResult r;
        const int width = def.width;
        if (width < 1 || width > 62) return false;
        if (def.mode == UnitMode::Quadrant) {
            SeedStream s(seed, "v2:quadrant");
            std::vector<std::int64_t> v{0, 1, 2};
            s.shuffle(v);
            v.push_back(3);
            r.table = std::move(v);
            out.push_back(std::move(r));
            continue;
        }
        SeedStream fn_stream(seed, def.function_label);
        SeedStream params(seed, def.params_label);
        if (def.mode == UnitMode::Bits) {
            r.bits = true;
            r.function = static_cast<int>(fn_stream.randbelow(t.bit_functions.size()));
            switch (t.bit_functions[static_cast<std::size_t>(r.function)]) {
                case BitFn::Permute: {
                    std::vector<std::int64_t> o(static_cast<std::size_t>(width));
                    for (int i = 0; i < width; ++i) o[static_cast<std::size_t>(i)] = i;
                    params.shuffle(o);
                    r.order = std::move(o);
                    r.mask = 0;
                    break;
                }
                case BitFn::Reverse:
                    for (int i = width - 1; i >= 0; --i) r.order.push_back(i);
                    r.mask = 0;
                    break;
                case BitFn::Xor:
                    for (int i = 0; i < width; ++i) r.order.push_back(i);
                    r.mask = 1 + params.randbelow((std::uint64_t{1} << width) - 1);
                    break;
            }
        } else {
            r.function = static_cast<int>(fn_stream.randbelow(t.value_functions.size()));
            const std::int64_t size = std::int64_t{1} << width;
            switch (t.value_functions[static_cast<std::size_t>(r.function)]) {
                case ValueFn::Xor:
                    r.k = 1 + static_cast<std::int64_t>(params.randbelow(static_cast<std::uint64_t>(size - 1)));
                    for (std::int64_t v = 0; v < size; ++v) r.table.push_back(v ^ r.k);
                    break;
                case ValueFn::Add:
                    r.k = 1 + static_cast<std::int64_t>(params.randbelow(static_cast<std::uint64_t>(size - 1)));
                    for (std::int64_t v = 0; v < size; ++v) r.table.push_back((v + r.k) % size);
                    break;
                case ValueFn::Permute: {
                    std::vector<std::int64_t> v(static_cast<std::size_t>(size));
                    for (std::int64_t i = 0; i < size; ++i) v[static_cast<std::size_t>(i)] = i;
                    params.shuffle(v);
                    r.table = std::move(v);
                    break;
                }
            }
        }
        out.push_back(std::move(r));
    }
    return true;
}

// ---------------------------------------------------------------------------------
// layout.format_bit_maps and its helpers

namespace {

using BitMap = std::vector<int>;
using Blocks = std::vector<std::pair<int, int>>;

const Blocks* blocks_of(const OrdinaryTables& t, int length) {
    for (const auto& entry : t.global_blocks) {
        if (entry.first == length) return &entry.second;
    }
    return nullptr;
}

// layout._block_bit_map
BitMap block_bit_map(const OrdinaryTables& t, int length, const Blocks& blocks, const std::vector<int>& order) {
    BitMap map(static_cast<std::size_t>(length));
    for (int i = 0; i < length; ++i) map[static_cast<std::size_t>(i)] = i;
    int start = t.length_prefix;
    for (int index : order) {
        auto [lo, hi] = blocks[static_cast<std::size_t>(index)];
        for (int off = 0; off <= hi - lo; ++off) map[static_cast<std::size_t>(lo + off)] = start + off;
        start += hi - lo + 1;
    }
    return map;
}

bool valid_blocks(int length, const Blocks& blocks) {
    for (auto [lo, hi] : blocks) {
        if (lo < 0 || hi < lo || hi >= length) return false;
    }
    return true;
}

// layout._global_orders: the seed-independent pool (cached) rotated by the seed's draw.
struct Rotation {
    const std::vector<std::vector<int>>* pool = nullptr;
    std::size_t first = 0;
    std::size_t size() const { return pool->size(); }
    const std::vector<int>& operator[](std::size_t i) const { return (*pool)[(first + i) % pool->size()]; }
};

bool global_orders(OrdinaryTables& t, const std::string& seed, int length, Rotation& out) {
    const Blocks* blocks = blocks_of(t, length);
    if (!blocks || !valid_blocks(length, *blocks)) return false;
    const std::vector<std::vector<int>>* pool = nullptr;
    for (const auto& entry : t.order_pools) {
        if (entry.first == length) pool = &entry.second;
    }
    if (!pool) {
        if (blocks->size() > 9) return false;   // keep the enumeration bounded
        std::vector<std::vector<int>> orders, moving;
        std::vector<int> order(blocks->size());
        for (std::size_t i = 0; i < order.size(); ++i) order[i] = static_cast<int>(i);
        do {
            orders.push_back(order);
            BitMap map = block_bit_map(t, length, *blocks, order);
            bool all_moved = true;
            for (auto [lo, hi] : *blocks) {
                (void)hi;
                if (map[static_cast<std::size_t>(lo)] == lo) all_moved = false;
            }
            if (all_moved) moving.push_back(order);
        } while (std::next_permutation(order.begin(), order.end()));
        t.order_pools.emplace_back(length, moving.empty() ? orders : moving);
        pool = &t.order_pools.back().second;
    }
    SeedStream s(seed, "v2:global-block:" + std::to_string(length));
    out.pool = pool;
    out.first = static_cast<std::size_t>(s.randbelow(pool->size()));
    return true;
}

// Per-call state of the level 3 search: per (format, field) seed-shuffled starts.
struct PerFormat {
    OrdinaryTables& t;
    const Isa& isa;
    const std::string& seed;
    std::map<std::pair<int, int>, std::vector<int>> starts;
    bool failed = false;

    const std::vector<int>& starts_of(int f, int i, int length) {
        auto key = std::make_pair(f, i);
        auto it = starts.find(key);
        if (it != starts.end()) return it->second;
        const SourceFormat& src = isa.formats[static_cast<std::size_t>(f)];
        const SourceField& fs = src.fields[static_cast<std::size_t>(i)];
        std::vector<int> v;
        for (int s = 0; s < length - fs.width() + 1; ++s) v.push_back(s);
        SeedStream stream(seed, "v2:per-format-start:" + src.name + ":" + fs.name);
        stream.shuffle(v);
        return starts.emplace(key, std::move(v)).first->second;
    }

    // layout._format_candidates, lazily: cb(candidate) returning true stops the search.
    bool candidates(int f, const BitMap& base, const std::function<bool(const BitMap&)>& cb) {
        const SourceFormat& src = isa.formats[static_cast<std::size_t>(f)];
        const int length = src.length_bits;
        const auto& pins = t.pinned[static_cast<std::size_t>(f)];
        std::vector<int> assigned(static_cast<std::size_t>(length), -1);
        std::uint64_t used = 0;
        std::vector<int> movable, numeric;
        for (std::size_t i = 0; i < src.fields.size(); ++i) {
            const SourceField& fs = src.fields[i];
            if (pins[i]) {
                for (int pos : fs.positions) {
                    assigned[static_cast<std::size_t>(pos)] = base[static_cast<std::size_t>(pos)];
                    used |= std::uint64_t{1} << base[static_cast<std::size_t>(pos)];
                }
            } else if (fs.kind != FieldKind::Immediate) {
                movable.push_back(static_cast<int>(i));
            } else {
                numeric.push_back(static_cast<int>(i));
            }
        }
        std::stable_sort(movable.begin(), movable.end(), [&](int a, int b) {
            const SourceField& fa = src.fields[static_cast<std::size_t>(a)];
            const SourceField& fb = src.fields[static_cast<std::size_t>(b)];
            if (fa.width() != fb.width()) return fa.width() > fb.width();
            return fa.name < fb.name;
        });
        for (int i : movable) starts_of(f, i, length);
        bool saw_base = false, moved_any = false;

        std::function<bool(std::size_t, std::uint64_t)> place = [&](std::size_t index, std::uint64_t taken) -> bool {
            if (failed) return false;
            if (index == movable.size()) {
                // complete(): numeric fields fill the free bits ascending.
                BitMap result = assigned;
                int bit = 0;
                for (int i : numeric) {
                    for (int pos : src.fields[static_cast<std::size_t>(i)].positions) {
                        while (bit < length && (taken >> bit & 1)) ++bit;
                        if (bit >= length) {
                            failed = true;
                            return false;
                        }
                        result[static_cast<std::size_t>(pos)] = bit++;
                    }
                }
                for (int v : result) {
                    if (v < 0) {
                        failed = true;
                        return false;
                    }
                }
                if (result == base) {
                    saw_base = true;
                    return false;
                }
                moved_any = true;
                return cb(result);
            }
            const int i = movable[index];
            const SourceField& fs = src.fields[static_cast<std::size_t>(i)];
            const std::uint64_t run = (std::uint64_t{1} << fs.width()) - 1;
            for (int start : starts[{f, i}]) {
                if (taken & (run << start)) continue;
                for (int k = 0; k < fs.width(); ++k) {
                    assigned[static_cast<std::size_t>(fs.positions[static_cast<std::size_t>(k)])] = start + k;
                }
                if (place(index + 1, taken | (run << start))) return true;
                if (failed) return false;
            }
            return false;
        };
        if (place(0, used)) return true;
        if (failed) return false;
        if (saw_base && !moved_any) return cb(base);
        return false;
    }
};

// layout._distinct_from_r
bool distinct_from_r(const OrdinaryTables& t, const Isa& isa, int f, const std::vector<BitMap>& chosen,
                     const std::vector<char>& have) {
    if (!t.has_distinct[static_cast<std::size_t>(f)]) return true;
    if (t.r_format < 0 || !have[static_cast<std::size_t>(t.r_format)]) return false;
    const BitMap& mine = chosen[static_cast<std::size_t>(f)];
    const BitMap& r = chosen[static_cast<std::size_t>(t.r_format)];
    for (int i : t.distinct_from_r[static_cast<std::size_t>(f)]) {
        for (int pos : isa.formats[static_cast<std::size_t>(f)].fields[static_cast<std::size_t>(i)].positions) {
            if (mine[static_cast<std::size_t>(pos)] != r[static_cast<std::size_t>(pos)]) return true;
        }
    }
    return false;
}

// layout._per_format_maps
bool per_format_maps(OrdinaryTables& t, const Isa& isa, const std::string& seed, int length,
                     std::vector<BitMap>& maps) {
    std::vector<int> fids;
    for (std::size_t f = 0; f < isa.formats.size(); ++f) {
        if (isa.formats[f].length_bits == length) fids.push_back(static_cast<int>(f));
    }
    Rotation orders;
    if (!global_orders(t, seed, length, orders)) return false;
    const Blocks& blocks = *blocks_of(t, length);
    PerFormat pf{t, isa, seed, {}, false};
    for (std::size_t o = 0; o < orders.size(); ++o) {
        const std::vector<int>& order = orders[o];
        BitMap base = block_bit_map(t, length, blocks, order);
        std::vector<BitMap> chosen(isa.formats.size());
        std::vector<char> have(isa.formats.size(), 0);
        std::function<bool(std::size_t)> search = [&](std::size_t index) -> bool {
            if (index == fids.size()) return true;
            const int f = fids[index];
            bool ok = pf.candidates(f, base, [&](const BitMap& candidate) {
                chosen[static_cast<std::size_t>(f)] = candidate;
                have[static_cast<std::size_t>(f)] = 1;
                return distinct_from_r(t, isa, f, chosen, have) && search(index + 1);
            });
            if (!ok) have[static_cast<std::size_t>(f)] = 0;
            return ok;
        };
        if (search(0)) {
            for (int f : fids) maps[static_cast<std::size_t>(f)] = chosen[static_cast<std::size_t>(f)];
            return true;
        }
        if (pf.failed) return false;
    }
    return false;
}

// layout._noncontiguous
bool noncontiguous(const std::vector<int>& positions) {
    if (positions.size() <= 1) return false;
    std::vector<int> s = positions;
    std::sort(s.begin(), s.end());
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (s[i] != s[0] + static_cast<int>(i)) return true;
    }
    return false;
}

// itertools.combinations(pool, width), lexicographic by index; cb returning true stops.
bool combinations(const std::vector<int>& pool, int width, const std::function<bool(const std::vector<int>&)>& cb) {
    const int n = static_cast<int>(pool.size());
    if (width > n) return false;
    std::vector<int> idx(static_cast<std::size_t>(width));
    for (int i = 0; i < width; ++i) idx[static_cast<std::size_t>(i)] = i;
    std::vector<int> vec(static_cast<std::size_t>(width));
    while (true) {
        for (int i = 0; i < width; ++i) vec[static_cast<std::size_t>(i)] = pool[static_cast<std::size_t>(idx[static_cast<std::size_t>(i)])];
        if (cb(vec)) return true;
        int i = width - 1;
        while (i >= 0 && idx[static_cast<std::size_t>(i)] == i + n - width) --i;
        if (i < 0) return false;
        ++idx[static_cast<std::size_t>(i)];
        for (int j = i + 1; j < width; ++j) idx[static_cast<std::size_t>(j)] = idx[static_cast<std::size_t>(j - 1)] + 1;
    }
}

// layout.scatter_positions with reserved (0, 1). fields/pins are indexed by source field
// index (LENGTH_FIELD excluded by the caller: has_field false).
bool scatter_positions(const Isa& isa, const std::string& seed, int f, int length, int length_field,
                       const std::vector<std::vector<int>>& fields, const std::vector<char>& is_pin,
                       const std::vector<std::vector<int>>& pins, std::vector<std::vector<int>>& chosen) {
    const SourceFormat& src = isa.formats[static_cast<std::size_t>(f)];
    const std::size_t nf = src.fields.size();
    chosen.assign(nf, {});
    std::vector<char> has(nf, 0);
    std::uint64_t used = 0b11;
    for (std::size_t i = 0; i < nf; ++i) {
        if (!is_pin[i]) continue;
        std::uint64_t mask = 0;
        for (int b : pins[i]) mask |= std::uint64_t{1} << b;
        if ((used & mask) || pins[i].size() != fields[i].size()) return false;
        used |= mask;
        chosen[i] = pins[i];
        has[i] = 1;
    }
    std::vector<int> available;
    for (int b = 0; b < length; ++b) {
        if (b != 0 && b != 1) available.push_back(b);
    }
    SeedStream stream(seed, "v2:scatter:" + src.name);
    stream.shuffle(available);
    std::vector<int> names;
    for (std::size_t i = 0; i < nf; ++i) {
        if (static_cast<int>(i) == length_field || is_pin[i]) continue;
        if (src.fields[i].kind == FieldKind::Immediate) continue;
        names.push_back(static_cast<int>(i));
    }
    std::stable_sort(names.begin(), names.end(), [&](int a, int b) {
        std::size_t wa = fields[static_cast<std::size_t>(a)].size(), wb = fields[static_cast<std::size_t>(b)].size();
        if (wa != wb) return wa > wb;
        return src.fields[static_cast<std::size_t>(a)].name < src.fields[static_cast<std::size_t>(b)].name;
    });
    std::function<bool(std::size_t, std::uint64_t)> search = [&](std::size_t index, std::uint64_t taken) -> bool {
        if (index == names.size()) return true;
        const int i = names[index];
        const int width = static_cast<int>(fields[static_cast<std::size_t>(i)].size());
        std::vector<int> free;
        for (int b : available) {
            if (!(taken >> b & 1)) free.push_back(b);
        }
        bool ok = combinations(free, width, [&](const std::vector<int>& vector) {
            if (width > 1 && !noncontiguous(vector)) return false;
            chosen[static_cast<std::size_t>(i)] = vector;
            has[static_cast<std::size_t>(i)] = 1;
            std::uint64_t bits = 0;
            for (int b : vector) bits |= std::uint64_t{1} << b;
            return search(index + 1, taken | bits);
        });
        if (!ok) has[static_cast<std::size_t>(i)] = 0;
        return ok;
    };
    if (!search(0, used)) return false;
    std::uint64_t taken = 0;
    for (std::size_t i = 0; i < nf; ++i) {
        if (has[i]) {
            for (int b : chosen[i]) taken |= std::uint64_t{1} << b;
        }
    }
    std::vector<int> free;
    for (int b : available) {
        if (!(taken >> b & 1)) free.push_back(b);
    }
    std::size_t next = 0;
    for (std::size_t i = 0; i < nf; ++i) {
        if (static_cast<int>(i) == length_field || has[i]) continue;
        std::vector<int> v;
        for (std::size_t k = 0; k < fields[i].size(); ++k) {
            if (next >= free.size()) return false;
            v.push_back(free[next++]);
        }
        chosen[i] = v;
        has[i] = 1;
    }
    return true;
}

// layout._scatter_format_maps
bool scatter_format_maps(const OrdinaryTables& t, const Isa& isa, const std::string& seed, std::vector<BitMap>& maps) {
    std::map<int, std::vector<int>> dispatch;
    for (const auto& entry : t.global_blocks) {
        const int length = entry.first;
        std::vector<int> free;
        for (int b = 2; b < length; ++b) free.push_back(b);
        std::vector<int> interleave;
        for (std::size_t i = 0; i < free.size(); i += 2) interleave.push_back(free[i]);
        for (std::size_t i = 1; i < free.size(); i += 2) interleave.push_back(free[i]);
        std::vector<int> reversed(interleave.rbegin(), interleave.rend());
        std::vector<std::vector<int>> candidates;
        for (const auto* order : {&interleave, &reversed}) {
            for (std::size_t start = 0; start < order->size(); ++start) {
                std::vector<int> c{0, 1};
                for (std::size_t k = start; k < order->size(); ++k) c.push_back((*order)[k]);
                for (std::size_t k = 0; k < start; ++k) c.push_back((*order)[k]);
                candidates.push_back(c);
            }
        }
        std::vector<std::vector<int>> pinned_vectors;
        for (std::size_t f = 0; f < isa.formats.size(); ++f) {
            const SourceFormat& src = isa.formats[f];
            if (src.length_bits != length) continue;
            for (std::size_t i = 0; i < src.fields.size(); ++i) {
                const SourceField& fs = src.fields[i];
                if (!t.pinned[f][i] || static_cast<int>(i) == t.length_field[f] || fs.positions.size() <= 1) continue;
                std::vector<int> v;
                for (int bit : fs.positions) v.push_back(maps[f][static_cast<std::size_t>(bit)]);
                pinned_vectors.push_back(v);
            }
        }
        SeedStream stream(seed, "v2:scatter-dispatch:" + std::to_string(length));
        stream.shuffle(candidates);
        bool found = false;
        for (const auto& permutation : candidates) {
            bool all = true;
            for (const auto& vector : pinned_vectors) {
                std::vector<int> moved;
                for (int bit : vector) {
                    if (bit < 0 || static_cast<std::size_t>(bit) >= permutation.size()) return false;
                    moved.push_back(permutation[static_cast<std::size_t>(bit)]);
                }
                if (!noncontiguous(moved)) {
                    all = false;
                    break;
                }
            }
            if (all) {
                dispatch[length] = permutation;
                found = true;
                break;
            }
        }
        if (!found) return false;
    }
    std::vector<BitMap> result(isa.formats.size());
    for (std::size_t f = 0; f < isa.formats.size(); ++f) {
        const SourceFormat& src = isa.formats[f];
        auto it = dispatch.find(src.length_bits);
        if (it == dispatch.end()) return false;
        const std::size_t nf = src.fields.size();
        const int lf = t.length_field[f];
        std::vector<std::vector<int>> fields(nf), pins(nf);
        std::vector<char> is_pin(nf, 0);
        for (std::size_t i = 0; i < nf; ++i) {
            if (static_cast<int>(i) == lf) continue;
            for (int bit : src.fields[i].positions) fields[i].push_back(maps[f][static_cast<std::size_t>(bit)]);
        }
        for (std::size_t i = 0; i < nf; ++i) {
            if (!t.pinned[f][i] || static_cast<int>(i) == lf) continue;
            is_pin[i] = 1;
            for (int b : fields[i]) pins[i].push_back(it->second[static_cast<std::size_t>(b)]);
        }
        std::vector<std::vector<int>> placed;
        if (!scatter_positions(isa, seed, static_cast<int>(f), src.length_bits, lf, fields, is_pin, pins, placed)) {
            return false;
        }
        BitMap bit_map(static_cast<std::size_t>(src.length_bits));
        for (int b = 0; b < src.length_bits; ++b) bit_map[static_cast<std::size_t>(b)] = b;
        for (std::size_t i = 0; i < nf; ++i) {
            if (static_cast<int>(i) == lf) continue;
            const auto& pos = src.fields[i].positions;
            for (std::size_t k = 0; k < pos.size(); ++k) bit_map[static_cast<std::size_t>(pos[k])] = placed[i][k];
        }
        result[f] = bit_map;
    }
    maps = std::move(result);
    return true;
}

}  // namespace

bool ordinary_bit_maps(OrdinaryTables& t, const Isa& isa, bool global_move, bool per_format_move, bool scatter,
                       const std::string& seed, std::vector<std::vector<int>>& out) {
    if (!t.maps_ok) return false;
    if ((per_format_move && !global_move) || (scatter && !per_format_move)) return false;
    if (per_format_move && !t.per_format_ok) return false;
    std::vector<int> lengths;
    for (const auto& fmt : isa.formats) lengths.push_back(fmt.length_bits);
    std::sort(lengths.begin(), lengths.end());
    lengths.erase(std::unique(lengths.begin(), lengths.end()), lengths.end());
    std::vector<BitMap> maps(isa.formats.size());
    for (int length : lengths) {
        if (length <= 2 || length > 63) return false;
        if (per_format_move) {
            if (!per_format_maps(t, isa, seed, length, maps)) return false;
            continue;
        }
        BitMap bit_map(static_cast<std::size_t>(length));
        if (global_move) {
            Rotation orders;
            if (!global_orders(t, seed, length, orders)) return false;
            bit_map = block_bit_map(t, length, *blocks_of(t, length), orders[0]);
        } else {
            for (int b = 0; b < length; ++b) bit_map[static_cast<std::size_t>(b)] = b;
        }
        for (std::size_t f = 0; f < isa.formats.size(); ++f) {
            if (isa.formats[f].length_bits == length) maps[f] = bit_map;
        }
    }
    if (scatter && !scatter_format_maps(t, isa, seed, maps)) return false;
    out = std::move(maps);
    return true;
}

// ---------------------------------------------------------------------------------
// layout.validate_layouts / length_codes / compile_patterns

namespace {

// layout._validate_layout for one format (exact ints already guaranteed).
bool validate_layout(const SourceFormat& src, const LayoutIn& layout) {
    const std::int64_t length = layout.length_bits;
    if (length != src.length_bits || length <= 0 || length > 62) return false;
    const std::int64_t full = (std::int64_t{1} << length) - 1;
    if (layout.fixed_mask < 0 || (layout.fixed_mask & ~full) || layout.fixed_value < 0 ||
        (layout.fixed_value & ~layout.fixed_mask)) {
        return false;
    }
    if (layout.fields.size() != src.fields.size()) return false;
    std::int64_t used = layout.fixed_mask;
    for (std::size_t i = 0; i < src.fields.size(); ++i) {
        const SourceField& fs = src.fields[i];
        const PlacementIn& fp = layout.fields[i];
        const std::int64_t width = fs.width();
        if (fp.width != width || static_cast<std::int64_t>(fp.positions.size()) != width) return false;
        std::int64_t bits = 0;
        for (std::int64_t pos : fp.positions) {
            if (pos < 0 || pos >= length) return false;
            if (bits >> pos & 1) return false;
            bits |= std::int64_t{1} << pos;
        }
        if (bits & used) return false;
        used |= bits;
        if (fp.mask < 0 || width >= 63 || fp.mask >= (std::int64_t{1} << width)) return false;
        const std::int64_t domain = fs.kind == FieldKind::Register
                                        ? static_cast<std::int64_t>(fs.register_domain.size())
                                        : (std::int64_t{1} << width);
        if (!fp.codebook.empty()) {
            if (fs.kind == FieldKind::Immediate) return false;
            if (static_cast<std::int64_t>(fp.codebook.size()) != domain) return false;
            std::vector<std::int64_t> sorted = fp.codebook;
            for (std::int64_t code : sorted) {
                if (code < 0 || code >= (std::int64_t{1} << width)) return false;
            }
            std::sort(sorted.begin(), sorted.end());
            if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) return false;
        } else if (domain > (std::int64_t{1} << width)) {
            return false;
        }
    }
    return used == full;
}

bool same_placement(const PlacementIn& a, const PlacementIn& b) {
    return a.width == b.width && a.positions == b.positions && a.mask == b.mask && a.codebook == b.codebook;
}

std::uint64_t placement_bits(const PlacementIn& fp) {
    std::uint64_t bits = 0;
    for (std::int64_t pos : fp.positions) bits |= std::uint64_t{1} << pos;
    return bits;
}

// layout.scatter_field
bool scatter_field(const PlacementIn& fp, std::int64_t encoded, std::uint64_t& word) {
    const std::int64_t domain = fp.codebook.empty() ? (std::int64_t{1} << fp.width)
                                                    : static_cast<std::int64_t>(fp.codebook.size());
    if (encoded < 0 || encoded >= domain) return false;
    std::int64_t stored;
    if (!fp.codebook.empty()) {
        stored = fp.codebook[static_cast<std::size_t>(encoded)];
        if (stored < 0) return false;
    } else {
        stored = encoded;
    }
    stored ^= fp.mask;
    word = 0;
    for (std::size_t i = 0; i < fp.positions.size(); ++i) {
        if (stored >> i & 1) word |= std::uint64_t{1} << fp.positions[i];
    }
    return true;
}

bool overlaps(const Cube& a, const Cube& b) { return !((a.second ^ b.second) & a.first & b.first); }

// layout._subtract_all
void subtract_all(std::vector<Cube>& cubes, const Cube& cut) {
    std::vector<Cube> out;
    out.reserve(cubes.size() + 4);
    for (const Cube& cube : cubes) {
        if (!overlaps(cube, cut)) {
            out.push_back(cube);
            continue;
        }
        std::uint64_t mask = cube.first, value = cube.second;
        std::uint64_t free = cut.first & ~mask;
        while (free) {
            std::uint64_t bit = free & (~free + 1);
            out.emplace_back(mask | bit, (value & ~bit) | (~cut.second & bit));
            mask |= bit;
            value = (value & ~bit) | (cut.second & bit);
            free &= free - 1;
        }
    }
    cubes.swap(out);
}

}  // namespace

bool ordinary_patterns(const OrdinaryTables& t, const Isa& isa, const std::vector<LayoutIn>& layouts,
                       std::vector<std::vector<Cube>>& out) {
    if (!t.patterns_ok || layouts.size() != isa.formats.size() || t.specs.size() != isa.specs.size()) return false;
    for (std::size_t f = 0; f < isa.formats.size(); ++f) {
        if (!validate_layout(isa.formats[f], layouts[f])) return false;
    }
    // length_codes
    const PlacementIn* shared = nullptr;
    for (std::size_t f = 0; f < isa.formats.size(); ++f) {
        const int lf = t.length_field[f];
        if (lf < 0) return false;
        const PlacementIn& fp = layouts[f].fields[static_cast<std::size_t>(lf)];
        if (!shared) {
            shared = &fp;
        } else if (!same_placement(fp, *shared)) {
            return false;
        }
    }
    if (!shared || shared->positions != std::vector<std::int64_t>{0, 1}) return false;
    if (!shared->codebook.empty() && shared->codebook.size() < 4) return false;
    std::int64_t codes[4];
    for (int q = 0; q < 4; ++q) {
        codes[q] = (shared->codebook.empty() ? q : shared->codebook[static_cast<std::size_t>(q)]) ^ shared->mask;
    }
    {
        std::int64_t s[3] = {codes[0], codes[1], codes[2]};
        std::sort(s, s + 3);
        if (codes[3] != 3 || s[0] != 0 || s[1] != 1 || s[2] != 2) return false;
    }
    int lengths[4];
    for (int q = 0; q < 4; ++q) lengths[codes[q]] = q == 3 ? 32 : 16;

    // _constraint_cubes for every constructor
    std::vector<std::vector<Cube>> raw(isa.specs.size());
    for (std::size_t s = 0; s < isa.specs.size(); ++s) {
        const OrdinarySpec& os = t.specs[s];
        const LayoutIn& layout = layouts[static_cast<std::size_t>(isa.specs[s].format)];
        std::uint64_t mask = static_cast<std::uint64_t>(layout.fixed_mask);
        std::uint64_t value = static_cast<std::uint64_t>(layout.fixed_value);
        for (auto [field, encoded] : os.fixed) {
            const PlacementIn& fp = layout.fields[static_cast<std::size_t>(field)];
            std::uint64_t word;
            if (!scatter_field(fp, encoded, word)) return false;
            mask |= placement_bits(fp);
            value |= word;
        }
        std::vector<Cube> cubes{{mask, value}};
        for (auto [field, encoded] : os.forbidden) {
            const PlacementIn& fp = layout.fields[static_cast<std::size_t>(field)];
            std::uint64_t word;
            if (!scatter_field(fp, encoded, word)) return false;
            subtract_all(cubes, {placement_bits(fp), word});
        }
        if (cubes.empty()) return false;
        raw[s] = std::move(cubes);
    }
    // specializations, length-code check
    std::vector<std::vector<Cube>> patterns(isa.specs.size());
    for (std::size_t s = 0; s < isa.specs.size(); ++s) {
        std::vector<Cube> cubes = raw[s];
        for (int other : t.specs[s].supersets) {
            for (const Cube& cut : raw[static_cast<std::size_t>(other)]) subtract_all(cubes, cut);
        }
        if (cubes.empty()) return false;
        const int length = isa.formats[static_cast<std::size_t>(isa.specs[s].format)].length_bits;
        for (const Cube& c : cubes) {
            if ((c.first & 3) != 3 || lengths[c.second & 3] != length) return false;
        }
        patterns[s] = std::move(cubes);
    }
    // _check_disjoint: any overlap within one output length rejects.
    std::map<int, std::vector<Cube>> by_length;
    for (std::size_t s = 0; s < isa.specs.size(); ++s) {
        auto& v = by_length[isa.formats[static_cast<std::size_t>(isa.specs[s].format)].length_bits];
        v.insert(v.end(), patterns[s].begin(), patterns[s].end());
    }
    for (auto& [length, entries] : by_length) {
        std::uint64_t common = (std::uint64_t{1} << length) - 1;
        for (const Cube& c : entries) common &= c.first;
        std::map<std::uint64_t, std::vector<Cube>> buckets;
        for (const Cube& c : entries) buckets[c.second & common].push_back(c);
        for (auto& [key, bucket] : buckets) {
            (void)key;
            for (std::size_t i = 0; i < bucket.size(); ++i) {
                for (std::size_t j = i + 1; j < bucket.size(); ++j) {
                    if (!((bucket[i].second ^ bucket[j].second) & bucket[i].first & bucket[j].first)) return false;
                }
            }
        }
    }
    out = std::move(patterns);
    return true;
}

}  // namespace ad
