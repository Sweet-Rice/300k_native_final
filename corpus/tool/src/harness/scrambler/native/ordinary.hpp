// Ordinary (randomize=False) mapping generation: the seeded draws of rng.py, the unit
// builders of mapping._build_unit / functions.py, layout.format_bit_maps and
// layout.compile_patterns.
//
// As everywhere in the native core, the static tables come from Python
// (_native_setup.configure_ordinary flattens layout.py / mapping.py / isa.py tables) and
// every function returns false whenever the Python reference would raise; the binding
// then lets the reference run. Only the happy path is reproduced, bit for bit.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "common.hpp"

namespace ad {

// rng.SeedStream: SHA-256 in counter mode over "ad-scrambler-v2:<seed>:<label>:<counter>".
class SeedStream {
public:
    SeedStream(const std::string& seed_decimal, const std::string& label);
    std::uint64_t next64();
    std::uint64_t randbelow(std::uint64_t n);   // 1 <= n < 2**64
    template <class T>
    void shuffle(std::vector<T>& items) {
        for (std::size_t i = items.size(); i-- > 1;) {
            std::size_t j = static_cast<std::size_t>(randbelow(i + 1));
            std::swap(items[i], items[j]);
        }
    }

private:
    std::string prefix_;
    std::string message_;         // prefix_ followed by the decimal counter
    std::uint64_t counter_ = 0;
    unsigned char buffer_[32];
    int pos_ = 32;
};

void sha256(const unsigned char* data, std::size_t size, unsigned char out[32]);
bool sha256_uses_shani();   // whether the x86 SHA extensions path is active

enum class UnitMode : int { Quadrant = 0, Bits = 1, Value = 2 };
enum class ValueFn : int { Xor = 0, Add = 1, Permute = 2 };
enum class BitFn : int { Permute = 0, Reverse = 1, Xor = 2 };

struct OrdinaryUnitDef {
    UnitMode mode = UnitMode::Value;
    std::string function_label, params_label;
    int width = 0;
};

struct OrdinarySpec {
    std::vector<std::pair<int, std::int64_t>> fixed;      // (field, encoded), fixed_constraints order
    std::vector<std::pair<int, std::int64_t>> forbidden;  // (field, encoded), subtraction order
    std::vector<int> supersets;                           // specs whose fixed set strictly contains ours
};

struct OrdinaryTables {
    bool units_ok = false, maps_ok = false, per_format_ok = false, patterns_ok = false;
    std::vector<OrdinaryUnitDef> units;
    std::vector<ValueFn> value_functions;                 // functions.VALUE_FUNCTIONS order
    std::vector<BitFn> bit_functions;                     // functions.BIT_FUNCTIONS order
    // layout.GLOBAL_BLOCKS sorted by length: (length, ((lo, hi), ...)).
    std::vector<std::pair<int, std::vector<std::pair<int, int>>>> global_blocks;
    int length_prefix = 2;                                // len(LENGTH_POSITIONS)
    std::vector<int> length_field;                        // per format: index of LENGTH_FIELD
    std::vector<std::vector<char>> pinned;                // per format, per field: pinned_fields()
    std::vector<std::vector<int>> distinct_from_r;        // per format: field indices
    std::vector<char> has_distinct;                       // per format: in _DISTINCT_FROM_R
    int r_format = -1;
    std::vector<OrdinarySpec> specs;                      // parallel to Isa::specs
    // Seed-independent caches: per length, the _global_orders pool before rotation.
    std::vector<std::pair<int, std::vector<std::vector<int>>>> order_pools;
};

struct UnitResult {
    bool bits = false;            // kind "bits" (else "value")
    int function = -1;            // -1 quadrant, else index into VALUE/BIT_FUNCTIONS
    std::vector<std::int64_t> table, order;
    std::uint64_t mask = 0;
    std::int64_t k = 0;           // xor/add parameter
};

// mapping._build_unit for every unit of mapping._unit_uses(), in order.
bool ordinary_units(const OrdinaryTables& t, const std::string& seed, std::vector<UnitResult>& out);

// layout.format_bit_maps(policy, seed): one source-bit -> output-bit map per format.
bool ordinary_bit_maps(OrdinaryTables& t, const Isa& isa, bool global_move, bool per_format_move,
                       bool scatter, const std::string& seed, std::vector<std::vector<int>>& out);

// One FieldPlacement / FormatLayout read from Python (values already exact ints).
struct PlacementIn {
    std::int64_t width = 0;
    std::vector<std::int64_t> positions;
    std::int64_t mask = 0;
    std::vector<std::int64_t> codebook;
};

struct LayoutIn {
    std::int64_t length_bits = 0, fixed_mask = 0, fixed_value = 0;
    std::vector<PlacementIn> fields;      // source field order of the format
};

using Cube = std::pair<std::uint64_t, std::uint64_t>;

// layout.compile_patterns(formats) for layouts in FORMATS order: true with every
// constructor's cubes (INSTRUCTIONS order) exactly when the reference returns.
bool ordinary_patterns(const OrdinaryTables& t, const Isa& isa, const std::vector<LayoutIn>& layouts,
                       std::vector<std::vector<Cube>>& out);

}  // namespace ad
