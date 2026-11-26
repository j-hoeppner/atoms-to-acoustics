#pragma once

#include "engine/sim_shared.h"

#include <cstdint>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <vector>

namespace engine {

// ============================================================================
// Minimal Zero-Dependency Strict JSON Parser
// ============================================================================

struct Json {
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool boolean = false;
    double num = 0.0;
    std::string str;
    std::vector<Json> arr;
    std::map<std::string, Json> obj;

    bool isNull() const noexcept { return type == Type::Null; }
    bool isBool() const noexcept { return type == Type::Bool; }
    bool isNumber() const noexcept { return type == Type::Number; }
    bool isString() const noexcept { return type == Type::String; }
    bool isArray() const noexcept { return type == Type::Array; }
    bool isObject() const noexcept { return type == Type::Object; }

    bool has(const std::string& key) const {
        return type == Type::Object && obj.find(key) != obj.end();
    }

    const Json& operator[](const std::string& key) const {
        static const Json kNull;
        if (type != Type::Object) return kNull;
        auto it = obj.find(key);
        return it == obj.end() ? kNull : it->second;
    }

    double asNumber(double fallback = 0.0) const noexcept {
        return type == Type::Number ? num : fallback;
    }

    std::string asString(const std::string& fallback = "") const {
        return type == Type::String ? str : fallback;
    }

    bool asBool(bool fallback = false) const noexcept {
        return type == Type::Bool ? boolean : fallback;
    }

    // Strict JSON parser: rejects NaN/Inf, trailing garbage, bad escapes, and >64 nesting depth.
    static Json parse(const std::string& text);
};

// ============================================================================
// 3D Material Card v1 Representation & Validators
// ============================================================================

struct MaterialCard {
    uint32_t abi_version = kAbiVersion;
    std::string name;
    std::string symbol;
    std::string source_path;
    MaterialKind kind = MaterialKind::Solid;
    float color[3] = {0.7f, 0.7f, 0.7f};

    // Base SI properties
    double rho = 0.0;          // Density [kg/m^3]
    double E = 0.0;            // Young's modulus [Pa] (solids / granular)
    double nu = 0.0;           // Poisson's ratio in (-1, 0.5)
    double K = 0.0;            // Bulk modulus [Pa]
    double lambda = 0.0;       // Lame first parameter [Pa]
    double mu = 0.0;           // Shear modulus [Pa]

    // Optional cubic anisotropy
    bool has_cubic = false;
    double c11 = 0.0;
    double c12 = 0.0;
    double c44 = 0.0;

    // Fluid / EOS
    double eta = 0.0;          // Dynamic viscosity [Pa*s]
    bool has_tait = false;
    double tait_n = 0.0;       // Tait exponent (must be > 0 and != 1)
    double tait_B = 0.0;       // Tait reference pressure [Pa] (> 0)

    // Granular & plasticity
    double friction_deg = 0.0; // Drucker-Prager friction angle [deg] in [0, 90)
    double yield_strength = 0.0;
    double ultimate_strength = 0.0;
    double elongation_at_break = 0.0;
    double tensile_strength = 0.0;
    double hardening_modulus = 0.0;
    double taylor_quinney = 0.0;      // Plastic work -> heat fraction chi in [0, 1]

    // Thermal & combustion
    double conductivity = 0.0;        // k [W/(m*K)]
    double specific_heat = 0.0;       // cp [J/(kg*K)]
    double thermal_diffusivity = 0.0; // kappa [m^2/s]
    double expansion_coeff = 0.0;     // alpha_th [1/K]
    double melting_point_K = 0.0;
    double solidus_K = 0.0;
    double liquidus_K = 0.0;
    double latent_heat_fusion = 0.0;  // [J/kg]
    double boiling_point_K = 0.0;
    double ignition_point_K = 0.0;
    double combustion_energy = 0.0;   // [J/kg]
    double burn_timescale_s = 0.0;
    double glow_cap_K = 0.0;
    double ash_fraction = 0.0;        // Residual ash mass fraction in [0, 1]

    // 3D Phase eigenstrains, TRIP, fracture & acoustics
    double bain_dv_v = 0.0;           // Volumetric transformation strain (e.g. ~0.041 for Fe-C martensite)
    double k_trip = 0.0;              // Greenwood-Johnson TRIP constant [1/Pa]
    double gc = 0.0;                  // Fracture energy Gc [J/m^2]
    double jc_d[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    double q_inv_acoustic = 0.0;      // Internal friction Q^-1
    double t_ref_K = 293.15;

    // Derived 3D wave speeds [m/s]
    double c_p = 0.0;  // P-wave (pressure) speed
    double c_s = 0.0;  // S-wave (shear) speed (0 for fluids)
    double c_0 = 0.0;  // Bar wave speed sqrt(E/rho) (0 for fluids)

    // Optional binary LUT (thermo_lut.bin)
    bool has_lut = false;
    LutHeader lut_header{};
    std::vector<uint16_t> lut_half_data;

    // Optional binary kinetics MLP (kinetics_mlp.bin)
    bool has_mlp = false;
    MlpHeader mlp_header{};
    MlpNormStats mlp_norm{};
    std::vector<uint16_t> mlp_weight_half_data;

    // Optional validation reference (validation_ref.json)
    bool has_validation_ref = false;
    Json validation_ref;

    CardHeader buildCardHeader() const noexcept;
    MaterialGpu3D toGpu(uint32_t lut_layer_offset = 0u, uint32_t mlp_word_offset = 0u) const noexcept;
};

// Parse and strictly validate a card.json string in memory.
MaterialCard parseCardJson(const std::string& json_text,
                           const std::string& source_name = "<memory>",
                           bool require_abi_v1 = true);

// Validate and unpack thermo_lut.bin bytes ("ALUT", version 1).
void parseLutBinary(std::span<const uint8_t> bytes,
                    LutHeader& out_header,
                    std::vector<uint16_t>& out_half_data,
                    const std::string& source_name = "thermo_lut.bin");

// Validate and unpack kinetics_mlp.bin bytes ("AMLP", version 1).
void parseMlpBinary(std::span<const uint8_t> bytes,
                    MlpHeader& out_header,
                    MlpNormStats& out_norm,
                    std::vector<uint16_t>& out_weight_half_data,
                    const std::string& source_name = "kinetics_mlp.bin");

// Validate validation_ref.json text.
Json parseValidationRefJson(const std::string& json_text,
                            const std::string& source_name = "validation_ref.json");

// Load an entire cards/<alloy>/ directory (card.json required; thermo_lut.bin,
// kinetics_mlp.bin, validation_ref.json validated strictly whenever present).
MaterialCard loadCardDirectory(const std::filesystem::path& card_dir);

} // namespace engine
