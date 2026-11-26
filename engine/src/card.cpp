#include "engine/card.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace engine {

// ============================================================================
// Strict Zero-Dependency JSON Parser
// ============================================================================

namespace {

constexpr int kMaxJsonDepth = 64;

void skipWs(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) {
        ++i;
    }
}

void expectChar(const std::string& s, size_t& i, char c) {
    skipWs(s, i);
    if (i >= s.size() || s[i] != c) {
        throw std::runtime_error(std::string("JSON parse error: expected '") + c + "' at offset " + std::to_string(i));
    }
    ++i;
}

uint32_t parseHex4(const std::string& s, size_t& i) {
    if (i + 4 > s.size()) {
        throw std::runtime_error("JSON parse error: truncated \\uXXXX escape");
    }
    uint32_t val = 0;
    for (int k = 0; k < 4; ++k) {
        const char ch = s[i++];
        val <<= 4u;
        if (ch >= '0' && ch <= '9') val |= static_cast<uint32_t>(ch - '0');
        else if (ch >= 'a' && ch <= 'f') val |= static_cast<uint32_t>(10 + (ch - 'a'));
        else if (ch >= 'A' && ch <= 'F') val |= static_cast<uint32_t>(10 + (ch - 'A'));
        else throw std::runtime_error("JSON parse error: invalid hex digit in \\uXXXX escape");
    }
    return val;
}

void appendUtf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

std::string parseJsonString(const std::string& s, size_t& i) {
    expectChar(s, i, '"');
    std::string out;
    while (i < s.size() && s[i] != '"') {
        const unsigned char uch = static_cast<unsigned char>(s[i]);
        if (uch < 0x20u) {
            throw std::runtime_error("JSON parse error: unescaped control character at offset " + std::to_string(i));
        }
        if (s[i] == '\\') {
            ++i;
            if (i >= s.size()) throw std::runtime_error("JSON parse error: unterminated escape");
            const char e = s[i++];
            switch (e) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': appendUtf8(out, parseHex4(s, i)); break;
            default:
                throw std::runtime_error("JSON parse error: invalid escape sequence at offset " + std::to_string(i - 1));
            }
        } else {
            out.push_back(s[i++]);
        }
    }
    expectChar(s, i, '"');
    return out;
}

double parseJsonNumber(const std::string& s, size_t& i) {
    const size_t start = i;
    if (i < s.size() && s[i] == '-') ++i;
    if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) {
        throw std::runtime_error("JSON parse error: invalid number at offset " + std::to_string(start));
    }
    if (s[i] == '0') {
        ++i;
    } else {
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    }
    if (i < s.size() && s[i] == '.') {
        ++i;
        if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) {
            throw std::runtime_error("JSON parse error: expected digit after '.' at offset " + std::to_string(i));
        }
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
        ++i;
        if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
        if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) {
            throw std::runtime_error("JSON parse error: expected exponent digit at offset " + std::to_string(i));
        }
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    }
    const std::string token = s.substr(start, i - start);
    char* end = nullptr;
    const double val = std::strtod(token.c_str(), &end);
    if (end != token.c_str() + token.size() || !std::isfinite(val)) {
        throw std::runtime_error("JSON parse error: non-finite or out-of-range number '" + token + "'");
    }
    return val;
}

Json parseJsonValue(const std::string& s, size_t& i, int depth) {
    if (depth > kMaxJsonDepth) {
        throw std::runtime_error("JSON parse error: nesting depth exceeds maximum");
    }
    skipWs(s, i);
    if (i >= s.size()) {
        throw std::runtime_error("JSON parse error: unexpected end of input");
    }

    Json v;
    const char c = s[i];
    if (c == '{') {
        v.type = Json::Type::Object;
        ++i;
        skipWs(s, i);
        if (i < s.size() && s[i] == '}') {
            ++i;
            return v;
        }
        for (;;) {
            std::string key = parseJsonString(s, i);
            expectChar(s, i, ':');
            v.obj[std::move(key)] = parseJsonValue(s, i, depth + 1);
            skipWs(s, i);
            if (i < s.size() && s[i] == ',') {
                ++i;
                continue;
            }
            expectChar(s, i, '}');
            return v;
        }
    }
    if (c == '[') {
        v.type = Json::Type::Array;
        ++i;
        skipWs(s, i);
        if (i < s.size() && s[i] == ']') {
            ++i;
            return v;
        }
        for (;;) {
            v.arr.push_back(parseJsonValue(s, i, depth + 1));
            skipWs(s, i);
            if (i < s.size() && s[i] == ',') {
                ++i;
                continue;
            }
            expectChar(s, i, ']');
            return v;
        }
    }
    if (c == '"') {
        v.type = Json::Type::String;
        v.str = parseJsonString(s, i);
        return v;
    }
    if (s.compare(i, 4, "true") == 0) {
        v.type = Json::Type::Bool;
        v.boolean = true;
        i += 4;
        return v;
    }
    if (s.compare(i, 5, "false") == 0) {
        v.type = Json::Type::Bool;
        v.boolean = false;
        i += 5;
        return v;
    }
    if (s.compare(i, 4, "null") == 0) {
        v.type = Json::Type::Null;
        i += 4;
        return v;
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
        v.type = Json::Type::Number;
        v.num = parseJsonNumber(s, i);
        return v;
    }
    throw std::runtime_error("JSON parse error: unexpected token at offset " + std::to_string(i));
}

void ensureAllJsonNumbersFinite(const Json& node, const std::string& ctx) {
    if (node.isNumber()) {
        if (!std::isfinite(node.num)) {
            throw std::runtime_error(ctx + ": non-finite numeric value");
        }
    } else if (node.isArray()) {
        for (const auto& elem : node.arr) ensureAllJsonNumbersFinite(elem, ctx);
    } else if (node.isObject()) {
        for (const auto& [k, v] : node.obj) ensureAllJsonNumbersFinite(v, ctx + "." + k);
    }
}

bool readOptionalNumber(const Json& obj, const std::string& key, double& out, const std::string& ctx) {
    if (!obj.isObject() || !obj.has(key)) return false;
    const Json& v = obj[key];
    if (v.isNull()) return false;
    if (!v.isNumber()) {
        throw std::runtime_error(ctx + ": field '" + key + "' must be a finite number");
    }
    if (!std::isfinite(v.num)) {
        throw std::runtime_error(ctx + ": field '" + key + "' is NaN or Inf");
    }
    out = v.num;
    return true;
}

std::string readTextFile(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) throw std::runtime_error("Failed to open file: " + p.string());
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::vector<uint8_t> readBinaryFile(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("Failed to open binary file: " + p.string());
    const std::streamsize sz = in.tellg();
    if (sz < 0) throw std::runtime_error("Failed to determine binary file size: " + p.string());
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> data(static_cast<size_t>(sz));
    if (sz > 0 && !in.read(reinterpret_cast<char*>(data.data()), sz)) {
        throw std::runtime_error("Failed to read binary file: " + p.string());
    }
    return data;
}

} // namespace

Json Json::parse(const std::string& text) {
    size_t i = 0;
    Json root = parseJsonValue(text, i, 0);
    skipWs(text, i);
    if (i != text.size()) {
        throw std::runtime_error("JSON parse error: trailing characters at offset " + std::to_string(i));
    }
    return root;
}

// ============================================================================
// MaterialCard Methods
// ============================================================================

CardHeader MaterialCard::buildCardHeader() const noexcept {
    CardHeader h{};
    std::memcpy(h.magic, kCardMagic, 4);
    h.abi_version = abi_version;
    h.kind = static_cast<uint32_t>(kind);
    uint32_t fl = 0u;
    if (has_lut) fl |= static_cast<uint32_t>(CardFlags::HasLut);
    if (has_mlp) fl |= static_cast<uint32_t>(CardFlags::HasMlp);
    if (has_validation_ref) fl |= static_cast<uint32_t>(CardFlags::HasValidationRef);
    if (has_cubic) fl |= static_cast<uint32_t>(CardFlags::CubicAnisotropic);
    if (has_tait) fl |= static_cast<uint32_t>(CardFlags::TaitEos);
    h.flags = fl;
    h.lut_layers = has_lut ? lut_header.layers : 0u;
    h.mlp_hidden = has_mlp ? mlp_header.hidden_dim : 0u;
    return h;
}

MaterialGpu3D MaterialCard::toGpu(uint32_t lut_layer_offset, uint32_t mlp_word_offset) const noexcept {
    MaterialGpu3D g{};
    const double s = std::sin(friction_deg * 3.14159265358979323846 / 180.0);
    const double dp_alpha = std::sqrt(2.0 / 3.0) * 2.0 * s / (3.0 - s);

    g.elast = {static_cast<float>(rho), static_cast<float>(lambda),
               static_cast<float>(mu), static_cast<float>(K)};
    g.plast = {static_cast<float>(yield_strength), static_cast<float>(hardening_modulus),
               static_cast<float>(elongation_at_break), static_cast<float>(dp_alpha)};
    // Exact locked GLSL order: (cp, k_cond, alpha_th, T_melt)
    g.therm = {static_cast<float>(specific_heat), static_cast<float>(conductivity),
               static_cast<float>(expansion_coeff), static_cast<float>(melting_point_K)};
    g.phase = {static_cast<float>(latent_heat_fusion), static_cast<float>(tait_B),
               static_cast<float>(tait_n), static_cast<float>(eta)};
    g.kinetics = {static_cast<float>(bain_dv_v), static_cast<float>(k_trip),
                  static_cast<float>(taylor_quinney), static_cast<float>(q_inv_acoustic)};
    g.fracture = {static_cast<float>(gc), static_cast<float>(jc_d[0]),
                  static_cast<float>(jc_d[1]), static_cast<float>(jc_d[2])};
    g.cubic_c = {static_cast<float>(c11), static_cast<float>(c12),
                 static_cast<float>(c44), static_cast<float>(c_p)};
    const uint32_t flags = buildCardHeader().flags;
    g.meta[0] = static_cast<uint32_t>(kind);
    g.meta[1] = lut_layer_offset;
    g.meta[2] = mlp_word_offset;
    g.meta[3] = flags;
    return g;
}

// ============================================================================
// Card JSON, LUT Binary, MLP Binary, and Validation Ref Parsers
// ============================================================================

MaterialCard parseCardJson(const std::string& json_text,
                           const std::string& source_name,
                           bool require_abi_v1) {
    const Json j = Json::parse(json_text);
    if (!j.isObject()) {
        throw std::runtime_error(source_name + ": card.json root must be a JSON object");
    }
    ensureAllJsonNumbersFinite(j, source_name);

    MaterialCard m{};
    m.source_path = source_name;

    // ABI version check
    if (j.has("abi_version")) {
        double ver = 0.0;
        readOptionalNumber(j, "abi_version", ver, source_name);
        if (ver != static_cast<double>(kAbiVersion)) {
            throw std::runtime_error(source_name + ": unsupported abi_version (expected 1)");
        }
        m.abi_version = kAbiVersion;
    } else if (require_abi_v1) {
        throw std::runtime_error(source_name + ": missing required 'abi_version' (expected 1)");
    }

    if (!j.has("name") || !j["name"].isString() || j["name"].str.empty()) {
        throw std::runtime_error(source_name + ": missing or empty string 'name'");
    }
    m.name = j["name"].str;
    if (j.has("symbol") && j["symbol"].isString() && !j["symbol"].str.empty()) {
        m.symbol = j["symbol"].str;
    } else if (j.has("alloy_family") && j["alloy_family"].isString() && !j["alloy_family"].str.empty()) {
        m.symbol = j["alloy_family"].str;
    } else if (j.has("id") && j["id"].isString() && !j["id"].str.empty()) {
        m.symbol = j["id"].str;
    } else {
        m.symbol = m.name;
    }

    // Strict kind check (accept canonical solid|fluid|granular + backward-compatible "metal" -> Solid)
    if (!j.has("kind") || !j["kind"].isString()) {
        throw std::runtime_error(source_name + ": missing string field 'kind'");
    }
    const std::string& kind_str = j["kind"].str;
    if (kind_str == "solid" || kind_str == "metal") {
        m.kind = MaterialKind::Solid;
    } else if (kind_str == "fluid") {
        m.kind = MaterialKind::Fluid;
    } else if (kind_str == "granular") {
        m.kind = MaterialKind::Granular;
    } else {
        throw std::runtime_error(source_name + ": unknown material kind '" + kind_str + "' (expected solid|fluid|granular)");
    }

    // Color
    if (j.has("color")) {
        const Json& col = j["color"];
        if (!col.isArray() || col.arr.size() < 3) {
            throw std::runtime_error(source_name + ": 'color' must be an array of at least 3 numbers");
        }
        for (size_t k = 0; k < 3; ++k) {
            if (!col.arr[k].isNumber() || !std::isfinite(col.arr[k].num) || col.arr[k].num < 0.0 || col.arr[k].num > 1.0) {
                throw std::runtime_error(source_name + ": 'color' components must be finite numbers in [0, 1]");
            }
            m.color[k] = static_cast<float>(col.arr[k].num);
        }
    }

    const Json& ref = j.has("reference_state") && j["reference_state"].isObject() ? j["reference_state"] : Json{};
    const Json& el = j.has("elasticity") && j["elasticity"].isObject() ? j["elasticity"] : j;
    const Json& el_eos = j.has("elasticity_eos") && j["elasticity_eos"].isObject() ? j["elasticity_eos"] : Json{};

    if (ref.isObject()) {
        readOptionalNumber(ref, "T_ref_K", m.t_ref_K, source_name);
    }

    // Density (strictly positive): top-level, elasticity, or reference_state.rho0_kg_m3
    if (!readOptionalNumber(j, "density_kg_m3", m.rho, source_name) &&
        !readOptionalNumber(el, "density_kg_m3", m.rho, source_name)) {
        readOptionalNumber(ref, "rho0_kg_m3", m.rho, source_name);
    }
    if (!(m.rho > 0.0) || !std::isfinite(m.rho)) {
        throw std::runtime_error(source_name + ": density_kg_m3 / reference_state.rho0_kg_m3 must be finite and > 0");
    }

    // Read elasticity / EOS fields from top-level, nested "elasticity", or "reference_state"
    bool has_E = readOptionalNumber(j, "youngs_modulus_Pa", m.E, source_name) ||
                 readOptionalNumber(el, "youngs_modulus_Pa", m.E, source_name) ||
                 readOptionalNumber(ref, "E_Pa", m.E, source_name);
    bool has_nu = readOptionalNumber(j, "poisson_ratio", m.nu, source_name) ||
                  readOptionalNumber(el, "poisson_ratio", m.nu, source_name) ||
                  readOptionalNumber(ref, "nu", m.nu, source_name);
    bool has_K = readOptionalNumber(j, "bulk_modulus_Pa", m.K, source_name) ||
                 readOptionalNumber(el, "bulk_modulus_Pa", m.K, source_name) ||
                 readOptionalNumber(ref, "K_Pa", m.K, source_name);
    double G_in = 0.0;
    bool has_G = readOptionalNumber(j, "shear_modulus_Pa", G_in, source_name) ||
                 readOptionalNumber(el, "shear_modulus_Pa", G_in, source_name) ||
                 readOptionalNumber(ref, "G_Pa", G_in, source_name);

    // Optional cubic stiffness constants (Pa directly, or GPa in elasticity_eos.cubic_Cij_alpha_GPa)
    bool has_c11 = readOptionalNumber(j, "C11_Pa", m.c11, source_name) || readOptionalNumber(el, "C11_Pa", m.c11, source_name);
    bool has_c12 = readOptionalNumber(j, "C12_Pa", m.c12, source_name) || readOptionalNumber(el, "C12_Pa", m.c12, source_name);
    bool has_c44 = readOptionalNumber(j, "C44_Pa", m.c44, source_name) || readOptionalNumber(el, "C44_Pa", m.c44, source_name);
    if (!(has_c11 || has_c12 || has_c44) && el_eos.isObject()) {
        const Json& cij = el_eos.has("cubic_Cij_alpha_GPa") && el_eos["cubic_Cij_alpha_GPa"].isObject()
                              ? el_eos["cubic_Cij_alpha_GPa"]
                              : (el_eos.has("cubic_Cij_GPa") && el_eos["cubic_Cij_GPa"].isObject()
                                     ? el_eos["cubic_Cij_GPa"]
                                     : Json{});
        if (cij.isObject()) {
            double c11_gpa = 0.0, c12_gpa = 0.0, c44_gpa = 0.0;
            has_c11 = readOptionalNumber(cij, "C11", c11_gpa, source_name);
            has_c12 = readOptionalNumber(cij, "C12", c12_gpa, source_name);
            has_c44 = readOptionalNumber(cij, "C44", c44_gpa, source_name);
            if (has_c11) m.c11 = c11_gpa * 1e9;
            if (has_c12) m.c12 = c12_gpa * 1e9;
            if (has_c44) m.c44 = c44_gpa * 1e9;
        }
    }
    if (has_c11 || has_c12 || has_c44) {
        if (!(has_c11 && has_c12 && has_c44)) {
            throw std::runtime_error(source_name + ": cubic constants require all of C11, C12, C44");
        }
        // Born mechanical stability criteria for cubic crystals
        if (!(m.c11 > 0.0 && m.c44 > 0.0 && (m.c11 - m.c12) > 0.0 && (m.c11 + 2.0 * m.c12) > 0.0)) {
            throw std::runtime_error(source_name + ": cubic elastic constants violate Born stability criteria");
        }
        m.has_cubic = true;
    }

    // Dynamic viscosity (fluid top-level or molten-state elasticity_eos.eta_liq_Pa_s)
    if (!readOptionalNumber(j, "dynamic_viscosity_Pa_s", m.eta, source_name)) {
        readOptionalNumber(el_eos, "eta_liq_Pa_s", m.eta, source_name);
    }
    if (m.eta < 0.0) {
        throw std::runtime_error(source_name + ": dynamic viscosity must be >= 0");
    }

    // Optional Tait EOS parameters (equation_of_state / eos, or molten-state elasticity_eos)
    const Json& eos = j.has("equation_of_state") ? j["equation_of_state"]
                    : (j.has("eos") ? j["eos"] : Json{});
    if (eos.isObject()) {
        const std::string eos_type = eos["type"].asString("");
        if (eos_type == "tait") {
            m.has_tait = true;
            if (!readOptionalNumber(eos, "n", m.tait_n, source_name) ||
                !readOptionalNumber(eos, "B_Pa", m.tait_B, source_name)) {
                throw std::runtime_error(source_name + ": Tait EOS requires finite 'n' and 'B_Pa'");
            }
            if (!(m.tait_n > 0.0) || std::fabs(m.tait_n - 1.0) < 1e-6) {
                throw std::runtime_error(source_name + ": Tait EOS exponent n must be > 0 and != 1 (singular energy at n==1)");
            }
            if (!(m.tait_B > 0.0)) {
                throw std::runtime_error(source_name + ": Tait EOS B_Pa must be > 0");
            }
            if (!has_K) {
                m.K = m.tait_n * m.tait_B;
                has_K = true;
            }
        } else if (!eos_type.empty() && eos_type != "linear" && eos_type != "mie_gruneisen") {
            throw std::runtime_error(source_name + ": unknown fluid equation_of_state type '" + eos_type + "'");
        }
    } else if (el_eos.isObject()) {
        const bool has_tn = readOptionalNumber(el_eos, "tait_n", m.tait_n, source_name);
        const bool has_tb = readOptionalNumber(el_eos, "tait_B_Pa", m.tait_B, source_name);
        if (has_tn || has_tb) {
            if (!(has_tn && has_tb)) {
                throw std::runtime_error(source_name + ": elasticity_eos requires both 'tait_n' and 'tait_B_Pa'");
            }
            if (!(m.tait_n > 0.0) || std::fabs(m.tait_n - 1.0) < 1e-6) {
                throw std::runtime_error(source_name + ": Tait EOS exponent tait_n must be > 0 and != 1");
            }
            if (!(m.tait_B > 0.0)) {
                throw std::runtime_error(source_name + ": Tait EOS tait_B_Pa must be > 0");
            }
            m.has_tait = true;
            if (m.kind == MaterialKind::Fluid && !has_K) {
                m.K = m.tait_n * m.tait_B;
                has_K = true;
            }
        }
    }

    if (m.kind == MaterialKind::Fluid) {
        if (!has_K || !(m.K > 0.0)) {
            throw std::runtime_error(source_name + ": fluid requires bulk_modulus_Pa > 0");
        }
        m.lambda = m.K;
        m.mu = 0.0;
        m.c_p = std::sqrt(m.K / m.rho);
        m.c_s = 0.0;
        m.c_0 = 0.0;
    } else {
        // Solid or Granular: derive (E, nu) from (K, G) if provided, else validate (E, nu) directly.
        if (!has_E && has_K && has_G) {
            if (!(m.K > 0.0) || !(G_in > 0.0)) {
                throw std::runtime_error(source_name + ": bulk_modulus_Pa and shear_modulus_Pa must be > 0");
            }
            m.E = (9.0 * m.K * G_in) / (3.0 * m.K + G_in);
            m.nu = (3.0 * m.K - 2.0 * G_in) / (2.0 * (3.0 * m.K + G_in));
            has_E = true;
            has_nu = true;
        }
        if (!has_E || !(m.E > 0.0)) {
            throw std::runtime_error(source_name + ": solid/granular requires youngs_modulus_Pa / reference_state.E_Pa > 0");
        }
        if (!has_nu) {
            throw std::runtime_error(source_name + ": solid/granular requires poisson_ratio / reference_state.nu in (-1, 0.5)");
        }
        // STRICT Poisson's ratio physical stability check: -1 < nu < 0.5
        if (!std::isfinite(m.nu) || m.nu <= -1.0 || m.nu >= 0.5) {
            throw std::runtime_error(source_name + ": poisson_ratio must satisfy -1 < nu < 0.5 (got " + std::to_string(m.nu) + ")");
        }
        m.lambda = m.E * m.nu / ((1.0 + m.nu) * (1.0 - 2.0 * m.nu));
        m.mu = m.E / (2.0 * (1.0 + m.nu));
        m.K = m.lambda + (2.0 / 3.0) * m.mu;
        if (!(m.mu > 0.0) || !(m.K > 0.0) || !((m.lambda + 2.0 * m.mu) > 0.0)) {
            throw std::runtime_error(source_name + ": derived Lame constants are non-physical");
        }
        m.c_p = std::sqrt((m.lambda + 2.0 * m.mu) / m.rho);
        m.c_s = std::sqrt(m.mu / m.rho);
        m.c_0 = std::sqrt(m.E / m.rho);

        if (m.kind == MaterialKind::Granular) {
            readOptionalNumber(j, "friction_angle_deg", m.friction_deg, source_name);
            if (m.friction_deg < 0.0 || m.friction_deg >= 90.0) {
                throw std::runtime_error(source_name + ": friction_angle_deg must be in [0, 90)");
            }
        }
    }

    // Plasticity / flow
    m.taylor_quinney = (m.kind == MaterialKind::Solid) ? 0.9 : 0.0;
    const Json& pl = j.has("plasticity") && j["plasticity"].isObject() ? j["plasticity"]
                   : (j.has("flow") && j["flow"].isObject() ? j["flow"] : Json{});
    bool has_explicit_h = false;
    if (pl.isObject()) {
        if (!readOptionalNumber(pl, "yield_strength_Pa", m.yield_strength, source_name) &&
            !readOptionalNumber(pl, "yield_pearlite_Pa", m.yield_strength, source_name)) {
            readOptionalNumber(pl, "yield_ferrite_Pa", m.yield_strength, source_name);
        }
        readOptionalNumber(pl, "ultimate_strength_Pa", m.ultimate_strength, source_name);
        readOptionalNumber(pl, "elongation_at_break", m.elongation_at_break, source_name);
        readOptionalNumber(pl, "tensile_strength_Pa", m.tensile_strength, source_name);
        has_explicit_h = readOptionalNumber(pl, "hardening_H_Pa", m.hardening_modulus, source_name) ||
                         readOptionalNumber(pl, "hardening_modulus_Pa", m.hardening_modulus, source_name);
        if (!readOptionalNumber(pl, "taylor_quinney_chi", m.taylor_quinney, source_name)) {
            readOptionalNumber(pl, "taylor_quinney", m.taylor_quinney, source_name);
        }
    }
    readOptionalNumber(j, "tensile_strength_Pa", m.tensile_strength, source_name);
    if (m.yield_strength < 0.0 || m.ultimate_strength < 0.0 || m.elongation_at_break < 0.0 ||
        m.tensile_strength < 0.0 || m.hardening_modulus < 0.0) {
        throw std::runtime_error(source_name + ": plasticity strength/hardening/elongation fields must be >= 0");
    }
    if (m.taylor_quinney < 0.0 || m.taylor_quinney > 1.0) {
        throw std::runtime_error(source_name + ": taylor_quinney_chi must be in [0, 1]");
    }
    if (!has_explicit_h && m.elongation_at_break > 0.0 && m.ultimate_strength > m.yield_strength) {
        m.hardening_modulus = (m.ultimate_strength - m.yield_strength) / m.elongation_at_break;
    }

    // Thermal & combustion
    const Json& th = j.has("thermal") && j["thermal"].isObject() ? j["thermal"] : j;
    const Json& comb = j.has("combustion") && j["combustion"].isObject() ? j["combustion"] : Json{};

    if (!readOptionalNumber(th, "conductivity_W_mK", m.conductivity, source_name) &&
        !readOptionalNumber(th, "k_W_mK", m.conductivity, source_name)) {
        readOptionalNumber(ref, "k_W_mK", m.conductivity, source_name);
    }
    if (!readOptionalNumber(th, "specific_heat_J_kgK", m.specific_heat, source_name) &&
        !readOptionalNumber(th, "c_p_J_kgK", m.specific_heat, source_name)) {
        readOptionalNumber(ref, "c_p_J_kgK", m.specific_heat, source_name);
    }
    if (!readOptionalNumber(th, "thermal_diffusivity_m2_s", m.thermal_diffusivity, source_name)) {
        readOptionalNumber(th, "kappa_m2_s", m.thermal_diffusivity, source_name);
    }
    if (m.thermal_diffusivity == 0.0 && m.conductivity > 0.0 && m.specific_heat > 0.0 && m.rho > 0.0) {
        m.thermal_diffusivity = m.conductivity / (m.rho * m.specific_heat);
    }
    if (!readOptionalNumber(th, "expansion_1_K", m.expansion_coeff, source_name) &&
        !readOptionalNumber(th, "alpha_th_1_K", m.expansion_coeff, source_name)) {
        readOptionalNumber(ref, "alpha_th_1_K", m.expansion_coeff, source_name);
    }

    readOptionalNumber(ref, "T_solidus_K", m.solidus_K, source_name);
    readOptionalNumber(ref, "T_liquidus_K", m.liquidus_K, source_name);
    if (!readOptionalNumber(th, "melting_point_K", m.melting_point_K, source_name)) {
        if (m.solidus_K > 0.0) {
            m.melting_point_K = m.solidus_K;
        } else if (m.liquidus_K > 0.0) {
            m.melting_point_K = m.liquidus_K;
        }
    }
    if (!readOptionalNumber(th, "latent_heat_fusion_J_kg", m.latent_heat_fusion, source_name) &&
        !readOptionalNumber(th, "L_fusion_J_kg", m.latent_heat_fusion, source_name)) {
        readOptionalNumber(ref, "L_fusion_J_kg", m.latent_heat_fusion, source_name);
    }
    readOptionalNumber(th, "boiling_point_K", m.boiling_point_K, source_name);

    // Combustion: prefer nested "combustion" block, fall back to "thermal" / top-level
    if (!readOptionalNumber(comb, "ignition_temp_K", m.ignition_point_K, source_name) &&
        !readOptionalNumber(comb, "ignition_point_K", m.ignition_point_K, source_name)) {
        readOptionalNumber(th, "ignition_point_K", m.ignition_point_K, source_name);
    }
    if (!readOptionalNumber(comb, "heat_of_combustion_J_kg", m.combustion_energy, source_name) &&
        !readOptionalNumber(comb, "combustion_energy_J_kg", m.combustion_energy, source_name)) {
        readOptionalNumber(th, "combustion_energy_J_kg", m.combustion_energy, source_name);
    }
    if (!readOptionalNumber(comb, "burn_timescale_s", m.burn_timescale_s, source_name)) {
        readOptionalNumber(th, "burn_timescale_s", m.burn_timescale_s, source_name);
    }
    if (!readOptionalNumber(comb, "glow_cap_K", m.glow_cap_K, source_name)) {
        readOptionalNumber(th, "glow_cap_K", m.glow_cap_K, source_name);
    }
    if (!readOptionalNumber(comb, "ash_mass_fraction", m.ash_fraction, source_name) &&
        !readOptionalNumber(comb, "ash_fraction", m.ash_fraction, source_name)) {
        readOptionalNumber(th, "ash_fraction", m.ash_fraction, source_name);
    }

    if (m.conductivity < 0.0 || m.specific_heat < 0.0 || m.thermal_diffusivity < 0.0 ||
        m.melting_point_K < 0.0 || m.solidus_K < 0.0 || m.liquidus_K < 0.0 ||
        m.latent_heat_fusion < 0.0 || m.boiling_point_K < 0.0 ||
        m.ignition_point_K < 0.0 || m.combustion_energy < 0.0 || m.burn_timescale_s < 0.0 ||
        m.glow_cap_K < 0.0 || m.ash_fraction < 0.0 || m.ash_fraction > 1.0) {
        throw std::runtime_error(source_name + ": thermal/combustion parameters out of valid physical range");
    }

    // Phase eigenstrains & TRIP ("phase_kinetics", "phase_eigenstrains", or "phase")
    const Json& ph = j.has("phase_kinetics") && j["phase_kinetics"].isObject() ? j["phase_kinetics"]
                   : (j.has("phase_eigenstrains") && j["phase_eigenstrains"].isObject() ? j["phase_eigenstrains"]
                   : (j.has("phase") && j["phase"].isObject() ? j["phase"] : Json{}));
    if (ph.isObject()) {
        if (!readOptionalNumber(ph, "bain_eigenstrain_vol_frac", m.bain_dv_v, source_name) &&
            !readOptionalNumber(ph, "bain_volumetric_strain", m.bain_dv_v, source_name)) {
            readOptionalNumber(ph, "delta_v_over_v", m.bain_dv_v, source_name);
        }
        if (!readOptionalNumber(ph, "K_TRIP_1_Pa", m.k_trip, source_name) &&
            !readOptionalNumber(ph, "k_trip_1_Pa", m.k_trip, source_name)) {
            readOptionalNumber(ph, "K_TRIP", m.k_trip, source_name);
        }
        if (m.k_trip < 0.0) {
            throw std::runtime_error(source_name + ": k_trip must be >= 0");
        }
    }

    // Fracture & acoustic ("fracture", "fracture_acoustics", "acoustic")
    const Json& fr = j.has("fracture") && j["fracture"].isObject() ? j["fracture"]
                   : (j.has("fracture_acoustics") && j["fracture_acoustics"].isObject() ? j["fracture_acoustics"] : Json{});
    if (fr.isObject()) {
        if (!readOptionalNumber(fr, "Gc_J_m2", m.gc, source_name)) {
            readOptionalNumber(fr, "Gc_ferrite_pearlite_J_m2", m.gc, source_name);
        }
        const Json& jc = fr.has("jc_damage") && fr["jc_damage"].isObject() ? fr["jc_damage"] : fr;
        readOptionalNumber(jc, "D1", m.jc_d[0], source_name);
        readOptionalNumber(jc, "D2", m.jc_d[1], source_name);
        readOptionalNumber(jc, "D3", m.jc_d[2], source_name);
        readOptionalNumber(jc, "D4", m.jc_d[3], source_name);
        readOptionalNumber(jc, "D5", m.jc_d[4], source_name);
        if (m.gc < 0.0) {
            throw std::runtime_error(source_name + ": fracture Gc_J_m2 must be >= 0");
        }
    }
    const Json& ac = j.has("acoustic") && j["acoustic"].isObject() ? j["acoustic"]
                   : (j.has("fracture_acoustics") && j["fracture_acoustics"].isObject() ? j["fracture_acoustics"] : Json{});
    if (ac.isObject()) {
        if (!readOptionalNumber(ac, "internal_friction_Q_inv", m.q_inv_acoustic, source_name) &&
            !readOptionalNumber(ac, "internal_friction_Q_inv_solid", m.q_inv_acoustic, source_name) &&
            !readOptionalNumber(ac, "Q_inv", m.q_inv_acoustic, source_name)) {
            readOptionalNumber(ac, "internal_friction", m.q_inv_acoustic, source_name);
        }
        if (m.q_inv_acoustic < 0.0) {
            throw std::runtime_error(source_name + ": acoustic Q_inv must be >= 0");
        }
    }

    return m;
}

void parseLutBinary(std::span<const uint8_t> bytes,
                    LutHeader& out_header,
                    std::vector<uint16_t>& out_half_data,
                    const std::string& source_name) {
    if (bytes.size() < sizeof(LutHeader)) {
        throw std::runtime_error(source_name + ": file smaller than 64-byte LutHeader");
    }
    LutHeader hdr{};
    std::memcpy(&hdr, bytes.data(), sizeof(LutHeader));

    if (std::memcmp(hdr.magic, kLutMagic, 4) != 0) {
        throw std::runtime_error(source_name + ": bad magic (expected 'ALUT')");
    }
    if (hdr.version != kLutVersion) {
        throw std::runtime_error(source_name + ": unsupported ALUT version " + std::to_string(hdr.version) + " (expected 1)");
    }
    if (hdr.width == 0 || hdr.width > 4096 || hdr.height == 0 || hdr.height > 4096 ||
        hdr.layers == 0 || hdr.layers > 64 || hdr.channels != kLutChannels) {
        throw std::runtime_error(source_name + ": invalid ALUT dimensions or channels (channels must be 4)");
    }
    if (!std::isfinite(hdr.t_min) || !std::isfinite(hdr.t_max) ||
        !std::isfinite(hdr.x_min) || !std::isfinite(hdr.x_max) ||
        !std::isfinite(hdr.h_min) || !std::isfinite(hdr.h_max)) {
        throw std::runtime_error(source_name + ": non-finite ALUT domain bounds");
    }
    if (hdr.t_min < 0.0f || hdr.t_max <= hdr.t_min || hdr.x_max < hdr.x_min || hdr.h_max < hdr.h_min) {
        throw std::runtime_error(source_name + ": invalid/unordered ALUT domain bounds");
    }

    const size_t half_count = lutPayloadHalfCount(hdr);
    const size_t expected_bytes = sizeof(LutHeader) + half_count * sizeof(uint16_t);
    if (bytes.size() != expected_bytes) {
        throw std::runtime_error(source_name + ": byte size mismatch (got " + std::to_string(bytes.size()) +
                                 ", expected " + std::to_string(expected_bytes) + ")");
    }

    std::vector<uint16_t> payload(half_count);
    std::memcpy(payload.data(), bytes.data() + sizeof(LutHeader), half_count * sizeof(uint16_t));
    for (size_t i = 0; i < half_count; ++i) {
        if (!halfIsFinite(payload[i])) {
            throw std::runtime_error(source_name + ": FP16 NaN or Inf found in ALUT payload at element " + std::to_string(i));
        }
    }

    out_header = hdr;
    out_half_data = std::move(payload);
}

void parseMlpBinary(std::span<const uint8_t> bytes,
                    MlpHeader& out_header,
                    MlpNormStats& out_norm,
                    std::vector<uint16_t>& out_weight_half_data,
                    const std::string& source_name) {
    if (bytes.size() < sizeof(MlpHeader) + sizeof(MlpNormStats)) {
        throw std::runtime_error(source_name + ": file smaller than MlpHeader + MlpNormStats");
    }
    MlpHeader hdr{};
    std::memcpy(&hdr, bytes.data(), sizeof(MlpHeader));

    if (std::memcmp(hdr.magic, kMlpMagic, 4) != 0) {
        throw std::runtime_error(source_name + ": bad magic (expected 'AMLP')");
    }
    if (hdr.version != kMlpVersion) {
        throw std::runtime_error(source_name + ": unsupported AMLP version " + std::to_string(hdr.version) + " (expected 1)");
    }
    if (hdr.in_dim != kMlpInputDim || hdr.out_dim != kMlpOutputDim ||
        hdr.hidden_dim == 0 || hdr.hidden_dim > 256 ||
        hdr.num_hidden == 0 || hdr.num_hidden > 8) {
        throw std::runtime_error(source_name + ": invalid AMLP topology (expected in_dim=16, out_dim=8, hidden_dim in [1..256], num_hidden in [1..8])");
    }

    const size_t weight_halves = mlpWeightHalfCount(hdr);
    const size_t expected_bytes = sizeof(MlpHeader) + sizeof(MlpNormStats) + weight_halves * sizeof(uint16_t);
    if (bytes.size() != expected_bytes) {
        throw std::runtime_error(source_name + ": byte size mismatch (got " + std::to_string(bytes.size()) +
                                 ", expected " + std::to_string(expected_bytes) + ")");
    }

    MlpNormStats norm{};
    std::memcpy(&norm, bytes.data() + sizeof(MlpHeader), sizeof(MlpNormStats));
    for (uint32_t i = 0; i < kMlpInputDim; ++i) {
        if (!std::isfinite(norm.mean[i]) || !std::isfinite(norm.scale[i]) || !(norm.scale[i] > 0.0f)) {
            throw std::runtime_error(source_name + ": non-finite mean or non-positive scale at input " + std::to_string(i));
        }
    }

    std::vector<uint16_t> weights(weight_halves);
    std::memcpy(weights.data(), bytes.data() + sizeof(MlpHeader) + sizeof(MlpNormStats), weight_halves * sizeof(uint16_t));
    for (size_t i = 0; i < weight_halves; ++i) {
        if (!halfIsFinite(weights[i])) {
            throw std::runtime_error(source_name + ": FP16 NaN or Inf found in AMLP weight at element " + std::to_string(i));
        }
    }

    out_header = hdr;
    out_norm = norm;
    out_weight_half_data = std::move(weights);
}

Json parseValidationRefJson(const std::string& json_text, const std::string& source_name) {
    Json j = Json::parse(json_text);
    if (!j.isObject()) {
        throw std::runtime_error(source_name + ": validation_ref.json root must be a JSON object");
    }
    ensureAllJsonNumbersFinite(j, source_name);
    return j;
}

MaterialCard loadCardDirectory(const std::filesystem::path& card_dir) {
    if (!std::filesystem::exists(card_dir)) {
        throw std::runtime_error("Card path does not exist: " + card_dir.string());
    }

    std::filesystem::path dir = card_dir;
    std::filesystem::path card_json_path;
    if (std::filesystem::is_regular_file(card_dir)) {
        card_json_path = card_dir;
        dir = card_dir.parent_path();
    } else {
        card_json_path = dir / "card.json";
    }
    if (!std::filesystem::exists(card_json_path)) {
        throw std::runtime_error("Missing card.json in card directory: " + dir.string());
    }

    MaterialCard card = parseCardJson(readTextFile(card_json_path), card_json_path.string(), true);

    const std::filesystem::path lut_path = dir / "thermo_lut.bin";
    if (std::filesystem::exists(lut_path)) {
        const auto lut_bytes = readBinaryFile(lut_path);
        parseLutBinary(lut_bytes, card.lut_header, card.lut_half_data, lut_path.string());
        card.has_lut = true;
    }

    const std::filesystem::path mlp_path = dir / "kinetics_mlp.bin";
    if (std::filesystem::exists(mlp_path)) {
        const auto mlp_bytes = readBinaryFile(mlp_path);
        parseMlpBinary(mlp_bytes, card.mlp_header, card.mlp_norm, card.mlp_weight_half_data, mlp_path.string());
        card.has_mlp = true;
    }

    const std::filesystem::path ref_path = dir / "validation_ref.json";
    if (std::filesystem::exists(ref_path)) {
        card.validation_ref = parseValidationRefJson(readTextFile(ref_path), ref_path.string());
        card.has_validation_ref = true;
    }

    return card;
}

} // namespace engine
