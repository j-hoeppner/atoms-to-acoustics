#include "engine/levels.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <sstream>

namespace engine {
namespace {

std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return {};
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

std::vector<std::string> fields(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string f;
    while (std::getline(ss, f, '|')) out.push_back(trim(f));
    return out;
}

float num(const std::string& s) {
    return s.empty() ? 0.0f : std::strtof(s.c_str(), nullptr);
}

std::string fmtStr(const char* f, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return buf;
}

uint32_t fnv1a32(const std::string& s) {
    uint32_t h = 2166136261u;
    for (unsigned char c : s) {
        h ^= static_cast<uint32_t>(c);
        h *= 16777619u;
    }
    return h ? h : 1u;
}

// "E3+25" -> Hz; returns false if it is not a note.
bool parseNote(const std::string& s, float& hz, int& pc) {
    static constexpr char kNames[7] = {'C', 'D', 'E', 'F', 'G', 'A', 'B'};
    static constexpr int kSemis[7] = {0, 2, 4, 5, 7, 9, 11};
    if (s.empty()) return false;
    int k = -1;
    char ch = static_cast<char>(std::toupper(static_cast<unsigned char>(s[0])));
    for (int i = 0; i < 7; ++i) {
        if (ch == kNames[i]) k = i;
    }
    if (k < 0) return false;
    size_t p = 1;
    int semi = kSemis[k];
    if (p < s.size() && (s[p] == '#' || s[p] == 's')) {
        ++semi;
        ++p;
    } else if (p < s.size() && s[p] == 'b') {
        --semi;
        ++p;
    }
    pc = ((semi % 12) + 12) % 12;
    if (p >= s.size()) {
        hz = 0.0f;
        return true;  // pitch class only
    }
    int oct = static_cast<int>(std::strtol(s.c_str() + p, nullptr, 10));
    while (p < s.size() && (std::isdigit(static_cast<unsigned char>(s[p])) || s[p] == '-')) ++p;
    float cents = p < s.size() ? std::strtof(s.c_str() + p, nullptr) : 0.0f;
    float midi = 12.0f * static_cast<float>(oct + 1) + static_cast<float>(semi) + cents / 100.0f;
    hz = 440.0f * std::pow(2.0f, (midi - 69.0f) / 12.0f);
    return true;
}

BellTarget parseBell(const std::string& v) {
    auto f = fields(v);
    BellTarget b;
    b.name = !f.empty() ? f[0] : "Bell";
    b.units = f.size() > 1 ? num(f[1]) : 0.0f;
    std::string n = f.size() > 2 ? f[2] : "-";
    b.noteText = (n == "-") ? "" : n;
    if (n.rfind("class ", 0) == 0) {
        float hz = 0.0f;
        if (parseNote(trim(n.substr(6)), hz, b.pitchClass)) b.kind = BellTarget::CLASS;
    } else if (n.rfind("octave-below ", 0) == 0) {
        b.kind = BellTarget::OCTAVE_BELOW;
        b.ref = static_cast<int>(std::strtol(n.c_str() + 13, nullptr, 10)) - 1;
    } else if (n.rfind("answer ", 0) == 0) {
        b.kind = BellTarget::ANSWER;
        b.ref = static_cast<int>(std::strtol(n.c_str() + 7, nullptr, 10)) - 1;
    } else if (n != "-") {
        if (parseNote(n, b.hz, b.pitchClass) && b.hz > 0.0f) b.kind = BellTarget::EXACT;
    }
    return b;
}

ChargeItem parseCharge(const std::string& v) {
    auto f = fields(v);
    ChargeItem c;
    c.name = !f.empty() ? f[0] : "Metal";
    c.maxUnits = f.size() > 1 ? num(f[1]) : 0.0f;
    std::string tin = f.size() > 2 ? f[2] : "0";
    size_t dash = tin.find('-');
    if (dash != std::string::npos && dash > 0) {
        c.tinLo = num(tin.substr(0, dash));
        c.tinHi = num(tin.substr(dash + 1));
    } else {
        c.tinLo = c.tinHi = num(tin);
    }
    c.price = f.size() > 3 ? num(f[3]) : 0.0f;
    c.note = f.size() > 4 ? f[4] : "";
    return c;
}

void setField(Level& L, const std::string& k, const std::string& v) {
    auto f = fields(v);
    auto ws = [&](int i) {
        std::stringstream ss(v);
        std::string w;
        for (int j = 0; j <= i; ++j) {
            if (!(ss >> w)) return std::string();
        }
        return w;
    };
    if (k == "era") L.era = v;
    else if (k == "year") L.year = v;
    else if (k == "place") L.place = v;
    else if (k == "title") L.title = v;
    else if (k == "ask") L.ask = v;
    else if (k == "text") L.text.push_back(v);
    else if (k == "lesson") L.lesson = v;
    else if (k == "source") L.sources.push_back(v);
    else if (k == "process") L.process = v;
    else if (k == "missing") L.missing = v;
    else if (k == "unit") {
        L.unitName = ws(0);
        L.unitKg = num(ws(1));
    } else if (k == "currency") L.currency = v;
    else if (k == "budget") L.budget = num(v);
    else if (k == "pay") {
        L.payMoney = num(ws(0));
        L.payUnits = num(ws(1));
    } else if (k == "scale") L.scale = std::max(num(v), 0.1f);
    else if (k == "bell") L.bells.push_back(parseBell(v));
    else if (k == "mass_tol") L.massTol = num(v);
    else if (k == "total") L.totalUnits = num(v);
    else if (k == "tin") L.tin = num(v);
    else if (k == "tin_tol") L.tinTol = num(v);
    else if (k == "charge") L.charge.push_back(parseCharge(v));
    else if (k == "furnace") {
        L.furnaceName = !f.empty() ? f[0] : "Furnace";
        L.furnaceKgPerHour = f.size() > 1 ? std::max(num(f[1]), 0.1f) : 11.0f;
        L.fuelPerKg = f.size() > 2 ? num(f[2]) : 0.82f;
        L.fuelName = f.size() > 3 ? f[3] : "charcoal";
    } else if (k == "furnaces") L.furnaces = std::max(1, static_cast<int>(std::strtol(v.c_str(), nullptr, 10)));
    else if (k == "loss") L.loss = num(v);
    else if (k == "deadline") {
        L.deadlineH = !f.empty() ? num(f[0]) : 0.0f;
        L.deadlineText = f.size() > 1 ? f[1] : "";
    } else if (k == "assay") L.assay = std::strtol(v.c_str(), nullptr, 10) != 0;
    else if (k == "event") L.event = v;
    else if (k == "ready") {
        L.readyKg = !f.empty() ? num(f[0]) : 0.0f;
        L.readyTin = f.size() > 1 ? num(f[1]) : 20.0f;
    } else if (k == "pit") {
        L.pitX0 = num(ws(0));
        L.pitX1 = num(ws(1));
        L.ground = num(ws(2));
    } else {
        std::fprintf(stderr, "levels: unknown key '%s' in [%s]\n", k.c_str(), L.id.c_str());
    }
}

std::string thousands(long v) {
    std::string s = std::to_string(std::labs(v));
    for (int i = static_cast<int>(s.size()) - 3; i > 0; i -= 3) s.insert(static_cast<size_t>(i), ",");
    return (v < 0 ? "-" : "") + s;
}

}  // namespace

std::vector<Level> loadLevels(const std::string& path, std::string& err) {
    std::vector<Level> out;
    std::ifstream in(path);
    if (!in) {
        err = "Could not open " + path + "; only the free pit is available.";
        Level L;
        L.id = "sandbox";
        L.title = "Free pit";
        L.ask = "No commission";
        L.readyKg = 80.0f;
        L.tinTol = 0.0f;
        out.push_back(L);
        return out;
    }
    std::string line;
    int n = 0;
    while (std::getline(in, line)) {
        ++n;
        std::string t = trim(line);
        if (t.empty() || t[0] == '#') continue;
        if (t[0] == '[') {
            out.emplace_back();
            size_t close = t.find(']');
            out.back().id = trim(close == std::string::npos ? t.substr(1) : t.substr(1, close - 1));
            continue;
        }
        size_t eq = t.find('=');
        if (eq == std::string::npos || out.empty()) {
            std::fprintf(stderr, "levels: line %d ignored: %s\n", n, t.c_str());
            continue;
        }
        setField(out.back(), trim(t.substr(0, eq)), trim(t.substr(eq + 1)));
    }
    // Sanity: keep legacy pit bounds clamped and guard forward bell references.
    for (auto& L : out) {
        L.pitX0 = std::clamp(L.pitX0, 0.2f, 0.9f);
        L.pitX1 = std::clamp(L.pitX1, L.pitX0 + 0.5f, 1.8f);
        L.ground = std::clamp(L.ground, 0.6f, 1.05f);
        for (size_t i = 0; i < L.bells.size(); ++i) {
            if (L.bells[i].ref >= static_cast<int>(i)) L.bells[i].kind = BellTarget::NONE;
        }
    }
    if (out.empty()) err = path + " holds no levels.";
    return out;
}

std::vector<float> drawChargeTin(const Level& L, uint32_t seed) {
    uint32_t s = (seed != 0u) ? seed : fnv1a32(L.id);
    std::mt19937 rng(s);
    std::vector<float> out;
    out.reserve(L.charge.size());
    for (const ChargeItem& it : L.charge) {
        if (it.unknown()) {
            std::uniform_real_distribution<float> dist(it.tinLo, it.tinHi);
            out.push_back(dist(rng));
        } else {
            out.push_back(it.tinLo);
        }
    }
    return out;
}

JudgeResult judgeBell(const Level& L, const BellSample& sample, std::vector<TargetState>& targets) {
    static constexpr const char* kOk = "\xE2\x9C\x93 ";
    static constexpr const char* kNo = "\xE2\x9C\x95 ";
    static constexpr const char* kPitchNames[12] = {"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"};

    JudgeResult res;
    if (targets.size() != L.bells.size()) targets.resize(L.bells.size());
    if (L.bells.empty() || !sample.found || sample.liquid || sample.hot) return res;
    if (sample.lump) {
        res.lines.push_back(std::string(kNo) + "Not a bell: nothing to deliver.");
        return res;
    }

    const float units = L.pitKgToUnits(sample.massKg);
    const float hz = L.scale > 0.0f ? (sample.strikeHz / L.scale) : sample.strikeHz;
    const bool clear = sample.ringsClear;

    // Pick the best matching bell target: prefer open targets with closest weight match.
    int best = -1;
    float bestErr = 1e9f;
    for (int pass = 0; pass < 2 && best < 0; ++pass) {
        for (size_t i = 0; i < L.bells.size(); ++i) {
            if (pass == 0 && targets[i].done) continue;
            float err = L.bells[i].units > 0.0f ? std::fabs(units / L.bells[i].units - 1.0f) : 0.5f;
            if (err < bestErr) {
                bestErr = err;
                best = static_cast<int>(i);
            }
        }
    }
    if (best < 0) return res;
    res.matchedTarget = best;

    const BellTarget& T = L.bells[static_cast<size_t>(best)];
    res.lines.push_back(L.scale != 1.0f
                            ? fmtStr("%s: %s at full size (cast at 1:%g)", T.name.c_str(), unitsText(L, units).c_str(), L.scale)
                            : fmtStr("%s: %s", T.name.c_str(), unitsText(L, units).c_str()));

    bool massOk = units > 0.0f;
    if (T.units > 0.0f) {
        float e = units / T.units - 1.0f;
        massOk = std::fabs(e) <= L.massTol;
        res.lines.push_back(fmtStr("%sWeight %+.0f %% against the %s asked", massOk ? kOk : kNo, e * 100.0f,
                                   unitsText(L, T.units).c_str()));
    }

    // Enforce combined mass target (L.totalUnits, e.g. xanten-1372: two bells totalling 1,250 lb).
    if (L.totalUnits > 0.0f && !targets[static_cast<size_t>(best)].done) {
        float deliveredUnits = 0.0f;
        size_t openCount = 0;
        for (size_t i = 0; i < targets.size(); ++i) {
            if (targets[i].done) deliveredUnits += targets[i].units;
            else ++openCount;
        }
        const float newTotal = deliveredUnits + units;
        const float totalErr = newTotal / L.totalUnits - 1.0f;
        if (openCount <= 1) {
            // Final bell completes the set: total mass must land within ±massTol.
            bool totalOk = std::fabs(totalErr) <= L.massTol;
            massOk = massOk && totalOk;
            res.lines.push_back(fmtStr("%sCombined weight %s (%+.0f %% against %s total)", totalOk ? kOk : kNo,
                                       unitsText(L, newTotal).c_str(), totalErr * 100.0f,
                                       unitsText(L, L.totalUnits).c_str()));
        } else {
            // Earlier bell: cannot already exceed the total budget + tolerance.
            bool underCap = totalErr <= L.massTol;
            massOk = massOk && underCap;
            res.lines.push_back(fmtStr("%sRunning total %s of %s asked", underCap ? kOk : kNo,
                                       unitsText(L, newTotal).c_str(), unitsText(L, L.totalUnits).c_str()));
        }
    }

    bool noteOk = true;
    const std::string nn = noteName(hz);
    switch (T.kind) {
    case BellTarget::EXACT: {
        float c = (hz > 0.0f && T.hz > 0.0f) ? 1200.0f * std::log2(hz / T.hz) : 1e9f;
        noteOk = std::fabs(c) <= 10.0f;
        res.lines.push_back(fmtStr("%sNote %s at full size, %+.0f ct from %s", noteOk ? kOk : kNo, nn.c_str(), c,
                                   noteName(T.hz).c_str()));
        break;
    }
    case BellTarget::CLASS: {
        float c = centsToClass(hz, T.pitchClass);
        noteOk = std::fabs(c) <= 10.0f;
        res.lines.push_back(fmtStr("%sNote %s at full size, %+.0f ct from %s", noteOk ? kOk : kNo, nn.c_str(), c,
                                   kPitchNames[T.pitchClass]));
        break;
    }
    case BellTarget::OCTAVE_BELOW:
    case BellTarget::ANSWER: {
        if (T.ref < 0 || static_cast<size_t>(T.ref) >= targets.size() || !targets[static_cast<size_t>(T.ref)].done) {
            noteOk = false;
            res.lines.push_back(fmtStr("%sBell %d must be delivered first: this one is judged against it", kNo, T.ref + 1));
            break;
        }
        const TargetState& ref = targets[static_cast<size_t>(T.ref)];
        float c = (hz > 0.0f && ref.hz > 0.0f) ? 1200.0f * std::log2(ref.hz / hz) : 1e9f;
        if (T.kind == BellTarget::OCTAVE_BELOW) {
            noteOk = std::fabs(c - 1200.0f) <= 10.0f;
            res.lines.push_back(fmtStr("%s%.0f cents below bell %d (an octave is 1,200)", noteOk ? kOk : kNo, c, T.ref + 1));
        } else {
            static constexpr float kIv[4] = {0.0f, 500.0f, 700.0f, 1200.0f};
            static constexpr const char* kIvNames[4] = {"unison", "fourth", "fifth", "octave"};
            int k = 0;
            for (int q = 1; q < 4; ++q) {
                if (std::fabs(std::fabs(c) - kIv[q]) < std::fabs(std::fabs(c) - kIv[k])) k = q;
            }
            float dev = std::fabs(c) - kIv[k];
            noteOk = std::fabs(dev) <= 10.0f;
            res.lines.push_back(fmtStr("%sA %s %s bell %d, %+.0f ct off", noteOk ? kOk : kNo, kIvNames[k],
                                       c >= 0.0f ? "below" : "above", T.ref + 1, dev));
        }
        break;
    }
    default:
        res.lines.push_back(fmtStr("Note %s at full size", nn.c_str()));
        break;
    }

    bool tinOk = true;
    if (L.tin > 0.0f && L.tinTol > 0.0f) {
        tinOk = std::fabs(sample.trueTinPct - L.tin) <= L.tinTol;
        res.lines.push_back(fmtStr("%sTin %.1f %% by analysis, %.0f %% asked", tinOk ? kOk : kNo, sample.trueTinPct, L.tin));
    }

    res.lines.push_back(clear ? std::string(kOk) + "Rings clear"
                              : std::string(kNo) + (sample.verdict.empty() ? "Does not ring clear." : sample.verdict));

    if (L.payMoney > 0.0f && L.payUnits > 0.0f) {
        res.lines.push_back(fmtStr("Paid by weight: %s", moneyText(L.currency, units / L.payUnits * L.payMoney).c_str()));
    }
    if (L.deadlineH > 0.0f) {
        double h = sample.elapsedHours;
        res.lines.push_back(h <= static_cast<double>(L.deadlineH)
                                ? fmtStr("%sIn time: day %.0f of %.0f", kOk, std::floor(h / 24.0) + 1.0,
                                         static_cast<double>(L.deadlineH) / 24.0)
                                : fmtStr("%sLate by %.1f days (%s)", kNo, (h - static_cast<double>(L.deadlineH)) / 24.0,
                                         L.deadlineText.c_str()));
    }

    const bool ok = massOk && noteOk && tinOk && clear;
    if (ok && !targets[static_cast<size_t>(best)].done) {
        targets[static_cast<size_t>(best)] = {true, hz, units};
        res.accepted = true;
        res.commissionComplete = std::all_of(targets.begin(), targets.end(), [](const TargetState& t) { return t.done; });
        res.lines.insert(res.lines.begin(), fmtStr("Accepted: %s", T.name.c_str()));
    } else {
        res.lines.insert(res.lines.begin(),
                         ok ? fmtStr("%s is delivered already", T.name.c_str())
                            : fmtStr("Not accepted as %s", T.name.c_str()));
    }
    return res;
}

std::string moneyText(const std::string& currency, float amount) {
    char buf[64];
    if (currency == "d") {
        // £ s d, rounded to the halfpenny, as the historical accounts write it.
        long half = std::lround(amount * 2.0f);
        bool neg = half < 0;
        half = std::labs(half);
        long d = half / 2;
        long pounds = d / 240;
        long sh = (d % 240) / 12;
        long pence = d % 12;
        std::string s = neg ? "-" : "";
        if (pounds) s += "\xC2\xA3" + std::to_string(pounds) + " ";
        if (pounds || sh) s += std::to_string(sh) + "s ";
        s += std::to_string(pence) + (half % 2 ? "\xC2\xBD" : "") + "d";
        return s;
    }
    if (currency == "fl") {
        std::snprintf(buf, sizeof(buf), amount < 100.0f ? "%.1f fl" : "%.0f fl", amount);
        return buf;
    }
    if (currency == "pf") return thousands(std::lround(amount)) + " Pfennig";
    std::snprintf(buf, sizeof(buf), "%.0f", amount);
    return buf;
}

std::string unitsText(const Level& L, float units) {
    char buf[64];
    if (units >= 1000.0f) return thousands(std::lround(units)) + " " + L.unitName;
    if (units >= 100.0f || std::fabs(units - std::round(units)) < 0.05f) {
        std::snprintf(buf, sizeof(buf), "%.0f %s", units, L.unitName.c_str());
    } else {
        std::snprintf(buf, sizeof(buf), "%.1f %s", units, L.unitName.c_str());
    }
    return buf;
}

std::string noteName(float hz) {
    if (hz <= 0.0f) return "-";
    static constexpr const char* kNames[12] = {"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"};
    float midi = 69.0f + 12.0f * std::log2(hz / 440.0f);
    int n = static_cast<int>(std::lround(midi));
    int cents = static_cast<int>(std::lround((midi - static_cast<float>(n)) * 100.0f));
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%s%d %+d ct", kNames[((n % 12) + 12) % 12], n / 12 - 1, cents);
    return buf;
}

float centsToClass(float hz, int pitchClass) {
    if (hz <= 0.0f) return 1e9f;
    float midi = 69.0f + 12.0f * std::log2(hz / 440.0f);
    float d = midi - static_cast<float>(pitchClass);
    d -= 12.0f * std::round(d / 12.0f);
    return d * 100.0f;
}

bool selfTestLevels(const std::string& path) {
    std::string err;
    auto levels = loadLevels(path, err);
    if (!err.empty()) {
        std::fprintf(stderr, "selfTestLevels: loadLevels failed: %s\n", err.c_str());
        return false;
    }
    if (levels.size() != 24) {
        std::fprintf(stderr, "selfTestLevels: expected 24 blocks, got %zu\n", levels.size());
        return false;
    }

    size_t playableCount = 0;
    size_t stubCount = 0;
    const Level* xanten = nullptr;
    const Level* bridgwater = nullptr;
    const Level* erfurt = nullptr;
    const Level* kaiser = nullptr;
    for (const auto& L : levels) {
        if (L.id.empty()) {
            std::fprintf(stderr, "selfTestLevels: empty level id\n");
            return false;
        }
        if (L.playable()) ++playableCount;
        else ++stubCount;
        if (L.id == "xanten-1372") xanten = &L;
        if (L.id == "bridgwater-1318") bridgwater = &L;
        if (L.id == "erfurt-1497") erfurt = &L;
        if (L.id == "kaiserglocke-1874") kaiser = &L;
    }
    // 1 sandbox + 18 historical bell commissions = 19 playable; 5 future-craft stubs.
    if (playableCount != 19 || stubCount != 5) {
        std::fprintf(stderr, "selfTestLevels: expected 19 playable / 5 stubs, got %zu / %zu\n", playableCount, stubCount);
        return false;
    }
    if (!xanten || !bridgwater || !erfurt || !kaiser) {
        std::fprintf(stderr, "selfTestLevels: missing expected benchmark commissions\n");
        return false;
    }

    // Verify deterministic mt19937 charge tin seeding (reproducible and strictly within [tinLo, tinHi]).
    auto tinA = drawChargeTin(*bridgwater, 1318u);
    auto tinB = drawChargeTin(*bridgwater, 1318u);
    if (tinA != tinB || tinA.size() != bridgwater->charge.size()) {
        std::fprintf(stderr, "selfTestLevels: drawChargeTin not deterministic\n");
        return false;
    }
    for (size_t i = 0; i < bridgwater->charge.size(); ++i) {
        if (tinA[i] < bridgwater->charge[i].tinLo || tinA[i] > bridgwater->charge[i].tinHi) {
            std::fprintf(stderr, "selfTestLevels: drawChargeTin out of range for %s\n", bridgwater->charge[i].name.c_str());
            return false;
        }
    }

    // Verify totalUnits judging fix on xanten-1372 (2 bells totalling 1,250 lb +/- 10%).
    {
        std::vector<TargetState> targets(xanten->bells.size());
        BellSample b1{};
        b1.found = true;
        b1.ringsClear = true;
        b1.massKg = xanten->unitsToPitKg(700.0f);
        b1.strikeHz = 440.0f;
        auto r1 = judgeBell(*xanten, b1, targets);
        if (!r1.accepted || r1.commissionComplete) {
            std::fprintf(stderr, "selfTestLevels: xanten bell 1 (700 lb) should be accepted\n");
            return false;
        }

        // Second bell of 200 lb -> total 900 lb (-28% vs 1250 lb) must be REJECTED!
        BellSample b2Bad = b1;
        b2Bad.massKg = xanten->unitsToPitKg(200.0f);
        auto r2Bad = judgeBell(*xanten, b2Bad, targets);
        if (r2Bad.accepted) {
            std::fprintf(stderr, "selfTestLevels: xanten bell 2 (total 900 lb) should be rejected by totalUnits\n");
            return false;
        }

        // Second bell of 550 lb -> total 1250 lb (0% error) must be ACCEPTED and complete the commission!
        BellSample b2Ok = b1;
        b2Ok.massKg = xanten->unitsToPitKg(550.0f);
        auto r2Ok = judgeBell(*xanten, b2Ok, targets);
        if (!r2Ok.accepted || !r2Ok.commissionComplete) {
            std::fprintf(stderr, "selfTestLevels: xanten bell 2 (total 1250 lb) should complete commission\n");
            return false;
        }
    }

    // Verify exact note parsing & pitch-class cents helper (Gloriosa E3+25, Kaiserglocke class C).
    if (erfurt->bells.empty() || erfurt->bells[0].kind != BellTarget::EXACT ||
        std::fabs(centsToClass(261.6256f, 0)) > 0.5f) {
        std::fprintf(stderr, "selfTestLevels: note parsing / centsToClass check failed\n");
        return false;
    }
    if (kaiser->bells.empty() || kaiser->bells[0].kind != BellTarget::CLASS || kaiser->bells[0].pitchClass != 0 ||
        !kaiser->assay) {
        std::fprintf(stderr, "selfTestLevels: kaiserglocke target/assay check failed\n");
        return false;
    }

    // Verify historical currency formatting (£13 13s 6d == 3282 d).
    if (moneyText("d", 3282.0f) != "\xC2\xA3" "13 13s 6d") {
        std::fprintf(stderr, "selfTestLevels: moneyText(d, 3282) mismatch: '%s'\n", moneyText("d", 3282.0f).c_str());
        return false;
    }
    return true;
}

}  // namespace engine
