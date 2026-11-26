// Historical commissions (levels), loaded from cards/commissions/levels.txt: who orders what,
// when, with which metal and money, and how the result is judged. The story and every number
// come from game/DESIGN.md and game/recherche/*.md; levels.txt says where.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace engine {

struct BellTarget {
    std::string name;
    float units = 0.0f;       // mass in the level's unit at full size, 0 = not recorded
    enum Kind { NONE, EXACT, CLASS, OCTAVE_BELOW, ANSWER } kind = NONE;
    float hz = 0.0f;          // EXACT: the strike note at full size
    int pitchClass = 0;       // CLASS: 0 = C ... 11 = B
    int ref = -1;             // OCTAVE_BELOW, ANSWER: index of the bell it relates to
    std::string noteText;     // as written, for the commission card
};

struct ChargeItem {
    std::string name;
    float maxUnits = 0.0f;    // 0 = as much as you like
    float tinLo = 0.0f;       // tin in %; tinLo < tinHi: unknown to the player, drawn deterministically at start
    float tinHi = 0.0f;
    float price = 0.0f;       // per unit, in the level's currency (0 = provided)
    std::string note;
    bool unknown() const { return tinHi > tinLo; }
};

struct Level {
    std::string id, era, year, place, title, ask, lesson, process = "bell", missing;
    std::vector<std::string> text, sources;
    std::string unitName = "kg";
    float unitKg = 1.0f;
    std::string currency;     // "d", "fl", "pf" or empty
    float budget = 0.0f, payMoney = 0.0f, payUnits = 0.0f;
    float scale = 1.0f;
    std::vector<BellTarget> bells;
    float massTol = 0.1f;
    float totalUnits = 0.0f;  // optional combined mass target across all bells (e.g. xanten-1372)
    float tin = 0.0f, tinTol = 1.5f;
    std::vector<ChargeItem> charge;
    std::string furnaceName = "Furnace";
    float furnaceKgPerHour = 11.0f, fuelPerKg = 0.82f;
    std::string fuelName = "charcoal";
    int furnaces = 1;
    float loss = 0.07f;
    float deadlineH = 0.0f;
    std::string deadlineText;
    bool assay = false;
    std::string event;
    float readyKg = 0.0f, readyTin = 20.0f;
    float pitX0 = 0.62f, pitX1 = 1.38f, ground = 0.86f;

    bool playable() const { return process == "bell"; }
    float massScale() const { return scale * scale * scale; }   // full-size kg per model kg
    float pitKgToUnits(float pitKg) const { return unitKg > 0.0f ? (pitKg * massScale() / unitKg) : 0.0f; }
    float unitsToPitKg(float units) const { return massScale() > 0.0f ? (units * unitKg / massScale()) : 0.0f; }
};

// Delivery state of a single bell target within an active commission.
struct TargetState {
    bool done = false;
    float hz = 0.0f;          // full-size strike note of the bell that fulfilled it
    float units = 0.0f;       // its full-size mass in the level's unit
};

// Measured properties of a struck bell passed to judgeBell().
struct BellSample {
    bool found = false;
    bool liquid = false;
    bool hot = false;
    bool lump = false;
    bool ringsClear = false;
    std::string verdict;      // human-readable acoustic verdict when !ringsClear
    float massKg = 0.0f;      // model/pit mass in kg (scaled by L.massScale() internally)
    float strikeHz = 0.0f;    // model/pit strike frequency in Hz (divided by L.scale internally)
    float trueTinPct = 20.0f; // actual tin % of the cast bronze
    double elapsedHours = 0.0; // elapsed heat-clock hours since commission start
};

struct JudgeResult {
    bool accepted = false;
    bool commissionComplete = false;
    int matchedTarget = -1;
    std::vector<std::string> lines;
};

// Reads the level file. On failure returns a single free-pit level and puts the reason in err.
std::vector<Level> loadLevels(const std::string& path, std::string& err);

// Deterministically draws hidden tin percentages for every ChargeItem in L using std::mt19937.
// If seed == 0, derives a stable FNV-1a seed from L.id.
std::vector<float> drawChargeTin(const Level& L, uint32_t seed = 0);

// Evaluates a struck bell against the commission at full size, enforcing individual bell targets,
// combined L.totalUnits (when > 0), pitch/interval targets (±10 ct), prescribed tin, clarity,
// and deadline. Updates targets in place when accepted.
JudgeResult judgeBell(const Level& L, const BellSample& sample, std::vector<TargetState>& targets);

// Money in the period's own way of writing it: "£13 13s 6d", "325 fl", "1,120 Pfennig".
std::string moneyText(const std::string& currency, float amount);
// Mass in the level's unit, e.g. "3,792 lb" or "138.65 Zentner".
std::string unitsText(const Level& L, float units);
// Musical note name with cents offset relative to A4 = 440 Hz, e.g. "E3 +25 ct".
std::string noteName(float hz);
// Cents from a frequency to the nearest note of a pitch class (any octave).
float centsToClass(float hz, int pitchClass);

// Standalone self-test validating levels.txt parsing, deterministic charge seeding,
// totalUnits judging (xanten-1372), and period formatters. Suitable for apps/verify.
bool selfTestLevels(const std::string& path);

}  // namespace engine
