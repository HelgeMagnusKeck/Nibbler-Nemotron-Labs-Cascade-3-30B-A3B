// schema_tests.cpp - the JSON schema compiler (src/grammar/json_schema.h) against the reference recognizer
// (gbnf_oracle.h) and a validator of its own (schema_check.h): the corpus in schemas/ (valid documents accepted in
// three spellings, invalid ones refused, random documents from each grammar valid), number and pattern grammars
// against exact predicates, constrained strings inside a tool call ('<' free, no call tag), strict-mode errors,
// golden grammar texts, and the oracle itself.
// Usage: schema_tests [section ...] [--update-goldens]; sections: oracle golden corpus numbers strings call strict.
//        schema_tests --print-call raw|json <schema>: the grammar of a string parameter inside a tool call.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "src/grammar/json_schema.h"
#include "src/grammar/schema_compiler.h"
#include "src/json/json.h"
#include "tests/grammar/gbnf_oracle.h"
#include "tests/grammar/schema_check.h"

#ifndef FP4_REPO_DIR
#error FP4_REPO_DIR must be set by CMake
#endif

namespace {

using namespace fp4;
using grammar::oracle::Grammar;
using grammar::oracle::symbols;

int g_checks = 0, g_failed = 0;

void expect(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    if (g_failed <= 60) std::printf("  FAIL %s\n", what.c_str());
}

std::string read_file(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::string shorten(std::string s, size_t n = 160) {
    for (char& c : s)
        if (c == '\n') c = ' ';
    return s.size() > n ? s.substr(0, n) + "..." : s;
}

struct Parsed {
    std::string text;
    json::Document doc;
    bool parse(std::string t) {
        text = std::move(t);
        return doc.parse(text);
    }
    const json::Value& root() const { return doc.root(); }
};

std::string dump(const json::Value& v, int form) {
    std::string out;
    json::DumpOptions o;
    o.ensure_ascii = false;
    if (form == 0) {
        o.item_separator = ",";
        o.key_separator = ":";
    } else if (form == 2) {
        o.indent = "  ";
    }
    json::dump(v, out, o);
    return out;
}

size_t count_rules(const std::string& gbnf) {
    size_t n = 0;
    for (size_t at = 0; (at = gbnf.find(" ::= ", at)) != std::string::npos; ++at) ++n;
    return n;
}

// Compiles `schema_text` and loads the result into the oracle; false (and a failure) when either step fails.
bool compile(std::string_view schema_text, bool strict, Grammar& g, std::string& gbnf, const std::string& what) {
    Parsed s;
    if (!s.parse(std::string(schema_text))) {
        expect(false, what + ": schema text does not parse");
        return false;
    }
    std::string err;
    gbnf.clear();
    if (!grammar::schema_rules(s.root(), "json", {strict}, gbnf, err)) {
        expect(false, what + ": compile: " + err);
        return false;
    }
    if (!g.load(gbnf, err, "json")) {
        expect(false, what + ": oracle load: " + err + "\n" + shorten(gbnf, 2000));
        return false;
    }
    return true;
}

bool accepts(const Grammar& g, std::string_view text) { return g.match(symbols(text)); }

// The JSON text of a string value (json.dumps, non-ASCII as it is).
std::string json_text(std::string_view s) {
    std::string out;
    json::dump(json::Value::string(s), out, {.ensure_ascii = false});
    return out;
}

Grammar::GenOptions gen_options() {
    Grammar::GenOptions o;
    o.max_len = 2000;
    o.bmp_only = sizeof(wchar_t) == 2;   // std::wregex on Windows works in UTF-16 units
    return o;
}

// ---- the oracle itself ----

void test_oracle() {
    struct Case {
        const char* gbnf;
        std::vector<std::string> yes, no, prefix_yes, prefix_no;
    };
    const Case cases[] = {
        {"root ::= \"a\" b* | \"c\"\nb ::= [x-z]\n", {"a", "axyz", "c"}, {"", "ac", "cx", "aw"}, {"", "ax"}, {"b", "cc"}},
        {"root ::= x{2,3} \"!\"\nx ::= \"ab\" | [0-9]\n", {"ab1!", "1ab2!", "123!"}, {"1!", "1234!", "ab!"}, {"a", "ab1"},
         {"1!"}},
        {"root ::= [^a-c\\n] [\\u00e9-\\u00ea] .\n", {"d\xc3\xa9x", "z\xc3\xaa\xe2\x82\xac"}, {"a\xc3\xa9x", "\n\xc3\xa9x"},
         {"d\xc3"}, {"d\xc3\xa8"}},
        {"# comment\nroot ::= ( \"<\" <[5]> )+ \"\\x41\" # end\n", {}, {}, {}, {}},
        {"root ::= item (\",\" item)*\nitem ::= \"[\" root? \"]\"\n", {"[]", "[[]]", "[],[[],[]]"}, {"[", "[],", "[[]"},
         {"[[", "[],["}, {"]"}},
        {"root ::= \"x\"{0}\n", {""}, {"x"}, {}, {}},
    };
    int k = 0;
    std::mt19937_64 rng(7);
    for (const Case& c : cases) {
        ++k;
        Grammar g;
        std::string err;
        const bool loaded = g.load(c.gbnf, err);
        expect(loaded, "oracle case " + std::to_string(k) + " loads: " + err);
        if (!loaded) continue;
        for (const std::string& s : c.yes) expect(g.match(symbols(s)), "oracle case " + std::to_string(k) + " matches " + s);
        for (const std::string& s : c.no) expect(!g.match(symbols(s)), "oracle case " + std::to_string(k) + " refuses " + s);
        for (const std::string& s : c.prefix_yes)
            expect(g.prefix(symbols(s)), "oracle case " + std::to_string(k) + " prefix " + s);
        for (const std::string& s : c.prefix_no)
            expect(!g.prefix(symbols(s)), "oracle case " + std::to_string(k) + " not prefix " + s);
        for (int i = 0; i < 50; ++i) {
            const std::vector<int32_t> s = g.generate(rng, {});
            expect(g.match(s), "oracle case " + std::to_string(k) + " generated " + grammar::oracle::text(s));
        }
    }
    {   // tokens
        Grammar g;
        std::string err;
        expect(g.load("root ::= \"a\" <[248046]>\n", err), "token grammar loads");
        std::vector<int32_t> in = symbols("a");
        expect(!g.match(in) && g.prefix(in), "token pending");
        in.push_back(grammar::oracle::kToken + 248046);
        expect(g.match(in), "token matches");
        in.back() = grammar::oracle::kToken + 248045;
        expect(!g.match(in), "other token refused");
        expect(!g.match(symbols("a<[248046]>")), "token text is not the token");
    }
    const char* bad[] = {
        "root ::= a\na ::= a \"x\" | \"y\"\n",       // left recursion
        "root ::= b? root \"x\" | \"y\"\n",           // left recursion through a nullable part
        "root ::= missing\n",                          // undefined
        "root ::= \"a\" root\n",                       // no finite text
        "root ::= \"a\"\nroot ::= \"b\"\n",           // defined twice
        "root ::= \"a\n",                              // open literal
        "root ::= [z-a]\n",                            // bad range
        "other ::= \"a\"\n",                           // no root
    };
    for (const char* b : bad) {
        Grammar g;
        std::string err;
        expect(!g.load(b, err), std::string("oracle refuses: ") + shorten(b));
    }
}

// ---- golden grammar texts ----

void test_golden(const std::string& repo, bool update) {
    const char* names[] = {"openai_user_data", "openai_linked_list", "openai_weather", "enums_mixed", "optional_props"};
    for (const char* name : names) {
        Parsed entry;
        if (!entry.parse(read_file(repo + "/tests/grammar/schemas/" + name + ".json"))) {
            expect(false, std::string("golden: corpus file ") + name);
            continue;
        }
        std::string gbnf, err;
        if (!grammar::schema_rules(entry.root()["schema"], "json", {}, gbnf, err)) {
            expect(false, std::string("golden: compile ") + name + ": " + err);
            continue;
        }
        const std::string path = repo + "/tests/grammar/golden/" + name + ".gbnf";
        if (update) {
            std::filesystem::create_directories(repo + "/tests/grammar/golden");
            std::ofstream(path, std::ios::binary) << gbnf;
            std::printf("  wrote %s\n", path.c_str());
            continue;
        }
        const std::string want = read_file(path);
        expect(want == gbnf, std::string("golden ") + name + " (run with --update-goldens after checking the change)");
    }
}

// ---- the corpus ----

struct SizeRow {
    std::string name;
    size_t rules, bytes;
    int valid, invalid, random;
    double compile_us;
};

void test_corpus(const std::string& repo, std::vector<SizeRow>& sizes) {
    std::vector<std::filesystem::path> files;
    for (const auto& e : std::filesystem::directory_iterator(repo + "/tests/grammar/schemas"))
        if (e.path().extension() == ".json") files.push_back(e.path());
    std::sort(files.begin(), files.end());
    expect(files.size() >= 20, "corpus has at least 20 schemas");
    std::mt19937_64 rng(2026);
    for (const auto& f : files) {
        const std::string name = f.stem().string();
        Parsed entry;
        if (!entry.parse(read_file(f))) {
            expect(false, name + ": file does not parse");
            continue;
        }
        const json::Value& e = entry.root();
        const json::Value& schema = e["schema"];
        const bool strict = e.find("strict") ? e["strict"].as_bool() : true;
        std::string gbnf, err;
        const auto c0 = std::chrono::steady_clock::now();
        bool compiled = true;
        for (int rep = 0; rep < 20 && compiled; ++rep) {   // mean of 20: the compile time alone
            gbnf.clear();
            compiled = grammar::schema_rules(schema, "json", {strict}, gbnf, err);
        }
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - c0).count() / 20;
        if (!compiled) {
            expect(false, name + ": compile: " + err);
            continue;
        }
        Grammar g;
        if (!g.load(gbnf, err, "json")) {
            expect(false, name + ": oracle load: " + err);
            continue;
        }
        SizeRow row{name, count_rules(gbnf), gbnf.size(), 0, 0, 0, us};
        for (const json::Value& v : e["valid"].items()) {
            for (int form = 0; form < 3; ++form) {
                const std::string t = dump(v, form);
                expect(accepts(g, t), name + ": valid document refused: " + shorten(t));
                grammar::check::Node n;
                std::string why;
                if (form == 1)
                    expect(grammar::check::read_json(t, n) && grammar::check::validate(schema, schema, n, why),
                           name + ": the validator refuses a valid document: " + why + " " + shorten(t));
            }
            ++row.valid;
        }
        for (const json::Value& v : e["invalid"].items()) {
            for (int form = 0; form < 3; ++form) {
                const std::string t = dump(v, form);
                expect(!accepts(g, t), name + ": invalid document accepted: " + shorten(t));
            }
            grammar::check::Node n;
            std::string why;
            const std::string t = dump(v, 1);
            expect(grammar::check::read_json(t, n) && !grammar::check::validate(schema, schema, n, why),
                   name + ": the validator accepts an invalid document: " + shorten(t));
            ++row.invalid;
        }
        // random documents from the grammar: JSON our reader takes, valid by the schema (without strict the
        // grammar is looser on purpose: JSON only)
        const auto options = gen_options();
        for (int i = 0; i < 1000; ++i) {
            const std::vector<int32_t> s = g.generate(rng, options);
            const std::string t = grammar::oracle::text(s);
            json::Document d;
            grammar::check::Node n;
            std::string why;
            const bool ok = d.parse(t) && grammar::check::read_json(t, n) &&
                            (!strict || grammar::check::validate(schema, schema, n, why));
            expect(ok, name + ": random document " + std::to_string(i) + " not valid: " + why + " " + shorten(t, 400));
            if (i < 20) expect(g.match(s), name + ": the oracle does not match its own document");
            ++row.random;
        }
        // the same schema as a whole answer
        std::string whole;
        expect(grammar::response_format_gbnf(&schema, {strict}, 248046, whole, err), name + ": response_format: " + err);
        Grammar w;
        if (w.load(whole, err) && e["valid"].size() > 0) {
            std::vector<int32_t> in = symbols(" \n" + dump(e["valid"][0], 2) + "\n");
            in.push_back(grammar::oracle::kToken + 248046);
            expect(w.match(in), name + ": response_format refuses a valid answer");
        }
        sizes.push_back(row);
    }
}

// ---- numbers ----

std::string int_text(long long v) { return std::to_string(v); }

void test_numbers() {
    std::mt19937_64 rng(11);
    std::uniform_int_distribution<int> coin(0, 1), pick(0, 99);
    // integers: bounds (inclusive, exclusive, fractional), steps
    const int steps[] = {1, 1, 1, 2, 3, 5, 7, 10, 12, 25, 50, 100, 1000, 30};
    int cases = 0, values = 0;
    for (int c = 0; c < 300; ++c) {
        const bool has_lo = pick(rng) < 85, has_hi = pick(rng) < 85;
        const int scale = c < 150 ? 1000 : c < 250 ? 100000000 : 2000000000;
        std::uniform_int_distribution<long long> d(-scale, scale);
        long long lo = d(rng), hi = d(rng);
        if (lo > hi && pick(rng) < 80) std::swap(lo, hi);
        const bool lo_ex = coin(rng), hi_ex = coin(rng), lo_half = pick(rng) < 15, hi_half = pick(rng) < 15;
        const int step = steps[static_cast<size_t>(pick(rng)) % std::size(steps)];
        std::string s = "{\"type\":\"integer\"";
        const auto bound = [](long long v, bool half) { return half ? std::to_string(v) + ".5" : std::to_string(v); };
        if (has_lo) s += std::string(",\"") + (lo_ex ? "exclusiveMinimum" : "minimum") + "\":" + bound(lo, lo_half);
        if (has_hi) s += std::string(",\"") + (hi_ex ? "exclusiveMaximum" : "maximum") + "\":" + bound(hi, hi_half);
        if (step != 1) s += ",\"multipleOf\":" + std::to_string(step);
        s += "}";
        // the exact predicate; a bound "x.5" is compared doubled (2v against 2x +- 1)
        const auto lo_ok = [&](long long v) {
            const long long a = 2 * v, b = 2 * lo + (lo_half ? (lo < 0 ? -1 : 1) : 0);
            return !has_lo || (lo_ex ? a > b : a >= b);
        };
        const auto hi_ok = [&](long long v) {
            const long long a = 2 * v, b = 2 * hi + (hi_half ? (hi < 0 ? -1 : 1) : 0);
            return !has_hi || (hi_ex ? a < b : a <= b);
        };
        const auto ok = [&](long long v) { return lo_ok(v) && hi_ok(v) && v % step == 0; };
        Parsed p;
        p.parse(s);
        std::string gbnf, err;
        const bool compiled = grammar::schema_rules(p.root(), "json", {}, gbnf, err);
        // a range with no multiple of the step is a schema that allows nothing: an error is right then
        bool any = !has_lo || !has_hi;
        if (!any) {
            long long first = lo - 2;
            while (!lo_ok(first)) ++first;
            long long m = first % step == 0 ? first : first + (step - ((first % step) + step) % step);
            any = hi_ok(m);
        }
        if (!compiled) {
            expect(!any && err.find("allows no") != std::string::npos, "numbers: " + s + ": " + err);
            continue;
        }
        expect(any, "numbers: " + s + " compiles but allows nothing");
        Grammar g;
        if (!g.load(gbnf, err, "json")) {
            expect(false, "numbers: oracle load " + s + ": " + err);
            continue;
        }
        ++cases;
        std::vector<long long> probe;
        for (long long base : {lo, hi, 0LL})
            for (long long k = -40; k <= 40; ++k) probe.push_back(base + k);
        std::uniform_int_distribution<long long> wide(-3LL * scale, 3LL * scale);
        for (int k = 0; k < 60; ++k) probe.push_back(wide(rng));
        for (long long v : probe) {
            ++values;
            expect(accepts(g, int_text(v)) == ok(v), "numbers: " + s + " value " + int_text(v));
        }
        for (const char* t : {"01", "+1", "1.0", "1e2", "--1", "", "- 1"}) expect(!accepts(g, t), "numbers: " + s + " refuses " + t);
    }
    std::printf("  integer ranges: %d schemas, %d values\n", cases, values);

    // decimals: bounds with up to 3 fraction digits, at most 0-2 fraction digits written (multipleOf 10^-k)
    int dcases = 0, dvalues = 0;
    for (int c = 0; c < 300; ++c) {
        std::uniform_int_distribution<long long> d(-200000, 200000);   // in thousandths
        long long lo = d(rng), hi = d(rng);
        if (lo > hi) std::swap(lo, hi);
        if (pick(rng) < 30) hi = lo + pick(rng);   // narrow ranges
        const bool has_lo = pick(rng) < 85, has_hi = pick(rng) < 85, lo_ex = coin(rng), hi_ex = coin(rng);
        const int frac = pick(rng) % 4 - 1;   // -1: any number of digits
        const auto thou = [](long long v) {
            std::string s = v < 0 ? "-" : "";
            const long long a = v < 0 ? -v : v;
            s += std::to_string(a / 1000);
            const long long f = a % 1000;
            if (f) {
                char buf[8];
                std::snprintf(buf, sizeof buf, ".%03lld", f);
                std::string t = buf;
                while (t.back() == '0') t.pop_back();
                s += t;
            }
            return s == "-0" ? std::string("0") : s;
        };
        std::string s = "{\"type\":\"number\"";
        if (has_lo) s += std::string(",\"") + (lo_ex ? "exclusiveMinimum" : "minimum") + "\":" + thou(lo);
        if (has_hi) s += std::string(",\"") + (hi_ex ? "exclusiveMaximum" : "maximum") + "\":" + thou(hi);
        if (frac == 0) s += ",\"multipleOf\":1";
        if (frac > 0) s += std::string(",\"multipleOf\":") + (frac == 1 ? "0.1" : "0.01");
        s += "}";
        Parsed p;
        p.parse(s);
        std::string gbnf, err;
        // whether any value fits: in thousandths, multiples of 10^(3 - frac) (any thousandth or between: frac < 0)
        bool any = !has_lo || !has_hi;
        if (!any && frac < 0) any = lo < hi || (lo == hi && !lo_ex && !hi_ex);
        if (!any && frac >= 0) {
            const long long m = frac == 0 ? 1000 : frac == 1 ? 100 : 10;
            long long first = lo + (lo_ex ? 1 : 0);
            first = first % m == 0 ? first : first + (m - ((first % m) + m) % m);
            any = hi_ex ? first < hi : first <= hi;
        }
        if (!grammar::schema_rules(p.root(), "json", {}, gbnf, err)) {
            expect(!any && err.find("allows no") != std::string::npos, "decimals: " + s + ": " + err);
            continue;
        }
        expect(any, "decimals: " + s + " compiles but allows nothing");
        Grammar g;
        if (!g.load(gbnf, err, "json")) {
            expect(false, "decimals: oracle load " + s + ": " + err);
            continue;
        }
        ++dcases;
        // values in ten-thousandths, written with 0-4 fraction digits (trailing zeros kept as written)
        std::uniform_int_distribution<long long> near(-25000, 25000);
        for (int k = 0; k < 160; ++k) {
            const long long base = k % 3 == 0 ? lo * 10 : k % 3 == 1 ? hi * 10 : 0;
            const long long v = base + near(rng) / (k % 2 ? 1 : 100);
            const int digits = static_cast<int>(pick(rng) % 5);
            // only values whose written digits are exact
            long long unit = 1;
            for (int q = digits; q < 4; ++q) unit *= 10;
            const long long vv = v / unit * unit;
            const long long a = vv < 0 ? -vv : vv;
            std::string t = (vv < 0 ? "-" : "") + std::to_string(a / 10000);
            if (digits > 0) {
                char buf[8];
                std::snprintf(buf, sizeof buf, "%04lld", a % 10000);
                t += "." + std::string(buf).substr(0, static_cast<size_t>(digits));
            }
            if (vv == 0 && t[0] == '-') continue;   // "-0..." is left out on purpose (README.md "Numbers")
            bool want = true;
            if (has_lo) want = want && (lo_ex ? vv > lo * 10 : vv >= lo * 10);
            if (has_hi) want = want && (hi_ex ? vv < hi * 10 : vv <= hi * 10);
            if (frac >= 0) {
                long long m = 1;
                for (int q = frac; q < 4; ++q) m *= 10;
                want = want && vv % m == 0 && digits <= frac;   // more digits than k are not written (narrower)
            }
            ++dvalues;
            expect(accepts(g, t) == want, "decimals: " + s + " value " + t);
        }
    }
    std::printf("  decimal ranges: %d schemas, %d values\n", dcases, dvalues);
}

// ---- strings: patterns against std::wregex, formats against hand-written checks ----

void test_strings() {
    const char* patterns[] = {
        "^[a-z]+$", "^\\d{3}-\\d{4}$", "abc", "^(foo|bar)+baz$", "^a*?b+?c??$", "x|y|^z", "^[^aeiou]*$",
        "^\\w+@\\w+\\.\\w{2,3}$", "\\s\\S", "^.{2,5}$", "^[\\u00e0-\\u00ff]+$", "^\\x41\\u0042[\\-\\]]$",
        "^(?:ab){2}(?:cd)?$", "^[0-9a-f]{8}(-[0-9a-f]{4}){3}$", "^\\$\\d+(\\.\\d\\d)?$", "^[A-Z][a-z]*( [A-Z][a-z]*)*$",
        "^\\\\[nt]$", "^(?<k>[a-z]+)=(?<v>\\d+)$", "\\.$", "^\\t\\n?\\r*$", "^[\\d\\s]+$", "^(a|b|)c$", "^\"?q\"?$",
        "^(?:\\+|-)?\\d+$", "[.]", "^a{0}b$", "^[^\\]]+$",
    };
    std::mt19937_64 rng(5);
    const auto options = gen_options();
    int total = 0, generated = 0;
    for (const char* p : patterns) {
        const std::string schema = "{\"type\":\"string\",\"pattern\":" + json_text(p) + "}";
        Grammar g;
        std::string gbnf;
        if (!compile(schema, true, g, gbnf, std::string("pattern ") + p)) continue;
        // generated strings match
        for (int i = 0; i < 300; ++i) {
            const std::string t = grammar::oracle::text(g.generate(rng, options));
            grammar::check::Node n;
            bool known = false;
            const bool ok = grammar::check::read_json(t, n) && grammar::check::pattern_search(p, n.text, known);
            expect(ok, std::string("pattern ") + p + ": generated " + shorten(t) + (known ? "" : " (not checkable)"));
            ++generated;
        }
        // random strings over the pattern's own characters and a few others: the grammar agrees with std::wregex
        std::string alphabet = "aAbz09 _-.\t\n\"\\=+$@\xc3\xa9";
        for (const char* c = p; *c; ++c)
            if (static_cast<unsigned char>(*c) < 0x80 && alphabet.find(*c) == std::string::npos) alphabet += *c;
        std::vector<std::string> chars;
        for (size_t i = 0; i < alphabet.size();) {
            const size_t n = static_cast<unsigned char>(alphabet[i]) < 0x80 ? 1 : 2;
            chars.push_back(alphabet.substr(i, n));
            i += n;
        }
        std::uniform_int_distribution<size_t> pickc(0, chars.size() - 1), len(0, 9);
        for (int i = 0; i < 1500; ++i) {
            std::string s;
            const size_t n = len(rng);
            for (size_t k = 0; k < n; ++k) s += chars[pickc(rng)];
            bool known = false;
            const bool want = grammar::check::pattern_search(p, s, known);
            if (!known) continue;
            ++total;
            expect(accepts(g, json_text(s)) == want, std::string("pattern ") + p + ": " + json_text(s) +
                                                         (want ? " refused" : " accepted"));
        }
    }
    std::printf("  patterns: %zu, %d random strings compared with std::wregex, %d generated\n", std::size(patterns),
                total, generated);

    const char* formats[] = {"date", "time", "date-time", "duration", "email", "hostname", "ipv4", "ipv6", "uuid",
                             "uri", "uri-reference", "json-pointer", "relative-json-pointer"};
    int fgen = 0;
    for (const char* f : formats) {
        const std::string schema = std::string("{\"type\":\"string\",\"format\":\"") + f + "\"}";
        Grammar g;
        std::string gbnf;
        if (!compile(schema, true, g, gbnf, std::string("format ") + f)) continue;
        for (int i = 0; i < 1500; ++i) {
            const std::string t = grammar::oracle::text(g.generate(rng, options));
            grammar::check::Node n;
            const bool ok = grammar::check::read_json(t, n) && grammar::check::format_ok(f, n.text);
            expect(ok, std::string("format ") + f + ": generated " + shorten(t));
            ++fgen;
        }
    }
    std::printf("  formats: %zu, %d generated strings checked\n", std::size(formats), fgen);

    // lengths count code points; escapes are one character
    Grammar g;
    std::string gbnf;
    if (compile("{\"type\":\"string\",\"minLength\":2,\"maxLength\":3}", true, g, gbnf, "lengths")) {
        expect(accepts(g, "\"ab\"") && accepts(g, "\"abc\"") && !accepts(g, "\"a\"") && !accepts(g, "\"abcd\""),
               "lengths: ascii");
        expect(accepts(g, "\"\xf0\x9f\x98\x80\xc3\xa9\"") && accepts(g, "\"\\n\\\"\"") && accepts(g, "\"a\\u00e9\""),
               "lengths: code points and escapes");
        expect(!accepts(g, "\"\\uD83D\""), "lengths: lone surrogate escape refused");
        expect(accepts(g, "\"\\uD83D\\uDE00x\""), "lengths: surrogate pair is one character");
    }
}

// ---- constrained strings inside a tool call: '<' free, the call tags (as cut) never ----

// The call tags cut to `cut` characters (src/grammar/schema_guard.h), by this test's own reading.
std::vector<std::string> cut_tags(int cut) {
    std::vector<std::string> t;
    for (std::string_view tag : grammar::detail::kCallTags)
        t.emplace_back(tag.substr(0, std::min(tag.size(), static_cast<size_t>(cut))));
    return t;
}

bool holds_any(std::string_view s, const std::vector<std::string>& tags) {
    for (const std::string& t : tags)
        if (s.find(t) != std::string_view::npos) return true;
    return false;
}

// JSON text with each character that would complete a tag written as its \u escape (a tag can then not appear):
// the one spelling of such a string inside a call.
std::string guarded(std::string_view text, const std::vector<std::string>& tags) {
    std::string out, tail;
    for (char c : text) {
        const std::string cand = tail + c;
        bool done = false;
        for (const std::string& t : tags) done = done || cand.ends_with(t);
        if (done) {
            char buf[8];
            std::snprintf(buf, sizeof buf, "\\u%04x", static_cast<unsigned char>(c));
            out += buf;
            tail.clear();
        } else {
            out += c;
            tail = cand.size() > 16 ? cand.substr(cand.size() - 16) : cand;
        }
    }
    return out;
}

void test_call_strings() {
    struct Case {
        const char* schema;
        int cut;   // expected tag cut, 0: not checked
    };
    const Case cases[] = {
        {R"({"type":"string","maxLength":60})", 12},
        {R"({"type":"string","minLength":3})", 12},
        {R"({"type":"string","pattern":"^<[a-z/]{1,12}>$"})", 12},
        {R"({"type":"string","pattern":"^[^\\n]*$","maxLength":30})", 12},
        {R"({"type":"string","pattern":"<b>"})", 12},
        {R"({"type":"string","pattern":"^(<[a-z]+>|[a-z ])*$"})", 12},
        {R"({"type":"string","pattern":"^(</?[a-z]{1,3}>){1,4}$"})", 12},
        {R"({"type":"string","pattern":"^a.{0,20}b$"})", 12},
        {R"({"type":"string","pattern":"^[<>/a-z]{2,}$"})", 12},
        {R"({"type":"string","pattern":"^.{0,30}parameter>$"})", 12},
        {R"({"type":"string","pattern":"^(<[a-z/]{1,11}>|[a-z]){8,40}$"})", 12},
        {R"({"type":"string","minLength":10,"maxLength":40})", 12},
        {R"({"type":"string","maxLength":200})", 12},
        {R"({"type":"string","maxLength":700})", 12},
        {R"({"type":"string","maxLength":5000})", 12},
        {R"({"type":"string","format":"email"})", 0},
    };
    const char* pieces[] = {"<", "/", "</", "</p", "</param", "</parameter", "</parameter>", "</f", "</functio",
                            "</function>", ">", "p", "a", "r", "m", "e", "t", "f", "u", "n", "c", "i", "o", "b", "x",
                            " ", "\n", "\xc3\xa9", "\"", "\\", "@", ".", "<b>", "</PARAMETER>", "</parameter >",
                            "<</function", "</parameterx>", "</p>", "</para>", "</functio>", "</parametr>"};
    std::mt19937_64 rng(13);
    // every tenth text long (near the bounds of the longer strings)
    std::uniform_int_distribution<size_t> pick(0, std::size(pieces) - 1), len(0, 12), len_long(12, 48);
    const auto options = gen_options();
    int generated = 0, compared = 0, rules_most = 0;
    for (const Case& c : cases) {
        Parsed sp;
        if (!sp.parse(c.schema)) {
            expect(false, std::string("call: schema text ") + c.schema);
            continue;
        }
        for (int raw = 0; raw < 2; ++raw) {
            const std::string what = std::string("call ") + (raw ? "raw " : "json ") + c.schema;
            std::string gbnf, err;
            grammar::gw::Rules rules("v", gbnf);
            grammar::detail::SchemaCompiler sc(rules, {true}, true);
            grammar::gw::Ex out;
            const bool ok = raw ? sc.raw_text(sp.root(), sp.root(), "#", false, out, err)
                                : sc.value(sp.root(), sp.root(), "#", "", out, err);
            if (!ok) {
                expect(false, what + ": " + err);
                continue;
            }
            gbnf += "root ::= " + out.t + "\n";
            Grammar g;
            if (!g.load(gbnf, err)) {
                expect(false, what + ": oracle load: " + err);
                continue;
            }
            rules_most = std::max(rules_most, static_cast<int>(count_rules(gbnf)));
            const int cut = sc.guard_cut();
            if (c.cut) expect(cut == c.cut, what + ": cut " + std::to_string(cut) + ", want " + std::to_string(c.cut));
            const std::vector<std::string> tags = cut_tags(cut);
            const auto valid = [&](const std::string& v, bool& known) {
                grammar::check::Node n;
                n.kind = grammar::check::Node::string;
                n.text = v;
                std::string why;
                const bool r = grammar::check::validate(sp.root(), sp.root(), n, why);
                known = why.find("not checkable") == std::string::npos;
                return r;
            };
            // generated text holds to the schema and holds no tag
            for (int i = 0; i < 200; ++i) {
                const std::string t = grammar::oracle::text(g.generate(rng, options));
                std::string v = t;
                grammar::check::Node n;
                if (!raw) {
                    if (!grammar::check::read_json(t, n) || n.kind != grammar::check::Node::string) {
                        expect(false, what + ": generated text not a JSON string: " + shorten(t));
                        continue;
                    }
                    v = n.text;
                }
                bool known = false;
                expect(valid(v, known) || !known, what + ": generated " + shorten(t) + " not valid");
                expect(!holds_any(t, tags), what + ": generated " + shorten(t) + " holds a tag");
                ++generated;
            }
            // random text built from (almost-)tags: raw text is taken exactly when valid and free of the cut tags;
            // a JSON string in its plain spelling likewise, and always with the completing characters escaped
            for (int i = 0; i < 1500; ++i) {
                std::string v;
                for (size_t k = i % 10 == 9 ? len_long(rng) : len(rng); k-- > 0;) v += pieces[pick(rng)];
                bool known = false;
                const bool ok_v = valid(v, known);
                if (!known) continue;
                ++compared;
                if (raw) {
                    const bool want = ok_v && !holds_any(v, tags);
                    expect(accepts(g, v) == want, what + ": " + shorten(v) + (want ? " refused" : " accepted"));
                    continue;
                }
                const std::string plain = json_text(v), safe = guarded(plain, tags);
                expect(accepts(g, safe) == ok_v, what + ": " + shorten(safe) + (ok_v ? " refused" : " accepted"));
                if (safe != plain)
                    expect(!accepts(g, plain), what + ": " + shorten(plain) + " accepted with a tag");
            }
        }
    }
    std::printf("  %zu schemas as raw text and JSON: %d generated strings checked, %d random strings compared, largest "
                "grammar %d rules\n", std::size(cases), generated, compared, rules_most);
    // one grammar of six different strings of up to 100 characters: each keeps out the whole tags and nothing else
    // (they once shared a budget of lattice rules, which narrowed the later ones down to no '<' at all)
    Parsed six;
    six.parse(R"({"type":"object","properties":{"a":{"type":"string","pattern":"^[^0]{0,100}$"},
        "b":{"type":"string","pattern":"^[^1]{0,100}$"},"c":{"type":"string","pattern":"^[^2]{0,100}$"},
        "d":{"type":"string","pattern":"^[^3]{0,100}$"},"e":{"type":"string","pattern":"^[^4]{0,100}$"},
        "f":{"type":"string","pattern":"^[^5]{0,100}$"}},"required":["a","b","c","d","e","f"],"additionalProperties":false})");
    std::string gbnf, err;
    grammar::gw::Rules rules("v", gbnf);
    grammar::detail::SchemaCompiler sc(rules, {true}, true);
    grammar::gw::Ex out;
    expect(sc.value(six.root(), six.root(), "#", "", out, err), "call: six strings: " + err);
    gbnf += "root ::= " + out.t + "\n";
    const size_t n = count_rules(gbnf);
    expect(sc.guard_cut() == 12 && n < 1000, "call: six strings: last cut " + std::to_string(sc.guard_cut()) + ", " +
                                                 std::to_string(n) + " rules");
    Grammar g;
    if (g.load(gbnf, err)) {
        expect(accepts(g, R"({"a": "x<p></p></para>", "b": "", "c": "", "d": "", "e": "", "f": "a<b></function"})"),
               "call: six strings: whole tags but the call's in the first and the last");
        expect(accepts(g, R"({"a": "</parameter\u003e", "b": "", "c": "", "d": "", "e": "", "f": "</function\u003e"})"),
               "call: six strings: the call's tags escaped");
        expect(!accepts(g, R"({"a": "x</parameter>", "b": "", "c": "", "d": "", "e": "", "f": ""})"),
               "call: six strings: no </parameter> in the first");
        expect(!accepts(g, R"({"a": "", "b": "", "c": "", "d": "", "e": "", "f": "a</function>"})"),
               "call: six strings: no </function> in the last");
    }
    std::printf("  one grammar of six different strings of up to 100 characters: %zu rules, the last with cut %d\n", n,
                sc.guard_cut());
}

// ---- strict mode: unsupported and invalid schemas name their path ----

void test_strict() {
    struct Case {
        const char* schema;
        const char* error;     // part of the strict error
        bool nonstrict_ok;     // compiles without strict
    };
    const Case cases[] = {
        {R"({"type":"object","properties":{"when":{"type":"string","format":"idn-email"}}})",
         "#/properties/when/format", true},
        {R"({"not":{}})", "#/not", true},
        {R"({"type":"string","pattern":"(?=a)a"})", "#/pattern", true},
        {R"({"type":"string","pattern":"\\bword"})", "#/pattern", true},
        {R"({"type":"array","uniqueItems":true})", "#/uniqueItems", true},
        {R"({"$ref":"http://example.com/s.json"})", "#/$ref", true},
        {R"({"$ref":"#/$defs/missing"})", "does not resolve", false},
        {R"({"type":"number","multipleOf":0.3})", "#/multipleOf", true},
        {R"({"type":"integer","multipleOf":101})", "#/multipleOf", true},
        {R"({"type":"strin"})", "#/type", false},
        {R"({"$ref":"#"})", "left recursion", false},
        {R"({"anyOf":[{"$ref":"#"},{"type":"null"}]})", "left recursion", false},
        {R"({"$defs":{"a":{"$ref":"#/$defs/b"},"b":{"anyOf":[{"$ref":"#/$defs/a"}]}},"$ref":"#/$defs/a"})", "left recursion",
         false},
        {R"({"type":"string","minLength":5,"maxLength":2})", "allows no value", false},
        {R"({"type":"object","properties":{"a":false},"required":["a"]})", "allows no value", false},
        {R"({"type":"string","pattern":"[a"})", "#/pattern", false},
        {R"({"type":"string","format":"email","maxLength":10})", "#/maxLength", true},
        {R"({"allOf":[{"type":"string","pattern":"a"},{"pattern":"b"}]})", "pattern", true},
        {R"({"type":"object","dependentRequired":{}})", "#/dependentRequired", true},
        {R"({"type":"array","minItems":5000})", "#/minItems", true},
        {R"({"properties":{"a/b~c":{"type":"string","format":"bogus"}}})", "#/properties/a~1b~0c/format", true},
        {R"({"type":"object","minProperties":2})", "#/minProperties", true},
        {R"({"type":"object","patternProperties":{"^x":{}}})", "#/patternProperties", true},
        {R"({"items":[{"type":"string"}],"additionalItems":{"if":{}}})", "#/additionalItems/if", true},
        {R"({"enum":[{"a":1}],"minProperties":1})", "enum", true},
        {R"({"type":"object","required":"a"})", "#/required", false},
        {R"({"type":"string","maxLength":-1})", "#/maxLength", false},
        {R"({"anyOf":[]})", "#/anyOf", false},
        {R"({"type":"integer","minimum":"3"})", "#/minimum", false},
    };
    for (const Case& c : cases) {
        Parsed p;
        if (!p.parse(c.schema)) {
            expect(false, std::string("strict: schema text ") + c.schema);
            continue;
        }
        std::string gbnf, err;
        const bool ok = grammar::schema_rules(p.root(), "json", {true}, gbnf, err);
        expect(!ok && err.find(c.error) != std::string::npos && gbnf.empty(),
               std::string("strict: ") + c.schema + " -> \"" + err + "\", want \"" + c.error + "\"");
        gbnf.clear();
        err.clear();
        const bool loose = grammar::schema_rules(p.root(), "json", {false}, gbnf, err);
        expect(loose == c.nonstrict_ok, std::string("not strict: ") + c.schema + " -> " + (loose ? "compiles" : err));
        if (loose) {
            Grammar g;
            expect(g.load(gbnf, err, "json"), std::string("not strict: oracle load ") + c.schema + ": " + err);
        }
    }
    // the helpers of two rule sets live side by side
    Parsed a, b;
    a.parse(R"({"type":"object","properties":{"x":{"type":"string","pattern":"^a+$"}},"required":["x"]})");
    b.parse(R"({"type":"array","items":{"type":"integer","minimum":3}})");
    std::string gbnf, err;
    expect(grammar::schema_rules(a.root(), "one", {}, gbnf, err) && grammar::schema_rules(b.root(), "two", {}, gbnf, err),
           "two rule sets: " + err);
    gbnf += "root ::= one | two\n";
    Grammar g;
    expect(g.load(gbnf, err), "two rule sets load: " + err);
    expect(accepts(g, "{\"x\": \"aa\"}") && accepts(g, "[3, 4]") && !accepts(g, "[2]"), "two rule sets match");
    // any JSON
    std::string any;
    grammar::any_json_rules("anyv", false, any);
    any += "root ::= anyv\n";
    Grammar ga;
    expect(ga.load(any, err), "any_json_rules loads: " + err);
    expect(accepts(ga, "[1, {\"a\": null}, \"\\u00e9\", -0.5e-3, true]") && !accepts(ga, "[1,]") && !accepts(ga, "'a'"),
           "any_json_rules matches JSON");
    std::string whole;
    expect(grammar::response_format_gbnf(nullptr, {}, 248046, whole, err), "response_format json_object: " + err);
    Grammar gw;
    if (gw.load(whole, err)) {
        std::vector<int32_t> in = symbols("\n{\"a\": [1, 2]}\n");
        in.push_back(grammar::oracle::kToken + 248046);
        expect(gw.match(in), "json_object answer");
        in = symbols("[1]");
        in.push_back(grammar::oracle::kToken + 248046);
        expect(!gw.match(in), "json_object refuses an array");
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string repo = FP4_REPO_DIR;
    if (argc == 4 && std::strcmp(argv[1], "--print-call") == 0) {
        Parsed sp;
        std::string gbnf, err;
        grammar::gw::Rules rules("v", gbnf);
        grammar::detail::SchemaCompiler sc(rules, {true}, true);
        grammar::gw::Ex out;
        const bool raw = std::strcmp(argv[2], "raw") == 0;
        const bool ok = sp.parse(argv[3]) && (raw ? sc.raw_text(sp.root(), sp.root(), "#", false, out, err)
                                                  : sc.value(sp.root(), sp.root(), "#", "", out, err));
        std::printf("%sroot ::= %s\n# cut %d, %s\n", gbnf.c_str(), out.t.c_str(), sc.guard_cut(), ok ? "ok" : err.c_str());
        return ok ? 0 : 1;
    }
    bool update = false;
    std::vector<std::string> only;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--update-goldens") == 0) update = true;
        else only.push_back(argv[i]);
    }
    const auto want = [&](const char* s) { return only.empty() || std::find(only.begin(), only.end(), s) != only.end(); };
    const auto t0 = std::chrono::steady_clock::now();
    const auto section = [&](const char* name, auto&& fn) {
        if (!want(name)) return;
        const int before = g_failed, checks = g_checks;
        const auto s = std::chrono::steady_clock::now();
        std::printf("%s\n", name);
        fn();
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - s).count();
        std::printf("  %d checks, %d failed, %.1f s\n", g_checks - checks, g_failed - before, sec);
    };
    std::vector<SizeRow> sizes;
    section("oracle", [] { test_oracle(); });
    section("golden", [&] { test_golden(repo, update); });
    section("corpus", [&] { test_corpus(repo, sizes); });
    section("numbers", [] { test_numbers(); });
    section("strings", [] { test_strings(); });
    section("call", [] { test_call_strings(); });
    section("strict", [] { test_strict(); });
    if (!sizes.empty()) {
        std::printf("grammar sizes (schema: rules, bytes, compile time (mean of 20); documents valid / invalid / random)\n");
        for (const SizeRow& r : sizes)
            std::printf("  %-26s %4zu rules %7zu bytes %7.0f us  %d / %d / %d\n", r.name.c_str(), r.rules, r.bytes,
                        r.compile_us, r.valid, r.invalid, r.random);
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%d checks, %d failed, %.1f s\n%s\n", g_checks, g_failed, sec, g_failed ? "FAIL" : "PASS");
    return g_failed ? 1 : 0;
}
