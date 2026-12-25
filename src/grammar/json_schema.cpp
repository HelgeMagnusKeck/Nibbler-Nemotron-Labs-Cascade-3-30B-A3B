// json_schema.cpp - JSON schemas written as GBNF rules (json_schema.h, README.md "JSON schemas"): every schema node
// becomes an expression; "$ref" targets become named rules (so recursion works), allOf is merged keyword by keyword,
// anyOf / oneOf become alternatives, and the leaves are literals, digit ranges, patterns and formats.
#include "src/grammar/json_schema.h"

#include <algorithm>
#include <cstdio>
#include <deque>
#include <functional>
#include <optional>
#include <unordered_map>
#include <unordered_set>

#include "src/grammar/schema_compiler.h"
#include "src/grammar/schema_guard.h"
#include "src/grammar/schema_numbers.h"
#include "src/grammar/schema_regex.h"

namespace fp4::grammar {

namespace detail {

namespace {

using gw::CharSet;
using gw::Ex;
using json::Member;
using json::Value;

enum : uint8_t { tNull = 1, tBool = 2, tInt = 4, tNum = 8, tStr = 16, tArr = 32, tObj = 64, tAll = 127 };

constexpr int64_t kMaxChars = 10000;   // larger string lengths are not counted (README.md "Limits")
constexpr int64_t kMaxItems = 1000;    // the same for array sizes
constexpr int kMaxDepth = 200;         // schema nodes inside each other while compiling (hostile schemas)
constexpr size_t kMaxBranches = 64;    // anyOf branches made by distributing allOf over anyOf

// Keywords that constrain and are written into the grammar.
const std::unordered_set<std::string_view> kConstraining = {
    "type", "enum", "const", "properties", "required", "additionalProperties", "items", "prefixItems",
    "additionalItems", "minItems", "maxItems", "uniqueItems", "minLength", "maxLength", "pattern", "format",
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "anyOf", "oneOf", "allOf", "$ref",
    "nullable", "minProperties", "maxProperties"};

// Keywords that constrain and are not written: an error with strict, ignored (a looser grammar) without.
const std::unordered_set<std::string_view> kUnsupported = {
    "not", "if", "then", "else", "dependentRequired", "dependentSchemas", "dependencies", "patternProperties",
    "propertyNames", "unevaluatedProperties", "unevaluatedItems", "contains", "minContains", "maxContains",
    "$dynamicRef", "$recursiveRef"};

constexpr Value kTrue = Value::boolean(true);
constexpr Value kFalse = Value::boolean(false);

std::string pointer_key(std::string_view k) {
    std::string s;
    for (char c : k) {
        if (c == '~') s += "~0";
        else if (c == '/') s += "~1";
        else s += c;
    }
    return s;
}

std::string child(const std::string& path, std::string_view key) { return path + "/" + pointer_key(key); }
std::string child(const std::string& path, size_t index) { return path + "/" + std::to_string(index); }

bool non_negative_int(const Value& v, int64_t& out) {
    if (v.is_int64() && v.as_int64() >= 0) {
        out = v.as_int64();
        return true;
    }
    if (!v.integer_text().empty() && v.integer_text()[0] != '-') {
        out = INT64_MAX;
        return true;
    }
    if (v.is_real() && v.as_double() >= 0 && v.as_double() < 9e18 &&
        v.as_double() == static_cast<double>(static_cast<int64_t>(v.as_double()))) {
        out = static_cast<int64_t>(v.as_double());
        return true;
    }
    return false;
}

size_t code_points(std::string_view s) {
    size_t n = 0;
    for (char c : s) n += (static_cast<uint8_t>(c) & 0xC0) != 0x80;
    return n;
}

int hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

// JSON schema equality: numbers by value (1 == 1.0), true is not 1, objects without order.
bool json_equal(const Value& a, const Value& b, int depth = 0) {
    if (depth > 300) return false;
    if (a.is_number() && b.is_number()) return num::compare(num::from_value(a), num::from_value(b)) == 0;
    if (a.type() != b.type()) return false;
    switch (a.type()) {
        case json::Type::null: return true;
        case json::Type::boolean: return a.as_bool() == b.as_bool();
        case json::Type::string: return a.as_string() == b.as_string();
        case json::Type::array:
            if (a.size() != b.size()) return false;
            for (size_t i = 0; i < a.size(); ++i)
                if (!json_equal(a[i], b[i], depth + 1)) return false;
            return true;
        case json::Type::object:
            if (a.size() != b.size()) return false;
            for (const Member& m : a.members()) {
                const Value* o = b.find(m.key);
                if (!o || !json_equal(m.value, *o, depth + 1)) return false;
            }
            return true;
        default: return false;
    }
}

uint8_t type_bit(std::string_view t) {
    if (t == "null") return tNull;
    if (t == "boolean") return tBool;
    if (t == "integer") return tInt;
    if (t == "number") return tNum;
    if (t == "string") return tStr;
    if (t == "array") return tArr;
    if (t == "object") return tObj;
    return 0;
}

const char* type_name(uint8_t bit) {
    switch (bit) {
        case tNull: return "null";
        case tBool: return "boolean";
        case tInt: return "integer";
        case tNum: return "number";
        case tStr: return "string";
        case tArr: return "array";
        default: return "object";
    }
}

num::Dec one() {
    num::Dec d;
    d.i = "1";
    return d;
}

std::string dec_text(const num::Dec& d) { return (d.neg ? "-" : "") + d.i + (d.f.empty() ? "" : "." + d.f); }

}  // namespace

bool holds_call_tag(std::string_view s) {
    for (std::string_view t : kCallTags)
        if (s.find(t) != std::string_view::npos) return true;
    return false;
}

std::string json_string_text(std::string_view s, bool in_call) {
    const bool lt = in_call && holds_call_tag(s);
    std::string t = "\"";
    for (char ch : s) {
        const auto c = static_cast<uint8_t>(ch);
        switch (c) {
            case '"': t += "\\\""; break;
            case '\\': t += "\\\\"; break;
            case '\b': t += "\\b"; break;
            case '\f': t += "\\f"; break;
            case '\n': t += "\\n"; break;
            case '\r': t += "\\r"; break;
            case '\t': t += "\\t"; break;
            default:
                if (c < 0x20 || (lt && c == '<')) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", c);
                    t += buf;
                } else {
                    t += ch;
                }
        }
    }
    t += '"';
    return t;
}

struct SchemaCompiler::Impl {
    gw::Rules& R;
    SchemaOptions opt;
    bool in_call;
    std::string where;
    const Value* root = nullptr;
    std::unordered_map<const Value*, std::string> ref_rule;
    std::unordered_set<const Value*> open;
    std::vector<const Value*> left;   // $ref targets entered with no text written since
    std::deque<std::vector<Member>> objs;
    std::deque<std::vector<Value>> arrs;
    std::string err;
    int depth = 0;
    bool nothing = false;   // the last value() / raw_text() allows nothing
    int cut = 0;            // the tag cut of the last constrained string inside a call (schema_guard.h)
    double guard_left = guard::kGrammarBudget;   // product rules the strings of this grammar may still take

    Impl(gw::Rules& r, const SchemaOptions& o, bool c) : R(r), opt(o), in_call(c) {}

    Ex fail(const std::string& path, const std::string& msg) {
        if (err.empty()) err = where + path + ": " + msg;
        return gw::never();
    }
    // An unsupported form: true (and the error set) with strict; false (ignore it) without.
    bool reject(const std::string& path, const std::string& msg) {
        if (!opt.strict) return false;
        fail(path, msg + " is not supported");
        return true;
    }

    Value make_object(std::vector<Member> m) {
        objs.push_back(std::move(m));
        return Value::object(objs.back());
    }
    Value make_array(std::vector<Value> v) {
        arrs.push_back(std::move(v));
        return Value::array(arrs.back());
    }
    const Value* keep(const Value& v) {
        arrs.push_back({v});
        return &arrs.back()[0];
    }
    Value without(const Value& s, std::initializer_list<std::string_view> keys) {
        std::vector<Member> m;
        for (const Member& x : s.members())
            if (std::find(keys.begin(), keys.end(), x.key) == keys.end()) m.push_back(x);
        return make_object(std::move(m));
    }
    static bool constrains_besides(const Value& s, std::initializer_list<std::string_view> keys) {
        for (const Member& m : s.members())
            if ((kConstraining.count(m.key) || kUnsupported.count(m.key)) &&
                std::find(keys.begin(), keys.end(), m.key) == keys.end())
                return true;
        return false;
    }

    // ---- shared rules ----

    Ex ws() {
        return R.shared("ws", [] {
            return gw::opt(gw::alt({gw::seq({gw::lit("\n"), gw::rep(gw::cls(CharSet::of(" \t")), 0, kIndentMax)}),
                                    gw::lit(" ")}));
        });
    }
    static CharSet hex() {
        CharSet s = CharSet::range('0', '9');
        s.add('a', 'f');
        s.add('A', 'F');
        return s;
    }
    // What must be escaped inside a JSON string.
    static CharSet must_escape() {
        CharSet s = CharSet::range(0, 0x1F);
        s.add('"', '"');
        s.add('\\', '\\');
        return s;
    }
    // What a key the compiler spells itself escapes: inside a call also '<' (\u003c), so no key holds a tag.
    CharSet key_escaped() const {
        CharSet s = must_escape();
        if (in_call) s.add('<', '<');
        return s;
    }
    // \uXXXX of any character, surrogate pairs whole (the JSON reader refuses a lone surrogate).
    Ex unicode_escape() {
        return R.shared("u", [] {
            const Ex h = gw::cls(hex());
            CharSet first = CharSet::range('0', '9');
            first.add('a', 'c');
            first.add('A', 'C');
            first.add('e', 'f');
            first.add('E', 'F');
            const Ex d = gw::cls(CharSet::of("dD"));
            return gw::alt({gw::seq({gw::cls(first), h, h, h}), gw::seq({d, gw::cls(CharSet::range('0', '7')), h, h}),
                            gw::seq({d, gw::cls(CharSet::of("89abAB")), h, h, gw::lit("\\u"), d,
                                     gw::cls(CharSet::of("cdefCDEF")), h, h})});
        });
    }
    Ex escape_any() {
        return R.shared("esc", [&] {
            return gw::seq({gw::lit("\\"),
                            gw::alt({gw::cls(CharSet::of("\"\\/bfnrt")), gw::seq({gw::lit("u"), unicode_escape()})})});
        });
    }
    // One character of a JSON string, any spelling.
    Ex any_char() {
        return R.shared("char", [&] { return gw::alt({gw::cls(CharSet::all().minus(must_escape())), escape_any()}); });
    }
    // One character of `set` inside a JSON string: as it is, or as the escape it must take (one spelling each).
    Ex json_unit(const CharSet& set) {
        return R.rule("c", gw::alt({gw::cls(set.minus(must_escape())), json_escapes(set.inter(must_escape()))}), 40);
    }
    // The escapes of the ASCII characters in `esc`, one spelling each: \" \\ \b \f \n \r \t, else \u00HL.
    static Ex json_escapes(const CharSet& esc) {
        std::vector<Ex> alts;
        std::vector<std::pair<uint32_t, CharSet>> by_high;   // \u00HL, grouped by H
        for (auto [lo, hi] : esc.ranges())
            for (uint32_t c = lo; c <= hi; ++c) {
                switch (c) {
                    case '"': alts.push_back(gw::lit("\\\"")); continue;
                    case '\\': alts.push_back(gw::lit("\\\\")); continue;
                    case '\b': alts.push_back(gw::lit("\\b")); continue;
                    case '\f': alts.push_back(gw::lit("\\f")); continue;
                    case '\n': alts.push_back(gw::lit("\\n")); continue;
                    case '\r': alts.push_back(gw::lit("\\r")); continue;
                    case '\t': alts.push_back(gw::lit("\\t")); continue;
                    default: break;
                }
                const uint32_t h = c >> 4, l = c & 15;
                CharSet low;
                if (l < 10) {
                    low.add('0' + l, '0' + l);
                } else {
                    low.add('a' + l - 10, 'a' + l - 10);
                    low.add('A' + l - 10, 'A' + l - 10);
                }
                auto it = std::find_if(by_high.begin(), by_high.end(), [&](const auto& e) { return e.first == h; });
                if (it == by_high.end()) by_high.push_back({h, low});
                else it->second.add(low);
            }
        for (auto& [h, low] : by_high)
            alts.push_back(gw::seq({gw::lit("\\u00" + std::string(1, static_cast<char>('0' + h))), gw::cls(low)}));
        return gw::alt(alts);
    }
    // One character of `set` from tag state s inside a call (schema_guard.h): raw text leaves out a character that
    // would complete a tag, JSON writes it as its escape; '<' is written as it is wherever it begins no tag.
    void call_units(const guard::Tags& tags, bool raw, int s, const CharSet& set,
                    std::vector<std::pair<int, Ex>>& out) {
        CharSet rest = raw ? set : set.minus(must_escape());
        CharSet esc = raw ? CharSet() : set.inter(must_escape());
        for (char ch : tags.specials(s)) {
            const auto c = static_cast<uint8_t>(ch);
            if (!rest.has(c)) continue;
            rest = rest.minus(CharSet::one(c));
            const int t = tags.step(s, c);
            if (t >= 0) out.push_back({t, gw::lit(std::string(1, ch))});
            else if (!raw) esc.add(c, c);
        }
        const Ex zero = gw::alt({gw::cls(rest), R.rule("esc", json_escapes(esc))});
        if (!zero.never) out.push_back({0, zero});
    }

    // Text with none of kCallTags: runs of units, where a '<' must break away from every tag before it completes
    // (README.md "Tool calls").
    Ex call_safe(bool json) {
        return R.shared(json ? "safe" : "raw", [&, json] {
            const auto units = [&](const CharSet& except) {
                if (!json) return gw::cls(CharSet::all().minus(except));
                return gw::alt({gw::cls(CharSet::all().minus(must_escape()).minus(except)), escape_any()});
            };
            std::vector<std::string_view> tails;   // the tags after their '<'
            for (std::string_view t : kCallTags) tails.push_back(t.substr(1));
            // next characters after `node` that keep it a proper prefix of a tail (cont) or complete one (done)
            const auto next = [&](const std::string& node, std::string& cont, std::string& done) {
                for (std::string_view t : tails)
                    if (t.size() > node.size() && t.substr(0, node.size()) == node) {
                        const char c = t[node.size()];
                        std::string& to = t.size() == node.size() + 1 ? done : cont;
                        if (to.find(c) == std::string::npos) to += c;
                    }
            };
            std::function<Ex(const std::string&)> brk, stop;
            brk = [&](const std::string& node) {   // a tag begun, then a character that leaves it
                std::string cont, done;
                next(node, cont, done);
                CharSet except = CharSet::one('<');
                for (char c : cont + done) except.add(static_cast<uint8_t>(c), static_cast<uint8_t>(c));
                std::vector<Ex> alts{units(except)};
                for (char c : cont) alts.push_back(gw::seq({gw::lit(std::string(1, c)), brk(node + c)}));
                return gw::alt(alts);
            };
            stop = [&](const std::string& node) {   // a tag begun and not completed, before another '<' or the end
                std::string cont, done;
                next(node, cont, done);
                std::vector<Ex> alts{gw::eps()};
                for (char c : cont) alts.push_back(gw::seq({gw::lit(std::string(1, c)), stop(node + c)}));
                return gw::alt(alts);
            };
            // (a | c* b)* c*: the break b is written once, so the engine inlines it into the loop. As a rule of its
            // own (it reads most characters, too large to copy) every token that ran past its end would pop into
            // the caller, and fill would check almost the whole vocabulary there against the stack.
            const Ex a = units(CharSet::one('<'));
            const Ex b = gw::seq({gw::lit("<"), brk("")});
            const Ex c = R.rule("stop", gw::seq({gw::lit("<"), stop("")}));
            return gw::seq({gw::star(gw::alt({a, gw::seq({gw::star(c), b})})), gw::star(c)});
        });
    }

    Ex any_string() {
        return R.shared("string", [&] {
            return gw::seq({gw::lit("\""), in_call ? call_safe(true) : gw::star(any_char()), gw::lit("\"")});
        });
    }
    Ex any_number() {
        return R.shared("number", [] {
            const Ex d = gw::cls(CharSet::range('0', '9'));
            return gw::seq({gw::opt(gw::lit("-")),
                            gw::alt({gw::lit("0"), gw::seq({gw::cls(CharSet::range('1', '9')), gw::star(d)})}),
                            gw::opt(gw::seq({gw::lit("."), gw::plus(d)})),
                            gw::opt(gw::seq({gw::cls(CharSet::of("eE")), gw::opt(gw::cls(CharSet::of("+-"))),
                                             gw::rep(d, 1, 2)}))});
        });
    }
    Ex any_integer() {
        return R.shared("integer", [] {
            return gw::seq({gw::opt(gw::lit("-")),
                            gw::alt({gw::lit("0"), gw::seq({gw::cls(CharSet::range('1', '9')),
                                                            gw::star(gw::cls(CharSet::range('0', '9')))})})});
        });
    }
    Ex any_value() {
        return R.shared("value", [&] {
            return gw::alt({any_object(), any_array(), any_string(), any_number(), gw::lit("true"), gw::lit("false"),
                            gw::lit("null")});
        });
    }
    Ex any_object() {
        return R.shared("object", [&] {
            const Ex kv = gw::seq({any_string(), gw::lit(":"), ws(), any_value()});
            return gw::seq({gw::lit("{"), ws(),
                            gw::opt(gw::seq({kv, gw::star(gw::seq({gw::lit(","), ws(), kv})), ws()})), gw::lit("}")});
        });
    }
    Ex any_array() {
        return R.shared("array", [&] {
            const Ex v = any_value();
            return gw::seq({gw::lit("["), ws(),
                            gw::opt(gw::seq({v, gw::star(gw::seq({gw::lit(","), ws(), v})), ws()})), gw::lit("]")});
        });
    }

    // ---- references ----

    const Value* resolve(const Value& ref, const std::string& path) {
        if (!ref.is_string()) {
            fail(path, "$ref must be a string");
            return nullptr;
        }
        const std::string_view r = ref.as_string();
        if (r.empty() || r[0] != '#') {
            if (reject(path, "a $ref to another document (" + std::string(r) + ")")) return nullptr;
            return &kTrue;
        }
        if (r == "#") return root;
        if (r[1] != '/') {
            if (reject(path, "a $ref by anchor (" + std::string(r) + ")")) return nullptr;
            return &kTrue;
        }
        const Value* cur = root;
        size_t i = 2;
        while (true) {
            const size_t slash = r.find('/', i);
            const std::string_view raw = r.substr(i, slash == std::string_view::npos ? std::string_view::npos : slash - i);
            std::string part;
            for (size_t k = 0; k < raw.size(); ++k) {
                if (raw[k] == '~' && k + 1 < raw.size() && (raw[k + 1] == '0' || raw[k + 1] == '1')) {
                    part += raw[k + 1] == '0' ? '~' : '/';
                    ++k;
                } else if (raw[k] == '%' && k + 2 < raw.size() && hex_digit(raw[k + 1]) >= 0 &&
                           hex_digit(raw[k + 2]) >= 0) {
                    part += static_cast<char>(hex_digit(raw[k + 1]) * 16 + hex_digit(raw[k + 2]));
                    k += 2;
                } else {
                    part += raw[k];
                }
            }
            const Value* next = nullptr;
            if (cur->is_object()) {
                next = cur->find(part);
            } else if (cur->is_array() && !part.empty() && part.size() < 10 &&
                       part.find_first_not_of("0123456789") == std::string::npos) {
                size_t idx = 0;
                for (char c : part) idx = idx * 10 + static_cast<size_t>(c - '0');
                if (idx < cur->size()) next = &(*cur)[idx];
            }
            if (!next) {
                fail(path, "$ref " + std::string(r) + " does not resolve");
                return nullptr;
            }
            cur = next;
            if (slash == std::string_view::npos) break;
            i = slash + 1;
        }
        if (!cur->is_object() && !cur->is_bool()) {
            fail(path, "$ref " + std::string(r) + " is not a schema");
            return nullptr;
        }
        return cur;
    }

    Ex compile_ref(const Value& target, std::string_view ref_text) {
        const std::string path = ref_text.empty() ? "#" : std::string(ref_text);
        auto it = ref_rule.find(&target);
        if (it != ref_rule.end()) {
            if (open.count(&target) && std::find(left.begin(), left.end(), &target) != left.end())
                return fail(path, "the schema refers to itself before any text is written (left recursion)");
            return gw::ref(it->second);
        }
        const size_t slash = path.rfind('/');
        const std::string name = R.fresh(slash == std::string::npos ? "root" : path.substr(slash + 1));
        ref_rule[&target] = name;
        open.insert(&target);
        left.push_back(&target);
        const Ex body = compile(target, path);
        left.pop_back();
        open.erase(&target);
        if (body.never) {
            if (err.empty()) fail(path, "the schema allows no value");
            return gw::never();
        }
        R.define(name, body);
        return gw::ref(name);
    }

    // ---- the dispatcher ----

    bool check_keywords(const Value& s, const std::string& path) {
        for (const Member& m : s.members()) {
            if (kUnsupported.count(m.key) && reject(child(path, m.key), "the keyword " + std::string(m.key)))
                return false;
            if (m.key == "uniqueItems" && m.value.as_bool() &&
                reject(child(path, m.key), "uniqueItems: true (a grammar cannot compare items)"))
                return false;
        }
        return true;
    }

    uint8_t type_set(const Value& s, const std::string& path, bool& ok) {
        ok = true;
        uint8_t bits = 0;
        if (const Value* t = s.find("type")) {
            if (t->is_string()) {
                bits = type_bit(t->as_string());
                if (!bits) {
                    fail(child(path, "type"), "unknown type \"" + std::string(t->as_string()) + "\"");
                    ok = false;
                }
            } else if (t->is_array() && t->size() > 0) {
                for (size_t k = 0; k < t->size(); ++k) {
                    const uint8_t b = type_bit((*t)[k].as_string());
                    if (!b) {
                        fail(child(child(path, "type"), k), "unknown type");
                        ok = false;
                    }
                    bits |= b;
                }
            } else {
                fail(child(path, "type"), "type must be a string or a non-empty list of strings");
                ok = false;
            }
        } else {
            for (std::string_view k : {"properties", "required", "additionalProperties", "minProperties",
                                       "maxProperties", "patternProperties", "propertyNames"})
                if (s.find(k)) bits |= tObj;
            for (std::string_view k : {"items", "prefixItems", "additionalItems", "minItems", "maxItems", "contains"})
                if (s.find(k)) bits |= tArr;
            for (std::string_view k : {"minLength", "maxLength", "pattern", "format"})
                if (s.find(k)) bits |= tStr;
            for (std::string_view k : {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"})
                if (s.find(k)) bits |= tNum;
            if (!bits) bits = tAll;
        }
        if (s["nullable"].as_bool()) bits |= tNull;
        if (bits & tNum) bits &= static_cast<uint8_t>(~tInt);
        return bits;
    }

    Ex compile(const Value& s, const std::string& path) {
        if (!err.empty()) return gw::never();
        if (depth > kMaxDepth) return fail(path, "the schema is nested too deeply");
        ++depth;
        const Ex e = compile_node(s, path);
        --depth;
        return err.empty() ? e : gw::never();
    }

    Ex compile_node(const Value& s, const std::string& path) {
        if (s.is_bool()) return s.as_bool() ? any_value() : gw::never();
        if (!s.is_object()) return fail(path, "a schema must be an object or a boolean");
        if (!check_keywords(s, path)) return gw::never();
        if (const Value* ref = s.find("$ref")) {
            if (constrains_besides(s, {"$ref"})) {
                const Value* m = merge({{&s, path}}, path);
                return m ? compile(*m, path) : gw::never();
            }
            const Value* target = resolve(*ref, child(path, "$ref"));
            if (!target) return gw::never();
            if (target == &kTrue) return any_value();
            return compile_ref(*target, ref->as_string());
        }
        if (s.find("allOf") || ((s.find("anyOf") || s.find("oneOf")) && constrains_besides(s, {"anyOf", "oneOf"})) ||
            (s.find("anyOf") && s.find("oneOf"))) {
            const Value* m = merge({{&s, path}}, path);
            return m ? compile(*m, path) : gw::never();
        }
        for (std::string_view key : {"anyOf", "oneOf"}) {
            const Value* u = s.find(key);
            if (!u) continue;
            if (!u->is_array() || u->size() == 0)
                return fail(child(path, key), std::string(key) + " must be a non-empty list");
            std::vector<Ex> alts;
            for (size_t k = 0; k < u->size(); ++k) alts.push_back(compile((*u)[k], child(child(path, key), k)));
            if (!err.empty()) return gw::never();
            return gw::alt(alts);
        }
        bool ok;
        const uint8_t types = type_set(s, path, ok);
        if (!ok) return gw::never();
        if (s.find("enum") || s.find("const")) return compile_enum(s, path, types);
        std::vector<Ex> alts;
        for (uint8_t bit = 1; bit < 128 && err.empty(); bit = static_cast<uint8_t>(bit << 1)) {
            if (!(types & bit)) continue;
            switch (bit) {
                case tNull: alts.push_back(gw::lit("null")); break;
                case tBool: alts.push_back(gw::alt({gw::lit("true"), gw::lit("false")})); break;
                case tInt: alts.push_back(compile_number(s, path, true)); break;
                case tNum: alts.push_back(compile_number(s, path, false)); break;
                case tStr: alts.push_back(compile_string(s, path, false)); break;
                case tArr: alts.push_back(compile_array(s, path)); break;
                default: alts.push_back(compile_object(s, path)); break;
            }
        }
        if (!err.empty()) return gw::never();
        return gw::alt(alts);
    }

    // ---- enum and const ----

    Ex literal(const Value& v) {
        switch (v.type()) {
            case json::Type::null: return gw::lit("null");
            case json::Type::boolean: return gw::lit(v.as_bool() ? "true" : "false");
            case json::Type::number: {
                std::string t;
                json::dump(v, t);
                return gw::lit(t);
            }
            case json::Type::string: return gw::lit(json_string_text(v.as_string(), in_call));
            case json::Type::array: {
                if (v.size() == 0) return gw::seq({gw::lit("["), ws(), gw::lit("]")});
                std::vector<Ex> parts{gw::lit("["), ws()};
                for (size_t k = 0; k < v.size(); ++k) {
                    if (k) parts.insert(parts.end(), {gw::lit(","), ws()});
                    parts.push_back(literal(v[k]));
                }
                parts.insert(parts.end(), {ws(), gw::lit("]")});
                return gw::seq(parts);
            }
            case json::Type::object: {
                if (v.size() == 0) return gw::seq({gw::lit("{"), ws(), gw::lit("}")});
                std::vector<Ex> parts{gw::lit("{"), ws()};
                bool first = true;
                for (const Member& m : v.members()) {
                    if (!first) parts.insert(parts.end(), {gw::lit(","), ws()});
                    first = false;
                    parts.insert(parts.end(),
                                 {gw::lit(json_string_text(m.key, in_call)), gw::lit(":"), ws(), literal(m.value)});
                }
                parts.insert(parts.end(), {ws(), gw::lit("}")});
                return gw::seq(parts);
            }
        }
        return gw::never();
    }

    static bool type_ok(const Value& v, uint8_t types) {
        switch (v.type()) {
            case json::Type::null: return types & tNull;
            case json::Type::boolean: return types & tBool;
            case json::Type::number: return (types & tNum) || ((types & tInt) && num::is_integer(num::from_value(v)));
            case json::Type::string: return types & tStr;
            case json::Type::array: return types & tArr;
            case json::Type::object: return types & tObj;
        }
        return false;
    }

    // Whether an enum value meets the schema's other keywords (scalars only); false with err set when that cannot be
    // told and strict asks.
    bool value_ok(const Value& v, const Value& s, const std::string& path) {
        if (v.is_string()) {
            const size_t n = code_points(v.as_string());
            int64_t lim;
            if (s.find("minLength") && non_negative_int(s["minLength"], lim) && static_cast<int64_t>(n) < lim)
                return false;
            if (s.find("maxLength") && non_negative_int(s["maxLength"], lim) && static_cast<int64_t>(n) > lim)
                return false;
            for (std::string_view key : {"pattern", "format"}) {
                const Value* p = s.find(key);
                if (!p || !p->is_string()) continue;
                std::string_view text = p->as_string();
                if (key == "format") {
                    const char* f = rx::format_pattern(text);
                    if (!f) continue;   // reported in compile_enum
                    text = f;
                }
                rx::Regex re;
                std::string why;
                const rx::Status st = rx::parse(text, re, why);
                if (st == rx::Status::invalid) {
                    fail(child(path, key), "invalid pattern: " + why);
                    return false;
                }
                if (st == rx::Status::unsupported) {
                    if (reject(child(path, key), "the pattern feature " + why)) return false;
                    continue;
                }
                bool known = false;
                const bool hit = rx::search(re, v.as_string(), known);
                if (!known) {
                    if (reject(child(path, key), "checking an enum value against this pattern")) return false;
                    continue;
                }
                if (!hit) return false;
            }
            return true;
        }
        if (v.is_number()) {
            const num::Dec x = num::from_value(v);
            std::optional<num::Bound> lo, hi;
            if (!bounds(s, path, lo, hi)) return false;
            if (lo && (num::compare(x, lo->v) < 0 || (lo->excl && num::compare(x, lo->v) == 0))) return false;
            if (hi && (num::compare(x, hi->v) > 0 || (hi->excl && num::compare(x, hi->v) == 0))) return false;
            if (const Value* m = s.find("multipleOf"); m && m->is_number()) {
                // x / m exact: both scaled to integers by the longer fraction
                const num::Dec md = num::from_value(*m);
                const size_t f = std::max(x.f.size(), md.f.size());
                const auto scaled = [&](const num::Dec& d) {
                    std::string t = (d.i == "0" ? "" : d.i) + d.f + std::string(f - d.f.size(), '0');
                    const size_t nz = t.find_first_not_of('0');
                    return nz == std::string::npos ? std::string("0") : t.substr(nz);
                };
                const std::string xs = scaled(x), ms = scaled(md);
                if (ms.size() > 18 || ms == "0") {
                    if (reject(child(path, "multipleOf"), "checking an enum value against this multipleOf"))
                        return false;
                } else {
                    uint64_t mv = 0;
                    for (char c : ms) mv = mv * 10 + static_cast<uint64_t>(c - '0');
                    uint64_t r = 0;   // r < mv < 10^18, so r * 10 + 9 fits
                    for (char c : xs) r = (r * 10 + static_cast<uint64_t>(c - '0')) % mv;
                    if (r != 0) return false;
                }
            }
            return true;
        }
        if ((v.is_array() || v.is_object()) && constrains_besides(s, {"enum", "const", "type", "nullable"})) {
            if (reject(path, "enum or const of arrays or objects beside other keywords")) return false;
        }
        return true;
    }

    Ex compile_enum(const Value& s, const std::string& path, uint8_t types) {
        if (s.find("format") && s["format"].is_string() && !rx::format_pattern(s["format"].as_string()) &&
            reject(child(path, "format"), "format \"" + std::string(s["format"].as_string()) + "\""))
            return gw::never();
        std::vector<const Value*> values;
        if (const Value* e = s.find("enum")) {
            if (!e->is_array()) return fail(child(path, "enum"), "enum must be a list");
            for (const Value& v : e->items()) values.push_back(&v);
        }
        if (const Value* c = s.find("const")) {
            if (s.find("enum")) {
                std::vector<const Value*> both;
                for (const Value* v : values)
                    if (json_equal(*v, *c)) both.push_back(v);
                values = both;
            } else {
                values.push_back(c);
            }
        }
        std::vector<Ex> alts;
        for (const Value* v : values) {
            if (!type_ok(*v, types)) continue;
            if (!value_ok(*v, s, path)) {
                if (!err.empty()) return gw::never();
                continue;
            }
            alts.push_back(literal(*v));
        }
        return gw::alt(alts);
    }

    // ---- numbers ----

    bool bounds(const Value& s, const std::string& path, std::optional<num::Bound>& lo, std::optional<num::Bound>& hi) {
        const auto tighter_lo = [&](num::Bound b) {
            const int c = lo ? num::compare(b.v, lo->v) : 1;
            if (c > 0 || (c == 0 && b.excl)) lo = b;
        };
        const auto tighter_hi = [&](num::Bound b) {
            const int c = hi ? num::compare(b.v, hi->v) : -1;
            if (c < 0 || (c == 0 && b.excl)) hi = b;
        };
        for (std::string_view key : {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"}) {
            const Value* v = s.find(key);
            if (!v) continue;
            const bool excl = key.starts_with("exclusive");
            const bool low = key == "minimum" || key == "exclusiveMinimum";
            if (v->is_bool()) {   // draft 4: the flag makes minimum / maximum exclusive
                if (!excl) {
                    fail(child(path, key), std::string(key) + " must be a number");
                    return false;
                }
                const Value* base = s.find(low ? "minimum" : "maximum");
                if (v->as_bool() && base && base->is_number()) {
                    if (low) tighter_lo({num::from_value(*base), true});
                    else tighter_hi({num::from_value(*base), true});
                }
                continue;
            }
            if (!v->is_number()) {
                fail(child(path, key), std::string(key) + " must be a number");
                return false;
            }
            if (low) tighter_lo({num::from_value(*v), excl});
            else tighter_hi({num::from_value(*v), excl});
        }
        return true;
    }

    Ex compile_number(const Value& s, const std::string& path, bool integer) {
        std::optional<num::Bound> lo, hi;
        if (!bounds(s, path, lo, hi)) return gw::never();
        num::Dec step = one();
        int max_frac = -1;
        bool as_integer = integer;
        if (const Value* m = s.find("multipleOf")) {
            const std::string mp = child(path, "multipleOf");
            const num::Dec md = m->is_number() ? num::from_value(*m) : num::Dec();
            if (!m->is_number() || md.neg || (md.i == "0" && md.f.empty()))
                return fail(mp, "multipleOf must be a number above zero");
            if (integer) {
                if (!num::integer_step(md, step)) {
                    if (reject(mp, "multipleOf " + dec_text(md))) return gw::never();
                    step = one();
                }
            } else if (num::is_integer(md)) {
                as_integer = true;   // a multiple of an integer is an integer
                step = md;
            } else if (md.i == "0" && md.f.find_first_not_of('0') == md.f.size() - 1 && md.f.back() == '1') {
                max_frac = static_cast<int>(md.f.size());   // 10^-k: at most k fraction digits
            } else if (reject(mp, "multipleOf " + dec_text(md) + " for numbers (only powers of ten and integers)")) {
                return gw::never();
            }
        }
        if (as_integer) {
            if (!lo && !hi && step.i == "1") return any_integer();
            Ex out;
            std::string why;
            if (!num::integers(lo, hi, step, R, out, why)) {
                if (reject(child(path, "multipleOf"), why)) return gw::never();
                num::integers(lo, hi, one(), R, out, why);
            }
            return R.rule("int", out);
        }
        if (!lo && !hi && max_frac < 0) return any_number();
        return R.rule("num", num::decimals(lo, hi, max_frac));
    }

    // ---- strings ----

    Ex compile_string(const Value& s, const std::string& path, bool raw) {
        int64_t min_len = 0, max_len = -1;
        for (std::string_view key : {"minLength", "maxLength"}) {
            const Value* v = s.find(key);
            if (!v) continue;
            int64_t n;
            if (!non_negative_int(*v, n))
                return fail(child(path, key), std::string(key) + " must be a whole number >= 0");
            if (key == "minLength") {
                if (n > kMaxChars) {
                    if (reject(child(path, key), "minLength above " + std::to_string(kMaxChars))) return gw::never();
                    n = 0;
                }
                min_len = n;
            } else {
                max_len = n > kMaxChars ? -1 : n;
            }
        }
        if (max_len >= 0 && min_len > max_len) return gw::never();
        std::optional<rx::Regex> re;
        if (const Value* p = s.find("pattern")) {
            if (!p->is_string()) return fail(child(path, "pattern"), "pattern must be a string");
            rx::Regex r;
            std::string why;
            const rx::Status st = rx::parse(p->as_string(), r, why);
            if (st == rx::Status::invalid) return fail(child(path, "pattern"), "invalid pattern: " + why);
            if (st == rx::Status::unsupported) {
                if (reject(child(path, "pattern"), "the pattern feature " + why)) return gw::never();
            } else {
                re = std::move(r);
            }
        }
        if (const Value* f = s.find("format")) {
            if (!f->is_string()) return fail(child(path, "format"), "format must be a string");
            const char* fp = rx::format_pattern(f->as_string());
            if (!fp) {
                if (reject(child(path, "format"), "format \"" + std::string(f->as_string()) + "\"")) return gw::never();
            } else if (re) {
                if (reject(child(path, "format"), "format beside pattern")) return gw::never();
            } else {
                rx::Regex r;
                std::string why;
                rx::parse(fp, r, why);
                re = std::move(r);
            }
        }
        if (re) {
            int64_t rmin, rmax;
            rx::lengths(*re, rmin, rmax);
            if ((min_len > rmin || (max_len >= 0 && (rmax < 0 || rmax > max_len))) &&
                !rx::clamp_lengths(*re, min_len, max_len)) {
                const char* key = min_len > rmin ? "minLength" : "maxLength";
                if (reject(child(path, key), std::string(key) + " beside this pattern or format")) return gw::never();
            }
            if (re->branches.empty()) return gw::never();
        } else if (min_len == 0 && max_len < 0) {
            if (!raw) return any_string();
            return call_safe(false);
        }
        const Ex body =
            in_call ? call_string(re ? &*re : nullptr, min_len, max_len, raw) : plain_string(re, min_len, max_len);
        if (body.never)
            return fail(child(path, s.find("pattern") ? "pattern" : "format"),
                        !raw ? "the pattern matches no string"
                             : "every text of the pattern holds a tool-call tag (" + cut_tags() + "), which ends the "
                               "parameter early");
        if (raw) return R.rule("text", body);
        return R.rule("str", gw::seq({gw::lit("\""), body, gw::lit("\"")}));
    }
    // The text of a JSON string outside a call: the pattern's branches (free where not anchored), or the lengths.
    Ex plain_string(const std::optional<rx::Regex>& re, int64_t min_len, int64_t max_len) {
        if (!re) return gw::rep(any_char(), min_len, max_len);
        const auto unit = [&](const CharSet& c) { return json_unit(c); };
        const Ex any_run = gw::star(any_char());
        std::vector<Ex> alts;
        for (const rx::Regex::Branch& b : re->branches)
            alts.push_back(gw::seq({b.at_start ? gw::eps() : any_run, rx::emit(b.body, unit),
                                    b.at_end ? gw::eps() : any_run}));
        return gw::alt(alts);
    }
    // The same inside a call (raw text or a JSON string's text), walked with the call tags (schema_guard.h): '<'
    // where it begins no tag, nothing that completes one.
    Ex call_string(const rx::Regex* re, int64_t min_len, int64_t max_len, bool raw) {
        rx::Node any;
        any.k = rx::Node::set;
        any.chars = CharSet::all();
        rx::Node run;
        run.k = rx::Node::rep;
        run.kids = {any};
        run.max = -1;
        std::vector<rx::Node> branches;
        if (re) {
            for (const rx::Regex::Branch& b : re->branches) {
                rx::Node n;
                if (!b.at_start) n.kids.push_back(run);
                n.kids.push_back(b.body);
                if (!b.at_end) n.kids.push_back(run);
                branches.push_back(std::move(n));
            }
        } else {
            run.min = min_len;
            run.max = max_len;
            branches.push_back(run);
        }
        double cost = 0;
        const guard::Tags tags(kCallTags,
                               guard::choose_cut(kCallTags, branches, std::min(guard::kStringBudget, guard_left), cost));
        cut = tags.cut();
        const size_t before = R.defined();
        const auto units = [&](int st, const CharSet& set, std::vector<std::pair<int, Ex>>& out) {
            call_units(tags, raw, st, set, out);
        };
        const Ex body = guard::strings(R, tags, branches, units);
        guard_left -= static_cast<double>(R.defined() - before);   // rules shared with an earlier string cost nothing
        return body;
    }
    // The call tags as the last call_string() cut them.
    std::string cut_tags() const {
        const guard::Tags tags(kCallTags, cut);
        std::string t;
        for (const std::string& tag : tags.tags()) t += (t.empty() ? "" : ", ") + tag;
        return t;
    }

    // ---- arrays ----

    Ex compile_array(const Value& s, const std::string& path) {
        int64_t min_items = 0, max_items = -1;
        for (std::string_view key : {"minItems", "maxItems"}) {
            const Value* v = s.find(key);
            if (!v) continue;
            int64_t n;
            if (!non_negative_int(*v, n))
                return fail(child(path, key), std::string(key) + " must be a whole number >= 0");
            if (key == "minItems") {
                if (n > kMaxItems) {
                    if (reject(child(path, key), "minItems above " + std::to_string(kMaxItems))) return gw::never();
                    n = 0;
                }
                min_items = n;
            } else {
                max_items = n > kMaxItems ? -1 : n;
            }
        }
        if (max_items >= 0 && min_items > max_items) return gw::never();
        if (max_items == 0) return gw::seq({gw::lit("["), ws(), gw::lit("]")});
        // the tuple part and the schema of the rest
        std::vector<std::pair<const Value*, std::string>> prefix;
        const Value* rest = &kTrue;
        std::string rest_path = child(path, "items");
        const Value* items = s.find("items");
        if (const Value* p = s.find("prefixItems")) {
            if (!p->is_array()) return fail(child(path, "prefixItems"), "prefixItems must be a list");
            for (size_t k = 0; k < p->size(); ++k) prefix.push_back({&(*p)[k], child(child(path, "prefixItems"), k)});
            if (items) rest = items;
        } else if (items && items->is_array()) {   // the tuple form of drafts before 2020-12
            for (size_t k = 0; k < items->size(); ++k) prefix.push_back({&(*items)[k], child(child(path, "items"), k)});
            if (const Value* a = s.find("additionalItems")) {
                rest = a;
                rest_path = child(path, "additionalItems");
            }
        } else if (items) {
            rest = items;
        }
        if (!rest->is_object() && !rest->is_bool()) return fail(rest_path, "items must be a schema");
        const std::vector<const Value*> saved = std::move(left);
        left.clear();
        std::vector<Ex> pe;
        for (auto& [v, p] : prefix) pe.push_back(compile(*v, p));
        const Ex re = compile(*rest, rest_path);
        left = saved;
        if (!err.empty()) return gw::never();
        const Ex comma = gw::seq({gw::lit(","), ws()});
        // from[i]: the elements from position i on, each after a comma (something came before)
        const size_t k = pe.size();
        std::vector<Ex> from(k + 1);
        {
            const int64_t need = std::max<int64_t>(0, min_items - static_cast<int64_t>(k));
            const int64_t room = max_items < 0 ? -1 : std::max<int64_t>(0, max_items - static_cast<int64_t>(k));
            from[k] = room == 0 ? (need > 0 ? gw::never() : gw::eps()) : gw::rep(gw::seq({comma, re}), need, room);
        }
        for (size_t i = k; i-- > 1;) {
            if (max_items >= 0 && static_cast<int64_t>(i) >= max_items) {
                from[i] = gw::eps();
                continue;
            }
            const Ex el = gw::seq({comma, pe[i], from[i + 1]});
            from[i] = R.rule("items", static_cast<int64_t>(i) < min_items ? el : gw::opt(el));
        }
        Ex first;
        if (k > 0) {
            first = gw::seq({pe[0], from[1]});
        } else {
            const int64_t need = std::max<int64_t>(0, min_items - 1);
            const int64_t room = max_items < 0 ? -1 : max_items - 1;
            first = gw::seq({re, gw::rep(gw::seq({comma, re}), need, room)});
        }
        if (min_items > 0 && first.never) return gw::never();
        const Ex body = min_items > 0 ? gw::seq({gw::lit("["), ws(), first, ws(), gw::lit("]")})
                                      : gw::seq({gw::lit("["), ws(), gw::opt(gw::seq({first, ws()})), gw::lit("]")});
        return R.rule("arr", body);
    }

    // ---- objects ----

    // The one spelling of a key character the compiler writes, so a key's text tells its value.
    std::string key_spelling(uint32_t c) const {
        if (key_escaped().has(c)) {
            if (c == '<') return "\\u003c";
            const std::string t = json_string_text(std::string(1, static_cast<char>(c)), false);
            return t.substr(1, t.size() - 2);
        }
        std::string s;
        gw::append_utf8(c, s);
        return s;
    }
    Ex key_escapes() {
        return R.shared("keyesc", [&] {
            std::vector<Ex> alts;
            const CharSet esc = key_escaped();
            for (auto [lo, hi] : esc.ranges())
                for (uint32_t c = lo; c <= hi; ++c) alts.push_back(gw::lit(key_spelling(c)));
            return gw::alt(alts);
        });
    }
    Ex key_char() {
        return R.shared("keychar", [&] { return gw::alt({gw::cls(CharSet::all().minus(key_escaped())), key_escapes()}); });
    }
    // One key character other than those in `except`.
    Ex key_char_except(const std::vector<uint32_t>& except) {
        CharSet ex;
        for (uint32_t c : except) ex.add(c, c);
        if (ex.inter(key_escaped()).empty())
            return gw::alt({gw::cls(CharSet::all().minus(key_escaped()).minus(ex)), key_escapes()});
        std::vector<Ex> alts{gw::cls(CharSet::all().minus(key_escaped()).minus(ex))};
        const CharSet esc = key_escaped().minus(ex);
        for (auto [lo, hi] : esc.ranges())
            for (uint32_t c = lo; c <= hi; ++c) alts.push_back(gw::lit(key_spelling(c)));
        return gw::alt(alts);
    }
    // The text of any key that is none of `keys` (code points), from the trie node `node` on.
    Ex other_key(const std::vector<std::vector<uint32_t>>& keys, const std::vector<uint32_t>& node) {
        bool full = false;
        std::vector<uint32_t> next;
        for (const auto& k : keys) {
            if (k.size() < node.size() || !std::equal(node.begin(), node.end(), k.begin())) continue;
            if (k.size() == node.size()) full = true;
            else if (std::find(next.begin(), next.end(), k[node.size()]) == next.end()) next.push_back(k[node.size()]);
        }
        std::vector<Ex> alts;
        if (!full) alts.push_back(gw::eps());
        alts.push_back(gw::seq({key_char_except(next), gw::star(key_char())}));
        for (uint32_t c : next) {
            std::vector<uint32_t> n2 = node;
            n2.push_back(c);
            alts.push_back(gw::seq({gw::lit(key_spelling(c)), other_key(keys, n2)}));
        }
        return R.rule("k", gw::alt(alts));
    }

    Ex compile_object(const Value& s, const std::string& path) {
        const Value* props = s.find("properties");
        if (props && !props->is_object()) return fail(child(path, "properties"), "properties must be an object");
        const Value* req = s.find("required");
        if (req && !req->is_array()) return fail(child(path, "required"), "required must be a list of names");
        for (size_t k = 0; req && k < req->size(); ++k)
            if (!(*req)[k].is_string())
                return fail(child(child(path, "required"), k), "required must be a list of names");
        const Value* addl = s.find("additionalProperties");
        if (addl && !addl->is_bool() && !addl->is_object())
            return fail(child(path, "additionalProperties"), "additionalProperties must be a boolean or a schema");
        const bool extra = !addl || !addl->is_bool() || addl->as_bool();
        const auto required = [&](std::string_view key) {
            for (size_t k = 0; req && k < req->size(); ++k)
                if ((*req)[k].as_string() == key) return true;
            return false;
        };
        struct Entry {
            std::string_view key;
            const Value* schema;
            bool req;
            std::string path;
        };
        std::vector<Entry> entries;
        if (props)
            for (const Member& m : props->members())
                entries.push_back({m.key, &m.value, required(m.key), child(child(path, "properties"), m.key)});
        for (size_t k = 0; req && k < req->size(); ++k) {
            const std::string_view key = (*req)[k].as_string();
            bool seen = false;
            for (const Entry& e : entries) seen = seen || e.key == key;
            if (seen) continue;
            if (!extra) return gw::never();   // required, but no such property is allowed
            entries.push_back({key, addl ? addl : &kTrue, true, child(child(path, "required"), k)});
        }
        size_t nreq = 0;
        for (const Entry& e : entries) nreq += e.req;
        for (std::string_view key : {"minProperties", "maxProperties"}) {
            const Value* v = s.find(key);
            if (!v) continue;
            int64_t n;
            if (!non_negative_int(*v, n))
                return fail(child(path, key), std::string(key) + " must be a whole number >= 0");
            const auto u = static_cast<uint64_t>(n);
            if (key == "maxProperties" && u < nreq) return gw::never();
            const bool holds = key == "minProperties" ? u <= nreq : (!extra && u >= entries.size());
            if (!holds && reject(child(path, key), std::string(key) + " beyond what required and properties give"))
                return gw::never();
        }
        // the values, with no text open before them
        const std::vector<const Value*> saved = std::move(left);
        left.clear();
        std::vector<Ex> kv;
        std::vector<bool> kreq;
        std::vector<std::vector<uint32_t>> keys;
        bool dead = false;   // a required property allows no value
        for (const Entry& e : entries) {
            const Ex v = compile(*e.schema, e.path);
            if (!err.empty()) break;
            std::vector<uint32_t> cps;
            for (size_t i = 0; i < e.key.size();) {
                uint32_t cp;
                if (!gw::next_utf8(e.key, i, cp)) break;
                cps.push_back(cp);
            }
            keys.push_back(std::move(cps));
            if (v.never) {
                dead = dead || e.req;
                continue;
            }
            kv.push_back(R.rule("kv", gw::seq({gw::lit(json_string_text(e.key, in_call)), gw::lit(":"), ws(), v}), 32));
            kreq.push_back(e.req);
        }
        Ex xkv = gw::never();
        if (extra && err.empty() && !dead) {
            const Ex xv = addl && addl->is_object() ? compile(*addl, child(path, "additionalProperties")) : any_value();
            if (!xv.never) {
                const Ex key = R.named("key", gw::seq({gw::lit("\""), other_key(keys, {}), gw::lit("\"")}));
                xkv = gw::seq({key, gw::lit(":"), ws(), xv});
            }
        }
        left = saved;
        if (!err.empty() || dead) return gw::never();
        const Ex comma = gw::seq({gw::lit(","), ws()});
        const size_t n = kv.size();
        const bool all_req = std::find(kreq.begin(), kreq.end(), false) == kreq.end();
        if (all_req && xkv.never) {   // a plain sequence
            if (n == 0) return gw::seq({gw::lit("{"), ws(), gw::lit("}")});
            std::vector<Ex> parts{gw::lit("{"), ws()};
            for (size_t i = 0; i < n; ++i) {
                if (i) parts.push_back(comma);
                parts.push_back(kv[i]);
            }
            parts.insert(parts.end(), {ws(), gw::lit("}")});
            return R.rule("obj", gw::seq(parts));
        }
        // rest[i]: members i.. after something was written; first[i]: members i.. with nothing written yet, at least one
        std::vector<Ex> rest(n + 1), first(n + 1);
        const Ex tail = gw::star(gw::seq({comma, xkv}));
        rest[n] = R.rule("rest", tail);
        first[n] = R.rule("first", gw::seq({xkv, rest[n]}));
        for (size_t i = n; i-- > 0;) {
            const Ex item = gw::seq({comma, kv[i]});
            rest[i] = R.rule("rest", kreq[i] ? gw::seq({item, rest[i + 1]}) : gw::seq({gw::opt(item), rest[i + 1]}));
            first[i] = R.rule("first", kreq[i] ? gw::seq({kv[i], rest[i + 1]})
                                               : gw::alt({gw::seq({kv[i], rest[i + 1]}), first[i + 1]}));
        }
        const bool any_req = std::find(kreq.begin(), kreq.end(), true) != kreq.end();
        const Ex body = any_req ? gw::seq({gw::lit("{"), ws(), first[0], ws(), gw::lit("}")})
                                : gw::seq({gw::lit("{"), ws(), gw::opt(gw::seq({first[0], ws()})), gw::lit("}")});
        return R.rule("obj", body);
    }

    // ---- allOf ----

    struct Part {
        const Value* s;
        std::string path;
    };

    // The members of an allOf (and the schema around it) as plain schemas: $ref followed, nested allOf opened.
    bool flatten(const Part& p, std::vector<Part>& out, int hops) {
        if (hops > 64 || out.size() > 64) {
            fail(p.path, "allOf too deep or too long");
            return false;
        }
        const Value& s = *p.s;
        if (s.is_bool()) {
            out.push_back(p);
            return true;
        }
        if (!s.is_object()) {
            fail(p.path, "a schema must be an object or a boolean");
            return false;
        }
        if (!check_keywords(s, p.path)) return false;
        if (const Value* ref = s.find("$ref")) {
            const Value* t = resolve(*ref, child(p.path, "$ref"));
            if (!t) return false;
            if (open.count(t) && std::find(left.begin(), left.end(), t) != left.end()) {
                fail(p.path, "the schema refers to itself before any text is written (left recursion)");
                return false;
            }
            if (!flatten({t, std::string(ref->as_string())}, out, hops + 1)) return false;
            if (constrains_besides(s, {"$ref"})) return flatten({keep(without(s, {"$ref"})), p.path}, out, hops + 1);
            return true;
        }
        if (const Value* all = s.find("allOf")) {
            if (!all->is_array() || all->size() == 0) {
                fail(child(p.path, "allOf"), "allOf must be a non-empty list");
                return false;
            }
            for (size_t k = 0; k < all->size(); ++k)
                if (!flatten({&(*all)[k], child(child(p.path, "allOf"), k)}, out, hops + 1)) return false;
            if (constrains_besides(s, {"allOf"})) out.push_back({keep(without(s, {"allOf"})), p.path});
            return true;
        }
        out.push_back(p);
        return true;
    }

    // One schema that means all of `parts` (README.md "allOf"); nullptr with err set when they do not merge.
    const Value* merge(const std::vector<Part>& parts, const std::string& path) {
        std::vector<Part> flat;
        for (const Part& p : parts)
            if (!flatten(p, flat, 0)) return nullptr;
        std::vector<Part> plain;
        for (const Part& p : flat) {
            if (p.s->is_bool()) {
                if (!p.s->as_bool()) return &kFalse;
                continue;
            }
            plain.push_back(p);
        }
        if (plain.empty()) return &kTrue;
        // a member with alternatives: the others distributed over them
        for (size_t i = 0; i < plain.size(); ++i) {
            for (std::string_view key : {"anyOf", "oneOf"}) {
                const Value* u = plain[i].s->find(key);
                if (!u) continue;
                if (!u->is_array() || u->size() == 0) {
                    fail(child(plain[i].path, key), std::string(key) + " must be a non-empty list");
                    return nullptr;
                }
                std::vector<Value> branches;
                for (size_t b = 0; b < u->size(); ++b) {
                    std::vector<Part> with = plain;
                    with[i] = {keep(without(*plain[i].s, {key})), plain[i].path};
                    with.push_back({&(*u)[b], child(child(plain[i].path, key), b)});
                    const Value* m = merge(with, path);
                    if (!m) return nullptr;
                    if (m->is_bool() && !m->as_bool()) continue;
                    if (m->is_object() && m->size() == 1 && m->find("anyOf")) {
                        for (const Value& x : (*m)["anyOf"].items()) branches.push_back(x);
                    } else {
                        branches.push_back(*m);
                    }
                    if (branches.size() > kMaxBranches) {
                        fail(path, "allOf over anyOf makes more than " + std::to_string(kMaxBranches) +
                                       " alternatives, which is not supported");
                        return nullptr;
                    }
                }
                if (branches.empty()) return &kFalse;
                return keep(make_object({{"anyOf", make_array(std::move(branches))}}));
            }
        }
        if (plain.size() == 1) return plain[0].s;
        return merge_plain(plain, path);
    }

    const Value* merge_plain(const std::vector<Part>& ps, const std::string& path) {
        std::vector<Member> out;
        // types: those all of them allow
        uint8_t types = tAll;
        bool typed = false;
        for (const Part& p : ps) {
            if (!p.s->find("type")) continue;
            bool ok;
            uint8_t b = type_set(*p.s, p.path, ok);
            if (!ok) return nullptr;
            if (b & tNum) b |= tInt;   // number admits integers
            typed = true;
            types &= b;
        }
        if (typed) {
            if (types & tNum) types &= static_cast<uint8_t>(~tInt);
            std::vector<Value> names;
            for (uint8_t bit = 1; bit < 128; bit = static_cast<uint8_t>(bit << 1))
                if (types & bit) names.push_back(Value::string(type_name(bit)));
            if (names.empty()) return &kFalse;
            out.push_back({"type", make_array(std::move(names))});
        }
        // enum and const: the values all of them allow
        std::optional<std::vector<Value>> values;
        for (const Part& p : ps) {
            for (std::string_view key : {"enum", "const"}) {
                const Value* e = p.s->find(key);
                if (!e) continue;
                std::vector<Value> list;
                if (key == "const") {
                    list.push_back(*e);
                } else if (e->is_array()) {
                    list.assign(e->items().begin(), e->items().end());
                } else {
                    fail(child(p.path, key), "enum must be a list");
                    return nullptr;
                }
                if (!values) {
                    values = std::move(list);
                    continue;
                }
                std::vector<Value> both;
                for (const Value& v : *values)
                    for (const Value& w : list)
                        if (json_equal(v, w)) {
                            both.push_back(v);
                            break;
                        }
                values = std::move(both);
            }
        }
        if (values) out.push_back({"enum", make_array(std::move(*values))});
        // properties: each key's schemas from every member, additionalProperties standing in where a member lacks it
        bool any_obj = false;
        for (const Part& p : ps)
            any_obj = any_obj || p.s->find("properties") || p.s->find("additionalProperties") || p.s->find("required");
        if (any_obj) {
            std::vector<std::string_view> keys;
            for (const Part& p : ps)
                for (const Member& m : (*p.s)["properties"].members())
                    if (std::find(keys.begin(), keys.end(), m.key) == keys.end()) keys.push_back(m.key);
            std::vector<Value> required;
            for (const Part& p : ps)
                for (const Value& r : (*p.s)["required"].items()) {
                    bool seen = false;
                    for (const Value& x : required) seen = seen || x.as_string() == r.as_string();
                    if (!seen) required.push_back(r);
                }
            std::vector<Member> props;
            for (std::string_view k : keys) {
                std::vector<Value> list;
                bool banned = false;
                for (const Part& p : ps) {
                    const Value* own = (*p.s)["properties"].find(k);
                    const Value* ad = p.s->find("additionalProperties");
                    if (own) list.push_back(*own);
                    else if (ad && ad->is_bool() && !ad->as_bool()) banned = true;
                    else if (ad && ad->is_object()) list.push_back(*ad);
                }
                if (banned) {
                    for (const Value& r : required)
                        if (r.as_string() == k) return &kFalse;
                    props.push_back({k, kFalse});
                    continue;
                }
                props.push_back({k, list.size() == 1 ? list[0] : make_object({{"allOf", make_array(std::move(list))}})});
            }
            out.push_back({"properties", make_object(std::move(props))});
            if (!required.empty()) out.push_back({"required", make_array(std::move(required))});
            std::vector<Value> extra;
            bool closed = false;
            for (const Part& p : ps) {
                const Value* ad = p.s->find("additionalProperties");
                if (!ad) continue;
                if (ad->is_bool()) closed = closed || !ad->as_bool();
                else extra.push_back(*ad);
            }
            if (closed) out.push_back({"additionalProperties", kFalse});
            else if (extra.size() == 1) out.push_back({"additionalProperties", extra[0]});
            else if (extra.size() > 1)
                out.push_back({"additionalProperties", make_object({{"allOf", make_array(std::move(extra))}})});
        }
        // arrays
        std::vector<Value> items;
        const Value* prefix = nullptr;
        for (const Part& p : ps) {
            const Value* it = p.s->find("items");
            const Value* pf = p.s->find("prefixItems");
            if (it && it->is_array()) {
                pf = it;
                it = p.s->find("additionalItems");
            }
            if (pf) {
                if (prefix && !json_equal(*prefix, *pf)) {
                    if (reject(path, "allOf with two different tuples (prefixItems)")) return nullptr;
                    continue;
                }
                prefix = pf;
            }
            if (it) items.push_back(*it);
        }
        if (prefix) out.push_back({"prefixItems", *prefix});
        if (items.size() == 1) out.push_back({"items", items[0]});
        else if (items.size() > 1) out.push_back({"items", make_object({{"allOf", make_array(std::move(items))}})});
        // sizes: the tightest
        for (std::string_view key : {"minItems", "minLength", "minProperties", "maxItems", "maxLength", "maxProperties"}) {
            const bool low = key.starts_with("min");
            const Value* best = nullptr;
            for (const Part& p : ps) {
                const Value* v = p.s->find(key);
                if (!v) continue;
                const int c = best ? num::compare(num::from_value(*v), num::from_value(*best)) : 0;
                if (!best || (low ? c > 0 : c < 0)) best = v;
            }
            if (best) out.push_back({key, *best});
        }
        // numeric bounds: the tightest, as plain numbers
        std::optional<num::Bound> lo, hi;
        Value lo_v, hi_v;
        for (const Part& p : ps) {
            std::optional<num::Bound> a, b;
            if (!bounds(*p.s, p.path, a, b)) return nullptr;
            const auto source = [&](bool low, bool excl) {
                const Value* v =
                    p.s->find(low ? (excl ? "exclusiveMinimum" : "minimum") : (excl ? "exclusiveMaximum" : "maximum"));
                if (v && v->is_number()) return *v;
                return (*p.s)[low ? "minimum" : "maximum"];   // draft 4: the flag made it exclusive
            };
            if (a && (!lo || num::compare(a->v, lo->v) > 0 || (num::compare(a->v, lo->v) == 0 && a->excl))) {
                lo = a;
                lo_v = source(true, a->excl);
            }
            if (b && (!hi || num::compare(b->v, hi->v) < 0 || (num::compare(b->v, hi->v) == 0 && b->excl))) {
                hi = b;
                hi_v = source(false, b->excl);
            }
        }
        if (lo) out.push_back({lo->excl ? "exclusiveMinimum" : "minimum", lo_v});
        if (hi) out.push_back({hi->excl ? "exclusiveMaximum" : "maximum", hi_v});
        // keywords that must agree
        for (std::string_view key : {"multipleOf", "pattern", "format"}) {
            const Value* first = nullptr;
            for (const Part& p : ps) {
                const Value* v = p.s->find(key);
                if (!v) continue;
                if (first && !json_equal(*first, *v)) {
                    if (reject(path, "allOf with two different " + std::string(key) + " values")) return nullptr;
                    continue;
                }
                if (!first) first = v;
            }
            if (first) out.push_back({key, *first});
        }
        for (const Part& p : ps)
            if (const Value* u = p.s->find("uniqueItems")) {
                out.push_back({"uniqueItems", *u});
                break;
            }
        return keep(make_object(std::move(out)));
    }

    // ---- raw text of a tool's string parameter ----

    Ex raw_of(const Value& s, const std::string& path) {
        if (!err.empty()) return gw::never();
        if (++depth > kMaxDepth) {
            --depth;
            return fail(path, "the schema is nested too deeply");
        }
        const Ex e = raw_node(s, path);
        --depth;
        return err.empty() ? e : gw::never();
    }

    Ex raw_node(const Value& s, const std::string& path) {
        if (s.is_bool()) return s.as_bool() ? call_safe(false) : gw::never();
        if (!s.is_object()) return fail(path, "a schema must be an object or a boolean");
        if (!check_keywords(s, path)) return gw::never();
        if (s.find("allOf") || s.find("anyOf") || s.find("oneOf") || s.find("$ref")) {
            const Value* m = merge({{&s, path}}, path);
            if (!m) return gw::never();
            if (m == &s) return fail(path, "this schema cannot be written as raw text");
            if (m->is_object() && m->size() == 1 && m->find("anyOf")) {
                const Value& u = (*m)["anyOf"];
                std::vector<Ex> alts;
                for (size_t k = 0; k < u.size(); ++k) alts.push_back(raw_of(u[k], path));
                return gw::alt(alts);
            }
            return raw_of(*m, path);
        }
        bool ok;
        const uint8_t types = type_set(s, path, ok);
        if (!ok) return gw::never();
        if (!(types & tStr)) return gw::never();
        if (s.find("enum") || s.find("const")) {
            if (s.find("format") && s["format"].is_string() && !rx::format_pattern(s["format"].as_string()) &&
                reject(child(path, "format"), "format \"" + std::string(s["format"].as_string()) + "\""))
                return gw::never();
            std::vector<const Value*> values;
            if (const Value* e = s.find("enum"); e && e->is_array())
                for (const Value& v : e->items()) values.push_back(&v);
            if (const Value* c = s.find("const")) {
                if (s.find("enum")) {
                    std::vector<const Value*> both;
                    for (const Value* v : values)
                        if (json_equal(*v, *c)) both.push_back(v);
                    values = both;
                } else {
                    values.push_back(c);
                }
            }
            std::vector<Ex> alts;
            for (const Value* v : values) {
                if (!v->is_string()) continue;
                if (!value_ok(*v, s, path)) {
                    if (!err.empty()) return gw::never();
                    continue;
                }
                if (holds_call_tag(v->as_string())) {
                    if (reject(child(path, "enum"), "an enum value holding </parameter> or </function> as raw text"))
                        return gw::never();
                    continue;
                }
                alts.push_back(gw::lit(v->as_string()));
            }
            return gw::alt(alts);
        }
        return compile_string(s, path, true);
    }
};

SchemaCompiler::SchemaCompiler(gw::Rules& rules, const SchemaOptions& options, bool in_call)
    : impl_(std::make_unique<Impl>(rules, options, in_call)) {}
SchemaCompiler::~SchemaCompiler() = default;

void SchemaCompiler::set_context(std::string_view where) { impl_->where.assign(where); }

bool SchemaCompiler::value(const Value& schema, const Value& root, std::string_view path, std::string_view self,
                           gw::Ex& out, std::string& err) {
    Impl& m = *impl_;
    m.err.clear();
    m.root = &root;
    m.left.clear();
    m.depth = 0;
    if (!self.empty()) {
        m.ref_rule[&root] = std::string(self);
        m.open.insert(&root);
        m.left.push_back(&root);
    }
    out = m.compile(schema, std::string(path));
    if (!self.empty()) m.open.erase(&root);
    m.left.clear();
    m.nothing = m.err.empty() && out.never;
    if (m.nothing) m.fail(std::string(path), "the schema allows no value");
    err = m.err;
    return m.err.empty();
}

bool SchemaCompiler::raw_text(const Value& schema, const Value& root, std::string_view path, bool null_ok,
                              gw::Ex& out, std::string& err) {
    Impl& m = *impl_;
    m.err.clear();
    m.root = &root;
    m.left.clear();
    m.depth = 0;
    out = m.raw_of(schema, std::string(path));
    if (null_ok && m.err.empty()) out = gw::alt({out, gw::lit("null")});
    m.nothing = m.err.empty() && out.never;
    if (m.nothing) m.fail(std::string(path), "the schema allows no text");
    err = m.err;
    return m.err.empty();
}

bool SchemaCompiler::allows_nothing() const { return impl_->nothing; }

int SchemaCompiler::guard_cut() const { return impl_->cut; }

gw::Ex SchemaCompiler::any_value() { return impl_->any_value(); }
gw::Ex SchemaCompiler::any_object() { return impl_->any_object(); }
gw::Ex SchemaCompiler::raw_any() { return impl_->call_safe(false); }
gw::Ex SchemaCompiler::ws() { return impl_->ws(); }

}  // namespace detail

bool schema_rules(const json::Value& schema, std::string_view name, const SchemaOptions& options, std::string& gbnf,
                  std::string& err) {
    const size_t start = gbnf.size();
    gw::Rules rules(name, gbnf);
    detail::SchemaCompiler c(rules, options, false);
    gw::Ex body;
    if (!c.value(schema, schema, "#", name, body, err)) {
        gbnf.resize(start);
        return false;
    }
    rules.define(std::string(name), body);
    if (!gw::check_rules(std::string_view(gbnf).substr(start), name, err)) {
        gbnf.resize(start);
        return false;
    }
    return true;
}

void any_json_rules(std::string_view name, bool object_only, std::string& gbnf) {
    gw::Rules rules(name, gbnf);
    detail::SchemaCompiler c(rules, SchemaOptions{}, false);
    const gw::Ex body = object_only ? c.any_object() : c.any_value();
    rules.define(std::string(name), body);
}

bool response_format_gbnf(const json::Value* schema, const SchemaOptions& options, int32_t end_id, std::string& gbnf,
                          std::string& err) {
    const size_t start = gbnf.size();
    if (schema) {
        if (!schema_rules(*schema, "json", options, gbnf, err)) return false;
    } else {
        any_json_rules("json", true, gbnf);
    }
    const gw::Ex blank = gw::rep(gw::cls(gw::CharSet::of(" \t\n")), 0, 4);
    gw::Rules rules("root", gbnf);
    rules.define("root", gw::seq({blank, gw::ref("json"), blank, gw::tok(end_id)}));
    if (!gw::check_rules(std::string_view(gbnf).substr(start), "root", err)) {
        gbnf.resize(start);
        return false;
    }
    return true;
}

}  // namespace fp4::grammar
