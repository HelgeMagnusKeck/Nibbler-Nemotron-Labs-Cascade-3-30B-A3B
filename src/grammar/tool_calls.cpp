// tool_calls.cpp - tool calls written as GBNF in Qwen4's call format (tool_calls.h, README.md "Tool calls"): the
// body after <tool_call> is "\n<function=NAME>\n", one "<parameter=KEY>\nVALUE\n</parameter>\n" block per argument,
// then "</function>\n" and </tool_call>. A strict tool's arguments follow its schema; any other tool's are free text.
#include "src/grammar/tool_calls.h"

#include <algorithm>
#include <unordered_map>

#include "src/chat/schema.h"
#include "src/grammar/schema_compiler.h"

namespace fp4::grammar {

namespace {

using gw::CharSet;
using gw::Ex;
using json::Member;
using json::Value;

constexpr int kKeyMax = 128;   // characters of a parameter name a free (not strict) call writes

// Keywords on a strict tool's parameter object that the call format cannot hold to (README.md "Tool calls").
constexpr std::string_view kTopUnsupported[] = {
    "anyOf", "oneOf", "allOf", "$ref", "not", "if", "then", "else", "enum", "const", "minProperties",
    "maxProperties", "patternProperties", "propertyNames", "dependentRequired", "dependentSchemas", "dependencies",
    "unevaluatedProperties"};

std::string_view strip(std::string_view s) {
    constexpr std::string_view kSpace = " \t\n\r\f\v";
    const size_t a = s.find_first_not_of(kSpace);
    if (a == std::string_view::npos) return {};
    return s.substr(a, s.find_last_not_of(kSpace) - a + 1);
}

std::string pointer_key(std::string_view k) {
    std::string s;
    for (char c : k) {
        if (c == '~') s += "~0";
        else if (c == '/') s += "~1";
        else s += c;
    }
    return s;
}

bool valid_utf8(std::string_view s) {
    for (size_t i = 0; i < s.size();) {
        uint32_t cp;
        if (!gw::next_utf8(s, i, cp)) return false;
    }
    return true;
}

struct Writer {
    gw::Rules& R;
    detail::SchemaCompiler sc;
    std::string err;

    explicit Writer(gw::Rules& r) : R(r), sc(r, SchemaOptions{true}, true) {}

    // Free arguments: any parameter blocks the reply parser reads.
    Ex free_args() {
        return R.shared("free", [&] {
            const CharSet key = CharSet::all().minus(CharSet::of("<>\n"));
            const Ex block = gw::seq({gw::lit("<parameter="), gw::rep(gw::cls(key), 1, kKeyMax), gw::lit(">\n"),
                                      sc.raw_any(), gw::lit("\n</parameter>\n")});
            return gw::star(block);
        });
    }

    bool fail(std::string e) {
        err = std::move(e);
        return false;
    }

    // The argument blocks of a strict tool; false with err set.
    bool strict_args(const ToolSpec& t, Ex& out) {
        const std::string where = "tool " + std::string(t.name) + ": ";
        sc.set_context(where);
        if (!t.parameters) {
            out = gw::eps();
            return true;
        }
        const Value& p = *t.parameters;
        if (!p.is_object()) return fail(where + "#: the parameters must be a JSON schema object");
        if (const Value* ty = p.find("type"); ty && !(ty->is_string() && ty->as_string() == "object"))
            return fail(where + "#/type: the parameters of a strict tool must be of type object");
        for (std::string_view k : kTopUnsupported)
            if (p.find(k))
                return fail(where + "#/" + pointer_key(k) + ": " + std::string(k) +
                            " on a strict tool's parameters is not supported");
        const Value* props = p.find("properties");
        if (props && !props->is_object()) return fail(where + "#/properties: properties must be an object");
        const Value* req = p.find("required");
        if (req && !req->is_array()) return fail(where + "#/required: required must be a list of names");
        for (size_t k = 0; req && k < req->size(); ++k) {
            const Value& r = (*req)[k];
            if (!r.is_string())
                return fail(where + "#/required/" + std::to_string(k) + ": required must be a list of names");
            if (!props || !props->find(r.as_string()))
                return fail(where + "#/required/" + std::to_string(k) + ": the required parameter \"" +
                            std::string(r.as_string()) + "\" has no schema in properties, which is not supported");
        }
        const auto required = [&](std::string_view key) {
            for (size_t k = 0; req && k < req->size(); ++k)
                if ((*req)[k].as_string() == key) return true;
            return false;
        };
        std::vector<Ex> blocks;
        std::vector<std::string_view> seen;
        for (const Member& m : props ? props->members() : std::span<const Member>{}) {
            const std::string path = "#/properties/" + pointer_key(m.key);
            if (m.key.empty() || m.key.find('>') != std::string_view::npos)
                return fail(where + path + ": a parameter name that is empty or holds '>' cannot be written in a call");
            for (std::string_view s : seen)
                if (strip(s) == strip(m.key))
                    return fail(where + path + ": parameter names that differ only in white space around them are "
                                               "not supported (the reply parser compares them stripped)");
            seen.push_back(m.key);
            const chat::schema::Kinds kinds = chat::schema::text_kinds(m.value);
            Ex value;
            std::string e;
            const bool ok = kinds.text ? sc.raw_text(m.value, p, path, kinds.null, value, e)
                                       : sc.value(m.value, p, path, "", value, e);
            const bool req_here = required(m.key);
            if (!ok) {
                if (!req_here && sc.allows_nothing()) continue;   // an optional parameter that allows nothing: left out
                return fail(e);
            }
            const Ex block = R.rule("p", gw::seq({gw::lit("<parameter=" + std::string(m.key) + ">\n"), value,
                                                  gw::lit("\n</parameter>\n")}),
                                    0);
            blocks.push_back(req_here ? block : gw::opt(block));
        }
        out = gw::seq(blocks);
        return true;
    }
};

}  // namespace

bool tool_call_rules(std::span<const ToolSpec> tools, std::string_view name, const ToolIds& ids, std::string& gbnf,
                     std::string& err) {
    const size_t start = gbnf.size();
    const auto failed = [&](std::string e) {
        gbnf.resize(start);
        err = std::move(e);
        return false;
    };
    // the reply parser takes the last tool of a name
    std::vector<const ToolSpec*> chosen;
    std::unordered_map<std::string_view, size_t> at;
    for (const ToolSpec& t : tools) {
        const bool writable = !t.name.empty() && t.name.find('>') == std::string_view::npos && valid_utf8(t.name);
        if (!writable) {
            if (t.strict)
                return failed("tool " + std::string(t.name) + ": a name that is empty or holds '>' cannot be written "
                              "in a call");
            continue;
        }
        const auto [it, added] = at.try_emplace(t.name, chosen.size());
        if (added) chosen.push_back(&t);
        else chosen[it->second] = &t;
    }
    if (chosen.empty()) return failed("no tool that a call can name");
    gw::Rules rules(name, gbnf);
    Writer w(rules);
    std::vector<Ex> alts;
    for (const ToolSpec* t : chosen) {
        Ex args;
        if (t->strict) {
            if (!w.strict_args(*t, args)) return failed(w.err);
        } else {
            args = w.free_args();
        }
        alts.push_back(rules.rule("f", gw::seq({gw::lit(std::string(t->name) + ">\n"), args}), 0));
    }
    rules.define(std::string(name), gw::seq({gw::lit("\n<function="), gw::alt(alts), gw::lit("</function>\n"),
                                             gw::tok(ids.close)}));
    if (!gw::check_rules(std::string_view(gbnf).substr(start), name, err)) {
        gbnf.resize(start);
        return false;
    }
    return true;
}

bool tool_choice_gbnf(std::span<const ToolSpec> tools, int min_calls, int max_calls, const ToolIds& ids,
                      std::string& gbnf, std::string& err) {
    if (min_calls < 0 || (max_calls >= 0 && max_calls < min_calls)) {
        err = "tool calls: min_calls must be >= 0 and max_calls >= min_calls (or < 0)";
        return false;
    }
    const size_t start = gbnf.size();
    const Ex lead = gw::rep(gw::cls(CharSet::of(" \t\n")), 0, 4);
    if (max_calls == 0) {
        gw::Rules rules("root", gbnf);
        rules.define("root", gw::seq({lead, gw::tok(ids.end)}));
        return true;
    }
    if (!tool_call_rules(tools, "call", ids, gbnf, err)) return false;
    const Ex call = gw::seq({gw::tok(ids.open), gw::ref("call")});
    const Ex gap = gw::rep(gw::lit("\n"), 0, 2);
    const Ex more = gw::rep(gw::seq({gap, call}), std::max(0, min_calls - 1), max_calls < 0 ? -1 : max_calls - 1);
    const Ex calls = gw::seq({call, more});
    gw::Rules rules("root", gbnf);
    rules.define("root", gw::seq({lead, min_calls > 0 ? calls : gw::opt(calls), gap, gw::tok(ids.end)}));
    if (!gw::check_rules(std::string_view(gbnf).substr(start), "root", err)) {
        gbnf.resize(start);
        return false;
    }
    return true;
}

}  // namespace fp4::grammar
