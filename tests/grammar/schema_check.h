// schema_check.h - test-only: a JSON reader that keeps every number's text and a JSON schema validator over it, so
// documents made from the schema grammars can be checked exactly (numbers as decimals, lengths in code points,
// patterns through std::wregex, formats by hand-written checks). Shares no code with src/grammar.
#pragma once

#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/json/json.h"

namespace fp4::grammar::check {

struct Node {
    enum Kind : uint8_t { null, boolean, number, string, array, object } kind = null;
    bool b = false;
    std::string text;   // a number's text or a string's value (UTF-8)
    std::vector<Node> items;
    std::vector<std::pair<std::string, Node>> members;   // in the order of the text; a repeated key keeps the last
};

// RFC 8259 JSON (lone surrogate escapes refused). False when the text is not one JSON value.
bool read_json(std::string_view text, Node& out);

// The document holds to the schema (2020-12 and the older forms the compiler takes: items as a list,
// additionalItems, boolean exclusiveMinimum / exclusiveMaximum, nullable). `why` says where it does not.
bool validate(const json::Value& schema, const json::Value& root, const Node& v, std::string& why);

// The same JSON value (numbers by value, objects without order).
bool same(const Node& a, const Node& b);

// The format checks on their own (true for a format not known here).
bool format_ok(std::string_view format, std::string_view s);

// ECMAScript's RegExp(pattern).test(s) by std::wregex, the pattern rewritten for it (\d \w \s . as ECMAScript
// means them, named groups unnamed). False with `known` false when std::wregex cannot take it.
bool pattern_search(std::string_view pattern, std::string_view s, bool& known);

}  // namespace fp4::grammar::check
