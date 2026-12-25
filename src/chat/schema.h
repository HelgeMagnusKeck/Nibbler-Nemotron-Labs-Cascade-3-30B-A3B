// schema.h - what a tool's JSON schema says about one parameter, as far as reading a call needs it: whether the
// model's text for the value stays text (a string parameter) or is read as JSON. The rules are Basalt 0.7.1's
// (frontend._text_kinds and _tool_properties), so a value means the same here as there.
#pragma once

#include <deque>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/json/json.h"

namespace fp4::chat::schema {

struct Kinds {
    bool text = false;   // the value may be a string: the model's text is taken as it is
    bool null = false;   // null is one of its types: the text "null" is JSON null
};

// A parameter schema: an all-string enum, type "string", a type list naming "string", or a single anyOf / oneOf /
// one-branch allOf of plain string and null types is text.
Kinds text_kinds(const json::Value& schema) noexcept;

// Python's == on two JSON values (objects compare without order, 1 == 1.0 == true).
bool equal(const json::Value& a, const json::Value& b) noexcept;

// The parameter schemas of one function object, by name: its parameters' "properties", or, for parameters given
// only as a oneOf / anyOf of object variants (local $ref links followed), the properties of every variant merged.
class Properties {
public:
    void build(const json::Value& function);
    // The schema of a parameter, or nullptr when the tool does not declare it.
    const json::Value* find(std::string_view name) const noexcept;

private:
    json::Value object(std::vector<json::Member> members);
    json::Value array(std::vector<json::Value> items);
    void merge(std::string_view name, const json::Value& value);

    std::vector<std::pair<std::string_view, json::Value>> props_;
    std::unordered_map<std::string_view, size_t> index_;   // name -> place in props_: a tool may declare many
    std::deque<std::vector<json::Member>> objects_;   // schemas made while merging; stable addresses
    std::deque<std::vector<json::Value>> arrays_;
};

}  // namespace fp4::chat::schema
