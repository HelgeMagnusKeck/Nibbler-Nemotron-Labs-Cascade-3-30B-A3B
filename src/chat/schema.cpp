// schema.cpp - parameter schemas of a tool, read as Basalt 0.7.1 reads them to decide whether a value the model
// wrote is text or JSON. Hostile schemas: depth and the number of merged variants are bounded.
#include "src/chat/schema.h"

#include <cmath>

namespace fp4::chat::schema {

using json::Value;

namespace {

constexpr int kMaxDepth = 300;          // deeper than any parsed tree (256)
constexpr size_t kMaxVariants = 256;    // union variants merged; more are ignored
constexpr size_t kMaxEnum = 64;         // longer enums are not merged item by item (see merge)

bool is_text_type(const Value& v) { return v.is_string() && v.as_string() == "string"; }
bool is_null_type(const Value& v) { return v.is_string() && v.as_string() == "null"; }

bool equal_at(const Value& a, const Value& b, int depth) noexcept {
    if (depth > kMaxDepth) return false;
    const bool an = a.is_bool() || a.is_number(), bn = b.is_bool() || b.is_number();
    if (an && bn) {   // bool is an int in Python; int and float compare by value
        if (a.is_real() || b.is_real()) {
            const auto as = [](const Value& v) { return v.is_bool() ? (v.as_bool() ? 1.0 : 0.0) : v.as_double(); };
            return as(a) == as(b);
        }
        if (!a.integer_text().empty() || !b.integer_text().empty()) return a.integer_text() == b.integer_text();
        const auto as = [](const Value& v) { return v.is_bool() ? int64_t{v.as_bool()} : v.as_int64(); };
        return as(a) == as(b);
    }
    if (a.type() != b.type()) return false;
    switch (a.type()) {
        case json::Type::null: return true;
        case json::Type::string: return a.as_string() == b.as_string();
        case json::Type::array: {
            if (a.size() != b.size()) return false;
            for (size_t i = 0; i < a.size(); ++i)
                if (!equal_at(a[i], b[i], depth + 1)) return false;
            return true;
        }
        case json::Type::object: {
            if (a.size() != b.size()) return false;
            for (const json::Member& m : a.members()) {
                const Value* other = b.find(m.key);
                if (other == nullptr || !equal_at(m.value, *other, depth + 1)) return false;
            }
            return true;
        }
        default: return false;
    }
}

bool truthy(const Value& v) {
    switch (v.type()) {
        case json::Type::null: return false;
        case json::Type::boolean: return v.as_bool();
        case json::Type::number: return v.as_double() != 0.0 || !v.integer_text().empty();
        case json::Type::string: return !v.as_string().empty();
        default: return v.size() != 0;
    }
}

bool all_strings(const Value& list) {
    for (const Value& e : list.items())
        if (!e.is_string()) return false;
    return true;
}

// Follows local "$ref": "#/a/b" links within `root`; nullptr where one does not resolve (Python's None).
const Value* deref(const Value& root, const Value* schema) {
    for (int hop = 0; hop < 32; ++hop) {
        if (schema == nullptr || !schema->is_object()) return schema;
        const Value* ref = schema->find("$ref");
        if (ref == nullptr || !ref->is_string()) return schema;
        std::string_view path = ref->as_string();
        if (!path.starts_with("#/")) return nullptr;
        path.remove_prefix(2);
        const Value* cur = &root;
        for (;;) {
            const size_t slash = path.find('/');
            const std::string_view part = path.substr(0, slash);
            if (cur->is_object()) {
                cur = cur->find(part);
            } else if (cur->is_array() && !part.empty() && part.size() <= 9 &&
                       part.find_first_not_of("0123456789") == std::string_view::npos) {
                size_t i = 0;
                for (char c : part) i = i * 10 + static_cast<size_t>(c - '0');
                cur = i < cur->size() ? &(*cur)[i] : nullptr;
            } else {
                cur = nullptr;
            }
            if (cur == nullptr || cur->is_null()) return nullptr;
            if (slash == std::string_view::npos) break;
            path.remove_prefix(slash + 1);
        }
        schema = cur;
    }
    return schema;
}

void union_variants(const Value& root, const Value* schema, std::vector<const Value*>& out, int depth) {
    schema = deref(root, schema);
    if (schema == nullptr || !schema->is_object() || depth > 8 || out.size() >= kMaxVariants) return;
    bool unions = false;
    for (std::string_view k : {"oneOf", "anyOf"}) {
        const Value& alts = (*schema)[k];
        if (!alts.is_array()) continue;
        unions = true;
        for (const Value& alt : alts.items()) union_variants(root, &alt, out, depth + 1);
    }
    if (!unions && (*schema)["properties"].is_object()) out.push_back(schema);
}

}  // namespace

bool equal(const Value& a, const Value& b) noexcept { return equal_at(a, b, 0); }

Kinds text_kinds(const Value& schema) noexcept {
    if (!schema.is_object()) return {};
    const Value& enumeration = schema["enum"];
    if (enumeration.is_array() && enumeration.size() != 0) return {all_strings(enumeration), false};
    const Value& type = schema["type"];
    if (type.is_string()) return {type.as_string() == "string", type.as_string() == "null"};
    if (type.is_array()) {
        Kinds k;
        for (const Value& t : type.items()) {
            k.text = k.text || is_text_type(t);
            k.null = k.null || is_null_type(t);
        }
        return k;
    }
    if (!type.is_null()) return {};   // a type that is neither a string nor a list (JSON null is Python's None)
    for (std::string_view k : {"enum", "const", "properties", "items"})
        if (schema.find(k) != nullptr) return {};
    const Value* only = nullptr;
    int unions = 0;
    for (std::string_view k : {"anyOf", "oneOf", "allOf"}) {
        const Value& u = schema[k];
        if (u.is_array()) {
            ++unions;
            if (only == nullptr) only = &u;
        }
    }
    if (unions != 1 || only->size() == 0 || (schema["allOf"].is_array() && only->size() != 1)) return {};
    Kinds k;
    for (const Value& branch : only->items()) {
        const Value& bt = branch["type"];
        // the branch's types: a list, or one value (a missing type is None, which is neither string nor null)
        std::span<const Value> types = bt.items();
        if (!bt.is_array()) types = {&bt, 1};
        if (types.empty()) return {};
        for (const Value& t : types)
            if (!is_text_type(t) && !is_null_type(t)) return {};
        for (std::string_view key : {"enum", "const", "anyOf", "oneOf", "allOf", "properties", "items", "$ref"})
            if (branch.find(key) != nullptr) return {};
        for (const Value& t : types) {
            k.text = k.text || is_text_type(t);
            k.null = k.null || is_null_type(t);
        }
    }
    return k;
}

Value Properties::object(std::vector<json::Member> members) {
    objects_.push_back(std::move(members));
    return Value::object(objects_.back());
}

Value Properties::array(std::vector<Value> items) {
    arrays_.push_back(std::move(items));
    return Value::array(arrays_.back());
}

// Basalt's merge of one variant's property into what earlier variants declared.
void Properties::merge(std::string_view name, const Value& value) {
    const auto [it, added] = index_.try_emplace(name, props_.size());
    if (added) {
        props_.emplace_back(name, value);
        return;
    }
    Value* cur = &props_[it->second].second;
    if (equal(*cur, value)) return;
    const auto string_enum = [](const Value& s) { return s.is_object() && s["enum"].is_array() && all_strings(s["enum"]); };
    if (string_enum(*cur) && string_enum(value)) {
        // Basalt merges the two lists. Only one thing about the result is ever read (text_kinds: a non-empty enum of
        // strings, so the value is text), and later merges compare it only to decide between results that read
        // the same. Long lists therefore skip the quadratic merge: the result is non-empty if either list is.
        if ((*cur)["enum"].size() + value["enum"].size() > kMaxEnum) {
            if ((*cur)["enum"].size() != 0 || value["enum"].size() == 0) return;
            std::vector<json::Member> members(cur->members().begin(), cur->members().end());
            for (json::Member& m : members)
                if (m.key == "enum") m.value = value["enum"];
            *cur = object(std::move(members));
            return;
        }
        std::vector<Value> merged(cur->find("enum")->items().begin(), cur->find("enum")->items().end());
        for (const Value& e : value["enum"].items()) {
            bool seen = false;
            for (const Value& c : (*cur)["enum"].items()) seen = seen || equal(c, e);
            if (!seen) merged.push_back(e);
        }
        std::vector<json::Member> members(cur->members().begin(), cur->members().end());
        const Value list = array(std::move(merged));
        for (json::Member& m : members)
            if (m.key == "enum") m.value = list;
        *cur = object(std::move(members));
        return;
    }
    if (cur->is_object() && cur->size() == 1 && cur->members()[0].key == "anyOf" && (*cur)["anyOf"].is_array()) {
        const Value& list = (*cur)["anyOf"];
        bool seen = false;
        for (const Value& c : list.items()) seen = seen || equal(c, value);
        if (seen || list.size() >= kMaxVariants) return;
        std::vector<Value> items(list.items().begin(), list.items().end());
        items.push_back(value);
        *cur = object({{"anyOf", array(std::move(items))}});
        return;
    }
    *cur = object({{"anyOf", array({*cur, value})}});
}

void Properties::build(const Value& function) {
    props_.clear();
    index_.clear();
    objects_.clear();
    arrays_.clear();
    const Value& params = function["parameters"];
    if (!params.is_object()) return;
    const Value* props = params.find("properties");
    if (props != nullptr && truthy(*props)) {   // a non-empty "properties"; one that is not an object declares nothing
        if (props->is_object())   // keys are unique: the JSON reader keeps a repeated key once, as Python does
            for (const json::Member& m : props->members()) {
                index_.emplace(m.key, props_.size());
                props_.emplace_back(m.key, m.value);
            }
        return;
    }
    std::vector<const Value*> variants;
    for (std::string_view k : {"oneOf", "anyOf"})
        for (const Value& alt : params[k].items()) union_variants(params, &alt, variants, 0);
    static const Value kEmpty = Value::object({});
    for (const Value* v : variants)
        for (const json::Member& m : (*v)["properties"].members()) {
            const Value* s = deref(params, &m.value);
            merge(m.key, s == nullptr || s->is_null() ? kEmpty : *s);
        }
}

const Value* Properties::find(std::string_view name) const noexcept {
    const auto it = index_.find(name);
    return it == index_.end() ? nullptr : &props_[it->second].second;
}

}  // namespace fp4::chat::schema
