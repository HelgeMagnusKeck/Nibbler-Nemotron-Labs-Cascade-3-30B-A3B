// schema_compiler.h - internal to src/grammar: the JSON schema compiler behind json_schema.h, with the two forms
// the tool grammar needs beyond it: values whose strings cannot end a tool call's parameter early, and the raw text
// of a string parameter (src/chat schema.h text_kinds: text the reply parser keeps as it is).
#pragma once

#include <memory>
#include <string>
#include <string_view>

#include "src/grammar/gbnf_writer.h"
#include "src/grammar/json_schema.h"
#include "src/json/json.h"

namespace fp4::grammar::detail {

// Text a value inside a tool call must not contain: the reply parser (src/chat/parser.cpp) would take the first as
// the end of the value; the second can make it skip a later </parameter> (quoted calls). Both begin with '<', which
// occurs nowhere else in them.
inline constexpr std::string_view kCallTags[] = {"</parameter>", "</function>"};

// White space between JSON tokens: nothing, one space, or one line break and up to this many spaces or tabs
// (README.md "White space").
inline constexpr int kIndentMax = 40;

class SchemaCompiler {
public:
    // `in_call`: values are written inside a tool call (no kCallTags in any string). Rules go to `rules`.
    SchemaCompiler(gw::Rules& rules, const SchemaOptions& options, bool in_call);
    ~SchemaCompiler();
    SchemaCompiler(const SchemaCompiler&) = delete;
    SchemaCompiler& operator=(const SchemaCompiler&) = delete;

    // Error messages begin with this (e.g. "tool get_weather: ").
    void set_context(std::string_view where);

    // One JSON value that `schema` allows, without white space around it. "$ref" resolves against `root`; `path` is
    // where `schema` sits in it, for error messages ("#" for the root). When `self` is not empty, `schema` is `root`
    // and `self` is the rule the caller defines with the result (so "#" refers to it). False with `err` set when
    // the schema is invalid or (strict) unsupported.
    bool value(const json::Value& schema, const json::Value& root, std::string_view path, std::string_view self,
               gw::Ex& out, std::string& err);

    // A tool's string parameter written as raw text: the strings `schema` allows, with no quotes and no escapes,
    // plus the text null when `null_ok` (the reply parser reads it as null).
    bool raw_text(const json::Value& schema, const json::Value& root, std::string_view path, bool null_ok, gw::Ex& out,
                  std::string& err);

    // Whether the last value() / raw_text() failed only because the schema allows nothing (an optional tool
    // parameter can then be left out).
    bool allows_nothing() const;

    // The tag cut of the last constrained string written inside a call (schema_guard.h; 12 keeps out exactly the
    // tags, 1 every '<'), 0 before any.
    int guard_cut() const;

    gw::Ex any_value();
    gw::Ex any_object();
    gw::Ex raw_any();   // any raw parameter text (no kCallTags)
    gw::Ex ws();

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

// The JSON text of a string with the escapes json.dumps writes (non-ASCII as it is); `in_call` escapes '<' as
// \u003c when the text holds a kCallTags tag.
std::string json_string_text(std::string_view s, bool in_call);

// Whether a raw text could end a tool call's value early (holds one of kCallTags).
bool holds_call_tag(std::string_view s);

}  // namespace fp4::grammar::detail
