// json_schema.h - a JSON schema (response_format json_schema, a strict tool's parameters) written as GBNF rules for
// the JSON texts it allows (src/grammar/README.md): the keywords of OpenAI's strict mode and more, properties in the
// schema's order, bounded white space. Text out; gbnf.h compiles it.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "src/json/json.h"

namespace fp4::grammar {

struct SchemaOptions {
    // An unsupported keyword or form: an error naming its path (strict), or left out, the grammar looser (not strict).
    bool strict = true;
};

// Appends to `gbnf` the rules for one JSON value that `schema` allows. The value's rule is `name`; every helper rule
// it adds begins with `name` + "-", so rule sets for several names can sit in one grammar. False and `err` set (with
// the schema path, e.g. "#/properties/when/format") when the schema is invalid or, with strict, unsupported.
bool schema_rules(const json::Value& schema, std::string_view name, const SchemaOptions& options, std::string& gbnf,
                  std::string& err);

// Appends the rules for any JSON value (object_only: any JSON object, response_format json_object) under `name`.
void any_json_rules(std::string_view name, bool object_only, std::string& gbnf);

// A whole grammar for an answer: optional leading white space, one JSON value (`schema` null: any JSON object), then
// the end token `end_id` (<|im_end|>, 248046). For response_format. Appends to `gbnf` (the rules "root", "json" and
// "json-*"), as the functions above do; on failure `gbnf` is left as it was.
bool response_format_gbnf(const json::Value* schema, const SchemaOptions& options, int32_t end_id, std::string& gbnf,
                          std::string& err);

}  // namespace fp4::grammar
