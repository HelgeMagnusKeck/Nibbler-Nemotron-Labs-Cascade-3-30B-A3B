// tool_set.h - the tools of the tool-grammar tests in a chat request's form (toolgrammar_tests, grammar_cross_tests):
// strict and free tools, enums, bounds, formats, nested objects and $ref, a tool without arguments, a non-ASCII name,
// and string parameters with patterns and lengths that hold '<' (the guard against </parameter> and </function>).
#pragma once

namespace fp4::grammar::test {

inline constexpr const char* kTools = R"([
 {"type": "function", "function": {"name": "get_weather", "strict": true, "parameters": {"type": "object",
   "properties": {"location": {"type": "string", "description": "City and country"},
                  "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
   "required": ["location", "unit"], "additionalProperties": false}}},
 {"type": "function", "function": {"name": "read_file", "strict": true, "parameters": {"type": "object",
   "properties": {"path": {"type": "string", "minLength": 1}, "offset": {"type": "integer", "minimum": 0},
                  "limit": {"type": "integer", "minimum": 1, "maximum": 2000}},
   "required": ["path"], "additionalProperties": false}}},
 {"type": "function", "function": {"name": "edit_file", "strict": true, "parameters": {"type": "object",
   "properties": {"path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"},
                  "replace_all": {"type": "boolean"}},
   "required": ["path", "old_string", "new_string"], "additionalProperties": false}}},
 {"type": "function", "function": {"name": "search", "strict": true, "parameters": {"type": "object",
   "properties": {"query": {"type": "string"}, "max_results": {"type": "integer", "minimum": 1, "maximum": 50},
                  "include": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
                  "mode": {"type": ["string", "null"]}},
   "required": ["query", "max_results", "include", "mode"], "additionalProperties": false}}},
 {"type": "function", "function": {"name": "create_event", "strict": true, "parameters": {"type": "object",
   "properties": {"title": {"type": "string", "maxLength": 80}, "when": {"type": "string", "format": "date-time"},
                  "attendees": {"type": "array", "items": {"type": "string", "format": "email"}},
                  "duration_minutes": {"type": "integer", "multipleOf": 15, "minimum": 15, "maximum": 480},
                  "location": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                  "priority": {"enum": ["low", "normal", "high"]}},
   "required": ["title", "when", "attendees", "duration_minutes", "location", "priority"],
   "additionalProperties": false}}},
 {"type": "function", "function": {"name": "set_config", "strict": true, "parameters": {"type": "object",
   "properties": {"settings": {"type": "object", "properties": {
                      "theme": {"type": "string", "enum": ["light", "dark"]},
                      "font_size": {"type": "integer", "minimum": 8, "maximum": 32},
                      "extras": {"type": "object", "additionalProperties": {"type": "string"}}},
                    "required": ["theme"], "additionalProperties": false},
                  "profile": {"$ref": "#/$defs/profile"},
                  "html": {"type": "object", "properties": {"body": {"type": "string"}}, "required": ["body"],
                           "additionalProperties": false}},
   "required": ["settings", "profile", "html"], "additionalProperties": false,
   "$defs": {"profile": {"type": "object", "properties": {"name": {"type": "string"},
                                                          "tags": {"type": "array", "items": {"type": "string"}}},
                         "required": ["name", "tags"], "additionalProperties": false}}}}},
 {"type": "function", "function": {"name": "no_args", "strict": true, "parameters": {"type": "object",
   "properties": {}, "additionalProperties": false}}},
 {"type": "function", "function": {"name": "run_shell", "parameters": {"type": "object",
   "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}}, "required": ["command"]}}},
 {"type": "function", "function": {"name": "größe_prüfen", "strict": false, "parameters": {"type": "object",
   "properties": {"wert": {"type": "number"}}}}},
 {"type": "function", "function": {"name": "write_markup", "strict": true, "parameters": {"type": "object",
   "properties": {"tag": {"type": "string", "pattern": "^<[a-z/]{1,12}>$"},
                  "snippet": {"type": "string", "maxLength": 60},
                  "notes": {"type": "string", "maxLength": 700},
                  "lines": {"type": "array", "items": {"type": "string", "pattern": "^[^\\n]*$", "maxLength": 40},
                            "maxItems": 3}},
   "required": ["tag", "snippet", "notes", "lines"], "additionalProperties": false}}}
])";

}  // namespace fp4::grammar::test
