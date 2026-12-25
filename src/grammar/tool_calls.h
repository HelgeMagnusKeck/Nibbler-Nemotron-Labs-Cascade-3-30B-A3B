// tool_calls.h - the tool calls of a request written as GBNF rules in Qwen4's own call format (src/chat/README.md
// "Reading the reply": <tool_call>, <function=NAME>, <parameter=KEY> blocks, </tool_call>), with each strict tool's
// arguments held to its parameter schema (json_schema.h): tool_choice "required" / named and strict tools.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>

#include "src/grammar/json_schema.h"
#include "src/json/json.h"

namespace fp4::grammar {

struct ToolSpec {
    std::string_view name;
    const json::Value* parameters = nullptr;   // the function's parameter schema; null: none given
    bool strict = false;                       // arguments held to `parameters`; else any argument text the reply
                                               // parser reads (src/chat/parser.h)
};

struct ToolIds {
    int32_t open = 248058;    // <tool_call>
    int32_t close = 248059;   // </tool_call>
    int32_t end = 248046;     // <|im_end|>
};

// Appends rules for ONE call's body: what follows <tool_call> up to and including </tool_call>, for any of `tools`.
// The rule is `name`, helpers begin with `name` + "-". For a strict tool's call the model starts itself (the engine
// starts the grammar right after <tool_call>, GrammarSpec::Start::on_trigger).
bool tool_call_rules(std::span<const ToolSpec> tools, std::string_view name, const ToolIds& ids, std::string& gbnf,
                     std::string& err);

// A whole grammar for an answer that is tool calls only: optional white space, between min_calls and max_calls calls
// (max_calls < 0: no limit) of `tools`, each from <tool_call> to </tool_call>, then <|im_end|>. tool_choice "required"
// (all offered tools) or named (that one tool), with parallel_tool_calls false giving max_calls 1.
bool tool_choice_gbnf(std::span<const ToolSpec> tools, int min_calls, int max_calls, const ToolIds& ids,
                      std::string& gbnf, std::string& err);

}  // namespace fp4::grammar
