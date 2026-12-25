// parser.h - reading what Cascade-3 writes, one token at a time: thinking, answer text and tool calls as events for a
// streaming reply. Control tokens are recognised by id (</think>, <tool_call>, </tool_call>, the end tokens); the
// same characters written as ordinary text stay text. Rules: src/chat/README.md, "Reading the reply".
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/chat/chat.h"

namespace fp4::chat {

enum class EventKind : uint8_t {
    reasoning,    // text: a piece of the thinking
    content,      // text: a piece of the answer
    tool_start,   // a call opens: text is the function's name
    tool_args,    // text: the next piece of the call's arguments as compact JSON ({"a":1,"b":"x"} when joined)
    tool_end,     // the call is over: text is its whole arguments as Python's json.dumps(ensure_ascii=False)
    end,          // the reply is over: `reason` says why
};

enum class EndReason : uint8_t { stop, length, cancelled };

// What a call to a name the reply's tools do not have becomes (src/server/README.md "Tool calls", GitHub issue #8).
enum class Unknown : uint8_t {
    call,        // a call like the others (Basalt's rule)
    name_like,   // a call when the name could be a function name (letters, digits, '_', '-', '.'; 1 to 128 bytes),
                 // else the text the model wrote
    text,        // the text the model wrote: "<tool_call>", the body and "</tool_call>", as for a call with no name
};

// The rule of Unknown::name_like: a name a client could have offered (OpenAI's function names, '.' for the Responses
// namespaces' "ns.name"); the model's thinking written after <function= is not one.
bool tool_name_like(std::string_view name) noexcept;

struct Event {
    EventKind kind = EventKind::content;
    EndReason reason = EndReason::stop;   // end
    bool complete = true;                 // tool_end: false when the reply ended inside the call
    uint32_t call = 0;                    // tool_*: the call's index in this reply
    std::string_view text;
    std::string_view name;                // tool_end: the function's name
    std::string_view raw;                 // tool_end: the call as written ("<tool_call>", the body, "</tool_call>" if it came)
};

class Parser {
public:
    // `tok` must outlive the parser. One parser per generation; reset() makes it ready for the next one.
    explicit Parser(const text::Tokenizer& tok);
    ~Parser();
    Parser(const Parser&) = delete;
    Parser& operator=(const Parser&) = delete;

    // A new reply. `thinking`: the prompt ends with an open <think> (Prompt::thinking()). `tools`: the request's
    // tools (Prompt::tools), whose parameter schemas decide which values stay text; they must outlive the reply.
    // `unknown`: what a call to a name outside `tools` becomes, decided when its name's ">" arrives. `think_calls`
    // false: a <tool_call> in the thinking is thinking text, never a call (the request's call comes after the thinking:
    // tool_choice required or named); with no tools and Unknown::text it is text anyway. A call opened in the thinking
    // that turns out to be none (its name refused, or no name before </tool_call> or </think>) is thinking text, and
    // the reply is back in the thinking.
    void reset(bool thinking, std::span<const ToolSpec> tools, Unknown unknown = Unknown::call, bool think_calls = true);

    // One generated token. `out` is cleared and receives the token's events; their text stays valid until the next
    // call. Returns true when the token ended the reply (<|im_end|> 11, </s> 2): the end event is in `out`.
    bool push(TokenId id, std::vector<Event>& out);

    // The reply ends without an end token (the token cap, a cancel): flushes what is held, closes an open call
    // (tool_end with complete false unless only </tool_call> was missing) and sends the end event. No-op once ended.
    void finish(EndReason reason, std::vector<Event>& out);

    bool ended() const noexcept;
    // The next text would be reasoning; also while a call opened in the thinking has no decided name yet (its text is
    // thinking if it turns out to be no call).
    bool in_thinking() const noexcept;
    uint32_t calls_complete() const noexcept;
    bool call_cut() const noexcept;          // a call was left incomplete
    // OpenAI's finish_reason for the reply so far: "tool_calls" when it ended on an end token after at least one
    // call and every call is complete, "length" when it ended by the token cap, else "stop".
    std::string_view finish_reason() const noexcept;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace fp4::chat
