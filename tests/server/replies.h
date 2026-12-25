// replies.h - helpers dialect_tests.cpp defines and structured_tests.cpp shares: a section's clock and line, one
// reply of any family (chat, Messages, Responses; plain or streamed) reduced to what can be compared, typed events.
#pragma once

#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

#include "tests/server/check.h"

namespace fp4::server::test {

struct SectionClock {
    const char* name;
    double t0 = now_ms();
    long long f0 = g_tally.fails, c0 = g_tally.checks;
    explicit SectionClock(const char* n) : name(n) {}
    void report(const std::string& what) const {
        std::printf("%s: %s: %lld checks, %lld failed (%.1f s)\n", name, what.c_str(), g_tally.checks - c0,
                    g_tally.fails - f0, (now_ms() - t0) / 1000);
        std::fflush(stdout);
    }
};

std::string q(std::string_view s);              // a JSON string literal
std::string compact(const json::Value& v);      // JSON without spaces
std::string compact(std::string_view text);     // the same for JSON text ("<not JSON> ..." when it is not)

// ---- typed server-sent events (event: NAME / data: JSON) --------------------------------------------------------

struct Event {
    std::string name, data;
};
struct Typed {
    std::vector<Event> events;
    int comments = 0;
    bool well_formed = true;
};
Typed parse_typed(std::string_view body);

// ---- one reply in any family, reduced to what can be compared -----------------------------------------------------

struct Reply {
    bool ok = true;
    std::string why;   // the first thing that was wrong with the form
    std::string id, content, reasoning, stop;
    struct Call {
        std::string name, args;   // args: compact JSON
    };
    std::vector<Call> calls;
    int64_t input = -1, cached = -1, output = -1, reasoning_tokens = -1;
    void bad(const std::string& w) {
        if (ok) why = w;
        ok = false;
    }
};

Reply from_chat(const json::Value& b);
Reply from_chat_stream(std::string_view body);
Reply from_anthropic(const json::Value& b);
Reply from_anthropic_stream(std::string_view body);
Reply from_responses(const json::Value& b);
Reply from_responses_stream(std::string_view body);

// {"messages": [{"role": "user", "content": user}], extra}
std::string chat_body(std::string_view user, std::string_view extra = {});

}  // namespace fp4::server::test
