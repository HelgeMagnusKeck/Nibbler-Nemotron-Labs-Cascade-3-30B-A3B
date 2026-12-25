// fake_engine.h - an Engine without a GPU, for the server's tests and `nibbler --fake`: a launch thread that runs
// "rounds" at a set speed, reads prompts at a set rate, keeps a small conversation cache (longest common prefix),
// honours cancel flags at round boundaries, publishes status snapshots, and writes deterministic replies: a
// scripted reply for a known prompt (the Basalt goldens), else thinking, a tool call or counting text.
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "src/server/engine_api.h"
#include "src/text/tokenizer.h"

namespace fp4::server {

struct FakeOptions {
    int32_t slots = 8;
    int32_t n_ctx = 524288;
    double decode_tok_s = 150.0;     // tokens written per second per request
    double prompt_tok_s = 6500.0;    // prompt tokens read per second
    int32_t tokens_per_round = 4;    // ids delivered per round (accepted drafts + 1); a round lasts this / decode_tok_s
    int32_t reply_tokens = 200;      // length of the default answer text before its end token
    int32_t cache_conversations = 16;
    // Honour RequestSpec::think (engine_api.h ThinkControl). Off by default, as in the real engine today: the server
    // then ends the thinking with passes of its own. The tests run both ways.
    bool think_control = false;
    // Tests that tell two mechanisms apart: the fake ignores RequestSpec::one_call (writes on past the answer's first
    // </tool_call>) or RequestSpec::grammar (writes its plan unmasked; Seen still records what was given).
    bool ignore_one_call = false;
    bool ignore_grammar = false;
};

// Directives a prompt may carry in its text (any message), read by the default reply:
//   fake:tokens=N   the answer has N tokens before its end token
//   fake:nocall     no tool call even if tools are offered
//   fake:calls=N    N calls in the reply (also after a forced opening): the first as usual, then one each to the
//                   offered tools in turn (the 2nd, the 3rd, ..., counted round), "\n" between them
//   fake:fail=N     the engine fails after N tokens (FinishReason::error)
//   fake:think=N    N tokens of thinking (when the prompt thinks)
//   fake:thinkend   the thinking ends with an end token instead of </think> (S14 2.8)
//   fake:loop       the thinking repeats one token without end
//   fake:callname=NAME   the calls it writes (its default call, and the rest of a forced opening without a name) are
//                   to NAME, offered or not, with no arguments: the model's wish a forced call's name constraint
//                   overrides (RequestSpec::call_names); a "+" in NAME is a space (a name that is no function name)
//   fake:say=TEXT   the answer is TEXT (to the end of its message), then the end token (structured output's tests)
//   fake:thinkcall=NAME  the thinking (when the prompt thinks) holds a complete call to NAME on lines of its own
//                   before its </think>: a call the model only thought about
// A prompt whose last assistant turn holds an unclosed <tool_call> (a forced opening) gets the rest of that call; one
// that continues an assistant turn after </think> gets the answer (a call, or the counting text); one whose turn
// already holds the start of the calls it would write (a later pass after the one-call stop) gets their rest.
// RequestSpec::call_names is honoured as the real engine does: while the name is written, a planned id outside the
// constraint is never delivered; the fake then writes the first offered name that goes on from the name's text so far.
// RequestSpec::grammar too (structured output): from its start (now; after_think: after the </think> and ThinkControl's
// `after`; on_trigger: after each trigger, until the State is done()) every row walks the State: the planned id when it
// is allowed, else the end token when that is, else the first allowed id. RequestSpec::one_call too: outside the
// thinking (all of it without ThinkControl, which it then gets only for a prompt that does not think) the request ends
// with the first </tool_call> written, which stays in the cached conversation.
class FakeEngine final : public Engine {
public:
    FakeEngine(const text::Tokenizer& tok, const FakeOptions& options);
    ~FakeEngine() override;
    FakeEngine(const FakeEngine&) = delete;
    FakeEngine& operator=(const FakeEngine&) = delete;

    // A fixed reply: a request whose prompt ids equal `prompt` gets `reply` (cut by its max_tokens), with `info`
    // (one per reply id; empty: made up) when it asks for logprobs. Before the requests that need it.
    void script(std::vector<int32_t> prompt, std::vector<int32_t> reply, std::vector<TokenInfo> info = {});

    // Speeds may change at any time (tests slow the fake down for cancellation, speed it up for bulk runs).
    void set_speed(double decode_tok_s, double prompt_tok_s);

    Result<SlotId> submit(const RequestSpec& spec, Sink* sink) override;
    void cancel(SlotId id) override;
    StatusSnapshot status() const override;
    bool think_control() const override;
    // The model view: synthetic routes (a few hot experts per layer that drift), recorded every round whether or not
    // someone reads them, with the real engine's row-to-token rule (engine_api.h RouteRecord).
    size_t routes(uint64_t since, std::span<RouteRecord> out, RouteRead* read) const override;

    struct Counters {
        uint64_t submitted = 0, finished = 0, cancelled = 0, rounds = 0;
        double last_cancel_ms = 0;   // from cancel() to done(cancelled) of the latest cancelled request
    };
    Counters counters() const;

    // What the latest 64 submits handed over, for the vision tests: the prompt's pads and RequestSpec::media, each
    // span's rows hashed (the fake tower's rows are host memory). submit() refuses media that break engine_api.h's
    // rules (ascending, inside the prompt, all pads covered, 4 tokens after the last), as the real engine does.
    struct SeenSpan {
        int32_t cell = 0, gh = 0, gw = 0;
        uint64_t key = 0;
        const uint16_t* rows = nullptr;
        uint64_t rows_hash = 0;
    };
    struct Seen {
        size_t prompt_tokens = 0, image_pads = 0, video_pads = 0;
        std::vector<SeenSpan> media;
        long owners = 0;   // use_count of the first span's owner while the engine held it
        std::string cache_salt;   // RequestSpec::cache_salt
        bool cache_prompt = true; // RequestSpec::cache_prompt
        bool watched = true;      // RequestSpec::watched
        std::vector<int32_t> prediction;   // RequestSpec::prediction
        std::vector<int32_t> views;        // RequestSpec::views (the diff and JSON views, levers 85, 86)
        size_t call_names = 0;             // RequestSpec::call_names: the names it holds (0: none)
        bool call_names_now = false;
        int64_t names_overridden = 0;      // planned ids the constraint refused (filled in when the request ends)
        bool grammar = false;              // RequestSpec::grammar: a program was given
        int grammar_start = -1;            // its Start (0 now, 1 after_think, 2 on_trigger)
        int32_t grammar_trigger = -1;
        int64_t grammar_refused = 0;       // planned ids the grammar did not allow (filled in when the request ends)
        bool grammar_done = false;         // the State reached done() (filled in when the request ends)
        bool one_call = false;             // RequestSpec::one_call
        int64_t written = 0;               // ids the request wrote, delivered or not (filled in when it ends)
    };
    std::vector<Seen> seen() const;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace fp4::server
