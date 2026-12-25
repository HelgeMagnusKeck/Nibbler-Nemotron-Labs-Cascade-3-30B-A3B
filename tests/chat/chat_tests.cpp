// chat_tests: the chat encoder against the reference's prompts (chat_template.jinja rendered by jinja2, tokenized by
// the Hugging Face tokenizers library), the reply parser (round trips, hand-made and hostile replies), speed and the
// name constraint of a forced tool call (call_names_tests.cpp). Prints what it checked; exit 0 if everything passed.
//   chat_tests [model dir] [cases] [parser] [speed] [names]      (no section named: all of them)
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "src/model/devdirs.h"
#include "tests/chat/check.h"

#ifndef FP4_REPO_DIR
#error FP4_REPO_DIR must be set by CMake
#endif

namespace fp4::chat::test {

void feed(Parser& parser, const std::vector<TokenId>& ids, Reply& out, bool cap) {
    std::vector<Event> events;
    const auto take = [&] {
        for (const Event& e : events) {
            switch (e.kind) {
                case EventKind::reasoning: out.reasoning += e.text; break;
                case EventKind::content: out.content += e.text; break;
                case EventKind::tool_start: out.calls.push_back({std::string(e.text), {}, {}, true, {}}); break;
                case EventKind::tool_args:
                    if (!out.calls.empty()) out.calls.back().streamed += e.text;
                    break;
                case EventKind::tool_end:
                    if (!out.calls.empty()) {
                        out.calls.back().args = e.text;
                        out.calls.back().complete = e.complete;
                        out.calls.back().raw = e.raw;
                    }
                    break;
                case EventKind::end: break;
            }
            if (e.kind != EventKind::end && e.kind != EventKind::tool_end) out.pieces.emplace_back(e.kind, std::string(e.text));
        }
    };
    for (TokenId id : ids) {
        if (parser.push(id, events)) {
            take();
            break;
        }
        take();
    }
    if (!parser.ended()) {
        parser.finish(cap ? EndReason::length : EndReason::stop, events);
        take();
    }
    out.finish = parser.finish_reason();
}

}  // namespace fp4::chat::test

int main(int argc, char** argv) {
    using namespace fp4;
    using namespace fp4::chat::test;
    const char* env = std::getenv("NIBBLER_MODEL_DIR");   // the checkpoint folder on this machine unless named
    std::string model = env != nullptr && *env != '\0' ? env : fp4::model::kDevModelDir;
    bool sections[4] = {};
    bool any = false;
    const char* names[4] = {"cases", "parser", "speed", "names"};
    for (int a = 1; a < argc; ++a) {
        bool known = false;
        for (int s = 0; s < 4; ++s)
            if (std::strcmp(argv[a], names[s]) == 0) sections[s] = known = any = true;
        if (!known) model = argv[a];
    }
    if (!any)
        for (bool& s : sections) s = true;
    const std::string repo = FP4_REPO_DIR;
    const double t0 = now_s();
    text::Tokenizer tok;
    std::string error;
    if (!tok.load(model, &error)) {
        std::printf("FAIL load %s: %s\n", model.c_str(), error.c_str());
        return 1;
    }
    if (sections[0]) test_cases(tok, repo);
    if (sections[1]) test_parser(tok);
    if (sections[2]) test_speed(tok, repo);
    if (sections[3]) test_call_names(tok);
    std::printf("%lld checks, %lld failed, %.1f s\n", g_tally.checks, g_tally.fails, now_s() - t0);
    std::printf("%s\n", g_tally.fails == 0 ? "PASS" : "FAIL");
    return g_tally.fails == 0 ? 0 : 1;
}
