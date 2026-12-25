// text_tests: the tokenizer against the Hugging Face tokenizers library's ids (golden.bin, written by make_golden.py),
// properties (round trips, the UTF-8 stream, random bytes, the added tokens) and speed. Prints what it checked; exit
// 0 if everything passed.   text_tests [model dir] [reference] [properties] [speed]      (no section named: all)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

#include "src/model/devdirs.h"
#include "tests/text/check.h"

#ifndef FP4_REPO_DIR
#error FP4_REPO_DIR must be set by CMake
#endif

namespace {
// The checkpoint folder on this machine (AGENTS.md); NIBBLER_MODEL_DIR or the first argument names another.
constexpr const char* kDefaultModelDir = fp4::model::kDevModelDir;
}  // namespace

int main(int argc, char** argv) {
    using namespace fp4::text;
    using namespace fp4::text::test;
    const char* env = std::getenv("NIBBLER_MODEL_DIR");
    std::string model = env != nullptr && *env != '\0' ? env : kDefaultModelDir;
    bool sections[3] = {};
    bool any = false;
    const char* names[3] = {"reference", "properties", "speed"};
    for (int a = 1; a < argc; ++a) {
        bool known = false;
        for (int s = 0; s < 3; ++s)
            if (std::strcmp(argv[a], names[s]) == 0) sections[s] = known = any = true;
        if (!known) model = argv[a];
    }
    if (!any)
        for (bool& s : sections) s = true;
    const std::string repo = FP4_REPO_DIR;
    const std::string dir = repo + "/tests/text";
    const double t0 = now_s();

    Tokenizer tok;
    std::string error;
    double best = 1e9;
    auto pin = std::make_unique<Pin>();  // load times compare only on one kind of core
    for (int i = 0; i < 5; ++i) {  // the first load reads the file from disk, the others from the file cache
        Tokenizer t;
        const double a = now_s();
        if (!t.load(model, &error)) {
            std::printf("FAIL load %s: %s\n", model.c_str(), error.c_str());
            return 1;
        }
        best = std::min(best, now_s() - a);
        if (i == 0) tok = std::move(t);
    }
    pin.reset();
    std::printf("load %s/tokenizer.json: %d tokens, %d of them added (ids 0..%d), longest token %zu bytes, %.1f ms "
                "(best of 5, merges checked)\n",
                model.c_str(), tok.vocab_size(), tok.special_count(), tok.special_count() - 1, tok.max_token_bytes(),
                best * 1e3);

    if (sections[0]) test_reference_goldens(tok, dir);
    if (sections[1]) test_properties(tok);
    if (sections[2]) test_speed(tok, repo, dir);

    std::printf("%lld checks, %lld failed, %.1f s\n", g_tally.checks, g_tally.fails, now_s() - t0);
    std::printf("%s\n", g_tally.fails == 0 ? "PASS" : "FAIL");
    return g_tally.fails == 0 ? 0 : 1;
}
