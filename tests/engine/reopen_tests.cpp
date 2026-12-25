// reopen_tests.cpp - engines opened after the first in one process (src/engine/README "Reopened engines"): the server's
// only second Core::open is engine.cpp's retry after a start that ran out of memory. Through fp4::Engine: a first
// engine reads three prompts (8,192 and 4,096 tokens on the 8-bit path, 1,000 below it) and writes 8 greedy tokens
// after each; then the same after a start made to fail at the graphs (all weights written) and at the arena
// (NIBBLER_TEST_OPEN_OOM, core.cpp), each followed by the retry's engine, and in a plain second Engine::open. Tokens,
// logprobs and the top 20 alternatives must equal the first engine's bit for bit. Loads the model five times (52 s):
// run through tools\gpu.ps1 (NIBBLER_MODELS set; the served form through its NIBBLER_* variables).
//
//   engine_reopen_tests [graphs] [arena] [plain]   the legs after the first one (default: all three)
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <mutex>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "src/model/devdirs.h"
#include "src/server/engine_api.h"
#include "src/text/tokenizer.h"

namespace {

long long g_checks = 0, g_fails = 0;
bool expect(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fails;
    return ok;
}

class Wait final : public fp4::Sink {
public:
    void tokens(std::span<const int32_t> ids, std::span<const fp4::TokenInfo> info) override {
        std::lock_guard l(mu_);
        ids_.insert(ids_.end(), ids.begin(), ids.end());
        info_.insert(info_.end(), info.begin(), info.end());
    }
    void done(fp4::Finish f) override {
        std::lock_guard l(mu_);
        fin_ = f;
        over_ = true;
        cv_.notify_all();
    }
    fp4::Finish wait() {
        std::unique_lock l(mu_);
        cv_.wait(l, [&] { return over_; });
        return fin_;
    }
    std::vector<int32_t> ids_;
    std::vector<fp4::TokenInfo> info_;

private:
    std::mutex mu_;
    std::condition_variable cv_;
    fp4::Finish fin_;
    bool over_ = false;
};

// One request's result: the written tokens and a digest of them with every logprob and alternative (FNV-1a).
struct Got {
    bool ok = false;
    std::vector<int32_t> ids;
    uint64_t digest = 0;
};

void mix(uint64_t& h, const void* p, size_t n) {
    for (size_t i = 0; i < n; ++i) h = (h ^ static_cast<const uint8_t*>(p)[i]) * 1099511628211ull;
}

Got run(fp4::Engine& e, const std::vector<int32_t>& prompt) {
    fp4::RequestSpec spec;
    spec.ids = prompt;
    spec.sampling.temperature = 0;
    spec.max_tokens = 8;
    spec.top_logprobs = fp4::kMaxTopLogprobs;
    spec.cache_prompt = false;   // every leg reads every prompt cold
    Wait w;
    Got g;
    if (!e.submit(spec, &w)) return g;
    const fp4::Finish f = w.wait();
    g.ok = (f.reason == fp4::FinishReason::stop || f.reason == fp4::FinishReason::length) && f.cached_tokens == 0;
    g.ids = w.ids_;
    uint64_t h = 1469598103934665603ull;
    mix(h, g.ids.data(), g.ids.size() * 4);
    for (const fp4::TokenInfo& t : w.info_) {
        mix(h, &t.logprob, 4);
        mix(h, &t.n_top, 4);
        mix(h, t.top_ids.data(), static_cast<size_t>(t.n_top) * 4);
        mix(h, t.top_logprobs.data(), static_cast<size_t>(t.n_top) * 4);
    }
    g.digest = h;
    return g;
}

std::vector<int32_t> file_tokens(const fp4::text::Tokenizer& tok, const char* rel, size_t n) {
    std::ifstream f(std::string(FP4_REPO_DIR) + "/" + rel, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    std::vector<int32_t> ids;
    tok.encode(ss.str(), ids);
    if (ids.size() > n) ids.resize(n);
    return ids;
}

void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

bool env_set(const char* name) {
    const char* e = std::getenv(name);
    return e && *e;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> legs;
    for (int i = 1; i < argc; ++i) legs.emplace_back(argv[i]);
    if (legs.empty()) legs = {"graphs", "arena", "plain"};
    fp4::text::Tokenizer tok;
    std::string err;
    const std::string model = fp4::model::dev_model_dir();
    if (!tok.load(model, &err)) {
        std::printf("tokenizer: %s\n", err.c_str());
        return 1;
    }
    struct Prompt {
        const char* file;
        size_t n;
        std::vector<int32_t> ids;
    };
    std::vector<Prompt> prompts = {{"src/server/server.cpp", 8192, {}}, {"src/engine/batch.cpp", 4096, {}},
                                   {"src/engine/cache.cpp", 1000, {}}};
    for (Prompt& p : prompts) {
        p.ids = file_tokens(tok, p.file, p.n);
        if (p.ids.size() != p.n) {
            std::printf("%s: %zu tokens, %zu wanted\n", p.file, p.ids.size(), p.n);
            return 1;
        }
    }
    fp4::Settings s;
    s.model_dir = model;
    s.drafter_dir = fp4::model::dev_drafter_dir();
    s.w4_file = fp4::model::dev_w4_file();
    s.max_context = 16384;
    s.slots = 2;
    s.kv_gib = 2;   // fixed: the retry halves the auto snapshot pool (engine.cpp)
    auto leg = [&](const char* name, std::vector<Got>* out) -> bool {
        const auto t0 = std::chrono::steady_clock::now();
        auto e = fp4::Engine::open(s);
        const double open_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (!e) {
            std::printf("%s: the engine did not start: %s\n", name, e.error().message.c_str());
            return false;
        }
        std::printf("%s: engine open in %.1f s\n", name, open_s);
        for (const Prompt& p : prompts) {
            out->push_back(run(**e, p.ids));
            const Got& g = out->back();
            std::printf("  %5zu tokens: %s, %zu written, digest %016llx\n", p.ids.size(), g.ok ? "ok" : "FAILED", g.ids.size(),
                        static_cast<unsigned long long>(g.digest));
        }
        std::fflush(stdout);
        return true;
    };
    std::vector<Got> ref;
    if (!expect(leg("first engine of the process", &ref), "the first engine started")) return 1;
    for (const Got& g : ref) expect(g.ok && g.ids.size() == 8, "first engine: 8 tokens written from a cold read");
    for (const std::string& l : legs) {
        std::vector<Got> got;
        std::string name;
        if (l == "graphs" || l == "arena") {
            set_env("NIBBLER_TEST_OPEN_OOM", l.c_str());
            name = std::format("retry after a start out of memory at the {}", l);
        } else if (l == "plain") {
            name = "a second Engine::open after the first was closed";
        } else {
            std::printf("unknown leg %s (graphs, arena, plain)\n", l.c_str());
            return 1;
        }
        const bool started = leg(name.c_str(), &got);
        expect(started, name + ": started");
        if (l != "plain")
            expect(!env_set("NIBBLER_TEST_OPEN_OOM"), name + ": the first start failed there (the hook fired) and the retry opened");
        set_env("NIBBLER_TEST_OPEN_OOM", "");
        if (!started) continue;
        for (size_t i = 0; i < prompts.size(); ++i)
            expect(got[i].ok && got[i].ids == ref[i].ids && got[i].digest == ref[i].digest,
                   std::format("{}: {} tokens, the same tokens, logprobs and alternatives as the first engine", name,
                               prompts[i].ids.size()));
    }
    std::printf("reopen_tests: %lld checks, %lld failed\nRESULT %s\n", g_checks, g_fails, g_fails ? "FAIL" : "PASS");
    return g_fails == 0 ? 0 : 1;
}
