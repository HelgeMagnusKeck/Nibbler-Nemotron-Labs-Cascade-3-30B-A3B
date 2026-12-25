// options.cpp - the table of nibbler's options (options.h). To add one: a line in kTable under its section, with a
// setter for the Settings (or ServerConfig) field; on/off options name both forms in one line. If the start should
// show it in GET /props, add it to options_json (src/nh/engine/plan.cpp), and to resolve() there to act on it.
#include "src/server/options.h"

#include <charconv>
#include <cstring>
#include <format>
#include <string_view>

namespace fp4::server {

namespace {

#ifdef NIBBLER_N1X
constexpr bool kLaptop = false;
constexpr int kContext = 262144;     // every expert and the whole context fit the GPU's share
constexpr double kWarmHold = 0;      // not measured to pay there, and a busy GPU has crashed that PC entering standby
#else
constexpr bool kLaptop = true;
constexpr int kContext = 65536;      // the conversation cache takes the room of experts on an 8 GB GPU
constexpr double kWarmHold = 30;
#endif

// A whole argument as a number in [lo, hi]; false leaves `out` alone.
template <class T>
bool number(const char* s, T lo, T hi, T& out) {
    T v{};
    const char* end = s + std::strlen(s);
    const auto r = std::from_chars(s, end, v);
    if (r.ec != std::errc() || r.ptr != end || !(v >= lo && v <= hi)) return false;
    out = v;
    return true;
}

struct Option {
    const char* name;                              // null: `help` is a section's title
    const char* value;                             // its argument in --help; null: a switch
    const char* off;                               // a switch's other form; null: none
    const char* help;                              // lines split at \n, about 86 characters each
    bool (*set)(Options& o, const char* v);        // v: the argument, or "1" / "0" for a switch's two forms
    const char* takes = nullptr;                   // what `set` accepts, for the message when it does not
    const char* idle = nullptr;                    // why it has nothing to act on on this machine (ignored, not listed)
};

bool on(const char* v) { return *v == '1'; }

constexpr const char* kExpertsInRam = kLaptop ? nullptr : "acts only where a part of the experts lies in system RAM";
constexpr const char* kPrompt4 = kLaptop ? "acts only on the N1X, whose tensor cores multiply 4-bit numbers" : nullptr;
constexpr const char* kSeveralSlots =
    kLaptop ? "acts only on the N1X: this engine runs one request at a time here, further ones wait" : nullptr;
constexpr const char* kWideSteps = kLaptop ? "acts only on the N1X: a step checks up to 8 tokens here" : nullptr;

const Option kTable[] = {
    {nullptr, nullptr, nullptr, "The server", nullptr},
    {"--host", "ADDR", nullptr, "listen address (127.0.0.1; 0.0.0.0 for the LAN)",
     [](Options& o, const char* v) { o.server.address = v; return true; }},
    {"--port", "N", nullptr, "port (8086)",
     [](Options& o, const char* v) { return number<uint16_t>(v, 0, 65535, o.server.port); }, "0..65535"},
    {"--alias", "NAME", nullptr, "model id (nemotron-cascade-3-30b-a3b-nibbler)",
     [](Options& o, const char* v) { o.server.model_id = v; return true; }},
    {"--api-key", "KEY", nullptr, "require this key on every route but /health",
     [](Options& o, const char* v) { o.server.api_key = v; return true; }},
    {"--allowed-host", "NAME", nullptr, "without a key: a Host name to answer besides IPs and localhost (\"*\" any)",
     [](Options& o, const char* v) { o.server.allowed_hosts.push_back(v); return true; }},
    {"--trusted-origin", "URL", nullptr, "without a key: a web page origin allowed to POST (\"*\" any)",
     [](Options& o, const char* v) { o.server.trusted_origins.push_back(v); return true; }},
    {"--model-dir", "DIR", nullptr, "the checkpoint's folder (Xylolabs' NVFP4 files of Nemotron-Labs-Cascade-3-30B-A3B)",
     [](Options& o, const char* v) { o.files.model_dir = v; return true; }},
    {"--models", "DIR", nullptr, "models folder: the checkpoint is its folder cascade3-nvfp4\n"
                                 "(default: the folder models beside the program's folder, if it exists)",
     [](Options& o, const char* v) { o.files.models = v; return true; }},
    {"--plan", nullptr, nullptr, "print what a start with these options takes on this PC as one line of JSON (GPU and\n"
                                 "pinned memory by part, whether it fits, and if not, why) and end; the model is not\n"
                                 "loaded",
     [](Options& o, const char*) { o.plan = true; return true; }},

    {nullptr, nullptr, nullptr, "Replies", nullptr},
    {"--answer-room", "N", nullptr, "tokens of a thinking request's cap kept for the answer (-1: a quarter, at least 512\n"
                                    "and at most half; 0 off)",
     [](Options& o, const char* v) { return number<int32_t>(v, -1, 262144, o.server.answer_room); }, "-1..262144"},
    {"--thinking-loop", "N", nullptr, "this many equal tokens in a row end the thinking (256; 0 off)",
     [](Options& o, const char* v) { return number<int32_t>(v, 0, 262144, o.server.thinking_loop_tokens); }, "0..262144"},
    {"--unknown-calls-as-text", nullptr, nullptr,
     "a call to a tool the request does not offer goes out as the text the model wrote; without\n"
     "it, as a tool call like the others, so an agent can answer that there is no such tool",
     [](Options& o, const char*) { o.server.unknown_calls_as_text = true; return true; }},

    {nullptr, nullptr, nullptr, "Memory (--plan shows what each takes)", nullptr},
#ifdef NIBBLER_N1X
    {"--ctx", "N", nullptr, "context in tokens (262144, the most the model reads)",
#else
    {"--ctx", "N", nullptr, "context in tokens (65536; at most 262144). Its cache lies on the GPU, 3 KB a token, and takes\n"
                            "the room of experts there: a larger one writes slower",
#endif
     [](Options& o, const char* v) { return number<int32_t>(v, 1, 1 << 24, o.engine.max_context); }, "a number of tokens"},
    {"--slots", "N", nullptr, "requests written at the same time (1; at most 8), further ones wait. Each has a cache\n"
                              "of --ctx tokens on the GPU, 3 KB a token",
     [](Options& o, const char* v) { return number<int32_t>(v, 1, kMaxSlots, o.engine.slots); }, "1..64", kSeveralSlots},
    {"--kv8", nullptr, "--no-kv8", "the conversation cache as 8-bit codes, half the memory (default on)",
     [](Options& o, const char* v) { o.engine.kv8 = on(v); return true; }},
    {"--snapshots", "N|auto", nullptr,
     "resume points: saved model states (50 MB of pinned system RAM each) from which a later\n"
     "turn goes on instead of reading its whole conversation again (auto: 6, 2 more for\n"
     "each further slot; 0 none; at most 256). One is taken at the end of each prompt; the oldest\n"
     "makes room",
     [](Options& o, const char* v) {
         if (!std::strcmp(v, "auto")) return o.engine.snapshots = -1, true;
         return number<int32_t>(v, 0, 256, o.engine.snapshots);
     }, "auto or 0..256"},
    {"--snap-stride", "N", nullptr, "a resume point every N tokens of a long read too (0, the default: none)",
     [](Options& o, const char* v) { return number<int32_t>(v, 0, 1 << 24, o.engine.snap_stride); }, "a number of tokens"},
    {"--host-cache-gib", "N", nullptr,
     "N GiB of pinned system RAM for conversations another one pushes out of the GPU's cache: a\n"
     "later turn copies them back instead of reading them again, the same tokens (0 off, the\n"
     "default). 1 GiB holds 338K tokens; each conversation needs a resume point (--snapshots)",
     [](Options& o, const char* v) { return number<double>(v, 0, 1024, o.engine.host_cache_gib); }, "0..1024"},

    {nullptr, nullptr, nullptr, "Performance", nullptr},
    {"--copy", nullptr, "--no-copy", "speculation from the text itself: the reply's next tokens copied from where the same words\n"
                                     "came before, checked several at once; the same tokens (default on)",
     [](Options& o, const char* v) { o.engine.copy = on(v); return true; }},
    {"--copy-wide", "N", nullptr, "the most tokens one step checks when the answer repeats earlier text: up to 64; 0: up to 8",
     [](Options& o, const char* v) { return number<int32_t>(v, 0, 1 << 24, o.engine.copy_wide); }, "a number of tokens", kWideSteps},
    {"--drafter-dir", "DIR", nullptr, "the DFlash 2 draft model's folder (latencylabs Nemotron-Labs-Cascade-3-30B-A3B-DFlash2): a\n"
                                     "small second model drafts new text, the same tokens: new code and thinking write faster.\n"
                                     "Takes 0.3 GB of GPU memory and 0.13 GB of pinned system RAM (off without it)",
     [](Options& o, const char* v) { o.engine.drafter_dir = v; return true; }},
    {"--prompt-4bit", nullptr, "--no-prompt-4bit", "prompts read faster: inputs of the expert layers in 4 bits; slightly less exact (default off)",
     [](Options& o, const char* v) { o.engine.prompt_4bit = on(v); return true; }, nullptr, kPrompt4},
    {"--prompt-chunk", "N", nullptr, "largest prompt chunk in tokens (16384); 8192 takes 140 MB less memory, reads slower",
     [](Options& o, const char* v) { return number<int32_t>(v, 0, 262144, o.engine.prompt_chunk); }, "0..262144"},
    {"--warm-hold", "S", nullptr, kLaptop ? "keep the GPU at full clocks for S seconds after each request (30; 0 off): a laptop GPU drops\n"
                                            "its clocks about 2 s after its last work and the next prompt then reads 0.2-0.45 s slower;\n"
                                            "holding costs ~17 W"
                                          : "keep the GPU at full clocks for S seconds after each request (0, off)",
     [](Options& o, const char* v) { return number<double>(v, 0, 86400, o.engine.warm_hold_s); }, "0..86400"},
    {"--adapt-spares", "N", "--no-adapt", "free GPU expert blocks through which the GPU's experts follow what the text chooses (4;\n"
                                          "0: the calibration set only)",
     [](Options& o, const char* v) { return number<int32_t>(v, 0, 64, o.engine.adapt_spares); }, "0..64", kExpertsInRam},
    {"--lend", nullptr, "--no-lend", "between prompts the prompt path's idle memory holds more experts (default on)",
     [](Options& o, const char* v) { o.engine.lend = on(v); return true; }, nullptr, kExpertsInRam},

    {nullptr, nullptr, nullptr, "Without a model, for tests of clients", nullptr},
    {"--fake", nullptr, nullptr, "serve every route with made-up replies (no GPU; reads the tokenizer only)",
     [](Options& o, const char*) { o.use_fake = true; return true; }},
    {"--fake-slots", "N", nullptr, "requests at once (8)",
     [](Options& o, const char* v) { return number<int32_t>(v, 1, kMaxSlots, o.fake.slots); }, "1..64"},
    {"--fake-speed", "T", nullptr, "tokens written per second per request (150)",
     [](Options& o, const char* v) { return number<double>(v, 0.001, 1e9, o.fake.decode_tok_s); }, "a speed above 0"},
    {"--fake-read", "T", nullptr, "prompt tokens read per second (6500)",
     [](Options& o, const char* v) { return number<double>(v, 0.001, 1e9, o.fake.prompt_tok_s); }, "a speed above 0"},
    {"--fake-round", "N", nullptr, "tokens per round (4)",
     [](Options& o, const char* v) { return number<int32_t>(v, 1, 16, o.fake.tokens_per_round); }, "1..16"},
    {"--fake-reply", "N", nullptr, "tokens of the default answer (200)",
     [](Options& o, const char* v) { return number<int32_t>(v, 1, 1 << 24, o.fake.reply_tokens); }, "a number of tokens"},
    {"--fake-think-control", nullptr, nullptr, "the engine ends the thinking itself (engine_api.h ThinkControl)",
     [](Options& o, const char*) { o.fake.think_control = true; return true; }},
};

// The other Nibbler servers' options, for models with other parts: taken and ignored.
constexpr const char* kIgnoredSwitches[] = {
    "--no-w4", "--no-cache", "--ctx-strict", "--qsa-key16", "--no-qsa-key16", "--tables-gpu", "--ngram-ssd",
    "--kv-on-demand", "--no-kv-on-demand", "--kv-pool", "--no-kv-pool", "--gdn16", "--no-gdn16", "--ultra", "--no-ultra",
    "--no-copy-corpus", "--k8-tma", "--no-k8-tma", "--sc5", "--no-sc5", "--qfuse", "--no-qfuse", "--pick-parts",
    "--no-pick-parts", "--trunk4", "--trunk8", "--expert-s2", "--no-expert-s2", "--head8", "--head-screen", "--moe-sparse",
    "--mtp-auto", "--prompt-a8", "--prompt-moe4", "--prompt-t4x2", "--no-vision", "--no-image-fetch",
    "--image-fetch-private"};
constexpr const char* kIgnoredValues[] = {
    "--kv-gib", "--w4-file", "--prompt-k8-min", "--prompt-slice-ms",
    "--agent-slice-ms", "--kv-disk-dir", "--kv-disk-gib", "--ngram-cache-mib", "--copy-corpus", "--ultra-accept",
    "--ultra-accept-sampled", "--trunk4-file", "--trunk4-skip", "--mtp", "--mtp-hot", "--prompt-budget",
    "--experts-host-gib", "--build-info", "--image-max-pixels", "--image-size", "--image-cache-mib"};

template <size_t N>
bool among(std::string_view a, const char* const (&list)[N]) {
    for (const char* s : list)
        if (a == s) return true;
    return false;
}

}  // namespace

Options::Options() {
    engine.max_context = kContext;
    engine.warm_hold_s = kWarmHold;
    engine.kv8 = 1;
    engine.slots = 1;
    engine.snap_stride = 0;
    engine.version = kVersion;
    server.vision.enabled = false;   // the model reads text only
}

bool parse_options(std::span<const char* const> args, Options& out, std::string& err) {
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string_view a = args[i];
        if (a == "--help" || a == "-h") {
            out.help = true;
            return true;
        }
        const Option* opt = nullptr;
        bool off = false;
        for (const Option& o : kTable) {
            if (!o.name) continue;
            if (a == o.name) opt = &o;
            else if (o.off && a == o.off) opt = &o, off = true;
        }
        if (opt) {
            const char* v = off ? "0" : "1";
            if (opt->value && !off) {
                if (++i >= args.size()) return err = std::format("{} needs a value ({})", a, opt->value), false;
                v = args[i];
            }
            if (opt->idle) {
                out.notes.push_back(std::format("{} {}: ignored", a, opt->idle));
                continue;
            }
            if (!opt->set(out, v)) return err = std::format("{} takes {}, not {}", a, opt->takes ? opt->takes : opt->value, v), false;
        } else if (among(a, kIgnoredSwitches)) {
            out.notes.push_back(std::format("{} is another Nibbler server's option: ignored", a));
        } else if (among(a, kIgnoredValues)) {
            if (++i >= args.size()) return err = std::format("{} needs a value", a), false;
            out.notes.push_back(std::format("{} is another Nibbler server's option: ignored", a));
        } else {
            return err = std::format("unknown option {} (--help lists them)", a), false;
        }
    }
    out.fake.n_ctx = out.engine.max_context;
    return true;
}

std::string help_text() {
    constexpr size_t kCol = 27;   // where the texts begin
    std::string s = std::format("nibbler {} - the Nibbler server for Nemotron Cascade-3\n", kVersion);
    for (const Option& o : kTable) {
        if (!o.name) {
            s += std::format("\n{}:\n", o.help);
            continue;
        }
        if (o.idle) continue;
        std::string head = std::string("  ") + o.name;
        if (o.value) head += std::string(" ") + o.value;
        if (o.off) head += std::string(", ") + o.off;
        s += head;
        // the text beside the name, below it when the name is long; its further lines under the first
        s += head.size() + 1 < kCol ? std::string(kCol - head.size(), ' ') : "\n" + std::string(kCol, ' ');
        for (const char* p = o.help; *p; ++p) {
            s += *p;
            if (*p == '\n') s.append(kCol, ' ');
        }
        s += '\n';
    }
    return s;
}

}  // namespace fp4::server
