// options_tests.cpp - nibbler's command line (src/server/options.h): --help and the parser say the same (every option
// listed is taken and acts, none that is only ignored is listed), each option sets its own field and nothing else
// changes, numbers out of range, missing values and unknown options are refused with the option's name, and the other
// Nibbler servers' options are taken with one note each. The app reads --help to learn what a server knows, so its
// form is checked too.
#include <string_view>

#include "src/server/options.h"
#include "tests/server/check.h"

namespace fp4::server::test {

namespace {

struct Parsed {
    Options o;
    std::string err;
    bool ok = false;
    explicit Parsed(std::vector<const char*> args) { ok = parse_options(args, o, err); }
};

// The fields an option can set, as one text: two Options that differ nowhere give the same one.
std::string shown(const Options& o) {
    std::string s;
    const auto add = [&](const auto& v) {
        if constexpr (std::is_convertible_v<decltype(v), std::string_view>) s += std::string_view(v);
        else s += std::to_string(v);
        s += '|';
    };
    add(o.server.address), add(o.server.port), add(o.server.model_id), add(o.server.api_key), add(o.server.answer_room);
    add(o.server.thinking_loop_tokens), add(o.server.unknown_calls_as_text), add(o.server.vision.enabled);
    for (const std::string& h : o.server.allowed_hosts) add(h);
    for (const std::string& h : o.server.trusted_origins) add(h);
    add(o.files.model_dir), add(o.files.models), add(o.plan), add(o.use_fake), add(o.help);
    const Settings& e = o.engine;
    add(e.max_context), add(e.kv8), add(e.snapshots), add(e.snap_stride), add(e.host_cache_gib), add(e.copy), add(e.copy_wide), add(e.prompt_chunk), add(e.prompt_4bit);
    add(e.warm_hold_s), add(e.adapt_spares), add(e.lend), add(e.drafter_dir), add(e.slots);
    add(o.fake.slots), add(o.fake.decode_tok_s), add(o.fake.prompt_tok_s), add(o.fake.tokens_per_round), add(o.fake.reply_tokens);
    add(o.fake.think_control);
    return s;
}

struct Listed {
    std::string name, value, off;
};

// The options --help lists: lines "  --name [VALUE][, --no-name]  text".
std::vector<Listed> listed(const std::string& help) {
    std::vector<Listed> all;
    for (size_t at = 0; at < help.size();) {
        const size_t e = std::min(help.find('\n', at), help.size());
        const std::string_view line = std::string_view(help).substr(at, e - at);
        at = e + 1;
        if (!line.starts_with("  --")) continue;
        std::string_view head = line.substr(2, std::min(line.find("  ", 2), line.size()) - 2);
        Listed l;
        if (const size_t c = head.find(", "); c != std::string_view::npos) l.off = head.substr(c + 2), head = head.substr(0, c);
        if (const size_t b = head.find(' '); b != std::string_view::npos) l.value = head.substr(b + 1), head = head.substr(0, b);
        l.name = head;
        all.push_back(l);
    }
    return all;
}

}  // namespace

void test_options() {
    const double t0 = now_ms();
    const long long f0 = g_tally.fails, c0 = g_tally.checks;
    const std::string help = help_text(), plain = shown(Parsed({}).o);
    const std::vector<Listed> options = listed(help);

    // ---- --help: the first line names the server; what the app looks for is there; no line too long for a console
    expect(help.starts_with("nibbler " + std::string(kVersion) + " - the Nibbler server for Nemotron Cascade-3\n"), "help: first line");
    size_t longest = 0;
    for (size_t at = 0; at < help.size();) {
        const size_t e = help.find('\n', at);
        longest = std::max(longest, e - at);
        at = e + 1;
    }
    expect(longest <= 120, "help: the longest line has %zu characters", longest);
    for (const char* name : {"--plan", "--ctx", "--snapshots", "--host-cache-gib", "--kv8", "--copy", "--prompt-chunk", "--warm-hold", "--drafter-dir"}) {
        bool there = false;
        for (const Listed& l : options) there = there || l.name == name;
        expect(there, "help lists %s", name);
    }

    // ---- every listed option is taken without a note and changes the settings; so does its other form
    for (const Listed& l : options) {
        const bool text = l.value == "ADDR" || l.value == "NAME" || l.value == "KEY" || l.value == "URL" || l.value == "DIR";
        const char* value = text ? "x" : "7";
        const Parsed p(l.value.empty() ? std::vector<const char*>{l.name.c_str()} : std::vector<const char*>{l.name.c_str(), value});
        const bool same = shown(p.o) == plain;   // a switch may name what is the default already: then its other form changes it
        expect(p.ok && p.o.notes.empty() && (!same || !l.off.empty()), "%s: taken, acts: %s", l.name.c_str(), p.err.c_str());
        if (!l.off.empty()) {
            const Parsed n({l.off.c_str()});
            expect(n.ok && n.o.notes.empty() && shown(n.o) != shown(p.o), "%s: taken, acts: %s", l.off.c_str(), n.err.c_str());
        }
        if (!l.value.empty()) {
            const Parsed none({l.name.c_str()});
            expect(!none.ok && none.err.starts_with(l.name + " needs a value"), "%s without its value: %s", l.name.c_str(), none.err.c_str());
        }
        if (!l.value.empty() && !text)
            for (const char* bad : {"", "x", "7x", "-7", "1e99", "nan"}) {
                const Parsed b({l.name.c_str(), bad});
                expect(!b.ok && b.err.starts_with(l.name + " takes ") && b.err.ends_with(std::string(", not ") + bad),
                       "%s '%s': %s", l.name.c_str(), bad, b.err.c_str());
            }
    }

    // ---- values land in their fields
    {
        const Parsed p({"--ctx", "65536", "--no-kv8", "--snapshots", "12", "--snap-stride", "8192", "--host-cache-gib", "2.5", "--no-copy",
                        "--prompt-chunk", "8192", "--warm-hold", "4.5", "--port", "8096", "--host", "0.0.0.0", "--api-key", "k",
                        "--allowed-host", "a", "--allowed-host", "b", "--answer-room", "-1", "--model-dir", "D:\\m", "--plan"});
        const Settings& e = p.o.engine;
        expect(p.ok && e.max_context == 65536 && e.kv8 == 0 && e.snapshots == 12 && e.snap_stride == 8192 && e.host_cache_gib == 2.5 &&
                   !e.copy && e.prompt_chunk == 8192 && e.warm_hold_s == 4.5 && p.o.server.port == 8096 && p.o.server.address == "0.0.0.0" &&
                   p.o.server.api_key == "k" && p.o.server.allowed_hosts == std::vector<std::string>{"a", "b"} &&
                   p.o.server.answer_room == -1 && p.o.files.model_dir == "D:\\m" && p.o.plan && p.o.fake.n_ctx == 65536,
               "values: %s", p.err.c_str());
        const Parsed last({"--no-copy", "--copy", "--snapshots", "9", "--snapshots", "auto"});
        expect(last.ok && last.o.engine.copy && last.o.engine.snapshots == -1, "the last of an option's forms counts");
        for (const char* bad : {"257", "-1", "Auto"}) expect(!Parsed({"--snapshots", bad}).ok, "--snapshots %s", bad);
        for (const char* bad : {"65536", "-1"}) expect(!Parsed({"--port", bad}).ok, "--port %s", bad);
        for (const char* bad : {"0", "-5", "99999999"}) expect(!Parsed({"--ctx", bad}).ok, "--ctx %s", bad);
    }

    // ---- defaults, by machine
    {
        const Options d;
#ifdef NIBBLER_N1X
        const bool good = d.engine.max_context == 262144 && d.engine.warm_hold_s == 0;
#else
        const bool good = d.engine.max_context == 65536 && d.engine.warm_hold_s == 30;
#endif
        expect(good && d.engine.kv8 == 1 && d.engine.snapshots == -1 && d.engine.snap_stride == 0 && d.engine.host_cache_gib == 0 &&
                   d.engine.copy && d.engine.lend && !d.server.vision.enabled,
               "defaults");
    }

    // ---- the other servers' options: a note, no effect, not in --help; their values are not read as options
    for (const char* name : {"--no-w4", "--ultra", "--trunk4", "--no-vision", "--no-image-fetch"}) {
        const Parsed p({name});
        expect(p.ok && p.o.notes.size() == 1 && p.o.notes[0].starts_with(name) && shown(p.o) == plain && help.find(name) == std::string::npos,
               "%s: ignored with a note: %s", name, p.err.c_str());
    }
    for (const char* name : {"--kv-gib", "--w4-file", "--mtp"}) {
        const Parsed p({name, "8", "--port", "8096"});
        expect(p.ok && p.o.notes.size() == 1 && p.o.notes[0].starts_with(name) && p.o.server.port == 8096, "%s 8: ignored with a note: %s",
               name, p.err.c_str());
        expect(!Parsed({name}).ok, "%s without its value", name);
    }
    // options that act only with experts in RAM: listed there, elsewhere a note
    // and the wide steps, which only the N1X has; a number above what the engine checks is taken (the engine clamps it),
    // so a start script written for the Qwen server (--copy-wide 128) starts this one too
    {
        const Parsed p({"--copy-wide", "128"}), off({"--copy-wide", "0"});
        const Options d;
#ifdef NIBBLER_N1X
        expect(d.engine.copy_wide == -1 && p.ok && p.o.notes.empty() && p.o.engine.copy_wide == 128 && off.ok && off.o.engine.copy_wide == 0 &&
                   help.find("--copy-wide") != std::string::npos, "--copy-wide: acts: %s", p.err.c_str());
#else
        expect(p.ok && p.o.notes.size() == 1 && shown(p.o) == plain && off.ok && help.find("--copy-wide") == std::string::npos,
               "--copy-wide: ignored with a note");
#endif
        expect(d.engine.copy_wide == -1, "--copy-wide: the engine's own most by default");
        const Parsed four({"--prompt-4bit"}), back({"--prompt-4bit", "--no-prompt-4bit"});
#ifdef NIBBLER_N1X
        expect(!d.engine.prompt_4bit && four.ok && four.o.notes.empty() && four.o.engine.prompt_4bit && back.ok && !back.o.engine.prompt_4bit,
               "--prompt-4bit: off by default, acts");
#else
        expect(four.ok && four.o.notes.size() == 1 && shown(four.o) == plain && back.ok && help.find("--prompt-4bit") == std::string::npos,
               "--prompt-4bit: ignored with a note");
#endif
    }
    // several requests at once: the N1X only; as many as the other servers take (the engine clamps the number)
    {
        const Parsed p({"--slots", "8", "--port", "8096"});
        const Options d;
#ifdef NIBBLER_N1X
        expect(p.ok && p.o.notes.empty() && p.o.engine.slots == 8 && Parsed({"--slots", "64"}).ok && help.find("--slots") != std::string::npos,
               "--slots: acts: %s", p.err.c_str());
        for (const char* bad : {"0", "65"}) expect(!Parsed({"--slots", bad}).ok, "--slots %s", bad);
#else
        expect(p.ok && p.o.notes.size() == 1 && p.o.notes[0].find("one request at a time") != std::string::npos && p.o.server.port == 8096 &&
                   p.o.engine.slots == 1 && help.find("--slots") == std::string::npos,
               "--slots 8: ignored, and says why");
#endif
        expect(d.engine.slots == 1 && !Parsed({"--slots"}).ok, "--slots: one by default, needs a value");
    }
    for (const std::vector<const char*>& a : {std::vector<const char*>{"--adapt-spares", "2"}, {"--no-adapt"}, {"--no-lend"}}) {
        const Parsed p(a);
#ifdef NIBBLER_N1X
        expect(p.ok && p.o.notes.size() == 1 && shown(p.o) == plain && help.find("--lend") == std::string::npos, "%s: ignored with a note", a[0]);
#else
        expect(p.ok && p.o.notes.empty() && shown(p.o) != plain, "%s: acts", a[0]);
#endif
    }
    // ---- unknown ones end the start; --help wins over what follows it
    for (const char* name : {"--contxt", "ctx", "-p", "--no-ctx", "--CTX", ""}) {
        const Parsed p({name});
        expect(!p.ok && p.err.find("unknown option") != std::string::npos && p.err.find("--help") != std::string::npos, "'%s': %s", name,
               p.err.c_str());
    }
    expect(Parsed({"--help", "--contxt"}).ok && Parsed({"-h"}).o.help, "--help");
    std::printf("options: %zu in --help, each taken, acting and refusing bad values; the other servers' ignored: %lld checks, %lld failed (%.1f s)\n",
                options.size(), g_tally.checks - c0, g_tally.fails - f0, (now_ms() - t0) / 1000);
    std::fflush(stdout);
}

}  // namespace fp4::server::test
