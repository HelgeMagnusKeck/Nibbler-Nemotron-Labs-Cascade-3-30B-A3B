// check.h - shared helpers of the chat tests: pass/fail counting, files, JSON files, timing, the pinned core for
// speed runs, and feed(), which runs a reply through the parser and joins its events.
#pragma once

#ifdef _WIN32
#include <windows.h>
#else
#include <sched.h>
#endif

#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "src/chat/chat.h"
#include "src/chat/parser.h"
#include "src/json/json.h"
#include "src/text/tokenizer.h"

namespace fp4::chat::test {

struct Tally {
    long long checks = 0;
    long long fails = 0;
};
inline Tally g_tally;

// Counts a check; prints the message only when it fails (at most 30 failure lines per run).
inline bool expect(bool ok, const char* fmt, ...) {
    ++g_tally.checks;
    if (ok) return true;
    if (++g_tally.fails <= 30) {
        std::va_list ap;
        va_start(ap, fmt);
        std::printf("  FAIL ");
        std::vprintf(fmt, ap);
        std::printf("\n");
        va_end(ap);
    }
    return false;
}

inline bool read_all(const std::string& path, std::string& out) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    out.clear();
    char buf[1 << 16];
    std::size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) out.append(buf, n);
    std::fclose(f);
    return true;
}

// A JSON file and its tree (the tree keeps views into the text, so both live together).
struct JsonFile {
    std::string text;
    json::Document doc;
    bool load(const std::string& path) {
        if (!read_all(path, text)) return false;
        json::ParseOptions o;
        o.max_nodes = 1u << 26;
        return doc.parse(text, o);
    }
    const json::Value& root() const { return doc.root(); }
};

inline double now_s() {
    using C = std::chrono::steady_clock;
    return std::chrono::duration<double>(C::now().time_since_epoch()).count();
}

#ifdef _WIN32
// Pins the calling thread to one core of the fastest kind while it lives, so that speed runs compare.
struct Pin {
    DWORD_PTR old = 0;
    Pin() {
        ULONG len = 0;
        GetSystemCpuSetInformation(nullptr, 0, &len, GetCurrentProcess(), 0);
        std::vector<char> buf(len);
        if (len == 0 || !GetSystemCpuSetInformation(reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(buf.data()), len, &len,
                                                    GetCurrentProcess(), 0))
            return;
        int best_class = -1, best_index = -1;
        for (ULONG at = 0; at < len;) {
            const auto* e = reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(buf.data() + at);
            if (e->Type == CpuSetInformation && e->CpuSet.Group == 0 && e->CpuSet.EfficiencyClass >= best_class) {
                best_class = e->CpuSet.EfficiencyClass;
                best_index = e->CpuSet.LogicalProcessorIndex;
            }
            at += e->Size;
        }
        if (best_index >= 0) old = SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR{1} << best_index);
    }
    ~Pin() {
        if (old != 0) SetThreadAffinityMask(GetCurrentThread(), old);
    }
    Pin(const Pin&) = delete;
    Pin& operator=(const Pin&) = delete;
};
#else
// The same for Linux: the kernel tells the kinds of cores apart by cpu_capacity (1024 for the fastest kind; the file
// is missing where all cores are one kind, and inside WSL every core reports 1024).
struct Pin {
    cpu_set_t old;
    bool pinned = false;
    Pin() {
        if (sched_getaffinity(0, sizeof old, &old) != 0) return;
        long best_capacity = -1;
        int best_index = -1;
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (!CPU_ISSET(c, &old)) continue;
            long capacity = 0;
            char path[64];
            std::snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cpu_capacity", c);
            if (std::FILE* f = std::fopen(path, "r")) {
                if (std::fscanf(f, "%ld", &capacity) != 1) capacity = 0;
                std::fclose(f);
            }
            if (capacity >= best_capacity) {
                best_capacity = capacity;
                best_index = c;
            }
        }
        if (best_index < 0) return;
        cpu_set_t one;
        CPU_ZERO(&one);
        CPU_SET(best_index, &one);
        pinned = sched_setaffinity(0, sizeof one, &one) == 0;  // 0: the calling thread
    }
    ~Pin() {
        if (pinned) sched_setaffinity(0, sizeof old, &old);
    }
    Pin(const Pin&) = delete;
    Pin& operator=(const Pin&) = delete;
};
#endif

// What a whole reply came to: the parser's events joined.
struct Reply {
    std::string reasoning, content;
    struct Call {
        std::string name, args, streamed;   // args: the tool_end text; streamed: the tool_args pieces joined
        bool complete = true;
        std::string raw;
    };
    std::vector<Call> calls;
    std::string finish;
    // every text piece in order: kind and text (tool_start: the name)
    std::vector<std::pair<EventKind, std::string>> pieces;
};

// Feeds `ids` one at a time (`cap`: the reply ended by the token cap after them, not by an end token).
void feed(Parser& parser, const std::vector<TokenId>& ids, Reply& out, bool cap = false);

// The test sections.
void test_cases(const text::Tokenizer& tok, const std::string& repo);
void test_parser(const text::Tokenizer& tok);
void test_speed(const text::Tokenizer& tok, const std::string& repo);
void test_call_names(const text::Tokenizer& tok);

}  // namespace fp4::chat::test
