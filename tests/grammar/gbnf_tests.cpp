// gbnf_tests.cpp - the GBNF engine (src/grammar/gbnf.h) on Qwen4's real vocabulary: parse errors with line and column,
// full-match and prefix recognition (hand-written JSON, a JSON-schema-shaped grammar, recursion, UTF-8, special
// tokens), fill against the reference matcher (gbnf_ref.h) over all 131,072 ids at states reached by random walks in
// list and bit mode, rollback consistency, rejected tokens leaving the state alone, and the speed of compile / fill /
// accept / rollback. Usage: gbnf_tests [model dir] (default: NIBBLER_MODEL_DIR or NIBBLER_MODELS, src/model/devdirs.h).
#ifdef _WIN32
#include <windows.h>
#else
#include <sched.h>
#include <time.h>
#endif

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "src/chat/call_names.h"
#include "src/grammar/gbnf.h"
#include "src/grammar/gbnf_fsm.h"
#include "src/grammar/gbnf_mask.h"
#include "src/grammar/gbnf_parse.h"
#include "src/grammar/gbnf_state.h"
#include "src/grammar/gbnf_vocab.h"
#include "src/model/devdirs.h"
#include "src/text/tokenizer.h"
#include "tests/grammar/gbnf_ref.h"

namespace fp4::grammar::test {

namespace {

std::atomic<long long> g_checks{0}, g_fails{0};
std::mutex g_print;

bool expect(bool ok, const char* fmt, ...) {
    g_checks.fetch_add(1, std::memory_order_relaxed);
    if (ok) return true;
    if (g_fails.fetch_add(1) < 40) {
        std::lock_guard<std::mutex> lock(g_print);
        std::va_list ap;
        va_start(ap, fmt);
        std::printf("  FAIL ");
        std::vprintf(fmt, ap);
        std::printf("\n");
        va_end(ap);
    }
    return false;
}

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

#ifdef _WIN32
// Keeps the calling thread on the cores of the fastest kind, so that speed runs compare. All of them, not one: a
// thread held to a single core waited up to 100 times its run time whenever something else took that core.
struct Pin {
    DWORD_PTR old = 0;
    Pin() {
        ULONG len = 0;
        GetSystemCpuSetInformation(nullptr, 0, &len, GetCurrentProcess(), 0);
        std::vector<char> buf(len);
        if (len == 0 || !GetSystemCpuSetInformation(reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(buf.data()), len, &len,
                                                    GetCurrentProcess(), 0))
            return;
        int best_class = -1;
        DWORD_PTR mask = 0;
        for (ULONG at = 0; at < len;) {
            const auto* e = reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(buf.data() + at);
            if (e->Type == CpuSetInformation && e->CpuSet.Group == 0 && e->CpuSet.LogicalProcessorIndex < 64) {
                if (e->CpuSet.EfficiencyClass > best_class) best_class = e->CpuSet.EfficiencyClass, mask = 0;
                if (e->CpuSet.EfficiencyClass == best_class) mask |= DWORD_PTR{1} << e->CpuSet.LogicalProcessorIndex;
            }
            at += e->Size;
        }
        if (mask != 0) old = SetThreadAffinityMask(GetCurrentThread(), mask);
    }
    ~Pin() {
        if (old != 0) SetThreadAffinityMask(GetCurrentThread(), old);
    }
};
#else
struct Pin {
    cpu_set_t old;
    bool pinned = false;
    Pin() {
        if (sched_getaffinity(0, sizeof old, &old) != 0) return;
        long best = -1;
        cpu_set_t fast;
        CPU_ZERO(&fast);
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (!CPU_ISSET(c, &old)) continue;
            long cap = 1024;
            char path[96];
            std::snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cpu_capacity", c);
            if (std::FILE* f = std::fopen(path, "r")) {
                if (std::fscanf(f, "%ld", &cap) != 1) cap = 1024;
                std::fclose(f);
            }
            if (cap > best) {
                best = cap;
                CPU_ZERO(&fast);
            }
            if (cap == best) CPU_SET(c, &fast);
        }
        if (best < 0) return;
        pinned = sched_setaffinity(0, sizeof fast, &fast) == 0;
    }
    ~Pin() {
        if (pinned) sched_setaffinity(0, sizeof old, &old);
    }
};
#endif

struct Env {
    text::Tokenizer tok;
    std::unique_ptr<chat::TokenIndex> index;
    int32_t byte_id[256] = {};
    int32_t im_end = 0, call_open = 0, call_close = 0;
};

// ---- grammars ---------------------------------------------------------------------------------------------------

const char* kJson = R"G(# any JSON value, then <|im_end|>
root   ::= ws value ws <[11]>
value  ::= object | array | string | number | "true" | "false" | "null"
object ::= "{" ws ( member ( ws "," ws member )* ws )? "}"
member ::= string ws ":" ws value
array  ::= "[" ws ( value ( ws "," ws value )* ws )? "]"
string ::= "\"" char* "\""
char   ::= [^"\\\x00-\x1F] | "\\" ( ["\\/bfnrt] | "u" [0-9a-fA-F]{4} )
number ::= "-"? ( "0" | [1-9] [0-9]* ) ( "." [0-9]+ )? ( [eE] [-+]? [0-9]+ )?
ws     ::= [ \t\n]*
)G";

// The shape a JSON schema compiler writes: fixed keys in order, an enum, an optional property, arrays, nesting and a
// recursive definition.
const char* kSchema = R"G(root ::= "{" ws "\"name\"" ws ":" ws string ws "," ws "\"age\"" ws ":" ws integer ws ","
  ws "\"kind\"" ws ":" ws kind ws "," ws "\"tags\"" ws ":" ws tags ws ","
  ws "\"address\"" ws ":" ws address ws "," ws "\"tree\"" ws ":" ws node ws "}" <[11]>
kind    ::= "\"person\"" | "\"company\"" | "\"robot\""
tags    ::= "[" ws ( string ( ws "," ws string )* ws )? "]"
address ::= "{" ws "\"street\"" ws ":" ws string ws "," ws "\"zip\"" ws ":" ws integer
            ( ws "," ws "\"city\"" ws ":" ws string )? ws "}"
node    ::= "{" ws "\"id\"" ws ":" ws integer ws "," ws "\"kids\"" ws ":" ws "[" ws ( node ( ws "," ws node )* ws )? "]" ws "}"
string  ::= "\"" ( [^"\\\x00-\x1F] | "\\" ["\\/bfnrtu] )* "\""
integer ::= "-"? ( "0" | [1-9] [0-9]{0,15} )
ws      ::= ( " " | "\n" [ \t]{0,16} )?
)G";

// Characters of every UTF-8 length, classes with multi-byte ranges and a negated class.
const char* kUtf8 = R"G(root ::= "héllo " [α-ω]+ " " [\u4e00-\u9fff]{2} " " [\U0001F600-\U0001F64F] " " [^a-z\x00-\x1F] "." <[11]>)G";

// The model's call format with special tokens, free text up to a '<' and a right-recursive list.
const char* kTool = R"G(root ::= <[14]> "\n<function=" name ">\n" param+ "</function>\n" <[15]> ( "\n" <[14]> rest )? <[11]>
name  ::= "get_weather" | "search" | "get_time"
param ::= "<parameter=" [a-z_]+ ">\n" [^<]* "\n</parameter>\n"
rest  ::= "\n<function=" name ">\n</function>\n" <[15]>
)G";

// Right recursion and nesting without JSON: (a,(b,c),d).
const char* kList = R"G(root ::= list <[11]>
list ::= item ( "," ws list )?
item ::= [a-z]+ | "(" ws list ws ")" | [0-9]+ ( "." [0-9]* )?
ws   ::= " "?
)G";

// A bounded string (maxLength 40) and the text "<tool_call>" spelled as bytes, which the special token must not match.
const char* kBounded = R"G(root ::= "\"" [^"\\]{0,40} "\"" ( " <tool_call>" )? <[11]>)G";

// A bound past the longest token (128 bytes): the places more than 128 characters from the bound share one mask.
const char* kLong = R"G(root ::= "\"" [^"\\]{0,200} "\"" <[11]>)G";
const char* kLong1000 = R"G(root ::= "\"" [^"\\]{0,1000} "\"" <[11]>)G";

// State loops (the guard's form): a string of 2..24 characters in which "</ab>" never stands, with a way out of its
// own after "</" ("!"), then words of at least 3 rounds whose '-' must be followed by a letter or a final "x".
const char* kStates = R"G(root ::= "\"" @{2,24} t0 "\"" ( " " @{3,} u0 )? <[11]>
t0 ::= [^"<] @t0 | "<" @t1 | ""
t1 ::= [^"</] @t0 | "<" @t1 | "/" @t2 | ""
t2 ::= [^"<a] @t0 | "<" @t1 | "a" @t3 | "!"
t3 ::= [^"<b] @t0 | "<" @t1 | "b" @t4 | ""
t4 ::= [^"<>] @t0 | "<" @t1 | ""
u0 ::= [a-z] @u0 | "-" @u1 | ""
u1 ::= [a-z] @u0 | "x"
)G";

// A state loop inside a counted loop's round, with a two-byte character among its rounds and a long bound beside.
const char* kNested = R"G(root ::= ( "[" @{0,9} s0 "]" ){1,10} "\"" @{0,200} a0 "\"" <[11]>
s0 ::= [^\]<\u00e9] @s0 | "\u00e9" @s1 | "<" @s1 | ""
s1 ::= [^\]\u00e9] @s0 | "\u00e9" @s1 | ""
a0 ::= [^"\\<] @a0 | "<" @a1 | ""
a1 ::= [^"\\</] @a0 | "<" @a1 | "/" @a2 | ""
a2 ::= [^"\\<p] @a0 | "<" @a1 | ""
)G";

// JSON written with right recursion everywhere (white space, characters, members, elements): the self calls in tail
// position become loops, so white space and characters are inlined as in kJson.
const char* kTail = R"G(root    ::= ws value ws <[11]>
value   ::= object | array | string | "true" | "false" | "null" | "-"? [0-9]+
object  ::= "{" ws members? "}"
members ::= string ws ":" ws value ws ( "," ws members )?
array   ::= "[" ws elems? "]"
elems   ::= value ws ( "," ws elems )?
string  ::= "\"" chars "\""
chars   ::= ( ( [^"\\\x00-\x1F] | "\\" ["\\/bfnrt] ) chars )?
ws      ::= ( [ \t\n] ws )?
)G";

// A schema with many properties, for compile and fill speed.
std::string big_schema(int props) {
    std::string g = "root ::= \"{\" ws ";
    for (int i = 0; i < props; ++i) {
        if (i) g += " \",\" ws ";
        g += "\"\\\"field_" + std::to_string(i) + "\\\"\" ws \":\" ws ";
        switch (i % 5) {
            case 0: g += "string"; break;
            case 1: g += "integer"; break;
            case 2: g += "( \"true\" | \"false\" )"; break;
            case 3: g += "( \"\\\"red\\\"\" | \"\\\"green\\\"\" | \"\\\"blue\\\"\" )"; break;
            case 4: g += "( \"[\" ws ( string ( ws \",\" ws string )* ws )? \"]\" )"; break;
        }
        g += " ws";
    }
    g += " \"}\" <[11]>\n";
    g += "string  ::= \"\\\"\" ( [^\"\\\\\\x00-\\x1F] | \"\\\\\" ( [\"\\\\/bfnrt] | \"u\" [0-9a-fA-F]{4} ) )* \"\\\"\"\n";
    g += "integer ::= \"-\"? ( \"0\" | [1-9] [0-9]* )\n";
    g += "ws      ::= [ \\t\\n]*\n";
    return g;
}

std::shared_ptr<const Program> compile(const Env& env, const std::string& text, const char* name, CompileStats* st = nullptr) {
    std::string err;
    CompileStats local;
    auto p = compile_gbnf(text, *env.index, err, st ? st : &local);
    expect(p != nullptr, "%s does not compile: %s", name, err.c_str());
    return p;
}

std::vector<int32_t> enc(const Env& env, std::string_view text) {
    std::vector<int32_t> ids;
    env.tok.encode(text, ids);
    return ids;
}

std::vector<int32_t> by_bytes(const Env& env, std::string_view text) {
    std::vector<int32_t> ids;
    for (const char c : text) ids.push_back(env.byte_id[static_cast<uint8_t>(c)]);
    return ids;
}

// Index of the first token accept() refuses, or -1.
int feed(State& s, const std::vector<int32_t>& ids) {
    for (size_t i = 0; i < ids.size(); ++i)
        if (!s.accept(ids[i])) return static_cast<int>(i);
    return -1;
}

int ref_feed(RefMatcher& r, const Env& env, const std::vector<int32_t>& ids, bool* done) {
    RefMatcher::Set s = r.start();
    for (size_t i = 0; i < ids.size(); ++i) {
        RefMatcher::Set n = r.step_token(s, ids[i], env.tok);
        if (n.empty()) return static_cast<int>(i);
        s = std::move(n);
    }
    if (done) *done = r.done(s);
    return -1;
}

void engine_mask(State& s, std::vector<uint32_t>& bits, std::vector<int32_t>& scratch) {
    bits.assign(static_cast<size_t>(kMaskWords), 0u);
    if (s.fill(bits, scratch, -1) == 0) std::fill(bits.begin(), bits.end(), 0u);
}

int popcount(const std::vector<uint32_t>& b) {
    int c = 0;
    for (const uint32_t x : b) c += std::popcount(x);
    return c;
}

// ---- parse errors -----------------------------------------------------------------------------------------------

// The processor time of all threads of this program so far: other programs do not add to it.
double cpu_ms() {
#ifdef _WIN32
    FILETIME created, ended, kernel, user;
    if (!GetProcessTimes(GetCurrentProcess(), &created, &ended, &kernel, &user)) return 0;
    const auto of = [](const FILETIME& t) { return static_cast<double>(static_cast<uint64_t>(t.dwHighDateTime) << 32 | t.dwLowDateTime); };
    return (of(kernel) + of(user)) / 1e4;
#else
    timespec t{};
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
    return static_cast<double>(t.tv_sec) * 1e3 + static_cast<double>(t.tv_nsec) / 1e6;
#endif
}

void test_parse_errors(const Env& env) {
    struct Case {
        const char* text;
        const char* want;   // a part of the error
    };
    const Case cases[] = {
        {"root ::= foo", "line 1, column 10: undefined rule 'foo'"},
        {"rot ::= \"a\"", "no rule 'root'"},
        {"root ::= root \"a\" | \"b\"", "recurses on the left (root -> root)"},
        {"root ::= a\na ::= b? c\nb ::= \"x\"\nc ::= a \"y\" | \"z\"", "recurses on the left"},
        {"root ::= \"abc", "line 1, column 10: unterminated string"},
        {"root ::= [a-", "unterminated character class"},
        {"root ::= (\"a\"", "'(' without ')'"},
        {"root ::= \"a\" )", "')' without '('"},
        {"root ::= <[1000]>", "is not a special token"},
        {"root ::= <[11]", "expected ']>'"},
        {"root ::= \"\\q\"", "unknown escape '\\q'"},
        {"root ::= \"\\u12\"", "expected 4 hex digits"},
        {"root ::= \"\\uD800\"", "surrogate"},
        {"root ::= \"a\"{3,2}", "maximum is below the minimum"},
        {"root ::= \"a\"{2", "expected '}'"},
        {"root ::= \"a\"\nroot ::= \"b\"", "line 2, column 1: rule 'root' is defined twice"},
        {"root ::= x\nx ::= \"a\" x", "matches no text"},
        {"root ::= [z-a]", "range end"},
        {"root ::= b\n  | b\nb ::= c", "line 3, column 7: undefined rule 'c'"},
        {"root ::= \"a\" ! \"b\"", "line 1, column 14: unexpected '!'"},
        {"  ::= \"a\"", "expected a rule name"},
        {"root = \"a\"", "expected '::='"},
        {"root ::= []", "matches no text"},
        // state loops: markers only at a state rule's alternatives' ends, state rules never called, every state with a
        // round and a way out
        {"root ::= @{0,3} s\ns ::= \"a\" @s \"b\" | \"\"", "a round's marker '@' stands only at the end"},
        {"root ::= \"a\" @root", "'root' cannot be a state rule"},
        {"root ::= s \"x\" @{1,2} s\ns ::= \"a\" @s | \"\"", "is a state rule"},
        {"root ::= @{1,2} s\ns ::= \"a\" @s", "has no way out"},
        {"root ::= @{1,2} s\ns ::= \"a\" @t | \"\"\nt ::= \"b\"", "has no round"},
        {"root ::= @{1,2} s\ns ::= \"a\"? @s | \"\"", "a round may read nothing"},
        {"root ::= @{1,2} s\ns ::= @s | \"\"", "a round reads nothing"},
        {"root ::= @{1,2} nope", "undefined rule 'nope'"},
        {"root ::= x\nx ::= \"a\" @x | \"b\"", "'x' is a state rule"},
        {"root ::= y\ny ::= \"b\" @s\ns ::= \"a\" @s | \"\"", "line 2, column 11: a round's marker '@' stands only"},
        // short bounds are copied out (long ones are counted loops, below)
        {"root ::= (((((((\"a\"{7}){7}){7}){7}){7}){7}){7})", "grammar too large"},
    };
    int ok = 0;
    for (const Case& c : cases) {
        std::string err;
        const auto p = compile_gbnf(c.text, *env.index, err);
        const bool good = p == nullptr && err.find(c.want) != std::string::npos;
        ok += good;
        expect(good, "parse error for [%s]: got \"%s\", want \"%s\"", c.text, err.c_str(), c.want);
    }
    // valid odds and ends: comments, empty alternatives, nested groups, repetition forms, escapes, multi-line rules
    const char* fine[] = {
        "root ::= \"a\" # comment\n  ( \"b\" | ) \"c\"{2} \"d\"{1,} \"e\"{0,2} [\\]\\[\\-^] . <[11]>",
        "root ::= x\nx ::= \"\\x41\\u00e9\\U0001F600\\n\\t\\r\\\\\\\"\"",
        "root ::=\n  \"a\"\n  | \"b\"\nother ::= \"c\"",
        "root ::= (((\"a\")))* \"b\"",
        // counted loops: a frame with the count, not a copy per place
        "root ::= \"a\"{90000}",
        "root ::= (\"a\"{1000}){1000}",
        "root ::= ((\"a\"{1000}){1000}){1000}",
        // state loops: of any bound, nested in a group, zero rounds, more rounds after the count stops
        "root ::= @{0,90000} s \"!\"\ns ::= ( \"a\" @s | \"b\" @t ) | \"\"\nt ::= \"c\" @s | \"d\"",
        "root ::= ( @{2,5} s )* @{0,0} s @{7,} s\ns ::= [a-z] @s | \"\"",
    };
    for (const char* f : fine) {
        std::string err;
        const auto p = compile_gbnf(f, *env.index, err);
        ok += p != nullptr;
        expect(p != nullptr, "valid grammar refused: [%s]: %s", f, err.c_str());
    }
    // two hundred strings, each followed by other text: as many different walks over most of the vocabulary, about
    // 100M trie steps; held to 20M (compile_gbnf's limit, 2000M, is the same code)
    {
        std::string many = "root ::=";
        for (int i = 0; i < 200; ++i) many += " \"\\\"\" [^\"]* \"\\\"" + std::to_string(i) + "\"";
        gbnf::Ast ast;
        gbnf::Machine m;
        gbnf::Masks k;
        std::string err;
        const bool built = gbnf::parse(many, gbnf::ParseLimits{}, ast, err) && gbnf::build_machine(ast, many, gbnf::BuildOptions{}, m, err);
        const bool good = built && !gbnf::build_masks(m, *gbnf::vocab_trie(*env.index), 0, 20000000, k, err) &&
                          err.find("grammar too expensive") != std::string::npos;
        ok += good;
        expect(good, "200 strings: got \"%s\", want \"grammar too expensive\"", err.c_str());
    }
    // 5,000 strings compile within the limits: 1361M of the 2000M steps, and about 1 of the 1.5 s. compile_gbnf goes by
    // the wall clock, which another program can use up; so its two stages run here with its work limits and a far
    // deadline, and the time that counts is the processor time this program used, per thread
    {
        std::string many = "root ::=";
        for (int i = 0; i < 5000; ++i) many += " \"\\\"\" [^\"]* \"\\\"" + std::to_string(i) + "\"";
        std::string err;
        {
            const gbnf::BuildOptions limits;
            const auto far_off = gbnf::deadline_in(60000);
            gbnf::Budget machine_work(limits.max_machine_work, far_off), steps(limits.max_walk_cost, far_off);
            gbnf::Ast ast;
            gbnf::Machine m;
            gbnf::Masks k;
            const std::shared_ptr<const gbnf::VocabTrie> trie = gbnf::vocab_trie(*env.index);
            const auto t0 = std::chrono::steady_clock::now();
            const double c0 = cpu_ms();
            const bool built = gbnf::parse(many, gbnf::ParseLimits{}, ast, err) && gbnf::build_machine(ast, many, limits, m, err, &machine_work);
            const double c1 = cpu_ms();
            const bool walked = built && gbnf::build_masks(m, *trie, 0, limits.max_walk_cost, k, err, gbnf::kGroupFrom, &steps);
            const double own = c1 - c0 + (cpu_ms() - c1) / std::max(1, k.threads);
            const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const bool good = walked && own < limits.max_ms;
            ok += good;
            expect(good, "5000 strings: %s, %.0f ms of its own on %d threads (limit %.0f), \"%s\"", walked ? "compiled" : "refused", own,
                   k.threads, limits.max_ms, err.c_str());
            std::printf("5,000 strings: %.0fM steps, %.0f ms of its own on %d threads, %.0f ms by the clock\n",
                        static_cast<double>(steps.spent()) / 1e6, own, k.threads, wall);
        }

        // Half as many whose strings can also be read another way: 1900M steps, but 4.7 s of them on a quiet machine, three
        // times the time limit. Refused by the clock, soon after it
        std::string slow = "root ::=";
        for (int i = 0; i < 2500; ++i) slow += " \"\\\"\" ( [^\"]* | s ) \"\\\"" + std::to_string(i) + "\"";
        slow += "\ns ::= [^\"]*";
        err.clear();
        const auto ts = std::chrono::steady_clock::now();
        CompileStats sts;
        const bool taken = compile_gbnf(slow, *env.index, err, &sts) != nullptr;
        const double slow_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count();
        const bool refused = !taken && err.find("compiling it took too long") != std::string::npos && slow_ms < 2500;
        ok += refused;
        expect(refused, "2500 strings of two readings: %s after %.0f ms: \"%s\", want \"took too long\" within 2.5 s",
               taken ? "compiled" : "refused", slow_ms, err.c_str());
        std::printf("2,500 strings of two readings: %s after %.0f ms\n", taken ? "compiled" : "refused", slow_ms);

        // and with 20 ms to go
        gbnf::Ast ast;
        gbnf::Machine m;
        gbnf::Masks k;
        std::string late;
        const bool built = gbnf::parse(many, gbnf::ParseLimits{}, ast, late) && gbnf::build_machine(ast, many, gbnf::BuildOptions{}, m, late);
        gbnf::Budget budget(gbnf::BuildOptions{}.max_walk_cost, gbnf::deadline_in(20));
        const auto t1 = std::chrono::steady_clock::now();
        const bool done = built && gbnf::build_masks(m, *gbnf::vocab_trie(*env.index), 0, 0, k, late, gbnf::kGroupFrom, &budget);
        const double over = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        const bool stopped = built && !done && budget.out_of_time() && over < 1000;
        ok += stopped;
        expect(stopped, "5000 strings with 20 ms to go: done %d, out of time %d, \"%s\" after %.0f ms", done, budget.out_of_time(),
               late.c_str(), over);
    }
    std::printf("parse: %d of %zu error and edge cases right\n", ok, std::size(cases) + std::size(fine) + 4);
}

// ---- recognition ------------------------------------------------------------------------------------------------

struct Doc {
    const char* text;
    bool valid;
};

void check_docs(const Env& env, const char* name, const char* grammar, const std::vector<Doc>& docs, bool with_end = true) {
    const auto p = compile(env, grammar, name);
    if (!p) return;
    gbnf::Ast ast;
    std::string err;
    gbnf::parse(grammar, gbnf::ParseLimits{}, ast, err);
    RefMatcher ref(ast);
    int good = 0;
    for (const Doc& d : docs) {
        for (int mode = 0; mode < 2; ++mode) {   // the tokenizer's tokens, then one token per byte
            std::vector<int32_t> ids = mode == 0 ? enc(env, d.text) : by_bytes(env, d.text);
            if (with_end) ids.push_back(env.im_end);
            auto s = p->start();
            const int at = feed(*s, ids);
            bool rdone = false;
            const int rat = ref_feed(ref, env, ids, &rdone);
            bool ok = at == rat;
            if (d.valid) ok = ok && at < 0 && s->done() && rdone;
            else ok = ok && (at >= 0 || !s->done());
            good += ok;
            expect(ok, "%s: \"%s\" (%s): engine stops at %d (done %d), reference at %d, want %s", name, d.text,
                   mode ? "bytes" : "tokens", at, at < 0 ? s->done() : 0, rat, d.valid ? "a match" : "no match");
            // every prefix of a valid text is a viable prefix: no token was refused before the end
        }
    }
    std::printf("recognition %-8s %d of %zu texts right (tokens and bytes)\n", name, good, docs.size() * 2);
}

void test_recognition(const Env& env) {
    check_docs(env, "json", kJson,
               {
                   {R"({"a": 1, "b": [true, false, null], "c": {"d": "e\u00e9\n"}, "f": -1.5e+10})", true},
                   {R"([])", true},
                   {R"("str")", true},
                   {"  {  }  ", true},
                   {R"([[[[[[[[1]]]]]]]])", true},
                   {R"({"k": "日本語 🎉 ü"})", true},
                   {R"({"a":{"b":{"c":{"d":[{"e":[0,1,2.5,-0.0e-3]}]}}}})", true},
                   {"{\n  \"x\": \"\\\"quoted\\\" \\\\ \\/\",\n  \"y\": []\n}", true},
                   {R"({"a" 1})", false},
                   {R"([1,])", false},
                   {R"({"a":01})", false},
                   {"\"\x01\"", false},
                   {R"(tru)", false},
                   {R"({"a":1}})", false},
                   {R"("\x")", false},
               });
    check_docs(env, "schema", kSchema,
               {
                   {R"({"name": "Ada", "age": 36, "kind": "person", "tags": ["a", "b"], "address": {"street": "Main 1", "zip": 12345}, "tree": {"id": 1, "kids": [{"id": 2, "kids": []}, {"id": 3, "kids": [{"id": 4, "kids": []}]}]}})", true},
                   {"{\n  \"name\": \"Bo\",\n  \"age\": -5,\n  \"kind\": \"robot\",\n  \"tags\": [],\n  \"address\": {\n    \"street\": \"x\",\n    \"zip\": 0,\n    \"city\": \"Y\"\n  },\n  \"tree\": {\"id\": 0, \"kids\": []}\n}", true},
                   {R"({"name": "Ada", "age": 36, "kind": "alien", "tags": [], "address": {"street": "", "zip": 1}, "tree": {"id": 1, "kids": []}})", false},
                   {R"({"name": "Ada", "kind": "person"})", false},
                   {R"({"name": "Ada", "age": 36.5})", false},
                   {R"({"name": "Ada", "age": 012})", false},
               });
    check_docs(env, "utf8", kUtf8,
               {
                   {"héllo αβγ 日本 😀 Ä.", true},
                   {"héllo ω 中文 🙏 !.", true},
                   {"héllo αβγ 日本 😀 a.", false},
                   {"héllo α 日 😀 Ä.", false},
                   {"héllo Ωβγ 日本 😀 Ä.", false},
                   {"héllo αβγ 日本 🚀 Ä.", false},
               });
    check_docs(env, "list", kList,
               {
                   {"a,(b, c),d", true},
                   {"(((x)))", true},
                   {"1.5,2.,(3, (4,5))", true},
                   {"a,,b", false},
                   {"(a", false},
               });
    // special tokens: written by id they match <[ID]>; their text spelled as bytes does not, and vice versa
    {
        const auto p = compile(env, kTool, "tool");
        if (p) {
            std::vector<int32_t> ids{env.call_open};
            for (const int32_t x : enc(env, "\n<function=get_weather>\n<parameter=city>\nBerlin, \"DE\"\n</parameter>\n</function>\n"))
                ids.push_back(x);
            ids.push_back(env.call_close);
            ids.push_back(env.im_end);
            auto s = p->start();
            const int at = feed(*s, ids);
            expect(at < 0 && s->done(), "tool call by special ids: stops at %d, done %d", at, s->done());
            // the text "<tool_call>" spelled out instead of the special token
            auto s2 = p->start();
            const int at2 = feed(*s2, enc(env, "<tool_call>\n<function=search>"));
            expect(at2 == 0, "tool call spelled as text: stops at %d, want 0", at2);
            std::vector<uint32_t> bits;
            std::vector<int32_t> list;
            auto s3 = p->start();
            const int n = s3->fill(bits, list, 100);
            expect(n == 1 && list[0] == env.call_open, "tool grammar's first fill: %d ids (first %d)", n, n > 0 ? list[0] : -1);
        }
        const auto q = compile(env, kBounded, "bounded");
        if (q) {
            auto s = q->start();
            expect(feed(*s, enc(env, "\"hi\" <tool_call>")) < 0, "'<tool_call>' spelled as text is matched by text");
            expect(s->accept(env.im_end) && s->done(), "bounded string then <|im_end|>");
            auto s2 = q->start();
            std::vector<int32_t> ids = enc(env, "\"hi\" ");
            ids.push_back(env.call_open);
            expect(feed(*s2, ids) == static_cast<int>(ids.size()) - 1, "the special token <tool_call> does not match its text");
            auto s3 = q->start();
            const std::string longs = "\"" + std::string(40, 'x') + "\"";
            expect(feed(*s3, by_bytes(env, longs)) < 0, "40 characters fit the bound");
            auto s4 = q->start();
            const std::string over = "\"" + std::string(41, 'x') + "\"";
            expect(feed(*s4, by_bytes(env, over)) == 41, "the 41st character is refused");
        }
    }
    // a token that splits a code point: the halves are allowed exactly where the whole character could stand
    {
        const auto p = compile(env, R"G(root ::= "x" [é-ë] "y" <[11]>)G", "split");
        if (p) {
            auto s = p->start();
            std::vector<uint32_t> bits;
            std::vector<int32_t> list;
            expect(s->accept(env.byte_id['x']), "split: x");
            const int n = s->fill(bits, list, 4096);
            const bool lead = std::find(list.begin(), list.end(), env.byte_id[0xC3]) != list.end();
            const bool bad = std::find(list.begin(), list.end(), env.byte_id[0xC4]) != list.end();
            expect(n > 0 && lead && !bad, "split: the lead byte C3 is allowed, C4 is not (%d ids)", n);
            expect(s->accept(env.byte_id[0xC3]), "split: C3 accepted");
            const int n2 = s->fill(bits, list, 4096);
            const bool cont = std::find(list.begin(), list.end(), env.byte_id[0xA9]) != list.end();
            const bool cont2 = std::find(list.begin(), list.end(), env.byte_id[0xAC]) != list.end();
            expect(n2 >= 3 && cont && !cont2, "split: after C3 the continuations A9..AB, not AC (%d ids)", n2);
            expect(!s->accept(env.byte_id[0xA8]), "split: C3 A8 (è) refused");
            expect(s->accept(env.byte_id[0xAA]) && s->accept(env.byte_id['y']) && s->accept(env.im_end) && s->done(),
                   "split: ê by halves, then y");
        }
    }
    // \xHH is the code point U+00HH (its UTF-8 bytes), as \u00HH; never the raw byte HH. In strings and in classes.
    {
        const auto p = compile(env, R"G(root ::= "\xE9" [\xEA-\xEF] "\x41" <[11]>)G", "hex");
        if (p) {
            auto raw = p->start();
            expect(!raw->accept(env.byte_id[0xE9]), "hex: \\xE9 does not match the raw byte E9");
            auto s = p->start();
            const bool ok = s->accept(env.byte_id[0xC3]) && s->accept(env.byte_id[0xA9]) &&   // é = C3 A9
                            s->accept(env.byte_id[0xC3]) && !s->accept(env.byte_id[0xA9]) &&  // é is not in EA-EF
                            s->accept(env.byte_id[0xAB]) && s->accept(env.byte_id['A']) && s->accept(env.im_end) &&
                            s->done();
            expect(ok, "hex: \\xE9 is C3 A9, [\\xEA-\\xEF] holds ë (C3 AB), \\x41 is A");
        }
    }
}

// ---- fill against the reference ---------------------------------------------------------------------------------

struct WalkStats {
    std::atomic<long long> states{0}, bits{0}, lists{0}, rollbacks{0}, refused{0};
};

void walk_grammar(const Env& env, const char* name, const std::string& grammar, int walks, int steps, int threads,
                  WalkStats& ws) {
    const auto p = compile(env, grammar, name);
    if (!p) return;
    gbnf::Ast ast;
    std::string err;
    gbnf::parse(grammar, gbnf::ParseLimits{}, ast, err);
    std::atomic<int> next{0};
    auto run = [&](int tid) {
        RefMatcher ref(ast);
        std::vector<uint32_t> eb, eb2, rb;
        std::vector<int32_t> list, allowed, scratch;
        for (int w; (w = next.fetch_add(1)) < walks;) {
            std::mt19937_64 rng(0x9E3779B9u * static_cast<uint64_t>(w + 1) ^ std::hash<std::string>{}(name));
            auto s = p->start();
            RefMatcher::Set rs = ref.start();
            std::vector<int32_t> path;
            for (int step = 0; step < steps; ++step) {
                // the reference's mask, the engine's in bit mode and in list mode
                ref.mask(rs, *env.index, rb);
                engine_mask(*s, eb, scratch);
                ws.states.fetch_add(1, std::memory_order_relaxed);
                const bool same = eb == rb;
                if (!expect(same, "%s walk %d step %d: engine allows %d ids, reference %d", name, w, step, popcount(eb), popcount(rb))) {
                    int shown = 0;
                    for (int id = 0; id < kVocab && shown < 6; ++id) {
                        const bool e = eb[static_cast<size_t>(id) >> 5] >> (id & 31) & 1u, r = rb[static_cast<size_t>(id) >> 5] >> (id & 31) & 1u;
                        if (e != r) {
                            std::lock_guard<std::mutex> lock(g_print);
                            const std::string_view tb = env.tok.token_bytes(id);
                            std::printf("    id %d [%.*s] engine %d reference %d\n", id, static_cast<int>(tb.size()), tb.data(), e, r);
                            ++shown;
                        }
                    }
                    break;
                }
                ws.bits.fetch_add(1, std::memory_order_relaxed);
                const int count = popcount(rb);
                eb2.assign(static_cast<size_t>(kMaskWords), 0u);
                const int n = s->fill(eb2, list, kVocab);
                bool lok = n == count && std::is_sorted(list.begin(), list.end());
                if (lok && n > 0) {
                    for (const int32_t id : list) lok = lok && (rb[static_cast<size_t>(id) >> 5] >> (id & 31) & 1u);
                    lok = lok && std::adjacent_find(list.begin(), list.end()) == list.end();
                }
                expect(lok, "%s walk %d step %d: list mode gives %d ids, want %d ascending", name, w, step, n, count);
                const int n2 = s->fill(eb2, list, 2048);
                expect(count > 2048 ? (n2 == -1 && eb2 == rb) : n2 == count, "%s walk %d step %d: cap 2048 gives %d for %d ids",
                       name, w, step, n2, count);
                ws.lists.fetch_add(1, std::memory_order_relaxed);
                expect(s->done() == ref.done(rs), "%s walk %d step %d: done %d, reference %d", name, w, step, s->done(),
                       ref.done(rs));
                if (count == 0) break;
                allowed.clear();
                for (int id = 0; id < kVocab; ++id)
                    if (rb[static_cast<size_t>(id) >> 5] >> (id & 31) & 1u) allowed.push_back(id);
                // a refused token leaves the state as it was
                for (int tries = 0; tries < 40; ++tries) {
                    const int32_t bad = static_cast<int32_t>(rng() % kVocab);
                    if (rb[static_cast<size_t>(bad) >> 5] >> (bad & 31) & 1u) continue;
                    const bool acc = s->accept(bad);
                    expect(!acc, "%s: accept(%d) of a refused id returned true", name, bad);
                    if (acc) break;
                    engine_mask(*s, eb2, scratch);
                    expect(eb2 == rb, "%s: a refused id changed the state", name);
                    ws.refused.fetch_add(1, std::memory_order_relaxed);
                    break;
                }
                auto pick = [&](const std::vector<int32_t>& from) {
                    // half the time a short token, so that the walk moves through the structure
                    if (rng() % 2) {
                        std::vector<int32_t> shortl;
                        for (const int32_t id : from)
                            if (env.tok.is_special(id) || env.tok.token_bytes(id).size() <= 2) shortl.push_back(id);
                        if (!shortl.empty()) return shortl[rng() % shortl.size()];
                    }
                    return from[rng() % from.size()];
                };
                // now and then: k tokens ahead, back again, the same masks
                if (rng() % 8 == 0) {
                    const int k = rng() % 16 == 0 ? 1 + static_cast<int>(rng() % kMaxRollback) : 1 + static_cast<int>(rng() % 8);
                    std::vector<std::vector<uint32_t>> saved{eb};
                    int took = 0;
                    std::vector<uint32_t> cur;
                    std::vector<int32_t> al;
                    for (int j = 0; j < k; ++j) {
                        engine_mask(*s, cur, scratch);
                        al.clear();
                        for (int id = 0; id < kVocab; ++id)
                            if (cur[static_cast<size_t>(id) >> 5] >> (id & 31) & 1u) al.push_back(id);
                        if (al.empty()) break;
                        if (!s->accept(pick(al))) break;
                        ++took;
                        engine_mask(*s, cur, scratch);
                        saved.push_back(cur);
                    }
                    if (took > 1) {
                        const int j = 1 + static_cast<int>(rng() % static_cast<uint64_t>(took - 1));
                        s->rollback(j);
                        engine_mask(*s, cur, scratch);
                        expect(cur == saved[static_cast<size_t>(took - j)], "%s: rollback %d of %d differs", name, j, took);
                        s->rollback(took - j);
                    } else {
                        s->rollback(took);
                    }
                    engine_mask(*s, cur, scratch);
                    expect(cur == eb, "%s: accept %d, rollback %d: the mask differs", name, took, took);
                    ws.rollbacks.fetch_add(1, std::memory_order_relaxed);
                }
                const int32_t id = pick(allowed);
                const bool acc = s->accept(id);
                expect(acc, "%s walk %d step %d: accept(%d) of an allowed id refused", name, w, step, id);
                if (!acc) break;
                rs = ref.step_token(rs, id, env.tok);
                path.push_back(id);
                if (s->done()) {
                    expect(ref.done(rs), "%s: engine done, reference not", name);
                    break;
                }
            }
        }
        (void)tid;
    };
    std::vector<std::thread> pool;
    for (int t = 1; t < threads; ++t) pool.emplace_back(run, t);
    run(0);
    for (std::thread& t : pool) t.join();
}

void test_masks(const Env& env) {
    const double t0 = now_s();
    int hw = static_cast<int>(std::thread::hardware_concurrency());
    const int threads = std::max(1, std::min(hw, 16));
    struct G {
        const char* name;
        std::string text;
        int walks, steps;
    };
    const G gs[] = {
        {"json", kJson, 48, 40},  {"schema", kSchema, 48, 60}, {"utf8", kUtf8, 24, 30},
        {"tool", kTool, 32, 40},  {"list", kList, 32, 40},     {"bounded", kBounded, 24, 50},
        {"big", big_schema(12), 32, 50}, {"tail", kTail, 32, 40},   {"long", kLong, 16, 60},
        {"states", kStates, 48, 40},     {"nested", kNested, 32, 60},
    };
    WalkStats total;
    for (const G& g : gs) {
        WalkStats ws;
        const double t1 = now_s();
        walk_grammar(env, g.name, g.text, g.walks, g.steps, threads, ws);
        std::printf("masks %-8s %4lld states equal to the reference (bits and lists), %3lld rollback runs, %4lld refused ids, %.1f s\n",
                    g.name, ws.bits.load(), ws.rollbacks.load(), ws.refused.load(), now_s() - t1);
        total.bits += ws.bits.load();
    }
    // one walk per group gives every node the mask its own walk gives (the walks themselves are checked above)
    {
        const double t1 = now_s();
        const gbnf::VocabTrie& trie = *gbnf::vocab_trie(*env.index);
        int grammars = 0, nodes = 0, walks_all = 0, walks_grouped = 0;
        // the ids a mask allows, whatever form it is stored in (a near-copy's form depends on the order of the masks)
        auto ids_of = [&](const gbnf::Masks& k, const gbnf::NodeMask& x) {
            std::vector<uint32_t> b(static_cast<size_t>(kMaskWords), 0u);
            auto put = [&](const gbnf::NodeMask& y, auto&& self) -> void {
                const uint32_t* d = k.pool.data() + y.off;
                switch (y.kind) {
                    case gbnf::NodeMask::kBits: std::copy(d, d + kMaskWords, b.begin()); break;
                    case gbnf::NodeMask::kAccept:
                        for (uint32_t i = 0; i < y.len; ++i) b[d[i] >> 5] |= 1u << (d[i] & 31);
                        break;
                    case gbnf::NodeMask::kReject:
                        for (int32_t id = trie.first_byte; id < trie.vocab; ++id) b[static_cast<size_t>(id) >> 5] |= 1u << (id & 31);
                        for (uint32_t i = 0; i < y.len; ++i) b[d[i] >> 5] &= ~(1u << (d[i] & 31));
                        break;
                    case gbnf::NodeMask::kDelta:
                        self(k.masks[static_cast<size_t>(y.base)], self);
                        for (uint32_t i = 0; i < y.len; ++i) b[d[i] >> 5] ^= 1u << (d[i] & 31);
                        break;
                }
            };
            put(x, put);
            return b;
        };
        auto same_mask = [&](const gbnf::Masks& a, int32_t ia, const gbnf::Masks& b, int32_t ib) {
            if (ia < 0 || ib < 0) return ia == ib;
            const gbnf::NodeMask& x = a.masks[static_cast<size_t>(ia)];
            const gbnf::NodeMask& y = b.masks[static_cast<size_t>(ib)];
            auto ups = [](const gbnf::Masks& k, const gbnf::NodeMask& z) {
                std::vector<uint32_t> u;
                for (uint32_t g = 1; g <= z.up_max; ++g) k.up_ids(z, g, [&](int32_t id) { u.push_back(g << 24 | static_cast<uint32_t>(id)); });
                return u;
            };
            return x.count == y.count && x.unc_len == y.unc_len && x.up_len == y.up_len && ids_of(a, x) == ids_of(b, y) &&
                   std::equal(a.unc.begin() + x.unc_off, a.unc.begin() + x.unc_off + x.unc_len, b.unc.begin() + y.unc_off) &&
                   ups(a, x) == ups(b, y);
        };
        for (const G& g : gs) {
            gbnf::Ast ast;
            gbnf::Machine m;
            gbnf::Masks plain, grouped;
            std::string err;
            if (!gbnf::parse(g.text, gbnf::ParseLimits{}, ast, err) || !gbnf::build_machine(ast, g.text, gbnf::BuildOptions{}, m, err))
                continue;
            const uint64_t lim = gbnf::BuildOptions{}.max_walk_cost;
            if (!gbnf::build_masks(m, trie, 0, lim, plain, err, ~uint64_t{0}) || !gbnf::build_masks(m, trie, 0, lim, grouped, err, 0))
                continue;
            int bad = 0;
            for (int32_t n = 0; n < m.nodes; ++n)
                bad += !same_mask(plain, plain.of[static_cast<size_t>(n)], grouped, grouped.of[static_cast<size_t>(n)]);
            expect(bad == 0, "groups %s: %d nodes get another mask than their own walk gives", g.name, bad);
            ++grammars, nodes += m.nodes, walks_all += plain.walks, walks_grouped += grouped.walks;
        }
        std::printf("masks by group: %d grammars, %d nodes, %d walks instead of %d, every node's mask the same, %.1f s\n",
                    grammars, nodes, walks_grouped, walks_all, now_s() - t1);
    }
    // the long bound place by place, across the line where the shared mask ends (128 characters before the bound):
    // after k characters of 'x' or of 'é', and in the middle of an 'é'
    {
        const double t1 = now_s();
        const auto p = compile(env, kLong, "long");
        gbnf::Ast ast;
        std::string err;
        gbnf::parse(kLong, gbnf::ParseLimits{}, ast, err);
        RefMatcher ref(ast);
        std::vector<uint32_t> eb, rb;
        std::vector<int32_t> scratch;
        int states = 0;
        for (const int k : {0, 1, 70, 71, 72, 73, 74, 127, 128, 129, 198, 199, 200}) {
            if (!p) break;
            for (const int form : {0, 1, 2}) {   // k times x, k times é, k times é and the lead byte of one more
                if (form == 2 && k == 200) continue;   // no 201st character
                std::string text = "\"";
                for (int i = 0; i < k; ++i) text += form == 0 ? "x" : "\xC3\xA9";
                if (form == 2) text += '\xC3';
                const std::vector<int32_t> ids = by_bytes(env, text);
                auto s = p->start();
                RefMatcher::Set rs = ref.start();
                const bool fed = feed(*s, ids) < 0;
                for (const int32_t id : ids) rs = ref.step_token(rs, id, env.tok);
                if (!expect(fed && !rs.empty(), "long: %zu bytes of text refused", text.size())) continue;
                ref.mask(rs, *env.index, rb);
                engine_mask(*s, eb, scratch);
                ++states;
                expect(eb == rb, "long after %d characters (form %d): engine allows %d ids, reference %d", k, form, popcount(eb),
                       popcount(rb));
            }
        }
        std::printf("masks long by place: %d states equal to the reference, %.1f s\n", states, now_s() - t1);
    }
    std::printf("masks: %lld states over all %d ids, %d threads, %.1f s\n", total.bits.load(), kVocab, threads, now_s() - t0);
}

// ---- speed ------------------------------------------------------------------------------------------------------

struct Times {
    std::vector<double> us;
    void add(double v) { us.push_back(v); }
    double pct(double q) {
        if (us.empty()) return 0;
        std::sort(us.begin(), us.end());
        return us[std::min(us.size() - 1, static_cast<size_t>(q * static_cast<double>(us.size())))];
    }
};

const gbnf::Compiled& internals(const Program& p) { return static_cast<const gbnf::Compiled&>(p); }

void speed_path(const Env& env, const char* name, const std::shared_ptr<const Program>& p, const std::vector<std::string>& docs) {
    Times warm, cold, acc, rb1, rb8, rb160;
    std::vector<uint32_t> bits(static_cast<size_t>(kMaskWords));
    std::vector<int32_t> list;
    list.reserve(4096);
    size_t tokens = 0;
    for (const std::string& doc : docs) {
        std::vector<int32_t> ids = enc(env, doc);
        ids.push_back(env.im_end);
        tokens += ids.size();
        // warm: one State along the text, as the engine walks it (a fill per row, the cache of recent fills on)
        auto s = p->start();
        for (const int32_t id : ids) {
            double t0 = now_s();
            const int n = s->fill(bits, list, 2048);
            warm.add((now_s() - t0) * 1e6);
            expect(n != 0, "%s: fill gives no ids before the end", name);
            t0 = now_s();
            const bool ok = s->accept(id);
            acc.add((now_s() - t0) * 1e6);
            if (!expect(ok, "%s: the speed text is refused", name)) break;
        }
        // cold: the first fill of a fresh State at every place of the text (no cached fill to reuse)
        // (best of 3: the machine may be shared; a preempted fill says nothing about the code)
        for (size_t at = 0; at < ids.size(); ++at) {
            double best = 1e30;
            for (int rep = 0; rep < 3; ++rep) {
                auto c = p->start();
                for (size_t i = 0; i < at; ++i) c->accept(ids[i]);
                const double t0 = now_s();
                c->fill(bits, list, 2048);
                best = std::min(best, (now_s() - t0) * 1e6);
            }
            cold.add(best);
        }
        // rollback: take 1, 8 or 160 tokens back and walk forward again
        auto r = p->start();
        for (size_t i = 0; i < ids.size(); ++i) {
            r->accept(ids[i]);
            for (const int k : {1, 8, 160}) {
                if (static_cast<size_t>(k) > i + 1) continue;
                const double t0 = now_s();
                r->rollback(k);
                const double dt = (now_s() - t0) * 1e6;
                (k == 1 ? rb1 : k == 8 ? rb8 : rb160).add(dt);
                for (size_t j = i + 1 - static_cast<size_t>(k); j <= i; ++j) r->accept(ids[j]);
            }
        }
    }
    std::printf("speed %-8s %4zu tokens: fill warm median %.1f us p99 %.1f max %.1f | cold median %.1f p99 %.1f max %.1f | "
                "accept median %.2f p99 %.2f | rollback 1/8/160 median %.3f/%.3f/%.3f us\n",
                name, tokens, warm.pct(0.5), warm.pct(0.99), warm.pct(1.0), cold.pct(0.5), cold.pct(0.99), cold.pct(1.0),
                acc.pct(0.5), acc.pct(0.99), rb1.pct(0.5), rb8.pct(0.5), rb160.pct(0.5));
    expect(cold.pct(0.5) < 50 && cold.pct(0.99) < 500, "%s: fill targets (median < 50 us, p99 < 0.5 ms) missed", name);
}

// A random id of `bits` (and of `only`, if given), or -1: counts instead of listing the up to 131,072 ids.
int32_t nth_allowed(const std::vector<uint32_t>& bits, const uint32_t* only, std::mt19937_64& rng) {
    size_t n = 0;
    for (size_t w = 0; w < bits.size(); ++w) n += static_cast<size_t>(std::popcount(only ? bits[w] & only[w] : bits[w]));
    if (n == 0) return -1;
    size_t r = rng() % n;
    for (size_t w = 0; w < bits.size(); ++w) {
        uint32_t x = only ? bits[w] & only[w] : bits[w];
        const size_t c = static_cast<size_t>(std::popcount(x));
        if (r >= c) {
            r -= c;
            continue;
        }
        for (; r > 0; --r) x &= x - 1;
        return static_cast<int32_t>(w * 32 + static_cast<size_t>(std::countr_zero(x)));
    }
    return -1;
}

void test_speed(const Env& env) {
    // Only the one-thread compiles and the fills run held to the fast cores: on Linux new threads inherit the
    // affinity, and the compile's walker threads must spread over all cores.
    const double t_begin = now_s();
    struct G {
        const char* name;
        std::string text;
    };
    const G gs[] = {
        {"json", kJson},     {"schema", kSchema},           {"utf8", kUtf8},           {"tool", kTool},
        {"list", kList},     {"bounded", kBounded},         {"big12", big_schema(12)}, {"big60", big_schema(60)},
        {"tail", kTail},     {"long1000", kLong1000},       {"states", kStates},       {"nested", kNested},
    };
    std::vector<std::shared_ptr<const Program>> progs;
    for (const G& g : gs) {
        CompileStats st, one;
        // what a server pays per new grammar (the vocabulary trie is built once per process): best of 3
        std::shared_ptr<const Program> p;
        st.ms = 1e30;
        for (int rep = 0; rep < 3; ++rep) {
            p = compile(env, g.text, g.name, &one);
            if (one.ms < st.ms) st = one;
        }
        progs.push_back(p);
        if (!p) continue;
        const gbnf::Compiled& c = internals(*p);
        std::printf("compile %-8s %6.1f ms, %4d rules, %5d nodes, %3d byte classes, %5d walks on %2d threads, %4zu masks, "
                    "%4zu stack-dependent at most, %7.1f KB\n",
                    g.name, st.ms, st.rules, st.states, c.m.ncls, c.masks.walks, c.masks.threads, c.masks.masks.size(),
                    c.masks.unc_max, static_cast<double>(st.bytes) / 1024.0);
        std::printf("        %8.1f M trie steps (%.1f M estimated), %7.1f K closures, walks %.1f ms summed, slowest %.1f ms (node %d of rule %s)\n",
                    static_cast<double>(c.masks.steps) / 1e6, static_cast<double>(c.masks.cost) / 1e6,
                    static_cast<double>(c.masks.expands) / 1e3, c.masks.walk_us / 1e3,
                    c.masks.walk_us_max / 1e3, c.masks.slowest,
                    c.masks.slowest >= 0 ? c.m.rule_name[static_cast<size_t>(c.m.rule_of[static_cast<size_t>(c.masks.slowest)])].c_str() : "-");
        // the same work on this one thread (on a fast core), best of 5: what the code costs, however busy the machine is
        double one_ms = 1e30;
        Pin pin;
        for (int rep = 0; rep < 5; ++rep) {
            const double t0 = now_s();
            gbnf::Ast ast;
            std::string err;
            gbnf::ParseLimits lim;
            gbnf::parse(g.text, lim, ast, err);
            gbnf::Machine m;
            gbnf::build_machine(ast, g.text, gbnf::BuildOptions{}, m, err);
            gbnf::Masks k;
            gbnf::build_masks(m, *gbnf::vocab_trie(*env.index), 1, gbnf::BuildOptions{}.max_walk_cost, k, err);
            one_ms = std::min(one_ms, (now_s() - t0) * 1000);
        }
        std::printf("        one thread %.1f ms (%.1f ns per trie step)\n", one_ms,
                    c.masks.steps ? one_ms * 1e6 / static_cast<double>(c.masks.steps) : 0.0);
        // The target holds for the realistic grammars. A bounded repetition of a large class is the known expensive
        // case: one walk over most of the vocabulary per place within 128 characters of the bound (reported, not held
        // to the target).
        if (std::strcmp(g.name, "bounded") == 0 || std::strcmp(g.name, "long1000") == 0) {
            if (st.ms >= 100)
                std::printf("        %s: %.1f ms, over the 100 ms target (one walk per place near the bound)\n", g.name, st.ms);
        } else {
            expect(std::min(st.ms, one_ms) < 100, "%s: compile %.1f ms (one thread %.1f), target < 100 ms", g.name, st.ms, one_ms);
        }
    }
    std::vector<std::string> json_docs = {
        R"({"id": 12345, "name": "Nibbler", "tags": ["fast", "local", "qwen"], "nested": {"a": [1, 2, 3.5, -4e2], "b": null, "ok": true}, "text": "The quick brown fox jumps over the lazy dog. Ünïcödé 日本語 ✓"})",
        "{\n  \"files\": [\n    {\"path\": \"src/grammar/gbnf.cpp\", \"lines\": 120, \"changed\": true},\n    {\"path\": \"tests/grammar/gbnf_tests.cpp\", \"lines\": 640, \"changed\": false}\n  ],\n  \"summary\": \"Two files; the engine and its tests.\"\n}",
    };
    std::vector<std::string> schema_docs = {
        R"({"name": "Ada Lovelace", "age": 36, "kind": "person", "tags": ["math", "poetry", "engines"], "address": {"street": "St James's Square 12", "zip": 10001, "city": "London"}, "tree": {"id": 1, "kids": [{"id": 2, "kids": []}, {"id": 3, "kids": [{"id": 4, "kids": []}]}]}})",
    };
    std::string big;
    {
        big = "{";
        for (int i = 0; i < 12; ++i) {
            if (i) big += ", ";
            big += "\"field_" + std::to_string(i) + "\": ";
            switch (i % 5) {
                case 0: big += "\"value number " + std::to_string(i) + " with some words\""; break;
                case 1: big += std::to_string(i * 37); break;
                case 2: big += "true"; break;
                case 3: big += "\"green\""; break;
                case 4: big += "[\"x\", \"yy\", \"zzz\"]"; break;
            }
        }
        big += "}";
    }
    const double t_compiled = now_s();
    Pin pin;
    speed_path(env, "json", progs[0], json_docs);
    speed_path(env, "schema", progs[1], schema_docs);
    speed_path(env, "big12", progs[6], {big});
    const double t_paths = now_s();
    std::vector<uint32_t> short_ids(static_cast<size_t>(kMaskWords));   // special or at most 2 bytes: odd places
    for (int id = 0; id < kVocab; ++id)
        if (env.tok.is_special(id) || env.tok.token_bytes(id).size() <= 2)
            short_ids[static_cast<size_t>(id) >> 5] |= 1u << (id & 31);
    // states random walks reach (odd long tokens, deep nesting, every branch): cold fills, a fresh State per place
    for (const size_t g : {size_t{0}, size_t{1}, size_t{3}, size_t{7}, size_t{8}}) {
        if (!progs[g]) continue;
        Times t;
        std::vector<uint32_t> bits(static_cast<size_t>(kMaskWords));
        std::vector<int32_t> list, path;
        std::mt19937_64 rng(7 + g);
        for (int w = 0; w < 20; ++w) {
            auto s = progs[g]->start();
            path.clear();
            for (int step = 0; step < 50; ++step) {
                double best = 1e30;
                for (int rep = 0; rep < 3; ++rep) {
                    auto c = progs[g]->start();
                    for (const int32_t id : path) c->accept(id);
                    const double t0 = now_s();
                    c->fill(bits, list, 2048);
                    best = std::min(best, (now_s() - t0) * 1e6);
                }
                t.add(best);
                if (s->fill(bits, list, -1) == 0) break;
                int32_t id = rng() % 2 ? nth_allowed(bits, short_ids.data(), rng) : -1;
                if (id < 0) id = nth_allowed(bits, nullptr, rng);
                if (id < 0 || !s->accept(id)) break;
                path.push_back(id);
                if (s->done()) break;
            }
        }
        std::printf("speed %-8s random-walk states (%zu): cold fill median %.1f us p99 %.1f max %.1f\n", gs[g].name, t.us.size(),
                    t.pct(0.5), t.pct(0.99), t.pct(1.0));
        expect(t.pct(0.5) < 50 && t.pct(0.99) < 500, "%s: fill targets on random-walk states missed", gs[g].name);
    }
    std::printf("speed: compiles %.1f s, texts %.1f s, random walks %.1f s\n", t_compiled - t_begin, t_paths - t_compiled,
                now_s() - t_paths);
}

}  // namespace

}  // namespace fp4::grammar::test

int main(int argc, char** argv) {
    using namespace fp4;
    using namespace fp4::grammar::test;
    std::string model = model::dev_model_dir();
    bool sections[4] = {};
    bool any = false;
    const char* names[4] = {"parse", "recognize", "masks", "speed"};
    for (int a = 1; a < argc; ++a) {
        bool known = false;
        for (int s = 0; s < 4; ++s)
            if (std::strcmp(argv[a], names[s]) == 0) sections[s] = known = any = true;
        if (!known) model = argv[a];
    }
    if (!any)
        for (bool& s : sections) s = true;
    const double t0 = now_s();
    Env env;
    std::string error;
    if (!env.tok.load(model, &error)) {
        std::printf("FAIL load %s: %s\n", model.c_str(), error.c_str());
        return 1;
    }
    double t1 = now_s();
    env.index = std::make_unique<chat::TokenIndex>(env.tok);
    const double index_ms = (now_s() - t1) * 1000;
    int singles = 0;
    for (int i = 0; i < env.index->size(); ++i)
        if (env.index->bytes(i).size() == 1) env.byte_id[static_cast<uint8_t>(env.index->bytes(i)[0])] = env.index->id(i), ++singles;
    env.im_end = env.tok.special_id("<|im_end|>");
    env.call_open = env.tok.special_id("<tool_call>");
    env.call_close = env.tok.special_id("</tool_call>");
    expect(singles == 256, "the vocabulary has %d one-byte tokens, want 256", singles);
    expect(env.im_end == 11 && env.call_open == 14 && env.call_close == 15, "special ids %d %d %d", env.im_end,
           env.call_open, env.call_close);
    {
        t1 = now_s();
        std::string err;
        const auto p = grammar::compile_gbnf("root ::= \"x\"", *env.index, err);
        std::printf("tokenizer %s: %d byte tokens; TokenIndex %.0f ms; first compile (builds the vocabulary trie) %.1f ms\n",
                    model.c_str(), env.tok.vocab_size() - env.tok.special_count(), index_ms, (now_s() - t1) * 1000);
    }
    if (sections[0]) test_parse_errors(env);
    if (sections[1]) test_recognition(env);
    if (sections[2]) test_masks(env);
    if (sections[3]) test_speed(env);
    std::printf("%lld checks, %lld failed, %.1f s\n", g_checks.load(), g_fails.load(), now_s() - t0);
    std::printf("%s\n", g_fails.load() == 0 ? "PASS" : "FAIL");
    return g_fails.load() == 0 ? 0 : 1;
}
