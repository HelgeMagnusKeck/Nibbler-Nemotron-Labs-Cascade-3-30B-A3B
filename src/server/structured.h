// structured.h - structured output on the server's side (docs/LEVERS.md 45, src/grammar/README.md): a request's answer
// format (response_format, text.format, output_config.format) and its strict tools read into a plan of what the reply
// may be, the plan written as one GBNF text by src/grammar's writers, and the compiled Programs kept by text in an LRU.
#pragma once

#include <cstddef>
#include <condition_variable>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "src/chat/call_names.h"
#include "src/chat/chat.h"
#include "src/grammar/constraint.h"
#include "src/grammar/gbnf.h"
#include "src/json/json.h"
#include "src/server/engine_api.h"

namespace fp4::server {

// The form the answer must take, read from a chat request's response_format (Messages and Responses bodies arrive
// rewritten: their format sits there in its own flat shape).
struct AnswerFormat {
    enum class Kind : uint8_t { text, json_object, json_schema };
    Kind kind = Kind::text;
    const json::Value* schema = nullptr;   // json_schema (or llama.cpp's json_object with "schema"); null: any object
    bool strict = false;                   // unsupported schema keywords are errors, not left out (SchemaOptions)
    std::string param;                     // the field as the client named it: response_format, text.format, ...
    bool json() const { return kind != Kind::text; }
};

// Reads root["response_format"]: OpenAI's {"type": "json_schema", "json_schema": {name, schema, strict, description}},
// the flat {"type": "json_schema", name, schema, strict} of Responses and Messages, {"type": "json_object"} (with
// llama.cpp's optional "schema"), {"type": "text"}. `param` names the field in errors; `strict_default` is the strict
// a format without one gets. False with a sentence for an HTTP 400 in `err`.
bool read_answer_format(const json::Value& root, std::string_view param, bool strict_default, AnswerFormat& out,
                        std::string& err);

// One offered tool as the grammar sees it (views into the request).
struct GrammarTool {
    std::string_view name;
    const json::Value* parameters = nullptr;   // null: none given
    bool strict = false;
    std::string param;                         // where its schema sits in the request as sent, for errors
};

// What a grammar holds the reply to.
enum class GrammarShape : uint8_t {
    none,              // nothing: free text, and today's forced call (the server's opening, the name mask)
    answer,            // one JSON value, then <|im_end|> (a format without tools)
    answer_or_calls,   // one JSON value or tool calls, then <|im_end|> (a format with tools, tool_choice auto)
    calls,             // tool calls only, then <|im_end|> (tool_choice required or named, a strict tool among them)
    one_call,          // the body of each call the model opens itself (tool_choice auto with a strict tool)
};
std::string_view shape_name(GrammarShape s);

struct GrammarPlan {
    GrammarShape shape = GrammarShape::none;
    std::vector<size_t> tools;            // the tools the call rules cover (indices into the request's tools)
    int min_calls = 0, max_calls = -1;    // calls (max also answer_or_calls, one_call): -1 no limit
    RequestSpec::GrammarSpec::Start start = RequestSpec::GrammarSpec::Start::now;
    int32_t trigger = -1;
};

// The plan for a request: its format, its tools (Prompt::tools order), tool_choice and the forced tool's name,
// parallel_tool_calls, and whether the prompt ends inside an open <think> (the answer then begins after it).
GrammarPlan plan_grammar(const AnswerFormat& format, std::span<const GrammarTool> tools, chat::ToolChoice choice,
                         std::string_view forced_tool, bool parallel, bool thinking);

// The plan as GBNF (src/grammar/README.md's dialect). False: `err` holds the writer's message (with the schema's path)
// and `param` the request field it is about (the format, or the first strict tool whose schema fails).
bool grammar_text(const GrammarPlan& plan, const AnswerFormat& format, std::span<const GrammarTool> tools,
                  std::string& gbnf, std::string& err, std::string& param);

// The inputs of grammar_text that decide its text, as one string: the plan's shape and calls, the format's kind,
// strict and schema (shapes with an answer), each covered tool's name, strict and parameters (shapes with calls), the
// JSON values dumped as they came. Equal keys give equal texts. Empty when a value cannot be dumped: not cached.
std::string grammar_key(const GrammarPlan& plan, const AnswerFormat& format, std::span<const GrammarTool> tools);

// A least-recently-used map from text keys to shared values, bounded by count and by bytes (each entry's key plus the
// size its owner gives). Not locked: ProgramCache locks.
template <class V>
class Lru {
public:
    Lru(size_t max_count, size_t max_bytes) : max_count_(max_count), max_bytes_(max_bytes) {}

    // A hit moves the entry to the front. Null on a miss.
    std::shared_ptr<V> find(std::string_view key) {
        const auto it = by_key_.find(key);
        if (it == by_key_.end()) return nullptr;
        list_.splice(list_.begin(), list_, it->second);
        return it->second->value;
    }
    // Keeps `value` at the front and evicts the oldest past the bounds. A key already there keeps its first value
    // (two requests built it at once), one larger than max_bytes is not kept. Returns what the key holds now (null
    // when not kept).
    std::shared_ptr<V> insert(std::string key, std::shared_ptr<V> value, size_t bytes) {
        bytes += key.size();
        if (const auto it = by_key_.find(key); it != by_key_.end()) {
            list_.splice(list_.begin(), list_, it->second);
            return it->second->value;
        }
        if (!value || bytes > max_bytes_ || max_count_ == 0) return nullptr;
        list_.push_front(Entry{std::move(key), std::move(value), bytes});
        by_key_.emplace(list_.front().key, list_.begin());
        bytes_ += bytes;
        while (list_.size() > max_count_ || bytes_ > max_bytes_) {
            bytes_ -= list_.back().bytes;
            ++evictions_;
            by_key_.erase(list_.back().key);
            list_.pop_back();
        }
        return list_.front().value;
    }
    size_t count() const { return list_.size(); }
    size_t bytes() const { return bytes_; }
    uint64_t evictions() const { return evictions_; }

private:
    struct Entry {
        std::string key;
        std::shared_ptr<V> value;
        size_t bytes = 0;
    };
    size_t max_count_, max_bytes_, bytes_ = 0;
    uint64_t evictions_ = 0;
    std::list<Entry> list_;   // front: the most recently used
    std::unordered_map<std::string_view, typename std::list<Entry>::iterator> by_key_;   // keys view the entries' keys
};

// Compiled Programs by grammar text, the compiler's refusals by grammar text (a refusal can take up to the compiler's
// 1.5 s deadline on every core: src/grammar/README.md "Known costs"), and grammar texts by their inputs (grammar_key: a
// request that sends the same format or tools again skips the writers; a tool set with length-limited strings takes
// 1-5 ms to write). Each least recently used out first, bounded by count and by bytes (a Program's
// CompileStats::bytes plus its text; a refusal's message plus the text; a text's key plus the text). A request that
// holds a Program keeps it alive after eviction. One compile per text at a time: requests for a text being compiled
// wait for that compile and share its Program or its refusal (a tool set sent by several agents at once is compiled
// once, not on every core once per request). Any thread.
class ProgramCache {
public:
    static constexpr size_t kMaxPrograms = 64;
    static constexpr size_t kMaxBytes = size_t{256} << 20;
    static constexpr size_t kMaxTexts = 256;
    static constexpr size_t kMaxTextBytes = size_t{64} << 20;
    static constexpr size_t kMaxRefusals = 64;
    static constexpr size_t kMaxRefusalBytes = size_t{16} << 20;
    explicit ProgramCache(size_t max_programs = kMaxPrograms, size_t max_bytes = kMaxBytes, size_t max_texts = kMaxTexts,
                          size_t max_text_bytes = kMaxTextBytes)
        : programs_(max_programs, max_bytes), texts_(max_texts, max_text_bytes), refused_(kMaxRefusals, kMaxRefusalBytes) {}

    struct Got {
        bool hit = false;                   // not compiled by this call: from the cache, or another's compile in flight
        double ms = 0;                      // compile time on a miss (the caller's clock around compile_gbnf)
        grammar::CompileStats stats;        // the compiler's figures on a miss
    };
    // From the cache, or compiled now on the caller's thread and kept, or the result of the compile of the same text
    // another thread has in flight (waited for). Null with `err` when it does not compile (a text refused before gets
    // its message again at once, unless the compiler's time limit alone refused it).
    std::shared_ptr<const grammar::Program> get(const std::string& text, const chat::TokenIndex& vocab, std::string& err,
                                                Got* got = nullptr);

    // The two halves of get(), also for tests: a lookup (a hit moves the entry to the front; counts hits and
    // misses), and keeping a Program (evicts the oldest past the bounds; one larger than max_bytes is not kept).
    std::shared_ptr<const grammar::Program> find(const std::string& text);
    void insert(const std::string& text, std::shared_ptr<const grammar::Program> program, size_t bytes);

    // The text written for `key` (grammar_key), or null (counts text hits and misses); keeping one returns what is
    // kept under the key, or the text itself when it is not kept (too large, an empty key).
    std::shared_ptr<const std::string> find_text(const std::string& key);
    std::shared_ptr<const std::string> insert_text(const std::string& key, std::string text);

    struct Stats {
        size_t programs = 0, bytes = 0;
        uint64_t hits = 0, misses = 0, evictions = 0, failures = 0;
        uint64_t refusals_again = 0;   // texts refused before, not compiled again
        uint64_t compiles = 0;         // compiles get() ran
        uint64_t waits = 0;            // get() calls that waited for the compile of their text in flight
        double compile_ms = 0;   // summed over the compiles get() ran
        size_t texts = 0, text_bytes = 0;
        uint64_t text_hits = 0, text_misses = 0, text_evictions = 0;
    };
    Stats stats() const;
    std::string stats_json() const;   // for /metrics

private:
    // One compile in flight; the requests for its text wait on cv until done.
    struct Flight {
        std::condition_variable cv;
        bool done = false;
        std::shared_ptr<const grammar::Program> program;
        std::string err;
    };
    mutable std::mutex mu_;
    std::unordered_map<std::string, std::shared_ptr<Flight>> flights_;   // by text
    Lru<const grammar::Program> programs_;
    Lru<const std::string> texts_;
    Lru<const std::string> refused_;   // the compiler's messages
    Stats stats_;   // the counters; sizes come from the maps
};

}  // namespace fp4::server
