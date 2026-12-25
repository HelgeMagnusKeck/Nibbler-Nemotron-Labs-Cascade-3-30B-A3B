// chat.h - the Cascade-3 chat format: from an OpenAI-style chat request (a parsed JSON tree) to exactly the prompt
// token ids that the checkpoint's chat_template.jinja, rendered by jinja2 and tokenized by the Hugging Face tokenizer,
// gives. The reply side (reading what the model writes) is in parser.h. Interface and rules: src/chat/README.md.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/json/json.h"
#include "src/text/tokenizer.h"

namespace fp4::chat {

using text::TokenId;

// The thinking levels a client can ask for (every other spelling is mapped onto these, README). Cascade-3 knows only
// on and off: low, high and xhigh give the same prompt.
enum class Effort : uint8_t { off, low, high, xhigh };
std::string_view effort_name(Effort e) noexcept;

enum class Role : uint8_t { system, user, assistant, tool };

enum class ToolChoice : uint8_t { automatic, none, required, named };

// A tool the request offers: its name and its function object ({"name", "description", "parameters"}: the tool's
// "function" member when it has one, else the tool), a view into the request's tree. The output parser reads the
// parameter schemas from it.
struct ToolSpec {
    std::string_view name;
    json::Value function;
};

// One rendered turn. `message` is the index in the request's messages, or one of the two values below.
struct Turn {
    int32_t message = 0;
    Role role = Role::system;
    uint32_t token_begin = 0, token_end = 0;
};
// The system turn the template always writes first holds message 0 when that is a system message (its text and the
// tools); otherwise its `message` is kServerTurn (an empty system text, the tools if any).
inline constexpr int32_t kServerTurn = -1;
inline constexpr int32_t kGenerationPrompt = -2;  // "<|im_start|>assistant\n<think>" the prompt ends with

// One segment: an added token (`special`; one token, its text "<|im_start|>", "<think>", ...), or the text between
// two added tokens, tokenized on its own. The segments cover the prompt in order, and no token spans two of them.
struct Segment {
    uint32_t token_begin = 0, token_end = 0;
    uint32_t text_begin = 0, text_end = 0;   // bytes of Prompt::text (counted also when the text is not kept)
    bool special = false;
};

// Images and videos: Cascade-3 reads text only, so the encoder refuses image and video parts and Prompt::media is
// always empty. The types stay for the server's media path (media.h), which then has nothing to do.
enum class MediaKind : uint8_t { image, video };
struct Media {
    MediaKind kind = MediaKind::image;
    uint32_t message = 0, part = 0;
    uint32_t token = 0;
    json::Value value;   // the content part as the client sent it
};

struct Prompt {
    Prompt();
    ~Prompt();
    Prompt(Prompt&&) noexcept;
    Prompt& operator=(Prompt&&) noexcept;

    std::vector<TokenId> ids;
    std::vector<Turn> turns;
    std::vector<Segment> segments;
    std::vector<Media> media;           // always empty (see Media)
    std::vector<ToolSpec> tools;        // the tools offered to the model (none with tool_choice "none")
    std::string text;                   // the prompt as text, if EncodeOptions::want_text
    Effort effort = Effort::high;
    bool thinking() const noexcept { return effort != Effort::off; }   // the prompt ends with an open <think>
    // false: earlier replies lose their thinking (the template's truncate_history_thinking)
    bool preserve_thinking = true;
    ToolChoice tool_choice = ToolChoice::automatic;
    std::string_view forced_tool;       // ToolChoice::named, or required with exactly one tool
    uint32_t cached_bytes = 0;          // bytes of text whose ids came from the segment cache

    struct Scratch;                     // reused between calls: no allocation once warm
    std::unique_ptr<Scratch> scratch;
};

struct EncoderOptions {
    Effort default_effort = Effort::high;   // when a request says nothing about thinking (high = on)
    size_t cache_bytes = size_t{256} << 20;  // budget of the segment cache: text plus ids
    size_t cache_min_bytes = 256;            // shorter texts between added tokens are tokenized every time
};

struct EncodeOptions {
    bool want_text = false;             // fill Prompt::text (for /apply-template and tests)
    bool add_generation_prompt = true;  // end with "<|im_start|>assistant\n<think>" ("<think></think>" when off)
};

struct CacheStats {
    uint64_t hits = 0, misses = 0, entries = 0, bytes = 0, evictions = 0;
};

class Encoder {
public:
    // `tok` must outlive the encoder.
    explicit Encoder(const text::Tokenizer& tok, const EncoderOptions& options = {});
    ~Encoder();
    Encoder(const Encoder&) = delete;
    Encoder& operator=(const Encoder&) = delete;

    // The prompt of a chat request (`request`: the root object of the body). False, with a sentence for the client
    // (an HTTP 400) in *error, if the request cannot be rendered. Views in `out` (tools) point into the request's
    // tree. Thread-safe: any number of threads may encode at once, each with its own Prompt.
    bool encode(const json::Value& request, Prompt& out, std::string* error, const EncodeOptions& options = {}) const;

    // The text that opens a call the server forces (tool_choice required or named): the parser must be fed its
    // tokens as if the model had written them. It begins with the "\n" that the model writes between </think> and a
    // call, as the template prints the turn afterwards: without it the next turn's prompt would leave the cached ids
    // there. An empty name opens a call to any tool and ends at "<function", so the
    // model writes "=name>" itself: "=" and the name's start can be one token ("=get" in Cascade-3's vocabulary, as
    // "=read" was in Qwen4's), and with Qwen4 a prompt that ended with a lone "=" pushed the model to other tools (the
    // call guard's finding, src/server README "Call guard").
    static std::string forced_opening(std::string_view name);

    CacheStats cache_stats() const;
    void clear_cache();

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace fp4::chat
