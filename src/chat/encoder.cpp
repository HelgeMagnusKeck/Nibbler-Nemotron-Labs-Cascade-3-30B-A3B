// encoder.cpp - an OpenAI-style chat request to Cascade-3 prompt token ids. Reads the request into plain strings
// (content, thinking, tools, earlier calls), renders the checkpoint's chat_template.jinja by hand into one text, and
// tokenizes that text as the Hugging Face tokenizer does: cut at every added token, each text between two of them
// tokenized whole, the long ones through a cache keyed by their bytes.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <list>
#include <mutex>
#include <unordered_map>

#include "src/chat/chat.h"
#include "src/chat/hash.h"
#include "src/chat/pytext.h"

namespace fp4::chat {

using json::Value;

std::string_view effort_name(Effort e) noexcept {
    switch (e) {
        case Effort::off: return "off";
        case Effort::low: return "low";
        case Effort::high: return "high";
        case Effort::xhigh: return "xhigh";
    }
    return "high";
}

namespace {

#include "src/chat/printable.inc"

// The template's fixed texts.
constexpr std::string_view kToolsHead = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
constexpr std::string_view kCallFormat =
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n"
    "<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
    "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified "
    "format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural "
    "language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question "
    "like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";
constexpr std::string_view kThinkOpen = "<think>";
constexpr std::string_view kThinkClose = "</think>";
constexpr std::string_view kRoleName[4] = {"system", "user", "assistant", "tool"};
constexpr size_t npos = std::string_view::npos;

// The segment cache: text between two added tokens -> its token ids, least recently used out first. Keyed by a
// 64-bit hash and checked against the stored bytes, so a collision costs a tokenization, never a wrong id.
class SegmentCache {
public:
    explicit SegmentCache(size_t budget) : budget_(budget) {}

    bool lookup(uint64_t hash, std::string_view text, std::vector<TokenId>& out) {
        std::lock_guard lock(mu_);
        const auto it = map_.find(hash);
        if (it == map_.end() || it->second->text != text) {
            ++stats_.misses;
            return false;
        }
        lru_.splice(lru_.begin(), lru_, it->second);
        out.insert(out.end(), it->second->ids.begin(), it->second->ids.end());
        ++stats_.hits;
        return true;
    }

    void insert(uint64_t hash, std::string_view text, std::span<const TokenId> ids) {
        const size_t cost = text.size() + ids.size() * sizeof(TokenId) + 96;
        if (cost > budget_ / 4) return;  // one segment may not take over the cache
        std::lock_guard lock(mu_);
        if (const auto it = map_.find(hash); it != map_.end()) {
            stats_.bytes -= it->second->cost;
            lru_.erase(it->second);
            map_.erase(it);
        }
        lru_.push_front(Entry{hash, std::string(text), std::vector<TokenId>(ids.begin(), ids.end()), cost});
        map_.emplace(hash, lru_.begin());
        stats_.bytes += cost;
        while (stats_.bytes > budget_ && !lru_.empty()) {
            const Entry& old = lru_.back();
            stats_.bytes -= old.cost;
            map_.erase(old.hash);
            lru_.pop_back();
            ++stats_.evictions;
        }
        stats_.entries = map_.size();
    }

    CacheStats stats() {
        std::lock_guard lock(mu_);
        stats_.entries = map_.size();
        return stats_;
    }

    void clear() {
        std::lock_guard lock(mu_);
        map_.clear();
        lru_.clear();
        stats_.bytes = 0;
        stats_.entries = 0;
    }

private:
    struct Entry {
        uint64_t hash;
        std::string text;
        std::vector<TokenId> ids;
        size_t cost;
    };
    std::mutex mu_;
    std::list<Entry> lru_;
    std::unordered_map<uint64_t, std::list<Entry>::iterator> map_;
    size_t budget_;
    CacheStats stats_;
};

// Owned text that must not move while the messages point at it: blocks that are never reallocated.
class Arena {
public:
    std::string_view copy(std::string_view s) {
        if (s.empty()) return {};
        if (block_ == blocks_.size() || used_ + s.size() > sizes_[block_]) next(s.size());
        char* p = blocks_[block_].get() + used_;
        std::memcpy(p, s.data(), s.size());
        used_ += s.size();
        return {p, s.size()};
    }
    void reset() {
        block_ = 0;
        used_ = 0;
        if (blocks_.size() > 8) {  // keep a few blocks for the next request
            blocks_.resize(8);
            sizes_.resize(8);
        }
    }

private:
    void next(size_t need) {
        if (block_ < blocks_.size()) ++block_;
        while (block_ < blocks_.size() && sizes_[block_] < need) ++block_;
        if (block_ == blocks_.size()) {
            const size_t size = std::max<size_t>(need, size_t{1} << 16);
            blocks_.push_back(std::make_unique<char[]>(size));
            sizes_.push_back(size);
        }
        used_ = 0;
    }
    std::vector<std::unique_ptr<char[]>> blocks_;
    std::vector<size_t> sizes_;
    size_t block_ = 0, used_ = 0;
};

struct Call {
    std::string_view text;   // "<tool_call>\n<function=NAME>\n...</function>\n</tool_call>\n" as the template prints it
    std::string_view id;     // the call's id when it is a non-empty string
};

struct Msg {
    Role role;
    int32_t source;
    std::string_view content;     // the content as one string (README, "Reading the request")
    std::string_view reasoning;   // assistant: the thinking as one string, before the template strips it
    uint32_t calls_begin, calls_end;
    std::string_view call_id;     // tool: tool_call_id when it is a non-empty string
};

bool truthy(const Value& v) {
    switch (v.type()) {
        case json::Type::null: return false;
        case json::Type::boolean: return v.as_bool();
        case json::Type::number: return v.is_integer() ? (v.as_int64() != 0 || !v.integer_text().empty())
                                                       : v.as_double() != 0.0;
        case json::Type::string: return !v.as_string().empty();
        case json::Type::array:
        case json::Type::object: return v.size() != 0;
    }
    return false;
}

std::string brief(const Value& v) {  // a value for an error sentence, cut short
    std::string s;
    if (v.is_string()) {
        s = "'";
        s += v.as_string().substr(0, 80);
        s += "'";
    } else if (json::dump(v, s, {.ensure_ascii = false}) != json::Errc::ok) {
        s = "?";
    }
    if (s.size() > 120) s.resize(120);
    return s;
}

std::string_view lower_ascii(std::string_view s, char (&buf)[16]) {
    if (s.size() > sizeof buf) return {};
    for (size_t i = 0; i < s.size(); ++i) buf[i] = (s[i] >= 'A' && s[i] <= 'Z') ? static_cast<char>(s[i] + 32) : s[i];
    return {buf, s.size()};
}

// ---- Python's str() and repr(), as the template's `string` filter and `~` print values ----

bool printable(char32_t c) {   // c > 0x7F
    size_t lo = 0, hi = kNotPrintableCount;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (c >= kNotPrintable[mid][1]) lo = mid + 1;
        else hi = mid;
    }
    return !(lo < kNotPrintableCount && c >= kNotPrintable[lo][0]);
}

void append_hex(std::string& out, char kind, uint32_t v, int digits) {
    static constexpr char kHex[] = "0123456789abcdef";
    out += '\\';
    out += kind;
    for (int d = digits - 1; d >= 0; --d) out += kHex[(v >> (4 * d)) & 15];
}

// repr() of a str: single quotes unless the text holds ' and no ", escapes for \\, the quote, \t \n \r, the other
// controls and every character str.isprintable() rejects.
void repr_string(std::string_view s, std::string& out) {
    const char q = s.find('\'') != npos && s.find('"') == npos ? '"' : '\'';
    out += q;
    const auto* p = reinterpret_cast<const unsigned char*>(s.data());
    for (size_t i = 0; i < s.size();) {
        const unsigned b = p[i];
        if (b < 0x80) {
            if (b == static_cast<unsigned char>(q) || b == '\\') {
                out += '\\';
                out += static_cast<char>(b);
            } else if (b == '\t') {
                out += "\\t";
            } else if (b == '\n') {
                out += "\\n";
            } else if (b == '\r') {
                out += "\\r";
            } else if (b < 0x20 || b == 0x7F) {
                append_hex(out, 'x', b, 2);
            } else {
                out += static_cast<char>(b);
            }
            ++i;
            continue;
        }
        // valid UTF-8 (the JSON reader guarantees it)
        const size_t len = b < 0xE0 ? 2 : b < 0xF0 ? 3 : 4;
        char32_t c = len == 2 ? b & 0x1Fu : len == 3 ? b & 0x0Fu : b & 0x07u;
        for (size_t k = 1; k < len && i + k < s.size(); ++k) c = (c << 6) | (p[i + k] & 0x3Fu);
        if (printable(c)) out.append(s.substr(i, len));
        else if (c <= 0xFF) append_hex(out, 'x', c, 2);
        else if (c <= 0xFFFF) append_hex(out, 'u', c, 4);
        else append_hex(out, 'U', c, 8);
        i += len;
    }
    out += q;
}

void py_repr(const Value& v, std::string& out);

// str(): None, True, False; a number as json.dumps prints it (the same text as Python's str() of an int or a finite
// float); a string as it is; a list or dict as its repr().
void py_str(const Value& v, std::string& out) {
    switch (v.type()) {
        case json::Type::null: out += "None"; return;
        case json::Type::boolean: out += v.as_bool() ? "True" : "False"; return;
        case json::Type::number: json::dump(v, out, {.ensure_ascii = false}); return;
        case json::Type::string: out += v.as_string(); return;
        case json::Type::array: {
            out += '[';
            bool first = true;
            for (const Value& x : v.items()) {
                if (!first) out += ", ";
                first = false;
                py_repr(x, out);
            }
            out += ']';
            return;
        }
        case json::Type::object: {
            out += '{';
            bool first = true;
            for (const json::Member& m : v.members()) {
                if (!first) out += ", ";
                first = false;
                repr_string(m.key, out);
                out += ": ";
                py_repr(m.value, out);
            }
            out += '}';
            return;
        }
    }
}

void py_repr(const Value& v, std::string& out) {
    if (v.is_string()) repr_string(v.as_string(), out);
    else py_str(v, out);
}

// The template's `tojson`, as transformers defines it: json.dumps(x, ensure_ascii=False).
void tojson(const Value& v, std::string& out) { json::dump(v, out, {.ensure_ascii = false}); }

// A mapping or a list as JSON, anything else as str(): how the template prints extra schema keys and call values.
void value_text(const Value& v, std::string& out) {
    if (v.is_object() || v.is_array()) tojson(v, out);
    else py_str(v, out);
}

// str(x).strip(), the template's `trim`.
void append_trimmed(const Value& v, std::string& out, std::string& tmp) {
    if (v.is_string()) {
        out += py::strip(v.as_string());
        return;
    }
    tmp.clear();
    py_str(v, tmp);
    out += py::strip(tmp);
}

// The template's render_extra_keys: every member not handled elsewhere as "\n<key>value</key>".
void extra_keys(const Value& obj, std::initializer_list<std::string_view> handled, std::string& out) {
    for (const json::Member& m : obj.members()) {
        if (std::find(handled.begin(), handled.end(), m.key) != handled.end()) continue;
        out += "\n<";
        out += m.key;
        out += '>';
        value_text(m.value, out);
        out += "</";
        out += m.key;
        out += '>';
    }
}

// Basalt's thinking levels: what a client's word means before the model's own level is chosen.
enum Level : uint8_t { kUnset, kOff, kMinimal, kLow, kMedium, kHigh, kMax };

struct Thinking {
    bool off = false;
    Level level = kUnset;
};

// One client value for the effort (reasoning_effort and its other spellings).
bool read_effort(const Value& v, Thinking& t, std::string* error) {
    if (v.is_null() || (v.is_string() && v.as_string().empty())) return true;
    if (v.is_bool() && !v.as_bool()) {
        t.off = true;
        return true;
    }
    char buf[16];
    const std::string_view key = v.is_string() ? lower_ascii(py::strip(v.as_string()), buf) : std::string_view();
    static constexpr struct {
        std::string_view word;
        Level level;
    } kWords[] = {{"none", kOff},   {"off", kOff},     {"minimal", kMinimal}, {"disabled", kOff}, {"false", kOff},
                  {"no_think", kOff}, {"low", kLow},   {"medium", kMedium},   {"high", kHigh},    {"xhigh", kMax},
                  {"max", kMax},    {"maximum", kMax}};
    for (const auto& w : kWords) {
        if (w.word != key) continue;
        if (w.level == kOff) t.off = true;
        else t.level = w.level;
        return true;
    }
    *error = "unknown reasoning effort " + brief(v) + ": use none, low, medium, high or max";
    return false;
}

// A template switch from chat_template_kwargs: true, false, or absent / null (then `fallback`).
bool read_switch(const Value& kw, std::string_view name, bool fallback, bool& out, std::string* error) {
    out = fallback;
    const Value* p = kw.find(name);
    if (p == nullptr || p->is_null()) return true;
    if (!p->is_bool()) {
        *error = std::string(name) + ": expected true or false, not " + brief(*p);
        return false;
    }
    out = p->as_bool();
    return true;
}

bool resolve_thinking(const Value& req, Effort default_effort, Effort& effort, bool& preserve, std::string* error) {
    Thinking t;
    if (const Value& b = req["reasoning_budget"]; !b.is_null()) {   // llama.cpp's reasoning_budget
        const bool whole = b.is_integer() || (b.is_real() && std::floor(b.as_double()) == b.as_double());
        if (!whole) {
            *error = "reasoning_budget: expected a whole number (0 = off, -1 = unbounded), not " + brief(b);
            return false;
        }
        const double n = b.as_double();
        if (n == 0) t.off = true;
        else t.level = n < 0 ? kMax : n <= 2048 ? kLow : n <= 8192 ? kMedium : kHigh;
    }
    const Value& reasoning = req["reasoning"];   // the Responses-style {"effort", "enabled"}, an object or nothing
    const Value& word = truthy(req["reasoning_effort"]) ? req["reasoning_effort"] : reasoning["effort"];
    if (!read_effort(word, t, error)) return false;
    const Value& enabled = reasoning["enabled"];
    if (enabled.is_bool() && !enabled.as_bool()) t.off = true;
    const Value& top = req["enable_thinking"];
    if (top.is_bool() && !top.as_bool()) t.off = true;
    const Value& kw = req["chat_template_kwargs"];
    if (!kw.is_null() && !kw.is_object()) {
        *error = "chat_template_kwargs must be an object";
        return false;
    }
    if (const Value* e = kw.find("reasoning_effort")) {
        if (!read_effort(*e, t, error)) return false;
    }
    if (const Value* e = kw.find("enable_thinking"); e && !kw.find("thinking") && !truthy(*e)) t.off = true;
    else if (const Value* th = kw.find("thinking"); th && !truthy(*th)) t.off = true;
    preserve = true;
    for (std::string_view name : {"preserve_reasoning", "preserve_thinking"})
        if (!read_switch(kw, name, preserve, preserve, error)) return false;
    if (t.off || t.level == kMinimal) effort = Effort::off;   // the model has no minimal level
    else if (t.level == kLow) effort = Effort::low;
    else if (t.level == kMedium || t.level == kHigh) effort = Effort::high;
    else if (t.level == kMax) effort = Effort::xhigh;
    else effort = default_effort;
    return true;
}

}  // namespace

struct Prompt::Scratch {
    Arena arena;
    std::string tmp, content;
    json::Document args_doc;
    std::vector<Msg> msgs;
    std::vector<Call> calls;
    std::vector<size_t> turn_at;   // first byte of each turn in Prompt::text
    bool truncate = false;         // the template's truncate_history_thinking
    bool tool_as_user = false;     // its render_tool_as_user
};

Prompt::Prompt() = default;
Prompt::~Prompt() = default;
Prompt::Prompt(Prompt&&) noexcept = default;
Prompt& Prompt::operator=(Prompt&&) noexcept = default;

struct Encoder::Impl {
    const text::Tokenizer& tok;
    EncoderOptions opt;
    mutable SegmentCache cache;

    Impl(const text::Tokenizer& t, const EncoderOptions& o) : tok(t), opt(o), cache(o.cache_bytes) {}

    bool read_request(const Value& req, Prompt& out, std::string* error) const;
    bool read_message(const Value& m, int32_t index, Prompt& out, std::string* error) const;
    bool read_content(const Value& content, Prompt::Scratch& s, std::string_view& out, std::string* error) const;
    bool read_calls(const Value& calls, Prompt::Scratch& s, std::string* error) const;
    bool read_tools(const Value& req, Prompt& out, std::string* error) const;
    void render_tool(const Value& fn, std::string& t, Prompt::Scratch& s) const;
    void render_assistant(const Msg& m, bool truncated, std::string& t, Prompt::Scratch& s) const;
    void render(Prompt& out, const EncodeOptions& eo) const;
    void tokenize(Prompt& out) const;
};

Encoder::Encoder(const text::Tokenizer& tok, const EncoderOptions& options)
    : impl_(std::make_unique<Impl>(tok, options)) {}
Encoder::~Encoder() = default;

CacheStats Encoder::cache_stats() const { return impl_->cache.stats(); }
void Encoder::clear_cache() { impl_->cache.clear(); }

std::string Encoder::forced_opening(std::string_view name) {
    if (name.empty()) return "\n<tool_call>\n<function";   // the model goes on with "=name>" (chat.h)
    std::string s = "\n<tool_call>\n<function=";
    s += name;
    s += ">\n";
    return s;
}

// Content as one string: a string as it is; null as ""; a number or boolean as JSON; a list of parts (or one part
// object) as its text parts joined by "\n", as vLLM hands such content to a template that wants a string. Image and
// video parts are refused (the model reads text only); other kinds of parts are dropped.
bool Encoder::Impl::read_content(const Value& content, Prompt::Scratch& s, std::string_view& out,
                                 std::string* error) const {
    out = {};
    if (content.is_null()) return true;
    if (content.is_string()) {
        out = content.as_string();
        return true;
    }
    if (content.is_bool() || content.is_number()) {
        s.tmp.clear();
        json::dump(content, s.tmp, {.ensure_ascii = false});
        out = s.arena.copy(s.tmp);
        return true;
    }
    std::span<const Value> items = content.items();
    if (content.is_object()) items = {&content, 1};
    std::string& joined = s.tmp;
    joined.clear();
    size_t texts = 0;
    for (const Value& part : items) {
        std::string_view text;
        if (part.is_string()) {   // a bare string part is text
            text = part.as_string();
        } else if (part.is_object()) {
            const Value& type = part["type"];
            const std::string_view t = type.as_string();
            if (type.is_null() || t == "text" || t == "input_text") {
                const Value& v = part["text"];
                if (!v.is_null() && !v.is_string()) {
                    *error = "content text must be a string";
                    return false;
                }
                text = v.as_string();
            } else if (t == "image_url" || t == "input_image" || t == "image" || t == "video_url" ||
                       t == "input_video" || t == "video") {
                *error = "this model reads text only: image and video content is not supported";
                return false;
            } else {
                continue;
            }
        } else {
            continue;
        }
        if (texts++ != 0) joined += '\n';
        joined += text;
    }
    out = s.arena.copy(joined);
    return true;
}

// An earlier reply's calls, each printed as the template prints it. Arguments: an object; JSON text of an object
// (vLLM parses it before the template sees it); blank text or null: none; anything else (other JSON, text that is
// not JSON, a list, a number) becomes the one parameter "arguments".
bool Encoder::Impl::read_calls(const Value& calls, Prompt::Scratch& s, std::string* error) const {
    if (!truthy(calls)) return true;
    if (!calls.is_array()) {
        *error = "tool_calls must be a list of objects";
        return false;
    }
    for (const Value& c : calls.items()) {
        if (!c.is_object()) {
            *error = "tool_calls must be a list of objects";
            return false;
        }
        const Value* fn = c.find("function");
        if (fn == nullptr) fn = &c;
        if (!fn->is_object()) {
            *error = "tool_calls must be a list of objects (each with a \"function\" object)";
            return false;
        }
        const Value& name = (*fn)["name"];
        if (!name.is_string() || name.as_string().empty()) {
            *error = "each tool call must have a string name";
            return false;
        }
        const Value* args = fn->find("arguments");
        Value parsed;
        if (args != nullptr && args->is_string()) {
            const std::string_view text = args->as_string();
            if (py::strip(text).empty()) args = nullptr;
            else if (s.args_doc.parse(text)) args = &(parsed = s.args_doc.root());
            // text that is not JSON stays a string
        }
        std::string& b = s.tmp;
        b.assign("<tool_call>\n<function=");
        b += name.as_string();
        b += ">\n";
        const auto parameter = [&](std::string_view key, const Value& v) {
            b += "<parameter=";
            b += key;
            b += ">\n";
            value_text(v, b);
            b += "\n</parameter>\n";
        };
        if (args == nullptr || args->is_null()) {
        } else if (args->is_object()) {
            for (const json::Member& m : args->members()) parameter(m.key, m.value);
        } else {
            parameter("arguments", *args);
        }
        b += "</function>\n</tool_call>\n";
        s.calls.push_back({s.arena.copy(b), c["id"].as_string()});
    }
    return true;
}

bool Encoder::Impl::read_message(const Value& m, int32_t index, Prompt& out, std::string* error) const {
    Prompt::Scratch& s = *out.scratch;
    if (!m.is_object()) {
        *error = "messages must be a list of objects";
        return false;
    }
    const std::string_view role = m["role"].as_string();
    Msg msg{};
    msg.source = index;
    if (role == "system" || role == "developer") msg.role = Role::system;
    else if (role == "user") msg.role = Role::user;
    else if (role == "assistant") msg.role = Role::assistant;
    else if (role == "tool") msg.role = Role::tool;
    else {
        *error = role.empty() ? std::string("each message must have a string role")
                              : "unsupported message role: '" + std::string(role.substr(0, 40)) +
                                    "', expected ('system', 'user', 'assistant', 'tool')";
        return false;
    }
    if (!read_content(m["content"], s, msg.content, error)) return false;
    msg.calls_begin = msg.calls_end = static_cast<uint32_t>(s.calls.size());
    if (msg.role == Role::assistant) {
        // The thinking: reasoning_content, else reasoning (vLLM's newer name); a string, a list of text parts
        // joined, or any other value as JSON.
        const Value* r = m.find("reasoning_content");
        if (r == nullptr) r = m.find("reasoning");
        if (r != nullptr && r->is_string()) {
            msg.reasoning = r->as_string();
        } else if (r != nullptr && r->is_array()) {
            s.tmp.clear();
            for (const Value& p : r->items()) {
                if (p.is_string()) s.tmp += p.as_string();
                else if (p.is_object() && (p["type"].is_null() || p["type"].as_string() == "text")) {
                    const Value& t = p["text"];
                    if (!t.is_null() && !t.is_string()) {
                        *error = "reasoning_content text must be a string";
                        return false;
                    }
                    s.tmp += t.as_string();
                } else {
                    json::dump(p, s.tmp, {.ensure_ascii = false});
                }
            }
            msg.reasoning = s.arena.copy(s.tmp);
        } else if (r != nullptr && !r->is_null()) {
            s.tmp.clear();
            json::dump(*r, s.tmp, {.ensure_ascii = false});
            msg.reasoning = s.arena.copy(s.tmp);
        }
        if (!read_calls(m["tool_calls"], s, error)) return false;
        msg.calls_end = static_cast<uint32_t>(s.calls.size());
    }
    if (msg.role == Role::tool) msg.call_id = m["tool_call_id"].as_string();
    s.msgs.push_back(msg);
    return true;
}

// Tools: the template shows a tool's "function" member when it has one, else the tool itself. Each must have a name;
// parameters, when given, must be an object.
bool Encoder::Impl::read_tools(const Value& req, Prompt& out, std::string* error) const {
    const Value& tools = req["tools"];
    if (!truthy(tools)) return true;
    static constexpr std::string_view kShape =
        "{\"type\": \"function\", \"function\": {\"name\": ..., \"parameters\": {...}}}";
    if (!tools.is_array()) {
        *error = "tools must be a list of tool objects, each " + std::string(kShape);
        return false;
    }
    for (size_t i = 0; i < tools.size(); ++i) {
        const Value& t = tools[i];
        if (!t.is_object()) {
            *error = "tools must be a list of tool objects, each " + std::string(kShape);
            return false;
        }
        const Value* fn = t.find("function");
        if (fn == nullptr) fn = &t;
        const Value& name = (*fn)["name"];
        if (!fn->is_object() || !name.is_string() || name.as_string().empty()) {
            *error = "tools[" + std::to_string(i) + "] has no name: each tool must be " + std::string(kShape);
            return false;
        }
        const Value* params = fn->find("parameters");
        if (params != nullptr && !params->is_null() && !params->is_object()) {
            *error = "tools[" + std::to_string(i) + "] (" + std::string(name.as_string().substr(0, 60)) +
                     "): \"parameters\" must be an object (the JSON schema of its parameters)";
            return false;
        }
        out.tools.push_back({name.as_string(), *fn});
    }
    return true;
}

bool Encoder::Impl::read_request(const Value& req, Prompt& out, std::string* error) const {
    Prompt::Scratch& s = *out.scratch;
    if (!req.is_object()) {
        *error = "send a JSON object";
        return false;
    }
    if (!resolve_thinking(req, opt.default_effort, out.effort, out.preserve_thinking, error)) return false;
    const Value& kw = req["chat_template_kwargs"];   // an object or null: resolve_thinking checked it
    if (!read_switch(kw, "truncate_history_thinking", !out.preserve_thinking, s.truncate, error)) return false;
    if (!read_switch(kw, "render_tool_as_user", false, s.tool_as_user, error)) return false;
    out.preserve_thinking = !s.truncate;
    if (!read_tools(req, out, error)) return false;

    // tool_choice: "none" takes the tools out of the prompt; "required" and a named tool are checked here, the
    // server writes the opening of the forced call (forced_opening).
    const Value& choice = req["tool_choice"];
    std::string_view name;
    bool ok = true;
    if (choice.is_null() || choice.as_string() == "auto") out.tool_choice = ToolChoice::automatic;
    else if (choice.as_string() == "none") out.tool_choice = ToolChoice::none;
    else if (choice.as_string() == "required") out.tool_choice = ToolChoice::required;
    else if (choice.is_object()) {
        const std::string_view kind = choice["type"].as_string();
        if (kind == "auto") out.tool_choice = ToolChoice::automatic;
        else if (kind == "none") out.tool_choice = ToolChoice::none;
        else if (kind == "any" || kind == "required") out.tool_choice = ToolChoice::required;
        else if (kind == "function" || kind == "tool" || kind == "custom") {
            name = choice["function"]["name"].as_string();
            if (name.empty()) name = choice["name"].as_string();
            if (name.empty()) {
                *error = "tool_choice: a named choice needs the tool's name";
                return false;
            }
            if (const std::string_view space = choice["namespace"].as_string(); !space.empty()) {
                s.tmp.assign(space).append(".").append(name);
                name = s.arena.copy(s.tmp);
            }
            out.tool_choice = ToolChoice::named;
        } else ok = false;
    } else ok = false;
    if (!ok) {
        *error = "tool_choice: unsupported value " + brief(choice) +
                 "; use auto, none, required (Anthropic: any) or a named tool";
        return false;
    }
    if (out.tool_choice == ToolChoice::none) out.tools.clear();
    if (out.tool_choice == ToolChoice::required) {
        if (out.tools.empty()) {
            *error = "tool_choice: required needs at least one tool in the request";
            return false;
        }
        if (out.tools.size() == 1) out.forced_tool = out.tools[0].name;
    } else if (out.tool_choice == ToolChoice::named) {
        if (std::none_of(out.tools.begin(), out.tools.end(), [&](const ToolSpec& t) { return t.name == name; })) {
            *error = "tool_choice: the request has no tool named '" + std::string(name.substr(0, 80)) + "'";
            return false;
        }
        out.forced_tool = name;
    }

    const Value& messages = req["messages"];
    if (!messages.is_array()) {
        *error = "messages must be a list of objects";
        return false;
    }
    if (messages.size() == 0) {   // the template reads messages[0]
        *error = "messages must not be empty";
        return false;
    }
    for (size_t i = 0; i < messages.size(); ++i)
        if (!read_message(messages[i], static_cast<int32_t>(i), out, error)) return false;

    // Tool results that answer the calls of the assistant message right before them go into the order of those
    // calls, only for a complete, unambiguous run (as many results as calls, every id a non-empty string, no id
    // twice, the same ids on both sides). Basalt's rule (frontend._order_chat_tool_results).
    std::vector<Msg>& msgs = s.msgs;
    for (size_t i = 0; i < msgs.size();) {
        if (msgs[i].role != Role::tool) {
            ++i;
            continue;
        }
        size_t j = i + 1;
        while (j < msgs.size() && msgs[j].role == Role::tool) ++j;
        if (i > 0 && msgs[i - 1].role == Role::assistant) {
            const Msg& a = msgs[i - 1];
            const size_t n = a.calls_end - a.calls_begin;
            bool complete = n == j - i;
            for (size_t k = 0; complete && k < n; ++k) {
                const std::string_view id = s.calls[a.calls_begin + k].id;
                complete = !id.empty() && !msgs[i + k].call_id.empty();
                for (size_t l = 0; complete && l < k; ++l)
                    complete = s.calls[a.calls_begin + l].id != id && msgs[i + l].call_id != msgs[i + k].call_id;
            }
            // same sets: with unique ids on both sides, every result must name one of the calls
            auto rank = [&](std::string_view id) -> size_t {
                for (size_t k = 0; k < n; ++k)
                    if (s.calls[a.calls_begin + k].id == id) return k;
                return n;
            };
            for (size_t k = i; complete && k < j; ++k) complete = rank(msgs[k].call_id) < n;
            if (complete)
                std::stable_sort(msgs.begin() + static_cast<ptrdiff_t>(i), msgs.begin() + static_cast<ptrdiff_t>(j),
                                 [&](const Msg& x, const Msg& y) { return rank(x.call_id) < rank(y.call_id); });
        }
        i = j;
    }
    return true;
}

// One tool in the system turn: the template's <function> block, schema keys it does not name printed as extra keys.
void Encoder::Impl::render_tool(const Value& fn, std::string& t, Prompt::Scratch& s) const {
    t += "\n<function>\n<name>";
    t += fn["name"].as_string();
    t += "</name>";
    if (const Value* d = fn.find("description")) {
        t += "\n<description>";
        append_trimmed(*d, t, s.tmp);
        t += "</description>";
    }
    t += "\n<parameters>";
    if (const Value* params = fn.find("parameters"); params != nullptr && params->is_object()) {
        if (const Value* props = params->find("properties"); props != nullptr && props->is_object()) {
            for (const json::Member& p : props->members()) {
                t += "\n<parameter>\n<name>";
                t += p.key;
                t += "</name>";
                const Value& f = p.value;   // a schema that is no object (true, false) shows its name only
                if (f.is_object()) {
                    if (const Value* v = f.find("type")) {
                        t += "\n<type>";
                        py_str(*v, t);
                        t += "</type>";
                    }
                    if (const Value* v = f.find("description")) {
                        t += "\n<description>";
                        append_trimmed(*v, t, s.tmp);
                        t += "</description>";
                    }
                    if (const Value* v = f.find("enum")) {
                        t += "\n<enum>";
                        tojson(*v, t);
                        t += "</enum>";
                    }
                    extra_keys(f, {"name", "type", "description", "enum"}, t);
                }
                t += "\n</parameter>";
            }
        }
        extra_keys(*params, {"type", "properties", "required"}, t);
        if (const Value* r = params->find("required")) {
            t += "\n<required>";
            tojson(*r, t);
            t += "</required>";
        }
    }
    t += "\n</parameters>";
    extra_keys(fn, {"type", "name", "description", "parameters"}, t);
    t += "\n</function>";
}

// An assistant turn. `truncated`: truncate_history_thinking and the turn is before the last user turn, so only the
// answer after the thinking stays.
void Encoder::Impl::render_assistant(const Msg& m, bool truncated, std::string& t, Prompt::Scratch& s) const {
    // the template's `content`: the thinking folded in front, or "<think></think>" before an answer without tags
    std::string& c = s.content;
    const std::string_view thinking = py::strip(m.reasoning);
    if (!thinking.empty()) {
        c.assign(kThinkOpen).append(thinking).append(kThinkClose).append(py::strip(m.content));
    } else {
        c.assign(m.content);
        if (c.find(kThinkOpen) == npos && c.find(kThinkClose) == npos) c.insert(0, "<think></think>");
    }
    const std::string_view v = c;
    t += "<|im_start|>assistant\n";
    if (m.calls_end > m.calls_begin) {
        // content.strip() is never empty here (it holds a think tag), so the template's other branch cannot happen
        if (!truncated) {
            t += py::strip(v);
        } else {
            std::string_view rest = v;
            if (const size_t k = v.rfind(kThinkClose); k != npos) rest = v.substr(k + kThinkClose.size());
            else if (const size_t o = v.find(kThinkOpen); o != npos) rest = v.substr(0, o);
            t += "<think></think>";
            t += py::strip(rest);
        }
        t += '\n';
        for (uint32_t k = m.calls_begin; k < m.calls_end; ++k) t += s.calls[k].text;
    } else if (!truncated) {
        t += py::strip(v);
    } else if (v.find(kThinkOpen) != npos && v.find(kThinkClose) != npos) {
        t += "<think></think>";   // "<think></think>" + the text after the last </think>, stripped
        t += py::rstrip(v.substr(v.rfind(kThinkClose) + kThinkClose.size()));
    } else {
        t += py::strip(v);
    }
    t += "<|im_end|>\n";
}

// chat_template.jinja, statement by statement, into Prompt::text.
void Encoder::Impl::render(Prompt& out, const EncodeOptions& eo) const {
    Prompt::Scratch& s = *out.scratch;
    std::string& t = out.text;
    t.clear();
    s.turn_at.clear();
    const auto begin_turn = [&](int32_t message, Role role) {
        out.turns.push_back({message, role, 0, 0});
        s.turn_at.push_back(t.size());
    };
    const std::vector<Msg>& msgs = s.msgs;

    // the system turn, always there: the first message's text when it is a system message, then the tools
    const bool first_system = msgs[0].role == Role::system;
    const std::string_view system = first_system ? msgs[0].content : std::string_view();
    begin_turn(first_system ? msgs[0].source : kServerTurn, Role::system);
    t += "<|im_start|>system\n";
    t += system;
    if (!out.tools.empty()) {
        if (!system.empty()) t += "\n\n";
        t += kToolsHead;
        for (const ToolSpec& tool : out.tools) render_tool(tool.function, t, s);
        t += "\n</tools>";
        t += kCallFormat;
    }
    t += "<|im_end|>\n";

    const size_t first = first_system ? 1 : 0;   // the template's loop_messages
    size_t last_user = 0;                        // one past the last user message, 0 for none
    for (size_t i = first; i < msgs.size(); ++i)
        if (msgs[i].role == Role::user) last_user = i + 1;
    for (size_t i = first; i < msgs.size(); ++i) {
        const Msg& m = msgs[i];
        begin_turn(m.source, m.role);
        switch (m.role) {
            case Role::system:
            case Role::user:
                t += "<|im_start|>";
                t += kRoleName[static_cast<int>(m.role)];
                t += '\n';
                t += m.content;
                t += "<|im_end|>\n";
                break;
            case Role::assistant:
                render_assistant(m, s.truncate && i + 1 < last_user, t, s);
                break;
            case Role::tool:
                // consecutive results share one turn; a result that opens the loop has no header at all
                if (i > first && msgs[i - 1].role != Role::tool)
                    t += s.tool_as_user ? "<|im_start|>user\n" : "<|im_start|>tool\n";
                t += "<tool_response>\n";
                t += m.content;
                t += "\n</tool_response>\n";
                if (i + 1 == msgs.size() || msgs[i + 1].role != Role::tool) t += "<|im_end|>\n";
                break;
        }
    }
    if (eo.add_generation_prompt) {
        begin_turn(kGenerationPrompt, Role::assistant);
        t += out.effort == Effort::off ? "<|im_start|>assistant\n<think></think>" : "<|im_start|>assistant\n<think>";
    }
}

// The rendered text as the reference tokenizes it: every added token's text is that token, and the text between two
// of them is tokenized whole. Such a text depends on nothing around it, so its ids can come from the cache.
void Encoder::Impl::tokenize(Prompt& out) const {
    Prompt::Scratch& s = *out.scratch;
    const std::string_view t = out.text;
    const auto text_segment = [&](size_t from, size_t to) {
        const std::string_view piece = t.substr(from, to - from);
        const auto begin = static_cast<uint32_t>(out.ids.size());
        if (piece.size() < opt.cache_min_bytes) {
            tok.encode(piece, out.ids);
        } else {
            const uint64_t h = hash64(piece.data(), piece.size());
            if (cache.lookup(h, piece, out.ids)) {
                out.cached_bytes += static_cast<uint32_t>(piece.size());
            } else {
                tok.encode(piece, out.ids);
                cache.insert(h, piece, std::span<const TokenId>(out.ids).subspan(begin));
            }
        }
        out.segments.push_back({begin, static_cast<uint32_t>(out.ids.size()), static_cast<uint32_t>(from),
                                static_cast<uint32_t>(to), false});
    };
    for (size_t at = 0; at < t.size();) {
        const text::Tokenizer::SpecialMatch m = tok.find_special(t, at);
        if (m.pos > at) text_segment(at, m.pos);
        if (m.id < 0) break;
        const auto begin = static_cast<uint32_t>(out.ids.size());
        out.ids.push_back(m.id);
        out.segments.push_back({begin, begin + 1, static_cast<uint32_t>(m.pos), static_cast<uint32_t>(m.pos + m.len),
                                true});
        at = m.pos + m.len;
    }
    // Every turn starts with an added token (<|im_start|>, or <tool_response> for a result that shares a turn), and
    // no added token has a '<' inside, so a turn's first byte is always where a segment starts.
    size_t seg = 0;
    for (size_t k = 0; k < out.turns.size(); ++k) {
        while (seg < out.segments.size() && out.segments[seg].text_begin < s.turn_at[k]) ++seg;
        out.turns[k].token_begin = seg < out.segments.size() ? out.segments[seg].token_begin
                                                             : static_cast<uint32_t>(out.ids.size());
    }
    for (size_t k = 0; k < out.turns.size(); ++k)
        out.turns[k].token_end = k + 1 < out.turns.size() ? out.turns[k + 1].token_begin
                                                          : static_cast<uint32_t>(out.ids.size());
}

bool Encoder::encode(const json::Value& request, Prompt& out, std::string* error, const EncodeOptions& eo) const {
    if (!out.scratch) out.scratch = std::make_unique<Prompt::Scratch>();
    Prompt::Scratch& s = *out.scratch;
    s.arena.reset();
    s.msgs.clear();
    s.calls.clear();
    s.truncate = s.tool_as_user = false;
    out.ids.clear();
    out.turns.clear();
    out.segments.clear();
    out.media.clear();
    out.tools.clear();
    out.text.clear();
    out.effort = impl_->opt.default_effort;
    out.preserve_thinking = true;
    out.tool_choice = ToolChoice::automatic;
    out.forced_tool = {};
    out.cached_bytes = 0;
    std::string dummy;
    if (!impl_->read_request(request, out, error ? error : &dummy)) return false;
    impl_->render(out, eo);
    impl_->tokenize(out);
    if (!eo.want_text) out.text.clear();   // keeps its capacity for the next request
    return true;
}

}  // namespace fp4::chat
