// parser.cpp - Cascade-3's reply, token by token, into reasoning, answer and tool-call events. The call syntax is the
// one chat_template.jinja prints (Qwen3-Coder's XML form); the structure follows Basalt 0.7.1's Qwen4Parser
// (frontend.OutputParser with control tokens read by id), which reads the same syntax. Every scan keeps its position
// between tokens, so a reply of any length costs time linear in its bytes.
#include "src/chat/parser.h"

#include <algorithm>
#include <cstring>

#include "src/chat/pytext.h"
#include "src/chat/schema.h"
#include "src/json/writer.h"

namespace fp4::chat {

namespace {

constexpr std::string_view kFuncOpen = "<function=";
constexpr std::string_view kFuncClose = "</function>";
constexpr std::string_view kParamOpen = "<parameter=";
constexpr std::string_view kParamClose = "</parameter>";
constexpr std::string_view kCallOpenText = "<tool_call>";
constexpr std::string_view kCallCloseText = "</tool_call>";
constexpr std::string_view kThinkOpenText = "<think>";
constexpr std::string_view kThinkCloseText = "</think>";
constexpr size_t npos = std::string::npos;

bool at(const std::string& s, size_t i, std::string_view t) {
    return i <= s.size() && s.size() - i >= t.size() && std::memcmp(s.data() + i, t.data(), t.size()) == 0;
}

// `rest` is shorter than `tag` and could still become it (the empty text too).
bool partial(std::string_view rest, std::string_view tag) { return rest.size() < tag.size() && tag.starts_with(rest); }

size_t char_len(unsigned char b) { return b < 0x80 ? 1 : b < 0xE0 ? 2 : b < 0xF0 ? 3 : 4; }

void append_escaped(std::string& out, std::string_view s, bool ascii) {
    const size_t old = out.size();
    out.resize(old + json::escape_bound(s.size()));
    char* end = ascii ? json::escape_ascii(out.data() + old, s) : json::escape(out.data() + old, s);
    out.resize(static_cast<size_t>(end - out.data()));
}

// What the thinking's text leaves open, as Basalt's CodeTracker follows it: a code fence, an indented code block, the
// backtick runs of the paragraph, the current line. A <tool_call> in the thinking opens a call only at the start of
// a line outside code. Kept as counters per line, so text of any length costs one pass.
class CodeTracker {
public:
    void reset() { *this = CodeTracker(); }

    void feed(std::string_view text) {
        for (size_t i = 0; i < text.size();) {
            const auto b = static_cast<unsigned char>(text[i]);
            if (b == '\n') {
                end_line();
                ++i;
                continue;
            }
            const size_t k = std::min(char_len(b), text.size() - i);
            add(b, py::space_at(text, i) != 0);
            i += k;
        }
    }

    bool call_may_open() const { return blank_ && !in_code(); }

private:
    bool starts_indented() const { return first_tab_ || lead_spaces_ >= 4; }

    bool in_code() const {
        if (fence_len_ != 0) return true;
        if ((prev_blank_ || indented_) && starts_indented()) return true;
        if (par_runs_ % 2 == 1 && par_open_) return line_runs_ % 2 == 0;
        return line_runs_ % 2 == 1;
    }

    // One character of the current line (`b`: its first byte, enough to tell the ASCII characters that matter).
    void add(unsigned char b, bool space) {
        if (chars_ == 0) first_tab_ = b == '\t';
        if (chars_ == lead_spaces_ && b == ' ') ++lead_spaces_;
        ++chars_;
        if (b == '`') {
            if (!in_run_) ++line_runs_;
            in_run_ = true;
        } else {
            in_run_ = false;
        }
        last_backtick_ = b == '`';
        if (blank_) {   // s = line.lstrip(): its first character and the run of it
            if (space) return;
            blank_ = false;
            lead_ = b;
            lead_run_ = 1;
            in_lead_run_ = true;
            return;
        }
        if (in_lead_run_) {
            if (b == lead_) {
                ++lead_run_;
                return;
            }
            in_lead_run_ = false;
        }
        if (!space) after_text_ = true;
        if (b == lead_) {
            if (++after_run_ >= 3) after_triple_ = true;
        } else {
            after_run_ = 0;
        }
    }

    void end_line() {
        const bool fenced = fence_len_ != 0;
        const bool marker = !blank_ && (lead_ == '`' || lead_ == '~') && lead_run_ >= 3;
        if (fenced) {
            const uint32_t run = !blank_ && lead_ == fence_char_ ? lead_run_ : 0;
            if (run >= fence_len_ && !after_text_) {
                fence_len_ = 0;
            } else if (marker && !after_triple_) {
                fence_char_ = lead_;
                fence_len_ = lead_run_;
            }
        } else if (marker) {
            if (!after_triple_) {
                fence_char_ = lead_;
                fence_len_ = lead_run_;
            }
        } else if (blank_) {
            par_runs_ = 0;
            par_open_ = false;
        } else if (line_runs_ != 0) {
            par_runs_ += line_runs_;
            par_open_ = last_backtick_;
        }
        if (fenced || fence_len_ != 0) {
            prev_blank_ = indented_ = false;
        } else if (blank_) {
            prev_blank_ = true;
        } else if (starts_indented()) {
            indented_ = prev_blank_ || indented_;
            prev_blank_ = false;
        } else {
            prev_blank_ = indented_ = false;
        }
        chars_ = lead_spaces_ = line_runs_ = lead_run_ = after_run_ = 0;
        blank_ = true;
        first_tab_ = in_run_ = last_backtick_ = in_lead_run_ = after_text_ = after_triple_ = false;
        lead_ = 0;
    }

    // across lines
    unsigned char fence_char_ = 0;
    uint32_t fence_len_ = 0;
    uint32_t par_runs_ = 0;
    bool par_open_ = false, prev_blank_ = false, indented_ = false;
    // the current line
    uint32_t chars_ = 0, lead_spaces_ = 0, line_runs_ = 0, lead_run_ = 0, after_run_ = 0;
    unsigned char lead_ = 0;
    bool blank_ = true, first_tab_ = false, in_run_ = false, last_backtick_ = false, in_lead_run_ = false;
    bool after_text_ = false, after_triple_ = false;
};

}  // namespace

struct Parser::Impl {
    explicit Impl(const text::Tokenizer& t) : tok(t), utf8(t) {
        think_open_id = tok.special_id(kThinkOpenText);
        think_close_id = tok.special_id(kThinkCloseText);
        call_open_id = tok.special_id(kCallOpenText);
        call_close_id = tok.special_id(kCallCloseText);
        im_end_id = tok.special_id("<|im_end|>");
        eos_id = tok.special_id("</s>");   // generation_config's other end token
    }

    enum class State : uint8_t { reasoning, content, call, ended };
    enum class Phase : uint8_t { name, between, str, raw, done, invalid };
    enum class Find : uint8_t { end, pending, none };   // where a parameter's value ends: there, maybe there, no idea
    enum class Kind : uint8_t { skip, candidate, pending };

    struct Raw {
        EventKind kind;
        EndReason reason;
        bool complete;
        uint32_t call;
        size_t off, len, name_off, name_len, raw_off, raw_len;
    };
    struct Arg {
        std::string key, json;
    };

    const text::Tokenizer& tok;
    TokenId think_open_id, think_close_id, call_open_id, call_close_id, im_end_id, eos_id;
    std::span<const ToolSpec> tools;
    Unknown unknown = Unknown::call;
    bool think_calls = true;   // a <tool_call> in the thinking may open a call (reset's `think_calls`)
    text::Utf8Stream utf8;
    std::string piece;

    State state = State::content;
    bool think_open = false;   // a call in the thinking ended it early: text up to </think> is still thinking
    bool lead = false;         // drop the newlines that follow a call
    size_t held_nl = 0;        // newlines at the end of the answer so far: the separator if a call follows
    size_t dropped_nl = 0;     // the held newlines of the open call, given back if it turns out to be no call
    bool pending = false;      // a <tool_call> in the thinking, waiting for "<function=" behind it
    std::string pending_text;
    size_t pending_ws = 0;
    CodeTracker track;
    EndReason end_reason = EndReason::stop;
    uint32_t calls_started = 0, calls_done = 0;
    bool cut = false;

    // the open call
    std::string body;
    Phase phase = Phase::name;
    bool quiet = false;        // building the arguments of a cut call without sending pieces
    size_t pos = 0, gt_from = 0;
    uint32_t call_index = 0;
    std::string name;
    std::vector<schema::Properties> props;   // per tool, built when a call first names it (big schemas cost once)
    std::vector<bool> built;
    schema::Properties none;                 // an unknown tool: nothing declared
    const schema::Properties* cur_props = &none;
    std::vector<Arg> args;
    size_t nargs = 0;
    // the open parameter
    std::string key;
    bool ptext = false, pnull = false, reopen = false, vstarted = false;
    size_t vstart = 0, vbegin = 0, emit_pos = 0;
    size_t occ_pos = 0, fallback = npos;          // the search for the value's </parameter>
    size_t la_at = npos, la_ws = 0, la_gt = 0;    // look-ahead behind the occurrence under decision
    size_t qo_pos = 0, qo_start = 0, qo_scan = 0; // quoted "<function=NAME>" openings inside the value
    int qo_stage = 0;
    std::vector<size_t> qo_ends;
    size_t fe_pos = 0;
    std::vector<size_t> fe_ends;                  // "</function>" inside the value
    json::Document doc;
    std::string tmp, value_json, raw_call;   // raw_call: a call as the model wrote it (Event::raw)

    // events of the current call to push() or finish()
    std::vector<Raw> raw;
    std::string buf;

    bool reasoning_like() const { return state == State::reasoning || (state == State::content && think_open); }

    // A call opened in the thinking whose name is not decided yet: if it turns out to be no call, its text so far is
    // thinking (go_invalid), so until then the reply counts as still thinking (in_thinking()).
    bool undecided_think_call() const { return state == State::call && think_open && phase == Phase::name; }

    // Whether a <tool_call> in the thinking may open a call: not when the request's call must come after the thinking
    // (reset's think_calls false), nor when no call could be valid (no tools, and every unknown name is text).
    bool calls_in_thinking() const { return think_calls && !(unknown == Unknown::text && tools.empty()); }

    void event(EventKind kind, std::string_view text, std::string_view nm = {}, std::string_view raw_text = {},
               bool complete = true) {
        if ((kind == EventKind::reasoning || kind == EventKind::content) && !raw.empty() && raw.back().kind == kind &&
            raw.back().off + raw.back().len == buf.size()) {
            buf += text;   // one text event per kind and token
            raw.back().len += text.size();
            return;
        }
        Raw r{kind, end_reason, complete, call_index, buf.size(), text.size(), 0, 0, 0, 0};
        buf += text;
        r.name_off = buf.size();
        r.name_len = nm.size();
        buf += nm;
        r.raw_off = buf.size();
        r.raw_len = raw_text.size();
        buf += raw_text;
        raw.push_back(r);
    }

    void reasoning(std::string_view t) {
        if (t.empty()) return;
        track.feed(t);
        event(EventKind::reasoning, t);
    }

    void args_piece(std::string_view t) {
        if (!quiet) event(EventKind::tool_args, t);
    }

    void reset(bool thinking, std::span<const ToolSpec> t, Unknown u, bool tc) {
        tools = t;
        unknown = u;
        think_calls = tc;
        built.assign(built.size(), false);
        cur_props = &none;
        utf8 = text::Utf8Stream(tok);
        state = thinking ? State::reasoning : State::content;
        think_open = lead = pending = cut = quiet = false;
        held_nl = dropped_nl = 0;
        pending_text.clear();
        track.reset();
        end_reason = EndReason::stop;
        calls_started = calls_done = 0;
        body.clear();
    }

    // ---- the text between the tags ----

    void on_text(std::string_view t) {
        if (t.empty()) return;
        if (state == State::call) {
            body += t;
            scan(false);
            return;
        }
        if (reasoning_like() && pending) {
            pending_text += t;
            check_pending();
            return;
        }
        if (lead) {
            const size_t k = t.find_first_not_of('\n');
            if (k == npos) return;
            t.remove_prefix(k);
            lead = false;
        }
        if (reasoning_like()) {
            reasoning(t);
            return;
        }
        // The template writes the answer, "\n", then the calls: newlines are held until it is clear whether a call
        // follows them.
        const size_t keep = t.find_last_not_of('\n');
        if (keep == npos) {
            held_nl += t.size();
            return;
        }
        flush_newlines();
        event(EventKind::content, t.substr(0, keep + 1));
        held_nl = t.size() - keep - 1;
    }

    void flush_newlines() {
        if (held_nl == 0) return;
        tmp.assign(held_nl, '\n');
        held_nl = 0;
        event(EventKind::content, tmp);
    }

    void on_tag(TokenId id) {
        if (state == State::call) {
            if (id == call_close_id) {
                close_call();
                return;
            }
            if (id == think_close_id && undecided_think_call()) {
                go_invalid();   // no name before </think>: no call, back in the thinking, which this tag ends
                on_tag(id);
                return;
            }
            body += id == think_close_id ? kThinkCloseText : kCallOpenText;
            scan(false);
            return;
        }
        lead = false;
        if (reasoning_like()) {
            if (pending) not_a_call();
            if (id == think_close_id) {
                state = State::content;
                think_open = false;
            } else if (id == call_open_id && calls_in_thinking() && track.call_may_open()) {
                pending = true;   // a call opens here if "<function=" follows
                pending_text.clear();
                pending_ws = 0;
            } else {
                reasoning(id == call_open_id ? kCallOpenText : kCallCloseText);
            }
            return;
        }
        if (id == call_open_id) {
            dropped_nl = held_nl;
            held_nl = 0;
            open_call({});
            return;
        }
        flush_newlines();
        event(EventKind::content, id == think_close_id ? kThinkCloseText : kCallCloseText);
    }

    void check_pending() {
        pending_ws = py::skip_space(pending_text, pending_ws);
        const std::string_view rest = std::string_view(pending_text).substr(pending_ws);
        if (rest.size() >= kFuncOpen.size()) {
            if (rest.starts_with(kFuncOpen)) {
                pending = false;
                think_open = true;   // the call ends the thinking; text after it is thinking up to </think>
                state = State::content;
                track.reset();
                tmp.swap(pending_text);
                open_call(tmp);
            } else {
                not_a_call();
            }
        } else if (!partial(rest, kFuncOpen)) {
            not_a_call();
        }
    }

    void not_a_call() {
        pending = false;
        reasoning(kCallOpenText);
        reasoning(pending_text);
        pending_text.clear();
    }

    // ---- the call ----

    void open_call(std::string_view start) {
        state = State::call;
        phase = Phase::name;
        body.assign(start);
        pos = gt_from = 0;
        nargs = 0;
        scan(false);
    }

    EventKind text_kind() const { return think_open ? EventKind::reasoning : EventKind::content; }

    void go_invalid() {
        phase = Phase::invalid;
        pos = 0;
        if (dropped_nl != 0) {   // no call after all: the newlines before it were text
            tmp.assign(dropped_nl, '\n');
            event(text_kind(), tmp);
        }
        dropped_nl = 0;
        if (think_open) {
            // A call opened in the thinking that is none: its text is thinking, and the reply is back in the thinking
            // as if the <tool_call> had opened nothing (its tags mean there what they mean there).
            reasoning(kCallOpenText);
            reasoning(body);
            body.clear();
            state = State::reasoning;
            think_open = false;
            return;
        }
        event(text_kind(), kCallOpenText);
    }

    void close_call() {
        scan(true);
        dropped_nl = 0;
        if (state == State::reasoning) {   // a call from the thinking that was none (go_invalid): the tag is text
            reasoning(kCallCloseText);
            return;
        }
        const bool valid = phase != Phase::invalid;
        if (valid) {
            raw_call.assign(kCallOpenText);
            raw_call += body;
            raw_call += kCallCloseText;
            event(EventKind::tool_end, args_json(), name, raw_call);
            ++calls_done;
        } else {
            event(text_kind(), kCallCloseText);
        }
        state = State::content;
        lead = valid;   // the newlines after a call go; after a call that became text they are text too
        body.clear();
    }

    bool offered(std::string_view n) const {
        for (const ToolSpec& t : tools)
            if (t.name == n) return true;
        return false;
    }

    const schema::Properties* find_tool(std::string_view n) {
        size_t found = tools.size();
        for (size_t i = 0; i < tools.size(); ++i)
            if (tools[i].name == n) found = i;   // the last of that name, as a Python dict keeps it
        if (found == tools.size()) return &none;
        if (props.size() < tools.size()) props.resize(tools.size());
        if (built.size() < tools.size()) built.resize(tools.size());
        if (!built[found]) {
            props[found].build(tools[found].function);
            built[found] = true;
        }
        return &props[found];
    }

    void begin_param(std::string_view k) {
        key.assign(k);
        const json::Value* s = cur_props->find(key);
        const schema::Kinds kinds = s ? schema::text_kinds(*s) : schema::Kinds{};
        ptext = kinds.text;
        pnull = kinds.null;
        reopen = s == nullptr || kinds.text;
        tmp.assign(nargs == 0 ? "" : ",");
        tmp += '"';
        append_escaped(tmp, key, true);
        tmp += "\":";
        args_piece(tmp);
        occ_pos = qo_pos = fe_pos = vstart = vbegin = emit_pos = pos;
        fallback = la_at = npos;
        qo_stage = 0;
        qo_ends.clear();
        fe_ends.clear();
        vstarted = false;
        if (ptext && !pnull) {
            phase = Phase::str;
            args_piece("\"");
        } else {
            phase = Phase::raw;
        }
    }

    void store_arg(std::string_view json_text) {
        for (size_t i = 0; i < nargs; ++i)
            if (args[i].key == key) {   // a repeated key keeps its place and takes the last value
                args[i].json.assign(json_text);
                return;
            }
        if (args.size() == nargs) args.emplace_back();
        args[nargs].key = key;
        args[nargs].json.assign(json_text);
        ++nargs;
    }

    std::string_view args_json() {
        tmp.assign("{");
        for (size_t i = 0; i < nargs; ++i) {
            if (i) tmp += ", ";
            tmp += '"';
            append_escaped(tmp, args[i].key, false);
            tmp += "\": ";
            tmp += args[i].json;
        }
        tmp += '}';
        return tmp;
    }

    // Where the body ends once the call is closed: Python's parse_tool_call strips the body first.
    size_t body_end() const { return py::rstrip(body).size(); }

    void scan(bool complete) {
        for (;;) {
            switch (phase) {
                case Phase::name: {
                    pos = py::skip_space(body, pos);
                    const std::string_view rest = std::string_view(body).substr(pos);
                    if (rest.size() < kFuncOpen.size()) {
                        if (complete || !partial(rest, kFuncOpen)) go_invalid();
                        else return;
                        continue;
                    }
                    if (!rest.starts_with(kFuncOpen)) {
                        go_invalid();
                        continue;
                    }
                    const size_t gt = body.find('>', std::max(gt_from, pos + kFuncOpen.size()));
                    if (gt == npos) {
                        gt_from = body.size();
                        if (!complete) return;
                        go_invalid();
                        continue;
                    }
                    name.assign(body, pos + kFuncOpen.size(), gt - pos - kFuncOpen.size());
                    if (unknown != Unknown::call && !offered(name) &&
                        (unknown == Unknown::text || !tool_name_like(name))) {
                        go_invalid();   // no call: the text as written (README "How it works", 3.)
                        continue;
                    }
                    call_index = calls_started++;
                    cur_props = find_tool(name);
                    event(EventKind::tool_start, name);
                    args_piece("{");
                    pos = gt + 1;
                    gt_from = 0;
                    phase = Phase::between;
                    continue;
                }
                case Phase::between: {
                    pos = py::skip_space(body, pos);
                    if (at(body, pos, kParamOpen)) {
                        const size_t gt = body.find('>', std::max(gt_from, pos + kParamOpen.size()));
                        if (gt == npos) {
                            gt_from = body.size();
                            if (!complete) return;
                            close_args();   // a parameter whose name never ends: the call ends before it
                            continue;
                        }
                        const std::string_view k = std::string_view(body).substr(pos + kParamOpen.size(),
                                                                                  gt - pos - kParamOpen.size());
                        pos = gt + 1;
                        gt_from = 0;
                        begin_param(k);
                        continue;
                    }
                    if (at(body, pos, kFuncClose)) {
                        pos += kFuncClose.size();
                        close_args();
                        continue;
                    }
                    const std::string_view rest = std::string_view(body).substr(pos);
                    if (partial(rest, kParamOpen) || partial(rest, kFuncClose)) {
                        if (!complete) return;
                        close_args();
                        continue;
                    }
                    // text that is no tag: skipped up to the next tag
                    const size_t next = std::min(body.find(kParamOpen, pos), body.find(kFuncClose, pos));
                    if (next != npos) {
                        pos = next;
                        continue;
                    }
                    if (complete) {
                        close_args();
                        continue;
                    }
                    pos = std::max(pos, body.size() - std::min<size_t>(body.size(), kParamOpen.size() - 1));
                    return;
                }
                case Phase::str:
                case Phase::raw:
                    if (!value_step(complete)) return;
                    continue;
                case Phase::done:
                    return;
                case Phase::invalid:
                    if (pos < body.size()) event(text_kind(), std::string_view(body).substr(pos));
                    pos = body.size();
                    return;
            }
        }
    }

    void close_args() {
        args_piece("}");
        phase = Phase::done;
    }

    // ---- the end of a parameter's value ----

    Kind classify(size_t occ, bool complete) {
        if (la_at != occ) {
            la_at = occ;
            la_ws = occ + kParamClose.size();
            la_gt = 0;
        }
        la_ws = py::skip_space(body, la_ws);
        const size_t w = la_ws;
        if (w == body.size()) return complete ? Kind::candidate : Kind::pending;
        if (at(body, w, kParamOpen)) {
            const size_t gt = body.find('>', std::max(la_gt, w + kParamOpen.size()));
            if (gt == npos) {
                la_gt = body.size();
                return complete ? Kind::candidate : Kind::pending;
            }
            if (!reopen) return Kind::candidate;
            const std::string_view other =
                py::strip(std::string_view(body).substr(w + kParamOpen.size(), gt - w - kParamOpen.size()));
            return other == py::strip(key) ? Kind::skip : Kind::candidate;   // the same parameter reopened: text
        }
        if (at(body, w, kFuncClose)) return Kind::candidate;
        const std::string_view rest = std::string_view(body).substr(w);
        if (partial(rest, kParamOpen) || partial(rest, kFuncClose)) return complete ? Kind::candidate : Kind::pending;
        return Kind::skip;   // text follows: the tag is part of the value
    }

    void scan_quoted() {
        const size_t n = body.size();
        for (;;) {
            if (qo_stage == 0) {
                const size_t s = body.find(kFuncOpen, qo_pos);
                if (s == npos) {
                    qo_pos = std::max(qo_pos, n - std::min(n, kFuncOpen.size() - 1));
                    return;
                }
                qo_start = s;
                qo_scan = s + kFuncOpen.size();
                qo_stage = 1;
            }
            if (qo_stage == 1) {   // [^<>\s]+ then '>'
                size_t i = qo_scan;
                while (i < n && body[i] != '<' && body[i] != '>' && py::space_at(body, i) == 0)
                    i += std::min(char_len(static_cast<unsigned char>(body[i])), n - i);
                if (i == n) {
                    qo_scan = i;
                    return;
                }
                if (i == qo_start + kFuncOpen.size() || body[i] != '>') {
                    qo_stage = 0;
                    qo_pos = qo_start + 1;
                    continue;
                }
                qo_scan = i + 1;
                qo_stage = 2;
            }
            const size_t i = py::skip_space(body, qo_scan);   // \s* then <parameter= or </function>
            if (i == n) {
                qo_scan = i;
                return;
            }
            if (at(body, i, kParamOpen) || at(body, i, kFuncClose)) {
                qo_ends.push_back(i + kParamOpen.size());
                qo_pos = i + kParamOpen.size();
                qo_stage = 0;
                continue;
            }
            const std::string_view rest = std::string_view(body).substr(i);
            if (partial(rest, kParamOpen) || partial(rest, kFuncClose)) {
                qo_scan = i;
                return;
            }
            qo_stage = 0;
            qo_pos = qo_start + 1;
        }
    }

    // The </parameter> at `occ` may close this value only if every quoted call opened before it inside the value
    // has been closed by a </function>: a value that quotes a whole call keeps that call's tags.
    bool quoted_ok(size_t occ) {
        scan_quoted();
        if (qo_ends.empty()) return true;
        const size_t n = body.size();
        for (size_t s; (s = body.find(kFuncClose, fe_pos)) != npos;) {
            fe_ends.push_back(s + kFuncClose.size());
            fe_pos = s + kFuncClose.size();
        }
        fe_pos = std::max(fe_pos, n - std::min(n, kFuncClose.size() - 1));
        const auto q = std::upper_bound(qo_ends.begin(), qo_ends.end(), occ) - qo_ends.begin();
        const auto f = std::upper_bound(fe_ends.begin(), fe_ends.end(), occ) - fe_ends.begin();
        return q <= f;
    }

    std::pair<Find, size_t> find_end(bool complete) {
        for (;;) {
            const size_t occ = body.find(kParamClose, occ_pos);
            if (occ == npos) {
                occ_pos = std::max(occ_pos, body.size() - std::min(body.size(), kParamClose.size() - 1));
                if (fallback != npos) return {complete ? Find::end : Find::pending, fallback};
                return {Find::none, 0};
            }
            const Kind kind = classify(occ, complete);
            if (kind == Kind::skip) {
                occ_pos = occ + 1;
                continue;
            }
            if (quoted_ok(occ)) return {kind == Kind::candidate ? Find::end : Find::pending, occ};
            if (kind == Kind::pending) return {Find::pending, fallback != npos ? fallback : occ};
            if (fallback == npos) fallback = occ;   // the end if no later one fits and the call ends
            occ_pos = occ + 1;
        }
    }

    // The value as JSON: text for a string parameter ("null" or "None" is null where null is a type), else JSON when
    // it reads as JSON, else Python's True, False and None (the template prints scalars with Python's str(), so the
    // model sees them so in earlier calls) as true, false and null, else text.
    void decode_value(std::string_view v, std::string& out) {
        out.clear();
        if (!ptext && doc.parse(v) && json::dump(doc.root(), out, {.ensure_ascii = false}) == json::Errc::ok) return;
        out.clear();
        const std::string_view w = py::strip(v);
        if (ptext && pnull && (w == "null" || w == "None")) {
            out = "null";
            return;
        }
        if (!ptext && (w == "True" || w == "False" || w == "None")) {
            out = w == "True" ? "true" : w == "False" ? "false" : "null";
            return;
        }
        out += '"';
        append_escaped(out, v, false);
        out += '"';
    }

    // Moves the open value on; true when it ended (back to `between`).
    bool value_step(bool complete) {
        const auto [found, end] = find_end(complete);
        if (phase == Phase::raw) {
            if (found != Find::end && !complete) return false;
            size_t stop = found == Find::end ? end : std::max(vstart, body_end());
            size_t from = vstart;
            if (from < stop && body[from] == '\n') ++from;
            if (stop > from && body[stop - 1] == '\n') --stop;
            std::string& json_text = value_json;   // reused: no allocation per value once warm
            json_text.clear();
            decode_value(std::string_view(body).substr(from, stop - from), json_text);
            args_piece(json_text);
            store_arg(json_text);
            pos = found == Find::end ? end + kParamClose.size() : body.size();
            phase = Phase::between;
            return true;
        }
        if (!vstarted) {   // the newline after <parameter=NAME> is not part of the value
            if (vstart < body.size()) {
                if (body[vstart] == '\n') vbegin = emit_pos = vstart + 1;
                vstarted = true;
            } else if (!complete) {
                return false;
            }
        }
        if (found == Find::end || complete) {
            size_t stop = found == Find::end ? end : body_end();
            stop = std::max(stop, emit_pos);
            if (stop > emit_pos && body[stop - 1] == '\n') --stop;
            tmp.clear();
            append_escaped(tmp, std::string_view(body).substr(emit_pos, stop - emit_pos), true);
            tmp += '"';
            args_piece(tmp);
            std::string& json_text = value_json;
            json_text.assign("\"");
            append_escaped(json_text, std::string_view(body).substr(vbegin, std::max(stop, vbegin) - vbegin), false);
            json_text += '"';
            store_arg(json_text);
            pos = found == Find::end ? end + kParamClose.size() : body.size();
            phase = Phase::between;
            return true;
        }
        size_t limit = found == Find::pending ? end : body.size() - py::partial_suffix(body, kParamClose);
        if (limit > emit_pos && body[limit - 1] == '\n') --limit;   // maybe the newline before </parameter>
        if (limit > emit_pos) {
            tmp.clear();
            append_escaped(tmp, std::string_view(body).substr(emit_pos, limit - emit_pos), true);
            args_piece(tmp);
            emit_pos = limit;
        }
        return false;
    }

    // ---- the end of the reply ----

    void end_reply(EndReason reason) {
        piece.clear();
        utf8.finish(piece);
        on_text(piece);
        if (pending) not_a_call();
        if (state != State::call) flush_newlines();
        if (state == State::call) {
            if (phase == Phase::name) {   // no function name yet: the text as written
                scan(true);
            } else if (phase == Phase::done) {   // only </tool_call> is missing
                raw_call.assign(kCallOpenText);
                raw_call += body;
                event(EventKind::tool_end, args_json(), name, raw_call);
                ++calls_done;
            } else if (phase != Phase::invalid) {
                quiet = true;   // the client has the pieces so far; the arguments as far as they go
                scan(true);
                quiet = false;
                std::string raw_text(kCallOpenText);
                raw_text += body;
                event(EventKind::tool_end, args_json(), name, raw_text, false);
                cut = true;
            }
        }
        end_reason = reason;
        state = State::ended;
        event(EventKind::end, {});
    }

    void publish(std::vector<Event>& out) {
        out.clear();
        for (const Raw& r : raw) {
            Event e;
            e.kind = r.kind;
            e.reason = r.reason;
            e.complete = r.complete;
            e.call = r.call;
            e.text = std::string_view(buf).substr(r.off, r.len);
            e.name = std::string_view(buf).substr(r.name_off, r.name_len);
            e.raw = std::string_view(buf).substr(r.raw_off, r.raw_len);
            out.push_back(e);
        }
    }
};

bool tool_name_like(std::string_view name) noexcept {
    if (name.empty() || name.size() > 128) return false;
    for (const char c : name)
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.'))
            return false;
    return true;
}

Parser::Parser(const text::Tokenizer& tok) : impl_(std::make_unique<Impl>(tok)) { impl_->reset(true, {}, Unknown::call, true); }
Parser::~Parser() = default;

void Parser::reset(bool thinking, std::span<const ToolSpec> tools, Unknown unknown, bool think_calls) {
    impl_->reset(thinking, tools, unknown, think_calls);
}

bool Parser::push(TokenId id, std::vector<Event>& out) {
    Impl& p = *impl_;
    p.raw.clear();
    p.buf.clear();
    if (p.state == Impl::State::ended) {
        out.clear();
        return false;
    }
    if (id == p.im_end_id || id == p.eos_id) {
        p.end_reply(EndReason::stop);
        p.publish(out);
        return true;
    }
    p.piece.clear();
    if (id == p.think_close_id || id == p.call_open_id || id == p.call_close_id) {
        p.utf8.finish(p.piece);   // a control token ends a character its text left unfinished
        p.on_text(p.piece);
        p.on_tag(id);
    } else if (id == p.think_open_id) {
        p.utf8.finish(p.piece);
        p.piece += kThinkOpenText;   // no meaning in a reply: its text
        p.on_text(p.piece);
    } else {
        p.utf8.push(id, p.piece);
        p.on_text(p.piece);
    }
    p.publish(out);
    return false;
}

void Parser::finish(EndReason reason, std::vector<Event>& out) {
    Impl& p = *impl_;
    p.raw.clear();
    p.buf.clear();
    if (p.state != Impl::State::ended) p.end_reply(reason);
    p.publish(out);
}

bool Parser::ended() const noexcept { return impl_->state == Impl::State::ended; }
bool Parser::in_thinking() const noexcept { return impl_->reasoning_like() || impl_->undecided_think_call(); }
uint32_t Parser::calls_complete() const noexcept { return impl_->calls_done; }
bool Parser::call_cut() const noexcept { return impl_->cut; }

std::string_view Parser::finish_reason() const noexcept {
    const Impl& p = *impl_;
    if (p.state == Impl::State::ended && p.end_reason == EndReason::length) return "length";
    if (p.state == Impl::State::ended && p.end_reason == EndReason::stop && p.calls_done > 0 && !p.cut &&
        p.calls_done == p.calls_started)
        return "tool_calls";
    return "stop";
}

}  // namespace fp4::chat
