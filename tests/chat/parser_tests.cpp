// The reply parser on its own: round trips (an assistant turn the encoder wrote, fed back token by token, gives its
// parts back), the same replies cut into tokens at every place, hand-made replies with partial tags, several calls and
// malformed calls, and random token streams that must keep every invariant.
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "src/chat/pytext.h"
#include "src/chat/schema.h"
#include "src/json/writer.h"
#include "tests/chat/check.h"

namespace fp4::chat::test {

namespace {

// Tools of the parser tests: their schemas decide which values stay text.
constexpr std::string_view kTools = R"([
 {"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {
   "cmd": {"type": "string"}, "n": {"type": "integer"}, "flag": {"type": "boolean"}, "obj": {"type": "object"},
   "u": {"type": ["string", "null"]}, "e": {"enum": ["a", "b"]}, "list": {"type": "array"},
   "any": {"anyOf": [{"type": "string"}, {"type": "null"}]}}}}},
 {"type": "function", "function": {"name": "write_file", "parameters": {"type": "object", "properties": {
   "path": {"type": "string"}, "content": {"type": "string"}}}}},
 {"type": "function", "function": {"name": "größe", "parameters": {"oneOf": [
   {"type": "object", "properties": {"x": {"type": "string"}}},
   {"type": "object", "properties": {"x": {"type": "number"}, "y": {"$ref": "#/$defs/s"}}}],
   "$defs": {"s": {"type": "string"}}}}}
])";

struct Tools {
    std::string text{kTools};
    json::Document doc;
    std::vector<ToolSpec> specs;
    Tools() {
        doc.parse(text);
        for (const json::Value& t : doc.root().items()) specs.push_back({t["function"]["name"].as_string(), t["function"]});
    }
};

// Token ids from a script of text (tokenized plainly) and control tokens.
struct Ids {
    const text::Tokenizer& tok;
    std::vector<TokenId> v;
    Ids& t(std::string_view s) {
        tok.encode(s, v);
        return *this;
    }
    Ids& c(std::string_view special) {
        v.push_back(tok.special_id(special));
        return *this;
    }
};

bool parse_equal(std::string_view a, std::string_view b) {
    json::Document da, db;
    return da.parse(a) && db.parse(b) && schema::equal(da.root(), db.root());
}

// Python's json.dumps(value, ensure_ascii=False) of a parsed JSON text.
std::string python_dump(std::string_view text) {
    json::Document d;
    std::string out;
    if (d.parse(text)) json::dump(d.root(), out, {.ensure_ascii = false});
    return out;
}

// Same reading: text, calls (name, final arguments, completeness), finish.
bool same_reply(const Reply& a, const Reply& b, std::string& why) {
    if (a.reasoning != b.reasoning) why = "reasoning \"" + a.reasoning + "\" vs \"" + b.reasoning + "\"";
    else if (a.content != b.content) why = "content \"" + a.content + "\" vs \"" + b.content + "\"";
    else if (a.calls.size() != b.calls.size()) why = "number of calls";
    else if (a.finish != b.finish) why = "finish " + a.finish + " vs " + b.finish;
    for (size_t i = 0; why.empty() && i < a.calls.size(); ++i)
        if (a.calls[i].name != b.calls[i].name || a.calls[i].args != b.calls[i].args ||
            a.calls[i].complete != b.calls[i].complete || !parse_equal(a.calls[i].streamed, b.calls[i].streamed))
            why = "call " + std::to_string(i) + ": " + a.calls[i].name + " " + a.calls[i].args + " / " +
                  a.calls[i].streamed + " vs " + b.calls[i].name + " " + b.calls[i].args + " / " + b.calls[i].streamed;
    return why.empty();
}

// What every reply must satisfy, whatever the model wrote.
bool invariants(const Reply& r, std::string& why) {
    for (const Reply::Call& c : r.calls) {
        json::Document d;
        if (!d.parse(c.args) || !d.root().is_object()) {
            why = "final arguments are no JSON object: " + c.args;
            return false;
        }
        if (python_dump(c.args) != c.args) {
            why = "final arguments are not as json.dumps prints them: " + c.args;
            return false;
        }
        if (c.complete && !parse_equal(c.streamed, c.args)) {
            why = "streamed pieces " + c.streamed + " do not say " + c.args;
            return false;
        }
        if (!c.complete && !c.raw.starts_with("<tool_call>")) {
            why = "a cut call without its raw text";
            return false;
        }
    }
    for (const std::string* s : {&r.reasoning, &r.content}) {
        json::Document d;
        std::string q = "\"";
        q.reserve(s->size() + 2);
        for (char ch : *s) {   // valid UTF-8: as a JSON string it must parse (control bytes escaped)
            if (static_cast<unsigned char>(ch) < 0x20 || ch == '"' || ch == '\\') {
                char e[8];
                std::snprintf(e, sizeof e, "\\u%04x", static_cast<unsigned char>(ch));
                q += e;
            } else {
                q += ch;
            }
        }
        q += '"';
        if (!d.parse(q)) {
            why = "text is not valid UTF-8";
            return false;
        }
    }
    return true;
}

struct Case {
    const char* name;
    bool thinking;
    std::vector<TokenId> ids;
    bool cap;   // ended by the token cap
    const char* reasoning;
    const char* content;
    std::vector<std::pair<const char*, const char*>> calls;   // name, final arguments
    const char* finish;
    bool cut = false;   // the last call is incomplete
};

}  // namespace

void test_parser(const text::Tokenizer& tok) {
    const double t0 = now_s();
    Tools tools;
    Encoder enc(tok);
    Parser parser(tok);
    std::vector<TokenId> byte_id(256, -1);   // the token of each single byte
    for (TokenId id = tok.special_count(); id < tok.vocab_size(); ++id)
        if (tok.token_bytes(id).size() == 1) byte_id[static_cast<unsigned char>(tok.token_bytes(id)[0])] = id;
    const auto run = [&](bool thinking, const std::vector<TokenId>& ids, bool cap = false) {
        parser.reset(thinking, tools.specs);
        Reply r;
        feed(parser, ids, r, cap);
        return r;
    };
    // The same reply with every text token replaced by its bytes, one token each (splits inside characters too).
    const auto bytewise = [&](const std::vector<TokenId>& ids) {
        std::vector<TokenId> out;
        for (TokenId id : ids) {
            if (tok.is_special(id)) out.push_back(id);
            else
                for (char ch : tok.token_bytes(id)) out.push_back(byte_id[static_cast<unsigned char>(ch)]);
        }
        return out;
    };

    // ---- round trips ----
    std::mt19937 rng(7);
    const char* texts[] = {"plain words", "Grüße 数学 🙂", "a</parameter>b", "<parameter=x>", "x < y > z", "\nlead",
                           "trail\n", "line1\nline2\n\nline3", "quote \" and \\ back", "{\"k\": [1, 2]}", "   ",
                           "</function> inside", "tab\there", "\n\n", "<function=f>", "`code` ```fence```"};
    const auto pick = [&] { return std::string(texts[rng() % std::size(texts)]); };
    const auto jstr = [](std::string_view s) {
        std::string o = "\"";
        const size_t old = o.size();
        o.resize(old + json::escape_bound(s.size()));
        o.resize(static_cast<size_t>(json::escape(o.data() + old, s) - o.data()));
        return o + "\"";
    };
    int trips = 0, trips_ok = 0, splits = 0, splits_ok = 0;
    for (int n = 0; n < 300; ++n) {
        // an assistant message with thinking, an answer and up to three calls
        const std::string reasoning = n % 3 == 0 ? "" : pick() + " " + pick();
        const std::string content = n % 4 == 0 ? "" : pick() + pick();
        std::string calls_json, expected_args[3];
        const int ncalls = static_cast<int>(rng() % 4);
        const char* names[3];
        for (int c = 0; c < ncalls; ++c) {
            std::string args;
            if (rng() % 2) {
                names[c] = "bash";
                args = "{\"cmd\": " + jstr(pick()) + ", \"n\": " + std::to_string(rng() % 1000) +
                       ", \"flag\": " + (rng() % 2 ? "true" : "false") + ", \"obj\": {\"a\": [1, 2.5, null, \"x\"]}" +
                       ", \"u\": " + (rng() % 2 ? "null" : jstr(pick())) + ", \"list\": []}";
            } else if (rng() % 2) {
                names[c] = "write_file";
                args = "{\"path\": " + jstr(pick()) + ", \"content\": " + jstr(pick() + "\n" + pick()) + "}";
            } else {
                names[c] = "größe";
                args = "{\"x\": " + std::to_string(rng() % 50) + ".5, \"y\": " + jstr(pick()) + "}";
            }
            expected_args[c] = python_dump(args);
            if (c) calls_json += ",";
            calls_json += "{\"id\": \"c" + std::to_string(c) + "\", \"type\": \"function\", \"function\": {\"name\": \"" +
                          names[c] + "\", \"arguments\": " + jstr(args) + "}}";
        }
        const std::string request = "{\"messages\": [{\"role\": \"user\", \"content\": \"go\"}, {\"role\": \"assistant\", "
                                    "\"reasoning_content\": " + jstr(reasoning) + ", \"content\": " + jstr(content) +
                                    ", \"tool_calls\": [" + calls_json + "]}], \"tools\": " + std::string(kTools) + "}";
        json::Document d;
        if (!expect(d.parse(request), "round trip %d: request does not parse", n)) continue;
        Prompt p;
        std::string error;
        EncodeOptions eo;
        eo.add_generation_prompt = false;
        if (!expect(enc.encode(d.root(), p, &error, eo), "round trip %d: %s", n, error.c_str())) continue;
        // the reply as the model writes it: after "<|im_start|>assistant\n<think>" up to and with <|im_end|>
        const Turn& turn = p.turns.back();
        std::vector<TokenId> reply(p.ids.begin() + turn.token_begin, p.ids.begin() + turn.token_end - 1);
        const TokenId think = tok.special_id("<think>");
        const size_t open = static_cast<size_t>(std::find(reply.begin(), reply.end(), think) - reply.begin());
        reply.erase(reply.begin(), reply.begin() + static_cast<ptrdiff_t>(open + 1));
        Reply r = run(true, reply);
        ++trips;
        bool ok = r.reasoning == std::string(py::strip(reasoning)) && r.calls.size() == static_cast<size_t>(ncalls) &&
                  r.finish == (ncalls ? "tool_calls" : "stop");
        // the answer: stripped on the way in after thinking; without thinking the template keeps its leading white
        // space ("<think></think>" + content, stripped as a whole). The "\n" before the calls is no answer text.
        const bool has_thinking = !py::strip(reasoning).empty();
        ok = ok && r.content == std::string(has_thinking ? py::strip(content) : py::rstrip(content));
        for (int c = 0; ok && c < ncalls; ++c)
            ok = r.calls[static_cast<size_t>(c)].name == names[c] && r.calls[static_cast<size_t>(c)].args == expected_args[c] &&
                 parse_equal(r.calls[static_cast<size_t>(c)].streamed, expected_args[c]);
        std::string why;
        ok = ok && invariants(r, why);
        trips_ok += ok;
        if (!ok) {
            std::string got;
            for (const auto& c : r.calls) got += " | " + c.name + " " + c.args + " / " + c.streamed;
            expect(false, "round trip %d: reasoning [%s] content [%s] calls%s %s", n, r.reasoning.c_str(), r.content.c_str(),
                   got.c_str(), why.c_str());
            continue;
        }
        expect(true, "");
        // every split: one token per byte, and each text token cut in two at every character boundary
        const auto check = [&](const std::vector<TokenId>& ids, const char* how) {
            ++splits;
            std::string w;
            const bool same = same_reply(run(true, ids), r, w);
            splits_ok += same;
            expect(same, "round trip %d %s: %s", n, how, w.c_str());
        };
        check(bytewise(reply), "byte by byte");
        if (n % 10 == 0) {
            std::string all;
            for (size_t i = 0; i < reply.size(); ++i) {
                if (tok.is_special(reply[i])) continue;
                const std::string_view b = tok.token_bytes(reply[i]);
                for (size_t k = 1; k < b.size(); ++k) {
                    std::vector<TokenId> ids(reply.begin(), reply.begin() + static_cast<ptrdiff_t>(i));
                    for (size_t j = 0; j < k; ++j) ids.push_back(byte_id[static_cast<unsigned char>(b[j])]);
                    for (size_t j = k; j < b.size(); ++j) ids.push_back(byte_id[static_cast<unsigned char>(b[j])]);
                    ids.insert(ids.end(), reply.begin() + static_cast<ptrdiff_t>(i) + 1, reply.end());
                    check(ids, "split");
                }
            }
        }
    }

    // ---- hand-made replies ----
    const auto ids = [&] { return Ids{tok, {}}; };
    const std::string call_ls = "\n<function=bash>\n<parameter=cmd>\nls\n</parameter>\n</function>\n";
    std::vector<Case> cases = {
        {"plain answer", false, ids().t("Hello there.").c("<|im_end|>").v, false, "", "Hello there.", {}, "stop"},
        {"thinking then answer", true, ids().t("Hmm.\n").c("</think>").t("\n\nYes.").c("<|im_end|>").v, false, "Hmm.\n",
         "\n\nYes.", {}, "stop"},
        {"one call", false, ids().c("<tool_call>").t(call_ls).c("</tool_call>").c("<|im_end|>").v, false, "", "",
         {{"bash", R"({"cmd": "ls"})"}}, "tool_calls"},
        {"text, call, the newlines around it dropped, text", false,
         ids().t("Let me look.\n\n").c("<tool_call>").t(call_ls).c("</tool_call>").t("\n\nMore").c("<|im_end|>").v,
         false, "", "Let me look.More", {{"bash", R"({"cmd": "ls"})"}}, "tool_calls"},
        {"the answer, \"\\n\", a call: as the template writes it", false,
         ids().t("Let me look.\n").c("<tool_call>").t(call_ls).c("</tool_call>").t("\n").c("<|im_end|>").v, false, "",
         "Let me look.", {{"bash", R"({"cmd": "ls"})"}}, "tool_calls"},
        {"newlines at the end of the answer stay", false, ids().t("Done.\n\n").c("<|im_end|>").v, false, "", "Done.\n\n",
         {}, "stop"},
        {"newlines before a call that is none stay", false,
         ids().t("Hi\n").c("<tool_call>").t("hello").c("</tool_call>").c("<|im_end|>").v, false, "",
         "Hi\n<tool_call>hello</tool_call>", {}, "stop"},
        {"newlines before a call cut at the token cap before its name stay", false,
         ids().t("Hi\n\n").c("<tool_call>").t("\n<func").v, true, "", "Hi\n\n<tool_call>\n<func", {}, "length"},
        {"three calls", false,
         ids().t("Plan:\n").c("<tool_call>").t(call_ls).c("</tool_call>").t("\n").c("<tool_call>").t(call_ls)
             .c("</tool_call>").t("\n").c("<tool_call>").t("\n<function=write_file>\n<parameter=path>\nb\n</parameter>\n"
                                                         "</function>\n").c("</tool_call>").t("\n").c("<|im_end|>").v,
         false, "", "Plan:", {{"bash", R"({"cmd": "ls"})"}, {"bash", R"({"cmd": "ls"})"}, {"write_file", R"({"path": "b"})"}},
         "tool_calls"},
        {"unterminated call at the end token", false,
         ids().t("Hi").c("<tool_call>").t("\n<function=bash>\n<parameter=cmd>\nls -l").c("<|im_end|>").v, false, "", "Hi",
         {{"bash", R"({"cmd": "ls -l"})"}}, "stop", true},
        {"unterminated call at the token cap", false,
         ids().c("<tool_call>").t("\n<function=bash>\n<parameter=cmd>\nls -l").v, true, "", "",
         {{"bash", R"({"cmd": "ls -l"})"}}, "length", true},
        {"only </tool_call> missing", false, ids().c("<tool_call>").t(call_ls).c("<|im_end|>").v, false, "", "",
         {{"bash", R"({"cmd": "ls"})"}}, "tool_calls"},
        {"no </function>", false,
         ids().c("<tool_call>").t("\n<function=bash>\n<parameter=cmd>\nls\n</parameter>\n").c("</tool_call>").c("<|im_end|>").v,
         false, "", "", {{"bash", R"({"cmd": "ls"})"}}, "tool_calls"},
        {"garbage call body", false, ids().c("<tool_call>").t("hello world").c("</tool_call>").t(" after").c("<|im_end|>").v,
         false, "", "<tool_call>hello world</tool_call> after", {}, "stop"},
        {"short garbage call body", false, ids().c("<tool_call>").t("hi").c("</tool_call>").c("<|im_end|>").v, false, "",
         "<tool_call>hi</tool_call>", {}, "stop"},
        {"call name never closed", false, ids().c("<tool_call>").t("\n<function=bash").c("</tool_call>").c("<|im_end|>").v,
         false, "", "<tool_call>\n<function=bash</tool_call>", {}, "stop"},
        {"garbage before the parameters", false,
         ids().c("<tool_call>").t("\n<function=bash>\ngarbage here\n<parameter=cmd>\nls\n</parameter>\n<parameter=n>\n5\n"
                                  "</parameter>\n</function>\n").c("</tool_call>").c("<|im_end|>").v,
         false, "", "", {{"bash", R"({"cmd": "ls", "n": 5})"}}, "tool_calls"},
        {"text after </parameter> keeps the tag in the value", false,
         ids().c("<tool_call>").t("\n<function=bash>\n<parameter=cmd>\nls\n</parameter>\ngarbage here\n<parameter=n>\n5\n"
                                  "</parameter>\n</function>\n").c("</tool_call>").c("<|im_end|>").v,
         false, "", "", {{"bash", R"({"cmd": "ls\n</parameter>\ngarbage here\n<parameter=n>\n5"})"}}, "tool_calls"},
        {"values by schema", false,
         ids().c("<tool_call>").t("\n<function=bash>\n<parameter=n>\n5\n</parameter>\n<parameter=flag>\ntrue\n</parameter>\n"
                                  "<parameter=obj>\n{\"a\": [1, 2]}\n</parameter>\n<parameter=u>\nnull\n</parameter>\n"
                                  "<parameter=e>\nb\n</parameter>\n<parameter=cmd>\n42\n</parameter>\n</function>\n")
             .c("</tool_call>").c("<|im_end|>").v,
         false, "", "", {{"bash", R"({"n": 5, "flag": true, "obj": {"a": [1, 2]}, "u": null, "e": "b", "cmd": "42"})"}},
         "tool_calls"},
        {"Python's True, False and None, as the template prints them", false,
         ids().c("<tool_call>").t("\n<function=bash>\n<parameter=flag>\nTrue\n</parameter>\n<parameter=u>\nNone\n"
                                  "</parameter>\n<parameter=n>\nNone\n</parameter>\n<parameter=any>\nFalse\n</parameter>\n"
                                  "<parameter=cmd>\nTrue\n</parameter>\n<parameter=zz>\n False \n</parameter>\n</function>\n")
             .c("</tool_call>").c("<|im_end|>").v,
         false, "", "",
         {{"bash", R"({"flag": true, "u": null, "n": null, "any": "False", "cmd": "True", "zz": false})"}}, "tool_calls"},
        {"a nullable text: null and None are null, other text stays", false,
         ids().c("<tool_call>").t("\n<function=bash>\n<parameter=u>\nnull\n</parameter>\n</function>\n").c("</tool_call>")
             .c("<tool_call>").t("\n<function=bash>\n<parameter=u>\nNonesuch\n</parameter>\n</function>\n")
             .c("</tool_call>").v,
         false, "", "", {{"bash", R"({"u": null})"}, {"bash", R"({"u": "Nonesuch"})"}}, "tool_calls"},
        {"a tag cut short at the token cap stays in the value", false,
         ids().c("<tool_call>").t("\n<function=bash>\n<parameter=cmd>\nls\n</param").v, true, "", "",
         {{"bash", R"({"cmd": "ls\n</param"})"}}, "length", true},
        {"</s> inside a call", false,
         ids().c("<tool_call>").t("\n<function=bash>\n<parameter=cmd>\nls").c("</s>").v, false, "", "",
         {{"bash", R"({"cmd": "ls"})"}}, "stop", true},
        {"a number that is no number stays text", false,
         ids().c("<tool_call>").t("\n<function=bash>\n<parameter=n>\nfive\n</parameter>\n</function>\n").c("</tool_call>").v,
         false, "", "", {{"bash", R"({"n": "five"})"}}, "tool_calls"},
        {"a repeated parameter keeps its place and takes the last value", false,
         ids().c("<tool_call>").t("\n<function=bash>\n<parameter=cmd>\na\n</parameter>\n<parameter=n>\n1\n</parameter>\n"
                                  "<parameter=cmd>\nb\n</parameter>\n</function>\n").c("</tool_call>").v,
         false, "", "", {{"bash", R"({"cmd": "b", "n": 1})"}}, "tool_calls"},
        {"unknown tool: values read as JSON", false,
         ids().c("<tool_call>").t("\n<function=nosuch>\n<parameter=x>\n42\n</parameter>\n<parameter=y>\nhi\n</parameter>\n"
                                  "</function>\n").c("</tool_call>").v,
         false, "", "", {{"nosuch", R"({"x": 42, "y": "hi"})"}}, "tool_calls"},
        {"</parameter> followed by text is part of the value", false,
         ids().c("<tool_call>").t("\n<function=write_file>\n<parameter=content>\na\n</parameter>\nb\n</parameter>\n"
                                  "</function>\n").c("</tool_call>").v,
         false, "", "", {{"write_file", R"({"content": "a\n</parameter>\nb"})"}}, "tool_calls"},
        {"a value quoting a whole call keeps its tags", false,
         ids().c("<tool_call>").t("\n<function=write_file>\n<parameter=content>\n<function=bash>\n<parameter=cmd>\nls\n"
                                  "</parameter>\n</function>\n</parameter>\n</function>\n").c("</tool_call>").v,
         false, "", "",
         {{"write_file", R"({"content": "<function=bash>\n<parameter=cmd>\nls\n</parameter>\n</function>"})"}}, "tool_calls"},
        {"two calls", false,
         ids().c("<tool_call>").t(call_ls).c("</tool_call>").t("\n").c("<tool_call>").t("\n<function=write_file>\n"
                  "<parameter=path>\na.txt\n</parameter>\n<parameter=content>\nx\n</parameter>\n</function>\n").c("</tool_call>").v,
         false, "", "", {{"bash", R"({"cmd": "ls"})"}, {"write_file", R"({"path": "a.txt", "content": "x"})"}}, "tool_calls"},
        {"call in the thinking at the start of a line", true,
         ids().t("Let me check.\n").c("<tool_call>").t(call_ls).c("</tool_call>").t("\nmore thoughts").c("</think>")
             .t("Done").c("<|im_end|>").v,
         false, "Let me check.\nmore thoughts", "Done", {{"bash", R"({"cmd": "ls"})"}}, "tool_calls"},
        {"call in the thinking in the middle of a line", true,
         ids().t("I will call ").c("<tool_call>").t(call_ls).c("</tool_call>").c("</think>").t("x").v, false,
         "I will call <tool_call>\n<function=bash>\n<parameter=cmd>\nls\n</parameter>\n</function>\n</tool_call>", "x", {},
         "stop"},
        {"call in the thinking inside a code fence", true,
         ids().t("Plan:\n```\n").c("<tool_call>").t(call_ls).c("</tool_call>").t("\n```\nok").c("</think>").t("answer").v,
         false, "Plan:\n```\n<tool_call>\n<function=bash>\n<parameter=cmd>\nls\n</parameter>\n</function>\n</tool_call>\n```\nok",
         "answer", {}, "stop"},
        {"<tool_call> in the thinking without a function", true,
         ids().t("Let me\n").c("<tool_call>").t("maybe").c("</think>").v, false, "Let me\n<tool_call>maybe", "", {}, "stop"},
        {"control text where it means nothing", true,
         ids().c("<think>").t("a").c("</tool_call>").c("</think>").c("</think>").c("<think>").c("</tool_call>").v, false,
         "<think>a</tool_call>", "</think><think></tool_call>", {}, "stop"},
        {"</s> ends the reply", false, ids().t("a").c("</s>").t("b").v, false, "", "a", {}, "stop"},
        {"other added tokens are text", true,
         ids().t("x").c("<tool_response>").c("</think>").c("<|im_start|>").t("y").c("[INST]").c("<SPECIAL_42>").v, false,
         "x<tool_response>", "<|im_start|>y[INST]<SPECIAL_42>", {}, "stop"},
        {"token cap in the answer", false, ids().t("abc").v, true, "", "abc", {}, "length"},
        {"a character cut by a control token", true, {byte_id[0xC3], tok.special_id("</think>"), byte_id['x']}, false,
         "\xEF\xBF\xBD", "x", {}, "stop"},
    };
    int hand = 0, hand_ok = 0;
    for (const Case& c : cases) {
        for (int way = 0; way < 2; ++way) {   // as tokenized, and byte by byte
            const Reply r = run(c.thinking, way == 0 ? c.ids : bytewise(c.ids), c.cap);
            bool ok = r.reasoning == c.reasoning && r.content == c.content && r.calls.size() == c.calls.size() &&
                      r.finish == c.finish;
            for (size_t i = 0; ok && i < c.calls.size(); ++i)
                ok = r.calls[i].name == c.calls[i].first && r.calls[i].args == c.calls[i].second &&
                     r.calls[i].complete == !(c.cut && i + 1 == c.calls.size());
            std::string why;
            ok = ok && invariants(r, why);
            ++hand;
            hand_ok += ok;
            if (!ok) {
                std::string got;
                for (const auto& k : r.calls) got += " | " + k.name + " " + k.args + (k.complete ? "" : " (cut)");
                expect(false, "%s%s: reasoning [%s] content [%s] calls%s finish %s %s", c.name, way ? " (bytes)" : "",
                       r.reasoning.c_str(), r.content.c_str(), got.c_str(), r.finish.c_str(), why.c_str());
            } else {
                expect(true, "");
            }
        }
    }
    // tokens after the end change nothing
    {
        parser.reset(false, tools.specs);
        std::vector<Event> ev;
        parser.push(tok.special_id("<|im_end|>"), ev);
        const bool more = parser.push(tok.special_id("<tool_call>"), ev);
        expect(!more && ev.empty() && parser.ended(), "tokens after the end");
    }

    // a string value streams as it comes; held back are only a newline and the start of a possible </parameter>
    {
        parser.reset(false, tools.specs);
        std::vector<Event> ev;
        std::string streamed;
        const auto push_text = [&](std::string_view t) {
            std::vector<TokenId> v;
            tok.encode(t, v);
            for (TokenId id : v) {
                parser.push(id, ev);
                for (const Event& e : ev)
                    if (e.kind == EventKind::tool_args) streamed += e.text;
            }
        };
        parser.push(tok.special_id("<tool_call>"), ev);
        push_text("\n<function=write_file>\n<parameter=content>\nabc def\n</para");
        const bool held = streamed == "{\"content\":\"abc def";
        push_text("graph\n");   // not a tag after all: the held text is sent, but for the newline
        const bool sent = streamed == "{\"content\":\"abc def\\n</paragraph";
        push_text("\n</parameter>\n</function>\n");
        expect(held && sent && streamed == "{\"content\":\"abc def\\n</paragraph\\n\"}",
               "string value streaming: %s", streamed.c_str());
    }

    // a forced call: the server feeds the opening's tokens, then the model's
    {
        const std::string req = "{\"messages\": [{\"role\": \"user\", \"content\": \"x\"}], \"reasoning_effort\": \"off\", "
                                "\"tool_choice\": {\"type\": \"function\", \"function\": {\"name\": \"bash\"}}, \"tools\": " +
                                std::string(kTools) + "}";
        json::Document d;
        Prompt p;
        std::string error;
        const bool ok = d.parse(req) && enc.encode(d.root(), p, &error);
        std::vector<TokenId> v;
        tok.encode_with_special(Encoder::forced_opening(p.forced_tool), v);
        tok.encode("<parameter=cmd>\nls\n</parameter>\n</function>\n", v);
        v.push_back(tok.special_id("</tool_call>"));
        v.push_back(tok.special_id("<|im_end|>"));
        const Reply r = run(p.thinking(), v);
        expect(ok && p.tool_choice == ToolChoice::named && p.forced_tool == "bash" && r.calls.size() == 1 &&
                   r.calls[0].args == R"({"cmd": "ls"})" && r.content.empty() && r.finish == "tool_calls",
               "forced call: %s", error.c_str());
    }

    // tool_choice required: the opening ends at "<function", the model writes "=name>" and the rest
    {
        const std::string req = "{\"messages\": [{\"role\": \"user\", \"content\": \"x\"}], \"reasoning_effort\": \"off\", "
                                "\"tool_choice\": \"required\", \"tools\": " + std::string(kTools) + "}";
        json::Document d;
        Prompt p;
        std::string error;
        const bool ok = d.parse(req) && enc.encode(d.root(), p, &error);
        const std::string opening = Encoder::forced_opening(p.forced_tool);
        std::vector<TokenId> v;
        tok.encode_with_special(opening, v);
        tok.encode("=bash>\n<parameter=cmd>\nls\n</parameter>\n</function>\n", v);
        v.push_back(tok.special_id("</tool_call>"));
        v.push_back(tok.special_id("<|im_end|>"));
        const Reply r = run(p.thinking(), v);
        expect(ok && p.tool_choice == ToolChoice::required && p.forced_tool.empty() &&
                   opening == "<tool_call>\n<function" && r.calls.size() == 1 && r.calls[0].name == "bash" &&
                   r.calls[0].args == R"({"cmd": "ls"})" && r.content.empty() && r.finish == "tool_calls",
               "forced call, required: %s", error.c_str());
    }

    // ---- random token streams ----
    std::vector<TokenId> pool;   // tokens that make tags likely
    for (std::string_view s : {"<function=", "bash", "write_file", ">", "\n", "<parameter=", "cmd", "content", "n",
                               "</parameter>", "</function>", "```", "`", "    ", " ", "null", "42", "{\"a\":", "}", "\"",
                               "é", "数学", "<", "/", "=", "x"})
        tok.encode(s, pool);
    for (std::string_view s : {"</think>", "<tool_call>", "</tool_call>", "<think>", "<tool_response>", "[INST]"})
        pool.push_back(tok.special_id(s));
    int streams = 0, streams_ok = 0;
    size_t in_bytes = 0, out_bytes = 0;
    std::mt19937 r2(99);
    for (int n = 0; n < 4000; ++n) {
        std::vector<TokenId> s;
        const int len = static_cast<int>(r2() % 300);
        for (int i = 0; i < len; ++i) {
            const unsigned k = r2() % 10;
            if (k < 7) s.push_back(pool[r2() % pool.size()]);
            else if (k < 9)
                s.push_back(tok.special_count() +
                            static_cast<TokenId>(r2() % static_cast<unsigned>(tok.vocab_size() - tok.special_count())));
            else s.push_back(static_cast<TokenId>(r2() % static_cast<unsigned>(tok.vocab_size())));
        }
        if (r2() % 2) s.push_back(tok.special_id(r2() % 4 ? "<|im_end|>" : "</s>"));
        const bool thinking = r2() % 2;
        const Reply r = run(thinking, s, true);
        for (TokenId id : s) in_bytes += tok.token_bytes(id).size();
        size_t o = r.reasoning.size() + r.content.size();
        for (const auto& c : r.calls) o += c.name.size() + c.args.size() + c.streamed.size() + c.raw.size();
        out_bytes += o;
        std::string why;
        bool ok = invariants(r, why);
        // the same stream byte by byte reads the same
        std::string w2;
        ok = ok && same_reply(run(thinking, bytewise(s), true), r, w2);
        if (!why.empty() || !w2.empty()) why += w2;
        ++streams;
        streams_ok += ok;
        expect(ok, "random stream %d: %s", n, why.c_str());
    }
    std::printf("parser: round trips %d/%d, the same replies cut differently %d/%d, hand-made replies %d/%d, random "
                "streams %d/%d (%zu bytes in, %zu out); %.2f s\n",
                trips_ok, trips, splits_ok, splits, hand_ok, hand, streams_ok, streams, in_bytes, out_bytes, now_s() - t0);
}

}  // namespace fp4::chat::test
