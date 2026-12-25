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
        if (!c.raw.starts_with("<tool_call>")) {   // every call, complete or cut, carries the model's text of it
            why = std::string(c.complete ? "a" : "a cut") + " call without its raw text";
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
                   opening == "\n<tool_call>\n<function" && r.calls.size() == 1 && r.calls[0].name == "bash" &&
                   r.calls[0].args == R"({"cmd": "ls"})" && r.content.empty() && r.finish == "tool_calls",
               "forced call, required: %s", error.c_str());
    }

    // ---- calls to names the request does not offer (Unknown), and calls inside the thinking ----
    int unknown_n = 0, unknown_ok = 0;
    {
        const auto run_u = [&](bool thinking, std::span<const ToolSpec> ts, Unknown u, const std::vector<TokenId>& v,
                               bool think_calls = true) {
            parser.reset(thinking, ts, u, think_calls);
            Reply r;
            feed(parser, v, r);
            return r;
        };
        const auto names_of = [](const Reply& r) {
            std::string s;
            for (const auto& c : r.calls) s += (s.empty() ? "" : ",") + c.name;
            return s;
        };
        const auto check_u = [&](bool ok, const char* what, const Reply& r) {
            ++unknown_n;
            unknown_ok += ok;
            expect(ok, "unknown: %s: reasoning [%s] content [%s] calls [%s] finish %s", what, r.reasoning.c_str(),
                   r.content.c_str(), names_of(r).c_str(), r.finish.c_str());
        };
        const std::span<const ToolSpec> none;
        // a call to "terminal", its name in pieces and the ">" in a later token than the name's last letter
        const std::vector<TokenId> split = ids().c("<tool_call>").t("\n<function=term").t("inal").t(">\n</function>\n")
                                               .c("</tool_call>").c("<|im_end|>").v;
        const std::string split_text = "<tool_call>\n<function=terminal>\n</function>\n</tool_call>";
        for (int way = 0; way < 2; ++way) {
            const std::vector<TokenId>& v = way ? bytewise(split) : split;
            Reply r = run_u(false, tools.specs, Unknown::name_like, v);
            check_u(names_of(r) == "terminal" && r.content.empty() && r.finish == "tool_calls",
                    way ? "a name in pieces, name_like: a call (bytes)" : "a name in pieces, name_like: a call", r);
            r = run_u(false, tools.specs, Unknown::text, v);
            check_u(r.calls.empty() && r.content == split_text && r.finish == "stop",
                    way ? "a name in pieces, text: the text (bytes)" : "a name in pieces, text: the text", r);
            r = run_u(false, none, Unknown::text, v);
            check_u(r.calls.empty() && r.content == split_text, way ? "no tools: the text (bytes)" : "no tools: the text", r);
        }
        // a complete call carries the model's text of it (Event::raw: an answer that cannot carry it as a call, a
        // Messages tool_use whose input is no object, writes that), and so does one whose </tool_call> never came
        {
            const std::string written = "<tool_call>\n<function=bash>\n<parameter=n>\n42\n</parameter>\n</function>\n</tool_call>";
            const std::vector<TokenId> v = ids().c("<tool_call>").t("\n<function=bash>\n<parameter=n>\n42\n</parameter>\n</function>\n")
                                               .c("</tool_call>").c("<|im_end|>").v;
            Reply r = run_u(false, tools.specs, Unknown::call, v);
            const std::vector<TokenId> open_end(v.begin(), v.end() - 2);
            Reply o = run_u(false, tools.specs, Unknown::call, open_end);
            check_u(r.calls.size() == 1 && r.calls[0].complete && r.calls[0].raw == written && o.calls.size() == 1 &&
                        o.calls[0].complete && o.calls[0].raw == written.substr(0, written.size() - 12),
                    "a complete call's raw text, with and without its </tool_call>", r);
        }
        // names of 128 and 129 bytes: name_like takes the first as a call, the second is text; Unknown::call takes both
        for (const size_t len : {size_t{128}, size_t{129}}) {
            const std::string name(len, 'a');
            const std::string text = "<tool_call>\n<function=" + name + ">\n</function>\n</tool_call>";
            const std::vector<TokenId> v = ids().c("<tool_call>").t("\n<function=" + name + ">\n</function>\n").c("</tool_call>").v;
            Reply r = run_u(false, tools.specs, Unknown::name_like, v);
            const bool call = len <= 128;
            check_u(call ? (names_of(r) == name && r.content.empty()) : (r.calls.empty() && r.content == text),
                    len == 128 ? "a 128-byte name, name_like: a call" : "a 129-byte name, name_like: the text", r);
            r = run_u(false, tools.specs, Unknown::call, v);
            check_u(names_of(r) == name, len == 128 ? "a 128-byte name, Unknown::call: a call" : "a 129-byte name, Unknown::call: a call", r);
            check_u(tool_name_like(name) == call, len == 128 ? "tool_name_like of 128 bytes" : "tool_name_like of 129 bytes", r);
        }
        // names beyond ASCII: an offered one is a call under every rule; one not offered is no function name (text
        // under name_like), a call under Unknown::call; split inside its characters alike
        {
            const std::vector<TokenId> offered = ids().c("<tool_call>").t("\n<function=größe>\n<parameter=x>\nhi\n</parameter>\n</function>\n")
                                                     .c("</tool_call>").v;
            const std::vector<TokenId> other = ids().c("<tool_call>").t("\n<function=grüße>\n</function>\n").c("</tool_call>").v;
            for (int way = 0; way < 2; ++way) {
                Reply r = run_u(false, tools.specs, Unknown::text, way ? bytewise(offered) : offered);
                check_u(names_of(r) == "größe" && r.calls[0].args == R"({"x": "hi"})",
                        way ? "an offered non-ASCII name, text rule: a call (bytes)" : "an offered non-ASCII name, text rule: a call", r);
                r = run_u(false, tools.specs, Unknown::name_like, way ? bytewise(other) : other);
                check_u(r.calls.empty() && r.content == "<tool_call>\n<function=grüße>\n</function>\n</tool_call>",
                        way ? "a non-ASCII name not offered, name_like: the text (bytes)" : "a non-ASCII name not offered, name_like: the text", r);
                r = run_u(false, tools.specs, Unknown::call, way ? bytewise(other) : other);
                check_u(names_of(r) == "grüße",
                        way ? "a non-ASCII name not offered, Unknown::call: a call (bytes)" : "a non-ASCII name not offered, Unknown::call: a call", r);
            }
        }
        // the newlines after a call that became text are text too (after a call they go)
        {
            const std::vector<TokenId> v = ids().t("See:\n").c("<tool_call>").t("\n<function=terminal>\n</function>\n")
                                               .c("</tool_call>").t("\n\nAfter").c("<|im_end|>").v;
            Reply r = run_u(false, tools.specs, Unknown::text, v);
            check_u(r.calls.empty() && r.content == "See:\n" + split_text + "\n\nAfter", "newlines after a call that became text", r);
            r = run_u(false, tools.specs, Unknown::call, v);
            // the one before it too, as in "text, call, the newlines around it dropped, text" above: this model's
            // template writes "\n" between the answer and a call (the Qwen server's parser keeps it: "See:\nAfter")
            check_u(names_of(r) == "terminal" && r.content == "See:After", "newlines around a call go", r);
        }
        // in the thinking, with no tools and every unknown name text: a call is thinking text, and the reply counts as
        // thinking at every token up to </think> (the server's thinking budget and reasoning_tokens follow it)
        const auto thinking_flags = [&](std::span<const ToolSpec> ts, Unknown u, const std::vector<TokenId>& v, bool tc,
                                        Reply& r) {
            parser.reset(true, ts, u, tc);
            std::vector<Event> ev;
            bool always = true;
            bool closed = false;
            for (const TokenId id : v) {
                if (id == tok.special_id("</think>")) closed = true;
                if (!closed) always = always && parser.in_thinking();
                parser.push(id, ev);
                for (const Event& e : ev) {
                    if (e.kind == EventKind::reasoning) r.reasoning += e.text;
                    else if (e.kind == EventKind::content) r.content += e.text;
                    else if (e.kind == EventKind::tool_start) r.calls.push_back({std::string(e.text), {}, {}, true, {}});
                    else if (e.kind == EventKind::tool_end && !r.calls.empty()) r.calls.back().args = std::string(e.text);
                }
            }
            return always;
        };
        {
            const std::vector<TokenId> v = ids().t("Let me check.\n").c("<tool_call>").t(call_ls).c("</tool_call>")
                                               .t("\nmore thoughts").c("</think>").t("Done").c("<|im_end|>").v;
            for (int way = 0; way < 2; ++way) {
                Reply r;
                const bool always = thinking_flags(none, Unknown::text, way ? bytewise(v) : v, true, r);
                check_u(always && r.calls.empty() && r.content == "Done" &&
                            r.reasoning == "Let me check.\n<tool_call>" + call_ls + "</tool_call>\nmore thoughts",
                        way ? "no tools, a call in the thinking: thinking text, still thinking (bytes)"
                            : "no tools, a call in the thinking: thinking text, still thinking", r);
            }
            // a request whose call must come after the thinking (think_calls false): the same with tools offered
            Reply r;
            const bool always = thinking_flags(tools.specs, Unknown::call, v, false, r);
            check_u(always && r.calls.empty() && r.content == "Done" && r.reasoning.find("<tool_call>\n<function=bash>") != std::string::npos,
                    "think_calls false: a call in the thinking is thinking text", r);
            // ... while by default it is a call that ends the thinking (Qwen's own rule)
            Reply d = run_u(true, tools.specs, Unknown::call, v);
            check_u(names_of(d) == "bash" && d.reasoning == "Let me check.\nmore thoughts", "think_calls true: a call in the thinking", d);
        }
        // malformed calls in the thinking: no ">" before </think>, a name that is no function name; both are thinking
        // text, the reply stays in the thinking and </think> still ends it
        {
            const std::vector<TokenId> open_name = ids().t("Plan\n").c("<tool_call>").t("\n<function=bash").c("</think>")
                                                       .t("Answer").c("<|im_end|>").v;
            Reply r;
            bool always = thinking_flags(tools.specs, Unknown::call, open_name, true, r);
            check_u(always && r.calls.empty() && r.reasoning == "Plan\n<tool_call>\n<function=bash" && r.content == "Answer",
                    "a call in the thinking without its name's \">\" before </think>", r);
            const std::vector<TokenId> prose = ids().t("Plan\n").c("<tool_call>").t("\n<function=I should list the folder>\nhm\n")
                                                   .c("</tool_call>").t("\nok").c("</think>").t("Answer").c("<|im_end|>").v;
            r = Reply{};
            always = thinking_flags(tools.specs, Unknown::name_like, prose, true, r);
            check_u(always && r.calls.empty() && r.content == "Answer" &&
                        r.reasoning == "Plan\n<tool_call>\n<function=I should list the folder>\nhm\n</tool_call>\nok",
                    "a call in the thinking whose name is no function name", r);
        }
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
    std::printf("parser: round trips %d/%d, the same replies cut differently %d/%d, hand-made replies %d/%d, unknown "
                "names and calls in the thinking %d/%d, random streams %d/%d (%zu bytes in, %zu out); %.2f s\n",
                trips_ok, trips, splits_ok, splits, hand_ok, hand, unknown_ok, unknown_n, streams_ok, streams, in_bytes,
                out_bytes, now_s() - t0);
}

}  // namespace fp4::chat::test
