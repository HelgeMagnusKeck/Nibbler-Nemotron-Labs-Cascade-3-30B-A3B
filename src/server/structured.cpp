// structured.cpp - the server's half of structured output (structured.h): the format's fields, which grammar a request
// gets, its text from src/grammar's writers, and the Program cache. The engine holds the reply to it; src/grammar compiles.
#include "src/server/structured.h"

#include <algorithm>

#include "src/grammar/json_schema.h"
#include "src/grammar/tool_calls.h"
#include "src/server/util.h"

namespace fp4::server {

namespace {

constexpr int32_t kImEnd = 11;      // <|im_end|>; <[11]> in the grammar texts below
constexpr int32_t kToolCall = 14;   // <tool_call>, <[14]>: the trigger of a strict call the model opens itself

std::string brief(const json::Value& v) {
    std::string s;
    json::dump(v, s, {.ensure_ascii = false});
    if (s.size() > 80) s = s.substr(0, 77) + "...";
    return s;
}

std::vector<grammar::ToolSpec> tool_specs(std::span<const GrammarTool> tools, const std::vector<size_t>& which) {
    std::vector<grammar::ToolSpec> specs;
    specs.reserve(which.size());
    for (size_t i : which) specs.push_back({tools[i].name, tools[i].parameters, tools[i].strict});
    return specs;
}

// After a call grammar failed: the first strict tool whose schema alone fails names the field, with its own message
// (the writers report one error for the whole set). Costs nothing on the way that works.
void blame_tool(std::span<const GrammarTool> tools, const std::vector<size_t>& which, std::string& err,
                std::string& param) {
    for (size_t i : which) {
        const GrammarTool& t = tools[i];
        if (!t.strict || !t.parameters) continue;
        std::string scratch, e;
        if (!grammar::schema_rules(*t.parameters, "t", {.strict = true}, scratch, e)) {
            err = e;
            param = t.param;
            return;
        }
    }
    param = "tools";
}

}  // namespace

bool read_answer_format(const json::Value& root, std::string_view param, bool strict_default, AnswerFormat& out,
                        std::string& err) {
    out = AnswerFormat{};
    out.param = std::string(param);
    const json::Value* rf = root.find("response_format");
    if (!rf || rf->is_null()) return true;
    const std::string p(param);
    if (!rf->is_object()) {
        err = p + ": expected an object such as {\"type\": \"json_object\"}, not " + brief(*rf);
        return false;
    }
    const json::Value& type = (*rf)["type"];
    const std::string_view kind = type.as_string();
    if (type.is_null() || kind == "text") return true;
    if (kind == "json_object") {
        out.kind = AnswerFormat::Kind::json_object;
        out.strict = strict_default;
        if (const json::Value* s = rf->find("schema"); s && !s->is_null()) {   // llama.cpp's json_object with a schema
            if (!s->is_object()) {
                err = p + ".schema: expected a JSON schema object, not " + brief(*s);
                return false;
            }
            out.schema = s;
        }
        return true;
    }
    if (kind != "json_schema") {
        err = p + ".type: expected text, json_object or json_schema, not " + brief(type);
        return false;
    }
    out.kind = AnswerFormat::Kind::json_schema;
    // OpenAI's chat form nests the fields in "json_schema"; Responses and Messages put them beside "type".
    const json::Value* box = rf;
    std::string at = p;
    if (const json::Value* js = rf->find("json_schema"); js && !js->is_null()) {
        if (!js->is_object()) {
            err = p + ".json_schema: expected an object with name and schema, not " + brief(*js);
            return false;
        }
        box = js;
        at = p + ".json_schema";
    }
    for (std::string_view k : {std::string_view("name"), std::string_view("description")}) {
        const json::Value* v = box->find(k);
        if (v && !v->is_null() && !v->is_string()) {
            err = at + "." + std::string(k) + ": expected a string, not " + brief(*v);
            return false;
        }
    }
    const json::Value* strict = box->find("strict");
    if (strict && !strict->is_null() && !strict->is_bool()) {
        err = at + ".strict: expected a boolean, not " + brief(*strict);
        return false;
    }
    out.strict = strict && strict->is_bool() ? strict->as_bool() : strict_default;
    const json::Value* schema = box->find("schema");
    if (!schema || schema->is_null()) {
        err = at + ".schema: send the JSON schema the answer must follow";
        return false;
    }
    if (!schema->is_object()) {
        err = at + ".schema: expected a JSON schema object, not " + brief(*schema);
        return false;
    }
    out.schema = schema;
    return true;
}

std::string_view shape_name(GrammarShape s) {
    switch (s) {
        case GrammarShape::answer: return "answer";
        case GrammarShape::answer_or_calls: return "answer or calls";
        case GrammarShape::calls: return "calls";
        case GrammarShape::one_call: return "strict call";
        default: return "none";
    }
}

GrammarPlan plan_grammar(const AnswerFormat& format, std::span<const GrammarTool> tools, chat::ToolChoice choice,
                         std::string_view forced_tool, bool parallel, bool thinking) {
    using Start = RequestSpec::GrammarSpec::Start;
    GrammarPlan p;
    const Start answer = thinking ? Start::after_think : Start::now;
    std::vector<size_t> all(tools.size());
    for (size_t i = 0; i < all.size(); ++i) all[i] = i;
    if (choice == chat::ToolChoice::required || choice == chat::ToolChoice::named) {
        // The answer is calls; a grammar only when a strict tool is among the ones that may be called. Else today's
        // forced opening (and the name mask among several tools) stays, and the format does not apply.
        std::vector<size_t> may;
        for (size_t i : all)
            if (choice == chat::ToolChoice::required || tools[i].name == forced_tool) may.push_back(i);
        if (std::none_of(may.begin(), may.end(), [&](size_t i) { return tools[i].strict; })) return p;
        p.shape = GrammarShape::calls;
        p.tools = std::move(may);
        p.min_calls = 1;
        p.max_calls = parallel && choice == chat::ToolChoice::required ? -1 : 1;   // a named choice: one call
        p.start = answer;
        return p;
    }
    if (format.json()) {   // auto (or none, whose tools the encoder took out): JSON, or calls when tools are offered
        p.shape = tools.empty() ? GrammarShape::answer : GrammarShape::answer_or_calls;
        p.tools = std::move(all);
        p.max_calls = parallel ? -1 : 1;
        p.start = answer;
        return p;
    }
    if (choice == chat::ToolChoice::automatic && std::any_of(tools.begin(), tools.end(), [](const GrammarTool& t) { return t.strict; })) {
        p.shape = GrammarShape::one_call;   // free text; each call the model opens is held from <tool_call> on
        p.tools = std::move(all);
        p.max_calls = parallel ? -1 : 1;
        p.start = Start::on_trigger;
        p.trigger = kToolCall;
    }
    return p;
}

bool grammar_text(const GrammarPlan& plan, const AnswerFormat& format, std::span<const GrammarTool> tools,
                  std::string& gbnf, std::string& err, std::string& param) {
    gbnf.clear();
    const grammar::SchemaOptions options{.strict = format.strict};
    const grammar::ToolIds ids;
    switch (plan.shape) {
        case GrammarShape::none:
            return true;
        case GrammarShape::answer:
            if (grammar::response_format_gbnf(format.schema, options, kImEnd, gbnf, err)) return true;
            param = format.param;
            return false;
        case GrammarShape::calls: {
            const std::vector<grammar::ToolSpec> specs = tool_specs(tools, plan.tools);
            if (grammar::tool_choice_gbnf(specs, plan.min_calls, plan.max_calls, ids, gbnf, err)) return true;
            blame_tool(tools, plan.tools, err, param);
            return false;
        }
        case GrammarShape::one_call: {
            // Not parallel: the call's grammar goes on to <|im_end|>, so the first call is the last.
            const std::vector<grammar::ToolSpec> specs = tool_specs(tools, plan.tools);
            if (plan.max_calls == 1) gbnf = "root ::= call root-ws <[11]>\nroot-ws ::= [ \\t\\n]{0,16}\n";
            if (grammar::tool_call_rules(specs, plan.max_calls == 1 ? "call" : "root", ids, gbnf, err)) return true;
            blame_tool(tools, plan.tools, err, param);
            return false;
        }
        case GrammarShape::answer_or_calls: {
            // The JSON answer or a run of calls, never both, then <|im_end|>; white space before, between and after
            // bounded (an unbounded run lets a model write blank lines until the cap). The writers' helper rules
            // begin with "answer-" and "call-", ours with "root-".
            gbnf = plan.max_calls == 1 ? "root ::= root-ws ( answer | root-call ) root-ws <[11]>\n"
                                       : "root ::= root-ws ( answer root-ws | root-call ( root-ws root-call )* ) <[11]>\n";
            gbnf += "root-call ::= <[14]> call\n"
                    "root-ws ::= [ \\t\\n]{0,16}\n";
            if (format.schema) {
                if (!grammar::schema_rules(*format.schema, "answer", options, gbnf, err)) {
                    param = format.param;
                    return false;
                }
            } else {
                grammar::any_json_rules("answer", true, gbnf);
            }
            const std::vector<grammar::ToolSpec> specs = tool_specs(tools, plan.tools);
            if (grammar::tool_call_rules(specs, "call", ids, gbnf, err)) return true;
            blame_tool(tools, plan.tools, err, param);
            return false;
        }
    }
    return true;
}

std::string grammar_key(const GrammarPlan& plan, const AnswerFormat& format, std::span<const GrammarTool> tools) {
    std::string k = std::to_string(static_cast<int>(plan.shape)) + ' ' + std::to_string(plan.min_calls) + ' ' +
                    std::to_string(plan.max_calls);
    const json::DumpOptions compact{.ensure_ascii = false, .item_separator = ",", .key_separator = ":"};
    bool ok = true;
    const auto value = [&](const json::Value* v) {   // a JSON value is its own delimiter
        k += ' ';
        if (!v) k += "null";
        else ok = ok && json::dump(*v, k, compact) == json::Errc::ok;
    };
    if (plan.shape == GrammarShape::answer || plan.shape == GrammarShape::answer_or_calls) {
        k += format.kind == AnswerFormat::Kind::json_schema ? " schema" : " object";
        k += format.strict ? " strict" : " loose";
        value(format.schema);
    }
    if (plan.shape != GrammarShape::answer)
        for (const size_t i : plan.tools) {
            const json::Value name = json::Value::string(tools[i].name);
            value(&name);
            k += tools[i].strict ? " strict" : " free";
            value(tools[i].parameters);
        }
    return ok ? k : std::string();
}

std::shared_ptr<const grammar::Program> ProgramCache::find(const std::string& text) {
    std::lock_guard lock(mu_);
    std::shared_ptr<const grammar::Program> p = programs_.find(text);
    ++(p ? stats_.hits : stats_.misses);
    return p;
}

void ProgramCache::insert(const std::string& text, std::shared_ptr<const grammar::Program> program, size_t bytes) {
    if (!program) return;
    std::lock_guard lock(mu_);
    const uint64_t before = programs_.evictions();
    programs_.insert(text, std::move(program), bytes);
    stats_.evictions += programs_.evictions() - before;
}

std::shared_ptr<const std::string> ProgramCache::find_text(const std::string& key) {
    if (key.empty()) return nullptr;
    std::lock_guard lock(mu_);
    std::shared_ptr<const std::string> t = texts_.find(key);
    ++(t ? stats_.text_hits : stats_.text_misses);
    return t;
}

std::shared_ptr<const std::string> ProgramCache::insert_text(const std::string& key, std::string text) {
    auto t = std::make_shared<const std::string>(std::move(text));
    if (key.empty()) return t;
    const size_t bytes = t->size();
    std::lock_guard lock(mu_);
    const uint64_t before = texts_.evictions();
    std::shared_ptr<const std::string> kept = texts_.insert(key, t, bytes);
    stats_.text_evictions += texts_.evictions() - before;
    return kept ? kept : t;
}

std::shared_ptr<const grammar::Program> ProgramCache::get(const std::string& text, const chat::TokenIndex& vocab,
                                                          std::string& err, Got* got) {
    std::shared_ptr<Flight> mine;
    {
        std::unique_lock lock(mu_);
        if (std::shared_ptr<const grammar::Program> p = programs_.find(text)) {
            ++stats_.hits;
            if (got) *got = Got{true};
            return p;
        }
        ++stats_.misses;
        if (const std::shared_ptr<const std::string> msg = refused_.find(text)) {
            ++stats_.refusals_again;
            err = *msg;
            if (got) *got = Got{};
            return nullptr;
        }
        if (const auto it = flights_.find(text); it != flights_.end()) {
            const std::shared_ptr<Flight> f = it->second;
            ++stats_.waits;
            f->cv.wait(lock, [&] { return f->done; });
            if (!f->program) err = f->err;
            if (got) *got = Got{true};
            return f->program;
        }
        mine = std::make_shared<Flight>();
        flights_.emplace(text, mine);
    }
    grammar::CompileStats cs;
    const double t0 = mono_ms();
    std::shared_ptr<const grammar::Program> p = grammar::compile_gbnf(text, vocab, err, &cs);
    const double ms = mono_ms() - t0;
    {
        std::lock_guard lock(mu_);
        ++stats_.compiles;
        stats_.compile_ms += ms;
        if (!p) {
            ++stats_.failures;
            // a refusal by the compiler's time limit alone (a busy machine, other compiles at once) is not the text's
            // fault: the next request tries again (those waiting now share it)
            if (!cs.timed_out) refused_.insert(text, std::make_shared<const std::string>(err), err.size());
        } else {
            const uint64_t before = programs_.evictions();
            programs_.insert(text, p, cs.bytes);
            stats_.evictions += programs_.evictions() - before;
        }
        mine->done = true;
        mine->program = p;
        mine->err = err;
        flights_.erase(text);
    }
    mine->cv.notify_all();
    if (got) {
        got->hit = false;
        got->ms = ms;
        got->stats = cs;
    }
    return p;
}

ProgramCache::Stats ProgramCache::stats() const {
    std::lock_guard lock(mu_);
    Stats s = stats_;
    s.programs = programs_.count();
    s.bytes = programs_.bytes();
    s.texts = texts_.count();
    s.text_bytes = texts_.bytes();
    return s;
}

std::string ProgramCache::stats_json() const {
    const Stats s = stats();
    std::string out;
    JsonOut j(out);
    j.obj().kv_int("programs", static_cast<int64_t>(s.programs)).kv_int("bytes", static_cast<int64_t>(s.bytes));
    j.kv_int("hits", static_cast<int64_t>(s.hits)).kv_int("misses", static_cast<int64_t>(s.misses));
    j.kv_int("evictions", static_cast<int64_t>(s.evictions)).kv_int("failures", static_cast<int64_t>(s.failures));
    j.kv_int("refusals_again", static_cast<int64_t>(s.refusals_again));
    j.kv_int("compiles", static_cast<int64_t>(s.compiles)).kv_int("waits", static_cast<int64_t>(s.waits));
    j.kv_num("compile_ms", round_to(s.compile_ms, 1));
    j.kv_int("texts", static_cast<int64_t>(s.texts)).kv_int("text_bytes", static_cast<int64_t>(s.text_bytes));
    j.kv_int("text_hits", static_cast<int64_t>(s.text_hits)).kv_int("text_misses", static_cast<int64_t>(s.text_misses));
    j.kv_int("text_evictions", static_cast<int64_t>(s.text_evictions)).end_obj();
    return out;
}

}  // namespace fp4::server
