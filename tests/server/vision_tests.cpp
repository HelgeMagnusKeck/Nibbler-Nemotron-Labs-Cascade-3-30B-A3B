// vision_tests.cpp - pictures and video at a server whose model reads text only: every way a client can send one, in
// all three families and in tool results, is a 400 that says so and never reaches the engine, with and without the
// server library's picture tower behind it; /health, /props and /v1/models announce no pictures; the next request is
// served as if nothing had been sent, and the monitor keeps the refused one without the picture's base64.
#include <cstring>

#include "src/server/vision.h"
#include "tests/server/check.h"

namespace fp4::server::test {

namespace {

std::string error_message(const std::string& body) {
    J b(body);
    const json::Value& e = b["error"];
    return std::string(e.is_object() ? e["message"].as_string() : e.as_string());
}

// A chat request whose user turn is a text part and `part`.
std::string chat_with(const std::string& part, std::string_view extra = "\"max_tokens\": 8") {
    return R"({"messages": [{"role": "user", "content": [{"type": "text", "text": "What is this?"}, )" + part + "]}], " +
           std::string(extra) + "}";
}
std::string image_url(std::string_view url) { return R"({"type": "image_url", "image_url": {"url": ")" + std::string(url) + "\"}}"; }

}  // namespace

void test_vision(const text::Tokenizer& tok, const std::string&) {
    const double t0 = now_ms();
    const long long f0 = g_tally.fails, c0 = g_tally.checks;
    // a picture's size of base64, not a picture: nothing decodes it
    std::string data = "iVBORw0KGgo";
    while (data.size() < 6000) data += "AAAADUlEQVR42mNk";
    const std::string png = "data:image/png;base64," + data;
    const std::string base64_block = R"({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": ")" + data + "\"}}";
    struct Case {
        const char* what;
        std::string path, body;
    };
    const std::string chat = "/v1/chat/completions", messages = "/v1/messages", responses = "/v1/responses";
    const std::vector<Case> cases = {
        {"chat, data URL", chat, chat_with(image_url(png))},
        {"chat, data URL, streamed", chat, chat_with(image_url(png), "\"max_tokens\": 8, \"stream\": true")},
        {"chat, http URL", chat, chat_with(image_url("http://127.0.0.1:9/cat.png"))},
        {"chat, https URL", chat, chat_with(image_url("https://example.com/cat.png"))},
        {"chat, file URL", chat, chat_with(image_url("file:///C:/cat.png"))},
        {"chat, broken base64", chat, chat_with(image_url("data:image/png;base64,@@@@!!"))},
        {"chat, no URL", chat, chat_with(R"({"type": "image_url", "image_url": {}})")},
        {"chat, video", chat, chat_with(R"({"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAAAAAA"}})")},
        {"chat, a picture in an earlier turn", chat,
         R"({"max_tokens": 8, "messages": [{"role": "user", "content": [)" + image_url(png) +
             R"(]}, {"role": "assistant", "content": "A dot."}, {"role": "user", "content": "And now?"}]})"},
        {"messages, base64 source", messages,
         R"({"model": "x", "max_tokens": 8, "messages": [{"role": "user", "content": [)" + base64_block + R"(, {"type": "text", "text": "What is this?"}]}]})"},
        {"messages, url source", messages,
         R"({"model": "x", "max_tokens": 8, "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}}]}]})"},
        {"messages, a tool result with a picture", messages,
         R"({"model": "x", "max_tokens": 8, "tools": [{"name": "shot", "input_schema": {"type": "object"}}], "messages": [{"role": "user", "content": "Look."}, )"
         R"({"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "shot", "input": {}}]}, )"
         R"({"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [)" + base64_block + "]}]}]}"},
        {"responses, input_image", responses,
         R"({"max_output_tokens": 8, "input": [{"role": "user", "content": [{"type": "input_text", "text": "Describe it."}, {"type": "input_image", "image_url": ")" + png + "\"}]}]}"},
    };
    auto tower = make_fake_tower(1024);
    for (TowerBackend* t : {static_cast<TowerBackend*>(nullptr), tower.get()}) {
        const char* with = t ? "with a tower" : "as nibbler.exe starts";
        FakeOptions fo;
        fo.decode_tok_s = 20000;
        fo.prompt_tok_s = 1e7;
        ServerConfig cfg;
        cfg.vision.enabled = t != nullptr;   // options.cpp turns it off
        Rig rig(tok, fo, cfg, t);
        if (!t) {
            J h(rig.get("/health").body), p(rig.get("/props").body), m(rig.get("/v1/models").body);
            bool only_text = true;
            for (const json::Value& x : m["data"][0]["architecture"]["input_modalities"].items()) only_text = only_text && x.as_string() == "text";
            expect(h["images"].is_bool() && !h["images"].as_bool() && !h["image_fetch"].as_bool() && !p["modalities"]["vision"].as_bool() &&
                       !p["modalities"]["video"].as_bool() && only_text,
                   "no pictures in /health, /props modalities and /v1/models");
        }
        for (const Case& c : cases) {
            const HttpResult r = rig.post(c.path, c.body);
            const std::string msg = error_message(r.body);
            expect(r.status == 400 && msg.find("this model reads text only") != std::string::npos &&
                       msg.find("image and video content is not supported") != std::string::npos,
                   "%s (%s): HTTP %d %s", c.what, with, r.status, r.body.substr(0, 240).c_str());
        }
        J m(rig.get("/metrics").body);
        expect(rig.engine->counters().submitted == 0 && m["engine"]["vision"]["tower_calls"].as_int64() == 0 &&
                   m["engine"]["vision"]["url_downloads"].as_int64() == 0,
               "%s: nothing reached the engine or the tower, nothing was downloaded", with);

        // the monitor's record of a refused picture: its input without the base64
        J list(rig.get("/api/monitor").body);
        bool kept = list["requests"].size() == cases.size(), any = false;
        for (const json::Value& rec : list["requests"].items()) {
            const HttpResult d = rig.get("/api/monitor?id=" + std::string(rec["id"].as_string()));
            any = any || d.body.find("What is this?") != std::string::npos;
            kept = kept && rec["state"].as_string() == "error" && d.body.find(data) == std::string::npos;
        }
        expect(kept && any, "%s: the monitor keeps the refused requests without the pictures' base64 (%zu records)", with,
               list["requests"].size());

        // the server goes on; the pads of Qwen's pictures are no tokens of this vocabulary, so in a raw prompt they are text
        HttpResult r = rig.post(chat, R"({"max_tokens": 8, "messages": [{"role": "user", "content": "And without a picture? fake:tokens=3"}]})");
        expect(r.status == 200 && rig.engine->counters().submitted == 1, "%s: the next request is served (HTTP %d)", with, r.status);
        r = rig.post("/v1/completions", R"({"prompt": "a <|image_pad|> b", "max_tokens": 4})");
        expect(r.status == 200 && J(r.body)["usage"]["prompt_tokens"].as_int64() > 4, "%s: <|image_pad|> in a raw prompt is text: HTTP %d %s",
               with, r.status, r.body.substr(0, 200).c_str());
    }
    std::printf("vision: %zu ways to send a picture or a video, each refused with a sentence: %lld checks, %lld failed (%.1f s)\n",
                cases.size(), g_tally.checks - c0, g_tally.fails - f0, (now_ms() - t0) / 1000);
    std::fflush(stdout);
}

}  // namespace fp4::server::test
