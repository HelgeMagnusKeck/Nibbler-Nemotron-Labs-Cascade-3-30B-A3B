// vision_tests.cpp - images and video through the server with the FakeEngine and the CPU fake tower: requests in all
// three families reach the engine with the right spans, pad counts, keys and rows; the refusals (remote URLs with
// --no-image-fetch, local files, file ids, broken base64, pictures that do not decode, pads in a raw prompt, vision
// off) never reach it (fetched URLs: fetch_tests.cpp); a
// picture larger than --image-max-pixels is resized, not refused; the embedding cache hits on a resent picture,
// evicts, and answers 503 while running requests hold all of it. Pictures and a clip from tests/media/data, and BMPs
// made here.
#ifdef _WIN32
#include <windows.h>
#else
#include "src/sys/linux.h"
#endif

#include <algorithm>
#include <atomic>
#include <cstring>
#include <thread>

#include "src/chat/hash.h"
#include "src/media/media.h"
#include "src/server/vision.h"
#include "tests/server/check.h"

namespace fp4::server::test {

namespace {

struct Clock {
    double t0 = now_ms();
    long long f0 = g_tally.fails, c0 = g_tally.checks;
    void report(const char* name, const std::string& what) const {
        std::printf("%s: %s: %lld checks, %lld failed (%.1f s)\n", name, what.c_str(), g_tally.checks - c0,
                    g_tally.fails - f0, (now_ms() - t0) / 1000);
        std::fflush(stdout);
    }
};

std::string base64(std::string_view bytes) {
    static constexpr char k[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    size_t i = 0;
    for (; i + 2 < bytes.size(); i += 3) {
        const uint32_t n = static_cast<uint8_t>(bytes[i]) << 16 | static_cast<uint8_t>(bytes[i + 1]) << 8 | static_cast<uint8_t>(bytes[i + 2]);
        for (int s = 18; s >= 0; s -= 6) out += k[(n >> s) & 63];
    }
    if (const size_t rest = bytes.size() - i; rest > 0) {
        uint32_t n = static_cast<uint8_t>(bytes[i]) << 16;
        if (rest == 2) n |= static_cast<uint8_t>(bytes[i + 1]) << 8;
        out += k[(n >> 18) & 63];
        out += k[(n >> 12) & 63];
        out += rest == 2 ? k[(n >> 6) & 63] : '=';
        out += '=';
    }
    return out;
}

// A 24-bit BMP of a pattern that depends on `seed`.
std::string bmp(int w, int h, uint32_t seed) {
    const int stride = (w * 3 + 3) & ~3;
    const uint32_t data = static_cast<uint32_t>(stride * h), size = 54 + data;
    std::string b(size, '\0');
    auto put32 = [&](size_t at, uint32_t v) { std::memcpy(&b[at], &v, 4); };
    auto put16 = [&](size_t at, uint16_t v) { std::memcpy(&b[at], &v, 2); };
    b[0] = 'B';
    b[1] = 'M';
    put32(2, size);
    put32(10, 54);
    put32(14, 40);
    put32(18, static_cast<uint32_t>(w));
    put32(22, static_cast<uint32_t>(h));
    put16(26, 1);
    put16(28, 24);
    put32(34, data);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const uint32_t v = (static_cast<uint32_t>(x) * 7u + static_cast<uint32_t>(y) * 13u) ^ (seed * 2654435761u);
            const size_t at = 54 + static_cast<size_t>(y) * stride + static_cast<size_t>(x) * 3;
            b[at] = static_cast<char>(v & 0xFF);
            b[at + 1] = static_cast<char>((v >> 8) & 0xFF);
            b[at + 2] = static_cast<char>((x * 255 / std::max(1, w - 1)) & 0xFF);
        }
    return b;
}

std::string url(std::string_view mime, std::string_view bytes) {
    return "data:" + std::string(mime) + ";base64," + base64(bytes);
}

std::string jstr(std::string_view s) {
    std::string q;
    json::dump(json::Value::string(s), q);
    return q;
}

std::string chat_image(std::string_view image_url, std::string_view extra = "\"max_tokens\": 8") {
    return R"({"messages": [{"role": "user", "content": [{"type": "text", "text": "What is this?"}, {"type": "image_url", "image_url": {"url": )" +
           jstr(image_url) + "}}]}], " + std::string(extra) + "}";
}

uint64_t fnv(const uint16_t* rows, int64_t n) {
    uint64_t h = 1469598103934665603ull;
    const auto* b = reinterpret_cast<const unsigned char*>(rows);
    for (int64_t i = 0; i < n * kVisionWidth * 2; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

// What the server must hand the engine for one picture: its key (design 4) and the fake tower's rows of it.
struct Expected {
    int gh = 0, gw = 0;
    uint64_t key = 0, rows_hash = 0;
};
Expected expected_image(std::string_view bytes, int64_t max_pixels) {
    Expected e;
    const std::span<const uint8_t> b(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size());
    auto img = media::decode_image(b);
    if (!img) return e;
    media::ImageOptions o;
    o.max_pixels = max_pixels;
    auto p = media::preprocess_image(*img, o);
    if (!p) return e;
    e.gh = p->grid.h / 2;
    e.gw = p->grid.w / 2;
    e.key = span_hash(0, chat::hash64(bytes.data(), bytes.size()), p->grid, 0, -1, -1);
    auto t = make_fake_tower(static_cast<int64_t>(e.gh) * e.gw);
    uint16_t* out = t->arena().get();
    const media::Grid g{1, p->grid.h, p->grid.w};
    if (t->encode(p->values.get(), std::span(&g, 1), std::span(&out, 1))) e.rows_hash = fnv(out, int64_t{e.gh} * e.gw);
    return e;
}

std::string error_message(const std::string& body) {
    J b(body);
    const json::Value& e = b["error"];
    return std::string(e.is_object() ? e["message"].as_string() : e.as_string());
}

const json::Value& vstats(J& m) { return m["engine"]["vision"]; }

}  // namespace

void test_vision(const text::Tokenizer& tok, const std::string& repo) {
    Clock clock;
    const std::string data = repo + "/tests/media/data/";
    std::string photo, large, clip;
    expect(read_file(data + "photo_120x80.jpg", photo) && read_file(data + "large_1000x700.png", large),
           "vision: tests/media/data pictures");
    const bool have_clip = read_file(data + "clip_160x120.mp4", clip) && media::ffmpeg_available();
    const std::string a = bmp(64, 64, 1), b = bmp(64, 64, 2);

    FakeOptions fo;
    fo.decode_tok_s = 20000;
    fo.prompt_tok_s = 1e7;
    auto tower = make_fake_tower(32768);   // 128 MiB of rows: no eviction in this part
    ServerConfig cfg;
    cfg.vision.image_fetch = false;   // --no-image-fetch: the remote URLs below are refused, never fetched
    Rig rig(tok, fo, cfg, tower.get());
    auto seen_n = [&] { return rig.engine->seen().size(); };

    // ---- capabilities
    {
        J h(rig.get("/health").body), p(rig.get("/props").body), m(rig.get("/v1/models").body);
        bool image_mod = false;
        for (const json::Value& x : m["data"][0]["architecture"]["input_modalities"].items()) image_mod = image_mod || x.as_string() == "image";
        expect(h["images"].as_bool() && p["modalities"]["vision"].as_bool() && image_mod,
               "vision on: /health images, /props modalities.vision, /v1/models input_modalities image");
        expect(p["modalities"]["video"].as_bool() == media::ffmpeg_available(), "/props video follows ffmpeg on PATH");
    }

    // ---- 1. OpenAI chat, a 64 x 64 BMP: the checkpoint's 65,536 minimum pixels make it 256 x 256 = 16 x 16 patches,
    //         8 x 8 = 64 rows (smart_resize: beta = sqrt(65536 / 4096) = 4).
    const Expected ea = expected_image(a, cfg.vision.image_max_pixels);
    expect(ea.gh == 8 && ea.gw == 8 && ea.key != 0 && ea.rows_hash != 0, "vision: expected rows of the BMP (%d x %d)", ea.gh, ea.gw);
    size_t n0 = seen_n();
    HttpResult r = rig.post("/v1/chat/completions", chat_image(url("image/bmp", a)));
    J j1(r.body);
    std::vector<FakeEngine::Seen> seen = rig.engine->seen();
    const FakeEngine::Seen s1 = seen.empty() ? FakeEngine::Seen{} : seen.back();
    expect(r.status == 200 && seen.size() == n0 + 1, "chat image: HTTP %d %s", r.status, r.body.substr(0, 200).c_str());
    expect(s1.image_pads == 64 && s1.video_pads == 0 && s1.media.size() == 1 && s1.media[0].gh == 8 && s1.media[0].gw == 8,
           "chat image: 64 pads, one span 8 x 8 (pads %zu, spans %zu)", s1.image_pads, s1.media.size());
    expect(!s1.media.empty() && s1.media[0].key == ea.key && s1.media[0].rows_hash == ea.rows_hash,
           "chat image: the key of design 4 and the tower's rows of this picture, in order");
    expect(j1["usage"]["prompt_tokens"].as_int64() == static_cast<int64_t>(s1.prompt_tokens),
           "chat image: usage counts the widened prompt (%lld)", static_cast<long long>(j1["usage"]["prompt_tokens"].as_int64()));
    expect(s1.owners >= 2, "chat image: the engine holds the rows beside the cache (use count %ld)", s1.owners);
    J m1(rig.get("/metrics").body);
    expect(vstats(m1)["cache_misses"].as_int64() == 1 && vstats(m1)["tower_calls"].as_int64() == 1 &&
               vstats(m1)["tower_rows"].as_int64() == 64,
           "chat image: one tower call of 64 rows in /metrics: %s", dump(vstats(m1)).c_str());

    // ---- 2. The same picture as an Anthropic base64 block: same key, cache hit, no tower run, same rows.
    const std::string anthropic = R"({"model": "x", "max_tokens": 8, "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/bmp", "data": ")" +
                                  base64(a) + R"("}}, {"type": "text", "text": "What is this?"}]}]})";
    r = rig.post("/v1/messages", anthropic);
    seen = rig.engine->seen();
    const FakeEngine::Seen s2 = seen.back();
    J m2(rig.get("/metrics").body);
    expect(r.status == 200 && s2.media.size() == 1 && s2.image_pads == 64 && s2.media[0].key == ea.key &&
               s2.media[0].rows_hash == ea.rows_hash && !s1.media.empty() && s2.media[0].rows == s1.media[0].rows,
           "messages image block: the same span, rows from the cache (HTTP %d)", r.status);
    expect(vstats(m2)["cache_hits"].as_int64() == 1 && vstats(m2)["tower_calls"].as_int64() == 1,
           "messages image block: a cache hit, no tower run: %s", dump(vstats(m2)).c_str());
    // ---- 2b. cache_prompt false (llama.cpp's field, 2026-12-20): the tower runs again and its rows are not kept; the
    //          next ordinary request still hits the cached rows.
    {
        r = rig.post("/v1/chat/completions", chat_image(url("image/bmp", a), "\"max_tokens\": 8, \"cache_prompt\": false"));
        const FakeEngine::Seen sc = rig.engine->seen().back();
        J mc(rig.get("/metrics").body);
        const json::Value& v2 = vstats(m2);
        const json::Value& vc = vstats(mc);
        expect(r.status == 200 && !sc.cache_prompt && sc.media.size() == 1 && sc.media[0].rows_hash == ea.rows_hash &&
                   !s1.media.empty() && sc.media[0].rows != s1.media[0].rows,
               "cache_prompt false: the same rows from a fresh tower run, not the cached block (HTTP %d)", r.status);
        expect(vc["cache_hits"].as_int64() == v2["cache_hits"].as_int64() &&
                   vc["cache_misses"].as_int64() == v2["cache_misses"].as_int64() + 1 &&
                   vc["tower_calls"].as_int64() == v2["tower_calls"].as_int64() + 1 &&
                   vc["cache_entries"].as_int64() == v2["cache_entries"].as_int64() &&
                   vc["cache_rows"].as_int64() == v2["cache_rows"].as_int64(),
               "cache_prompt false: no lookup, one tower call, nothing stored: %s", dump(vc).c_str());
        r = rig.post("/v1/chat/completions", chat_image(url("image/bmp", a)));
        J mn(rig.get("/metrics").body);
        expect(r.status == 200 && vstats(mn)["cache_hits"].as_int64() == vc["cache_hits"].as_int64() + 1 &&
                   vstats(mn)["tower_calls"].as_int64() == vc["tower_calls"].as_int64() &&
                   rig.engine->seen().back().cache_prompt,
               "cache_prompt missing afterwards: a cache hit again: %s", dump(vstats(mn)).c_str());
    }
    // count_tokens reads the widened prompt too
    J ct(rig.post("/v1/messages/count_tokens", anthropic).body);
    expect(ct["input_tokens"].as_int64() == static_cast<int64_t>(s2.prompt_tokens), "count_tokens with an image: %lld (want %zu)",
           static_cast<long long>(ct["input_tokens"].as_int64()), s2.prompt_tokens);

    // ---- 3. Responses input_image, a 120 x 80 JPEG: beta = sqrt(65536 / 9600) -> 224 x 320 -> 14 x 20 patches -> 7 x 10.
    const std::string responses = R"({"model": "x", "max_output_tokens": 8, "input": [{"role": "user", "content": [{"type": "input_text", "text": "Describe it."}, {"type": "input_image", "image_url": )" +
                                  jstr(url("image/jpeg", photo)) + R"(, "detail": "auto"}]}]})";
    r = rig.post("/v1/responses", responses);
    const FakeEngine::Seen s3 = rig.engine->seen().back();
    const Expected ep = expected_image(photo, cfg.vision.image_max_pixels);
    expect(r.status == 200 && s3.image_pads == 70 && s3.media.size() == 1 && s3.media[0].gh == 7 && s3.media[0].gw == 10 &&
               s3.media[0].key == ep.key && s3.media[0].rows_hash == ep.rows_hash,
           "responses input_image: 70 pads, 7 x 10, its key and rows (HTTP %d, pads %zu)", r.status, s3.image_pads);

    // ---- 4. Two pictures in one message with text between, then a third turn: spans ascending, keys differ.
    {
        const std::string req = R"({"max_tokens": 8, "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": )" +
                                jstr(url("image/bmp", b)) + R"(}}, {"type": "text", "text": "and"}, {"type": "image_url", "image_url": )" +
                                jstr(url("image/jpeg", photo)) + R"(}]}, {"role": "assistant", "content": "Two."}, {"role": "user", "content": [{"type": "image_url", "image_url": {"url": )" +
                                jstr(url("image/bmp", a)) + R"(}}, {"type": "text", "text": "And now?"}]}]})";
        r = rig.post("/v1/chat/completions", req);
        const FakeEngine::Seen s = rig.engine->seen().back();
        const Expected eb = expected_image(b, cfg.vision.image_max_pixels);
        expect(r.status == 200 && s.media.size() == 3 && s.image_pads == 64 + 70 + 64, "three pictures: HTTP %d, %zu spans, %zu pads",
               r.status, s.media.size(), s.image_pads);
        if (s.media.size() == 3) {
            expect(s.media[0].cell + 64 < s.media[1].cell && s.media[1].cell + 70 < s.media[2].cell,
                   "three pictures: spans ascending, apart (%d %d %d)", s.media[0].cell, s.media[1].cell, s.media[2].cell);
            expect(s.media[0].key == eb.key && s.media[1].key == ep.key && s.media[2].key == ea.key &&
                       s.media[0].rows_hash == eb.rows_hash && s.media[2].rows_hash == ea.rows_hash,
                   "three pictures: each span has its picture's key and rows");
        }
    }

    // ---- 5. Larger than --image-max-pixels: resized, not refused. 1000 x 700 at the default 4,194,304 stays 992 x 704
    //         (22 x 31 rows); at 262,144: beta = sqrt(700000 / 262144) -> 608 x 416 (13 x 19 rows).
    r = rig.post("/v1/chat/completions", chat_image(url("image/png", large)));
    const FakeEngine::Seen s5 = rig.engine->seen().back();
    expect(r.status == 200 && s5.media.size() == 1 && s5.media[0].gh == 22 && s5.media[0].gw == 31 && s5.image_pads == 682,
           "large picture at the default limit: 22 x 31 (HTTP %d)", r.status);

    // ---- 6. Streamed, and with the server's own thinking passes: every pass carries the media.
    {
        Stream st;
        st.open(rig.port, "POST", "/v1/chat/completions", chat_image(url("image/bmp", a), "\"stream\": true, \"max_tokens\": 8"));
        expect(st.finish(10000) && st.status() == 200 && read_chat_stream(st.body()).done, "streamed image request ends with [DONE]");
        n0 = seen_n();
        const std::string req = R"({"max_tokens": 300, "thinking_budget_tokens": 20, "messages": [{"role": "user", "content": [{"type": "text", "text": "fake:think=200 fake:tokens=5"}, {"type": "image_url", "image_url": {"url": )" +
                                jstr(url("image/bmp", a)) + "}}]}]}";
        r = rig.post("/v1/chat/completions", req);
        seen = rig.engine->seen();
        bool all = seen.size() >= n0 + 2;
        for (size_t i = n0; all && i < seen.size(); ++i)
            all = seen[i].media.size() == 1 && seen[i].media[0].key == ea.key && seen[i].media[0].cell == seen[n0].media[0].cell &&
                  seen[i].image_pads == 64 && seen[i].prompt_tokens >= seen[n0].prompt_tokens;
        expect(r.status == 200 && all, "thinking budget by a second pass: %zu passes, each with the image's span",
               seen.size() - n0);
    }

    // ---- 7. Refusals: none reaches the engine.
    {
        n0 = seen_n();
        const uint64_t sub0 = rig.engine->counters().submitted;
        struct Case {
            const char* what;
            std::string path, body;
            int status;
            const char* text;
        };
        const std::string chat = "/v1/chat/completions";
        const Case cases[] = {
            {"https URL", chat, chat_image("https://example.com/cat.png"), 400, "remote URLs"},
            {"http URL", chat, chat_image("http://127.0.0.1/cat.png"), 400, "remote URLs"},
            {"file URL", chat, chat_image("file:///C:/cat.png"), 400, "local files"},
            {"Windows path", chat, chat_image("C:\\cat.png"), 400, "local files"},
            {"ftp URL", chat, chat_image("ftp://host/cat.png"), 400, "only data: URLs"},
            {"broken base64", chat, chat_image("data:image/png;base64,@@@@!!"), 400, "could not be read"},
            {"not a picture", chat, chat_image("data:image/png;base64,AAAAAAAAAAAA"), 400, "could not be read"},
            {"empty data URL", chat, chat_image("data:,"), 400, "image 1 of the request"},
            {"no URL", chat, R"({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]})", 400, "no picture"},
            {"responses file_id", "/v1/responses",
             R"({"input": [{"role": "user", "content": [{"type": "input_image", "file_id": "file-123"}]}]})", 400, "file_id"},
            {"messages file source", "/v1/messages",
             R"({"model": "x", "max_tokens": 8, "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "file", "file_id": "f"}}]}]})",
             400, "Files API"},
            {"messages url source", "/v1/messages",
             R"({"model": "x", "max_tokens": 8, "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}}]}]})",
             400, "remote URLs"},
            {"raw prompt with a pad", "/v1/completions", R"({"prompt": "a <|image_pad|> b", "max_tokens": 4})", 400, "<|image_pad|>"},
            {"raw prompt with a video pad", "/v1/completions", R"({"prompt": "<|video_pad|>", "max_tokens": 4})", 400, "<|video_pad|>"},
            {"second picture broken", chat,
             R"({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": )" + jstr(url("image/bmp", a)) +
                 R"(}}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]})",
             400, "image 2 of the request"},
            {"video not decodable", chat,
             R"({"messages": [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAAAAAA"}}]}]})",
             400, "video 1 of the request"},
        };
        for (const Case& c : cases) {
            const HttpResult x = rig.post(c.path, c.body);
            const std::string msg = error_message(x.body);
            expect(x.status == c.status && msg.find(c.text) != std::string::npos, "refusal %s: HTTP %d %s", c.what, x.status,
                   x.body.substr(0, 240).c_str());
        }
        expect(seen_n() == n0 && rig.engine->counters().submitted == sub0, "refusals: none reached the engine");
    }

    // ---- 8. The monitor keeps the request without the picture's base64.
    {
        J list(rig.get("/api/monitor").body);
        bool found = false, short_form = true;
        for (const json::Value& rec : list["requests"].items()) {
            J d(rig.get("/api/monitor?id=" + std::string(rec["id"].as_string())).body);
            const std::string_view in = d["input"].as_string();
            if (in.find("data:image/bmp;base64,") == std::string_view::npos) continue;
            found = true;
            short_form = short_form && in.find("characters)") != std::string_view::npos && in.size() < 4000;
        }
        expect(found && short_form, "monitor: pictures as a short note (found %d)", found);
    }

    // ---- 9. Video: a 3-second clip as a video_url data URL; one span per frame group, all cached on a resend.
    if (have_clip) {
        auto v = media::preprocess_video_bytes(std::span(reinterpret_cast<const uint8_t*>(clip.data()), clip.size()));
        expect(v.has_value(), "video: src/media reads the clip");
        if (v) {
            const int groups = v->plan.grid.t, gh = v->plan.grid.h / 2, gw = v->plan.grid.w / 2;
            const std::string req = R"({"max_tokens": 8, "messages": [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": )" +
                                    jstr(url("video/mp4", clip)) + R"(}}, {"type": "text", "text": "What happens?"}]}]})";
            J m0(rig.get("/metrics").body);
            const double t0 = now_ms();
            r = rig.post("/v1/chat/completions", req);
            const double first = now_ms() - t0;
            const FakeEngine::Seen s = rig.engine->seen().back();
            bool ok = r.status == 200 && s.media.size() == static_cast<size_t>(groups) &&
                      s.video_pads == static_cast<size_t>(groups * gh * gw) && s.image_pads == 0;
            for (size_t g = 0; ok && g < s.media.size(); ++g) {
                ok = s.media[g].gh == gh && s.media[g].gw == gw;
                if (g > 0) ok = ok && s.media[g].cell > s.media[g - 1].cell + gh * gw + 2 && s.media[g].key != s.media[g - 1].key;
            }
            expect(ok, "video: %d groups of %d x %d, a span each with its own key (HTTP %d, spans %zu, pads %zu)", groups, gh, gw,
                   r.status, s.media.size(), s.video_pads);
            const double t1 = now_ms();
            r = rig.post("/v1/chat/completions", req);
            const double second = now_ms() - t1;
            J m3(rig.get("/metrics").body);
            expect(r.status == 200 && vstats(m3)["cache_hits"].as_int64() - vstats(m0)["cache_hits"].as_int64() == groups &&
                       vstats(m3)["tower_calls"].as_int64() == vstats(m0)["tower_calls"].as_int64() + 1,
                   "video resent: every group from the cache, the tower ran once for the first: %s", dump(vstats(m3)).c_str());
            std::printf("vision: video %d groups of %d x %d rows: first request %.0f ms, resent %.0f ms (no ffmpeg run)\n", groups,
                        gh, gw, first, second);
        }
    } else {
        std::printf("vision: video skipped (no ffmpeg on PATH or no clip)\n");
    }

    // ---- 10. Vision off: a picture is refused with 400 and /health says no images.
    {
        Rig off(tok, fo, cfg);
        const HttpResult x = off.post("/v1/chat/completions", chat_image(url("image/bmp", a)));
        J h(off.get("/health").body);
        expect(x.status == 400 && error_message(x.body).find("images") != std::string::npos && !h["images"].as_bool() &&
                   off.engine->counters().submitted == 0,
               "vision off: HTTP %d %s", x.status, x.body.substr(0, 160).c_str());
    }

    // ---- 11. A small cache (260 rows) and pictures up to 262,144 pixels: resizing at the option, eviction, 503 while
    //          a running request holds the rows, 400 for a request larger than the cache.
    {
        auto small = make_fake_tower(260);
        ServerConfig sc;
        sc.vision.image_max_pixels = 262144;
        FakeOptions slow = fo;
        slow.decode_tok_s = 100;   // a request of 60 tokens holds its rows for about 0.6 s
        Rig rs(tok, slow, sc, small.get());
        r = rs.post("/v1/chat/completions", chat_image(url("image/png", large)));
        const FakeEngine::Seen s = rs.engine->seen().back();
        expect(r.status == 200 && s.media.size() == 1 && s.media[0].gh == 13 && s.media[0].gw == 19 && s.image_pads == 247,
               "--image-max-pixels 262144: 1000 x 700 resized to 13 x 19 rows (HTTP %d)", r.status);
        // 247 rows cached; five 64-row pictures: the first evicts the large one, the fifth the first
        for (uint32_t seed = 10; seed < 15; ++seed) rs.post("/v1/chat/completions", chat_image(url("image/bmp", bmp(64, 64, seed))));
        J m4(rs.get("/metrics").body);
        expect(vstats(m4)["evictions"].as_int64() == 2 && vstats(m4)["cache_rows"].as_int64() == 256 &&
                   vstats(m4)["rows_in_use"].as_int64() == 256 && vstats(m4)["cache_entries"].as_int64() == 4,
               "small cache: evicts the oldest: %s", dump(vstats(m4)).c_str());
        r = rs.post("/v1/chat/completions", chat_image(url("image/bmp", bmp(64, 64, 10))));
        J m5(rs.get("/metrics").body);
        expect(r.status == 200 && vstats(m5)["tower_calls"].as_int64() == vstats(m4)["tower_calls"].as_int64() + 1,
               "small cache: an evicted picture runs the tower again");
        // a running request holds the large picture's 247 rows: a new picture finds 13 free rows and nothing to evict
        const size_t before = rs.engine->seen().size();
        Stream h;
        h.open(rs.port, "POST", "/v1/chat/completions",
               chat_image(url("image/png", large), "\"stream\": true, \"max_tokens\": 60, \"reasoning_effort\": \"none\""));
        const double t = now_ms();
        while (rs.engine->seen().size() == before && now_ms() - t < 3000) h.pump(5);
        const HttpResult busy = rs.post("/v1/chat/completions", chat_image(url("image/bmp", bmp(64, 64, 22))));
        expect(busy.status == 503 && error_message(busy.body).find("full") != std::string::npos,
               "cache held by a running request: HTTP %d %s", busy.status, busy.body.substr(0, 200).c_str());
        expect(h.finish(10000) && h.status() == 200, "the running request ends normally");
        // the server lets go of the rows just after the stream's last byte: a moment later they are free
        HttpResult later;
        for (int tries = 0; tries < 20; ++tries) {
            later = rs.post("/v1/chat/completions", chat_image(url("image/bmp", bmp(64, 64, 22))));
            if (later.status != 503) break;
#ifdef _WIN32
            Sleep(50);
#else
            sys::sleep_ms(50);
#endif
        }
        expect(later.status == 200, "after the running request ended the same picture is served (HTTP %d)", later.status);
        // a request whose pictures alone need more rows than the cache has
        const std::string both = R"({"max_tokens": 4, "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": )" +
                                 jstr(url("image/png", large)) + R"(}}, {"type": "image_url", "image_url": {"url": )" +
                                 jstr(url("image/bmp", bmp(64, 64, 30))) + "}}]}]}";
        const HttpResult big = rs.post("/v1/chat/completions", both);
        expect(big.status == 400 && error_message(big.body).find("embedding cache") != std::string::npos,
               "pictures of 311 rows into a cache of 260: HTTP %d %s", big.status, big.body.substr(0, 200).c_str());
    }
    J mf(rig.get("/metrics").body);
    char what[200];
    std::snprintf(what, sizeof what, "3 families, 3 pictures in one request, resize, passes, 16 refusals, monitor, %s, cache "
                                     "(hits %lld, misses %lld)",
                  have_clip ? "video" : "no video", static_cast<long long>(vstats(mf)["cache_hits"].as_int64()),
                  static_cast<long long>(vstats(mf)["cache_misses"].as_int64()));
    clock.report("vision", what);
}

}  // namespace fp4::server::test
