// main.cpp - nibbler.exe, the server program: the Cascade-3 engine (src/nh/engine, linked when that component is
// built), or with --fake the FakeEngine, which serves every route with deterministic replies at a chosen speed. The
// options are options.cpp's table.
// On Linux the program is `nibbler`; SIGINT (Ctrl+C), SIGTERM (systemd, kill) and SIGHUP (the terminal went away) stop
// it as Ctrl+C and a closed console do on Windows. Windows has no SIGTERM: a program without the server's console (the
// App, the stop script) asks for the clean stop by setting the named event Local\nibbler-stop-<pid>.
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/eventfd.h>
#include <unistd.h>

#include <cerrno>
#include <csignal>

#include "src/sys/linux.h"
#endif

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>

#include "src/json/writer.h"
#include "src/model/paths.h"
#include "src/server/fake_engine.h"
#include "src/server/options.h"
#include "src/server/server.h"
#ifdef FP4_WITH_ENGINE
#include "src/gpu/gpu.h"
#endif
#include "src/text/tokenizer.h"

namespace {

#ifdef _WIN32
HANDLE g_quit = nullptr;

BOOL WINAPI on_ctrl(DWORD) {
    SetEvent(g_quit);
    return TRUE;
}

// The clean stop asked for from outside (Windows' stand-in for SIGTERM): the requests end and the
// engine closes. A session-local name, so only programs of this
// logon session can set it; null when it cannot be made (then only Ctrl+C and killing the process stop it).
HANDLE make_stop_event() {
    const std::wstring name = L"Local\\nibbler-stop-" + std::to_wstring(GetCurrentProcessId());
    return CreateEventW(nullptr, TRUE, FALSE, name.c_str());
}

// The folder of nibbler.exe: an installed server finds its models in <exe dir>\..\models.
std::filesystem::path exe_dir() {
    std::wstring path(32768, L'\0');
    const DWORD n = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    if (n == 0 || n >= path.size()) return {};
    path.resize(n);
    return std::filesystem::path(path).parent_path();
}
#else
// The stop signal's way to the main thread: the handler adds to this eventfd's counter and main sleeps in a read of
// it. write() is on the list of calls a signal handler may make, the counter keeps a signal that arrives before the
// read, and nothing has to be blocked: threads and the programs the server starts (ffmpeg) keep the default signal
// mask, which blocking the signals for sigwait() would have handed down to them.
int g_quit = -1;

void on_stop_signal(int) {
    const int saved = errno;   // the interrupted code may be between a call and its look at errno
    const uint64_t one = 1;
    (void)!write(g_quit, &one, sizeof one);
    errno = saved;
}

// Sleeps until SIGINT or SIGTERM (or SIGHUP, unless the program was started with it ignored, as nohup does).
// The first signal starts the clean stop; then the signals get their default action back, so a second one ends a
// stop that hangs. Returns false when the wait could not be set up.
bool wait_for_stop_signal() {
    g_quit = eventfd(0, EFD_CLOEXEC);
    if (g_quit < 0) return false;
    struct sigaction sa {};
    sa.sa_handler = on_stop_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESTART;   // a thread the signal lands on goes on with the call it was in
    struct sigaction hup {};
    const bool with_hup = sigaction(SIGHUP, nullptr, &hup) == 0 && hup.sa_handler != SIG_IGN;
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    if (with_hup) sigaction(SIGHUP, &sa, nullptr);
    uint64_t n = 0;
    while (read(g_quit, &n, sizeof n) < 0 && errno == EINTR) {
    }
    std::signal(SIGINT, SIG_DFL);
    std::signal(SIGTERM, SIG_DFL);
    if (with_hup) std::signal(SIGHUP, SIG_DFL);
    return true;
}

// The folder of nibbler: an installed server finds its models in <program dir>/../models.
std::filesystem::path exe_dir() { return fp4::sys::exe_path().parent_path(); }
#endif

// --plan's answer when no plan can be made (no model files): the same JSON shape with ok false.
[[maybe_unused]] std::string plan_error(const std::string& message) {   // unused without the engine
    std::string out(message.size() * 6 + 64, '\0');
    fp4::json::Writer w(out.data(), out.size());
    w.begin_object().key("format").integer(1).key("ok").boolean(false).key("error").string(message).end_object();
    out.resize(w.size());
    return out;
}

// The last component of a folder's path (/v1/status "checkpoint": the name only, the path stays on this machine); a
// trailing separator is not a component.
[[maybe_unused]] std::string folder_name(std::string_view dir) {   // unused without the engine
#ifdef _WIN32
    constexpr std::string_view seps = "/\\";
#else
    constexpr std::string_view seps = "/";
#endif
    while (dir.size() > 1 && seps.find(dir.back()) != std::string_view::npos) dir.remove_suffix(1);
    const size_t cut = dir.find_last_of(seps);
    return std::string(cut == std::string_view::npos ? dir : dir.substr(cut + 1));
}

}  // namespace

int main(int argc, char** argv) {
    // The start's parts in seconds, for the line before "nibbler: engine"
    const auto t_main = std::chrono::steady_clock::now();
    const auto since = [](std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
    };
#ifndef _WIN32
    // A client that hangs up while it is written to must give the writer an error (EPIPE), not end the server. Set
    // before any thread starts.
    std::signal(SIGPIPE, SIG_IGN);
#endif
    fp4::server::Options opt;
    std::string err;
    if (!fp4::server::parse_options(std::span<const char* const>(argv, static_cast<size_t>(argc)).subspan(argc > 0 ? 1 : 0), opt, err)) {
        std::fprintf(stderr, "nibbler: %s\n", err.c_str());
        return 2;
    }
    if (opt.help) {
        std::fputs(fp4::server::help_text().c_str(), stdout);
        return 0;
    }
    for (const std::string& note : opt.notes) std::fprintf(stderr, "nibbler: %s\n", note.c_str());
#ifndef FP4_WITH_ENGINE
    if (!opt.use_fake) {
        std::fprintf(stderr, "nibbler: built without the engine (src/nh/engine): start with --fake\n");
        return 2;
    }
#endif
    // Where the model files are, and all there before anything big starts (the fake engine needs the tokenizer only).
    const fp4::model::ModelPaths mp = fp4::model::find_models(opt.files, exe_dir());
    std::string missing = fp4::model::missing_model_file(mp, !opt.use_fake, false);
    opt.engine.model_dir = mp.model_dir;
    if (opt.plan) {   // stdout holds the JSON alone
        std::string json;
        if (!missing.empty()) {
            while (missing.back() == '\n' || missing.back() == '\r') missing.pop_back();
            json = plan_error(missing);
        } else {
#ifdef FP4_WITH_ENGINE
            json = fp4::Engine::plan(opt.engine, 0.0, opt.server.port);
#else
            json = plan_error("built without the engine");
#endif
        }
        std::printf("%s\n", json.c_str());
        return json.find("\"ok\":true") != std::string::npos ? 0 : 1;
    }
    std::printf("nibbler: model files: %s\n", fp4::model::describe_models(mp).c_str());
    std::fflush(stdout);
    if (!missing.empty()) {
        std::fprintf(stderr, "nibbler: %s", missing.c_str());
        return 1;
    }
    fp4::text::Tokenizer tok;
    if (!tok.load(mp.model_dir, &err)) {
        std::fprintf(stderr, "nibbler: tokenizer (%s): %s\n", mp.model_dir.c_str(), err.c_str());
        return 1;
    }
    const double t_files = since(t_main);
    fp4::server::ServerConfig& cfg = opt.server;
    std::unique_ptr<fp4::Engine> engine;
    if (opt.use_fake) {
        cfg.model_path = mp.model_dir + " (fake engine)";
        engine = std::make_unique<fp4::server::FakeEngine>(tok, opt.fake);
    } else {
#ifdef FP4_WITH_ENGINE
        auto e = fp4::Engine::open(opt.engine);
        if (!e) {
            std::fprintf(stderr, "nibbler: the engine did not start: %s\n", e.error().message.c_str());
            return 1;
        }
        engine = std::move(*e);
        cfg.model_path = mp.model_dir;
        cfg.checkpoint = folder_name(mp.model_dir);
        cfg.held_memory = [] { return fp4::gpu::held(); };
#endif
    }
    const double t_engine = since(t_main);
    fp4::server::ApiServer server(cfg, *engine, tok);
    if (!server.start()) {
        std::fprintf(stderr, "nibbler: %s\n", server.error());
        return 1;
    }
    std::printf("nibbler: start %.2f s: model files and tokenizer %.2f, engine %.2f, listening %.2f\n", since(t_main),
                t_files, t_engine - t_files, since(t_main) - t_engine);
    if (opt.use_fake)
        std::printf("nibbler: fake engine, %s on http://%s:%u, %d slots, context %d, %.0f tok/s, read %.0f tok/s\n",
                    cfg.model_id.c_str(), cfg.address.c_str(), server.port(), opt.fake.slots, opt.fake.n_ctx,
                    opt.fake.decode_tok_s, opt.fake.prompt_tok_s);
    else
        std::printf("nibbler: engine, %s on http://%s:%u, context %d\n", cfg.model_id.c_str(), cfg.address.c_str(),
                    server.port(), engine->status().n_ctx);
    if (const std::string o = engine->options(); !o.empty()) std::printf("nibbler: options %s\n", o.c_str());
    std::fflush(stdout);
#ifdef _WIN32
    g_quit = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    SetConsoleCtrlHandler(on_ctrl, TRUE);
    if (HANDLE stop = make_stop_event()) {
        const HANDLE both[2] = {g_quit, stop};
        WaitForMultipleObjects(2, both, FALSE, INFINITE);
    } else {
        WaitForSingleObject(g_quit, INFINITE);
    }
#else
    if (!wait_for_stop_signal()) {
        std::fprintf(stderr, "nibbler: the wait for a stop signal could not be set up (%s)\n", std::strerror(errno));
        server.stop(2000);
        return 1;
    }
#endif
    std::printf("nibbler: stopping\n");
    server.stop(2000);
    return 0;
}
