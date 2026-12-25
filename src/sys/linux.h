// linux.h - the Linux build's small system calls under our own names: waiting on a word (futex), sleeping, the
// pause instruction, thread names and priority, random bytes, the program's own path, a file mapped for reading, the
// free RAM. Header only, included only from the Linux side of an #ifdef _WIN32 pair; the Windows side calls Win32
// directly, as it always did.
#pragma once
#ifndef __linux__
#error "src/sys/linux.h is for the Linux build only"
#endif

#include <cerrno>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <semaphore>
#include <string>

#include <fcntl.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/random.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace fp4::sys {

// Sleeps while the 32-bit word at `word` still holds `seen`, until a wake on that address or `timeout_ms` passes
// (negative: no limit). Like WaitOnAddress it may return early for no reason: callers read the word again.
// Returns false only when the time ran out.
inline bool wait_on_word(const void* word, uint32_t seen, int timeout_ms = -1) noexcept {
    timespec ts{};
    timespec* limit = nullptr;
    if (timeout_ms >= 0) {
        ts.tv_sec = timeout_ms / 1000;
        ts.tv_nsec = static_cast<long>(timeout_ms % 1000) * 1'000'000L;
        limit = &ts;
    }
    const long r = syscall(SYS_futex, const_cast<void*>(word), FUTEX_WAIT_PRIVATE, seen, limit, nullptr, 0);
    return !(r == -1 && errno == ETIMEDOUT);
}
// The address is only a key (as with WakeByAddressAll): the word may already be gone when this runs.
inline void wake_all(const void* word) noexcept {
    syscall(SYS_futex, const_cast<void*>(word), FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
}
inline void wake_one(const void* word) noexcept {
    syscall(SYS_futex, const_cast<void*>(word), FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
}

inline void sleep_ms(unsigned ms) noexcept {
    timespec ts{static_cast<time_t>(ms / 1000), static_cast<long>(ms % 1000) * 1'000'000L};
    while (nanosleep(&ts, &ts) != 0 && errno == EINTR) {
    }
}
// Gives the rest of the time slice away (SwitchToThread).
inline void yield_thread() noexcept { sched_yield(); }
// The spin-wait hint (YieldProcessor). On the Arm cores `yield` is a no-op that still tells the core it is spinning.
#ifdef __x86_64__
inline void cpu_pause() noexcept { __asm__ __volatile__("pause"); }
#else
inline void cpu_pause() noexcept { __asm__ __volatile__("yield"); }
#endif

// The calling thread before others (THREAD_PRIORITY_HIGHEST's job): a nice value of -5 for this thread alone, which a
// process may ask for only with CAP_SYS_NICE or a raised RLIMIT_NICE (docs/linux.md). Refused, the thread keeps its
// priority, which costs speed only on a machine busy with other work. No real-time class: threads that spin would
// lock everything else out of their cores.
inline void raise_thread() noexcept { (void)setpriority(PRIO_PROCESS, static_cast<id_t>(gettid()), -5); }

// Names the calling thread for debuggers and top -H. Linux keeps 15 bytes.
inline void name_thread(const char* name) noexcept {
    char n[16];
    size_t i = 0;
    for (; name[i] != '\0' && i < 15; ++i) n[i] = name[i];
    n[i] = '\0';
    pthread_setname_np(pthread_self(), n);
}

// Random bytes from the kernel. Returns false when the kernel gave fewer than asked for.
inline bool random_bytes(void* out, size_t n) noexcept {
    auto* p = static_cast<unsigned char*>(out);
    while (n > 0) {
        const ssize_t got = getrandom(p, n, 0);
        if (got < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        p += got;
        n -= static_cast<size_t>(got);
    }
    return true;
}

// The running program's file (GetModuleFileNameW). Empty when /proc is not there.
inline std::filesystem::path exe_path() {
    std::error_code ec;
    auto p = std::filesystem::read_symlink("/proc/self/exe", ec);
    return ec ? std::filesystem::path{} : p;
}

// A whole file mapped for reading (CreateFileMapping and MapViewOfFile). The mapping outlives the descriptor.
class MappedFile {
public:
    const uint8_t* base = nullptr;

    MappedFile() = default;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    ~MappedFile() {
        if (base) munmap(const_cast<uint8_t*>(base), size_);
    }
    // False when it cannot be opened or mapped (errno says why).
    bool open(const std::filesystem::path& p) noexcept {
        const int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) return false;
        struct stat st {};
        void* m = MAP_FAILED;
        if (fstat(fd, &st) == 0 && st.st_size > 0) m = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) return false;
        size_ = static_cast<size_t>(st.st_size);
        base = static_cast<const uint8_t*>(m);
        madvise(m, size_, MADV_SEQUENTIAL);   // read ahead further: a load goes through each shard once
        return true;
    }

private:
    size_t size_ = 0;
};

// Brings a part of a mapped file into memory before the caller goes through it, by whole blocks and at most four at a
// time. Threads that meet the pages one by one instead get in each other's way in the kernel: 4.8 GB not in the page
// cache by 20 threads took 1.1 s and 22 s of the cores' time, by 4 this way 0.4 s and 0.8 s; a whole load right after
// WSL's start 14 to over 80 s (2026-12-25). What is there already is only mapped. A kernel before 5.14 refuses: then the
// pages come one by one.
inline void read_in(const void* p, size_t bytes) noexcept {
    static std::counting_semaphore<4> at_once(4);
    static const uintptr_t page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
    if (bytes == 0) return;
    const uintptr_t a = reinterpret_cast<uintptr_t>(p) & ~(page - 1), b = reinterpret_cast<uintptr_t>(p) + bytes;
    at_once.acquire();
    (void)madvise(reinterpret_cast<void*>(a), b - a, 22);   // MADV_POPULATE_READ, which older headers do not name
    at_once.release();
}

// The RAM the kernel can hand out without swapping (/proc/meminfo MemAvailable: free pages and the page cache it would
// give back), in bytes; 0 when it cannot be read.
inline uint64_t ram_available() noexcept {
    std::FILE* f = std::fopen("/proc/meminfo", "re");
    if (!f) return 0;
    char line[128];
    unsigned long long kib = 0;
    while (std::fgets(line, sizeof line, f))
        if (std::sscanf(line, "MemAvailable: %llu", &kib) == 1) break;
    std::fclose(f);
    return static_cast<uint64_t>(kib) * 1024;
}
// Whether this is a WSL virtual machine: the GPU is then the Windows host's, reached through this device.
inline bool under_wsl() noexcept { return access("/dev/dxg", F_OK) == 0; }

// Monotonic nanoseconds (QueryPerformanceCounter's job).
inline uint64_t monotonic_ns() noexcept {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1'000'000'000ull + static_cast<uint64_t>(ts.tv_nsec);
}

}  // namespace fp4::sys
