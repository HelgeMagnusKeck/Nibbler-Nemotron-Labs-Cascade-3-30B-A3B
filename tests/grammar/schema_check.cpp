// schema_check.cpp - the test-only JSON reader and schema validator of schema_check.h: numbers compared as exact
// decimals of their text, string lengths in code points, patterns by std::wregex, formats by hand.
#include "tests/grammar/schema_check.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cwchar>
#include <regex>

namespace fp4::grammar::check {

namespace {

using json::Value;

// ---- UTF-8 ----

bool next_cp(std::string_view s, size_t& i, uint32_t& cp) {
    const auto b = [&](size_t k) { return static_cast<uint8_t>(s[k]); };
    const uint8_t c = b(i);
    size_t n;
    if (c < 0x80) {
        cp = c;
        n = 1;
    } else if (c >= 0xC2 && c < 0xE0) {
        cp = c & 0x1F;
        n = 2;
    } else if (c >= 0xE0 && c < 0xF0) {
        cp = c & 0x0F;
        n = 3;
    } else if (c >= 0xF0 && c < 0xF5) {
        cp = c & 0x07;
        n = 4;
    } else {
        return false;
    }
    if (i + n > s.size()) return false;
    for (size_t k = 1; k < n; ++k) {
        if ((b(i + k) & 0xC0) != 0x80) return false;
        cp = cp << 6 | (b(i + k) & 0x3F);
    }
    if ((n == 3 && cp < 0x800) || (n == 4 && (cp < 0x10000 || cp > 0x10FFFF)) || (cp >= 0xD800 && cp < 0xE000))
        return false;
    i += n;
    return true;
}

void put_utf8(uint32_t cp, std::string& out) {
    if (cp < 0x80) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800) {
        out += static_cast<char>(0xC0 | cp >> 6);
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += static_cast<char>(0xE0 | cp >> 12);
        out += static_cast<char>(0x80 | (cp >> 6 & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | cp >> 18);
        out += static_cast<char>(0x80 | (cp >> 12 & 0x3F));
        out += static_cast<char>(0x80 | (cp >> 6 & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    }
}

size_t code_points(std::string_view s) {
    size_t n = 0;
    for (char c : s) n += (static_cast<uint8_t>(c) & 0xC0) != 0x80;
    return n;
}

// ---- the JSON reader ----

struct Reader {
    std::string_view s;
    size_t i = 0;
    int depth = 0;

    void blank() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    }
    bool lit(std::string_view w) {
        if (s.substr(i, w.size()) != w) return false;
        i += w.size();
        return true;
    }
    bool hex4(uint32_t& v) {
        if (i + 4 > s.size()) return false;
        v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = s[i++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else return false;
        }
        return true;
    }
    bool string(std::string& out) {
        if (!lit("\"")) return false;
        while (i < s.size()) {
            const auto c = static_cast<uint8_t>(s[i]);
            if (c == '"') {
                ++i;
                return true;
            }
            if (c < 0x20) return false;
            if (c != '\\') {
                uint32_t cp;
                const size_t at = i;
                if (!next_cp(s, i, cp)) return false;
                out.append(s.substr(at, i - at));
                continue;
            }
            if (++i >= s.size()) return false;
            const char e = s[i++];
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    uint32_t v;
                    if (!hex4(v)) return false;
                    if (v >= 0xDC00 && v < 0xE000) return false;
                    if (v >= 0xD800 && v < 0xDC00) {
                        uint32_t lo;
                        if (!lit("\\u") || !hex4(lo) || lo < 0xDC00 || lo >= 0xE000) return false;
                        v = 0x10000 + ((v - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    put_utf8(v, out);
                    break;
                }
                default: return false;
            }
        }
        return false;
    }
    bool number(std::string& out) {
        const size_t at = i;
        lit("-");
        if (lit("0")) {
        } else if (i < s.size() && s[i] >= '1' && s[i] <= '9') {
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        } else {
            return false;
        }
        if (lit(".")) {
            const size_t f = i;
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
            if (i == f) return false;
        }
        if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
            ++i;
            if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
            const size_t e = i;
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
            if (i == e) return false;
        }
        out.assign(s.substr(at, i - at));
        return true;
    }
    bool value(Node& v) {
        if (++depth > 512) return false;
        blank();
        bool ok = false;
        if (i >= s.size()) {
            ok = false;
        } else if (s[i] == '{') {
            ++i;
            v.kind = Node::object;
            blank();
            if (lit("}")) {
                ok = true;
            } else {
                while (true) {
                    std::string key;
                    blank();
                    if (!string(key)) break;
                    blank();
                    if (!lit(":")) break;
                    Node x;
                    if (!value(x)) break;
                    bool found = false;
                    for (auto& m : v.members)
                        if (m.first == key) {
                            m.second = std::move(x);
                            found = true;
                            break;
                        }
                    if (!found) v.members.emplace_back(std::move(key), std::move(x));
                    blank();
                    if (lit(",")) continue;
                    ok = lit("}");
                    break;
                }
            }
        } else if (s[i] == '[') {
            ++i;
            v.kind = Node::array;
            blank();
            if (lit("]")) {
                ok = true;
            } else {
                while (true) {
                    Node x;
                    if (!value(x)) break;
                    v.items.push_back(std::move(x));
                    blank();
                    if (lit(",")) continue;
                    ok = lit("]");
                    break;
                }
            }
        } else if (s[i] == '"') {
            v.kind = Node::string;
            ok = string(v.text);
        } else if (lit("true")) {
            v.kind = Node::boolean;
            v.b = true;
            ok = true;
        } else if (lit("false")) {
            v.kind = Node::boolean;
            ok = true;
        } else if (lit("null")) {
            v.kind = Node::null;
            ok = true;
        } else {
            v.kind = Node::number;
            ok = number(v.text);
        }
        --depth;
        return ok;
    }
};

// ---- exact decimals: value = 0.digits * 10^exp, digits without leading or trailing zeros (empty: zero) ----

struct Dec {
    bool neg = false;
    std::string digits;
    long exp = 0;
};

Dec dec(std::string_view t) {
    Dec d;
    size_t i = 0;
    if (i < t.size() && t[i] == '-') d.neg = true, ++i;
    std::string all;
    long point = 0;
    while (i < t.size() && t[i] >= '0' && t[i] <= '9') all += t[i++], ++point;
    if (i < t.size() && t[i] == '.') {
        ++i;
        while (i < t.size() && t[i] >= '0' && t[i] <= '9') all += t[i++];
    }
    if (i < t.size() && (t[i] == 'e' || t[i] == 'E')) {
        ++i;
        const bool eneg = i < t.size() && t[i] == '-';
        if (i < t.size() && (t[i] == '+' || t[i] == '-')) ++i;
        long e = 0;
        while (i < t.size() && t[i] >= '0' && t[i] <= '9') e = std::min(e * 10 + (t[i++] - '0'), 100000L);
        point += eneg ? -e : e;
    }
    size_t lead = 0;
    while (lead < all.size() && all[lead] == '0') ++lead;
    all.erase(0, lead);
    point -= static_cast<long>(lead);
    while (!all.empty() && all.back() == '0') all.pop_back();
    d.digits = all;
    d.exp = all.empty() ? 0 : point;
    if (all.empty()) d.neg = false;
    return d;
}

int cmp_mag(const Dec& a, const Dec& b) {
    if (a.digits.empty() || b.digits.empty()) return a.digits.empty() ? (b.digits.empty() ? 0 : -1) : 1;
    if (a.exp != b.exp) return a.exp < b.exp ? -1 : 1;
    return a.digits < b.digits ? -1 : a.digits > b.digits ? 1 : 0;
}

int cmp(const Dec& a, const Dec& b) {
    if (a.neg != b.neg) return a.neg ? -1 : 1;
    const int m = cmp_mag(a, b);
    return a.neg ? -m : m;
}

bool is_int(const Dec& d) { return d.digits.empty() || static_cast<long>(d.digits.size()) <= d.exp; }

// x / m is an integer (m > 0).
bool multiple(const Dec& x, const Dec& m) {
    if (x.digits.empty()) return true;
    const long sx = x.exp - static_cast<long>(x.digits.size()), sm = m.exp - static_cast<long>(m.digits.size());
    if (sx < sm || m.digits.size() > 18 || sx - sm > 5000) return false;
    uint64_t mv = 0;
    for (char c : m.digits) mv = mv * 10 + static_cast<uint64_t>(c - '0');
    uint64_t r = 0;
    for (char c : x.digits) r = (r * 10 + static_cast<uint64_t>(c - '0')) % mv;
    for (long k = 0; k < sx - sm; ++k) r = r * 10 % mv;
    return r == 0;
}

std::string number_text(const Value& v) {
    if (v.is_int64()) return std::to_string(v.as_int64());
    if (!v.integer_text().empty()) return std::string(v.integer_text());
    std::string t;
    json::dump(v, t);
    return t;
}

// ---- equality of a document node and a schema value (numbers by value, true is not 1) ----

bool equal(const Node& a, const Value& b, int depth = 0) {
    if (depth > 600) return false;
    switch (a.kind) {
        case Node::null: return b.is_null();
        case Node::boolean: return b.is_bool() && b.as_bool() == a.b;
        case Node::number: return b.is_number() && cmp(dec(a.text), dec(number_text(b))) == 0;
        case Node::string: return b.is_string() && b.as_string() == a.text;
        case Node::array:
            if (!b.is_array() || b.size() != a.items.size()) return false;
            for (size_t i = 0; i < a.items.size(); ++i)
                if (!equal(a.items[i], b[i], depth + 1)) return false;
            return true;
        case Node::object:
            if (!b.is_object() || b.size() != a.members.size()) return false;
            for (const auto& [k, x] : a.members) {
                const Value* o = b.find(k);
                if (!o || !equal(x, *o, depth + 1)) return false;
            }
            return true;
    }
    return false;
}

bool equal(const Node& a, const Node& b) {
    if (a.kind != b.kind) return false;
    switch (a.kind) {
        case Node::null: return true;
        case Node::boolean: return a.b == b.b;
        case Node::number: return cmp(dec(a.text), dec(b.text)) == 0;
        case Node::string: return a.text == b.text;
        case Node::array:
            if (a.items.size() != b.items.size()) return false;
            for (size_t i = 0; i < a.items.size(); ++i)
                if (!equal(a.items[i], b.items[i])) return false;
            return true;
        case Node::object:
            if (a.members.size() != b.members.size()) return false;
            for (const auto& [k, x] : a.members) {
                bool found = false;
                for (const auto& [k2, y] : b.members)
                    if (k == k2) {
                        found = equal(x, y);
                        break;
                    }
                if (!found) return false;
            }
            return true;
    }
    return false;
}

// ---- formats ----

bool digits(std::string_view s, size_t at, size_t n) {
    if (at + n > s.size()) return false;
    for (size_t k = 0; k < n; ++k)
        if (s[at + k] < '0' || s[at + k] > '9') return false;
    return true;
}
int num(std::string_view s, size_t at, size_t n) {
    int v = 0;
    for (size_t k = 0; k < n; ++k) v = v * 10 + (s[at + k] - '0');
    return v;
}

bool date_ok(std::string_view s) {
    if (s.size() != 10 || !digits(s, 0, 4) || s[4] != '-' || !digits(s, 5, 2) || s[7] != '-' || !digits(s, 8, 2))
        return false;
    const int y = num(s, 0, 4), m = num(s, 5, 2), d = num(s, 8, 2);
    if (m < 1 || m > 12 || d < 1) return false;
    const bool leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    constexpr int kDays[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    return d <= kDays[m - 1] + (m == 2 && leap ? 1 : 0);
}

bool time_ok(std::string_view s) {
    if (s.size() < 9 || !digits(s, 0, 2) || s[2] != ':' || !digits(s, 3, 2) || s[5] != ':' || !digits(s, 6, 2))
        return false;
    if (num(s, 0, 2) > 23 || num(s, 3, 2) > 59 || num(s, 6, 2) > 60) return false;
    size_t i = 8;
    if (s[i] == '.') {
        const size_t f = ++i;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        if (i == f) return false;
    }
    if (i < s.size() && (s[i] == 'Z' || s[i] == 'z')) return i + 1 == s.size();
    if (i < s.size() && (s[i] == '+' || s[i] == '-'))
        return s.size() == i + 6 && digits(s, i + 1, 2) && s[i + 3] == ':' && digits(s, i + 4, 2) &&
               num(s, i + 1, 2) <= 23 && num(s, i + 4, 2) <= 59;
    return false;
}

// RFC 3339 appendix A.
bool duration_ok(std::string_view s) {
    size_t i = 0;
    const auto unit = [&](char u) {   // 1*DIGIT u
        size_t k = i;
        while (k < s.size() && s[k] >= '0' && s[k] <= '9') ++k;
        if (k == i || k >= s.size() || s[k] != u) return false;
        i = k + 1;
        return true;
    };
    const auto dur_time = [&] {
        if (i >= s.size() || s[i] != 'T') return false;
        ++i;
        if (unit('H')) {
            if (unit('M')) unit('S');
            return true;
        }
        if (unit('M')) {
            unit('S');
            return true;
        }
        return unit('S');
    };
    if (s.empty() || s[0] != 'P') return false;
    i = 1;
    const size_t save = i;
    if (unit('W')) return i == s.size();
    i = save;
    bool date = false;
    if (unit('Y')) {
        date = true;
        if (unit('M')) unit('D');
    } else if (unit('M')) {
        date = true;
        unit('D');
    } else if (unit('D')) {
        date = true;
    }
    if (i < s.size() && s[i] == 'T') {
        if (!dur_time()) return false;
    } else if (!date) {
        return false;
    }
    return i == s.size();
}

bool label_ok(std::string_view l) {
    if (l.empty() || l.size() > 63 || l.front() == '-' || l.back() == '-') return false;
    for (char c : l)
        if (!std::isalnum(static_cast<unsigned char>(c)) && c != '-') return false;
    return true;
}

bool hostname_ok(std::string_view s) {
    if (s.empty() || s.size() > 253) return false;
    size_t at = 0;
    while (true) {
        const size_t dot = s.find('.', at);
        if (!label_ok(s.substr(at, dot == std::string_view::npos ? std::string_view::npos : dot - at))) return false;
        if (dot == std::string_view::npos) return true;
        at = dot + 1;
    }
}

bool ipv4_ok(std::string_view s) {
    int parts = 0;
    size_t i = 0;
    while (true) {
        size_t k = i;
        while (k < s.size() && s[k] >= '0' && s[k] <= '9' && k - i < 4) ++k;
        if (k == i || k - i > 3 || (k - i > 1 && s[i] == '0') || num(s, i, k - i) > 255) return false;
        ++parts;
        if (k == s.size()) return parts == 4;
        if (s[k] != '.' || parts == 4) return false;
        i = k + 1;
    }
}

bool ipv6_ok(std::string_view s) {
    const size_t dc = s.find("::");
    if (dc != std::string_view::npos && s.find("::", dc + 1) != std::string_view::npos) return false;
    const auto groups = [](std::string_view part, int& count, bool last_may_be_v4) {
        count = 0;
        if (part.empty()) return true;
        size_t at = 0;
        while (true) {
            const size_t colon = part.find(':', at);
            const std::string_view g = part.substr(at, colon == std::string_view::npos ? std::string_view::npos : colon - at);
            if (colon == std::string_view::npos && last_may_be_v4 && g.find('.') != std::string_view::npos) {
                if (!ipv4_ok(g)) return false;
                count += 2;
                return true;
            }
            if (g.empty() || g.size() > 4) return false;
            for (char c : g)
                if (!std::isxdigit(static_cast<unsigned char>(c))) return false;
            ++count;
            if (colon == std::string_view::npos) return true;
            at = colon + 1;
        }
    };
    int a, b;
    if (dc == std::string_view::npos) return groups(s, a, true) && a == 8;
    if (!groups(s.substr(0, dc), a, false) || !groups(s.substr(dc + 2), b, true)) return false;
    return a + b <= 7;
}

bool uuid_ok(std::string_view s) {
    if (s.size() != 36) return false;
    for (size_t i = 0; i < 36; ++i) {
        const bool dash = i == 8 || i == 13 || i == 18 || i == 23;
        if (dash ? s[i] != '-' : !std::isxdigit(static_cast<unsigned char>(s[i]))) return false;
    }
    return true;
}

bool atext(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || std::string_view("!#$%&'*+/=?^_`{|}~-").find(c) != std::string_view::npos;
}

bool email_ok(std::string_view s) {
    const size_t at = s.rfind('@');
    if (at == std::string_view::npos || at == 0) return false;
    const std::string_view local = s.substr(0, at), domain = s.substr(at + 1);
    bool prev_dot = true;
    for (char c : local) {
        if (c == '.') {
            if (prev_dot) return false;
            prev_dot = true;
        } else if (atext(c)) {
            prev_dot = false;
        } else {
            return false;
        }
    }
    if (prev_dot) return false;
    return hostname_ok(domain);
}

bool uri_chars_ok(std::string_view s) {
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '%') {
            if (i + 2 >= s.size() || !std::isxdigit(static_cast<unsigned char>(s[i + 1])) ||
                !std::isxdigit(static_cast<unsigned char>(s[i + 2])))
                return false;
            i += 2;
            continue;
        }
        if (!std::isalnum(static_cast<unsigned char>(c)) &&
            std::string_view("-._~:/?#[]@!$&'()*+,;=").find(c) == std::string_view::npos)
            return false;
    }
    return true;
}

bool uri_ok(std::string_view s) {
    const size_t colon = s.find(':');
    if (colon == std::string_view::npos || colon == 0 || !std::isalpha(static_cast<unsigned char>(s[0]))) return false;
    for (size_t i = 1; i < colon; ++i)
        if (!std::isalnum(static_cast<unsigned char>(s[i])) && s[i] != '+' && s[i] != '-' && s[i] != '.') return false;
    return uri_chars_ok(s);
}

bool json_pointer_ok(std::string_view s) {
    if (s.empty()) return true;
    if (s[0] != '/') return false;
    for (size_t i = 0; i < s.size(); ++i)
        if (s[i] == '~' && (i + 1 >= s.size() || (s[i + 1] != '0' && s[i + 1] != '1'))) return false;
    return true;
}

// ---- patterns ----

std::wstring wide(std::string_view s, bool& ok, bool subject_only = false) {
    std::wstring w;
    ok = true;
    for (size_t i = 0; i < s.size();) {
        uint32_t cp;
        if (!next_cp(s, i, cp)) {
            ok = false;
            return w;
        }
        if constexpr (sizeof(wchar_t) == 2) {
            // UTF-16 code units would change what . and classes match: a character above U+FFFF stands in as a
            // private-use one, the same to every pattern here that names neither (subject_only)
            if (cp >= 0x10000) {
                if (!subject_only) {
                    ok = false;
                    return w;
                }
                cp = 0xE000;
            }
        }
        w += static_cast<wchar_t>(cp);
    }
    return w;
}

const std::wstring& js_space() {
    static const std::wstring s = [] {
        std::wstring w = L"\t\n\v\f\r \u00a0\u1680";
        for (wchar_t c = 0x2000; c <= 0x200A; ++c) w += c;
        w += L"\u2028\u2029\u202f\u205f\u3000\ufeff";
        return w;
    }();
    return s;
}

// The pattern for std::wregex: ECMAScript's meaning of \d \w \s and '.', named groups as plain ones.
bool translate(std::string_view p, std::wstring& out) {
    bool ok;
    const std::wstring w = wide(p, ok);
    if (!ok) return false;
    bool in_class = false;
    for (size_t i = 0; i < w.size(); ++i) {
        const wchar_t c = w[i];
        if (c == L'\\' && i + 1 < w.size()) {
            const wchar_t e = w[i + 1];
            ++i;
            const wchar_t* inner = nullptr;
            std::wstring sp = js_space();
            if (e == L'd' || e == L'D') inner = L"0-9";
            else if (e == L'w' || e == L'W') inner = L"A-Za-z0-9_";
            if (e == L'd' || e == L'w' || e == L's') {
                const std::wstring body = e == L's' ? sp : std::wstring(inner);
                out += in_class ? body : L"[" + body + L"]";
            } else if (e == L'D' || e == L'W' || e == L'S') {
                if (in_class) return false;
                out += L"[^" + (e == L'S' ? sp : std::wstring(inner)) + L"]";
            } else if (e == L'u' && i + 1 < w.size() && w[i + 1] == L'{') {
                const size_t close = w.find(L'}', i);
                if (close == std::wstring::npos) return false;
                const unsigned long v = std::wcstoul(w.substr(i + 2, close - i - 2).c_str(), nullptr, 16);
                if (v >= 0x10000 && sizeof(wchar_t) == 2) return false;
                const auto ch = static_cast<wchar_t>(v);
                if (std::wstring_view(L"\\^$.|?*+()[]{}-/").find(ch) != std::wstring_view::npos) out += L'\\';
                out += ch;
                i = close;
            } else {
                out += L'\\';
                out += e;
            }
            continue;
        }
        if (in_class) {
            if (c == L']') in_class = false;
            out += c;
            continue;
        }
        if (c == L'[') {
            in_class = true;
            out += c;
            if (i + 1 < w.size() && w[i + 1] == L'^') out += w[++i];
            if (i + 1 < w.size() && w[i + 1] == L']') return false;   // []: ECMAScript's empty class
            continue;
        }
        if (c == L'.') {
            out += L"[^\n\r\u2028\u2029]";
            continue;
        }
        if (c == L'(' && i + 2 < w.size() && w[i + 1] == L'?' && w[i + 2] == L'<' && i + 3 < w.size() &&
            w[i + 3] != L'=' && w[i + 3] != L'!') {
            const size_t close = w.find(L'>', i);
            if (close == std::wstring::npos) return false;
            out += L'(';
            i = close;
            continue;
        }
        out += c;
    }
    return true;
}

// ---- the validator ----

struct Validator {
    const Value& root;
    std::string why;

    bool no(const std::string& path, const std::string& msg) {
        if (why.empty()) why = path + ": " + msg;
        return false;
    }

    const Value* resolve(std::string_view r) {
        if (r == "#") return &root;
        if (!r.starts_with("#/")) return nullptr;
        const Value* cur = &root;
        size_t i = 2;
        while (true) {
            const size_t slash = r.find('/', i);
            std::string part;
            const std::string_view raw = r.substr(i, slash == std::string_view::npos ? std::string_view::npos : slash - i);
            for (size_t k = 0; k < raw.size(); ++k) {
                if (raw[k] == '~' && k + 1 < raw.size()) {
                    part += raw[k + 1] == '0' ? '~' : '/';
                    ++k;
                } else if (raw[k] == '%' && k + 2 < raw.size()) {
                    part += static_cast<char>(std::stoi(std::string(raw.substr(k + 1, 2)), nullptr, 16));
                    k += 2;
                } else {
                    part += raw[k];
                }
            }
            if (cur->is_object()) cur = cur->find(part);
            else if (cur->is_array()) cur = std::stoul(part) < cur->size() ? &(*cur)[std::stoul(part)] : nullptr;
            else cur = nullptr;
            if (!cur) return nullptr;
            if (slash == std::string_view::npos) return cur;
            i = slash + 1;
        }
    }

    static bool type_is(const Node& v, std::string_view t) {
        if (t == "null") return v.kind == Node::null;
        if (t == "boolean") return v.kind == Node::boolean;
        if (t == "string") return v.kind == Node::string;
        if (t == "array") return v.kind == Node::array;
        if (t == "object") return v.kind == Node::object;
        if (t == "number") return v.kind == Node::number;
        if (t == "integer") return v.kind == Node::number && is_int(dec(v.text));
        return false;
    }

    bool run(const Value& s, const Node& v, const std::string& path, int depth) {
        if (depth > 400) return no(path, "too deep");
        if (s.is_bool()) return s.as_bool() || no(path, "false schema");
        if (!s.is_object()) return no(path, "schema is not an object");
        if (const Value* r = s.find("$ref")) {
            const Value* t = resolve(r->as_string());
            if (!t) return no(path, "unresolved $ref");
            if (!run(*t, v, path, depth + 1)) return false;
        }
        if (const Value* t = s.find("type")) {
            bool ok = false;
            if (t->is_string()) ok = type_is(v, t->as_string());
            for (const Value& x : t->items()) ok = ok || type_is(v, x.as_string());
            if (!ok && !(v.kind == Node::null && s["nullable"].as_bool())) return no(path, "type");
        }
        if (const Value* e = s.find("enum")) {
            bool ok = false;
            for (const Value& x : e->items()) ok = ok || equal(v, x);
            if (!ok) return no(path, "enum");
        }
        if (const Value* c = s.find("const"); c && !equal(v, *c)) return no(path, "const");
        for (std::string_view key : {"allOf", "anyOf", "oneOf"}) {
            const Value* list = s.find(key);
            if (!list) continue;
            size_t hits = 0;
            for (const Value& x : list->items()) {
                Validator sub{root, {}};
                const bool ok = sub.run(x, v, path, depth + 1);
                hits += ok;
                if (key == "allOf" && !ok) return no(path, "allOf: " + sub.why);
            }
            if (key == "anyOf" && hits == 0) return no(path, "anyOf");
            if (key == "oneOf" && hits != 1) return no(path, "oneOf matched " + std::to_string(hits));
        }
        if (const Value* n = s.find("not")) {
            Validator sub{root, {}};
            if (sub.run(*n, v, path, depth + 1)) return no(path, "not");
        }
        if (const Value* c = s.find("if")) {
            Validator sub{root, {}};
            const Value* branch = sub.run(*c, v, path, depth + 1) ? s.find("then") : s.find("else");
            if (branch && !run(*branch, v, path, depth + 1)) return false;
        }
        switch (v.kind) {
            case Node::string: return string(s, v, path);
            case Node::number: return number(s, v, path);
            case Node::array: return array(s, v, path, depth);
            case Node::object: return object(s, v, path, depth);
            default: return true;
        }
    }

    bool string(const Value& s, const Node& v, const std::string& path) {
        const auto n = static_cast<int64_t>(code_points(v.text));
        if (const Value* m = s.find("minLength"); m && n < m->as_int64()) return no(path, "minLength");
        if (const Value* m = s.find("maxLength"); m && m->is_int64() && n > m->as_int64()) return no(path, "maxLength");
        if (const Value* p = s.find("pattern")) {
            bool known = false;
            const bool hit = pattern_search(p->as_string(), v.text, known);
            if (!known) return no(path, "pattern not checkable here");
            if (!hit) return no(path, "pattern");
        }
        if (const Value* f = s.find("format"); f && !format_ok(f->as_string(), v.text))
            return no(path, "format " + std::string(f->as_string()));
        return true;
    }

    bool number(const Value& s, const Node& v, const std::string& path) {
        const Dec x = dec(v.text);
        for (std::string_view key : {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"}) {
            const Value* b = s.find(key);
            if (!b) continue;
            const bool low = key == "minimum" || key == "exclusiveMinimum";
            bool excl = key.starts_with("exclusive");
            Dec bound;
            if (b->is_bool()) {
                const Value* base = s.find(low ? "minimum" : "maximum");
                if (!b->as_bool() || !base) continue;
                bound = dec(number_text(*base));
                excl = true;
            } else {
                bound = dec(number_text(*b));
            }
            const int c = cmp(x, bound);
            if (low ? (c < 0 || (excl && c == 0)) : (c > 0 || (excl && c == 0))) return no(path, std::string(key));
        }
        if (const Value* m = s.find("multipleOf"); m && !multiple(x, dec(number_text(*m)))) return no(path, "multipleOf");
        return true;
    }

    bool array(const Value& s, const Node& v, const std::string& path, int depth) {
        const size_t n = v.items.size();
        if (const Value* m = s.find("minItems"); m && static_cast<int64_t>(n) < m->as_int64()) return no(path, "minItems");
        if (const Value* m = s.find("maxItems"); m && m->is_int64() && static_cast<int64_t>(n) > m->as_int64())
            return no(path, "maxItems");
        const Value* prefix = s.find("prefixItems");
        const Value* items = s.find("items");
        const Value* rest = items;
        if (!prefix && items && items->is_array()) {
            prefix = items;
            rest = s.find("additionalItems");
        }
        for (size_t i = 0; i < n; ++i) {
            const std::string p = path + "/" + std::to_string(i);
            if (prefix && i < prefix->size()) {
                if (!run((*prefix)[i], v.items[i], p, depth + 1)) return false;
            } else if (rest && !run(*rest, v.items[i], p, depth + 1)) {
                return false;
            }
        }
        if (s["uniqueItems"].as_bool())
            for (size_t i = 0; i < n; ++i)
                for (size_t j = i + 1; j < n; ++j)
                    if (equal(v.items[i], v.items[j])) return no(path, "uniqueItems");
        if (const Value* c = s.find("contains")) {
            size_t hits = 0;
            for (const Node& x : v.items) {
                Validator sub{root, {}};
                hits += sub.run(*c, x, path, depth + 1);
            }
            if (hits < (s.find("minContains") ? static_cast<size_t>(s["minContains"].as_int64()) : 1))
                return no(path, "contains");
        }
        return true;
    }

    bool object(const Value& s, const Node& v, const std::string& path, int depth) {
        const size_t n = v.members.size();
        if (const Value* m = s.find("minProperties"); m && static_cast<int64_t>(n) < m->as_int64())
            return no(path, "minProperties");
        if (const Value* m = s.find("maxProperties"); m && static_cast<int64_t>(n) > m->as_int64())
            return no(path, "maxProperties");
        for (const Value& r : s["required"].items()) {
            bool found = false;
            for (const auto& m : v.members) found = found || m.first == r.as_string();
            if (!found) return no(path, "required " + std::string(r.as_string()));
        }
        const Value* props = s.find("properties");
        const Value* pattern_props = s.find("patternProperties");
        const Value* addl = s.find("additionalProperties");
        for (const auto& [k, x] : v.members) {
            const std::string p = path + "/" + k;
            bool declared = false;
            if (props)
                if (const Value* ps = props->find(k)) {
                    declared = true;
                    if (!run(*ps, x, p, depth + 1)) return false;
                }
            if (pattern_props)
                for (const json::Member& pm : pattern_props->members()) {
                    bool known = false;
                    if (pattern_search(pm.key, k, known)) {
                        declared = true;
                        if (!run(pm.value, x, p, depth + 1)) return false;
                    }
                }
            if (!declared && addl && !run(*addl, x, p, depth + 1)) return false;
            if (const Value* pn = s.find("propertyNames")) {
                Node key;
                key.kind = Node::string;
                key.text = k;
                if (!run(*pn, key, p, depth + 1)) return false;
            }
        }
        return true;
    }
};

}  // namespace

bool read_json(std::string_view text, Node& out) {
    Reader r{text};
    out = Node{};
    if (!r.value(out)) return false;
    r.blank();
    return r.i == text.size();
}

bool validate(const json::Value& schema, const json::Value& root, const Node& v, std::string& why) {
    Validator val{root, {}};
    const bool ok = val.run(schema, v, "#", 0);
    why = val.why;
    return ok;
}

bool same(const Node& a, const Node& b) { return equal(a, b); }

bool format_ok(std::string_view f, std::string_view s) {
    if (f == "date") return date_ok(s);
    if (f == "time") return time_ok(s);
    if (f == "date-time") {
        const size_t t = s.find_first_of("Tt");
        return t == 10 && date_ok(s.substr(0, 10)) && time_ok(s.substr(11));
    }
    if (f == "duration") return duration_ok(s);
    if (f == "email") return email_ok(s);
    if (f == "hostname") return hostname_ok(s);
    if (f == "ipv4") return ipv4_ok(s);
    if (f == "ipv6") return ipv6_ok(s);
    if (f == "uuid") return uuid_ok(s);
    if (f == "uri") return uri_ok(s);
    if (f == "uri-reference") return uri_chars_ok(s);
    if (f == "json-pointer") return json_pointer_ok(s);
    if (f == "relative-json-pointer") {
        size_t i = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        if (i == 0 || (i > 1 && s[0] == '0')) return false;
        return s.substr(i) == "#" || json_pointer_ok(s.substr(i));
    }
    return true;
}

bool pattern_search(std::string_view pattern, std::string_view s, bool& known) {
    known = false;
    std::wstring p;
    if (!translate(pattern, p)) return false;
    bool ok;
    const std::wstring w = wide(s, ok, true);
    if (!ok || p.find(L'\ue000') != std::wstring::npos) return false;
    try {
        const std::wregex re(p, std::regex::ECMAScript);
        known = true;
        return std::regex_search(w, re);
    } catch (const std::regex_error&) {
        return false;
    }
}

}  // namespace fp4::grammar::check
