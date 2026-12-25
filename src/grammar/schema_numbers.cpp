// schema_numbers.cpp - bounded numbers as digit grammars (schema_numbers.h). Integer ranges are split into segments
// of a fixed prefix, one digit range and free digits, as one writes [123, 4567] by hand; a multipleOf step c * 10^z
// follows the remainder mod c digit by digit and ends in z zeros. Decimals split at the integer part and compare
// the fraction digit by digit.
#include "src/grammar/schema_numbers.h"

#include <algorithm>
#include <map>

#include "src/json/writer.h"

namespace fp4::grammar::num {

namespace {

using gw::Ex;

void normalize(Dec& d) {
    const size_t nz = d.i.find_first_not_of('0');
    d.i = nz == std::string::npos ? "0" : d.i.substr(nz);
    while (!d.f.empty() && d.f.back() == '0') d.f.pop_back();
    if (d.i == "0" && d.f.empty()) d.neg = false;
}

int mag_compare(const Dec& a, const Dec& b) {
    if (a.i.size() != b.i.size()) return a.i.size() < b.i.size() ? -1 : 1;
    if (const int c = a.i.compare(b.i)) return c < 0 ? -1 : 1;
    if (const int c = a.f.compare(b.f)) return c < 0 ? -1 : 1;
    return 0;
}

// Non-negative integer digit strings.
std::string add_one(std::string s) {
    for (size_t k = s.size(); k-- > 0;) {
        if (s[k] != '9') {
            ++s[k];
            return s;
        }
        s[k] = '0';
    }
    return "1" + s;
}

std::string sub_one(std::string s) {   // s > 0
    for (size_t k = s.size(); k-- > 0;) {
        if (s[k] != '0') {
            --s[k];
            break;
        }
        s[k] = '9';
    }
    const size_t nz = s.find_first_not_of('0');
    return nz == std::string::npos ? "0" : s.substr(nz);
}

int cmp_digits(const std::string& a, const std::string& b) {
    if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
    const int c = a.compare(b);
    return c < 0 ? -1 : c > 0 ? 1 : 0;
}

uint32_t mod_digits(std::string_view s, uint32_t c) {
    uint32_t r = 0;
    for (char ch : s) r = (r * 10 + static_cast<uint32_t>(ch - '0')) % c;
    return r;
}

Dec signed_add_one(Dec d) {
    if (!d.neg) d.i = add_one(d.i);
    else d.i = sub_one(d.i);
    normalize(d);
    return d;
}

Dec signed_sub_one(Dec d) {
    if (d.neg) d.i = add_one(d.i);
    else if (d.i == "0") d.neg = true, d.i = "1";
    else d.i = sub_one(d.i);
    normalize(d);
    return d;
}

Dec ceil_of(Dec d) {
    if (d.f.empty()) return d;
    d.f.clear();
    if (!d.neg) d.i = add_one(d.i);
    normalize(d);
    return d;
}

Dec floor_of(Dec d) {
    if (d.f.empty()) return d;
    d.f.clear();
    if (d.neg) d.i = add_one(d.i);
    normalize(d);
    return d;
}

Ex digit_range(int lo, int hi) {
    if (lo > hi) return gw::never();
    return gw::cls(gw::CharSet::range(static_cast<uint32_t>('0' + lo), static_cast<uint32_t>('0' + hi)));
}

Ex any_digits(int64_t min, int64_t max) { return gw::rep(digit_range(0, 9), min, max); }

// One piece of an integer range: prefix, then one digit in [lo, hi] (none when lo < 0), then `free` digits (at least
// `free` when open).
struct Seg {
    std::string prefix;
    int lo = -1, hi = -1;
    int64_t free = 0;
    bool open = false;
};

// [a, b] for digit strings of equal length.
void same_length(const std::string& a, const std::string& b, std::vector<Seg>& out) {
    if (a == b) {
        out.push_back({a, -1, -1, 0, false});
        return;
    }
    size_t i = 0;
    while (a[i] == b[i]) ++i;
    const std::string p = a.substr(0, i);
    const size_t rest = a.size() - i - 1;
    const bool a_zero = a.find_first_not_of('0', i + 1) == std::string::npos;
    const bool b_nine = b.find_first_not_of('9', i + 1) == std::string::npos;
    const int da = a[i] - '0', db = b[i] - '0';
    if (!a_zero) same_length(a, p + a[i] + std::string(rest, '9'), out);
    const int lo = a_zero ? da : da + 1, hi = b_nine ? db : db - 1;
    if (lo <= hi) out.push_back({p, lo, hi, static_cast<int64_t>(rest), false});
    if (!b_nine) same_length(p + b[i] + std::string(rest, '0'), b, out);
}

// Non-negative integers [a, b] (b empty: no upper end), written without leading zeros.
void segments(const std::string& a, const std::optional<std::string>& b, std::vector<Seg>& out) {
    const size_t la = a.size();
    const size_t lb = b ? b->size() : la;
    for (size_t len = la; len <= lb; ++len) {
        const std::string lo = len == la ? a : "1" + std::string(len - 1, '0');
        const std::string hi = b && len == lb ? *b : std::string(len, '9');
        if (cmp_digits(lo, hi) <= 0) same_length(lo, hi, out);
    }
    if (!b) out.push_back({"", 1, 9, static_cast<int64_t>(la), true});
}

// The digit grammars that follow a remainder mod c: exactly n more digits ending at remainder 0 (fixed), or at least
// n more (open).
struct ModTables {
    gw::Rules& rules;
    uint32_t c;
    std::map<std::pair<int64_t, uint32_t>, Ex> fixed, open;
    std::map<uint32_t, Ex> loop;

    // the digits d that lead from r to s
    std::vector<std::pair<uint32_t, gw::CharSet>> steps(uint32_t r) const {
        std::vector<std::pair<uint32_t, gw::CharSet>> out;
        for (uint32_t d = 0; d < 10; ++d) {
            const uint32_t s = (r * 10 + d) % c;
            auto it = std::find_if(out.begin(), out.end(), [&](const auto& e) { return e.first == s; });
            if (it == out.end()) out.push_back({s, gw::CharSet::one('0' + d)});
            else it->second.add('0' + d, '0' + d);
        }
        return out;
    }
    Ex exact(int64_t n, uint32_t r) {
        if (n == 0) return r == 0 ? gw::eps() : gw::never();
        auto it = fixed.find({n, r});
        if (it != fixed.end()) return it->second;
        std::vector<Ex> alts;
        for (auto& [s, set] : steps(r)) alts.push_back(gw::seq({gw::cls(set), exact(n - 1, s)}));
        const Ex e = rules.named("m" + std::to_string(c) + "-" + std::to_string(n) + "-" + std::to_string(r), gw::alt(alts));
        fixed[{n, r}] = e;
        return e;
    }
    Ex any(uint32_t r) {
        auto it = loop.find(r);
        if (it != loop.end()) return it->second;
        const std::string name = rules.fresh("m" + std::to_string(c) + "-any-" + std::to_string(r));
        loop[r] = gw::ref(name);
        std::vector<Ex> alts;
        if (r == 0) alts.push_back(gw::eps());
        for (auto& [s, set] : steps(r)) alts.push_back(gw::seq({gw::cls(set), any(s)}));
        rules.define(name, gw::alt(alts));
        return gw::ref(name);
    }
    Ex at_least(int64_t n, uint32_t r) {
        if (n == 0) return any(r);
        auto it = open.find({n, r});
        if (it != open.end()) return it->second;
        std::vector<Ex> alts;
        for (auto& [s, set] : steps(r)) alts.push_back(gw::seq({gw::cls(set), at_least(n - 1, s)}));
        const Ex e = rules.named("m" + std::to_string(c) + "-ge" + std::to_string(n) + "-" + std::to_string(r), gw::alt(alts));
        open[{n, r}] = e;
        return e;
    }
};

Ex emit_segments(const std::vector<Seg>& segs, const std::string& zeros, ModTables* mod) {
    std::vector<Ex> alts;
    for (const Seg& s : segs) {
        if (!mod) {
            alts.push_back(gw::seq({gw::lit(s.prefix), s.lo >= 0 ? digit_range(s.lo, s.hi) : gw::eps(),
                                    any_digits(s.free, s.open ? -1 : s.free), gw::lit(zeros)}));
            continue;
        }
        const uint32_t r0 = mod_digits(s.prefix, mod->c);
        const auto tail = [&](uint32_t r) { return s.open ? mod->at_least(s.free, r) : mod->exact(s.free, r); };
        if (s.lo < 0) {
            alts.push_back(gw::seq({gw::lit(s.prefix), tail(r0), gw::lit(zeros)}));
            continue;
        }
        std::vector<std::pair<uint32_t, gw::CharSet>> groups;
        for (int d = s.lo; d <= s.hi; ++d) {
            const uint32_t r = (r0 * 10 + static_cast<uint32_t>(d)) % mod->c;
            auto it = std::find_if(groups.begin(), groups.end(), [&](const auto& e) { return e.first == r; });
            const auto ch = static_cast<uint32_t>('0' + d);
            if (it == groups.end()) groups.push_back({r, gw::CharSet::one(ch)});
            else it->second.add(ch, ch);
        }
        for (auto& [r, set] : groups) alts.push_back(gw::seq({gw::lit(s.prefix), gw::cls(set), tail(r), gw::lit(zeros)}));
    }
    return gw::alt(alts);
}

constexpr uint32_t kMaxModulus = 100;

// Non-negative integers [a, b] (b empty: no end) that are multiples of c * 10^z.
Ex magnitudes(std::string a, std::optional<std::string> b, uint32_t c, size_t z, gw::Rules& rules) {
    std::vector<Ex> alts;
    if (z > 0) {   // q * 10^z with q in [ceil(a / 10^z), floor(b / 10^z)]
        const auto drop = [&](const std::string& s) { return s.size() <= z ? std::string("0") : s.substr(0, s.size() - z); };
        const bool exact = a.size() > z ? a.find_first_not_of('0', a.size() - z) == std::string::npos : a == "0";
        std::string qa = drop(a);
        if (!exact) qa = add_one(qa);
        if (b) b = drop(*b);
        a = qa;
        if (b && cmp_digits(a, *b) > 0) return gw::never();
        if (a == "0") {   // zero is written "0", not followed by the zeros
            alts.push_back(gw::lit("0"));
            if (b && *b == "0") return gw::alt(alts);
            a = "1";
        }
    } else if (b && cmp_digits(a, *b) > 0) {
        return gw::never();
    }
    std::vector<Seg> segs;
    segments(a, b, segs);
    ModTables tables{rules, c, {}, {}, {}};
    alts.push_back(emit_segments(segs, std::string(z, '0'), c > 1 ? &tables : nullptr));
    return gw::alt(alts);
}

// ---- decimals ----

struct Frac {
    int max;   // fraction digits allowed; < 0: any number

    bool can(size_t pos) const { return max < 0 || static_cast<int64_t>(pos) < max; }
    Ex tail(size_t pos) const {   // any digits from pos on
        if (max < 0) return any_digits(0, -1);
        return static_cast<int64_t>(pos) >= max ? gw::eps() : any_digits(0, max - static_cast<int64_t>(pos));
    }
    Ex zeros(size_t pos, int64_t min) const {
        if (max < 0) return gw::rep(gw::lit("0"), min, -1);
        const int64_t left = max - static_cast<int64_t>(pos);
        return left < min ? gw::never() : gw::rep(gw::lit("0"), min, left);
    }
    // digits from pos on, at least one of them not zero
    Ex nonzero(size_t pos) const {
        if (max < 0) return gw::seq({gw::star(gw::lit("0")), digit_range(1, 9), any_digits(0, -1)});
        if (!can(pos)) return gw::never();
        return gw::alt({gw::seq({digit_range(1, 9), tail(pos + 1)}), gw::seq({gw::lit("0"), nonzero(pos + 1)})});
    }
    // the digits S from pos on with 0.S >= 0.F[pos..] (> when excl); F has no trailing zeros
    Ex at_least(const std::string& f, size_t pos, bool excl) const {
        if (pos >= f.size()) return excl ? nonzero(pos) : tail(pos);
        if (!can(pos)) return gw::never();
        const int d = f[pos] - '0';
        return gw::alt({gw::seq({digit_range(d + 1, 9), tail(pos + 1)}),
                        gw::seq({gw::lit(std::string(1, f[pos])), at_least(f, pos + 1, excl)})});
    }
    // 0.S <= 0.F[pos..] (< when excl); S may be empty unless `nonempty`
    Ex at_most(const std::string& f, size_t pos, bool excl, bool nonempty) const {
        if (pos >= f.size()) return excl ? gw::never() : zeros(pos, nonempty ? 1 : 0);
        std::vector<Ex> alts;
        if (!nonempty) alts.push_back(gw::eps());
        if (can(pos)) {
            const int d = f[pos] - '0';
            alts.push_back(gw::seq({digit_range(0, d - 1), tail(pos + 1)}));
            alts.push_back(gw::seq({gw::lit(std::string(1, f[pos])), at_most(f, pos + 1, excl, false)}));
        }
        return gw::alt(alts);
    }

    Ex any_part() const {
        if (max == 0) return gw::eps();
        return gw::opt(gw::seq({gw::lit("."), any_digits(1, max < 0 ? -1 : max)}));
    }
    Ex ge(const std::string& f, bool excl) const {
        if (f.empty() && !excl) return any_part();
        return gw::seq({gw::lit("."), at_least(f, 0, excl)});
    }
    Ex le(const std::string& f, bool excl) const {
        if (f.empty()) return excl ? gw::never() : gw::opt(gw::seq({gw::lit("."), zeros(0, 1)}));
        return gw::opt(gw::seq({gw::lit("."), at_most(f, 0, excl, true)}));
    }
    // fraction in [0.A, 0.B] (open ends by the flags), A <= B
    Ex between(const std::string& a, bool a_excl, const std::string& b, bool b_excl) const {
        if (a.empty() && !a_excl) return le(b, b_excl);
        const int c = a.compare(b);
        if (c > 0) return gw::never();
        if (c == 0) {
            if (a_excl || b_excl) return gw::never();
            if (a.empty()) return gw::opt(gw::seq({gw::lit("."), zeros(0, 1)}));
            if (max >= 0 && static_cast<int64_t>(a.size()) > max) return gw::never();
            return gw::seq({gw::lit("."), gw::lit(a), zeros(a.size(), 0)});
        }
        const auto at = [](const std::string& s, size_t k) { return k < s.size() ? s[k] : '0'; };
        size_t p = 0;
        while (at(a, p) == at(b, p)) ++p;
        // P(j): the digits from j on, the common prefix first
        std::vector<Ex> part(p + 1);
        {
            if (!can(p)) {
                part[p] = gw::never();
            } else {
                const int ap = at(a, p) - '0', bp = at(b, p) - '0';
                part[p] = gw::alt({gw::seq({gw::lit(std::string(1, at(a, p))), at_least(a, p + 1, a_excl)}),
                                   gw::seq({digit_range(ap + 1, bp - 1), tail(p + 1)}),
                                   gw::seq({gw::lit(std::string(1, at(b, p))), at_most(b, p + 1, b_excl, false)})});
            }
        }
        for (size_t j = p; j-- > 0;) {
            if (!can(j)) {
                part[j] = gw::never();
                continue;
            }
            // ending right after this digit is in range when A has no digit beyond it (and A itself is allowed)
            const Ex next = j + 1 >= a.size() && !a_excl ? gw::opt(part[j + 1]) : part[j + 1];
            part[j] = gw::seq({gw::lit(std::string(1, at(b, j))), next});
        }
        return gw::seq({gw::lit("."), part[0]});
    }
};

Ex int_part(const std::string& a, const std::optional<std::string>& b) {
    std::vector<Seg> segs;
    if (b && cmp_digits(a, *b) > 0) return gw::never();
    segments(a, b, segs);
    return emit_segments(segs, "", nullptr);
}

// Magnitudes m >= 0 between lo and hi (no hi: no end).
Ex magnitude(const Bound& lo, const std::optional<Bound>& hi, const Frac& fr) {
    const std::string& A = lo.v.i;
    if (!hi) {
        return gw::alt({gw::seq({gw::lit(A), fr.ge(lo.v.f, lo.excl)}),
                        gw::seq({int_part(add_one(A), std::nullopt), fr.any_part()})});
    }
    const std::string& B = hi->v.i;
    if (A == B) return gw::seq({gw::lit(A), fr.between(lo.v.f, lo.excl, hi->v.f, hi->excl)});
    std::vector<Ex> alts;
    alts.push_back(gw::seq({gw::lit(A), fr.ge(lo.v.f, lo.excl)}));
    const std::string a1 = add_one(A), b1 = sub_one(B);
    if (cmp_digits(a1, b1) <= 0) alts.push_back(gw::seq({int_part(a1, b1), fr.any_part()}));
    alts.push_back(gw::seq({gw::lit(B), fr.le(hi->v.f, hi->excl)}));
    return gw::alt(alts);
}

bool empty_range(const Bound& lo, const std::optional<Bound>& hi) {
    if (!hi) return false;
    const int c = compare(lo.v, hi->v);
    return c > 0 || (c == 0 && (lo.excl || hi->excl));
}

}  // namespace

bool parse(std::string_view t, Dec& out) {
    out = Dec();
    size_t k = 0;
    if (k < t.size() && t[k] == '-') out.neg = true, ++k;
    std::string mant;
    int64_t point = 0;
    const size_t d0 = k;
    while (k < t.size() && t[k] >= '0' && t[k] <= '9') mant += t[k++];
    point = static_cast<int64_t>(mant.size());
    if (k == d0) return false;
    if (k < t.size() && t[k] == '.') {
        ++k;
        const size_t f0 = k;
        while (k < t.size() && t[k] >= '0' && t[k] <= '9') mant += t[k++];
        if (k == f0) return false;
    }
    if (k < t.size() && (t[k] == 'e' || t[k] == 'E')) {
        ++k;
        bool eneg = false;
        if (k < t.size() && (t[k] == '+' || t[k] == '-')) eneg = t[k++] == '-';
        int64_t e = 0;
        const size_t e0 = k;
        while (k < t.size() && t[k] >= '0' && t[k] <= '9') e = std::min<int64_t>(e * 10 + (t[k++] - '0'), 100000);
        if (k == e0 || e > 400) return false;
        point += eneg ? -e : e;
    }
    if (k != t.size()) return false;
    if (point <= 0) {
        out.i = "0";
        out.f = std::string(static_cast<size_t>(-point), '0') + mant;
    } else if (point >= static_cast<int64_t>(mant.size())) {
        out.i = mant + std::string(static_cast<size_t>(point) - mant.size(), '0');
    } else {
        out.i = mant.substr(0, static_cast<size_t>(point));
        out.f = mant.substr(static_cast<size_t>(point));
    }
    normalize(out);
    return true;
}

Dec from_value(const json::Value& v) {
    Dec d;
    if (v.is_int64()) {
        const int64_t x = v.as_int64();
        d.neg = x < 0;
        const uint64_t m = x < 0 ? uint64_t{0} - static_cast<uint64_t>(x) : static_cast<uint64_t>(x);
        d.i = std::to_string(m);
        normalize(d);
        return d;
    }
    if (!v.integer_text().empty()) {
        parse(v.integer_text(), d);
        return d;
    }
    char buf[json::kNumberRoom + 8];
    char* end = json::write_double(buf, v.as_double());
    parse(std::string_view(buf, static_cast<size_t>(end - buf)), d);
    return d;
}

int compare(const Dec& a, const Dec& b) {
    if (a.neg != b.neg) return a.neg ? -1 : 1;
    const int m = mag_compare(a, b);
    return a.neg ? -m : m;
}

bool is_integer(const Dec& d) { return d.f.empty(); }

bool integer_step(const Dec& m, Dec& step) {
    std::string p = m.i == "0" ? m.f : m.i + m.f;
    const size_t nz = p.find_first_not_of('0');
    if (nz == std::string::npos) return false;
    p = p.substr(nz);
    if (p.size() > 18) return false;
    uint64_t v = std::stoull(p);
    size_t twos = m.f.size(), fives = m.f.size();   // gcd with 10^f takes up to f factors of each
    while (twos > 0 && v % 2 == 0) v /= 2, --twos;
    while (fives > 0 && v % 5 == 0) v /= 5, --fives;
    step = Dec();
    step.i = std::to_string(v);
    return true;
}

bool integers(const std::optional<Bound>& lo, const std::optional<Bound>& hi, const Dec& step, gw::Rules& rules,
              gw::Ex& out, std::string& why) {
    std::optional<Dec> L, H;
    if (lo) L = lo->excl && is_integer(lo->v) ? signed_add_one(lo->v) : ceil_of(lo->v);
    if (hi) H = hi->excl && is_integer(hi->v) ? signed_sub_one(hi->v) : floor_of(hi->v);
    if (L && H && compare(*L, *H) > 0) {
        out = gw::never();
        return true;
    }
    // the step as c * 10^z
    std::string c_digits = step.i;
    size_t z = 0;
    while (c_digits.size() > 1 && c_digits.back() == '0') c_digits.pop_back(), ++z;
    if (c_digits.size() > 3 || std::stoul(c_digits) > kMaxModulus) {
        why = "multipleOf " + step.i + " is too large to write as a digit grammar (at most " +
              std::to_string(kMaxModulus) + " times a power of ten)";
        return false;
    }
    const auto c = static_cast<uint32_t>(std::stoul(c_digits));
    std::vector<Ex> alts;
    if (!(H && H->neg)) {   // zero and up
        const std::string a = L && !L->neg ? L->i : "0";
        std::optional<std::string> b;
        if (H) b = H->i;
        alts.push_back(magnitudes(a, b, c, z, rules));
    }
    if (!(L && !L->neg)) {   // below zero: "-" and the magnitude
        const std::string a = H && H->neg ? H->i : "1";
        std::optional<std::string> b;
        if (L) b = L->i;
        alts.push_back(gw::seq({gw::lit("-"), magnitudes(a, b, c, z, rules)}));
    }
    out = gw::alt(alts);
    return true;
}

gw::Ex decimals(const std::optional<Bound>& lo, const std::optional<Bound>& hi, int max_frac) {
    const Frac fr{max_frac};
    const Dec zero;
    std::vector<Ex> alts;
    // zero and up
    if (!(hi && (hi->v.neg))) {
        const Bound plo = lo && !lo->v.neg ? *lo : Bound{zero, false};
        if (!empty_range(plo, hi)) alts.push_back(magnitude(plo, hi, fr));
    }
    // below zero
    if (!(lo && !lo->v.neg)) {
        Bound mlo{zero, true};
        if (hi && hi->v.neg) {
            mlo.v = hi->v;
            mlo.v.neg = false;
            mlo.excl = hi->excl;
        }
        std::optional<Bound> mhi;
        if (lo) {
            Bound b = *lo;
            b.v.neg = false;
            mhi = b;
        }
        if (!empty_range(mlo, mhi)) alts.push_back(gw::seq({gw::lit("-"), magnitude(mlo, mhi, fr)}));
    }
    return gw::alt(alts);
}

}  // namespace fp4::grammar::num
