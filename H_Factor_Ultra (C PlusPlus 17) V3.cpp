#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using u64 = uint64_t;
using i64 = int64_t;
using u32 = uint32_t;
using u16 = uint16_t;
using u8  = uint8_t;
__extension__ using u128 = unsigned __int128;
__extension__ using i128 = __int128;

// =============================================================================
// 1. دستورالعمل‌های بیتی سخت‌افزاری و جداول چرخ 210 / ماسک‌های درجه دوم
// =============================================================================

inline u32 ctz64(u64 x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<u32>(__builtin_ctzll(x));
#else
    u32 n = 0;
    while ((x & 1ULL) == 0ULL) { x >>= 1; ++n; }
    return n;
#endif
}

inline u32 clz64(u64 x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<u32>(__builtin_clzll(x));
#else
    u32 n = 0;
    while ((x & (1ULL << 63)) == 0ULL) { x <<= 1; ++n; }
    return n;
#endif
}

inline u32 bit_length_u64(u64 x) noexcept {
    return (x == 0ULL) ? 0U : (64U - clz64(x));
}

constexpr std::array<u32, 48> build_wheel210_res() {
    std::array<u32, 48> res{};
    size_t idx = 0;
    for (u32 r = 0; r < 210; ++r) {
        if ((r % 2) && (r % 3) && (r % 5) && (r % 7)) res[idx++] = r;
    }
    return res;
}

constexpr auto WHEEL_210_RES = build_wheel210_res();

constexpr std::array<u8, 48> build_wheel210_gap() {
    std::array<u8, 48> gap{};
    for (size_t i = 0; i < 47; ++i) {
        gap[i] = static_cast<u8>(WHEEL_210_RES[i + 1] - WHEEL_210_RES[i]);
    }
    gap[47] = static_cast<u8>(210U + WHEEL_210_RES[0] - WHEEL_210_RES[47]);
    return gap;
}

constexpr std::array<u32, 210> build_phi4_tab() {
    std::array<u32, 210> tab{};
    u32 cnt = 0;
    for (u32 r = 1; r < 210; ++r) {
        if ((r % 2) && (r % 3) && (r % 5) && (r % 7)) ++cnt;
        tab[r] = cnt;
    }
    return tab;
}

constexpr std::array<u32, 112> build_wheel210_offset() {
    std::array<u32, 112> off{};
    for (size_t r = 0; r < 112; ++r) {
        off[r] = static_cast<u32>((r / 48) * 210) + WHEEL_210_RES[r % 48];
    }
    return off;
}

constexpr u64 make_qr_mask(u32 mod) {
    u64 mask = 0;
    for (u32 r = 0; r < mod; ++r) mask |= (1ULL << ((r * r) % mod));
    return mask;
}

constexpr auto WHEEL_210_GAP    = build_wheel210_gap();
constexpr auto PHI4_TAB         = build_phi4_tab();
constexpr auto WHEEL_210_OFFSET = build_wheel210_offset();

constexpr u64 QR_64 = make_qr_mask(64);
constexpr u64 QR_9  = make_qr_mask(9);
constexpr u64 QR_5  = make_qr_mask(5);
constexpr u64 QR_7  = make_qr_mask(7);
constexpr u64 QR_11 = make_qr_mask(11);
constexpr u64 QR_13 = make_qr_mask(13);
constexpr u64 QR_17 = make_qr_mask(17);
constexpr u64 QR_19 = make_qr_mask(19);

inline u64 phi4(u64 x) noexcept {
    return (x == 0ULL) ? 0ULL : (48ULL * (x / 210ULL) + PHI4_TAB[x % 210ULL]);
}

// =============================================================================
// 2. کلاس سبک و پرسرعت BigInt (مبنای 2^64 با الگوریتم D کنوث و u128)
// =============================================================================

struct BigInt {
    std::vector<u64> limbs; // little-endian

    BigInt() = default;
    BigInt(u64 v) {
        if (v != 0ULL) limbs.push_back(v);
    }
    static BigInt from_u128(u128 v) {
        BigInt r;
        if (v != 0) {
            r.limbs.push_back(static_cast<u64>(v));
            u64 hi = static_cast<u64>(v >> 64);
            if (hi != 0ULL) r.limbs.push_back(hi);
        }
        return r;
    }

    void trim() noexcept {
        while (!limbs.empty() && limbs.back() == 0ULL) limbs.pop_back();
    }

    bool is_zero() const noexcept { return limbs.empty(); }
    bool is_one() const noexcept { return limbs.size() == 1 && limbs[0] == 1ULL; }
    bool is_even() const noexcept { return limbs.empty() || ((limbs[0] & 1ULL) == 0ULL); }
    bool is_odd() const noexcept { return !limbs.empty() && ((limbs[0] & 1ULL) == 1ULL); }

    u64 low_u64() const noexcept { return limbs.empty() ? 0ULL : limbs[0]; }

    u32 bit_length() const noexcept {
        if (limbs.empty()) return 0U;
        return static_cast<u32>((limbs.size() - 1) * 64U) + bit_length_u64(limbs.back());
    }

    bool get_bit(u32 idx) const noexcept {
        size_t w = idx >> 6;
        if (w >= limbs.size()) return false;
        return ((limbs[w] >> (idx & 63U)) & 1ULL) != 0ULL;
    }

    static int cmp(const BigInt& a, const BigInt& b) noexcept {
        if (a.limbs.size() != b.limbs.size()) {
            return (a.limbs.size() < b.limbs.size()) ? -1 : 1;
        }
        for (size_t i = a.limbs.size(); i-- > 0;) {
            if (a.limbs[i] != b.limbs[i]) {
                return (a.limbs[i] < b.limbs[i]) ? -1 : 1;
            }
        }
        return 0;
    }

    bool operator==(const BigInt& o) const noexcept { return limbs == o.limbs; }
    bool operator!=(const BigInt& o) const noexcept { return limbs != o.limbs; }
    bool operator<(const BigInt& o) const noexcept { return cmp(*this, o) < 0; }
    bool operator<=(const BigInt& o) const noexcept { return cmp(*this, o) <= 0; }
    bool operator>(const BigInt& o) const noexcept { return cmp(*this, o) > 0; }
    bool operator>=(const BigInt& o) const noexcept { return cmp(*this, o) >= 0; }

    BigInt operator<<(u32 shift) const {
        if (is_zero() || shift == 0U) return *this;
        const size_t word_shift = shift >> 6;
        const u32 bit_shift     = shift & 63U;
        BigInt res;
        res.limbs.resize(limbs.size() + word_shift + (bit_shift ? 1 : 0), 0ULL);
        if (bit_shift == 0U) {
            for (size_t i = 0; i < limbs.size(); ++i) res.limbs[i + word_shift] = limbs[i];
        } else {
            u64 carry = 0ULL;
            for (size_t i = 0; i < limbs.size(); ++i) {
                res.limbs[i + word_shift] = (limbs[i] << bit_shift) | carry;
                carry = limbs[i] >> (64U - bit_shift);
            }
            res.limbs[limbs.size() + word_shift] = carry;
        }
        res.trim();
        return res;
    }

    BigInt operator>>(u32 shift) const {
        if (is_zero() || shift == 0U) return *this;
        const size_t word_shift = shift >> 6;
        if (word_shift >= limbs.size()) return BigInt(0);
        const u32 bit_shift = shift & 63U;
        const size_t new_sz = limbs.size() - word_shift;
        BigInt res;
        res.limbs.resize(new_sz, 0ULL);
        if (bit_shift == 0U) {
            for (size_t i = 0; i < new_sz; ++i) res.limbs[i] = limbs[i + word_shift];
        } else {
            for (size_t i = 0; i < new_sz; ++i) {
                u64 lo = limbs[i + word_shift] >> bit_shift;
                u64 hi = (i + word_shift + 1 < limbs.size())
                         ? (limbs[i + word_shift + 1] << (64U - bit_shift))
                         : 0ULL;
                res.limbs[i] = lo | hi;
            }
        }
        res.trim();
        return res;
    }

    BigInt operator+(const BigInt& b) const {
        const size_t n = std::max(limbs.size(), b.limbs.size());
        BigInt res;
        res.limbs.resize(n + 1, 0ULL);
        u128 carry = 0;
        for (size_t i = 0; i < n; ++i) {
            u128 s = carry;
            if (i < limbs.size()) s += limbs[i];
            if (i < b.limbs.size()) s += b.limbs[i];
            res.limbs[i] = static_cast<u64>(s);
            carry = s >> 64;
        }
        res.limbs[n] = static_cast<u64>(carry);
        res.trim();
        return res;
    }

    BigInt& operator+=(const BigInt& b) {
        *this = *this + b;
        return *this;
    }

    BigInt operator-(const BigInt& b) const {
        assert(*this >= b);
        BigInt res;
        res.limbs.resize(limbs.size(), 0ULL);
        u64 borrow = 0ULL;
        for (size_t i = 0; i < limbs.size(); ++i) {
            u64 ai = limbs[i];
            u64 bi = (i < b.limbs.size()) ? b.limbs[i] : 0ULL;
            u128 sub = static_cast<u128>(bi) + borrow;
            if (ai < sub) {
                res.limbs[i] = static_cast<u64>((static_cast<u128>(1) << 64) + ai - sub);
                borrow = 1ULL;
            } else {
                res.limbs[i] = static_cast<u64>(ai - sub);
                borrow = 0ULL;
            }
        }
        res.trim();
        return res;
    }

    BigInt& operator-=(const BigInt& b) {
        *this = *this - b;
        return *this;
    }

    BigInt operator*(const BigInt& b) const {
        if (is_zero() || b.is_zero()) return BigInt(0);
        const size_t m = limbs.size();
        const size_t n = b.limbs.size();
        BigInt res;
        res.limbs.assign(m + n, 0ULL);
        for (size_t i = 0; i < m; ++i) {
            u128 carry = 0;
            const u64 ai = limbs[i];
            for (size_t j = 0; j < n; ++j) {
                u128 prod = static_cast<u128>(ai) * b.limbs[j] + res.limbs[i + j] + carry;
                res.limbs[i + j] = static_cast<u64>(prod);
                carry = prod >> 64;
            }
            res.limbs[i + n] = static_cast<u64>(carry);
        }
        res.trim();
        return res;
    }

    BigInt& operator*=(const BigInt& b) {
        *this = *this * b;
        return *this;
    }

    static std::pair<BigInt, u64> div_mod_u64(const BigInt& a, u64 d) {
        if (d == 0ULL) throw std::domain_error("Division by zero");
        if (a.is_zero()) return {BigInt(0), 0ULL};
        BigInt q;
        q.limbs.resize(a.limbs.size(), 0ULL);
        u128 rem = 0;
        for (size_t i = a.limbs.size(); i-- > 0;) {
            rem = (rem << 64) | a.limbs[i];
            q.limbs[i] = static_cast<u64>(rem / d);
            rem %= d;
        }
        q.trim();
        return {q, static_cast<u64>(rem)};
    }

    u64 operator%(u64 d) const {
        return div_mod_u64(*this, d).second;
    }

    static std::pair<BigInt, BigInt> div_mod(const BigInt& a, const BigInt& b) {
        if (b.is_zero()) throw std::domain_error("Division by zero");
        if (a < b) return {BigInt(0), a};
        if (b.limbs.size() == 1) {
            auto [q, r] = div_mod_u64(a, b.limbs[0]);
            return {q, BigInt(r)};
        }

        const size_t m = a.limbs.size();
        const size_t n = b.limbs.size();
        const u32 shift = clz64(b.limbs.back());

        BigInt un = a << shift;
        un.limbs.resize(m + 1, 0ULL);
        BigInt vn = b << shift;

        BigInt q;
        q.limbs.assign(m - n + 1, 0ULL);

        const u64 v1 = vn.limbs[n - 1];
        const u64 v2 = vn.limbs[n - 2];

        for (size_t j = m - n + 1; j-- > 0;) {
            u128 u_top = (static_cast<u128>(un.limbs[j + n]) << 64) | un.limbs[j + n - 1];
            u128 qhat  = u_top / v1;
            u128 rhat  = u_top % v1;

            while (qhat >= (static_cast<u128>(1) << 64) ||
                   qhat * v2 > ((rhat << 64) | un.limbs[j + n - 2])) {
                --qhat;
                rhat += v1;
                if (rhat >= (static_cast<u128>(1) << 64)) break;
            }

            u64 qh = static_cast<u64>(qhat);
            u128 borrow = 0;
            for (size_t i = 0; i < n; ++i) {
                u128 p   = static_cast<u128>(qh) * vn.limbs[i] + borrow;
                u64 p_lo = static_cast<u64>(p);
                borrow   = p >> 64;
                if (un.limbs[j + i] < p_lo) ++borrow;
                un.limbs[j + i] -= p_lo;
            }

            if (un.limbs[j + n] < static_cast<u64>(borrow)) {
                --qh;
                u128 carry = 0;
                for (size_t i = 0; i < n; ++i) {
                    u128 s = static_cast<u128>(un.limbs[j + i]) + vn.limbs[i] + carry;
                    un.limbs[j + i] = static_cast<u64>(s);
                    carry = s >> 64;
                }
                un.limbs[j + n] = static_cast<u64>(static_cast<u128>(un.limbs[j + n]) + carry - borrow);
            } else {
                un.limbs[j + n] -= static_cast<u64>(borrow);
            }

            q.limbs[j] = qh;
        }

        un.limbs.resize(n);
        un.trim();
        q.trim();
        return {q, un >> shift};
    }

    BigInt operator/(const BigInt& b) const { return div_mod(*this, b).first; }
    BigInt operator%(const BigInt& b) const { return div_mod(*this, b).second; }

    static BigInt from_string(std::string_view sv) {
        BigInt res(0);
        size_t i = 0;
        while (i < sv.size()) {
            size_t len = std::min<size_t>(18, sv.size() - i);
            u64 chunk = 0, mult = 1;
            for (size_t k = 0; k < len; ++k) {
                char ch = sv[i + k];
                if (!std::isdigit(static_cast<unsigned char>(ch))) {
                    throw std::invalid_argument("Invalid digit in BigInt string");
                }
                chunk = chunk * 10ULL + static_cast<u64>(ch - '0');
                mult *= 10ULL;
            }
            res = res * BigInt(mult) + BigInt(chunk);
            i += len;
        }
        return res;
    }

    std::string to_string() const {
        if (is_zero()) return "0";
        BigInt tmp = *this;
        constexpr u64 BASE19 = 10000000000000000000ULL;
        std::vector<u64> chunks;
        while (!tmp.is_zero()) {
            auto [q, r] = div_mod_u64(tmp, BASE19);
            chunks.push_back(r);
            tmp = std::move(q);
        }
        std::string out = std::to_string(chunks.back());
        for (size_t i = chunks.size() - 1; i-- > 0;) {
            std::string part = std::to_string(chunks[i]);
            out.append(19 - part.size(), '0');
            out += part;
        }
        return out;
    }
};

inline BigInt abs_diff(const BigInt& a, const BigInt& b) {
    return (a >= b) ? (a - b) : (b - a);
}

BigInt big_gcd(BigInt a, BigInt b) {
    if (a.is_zero()) return b;
    if (b.is_zero()) return a;

    u32 shift_a = 0;
    while (shift_a < a.limbs.size() * 64U && a.limbs[shift_a >> 6] == 0ULL) shift_a += 64U;
    shift_a += ctz64(a.limbs[shift_a >> 6]);

    u32 shift_b = 0;
    while (shift_b < b.limbs.size() * 64U && b.limbs[shift_b >> 6] == 0ULL) shift_b += 64U;
    shift_b += ctz64(b.limbs[shift_b >> 6]);

    const u32 common_shift = std::min(shift_a, shift_b);
    a = a >> shift_a;

    while (!b.is_zero()) {
        u32 sb = 0;
        while (sb < b.limbs.size() * 64U && b.limbs[sb >> 6] == 0ULL) sb += 64U;
        sb += ctz64(b.limbs[sb >> 6]);
        b = b >> sb;
        if (a > b) std::swap(a, b);
        b -= a;
    }
    return a << common_shift;
}

BigInt big_isqrt(const BigInt& n) {
    if (n.bit_length() < 2) return n;
    BigInt x = BigInt(1) << ((n.bit_length() + 1U) >> 1);
    while (true) {
        BigInt y = (x + (n / x)) >> 1;
        if (y >= x) return x;
        x = std::move(y);
    }
}

BigInt big_iroot(const BigInt& n, u32 k) {
    if (n.bit_length() < 2 || k == 1U) return n;
    if (k == 2U) return big_isqrt(n);
    BigInt x = BigInt(1) << ((n.bit_length() + k - 1U) / k);
    BigInt bk(k), bk1(k - 1U);
    while (true) {
        BigInt xk1(1);
        for (u32 i = 0; i < k - 1U; ++i) xk1 *= x;
        BigInt y = (bk1 * x + (n / xk1)) / bk;
        if (y >= x) return x;
        x = std::move(y);
    }
}

inline BigInt big_icbrt(const BigInt& n) {
    return big_iroot(n, 3U);
}

BigInt big_pow_mod(BigInt base, const BigInt& exp, const BigInt& mod) {
    BigInt res(1);
    base = base % mod;
    const u32 bl = exp.bit_length();
    for (u32 i = bl; i-- > 0;) {
        res = (res * res) % mod;
        if (exp.get_bit(i)) res = (res * base) % mod;
    }
    return res;
}

BigInt big_inv_mod(const BigInt& a, const BigInt& m) {
    BigInt t(0), new_t(1);
    bool t_neg = false, new_t_neg = false;
    BigInt r = m, new_r = a % m;

    while (!new_r.is_zero()) {
        auto [q, rem] = BigInt::div_mod(r, new_r);
        BigInt q_nt = q * new_t;
        BigInt next_t;
        bool next_neg = false;
        if (t_neg == new_t_neg) {
            if (t >= q_nt) {
                next_t = t - q_nt;
                next_neg = t_neg;
            } else {
                next_t = q_nt - t;
                next_neg = !t_neg;
            }
        } else {
            next_t = t + q_nt;
            next_neg = t_neg;
        }
        t = std::move(new_t);
        t_neg = new_t_neg;
        new_t = std::move(next_t);
        new_t_neg = next_neg;

        r = std::move(new_r);
        new_r = std::move(rem);
    }
    if (!r.is_one()) return BigInt(0);
    t = t % m;
    if (t_neg && !t.is_zero()) t = m - t;
    return t;
}

// =============================================================================
// 3. فضای ضرب مونتگومری (CIOS)
// =============================================================================

struct MontCtx {
    BigInt mod;
    size_t k = 0;
    u64 n_prime = 0;
    BigInt r2;

    explicit MontCtx(const BigInt& m) : mod(m), k(m.limbs.size()) {
        assert(m.is_odd() && m > BigInt(1));
        u64 inv = 1ULL;
        const u64 n0 = mod.limbs[0];
        for (int i = 0; i < 6; ++i) inv *= 2ULL - n0 * inv;
        n_prime = ~inv + 1ULL;

        BigInt r1 = (BigInt(1) << static_cast<u32>(64U * k)) % mod;
        r2 = (r1 * r1) % mod;
    }

    BigInt mul(const BigInt& a, const BigInt& b) const {
        std::vector<u64> t(k + 2, 0ULL);
        for (size_t i = 0; i < k; ++i) {
            u128 carry = 0;
            const u64 ai = (i < a.limbs.size()) ? a.limbs[i] : 0ULL;
            for (size_t j = 0; j < k; ++j) {
                const u64 bj = (j < b.limbs.size()) ? b.limbs[j] : 0ULL;
                u128 prod = static_cast<u128>(ai) * bj + t[j] + carry;
                t[j] = static_cast<u64>(prod);
                carry = prod >> 64;
            }
            u128 sum = static_cast<u128>(t[k]) + carry;
            t[k]     = static_cast<u64>(sum);
            t[k + 1] = static_cast<u64>(sum >> 64);

            const u64 m_val = t[0] * n_prime;
            u128 p0 = static_cast<u128>(m_val) * mod.limbs[0] + t[0];
            carry = p0 >> 64;
            for (size_t j = 1; j < k; ++j) {
                u128 prod = static_cast<u128>(m_val) * mod.limbs[j] + t[j] + carry;
                t[j - 1] = static_cast<u64>(prod);
                carry = prod >> 64;
            }
            sum = static_cast<u128>(t[k]) + carry;
            t[k - 1] = static_cast<u64>(sum);
            t[k]     = t[k + 1] + static_cast<u64>(sum >> 64);
        }

        BigInt res;
        res.limbs.assign(t.begin(), t.begin() + k + 1);
        res.trim();
        if (res >= mod) res -= mod;
        return res;
    }

    BigInt sqr(const BigInt& a) const { return mul(a, a); }

    BigInt to_mont(const BigInt& x) const {
        BigInt xm = (x >= mod) ? (x % mod) : x;
        return mul(xm, r2);
    }

    BigInt from_mont(const BigInt& x) const {
        return mul(x, BigInt(1));
    }

    BigInt add(const BigInt& a, const BigInt& b) const {
        BigInt s = a + b;
        return (s >= mod) ? (s - mod) : s;
    }

    BigInt sub(const BigInt& a, const BigInt& b) const {
        return (a >= b) ? (a - b) : (a + mod - b);
    }

    BigInt pow(const BigInt& base_m, u64 exp) const {
        BigInt res = to_mont(BigInt(1));
        if (exp == 0ULL) return res;
        BigInt b = base_m;
        for (u32 i = bit_length_u64(exp); i-- > 0;) {
            res = sqr(res);
            if ((exp >> i) & 1ULL) res = mul(res, b);
        }
        return res;
    }
};

// =============================================================================
// 4. توابع نظریه اعداد و موتور تجزیه سریع 64 بیتی برای باقی‌مانده‌های DLP
// =============================================================================

constexpr i128 FP_SCALE = 1000000000LL;

i128 ln_fixed_big(const BigInt& x) {
    if (x <= BigInt(1)) return 0;
    u32 k = x.bit_length() - 1U;
    u64 top64 = (k >= 63U) ? (x >> (k - 63U)).low_u64() : (x.low_u64() << (63U - k));
    u128 r_s = (static_cast<u128>(top64) * static_cast<u128>(FP_SCALE)) >> 63U;
    if (r_s > 1414213562ULL) {
        r_s >>= 1;
        ++k;
    }
    const i128 rs = static_cast<i128>(r_s);
    const i128 t  = ((rs - FP_SCALE) * FP_SCALE) / (rs + FP_SCALE);
    const i128 t2 = (t * t) / FP_SCALE;
    i128 term = t;
    i128 sum  = term;
    for (int denom : {3, 5, 7, 9, 11}) {
        term = (term * t2) / FP_SCALE;
        sum += term / denom;
    }
    return static_cast<i128>(693147181LL) * k + 2 * sum;
}

int jacobi_i64_big(i64 a_signed, const BigInt& n_in) {
    BigInt n = n_in;
    u64 rem = n % 4ULL;
    BigInt a;
    int result = 1;
    if (a_signed < 0) {
        a = BigInt(static_cast<u64>(-a_signed)) % n;
        if (rem == 3ULL) result = -result;
    } else {
        a = BigInt(static_cast<u64>(a_signed)) % n;
    }

    while (!a.is_zero()) {
        u32 z = 0;
        while (z < a.limbs.size() * 64U && a.limbs[z >> 6] == 0ULL) z += 64U;
        z += ctz64(a.limbs[z >> 6]);
        if (z > 0U) {
            a = a >> z;
            if (z & 1U) {
                u64 r8 = n % 8ULL;
                if (r8 == 3ULL || r8 == 5ULL) result = -result;
            }
        }
        std::swap(a, n);
        if ((a % 4ULL) == 3ULL && (n % 4ULL) == 3ULL) result = -result;
        a = a % n;
    }
    return n.is_one() ? result : 0;
}

int jacobi_u64(u64 a, u64 n) noexcept {
    a %= n;
    int result = 1;
    while (a != 0ULL) {
        u32 z = ctz64(a);
        if (z > 0U) {
            a >>= z;
            if (z & 1U) {
                u64 r8 = n & 7ULL;
                if (r8 == 3ULL || r8 == 5ULL) result = -result;
            }
        }
        std::swap(a, n);
        if ((a & 3ULL) == 3ULL && (n & 3ULL) == 3ULL) result = -result;
        a %= n;
    }
    return (n == 1ULL) ? result : 0;
}

inline u64 mul_mod_u64(u64 a, u64 b, u64 m) noexcept {
    return static_cast<u64>((static_cast<u128>(a) * b) % m);
}

u64 pow_mod_u64(u64 base, u64 exp, u64 mod) noexcept {
    u64 res = 1ULL % mod;
    base %= mod;
    while (exp > 0ULL) {
        if (exp & 1ULL) res = mul_mod_u64(res, base, mod);
        base = mul_mod_u64(base, base, mod);
        exp >>= 1;
    }
    return res;
}

u64 gcd_u64(u64 a, u64 b) noexcept {
    if (a == 0ULL) return b;
    if (b == 0ULL) return a;
    u32 shift = ctz64(a | b);
    a >>= ctz64(a);
    do {
        b >>= ctz64(b);
        if (a > b) std::swap(a, b);
        b -= a;
    } while (b != 0ULL);
    return a << shift;
}

bool miller_rabin_u64(u64 n, u64 a, u64 d, u32 s) noexcept {
    u64 x = pow_mod_u64(a, d, n);
    if (x == 1ULL || x == n - 1ULL) return true;
    for (u32 r = 1U; r < s; ++r) {
        x = mul_mod_u64(x, x, n);
        if (x == n - 1ULL) return true;
    }
    return false;
}

bool is_prime_u64(u64 n) noexcept {
    if (n < 2ULL) return false;
    for (u64 p : {2ULL, 3ULL, 5ULL, 7ULL, 11ULL, 13ULL, 17ULL, 19ULL, 23ULL, 29ULL, 31ULL, 37ULL}) {
        if (n == p) return true;
        if (n % p == 0ULL) return false;
    }
    if ((n & 1ULL) == 0ULL) return false;
    u64 d = n - 1ULL;
    u32 s = ctz64(d);
    d >>= s;
    for (u64 a : {2ULL, 325ULL, 9375ULL, 28178ULL, 450775ULL, 9780504ULL, 1795265022ULL}) {
        if (a % n != 0ULL && !miller_rabin_u64(n, a % n, d, s)) return false;
    }
    return true;
}

u64 brent_rho_u64(u64 n) noexcept {
    if ((n & 1ULL) == 0ULL) return 2ULL;
    for (u64 c = 1ULL; c <= 16ULL; ++c) {
        u64 y = (c * 17ULL + 3ULL) % n;
        u64 g = 1ULL, r = 1ULL, q = 1ULL;
        u64 x = y, ys = y;
        while (g == 1ULL) {
            x = y;
            for (u64 i = 0ULL; i < r; ++i) {
                y = static_cast<u64>((static_cast<u128>(y) * y + c) % n);
            }
            u64 k = 0ULL;
            while (k < r && g == 1ULL) {
                ys = y;
                const u64 lim = std::min<u64>(64ULL, r - k);
                for (u64 i = 0ULL; i < lim; ++i) {
                    y = static_cast<u64>((static_cast<u128>(y) * y + c) % n);
                    u64 diff = (x >= y) ? (x - y) : (y - x);
                    q = mul_mod_u64(q, diff, n);
                }
                g = gcd_u64(q, n);
                k += lim;
            }
            r <<= 1;
        }
        if (g == n) {
            do {
                ys = static_cast<u64>((static_cast<u128>(ys) * ys + c) % n);
                u64 diff = (x >= ys) ? (x - ys) : (ys - x);
                g = gcd_u64(diff, n);
            } while (g == 1ULL);
        }
        if (g > 1ULL && g < n) return g;
    }
    return 1ULL;
}

u64 inv_mod_u64(u64 a, u64 m) noexcept {
    i64 t = 0, new_t = 1;
    u64 r = m, new_r = a % m;
    while (new_r != 0ULL) {
        u64 q = r / new_r;
        i64 tmp_t = t - static_cast<i64>(q) * new_t;
        t = new_t;
        new_t = tmp_t;
        u64 tmp_r = r - q * new_r;
        r = new_r;
        new_r = tmp_r;
    }
    if (t < 0) t += static_cast<i64>(m);
    return static_cast<u64>(t);
}

u64 isqrt_u64(u64 x) noexcept {
    if (x < 2ULL) return x;
    u64 r = 1ULL << ((bit_length_u64(x) + 1U) >> 1);
    while (true) {
        u64 nr = (r + x / r) >> 1;
        if (nr >= r) return r;
        r = nr;
    }
}

std::vector<u32> wheel210_sieve_segment_u32(u64 low, u64 high, const std::vector<u32>& base_primes) {
    std::vector<u32> primes;
    if (high < 2ULL || low > high) return primes;
    for (u32 sp : {2U, 3U, 5U, 7U}) {
        if (low <= sp && sp <= high) primes.push_back(sp);
    }
    const u64 start_val = (low < 11ULL) ? 11ULL : low;
    if (start_val > high) return primes;

    const u64 k_start    = phi4(start_val - 1ULL);
    const u64 k_end_excl = phi4(high);
    if (k_start >= k_end_excl) return primes;

    const size_t size      = static_cast<size_t>(k_end_excl - k_start);
    const size_t num_words = (size + 63U) >> 6;
    std::vector<u64> bits(num_words, ~0ULL);
    const size_t rem = size & 63U;
    if (rem != 0) bits[num_words - 1] = (1ULL << rem) - 1ULL;

    const u64 limit_p = isqrt_u64(high);
    for (u32 p32 : base_primes) {
        if (p32 < 11U) continue;
        const u64 p = p32;
        if (p > limit_p) break;
        u64 q_min = (start_val + p - 1ULL) / p;
        if (q_min < p) q_min = p;
        const u64 q_max = high / p;
        if (q_min > q_max) continue;

        const u64 j_lo  = phi4(q_min - 1ULL);
        const u64 j_end = phi4(q_max);
        if (j_lo >= j_end) continue;

        if (j_end - j_lo < 48ULL) {
            for (u64 j = j_lo; j < j_end; ++j) {
                const u64 q      = 210ULL * (j / 48ULL) + WHEEL_210_RES[j % 48ULL];
                const size_t idx = static_cast<size_t>(phi4(p * q) - 1ULL - k_start);
                bits[idx >> 6] &= ~(1ULL << (idx & 63U));
            }
        } else {
            const size_t step = static_cast<size_t>(48ULL * p);
            for (u64 j = j_lo; j < j_lo + 48ULL; ++j) {
                const u64 q      = 210ULL * (j / 48ULL) + WHEEL_210_RES[j % 48ULL];
                const size_t off = static_cast<size_t>(phi4(p * q) - 1ULL - k_start);
                for (size_t idx = off; idx < size; idx += step) {
                    bits[idx >> 6] &= ~(1ULL << (idx & 63U));
                }
            }
        }
    }

    u64 q_word    = k_start / 48ULL;
    size_t r_word = static_cast<size_t>(k_start % 48ULL);
    u64 base_word = q_word * 210ULL;

    for (u64 word : bits) {
        while (word != 0ULL) {
            const u32 bpos = ctz64(word);
            primes.push_back(static_cast<u32>(base_word + WHEEL_210_OFFSET[r_word + bpos]));
            word &= (word - 1ULL);
        }
        r_word += 16U;
        base_word += 210ULL;
        if (r_word >= 48U) {
            r_word -= 48U;
            base_word += 210ULL;
        }
    }
    return primes;
}

std::vector<u32> wheel210_sieve_up_to_u32(u32 limit) {
    if (limit < 2U) return {};
    if (limit <= 10U) {
        std::vector<u32> res;
        for (u32 p : {2U, 3U, 5U, 7U}) if (p <= limit) res.push_back(p);
        return res;
    }
    auto small = wheel210_sieve_up_to_u32(static_cast<u32>(isqrt_u64(limit)));
    return wheel210_sieve_segment_u32(2ULL, limit, small);
}

const std::vector<u32>& get_primes_up_to(u32 limit) {
    static std::mutex cache_mtx;
    static std::vector<u32> cache = wheel210_sieve_up_to_u32(100000U);
    std::lock_guard<std::mutex> lock(cache_mtx);
    if (cache.back() < limit) {
        u32 next_lim = std::max(limit, cache.back() * 2U);
        cache = wheel210_sieve_up_to_u32(next_lim);
    }
    return cache;
}

u64 tonelli_shanks_u64(u64 a, u64 p) noexcept {
    a %= p;
    if (a == 0ULL || p == 2ULL) return a;
    if ((p & 3ULL) == 3ULL) return pow_mod_u64(a, (p + 1ULL) >> 2, p);

    u64 q = p - 1ULL;
    u32 s = ctz64(q);
    q >>= s;

    u64 z = 2ULL;
    while (pow_mod_u64(z, (p - 1ULL) >> 1, p) != p - 1ULL) ++z;

    u32 m = s;
    u64 c = pow_mod_u64(z, q, p);
    u64 t = pow_mod_u64(a, q, p);
    u64 r = pow_mod_u64(a, (q + 1ULL) >> 1, p);

    while (t != 1ULL) {
        u32 i = 1U;
        u64 tt = mul_mod_u64(t, t, p);
        while (tt != 1ULL) {
            tt = mul_mod_u64(tt, tt, p);
            ++i;
        }
        u64 b = pow_mod_u64(c, 1ULL << (m - i - 1U), p);
        m = i;
        c = mul_mod_u64(b, b, p);
        t = mul_mod_u64(t, c, p);
        r = mul_mod_u64(r, b, p);
    }
    return r;
}

// =============================================================================
// 5. لایه ۰: تشخیص توان کامل و آزمون اول‌سنجی قطعی/Baillie-PSW
// =============================================================================

std::pair<BigInt, u32> exact_perfect_power(const BigInt& n) {
    if (n < BigInt(4)) return {BigInt(0), 0U};
    const u32 max_exp = n.bit_length();
    const auto& primes = get_primes_up_to(max_exp);
    for (u32 p : primes) {
        if (p > max_exp) break;
        BigInt r = big_iroot(n, p);
        BigInt pw(1);
        for (u32 i = 0; i < p; ++i) pw *= r;
        if (pw == n) return {r, p};
    }
    return {BigInt(0), 0U};
}

bool strong_lucas_prp_big(const BigInt& n, const MontCtx& ctx) {
    BigInt sr = big_isqrt(n);
    if (sr * sr == n) return false;

    i64 d_abs = 5;
    i64 sign  = 1;
    i64 D     = 5;
    while (true) {
        D = sign * d_abs;
        int j = jacobi_i64_big(D, n);
        if (j == -1) break;
        if (j == 0 && BigInt(static_cast<u64>(d_abs)) < n) return false;
        d_abs += 2;
        sign = -sign;
    }

    i64 Q_signed = (1 - D) / 4;
    BigInt Q_abs(static_cast<u64>(Q_signed < 0 ? -Q_signed : Q_signed));
    BigInt gq = big_gcd(Q_abs, n);
    if (gq > BigInt(1) && gq < n) return false;

    BigInt Q_mod = (Q_signed >= 0) ? (Q_abs % n) : (n - (Q_abs % n));
    BigInt D_mod = (D >= 0) ? (BigInt(static_cast<u64>(D)) % n)
                            : (n - (BigInt(static_cast<u64>(-D)) % n));

    BigInt d = n + BigInt(1);
    u32 s = 0;
    while (!d.get_bit(s)) ++s;
    d = d >> s;

    const BigInt one_m  = ctx.to_mont(BigInt(1));
    const BigInt Q_m    = ctx.to_mont(Q_mod);
    const BigInt D_m    = ctx.to_mont(D_mod);

    BigInt u_m  = one_m;
    BigInt v_m  = one_m;
    BigInt qk_m = Q_m;

    const u32 bl = d.bit_length();
    for (u32 i = bl - 1U; i-- > 0;) {
        u_m  = ctx.mul(u_m, v_m);
        v_m  = ctx.sub(ctx.sqr(v_m), ctx.add(qk_m, qk_m));
        qk_m = ctx.sqr(qk_m);

        if (d.get_bit(i)) {
            BigInt u_std  = ctx.from_mont(u_m);
            BigInt v_std  = ctx.from_mont(v_m);
            BigInt du_std = ctx.from_mont(ctx.mul(D_m, u_m));

            BigInt tu = u_std + v_std;
            if (tu.is_odd()) tu += n;
            tu = tu >> 1;
            if (tu >= n) tu -= n;

            BigInt tv = du_std + v_std;
            if (tv.is_odd()) tv += n;
            tv = tv >> 1;
            if (tv >= n) tv -= n;

            u_m  = ctx.to_mont(tu);
            v_m  = ctx.to_mont(tv);
            qk_m = ctx.mul(qk_m, Q_m);
        }
    }

    if (u_m.is_zero() || v_m.is_zero()) return true;
    for (u32 r = 1U; r < s; ++r) {
        v_m  = ctx.sub(ctx.sqr(v_m), ctx.add(qk_m, qk_m));
        qk_m = ctx.sqr(qk_m);
        if (v_m.is_zero()) return true;
    }
    return false;
}

bool is_prime_bpsw(const BigInt& n) {
    if (n < BigInt(2)) return false;
    if (n.limbs.size() == 1) return is_prime_u64(n.limbs[0]);
    for (u64 p : {2ULL, 3ULL, 5ULL, 7ULL, 11ULL, 13ULL, 17ULL, 19ULL, 23ULL, 29ULL, 31ULL, 37ULL}) {
        if ((n % p) == 0ULL) return false;
    }
    if (n.is_even()) return false;

    MontCtx ctx(n);
    BigInt d = n - BigInt(1);
    u32 s = 0;
    while (!d.get_bit(s)) ++s;
    d = d >> s;

    const BigInt one_m = ctx.to_mont(BigInt(1));
    const BigInt neg_m = n - one_m;
    BigInt x_m = ctx.to_mont(BigInt(2));
    BigInt acc = one_m;
    for (u32 i = d.bit_length(); i-- > 0;) {
        acc = ctx.sqr(acc);
        if (d.get_bit(i)) acc = ctx.mul(acc, x_m);
    }
    bool pass_mr = (acc == one_m || acc == neg_m);
    for (u32 r = 1U; !pass_mr && r < s; ++r) {
        acc = ctx.sqr(acc);
        if (acc == neg_m) pass_mr = true;
    }
    if (!pass_mr) return false;
    return strong_lucas_prp_big(n, ctx);
}

// =============================================================================
// 6. لایه ۱: پیش‌غربال چرخ 210 + لمان-فرما T(518) + رو پولارد برنت-مونتگومری
// =============================================================================

BigInt layer1a_wheel210_trial_division(BigInt n, u32 b_trial, std::map<BigInt, u32>& out_factors) {
    if (n < BigInt(2)) return n;
    for (u32 p : {2U, 3U, 5U, 7U}) {
        if (p > b_trial) break;
        if ((n % p) == 0ULL) {
            u32 e = 0;
            while ((n % p) == 0ULL) {
                n = BigInt::div_mod_u64(n, p).first;
                ++e;
            }
            out_factors[BigInt(p)] += e;
        }
    }
    if (n.is_one() || b_trial < 11U) return n;

    const auto& primes = get_primes_up_to(b_trial);
    for (u32 p : primes) {
        if (p < 11U) continue;
        if (p > b_trial) break;
        if (BigInt::from_u128(static_cast<u128>(p) * p) > n) break;
        if ((n % p) == 0ULL) {
            u32 e = 0;
            while ((n % p) == 0ULL) {
                n = BigInt::div_mod_u64(n, p).first;
                ++e;
            }
            out_factors[BigInt(p)] += e;
        }
    }
    return n;
}

inline bool is_square_qr_filtered(const BigInt& d, BigInt& b_out) {
    if (((QR_64 >> (d.low_u64() & 63ULL)) & 1ULL) == 0ULL) return false;
    if (((QR_9  >> (d % 9ULL))  & 1ULL) == 0ULL) return false;
    if (((QR_5  >> (d % 5ULL))  & 1ULL) == 0ULL) return false;
    if (((QR_7  >> (d % 7ULL))  & 1ULL) == 0ULL) return false;
    if (((QR_11 >> (d % 11ULL)) & 1ULL) == 0ULL) return false;
    if (((QR_13 >> (d % 13ULL)) & 1ULL) == 0ULL) return false;
    if (((QR_17 >> (d % 17ULL)) & 1ULL) == 0ULL) return false;
    if (((QR_19 >> (d % 19ULL)) & 1ULL) == 0ULL) return false;
    b_out = big_isqrt(d);
    return (b_out * b_out == d);
}

BigInt layer1b_lehman_fermat(const BigInt& n, u64 k_max, u64 fermat_steps, bool full) {
    if (n.is_even()) return BigInt(2);
    BigInt s = big_isqrt(n);
    if (s * s == n) return s;

    const BigInt l3 = big_icbrt(n);
    const u64 k_lim = full ? l3.low_u64()
                           : std::min<u64>(k_max, std::max<u64>(1ULL, l3.limbs.size() == 1 ? l3.low_u64() : k_max));

    const u64 n_mod4   = n.low_u64() & 3ULL;
    const BigInt root6 = big_isqrt(l3 + BigInt(1)) + BigInt(1);

    for (u64 k = 1ULL; k <= k_lim; ++k) {
        const BigInt four_kn = BigInt::from_u128(static_cast<u128>(4ULL) * k) * n;
        BigInt a = big_isqrt(four_kn - BigInt(1)) + BigInt(1);

        u64 delta = 0;
        if (full) {
            delta = (root6 / BigInt(4ULL * isqrt_u64(k))).low_u64() + 2ULL;
        } else if (k == 1ULL) {
            delta = fermat_steps;
        } else {
            BigInt d_big = root6 / BigInt(4ULL * isqrt_u64(k));
            delta = (d_big.limbs.size() <= 1) ? std::min<u64>(16ULL, d_big.low_u64() + 2ULL) : 16ULL;
        }
        const BigInt a_max = a + BigInt(delta);

        u64 step = 2ULL;
        if ((k & 1ULL) == 0ULL) {
            if (a.is_even()) a += BigInt(1);
            step = 2ULL;
        } else {
            u64 target = (k + n_mod4) & 3ULL;
            u64 add = (target - (a.low_u64() & 3ULL)) & 3ULL;
            if (add > 0ULL) a += BigInt(add);
            step = 4ULL;
        }

        const BigInt step_big(step);
        BigInt b_cand;
        while (a <= a_max) {
            BigInt d = (a * a) - four_kn;
            if (is_square_qr_filtered(d, b_cand)) {
                BigInt g = big_gcd(a + b_cand, n);
                if (g > BigInt(1) && g < n) return g;
            }
            a += step_big;
        }
    }
    return BigInt(1);
}

BigInt layer1c_brent_rho(const BigInt& n, u64 max_steps, u32 max_seeds = 6) {
    if (n.is_even()) return BigInt(2);
    MontCtx ctx(n);
    constexpr u64 BATCH = 128ULL;

    for (u32 seed = 1U; seed <= max_seeds; ++seed) {
        const BigInt c_m = ctx.to_mont(BigInt(seed));
        BigInt y  = ctx.to_mont(BigInt(static_cast<u64>(seed) * 17ULL + 3ULL));
        BigInt g(1);
        u64 r     = 1ULL;
        BigInt q  = ctx.to_mont(BigInt(1));
        u64 steps = 0ULL;
        BigInt x  = y;
        BigInt ys = y;

        while (g.is_one() && steps < max_steps) {
            x = y;
            for (u64 i = 0; i < r; ++i) y = ctx.add(ctx.sqr(y), c_m);
            u64 k = 0ULL;
            while (k < r && g.is_one() && steps < max_steps) {
                ys = y;
                const u64 lim = std::min(BATCH, r - k);
                for (u64 i = 0; i < lim; ++i) {
                    y = ctx.add(ctx.sqr(y), c_m);
                    q = ctx.mul(q, abs_diff(x, y));
                }
                g = big_gcd(q, n);
                k += lim;
                steps += lim;
            }
            r <<= 1;
        }

        if (g == n) {
            while (true) {
                ys = ctx.add(ctx.sqr(ys), c_m);
                g = big_gcd(abs_diff(x, ys), n);
                if (g > BigInt(1)) break;
            }
        }
        if (g > BigInt(1) && g < n) return g;
    }
    return BigInt(1);
}

// =============================================================================
// 7. لایه ۲-الف: دوگانه اویلر-کاسینی p ± 1 دومرحله‌ای روی چرخ 210 (T(519))
// =============================================================================

BigInt lucas_v_mont(u64 m, const BigInt& v_m, const MontCtx& ctx) {
    const BigInt two_m = ctx.to_mont(BigInt(2));
    if (m == 0ULL) return two_m;
    if (m == 1ULL) return v_m;
    BigInt r0 = v_m;
    BigInt r1 = ctx.sub(ctx.sqr(r0), two_m);
    for (u32 i = bit_length_u64(m) - 1U; i-- > 0;) {
        if (((m >> i) & 1ULL) == 0ULL) {
            r1 = ctx.sub(ctx.mul(r0, r1), v_m);
            r0 = ctx.sub(ctx.sqr(r0), two_m);
        } else {
            r0 = ctx.sub(ctx.mul(r0, r1), v_m);
            r1 = ctx.sub(ctx.sqr(r1), two_m);
        }
    }
    return r0;
}

BigInt layer2a_dual_pm1_wheel210(const BigInt& n, u32 b1, u32 b2) {
    MontCtx ctx(n);
    const auto& primes_b1 = get_primes_up_to(b1);

    i64 P = 3;
    while (true) {
        i64 disc = P * P - 4;
        int j = jacobi_i64_big(disc, n);
        if (j == -1) break;
        if (j == 0) {
            BigInt g = big_gcd(BigInt(static_cast<u64>(disc)), n);
            if (g > BigInt(1) && g < n) return g;
        }
        ++P;
    }

    const BigInt one_m = ctx.to_mont(BigInt(1));
    const BigInt two_m = ctx.to_mont(BigInt(2));
    BigInt x_m = two_m;
    BigInt v_m = ctx.to_mont(BigInt(static_cast<u64>(P)));

    BigInt x_saved = x_m;
    size_t batch_start = 0;

    size_t count_b1 = 0;
    while (count_b1 < primes_b1.size() && primes_b1[count_b1] <= b1) ++count_b1;

    for (size_t idx = 0; idx < count_b1; ++idx) {
        const u64 q  = primes_b1[idx];
        u64 qe = q;
        while (qe * q <= b1) qe *= q;

        x_m = ctx.pow(x_m, qe);
        v_m = lucas_v_mont(qe, v_m, ctx);

        if ((idx & 255U) == 255U || idx + 1 == count_b1) {
            BigInt g1 = big_gcd(ctx.sub(x_m, one_m), n);
            if (g1 > BigInt(1) && g1 < n) return g1;
            if (g1 == n) {
                BigInt xt = x_saved;
                for (size_t j = batch_start; j <= idx; ++j) {
                    u64 q2 = primes_b1[j];
                    for (u64 qe2 = q2; qe2 <= b1; qe2 *= q2) {
                        BigInt xt_next = ctx.pow(xt, q2);
                        BigInt gt = big_gcd(ctx.sub(xt_next, one_m), n);
                        if (gt > BigInt(1) && gt < n) return gt;
                        if (gt == n) {
                            if (q2 == 2ULL) {
                                BigInt gt2 = big_gcd(ctx.add(xt, one_m), n);
                                if (gt2 > BigInt(1) && gt2 < n) return gt2;
                            }
                            break;
                        }
                        xt = xt_next;
                    }
                }
            }
            BigInt g2 = big_gcd(ctx.sub(v_m, two_m), n);
            if (g2 > BigInt(1) && g2 < n) return g2;
            x_saved = x_m;
            batch_start = idx + 1;
        }
    }

    if (b2 <= b1) return BigInt(1);

    std::array<BigInt, 210> x_res;
    std::array<BigInt, 210> v_res;
    std::array<BigInt, 11> x_gaps;
    for (u64 d : {2ULL, 4ULL, 6ULL, 8ULL, 10ULL}) x_gaps[d] = ctx.pow(x_m, d);

    BigInt x_cur = x_m;
    for (size_t i = 0; i < 48; ++i) {
        u32 r = WHEEL_210_RES[i];
        x_res[r] = x_cur;
        v_res[r] = lucas_v_mont(r, v_m, ctx);
        if (i < 47) x_cur = ctx.mul(x_cur, x_gaps[WHEEL_210_GAP[i]]);
    }

    const BigInt x_210 = ctx.mul(x_cur, x_gaps[WHEEL_210_GAP[47]]);
    const BigInt v_210 = lucas_v_mont(210ULL, v_m, ctx);

    u64 q_cur = std::max<u64>(1ULL, (b1 + 1ULL) / 210ULL);
    BigInt x_giant_next = ctx.pow(x_210, q_cur + 1ULL);
    BigInt v_giant_prev = lucas_v_mont(q_cur - 1ULL, v_210, ctx);
    BigInt v_giant_curr = lucas_v_mont(q_cur, v_210, ctx);

    const auto& base_primes = get_primes_up_to(static_cast<u32>(isqrt_u64(b2)));
    constexpr u64 SEG_SIZE  = 131072ULL;
    u64 low = std::max<u64>(b1 + 1ULL, 210ULL * q_cur);

    while (low <= b2) {
        const u64 high = std::min<u64>(b2, low + SEG_SIZE - 1ULL);
        BigInt acc_m = one_m;
        BigInt acc_p = one_m;
        for (u32 p : wheel210_sieve_segment_u32(low, high, base_primes)) {
            const u64 q_val = p / 210ULL;
            const u32 r_val = p % 210U;
            while (q_cur < q_val) {
                x_giant_next = ctx.mul(x_giant_next, x_210);
                BigInt nxt   = ctx.sub(ctx.mul(v_giant_curr, v_210), v_giant_prev);
                v_giant_prev = std::move(v_giant_curr);
                v_giant_curr = std::move(nxt);
                ++q_cur;
            }
            acc_m = ctx.mul(acc_m, ctx.sub(x_giant_next, x_res[210U - r_val]));
            acc_p = ctx.mul(acc_p, ctx.sub(v_giant_curr, v_res[r_val]));
        }
        BigInt g1 = big_gcd(acc_m, n);
        if (g1 > BigInt(1) && g1 < n) return g1;
        BigInt g2 = big_gcd(acc_p, n);
        if (g2 > BigInt(1) && g2 < n) return g2;
        low = high + 1ULL;
    }
    return BigInt(1);
}

// =============================================================================
// 8. لایه ۲-ب: منحنی بیضوی لنسترا روی خم ادواردز پیچ‌خورده (موازی OpenMP)
// =============================================================================

struct EdPoint {
    BigInt X, Y, Z, T;
};

EdPoint edwards_dbl(const EdPoint& P, const MontCtx& ctx, bool need_T) {
    BigInt A  = ctx.sqr(P.X);
    BigInt B  = ctx.sqr(P.Y);
    BigInt C  = ctx.sqr(P.Z);
    C = ctx.add(C, C);
    BigInt D  = ctx.mod - A;
    if (D == ctx.mod) D = BigInt(0);
    BigInt XY = ctx.add(P.X, P.Y);
    BigInt E  = ctx.sub(ctx.sub(ctx.sqr(XY), A), B);
    BigInt G  = ctx.add(D, B);
    BigInt F  = ctx.sub(G, C);
    BigInt H  = ctx.sub(D, B);
    return {
        ctx.mul(E, F),
        ctx.mul(G, H),
        ctx.mul(F, G),
        need_T ? ctx.mul(E, H) : BigInt(0)
    };
}

EdPoint edwards_add(const EdPoint& P1, const EdPoint& P2, const BigInt& k2d_m, const MontCtx& ctx, bool need_T) {
    BigInt A = ctx.mul(ctx.sub(P1.Y, P1.X), ctx.sub(P2.Y, P2.X));
    BigInt B = ctx.mul(ctx.add(P1.Y, P1.X), ctx.add(P2.Y, P2.X));
    BigInt C = ctx.mul(ctx.mul(P1.T, k2d_m), P2.T);
    BigInt D = ctx.mul(P1.Z, P2.Z);
    D = ctx.add(D, D);
    BigInt E = ctx.sub(B, A);
    BigInt F = ctx.sub(D, C);
    BigInt G = ctx.add(D, C);
    BigInt H = ctx.add(B, A);
    return {
        ctx.mul(E, F),
        ctx.mul(G, H),
        ctx.mul(F, G),
        need_T ? ctx.mul(E, H) : BigInt(0)
    };
}

EdPoint edwards_mul(u64 k, const EdPoint& P, const BigInt& k2d_m, const MontCtx& ctx) {
    if (k == 1ULL) return P;
    EdPoint R = P;
    const u32 bl = bit_length_u64(k);
    for (u32 i = bl - 1U; i-- > 0;) {
        const bool bit = ((k >> i) & 1ULL) != 0ULL;
        const bool next_need_T = bit || (i == 0U);
        R = edwards_dbl(R, ctx, next_need_T);
        if (bit) {
            R = edwards_add(R, P, k2d_m, ctx, i == 0U);
        }
    }
    return R;
}

BigInt layer2b_twisted_edwards_ecm(const BigInt& n, u32 b1, u32 b2, u32 num_curves, u32 seed_offset) {
    MontCtx ctx(n);
    const auto& primes_b1 = get_primes_up_to(b1);

    std::vector<u64> stage1_powers;
    for (u32 q32 : primes_b1) {
        if (q32 > b1) break;
        u64 q = q32, qe = q32;
        while (qe * q <= b1) qe *= q;
        stage1_powers.push_back(qe);
    }

    const auto& base_primes_b2 = (b2 > b1) ? get_primes_up_to(static_cast<u32>(isqrt_u64(b2)))
                                           : primes_b1;
    const BigInt one_m = ctx.to_mont(BigInt(1));

    std::atomic<bool> found{false};
    std::mutex res_mtx;
    BigInt found_factor(1);

    auto report_factor = [&](BigInt g) {
        if (g > BigInt(1) && g < n) {
            std::lock_guard<std::mutex> lock(res_mtx);
            if (!found.load(std::memory_order_relaxed)) {
                found_factor = std::move(g);
                found.store(true, std::memory_order_relaxed);
            }
        }
    };

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (u32 c_idx = 0; c_idx < num_curves; ++c_idx) {
        if (found.load(std::memory_order_relaxed)) continue;

        const u64 s = static_cast<u64>(seed_offset + c_idx) + 2ULL;
        BigInt x1 = BigInt::from_u128(static_cast<u128>(s) * 2654435761ULL + 7ULL) % n;
        BigInt y1 = BigInt::from_u128(static_cast<u128>(s) * 40503ULL + 13ULL) % n;
        if (x1 < BigInt(2)) x1 = BigInt(2);
        if (y1 < BigInt(2)) y1 = BigInt(3);

        BigInt x1_m    = ctx.to_mont(x1);
        BigInt y1_m    = ctx.to_mont(y1);
        BigInt x2_m    = ctx.sqr(x1_m);
        BigInt y2_m    = ctx.sqr(y1_m);
        BigInt den_m   = ctx.mul(x2_m, y2_m);
        BigInt den_std = ctx.from_mont(den_m);

        BigInt g = big_gcd(den_std, n);
        if (g > BigInt(1) && g < n) { report_factor(std::move(g)); continue; }
        if (g == n || den_std.is_zero()) continue;

        BigInt inv_den = big_inv_mod(den_std, n);
        if (inv_den.is_zero()) continue;
        BigInt d_m   = ctx.mul(ctx.sub(ctx.sub(y2_m, x2_m), one_m), ctx.to_mont(inv_den));
        BigInt k2d_m = ctx.add(d_m, d_m);

        EdPoint P{x1_m, y1_m, one_m, ctx.mul(x1_m, y1_m)};

        bool abort_curve = false;
        for (size_t i = 0; i < stage1_powers.size(); ++i) {
            if (found.load(std::memory_order_relaxed)) { abort_curve = true; break; }
            P = edwards_mul(stage1_powers[i], P, k2d_m, ctx);
            if ((i & 63U) == 63U) {
                g = big_gcd(P.X, n);
                if (g > BigInt(1) && g < n) { report_factor(std::move(g)); abort_curve = true; break; }
                if (g == n) { abort_curve = true; break; }
            }
        }
        if (abort_curve || found.load(std::memory_order_relaxed)) continue;

        g = big_gcd(P.X, n);
        if (g > BigInt(1) && g < n) { report_factor(std::move(g)); continue; }
        if (g == n) continue;
        g = big_gcd(P.Z, n);
        if (g > BigInt(1) && g < n) { report_factor(std::move(g)); continue; }
        if (b2 <= b1) continue;

        std::array<EdPoint, 11> gap_pts;
        gap_pts[2]  = edwards_dbl(P, ctx, true);
        gap_pts[4]  = edwards_dbl(gap_pts[2], ctx, true);
        gap_pts[6]  = edwards_add(gap_pts[4], gap_pts[2], k2d_m, ctx, true);
        gap_pts[8]  = edwards_dbl(gap_pts[4], ctx, true);
        gap_pts[10] = edwards_add(gap_pts[8], gap_pts[2], k2d_m, ctx, true);

        std::array<BigInt, 210> Yr_tab, Zr_tab;
        EdPoint cur_R = P;
        for (size_t i = 0; i < 48; ++i) {
            u32 r = WHEEL_210_RES[i];
            Yr_tab[r] = cur_R.Y;
            Zr_tab[r] = cur_R.Z;
            if (i < 47) cur_R = edwards_add(cur_R, gap_pts[WHEEL_210_GAP[i]], k2d_m, ctx, true);
        }
        EdPoint P_210 = edwards_add(cur_R, gap_pts[WHEEL_210_GAP[47]], k2d_m, ctx, true);

        u64 q_cur = std::max<u64>(1ULL, (b1 + 1ULL) / 210ULL);
        EdPoint Q_giant = edwards_mul(q_cur, P_210, k2d_m, ctx);

        constexpr u64 SEG_SIZE = 65536ULL;
        u64 low = std::max<u64>(b1 + 1ULL, 210ULL * q_cur);
        while (low <= b2 && !found.load(std::memory_order_relaxed)) {
            const u64 high = std::min<u64>(b2, low + SEG_SIZE - 1ULL);
            BigInt acc = one_m;
            for (u32 p : wheel210_sieve_segment_u32(low, high, base_primes_b2)) {
                const u64 q_val = p / 210ULL;
                const u32 r_val = p % 210U;
                while (q_cur < q_val) {
                    Q_giant = edwards_add(Q_giant, P_210, k2d_m, ctx, true);
                    ++q_cur;
                }
                BigInt t1 = ctx.mul(Q_giant.Y, Zr_tab[r_val]);
                BigInt t2 = ctx.mul(Yr_tab[r_val], Q_giant.Z);
                acc = ctx.mul(acc, ctx.sub(t1, t2));
            }
            g = big_gcd(acc, n);
            if (g > BigInt(1) && g < n) { report_factor(std::move(g)); break; }
            if (g == n) break;
            low = high + 1ULL;
        }
    }

    return found_factor;
}

// =============================================================================
// 9. حل‌گر جبر خطی Block Lanczos کلمه‌ای 64 بیتی روی میدان دودویی F_2
//    (مصرف حافظه خطی O(|B| ln |B|) به جای O(|B|^2))
// =============================================================================

struct SparseRelation {
    BigInt x_val;
    std::vector<u32> cols;                     // اندیس ستون‌های با توان فرد (مرتب و یکتا)
    std::vector<std::pair<u32, u32>> all_exps; // تمام توان‌ها برای بازسازی Y = prod p^(e/2)
};

using Mat64 = std::array<u64, 64>;

constexpr Mat64 mat64_zero() noexcept {
    return Mat64{};
}

constexpr Mat64 mat64_identity() noexcept {
    Mat64 id{};
    for (u32 i = 0; i < 64U; ++i) id[i] = (1ULL << i);
    return id;
}

inline Mat64 mat64_add(const Mat64& A, const Mat64& B) noexcept {
    Mat64 C{};
    for (u32 i = 0; i < 64U; ++i) C[i] = A[i] ^ B[i];
    return C;
}

inline Mat64 mat64_mul(const Mat64& A, const Mat64& B) noexcept {
    Mat64 C{};
    for (u32 r = 0; r < 64U; ++r) {
        u64 a_row = A[r];
        u64 acc   = 0ULL;
        while (a_row != 0ULL) {
            u32 k = ctz64(a_row);
            acc ^= B[k];
            a_row &= (a_row - 1ULL);
        }
        C[r] = acc;
    }
    return C;
}

inline Mat64 mat64_mul_diag_right(const Mat64& A, u64 s_mask) noexcept {
    Mat64 C{};
    for (u32 r = 0; r < 64U; ++r) C[r] = A[r] & s_mask;
    return C;
}

// ضرب داخلی دو ماتریس C x 64: نتیجه P^T * Q در F_2^(64 x 64)
Mat64 block_inner_prod(const std::vector<u64>& P, const std::vector<u64>& Q) noexcept {
    Mat64 res{};
    const size_t n = P.size();
    for (size_t j = 0; j < n; ++j) {
        u64 p = P[j];
        const u64 q = Q[j];
        while (p != 0ULL) {
            u32 a = ctz64(p);
            res[a] ^= q;
            p &= (p - 1ULL);
        }
    }
    return res;
}

// Y += V * M که در آن V دارای ابعاد C x 64 و M دارای ابعاد 64 x 64 است
void block_axpy_mat64(std::vector<u64>& Y, const std::vector<u64>& V, const Mat64& M) noexcept {
    const size_t n = V.size();
    for (size_t j = 0; j < n; ++j) {
        u64 v = V[j];
        if (v == 0ULL) continue;
        u64 acc = 0ULL;
        while (v != 0ULL) {
            u32 k = ctz64(v);
            acc ^= M[k];
            v &= (v - 1ULL);
        }
        Y[j] ^= acc;
    }
}

// ضرب ماتریس تنک روابط M (R x C) در بلوک بردار V (C x 64): U = M * V
void sparse_mul_M(
    const std::vector<SparseRelation>& rels,
    const std::vector<u64>& V,
    std::vector<u64>& U_out
) {
    const size_t R = rels.size();
    U_out.assign(R, 0ULL);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(R > 8192)
#endif
    for (size_t i = 0; i < R; ++i) {
        u64 acc = 0ULL;
        for (u32 c : rels[i].cols) {
            acc ^= V[c];
        }
        U_out[i] = acc;
    }
}

// ضرب ترانهاده ماتریس تنک روابط M^T (C x R) در بلوک بردار U (R x 64): BV = M^T * U
void sparse_mul_MT(
    const std::vector<SparseRelation>& rels,
    const std::vector<u64>& U,
    size_t num_cols,
    std::vector<u64>& BV_out
) {
    BV_out.assign(num_cols, 0ULL);
    const size_t R = rels.size();
    for (size_t i = 0; i < R; ++i) {
        const u64 ui = U[i];
        if (ui == 0ULL) continue;
        for (u32 c : rels[i].cols) {
            BV_out[c] ^= ui;
        }
    }
}

// انتخاب زیرفضای ماکزیمال وارون‌پذیر S_i از ماتریس متقارن T (64x64) با اولویت (~s_prev)
// و محاسبه شبه‌وارون متقارن W_inv = (S_i * T * S_i)^+ (الگوریتم مونتگومری 1995)
u64 lanczos_select_subspace_and_inv(const Mat64& T, u64 s_prev, Mat64& W_inv) noexcept {
    std::array<u32, 64> order{};
    size_t pos = 0;
    for (u32 j = 0; j < 64U; ++j) {
        if (((s_prev >> j) & 1ULL) == 0ULL) order[pos++] = j;
    }
    for (u32 j = 0; j < 64U; ++j) {
        if (((s_prev >> j) & 1ULL) != 0ULL) order[pos++] = j;
    }

    Mat64 M = T;
    Mat64 K = mat64_identity();
    u64 s_out = 0ULL;

    for (size_t idx = 0; idx < 64U; ++idx) {
        const u32 c = order[idx];
        if ((s_out >> c) & 1ULL) continue;

        if ((M[c] >> c) & 1ULL) {
            // محورگیری 1x1 روی (c, c)
            s_out |= (1ULL << c);
            for (u32 u = 0; u < 64U; ++u) {
                if (u != c && ((M[u] >> c) & 1ULL)) {
                    M[u] ^= M[c];
                    K[u] ^= K[c];
                }
            }
        } else {
            // جست‌وجو برای محورگیری متقارن 2x2 روی {c, r}
            u32 found_r = 64U;
            for (size_t p = 0; p < 64U; ++p) {
                u32 r = order[p];
                if (r != c && (((s_out >> r) & 1ULL) == 0ULL) && ((M[r] >> c) & 1ULL)) {
                    found_r = r;
                    break;
                }
            }
            if (found_r < 64U) {
                const u32 r = found_r;
                s_out |= (1ULL << c) | (1ULL << r);
                if ((M[r] >> r) & 1ULL) {
                    M[c] ^= M[r]; K[c] ^= K[r];
                    M[r] ^= M[c]; K[r] ^= K[c];
                } else {
                    std::swap(M[c], M[r]);
                    std::swap(K[c], K[r]);
                }
                for (u32 u = 0; u < 64U; ++u) {
                    if (u != c && u != r) {
                        if ((M[u] >> c) & 1ULL) { M[u] ^= M[c]; K[u] ^= K[c]; }
                        if ((M[u] >> r) & 1ULL) { M[u] ^= M[r]; K[u] ^= K[r]; }
                    }
                }
            } else {
                K[c] = 0ULL;
            }
        }
    }

    W_inv = mat64_zero();
    for (u32 j = 0; j < 64U; ++j) {
        if ((s_out >> j) & 1ULL) {
            W_inv[j] = K[j] & s_out;
        }
    }
    return s_out;
}

// استخراج عامل از یک بردار ترکیب سطری u_vec (طول R) به شرط M^T * u_vec == 0
BigInt test_nullspace_combination(
    const std::vector<SparseRelation>& rels,
    const std::vector<u64>& u_words,
    const std::vector<u32>& fb_primes,
    const BigInt& n
) {
    const size_t fb_len = fb_primes.size();
    std::vector<u32> total_exps(fb_len, 0U);
    BigInt X(1);
    bool any_rel = false;

    for (size_t w = 0; w < u_words.size(); ++w) {
        u64 bits = u_words[w];
        while (bits != 0ULL) {
            const u32 b     = ctz64(bits);
            const size_t ri = (w << 6) + b;
            any_rel = true;
            X = (X * rels[ri].x_val) % n;
            for (const auto& [fi, e] : rels[ri].all_exps) {
                total_exps[fi] += e;
            }
            bits &= (bits - 1ULL);
        }
    }
    if (!any_rel) return BigInt(1);

    // بررسی اینکه تمام توان‌ها زوج هستند (M^T * u == 0)
    for (size_t fi = 0; fi < fb_len; ++fi) {
        if (total_exps[fi] & 1U) return BigInt(1);
    }

    BigInt Y(1);
    for (size_t fi = 1; fi < fb_len; ++fi) {
        u32 half_e = total_exps[fi] >> 1;
        if (half_e > 0U) {
            Y = (Y * big_pow_mod(BigInt(fb_primes[fi]), BigInt(half_e), n)) % n;
        }
    }

    BigInt g1 = big_gcd(abs_diff(X, Y), n);
    if (g1 > BigInt(1) && g1 < n) return g1;
    BigInt g2 = big_gcd((X + Y) % n, n);
    if (g2 > BigInt(1) && g2 < n) return g2;
    return BigInt(1);
}

// حل‌گر کامل Block Lanczos کلمه‌ای 64 بیتی روی میدان F_2
BigInt solve_nullspace_block_lanczos_f2(
    const std::vector<SparseRelation>& rels,
    const std::vector<u32>& fb_primes,
    const BigInt& n,
    u64 prng_seed
) {
    const size_t R = rels.size();
    const size_t C = fb_primes.size();
    if (R <= C) return BigInt(1);

    // مقداردهی تصادفی-قطعی ماتریس آغازین Y (ابعاد C x 64) با SplitMix64
    std::vector<u64> Y(C, 0ULL);
    u64 st = prng_seed + 0x9e3779b97f4a7c15ULL;
    for (size_t j = 0; j < C; ++j) {
        st += 0x9e3779b97f4a7c15ULL;
        u64 z = st;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        Y[j] = z ^ (z >> 31);
    }

    std::vector<u64> U_tmp;
    std::vector<u64> V0;
    sparse_mul_M(rels, Y, U_tmp);
    sparse_mul_MT(rels, U_tmp, C, V0); // V0 = B * Y = M^T * M * Y

    std::vector<u64> Vi     = V0;
    std::vector<u64> Vim1(C, 0ULL);
    std::vector<u64> Vim2(C, 0ULL);
    std::vector<u64> X(C, 0ULL);
    std::vector<u64> BVi;
    std::vector<u64> Vnext;

    u64 s_im1 = ~0ULL;
    Mat64 W_inv_im1 = mat64_zero();
    Mat64 W_inv_im2 = mat64_zero();
    Mat64 T_im1     = mat64_zero();

    const size_t max_iters = (C / 32U) + 128U;

    for (size_t iter = 0; iter < max_iters; ++iter) {
        sparse_mul_M(rels, Vi, U_tmp);
        sparse_mul_MT(rels, U_tmp, C, BVi); // BVi = M^T * (M * Vi)

        const Mat64 Ti = block_inner_prod(Vi, BVi);
        const Mat64 Zi = block_inner_prod(BVi, BVi);

        Mat64 W_inv_i{};
        const u64 s_i = lanczos_select_subspace_and_inv(Ti, s_im1, W_inv_i);
        if (s_i == 0ULL) break; // فضای کریلوف به همگرایی رسید

        // X += Vi * W_inv_i * (Vi^T * V0)
        const Mat64 ViT_V0 = block_inner_prod(Vi, V0);
        const Mat64 X_step = mat64_mul(W_inv_i, ViT_V0);
        block_axpy_mat64(X, Vi, X_step);

        // محاسبه ضرایب ماتریسی Di, Ei, Fi در F_2^(64 x 64)
        const Mat64 Zi_Si = mat64_mul_diag_right(Zi, s_i);
        const Mat64 Di    = mat64_add(mat64_identity(), mat64_mul(W_inv_i, mat64_add(Zi_Si, Ti)));

        const Mat64 Ti_Si = mat64_mul_diag_right(Ti, s_i);
        const Mat64 Ei    = mat64_mul(W_inv_im1, Ti_Si);

        const Mat64 I_minus_TW = mat64_add(mat64_identity(), mat64_mul(T_im1, W_inv_im1));
        const Mat64 Fi         = mat64_mul(W_inv_im2, mat64_mul(I_minus_TW, Ti_Si));

        // V_{i+1} = (B * Vi) * S_i + Vi * Di + V_{i-1} * Ei + V_{i-2} * Fi
        Vnext.resize(C);
        for (size_t j = 0; j < C; ++j) Vnext[j] = BVi[j] & s_i;
        block_axpy_mat64(Vnext, Vi, Di);
        block_axpy_mat64(Vnext, Vim1, Ei);
        block_axpy_mat64(Vnext, Vim2, Fi);

        Vim2 = std::move(Vim1);
        Vim1 = std::move(Vi);
        Vi   = std::move(Vnext);

        W_inv_im2 = W_inv_im1;
        W_inv_im1 = W_inv_i;
        T_im1     = Ti;
        s_im1     = s_i;
    }

    // استخراج بردارهای نامزد فضای پوچ از Z_col = X ^ Y و Vi
    std::vector<u64> Z_col(C);
    for (size_t j = 0; j < C; ++j) Z_col[j] = X[j] ^ Y[j];

    std::vector<u64> U_sol;
    std::vector<u64> U_last;
    sparse_mul_M(rels, Z_col, U_sol);
    sparse_mul_M(rels, Vi, U_last);

    const size_t r_words = (R + 63U) >> 6;
    const size_t c_words = (C + 63U) >> 6;

    // 1) آزمون مستقیم ۱۲۸ ستون استخراج‌شده از Block Lanczos
    auto extract_col_bits = [&](const std::vector<u64>& mat_R64, u32 bit_idx) -> std::vector<u64> {
        std::vector<u64> col(r_words, 0ULL);
        for (size_t r = 0; r < R; ++r) {
            if ((mat_R64[r] >> bit_idx) & 1ULL) {
                col[r >> 6] |= (1ULL << (r & 63U));
            }
        }
        return col;
    };

    for (u32 b = 0; b < 64U; ++b) {
        auto u_vec = extract_col_bits(U_sol, b);
        BigInt fac = test_nullspace_combination(rels, u_vec, fb_primes, n);
        if (fac > BigInt(1)) return fac;
    }
    for (u32 b = 0; b < 64U; ++b) {
        auto u_vec = extract_col_bits(U_last, b);
        BigInt fac = test_nullspace_combination(rels, u_vec, fb_primes, n);
        if (fac > BigInt(1)) return fac;
    }

    // 2) در صورت وجود سندرم غیرصفر در ستون‌ها، کاهش گاوسی روی حداکثر 128 سندرم (حافظه خطی O(C))
    struct CandVec {
        std::vector<u64> syn;   // M^T * u در F_2^C
        std::vector<u64> u_vec; // u در F_2^R
    };
    std::vector<CandVec> cands;
    cands.reserve(128);

    auto push_cand = [&](std::vector<u64> u_vec) {
        bool non_zero = false;
        for (u64 w : u_vec) if (w != 0ULL) { non_zero = true; break; }
        if (!non_zero) return;

        std::vector<u64> syn(c_words, 0ULL);
        for (size_t w = 0; w < r_words; ++w) {
            u64 bits = u_vec[w];
            while (bits != 0ULL) {
                u32 bit = ctz64(bits);
                size_t ri = (w << 6) + bit;
                for (u32 c : rels[ri].cols) syn[c >> 6] ^= (1ULL << (c & 63U));
                bits &= (bits - 1ULL);
            }
        }
        cands.push_back({std::move(syn), std::move(u_vec)});
    };

    for (u32 b = 0; b < 64U; ++b) push_cand(extract_col_bits(U_sol, b));
    for (u32 b = 0; b < 64U; ++b) push_cand(extract_col_bits(U_last, b));

    const size_t K = cands.size();
    for (size_t i = 0; i < K; ++i) {
        size_t piv_word = c_words;
        u64 piv_bit     = 0ULL;
        for (size_t w = 0; w < c_words; ++w) {
            if (cands[i].syn[w] != 0ULL) {
                piv_word = w;
                piv_bit  = 1ULL << ctz64(cands[i].syn[w]);
                break;
            }
        }
        if (piv_word == c_words) {
            BigInt fac = test_nullspace_combination(rels, cands[i].u_vec, fb_primes, n);
            if (fac > BigInt(1)) return fac;
            continue;
        }
        for (size_t j = i + 1; j < K; ++j) {
            if (cands[j].syn[piv_word] & piv_bit) {
                for (size_t w = 0; w < c_words; ++w) cands[j].syn[w]   ^= cands[i].syn[w];
                for (size_t w = 0; w < r_words; ++w) cands[j].u_vec[w] ^= cands[i].u_vec[w];
            }
        }
    }

    return BigInt(1);
}

// =============================================================================
// 10. لایه ۳-الف: W210-SIQS با DLP، موازی‌سازی OpenMP و Block Lanczos 64 بیتی
// =============================================================================

struct SignedBigInt {
    BigInt mag;
    bool neg = false;

    SignedBigInt() = default;
    SignedBigInt(BigInt m, bool sg = false) : mag(std::move(m)), neg(sg && !mag.is_zero()) {}
    SignedBigInt(i64 v) {
        if (v < 0) {
            neg = true;
            mag = BigInt(static_cast<u64>(-(v + 1)) + 1ULL);
        } else {
            neg = false;
            mag = BigInt(static_cast<u64>(v));
        }
    }

    static SignedBigInt add(const SignedBigInt& a, const SignedBigInt& b) {
        if (a.neg == b.neg) return SignedBigInt(a.mag + b.mag, a.neg);
        if (a.mag >= b.mag) return SignedBigInt(a.mag - b.mag, a.neg);
        return SignedBigInt(b.mag - a.mag, b.neg);
    }

    static SignedBigInt sub(const SignedBigInt& a, const SignedBigInt& b) {
        return add(a, SignedBigInt(b.mag, !b.neg));
    }

    static SignedBigInt mul(const SignedBigInt& a, const SignedBigInt& b) {
        return SignedBigInt(a.mag * b.mag, a.neg != b.neg);
    }

    BigInt mod_pos(const BigInt& m) const {
        BigInt r = mag % m;
        if (neg && !r.is_zero()) return m - r;
        return r;
    }
};

u32 choose_knuth_schroeppel_multiplier(const BigInt& n) {
    constexpr std::array<u32, 24> cands = {
        1, 2, 3, 5, 6, 7, 10, 11, 13, 14, 15, 17, 19, 21, 22, 23, 26, 29, 30, 31, 33, 34, 35, 37
    };
    const auto& primes = get_primes_up_to(100U);
    const i128 ln2 = ln_fixed_big(BigInt(2));
    u32 best_k = 1U;
    i128 best_score = -(static_cast<i128>(1) << 120);

    for (u32 k : cands) {
        BigInt kn = n * BigInt(k);
        i128 score = -(ln_fixed_big(BigInt(k)) >> 1);
        u64 kn8 = kn.low_u64() & 7ULL;
        if (kn8 == 1ULL) score += 2 * ln2;
        else if (kn8 == 5ULL) score += ln2;
        else if ((kn8 & 3ULL) == 3ULL) score += (ln2 >> 1);

        for (u32 p : primes) {
            if (p <= 2U) continue;
            if (p > 100U) break;
            i128 lnp = ln_fixed_big(BigInt(p));
            u64 r = kn % p;
            if (r == 0ULL) score += lnp / p;
            else if (jacobi_u64(r, p) == 1) score += (2 * lnp) / (p - 1U);
        }
        if (score > best_score) {
            best_score = score;
            best_k = k;
        }
    }
    return best_k;
}

SparseRelation make_sparse_relation(BigInt x_val, std::vector<std::pair<u32, u32>> exps) {
    std::sort(exps.begin(), exps.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });
    std::vector<std::pair<u32, u32>> merged;
    merged.reserve(exps.size());
    std::vector<u32> odd_cols;
    odd_cols.reserve(exps.size());

    size_t i = 0;
    while (i < exps.size()) {
        u32 fi = exps[i].first;
        u32 sum_e = 0;
        while (i < exps.size() && exps[i].first == fi) {
            sum_e += exps[i].second;
            ++i;
        }
        if (sum_e > 0U) {
            merged.emplace_back(fi, sum_e);
            if (sum_e & 1U) odd_cols.push_back(fi);
        }
    }
    return SparseRelation{std::move(x_val), std::move(odd_cols), std::move(merged)};
}

BigInt layer3a_w210_siqs(
    const BigInt& n,
    u32 mult_override = 0U,
    u32 scale_boost = 1U,
    bool verbose = false
) {
    if (n.is_even()) return BigInt(2);
    BigInt sr = big_isqrt(n);
    if (sr * sr == n) return sr;

    const u32 k = (mult_override > 0U) ? mult_override : choose_knuth_schroeppel_multiplier(n);
    const BigInt kn = n * BigInt(k);
    const size_t digits = kn.to_string().size();

    // تنظیم مرز همواری B و نیم‌پهنای غربال M از 24 تا 90+ رقم
    u32 B = 130000U;
    u32 M = 262144U;
    if (digits <= 24)      { B = 2000U;    M = 32768U;   }
    else if (digits <= 32) { B = 5500U;    M = 65536U;   }
    else if (digits <= 40) { B = 15000U;   M = 65536U;   }
    else if (digits <= 48) { B = 35000U;   M = 131072U;  }
    else if (digits <= 56) { B = 68000U;   M = 131072U;  }
    else if (digits <= 64) { B = 130000U;  M = 262144U;  }
    else if (digits <= 70) { B = 230000U;  M = 393216U;  }
    else if (digits <= 78) { B = 450000U;  M = 524288U;  }
    else if (digits <= 85) { B = 850000U;  M = 786432U;  }
    else                   { B = 1400000U; M = 1048576U; }

    B *= scale_boost;
    const u64 b_sq     = static_cast<u64>(B) * static_cast<u64>(B);
    const u64 lp_bound = std::min<u64>(1ULL << 61, b_sq * 64ULL);

    // 1) ساخت پایه عوامل B با چرخ 210 و معیار نیم‌توان اویلر (H3_Opt)
    std::vector<u32> fb_primes = {0U};
    std::vector<u32> fb_roots  = {0U};
    std::vector<u8>  fb_logs   = {0U};

    const auto& all_primes = get_primes_up_to(B);
    for (u32 p : all_primes) {
        if (p > B) break;
        if (p == 2U) {
            fb_primes.push_back(2U);
            fb_roots.push_back(static_cast<u32>(kn.low_u64() & 1ULL));
            fb_logs.push_back(1U);
            continue;
        }
        const u64 r = kn % p;
        if (r == 0ULL) {
            BigInt g = big_gcd(BigInt(p), n);
            if (g > BigInt(1) && g < n) return g;
            fb_primes.push_back(p);
            fb_roots.push_back(0U);
            fb_logs.push_back(static_cast<u8>((ln_fixed_big(BigInt(p)) + 346573590LL) / 693147181LL));
            continue;
        }
        if (pow_mod_u64(r, (p - 1U) >> 1, p) == 1ULL) {
            u32 tp = static_cast<u32>(tonelli_shanks_u64(r, p));
            fb_primes.push_back(p);
            fb_roots.push_back(tp);
            fb_logs.push_back(static_cast<u8>((ln_fixed_big(BigInt(p)) + 346573590LL) / 693147181LL));
        }
    }

    const size_t fb_len = fb_primes.size();
    const BigInt root_2kn = big_isqrt(kn << 1);
    const BigInt a_target = std::max(BigInt(2000), root_2kn / BigInt(M));

    u32 s_factors = 2U;
    while (s_factors < 14U && big_iroot(a_target, s_factors) > BigInt(2800)) ++s_factors;
    while (s_factors > 2U && big_iroot(a_target, s_factors) < BigInt(120)) --s_factors;
    const BigInt q_ideal_big = std::max(BigInt(41), big_iroot(a_target, s_factors));
    const u32 q_ideal = static_cast<u32>(q_ideal_big.low_u64());

    std::vector<size_t> cand_q;
    for (size_t idx = 2; idx < fb_len; ++idx) {
        if (fb_primes[idx] >= 31U && (kn % fb_primes[idx]) != 0ULL) cand_q.push_back(idx);
    }
    if (cand_q.size() < s_factors + 4U) return BigInt(1);

    size_t mid_pos = 0;
    while (mid_pos + 1 < cand_q.size() && fb_primes[cand_q[mid_pos]] < q_ideal) ++mid_pos;

    // -------------------------------------------------------------------------
    // 2) ساختارهای جمع‌آوری روابط تنک + جنگل چرخه‌یاب DLP (حافظه خطی)
    // -------------------------------------------------------------------------
    struct DlpEdge {
        BigInt x_val;
        std::vector<std::pair<u32, u32>> exps;
        u64 l1;
        u64 l2;
    };

    const size_t target_rels = fb_len + 96U;
    std::vector<SparseRelation> relations;
    relations.reserve(target_rels + 64U);

    std::unordered_map<u64, u64> dlp_parent;
    std::unordered_map<u64, DlpEdge> dlp_edge;
    dlp_parent.reserve(target_rels * 4);
    dlp_edge.reserve(target_rels * 4);
    dlp_parent[1ULL] = 1ULL;

    std::mutex rel_mtx;
    std::atomic<bool> stop_sieve{false};
    std::atomic<size_t> rel_count{0};
    BigInt direct_factor(1);

    auto submit_relation = [&](BigInt x_val, std::vector<std::pair<u32, u32>> exps, u64 l1, u64 l2) {
        if (stop_sieve.load(std::memory_order_relaxed)) return;

        if (l1 > 1ULL) {
            BigInt g = big_gcd(BigInt(l1), n);
            if (g > BigInt(1) && g < n) {
                std::lock_guard<std::mutex> lock(rel_mtx);
                if (direct_factor.is_one()) direct_factor = std::move(g);
                stop_sieve.store(true, std::memory_order_relaxed);
                return;
            }
        }
        if (l2 > 1ULL) {
            BigInt g = big_gcd(BigInt(l2), n);
            if (g > BigInt(1) && g < n) {
                std::lock_guard<std::mutex> lock(rel_mtx);
                if (direct_factor.is_one()) direct_factor = std::move(g);
                stop_sieve.store(true, std::memory_order_relaxed);
                return;
            }
        }

        std::lock_guard<std::mutex> lock(rel_mtx);
        if (stop_sieve.load(std::memory_order_relaxed)) return;

        auto push_sparse = [&](BigInt xv, std::vector<std::pair<u32, u32>> ev) {
            relations.push_back(make_sparse_relation(std::move(xv), std::move(ev)));
            size_t cur = relations.size();
            rel_count.store(cur, std::memory_order_relaxed);
            if (cur >= target_rels) {
                stop_sieve.store(true, std::memory_order_relaxed);
            }
        };

        if (l1 == 1ULL && l2 == 1ULL) {
            push_sparse(std::move(x_val), std::move(exps));
            return;
        }

        if (l1 == l2) {
            BigInt inv_l = big_inv_mod(BigInt(l1), n);
            if (!inv_l.is_zero()) {
                push_sparse((x_val * inv_l) % n, std::move(exps));
            }
            return;
        }

        auto get_path = [&](u64 start_node) -> std::vector<u64> {
            if (dlp_parent.find(start_node) == dlp_parent.end()) {
                dlp_parent[start_node] = start_node;
                return {start_node};
            }
            std::vector<u64> path;
            u64 cur = start_node;
            while (true) {
                path.push_back(cur);
                u64 p = dlp_parent[cur];
                if (p == cur) break;
                cur = p;
            }
            return path;
        };

        std::vector<u64> path_u = get_path(l1);
        std::vector<u64> path_v = get_path(l2);

        if (path_u.back() != path_v.back()) {
            for (size_t i = path_v.size(); i-- > 1;) {
                u64 child  = path_v[i - 1];
                u64 parent = path_v[i];
                dlp_parent[parent] = child;
                dlp_edge[parent]   = std::move(dlp_edge[child]);
            }
            dlp_parent[l2] = l1;
            dlp_edge[l2]   = DlpEdge{std::move(x_val), std::move(exps), l1, l2};
        } else {
            size_t iu = path_u.size();
            size_t iv = path_v.size();
            while (iu > 0 && iv > 0 && path_u[iu - 1] == path_v[iv - 1]) {
                --iu;
                --iv;
            }

            BigInt comb_x = x_val;
            std::vector<std::pair<u32, u32>> comb_exps = std::move(exps);
            std::unordered_map<u64, u32> lp_mult;
            if (l1 > 1ULL) lp_mult[l1]++;
            if (l2 > 1ULL) lp_mult[l2]++;

            auto accumulate_tree_edge = [&](u64 node) {
                const auto& edge = dlp_edge[node];
                comb_x = (comb_x * edge.x_val) % n;
                comb_exps.insert(comb_exps.end(), edge.exps.begin(), edge.exps.end());
                if (edge.l1 > 1ULL) lp_mult[edge.l1]++;
                if (edge.l2 > 1ULL) lp_mult[edge.l2]++;
            };

            for (size_t i = 0; i < iu; ++i) accumulate_tree_edge(path_u[i]);
            for (size_t i = 0; i < iv; ++i) accumulate_tree_edge(path_v[i]);

            BigInt lp_denom(1);
            bool valid_cycle = true;
            for (const auto& [lp, cnt] : lp_mult) {
                if (cnt & 1U) { valid_cycle = false; break; }
                for (u32 h = 0; h < (cnt >> 1); ++h) {
                    lp_denom = (lp_denom * BigInt(lp)) % n;
                }
            }

            if (valid_cycle) {
                BigInt inv_denom = big_inv_mod(lp_denom, n);
                if (!inv_denom.is_zero()) {
                    push_sparse((comb_x * inv_denom) % n, std::move(comb_exps));
                }
            }
        }
    };

    // -------------------------------------------------------------------------
    // 3) حلقه موازی OpenMP برای غربال و جمع‌آوری روابط
    // -------------------------------------------------------------------------
    const u32 sieve_size     = 2U * M;
    const u32 lp_bits        = bit_length_u64(lp_bound);
    constexpr u32 MIN_P      = 23U;
    constexpr u32 FUDGE      = 19U;
    const size_t max_a_tries = std::max<size_t>(4000, fb_len * 4);

#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        std::vector<u16> sieve(sieve_size, 0U);
        std::vector<uint8_t> is_chosen(fb_len, 0);

        struct ActivePrime {
            u32 fb_idx;
            u32 p;
            u8  lp;
            u64 inv_p;
            u32 s1;
            u32 s2;
        };
        std::vector<ActivePrime> active;
        active.reserve(fb_len);
        std::vector<std::vector<u32>> b_ainv(s_factors);

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (size_t a_try = 0; a_try < max_a_tries; ++a_try) {
            if (stop_sieve.load(std::memory_order_relaxed)) continue;

            const size_t span = std::max<size_t>(s_factors * 4U, std::min<size_t>(cand_q.size(), 80));
            size_t lo_i = (mid_pos > span / 2) ? (mid_pos - span / 2) : 0;
            size_t hi_i = std::min(cand_q.size(), lo_i + span);
            if (hi_i - lo_i < span && hi_i >= span) lo_i = hi_i - span;

            std::vector<size_t> chosen;
            chosen.reserve(s_factors);
            size_t pool_sz = hi_i - lo_i;
            size_t step_pk = (a_try * 7 + 3) % pool_sz;
            size_t pos_pk  = (a_try * 13 + 1) % pool_sz;

            while (chosen.size() + 1 < s_factors) {
                size_t fi = cand_q[lo_i + pos_pk];
                if (!is_chosen[fi]) {
                    is_chosen[fi] = 1;
                    chosen.push_back(fi);
                }
                pos_pk = (pos_pk + step_pk + 1) % pool_sz;
            }

            BigInt a_part(1);
            for (size_t fi : chosen) a_part *= BigInt(fb_primes[fi]);

            BigInt need_big = std::max(BigInt(31), a_target / a_part);
            u32 need = (need_big.limbs.size() <= 1) ? static_cast<u32>(need_big.low_u64()) : B;
            size_t best_last = fb_len;
            u32 best_dist = UINT32_MAX;
            for (size_t fi : cand_q) {
                if (is_chosen[fi]) continue;
                u32 p = fb_primes[fi];
                u32 dist = (p > need) ? (p - need) : (need - p);
                if (dist < best_dist) {
                    best_dist = dist;
                    best_last = fi;
                }
            }
            if (best_last == fb_len) {
                for (size_t fi : chosen) is_chosen[fi] = 0;
                continue;
            }
            is_chosen[best_last] = 1;
            chosen.push_back(best_last);

            BigInt A = a_part * BigInt(fb_primes[best_last]);

            std::vector<BigInt> B_terms(s_factors);
            SignedBigInt B_val(0);
            for (u32 j = 0; j < s_factors; ++j) {
                size_t fi = chosen[j];
                u64 q     = fb_primes[fi];
                BigInt aq = A / BigInt(q);
                u64 gamma = mul_mod_u64(fb_roots[fi], inv_mod_u64(aq % q, q), q);
                if (gamma > (q >> 1)) gamma = q - gamma;
                B_terms[j] = aq * BigInt(gamma);
                B_val = SignedBigInt::add(B_val, SignedBigInt(B_terms[j], false));
            }

            active.clear();
            for (u32 j = 1U; j < s_factors; ++j) b_ainv[j].clear();
            std::vector<u32> direct_divs = {1U};
            for (size_t fi : chosen) direct_divs.push_back(static_cast<u32>(fi));

            for (size_t fi = 2; fi < fb_len; ++fi) {
                if (is_chosen[fi]) continue;
                u32 p = fb_primes[fi];
                if ((kn % p) == 0ULL) {
                    direct_divs.push_back(static_cast<u32>(fi));
                    continue;
                }
                u64 a_inv = inv_mod_u64(A % p, p);
                u64 b_mod = B_val.mod_pos(BigInt(p)).low_u64();
                u64 tp    = fb_roots[fi];
                u64 r1    = mul_mod_u64((tp + p - b_mod) % p, a_inv, p);
                u64 r2    = mul_mod_u64(((p - tp) % p + p - b_mod) % p, a_inv, p);
                u64 inv_p = (UINT64_MAX / p) + 1ULL;

                active.push_back({static_cast<u32>(fi), p, fb_logs[fi], inv_p, static_cast<u32>(r1), static_cast<u32>(r2)});
                for (u32 j = 1U; j < s_factors; ++j) {
                    u64 delta = mul_mod_u64((2ULL * (B_terms[j] % p)) % p, a_inv, p);
                    b_ainv[j].push_back(static_cast<u32>(delta));
                }
            }

            std::vector<int> signs(s_factors, 1);
            const u32 num_polys = 1U << (s_factors - 1U);
            const u32 q_bits    = (A * BigInt(M) * BigInt(M)).bit_length();
            const u16 thresh    = static_cast<u16>((q_bits > lp_bits + FUDGE) ? (q_bits - lp_bits - FUDGE) : 1U);

            for (u32 poly_i = 1U; poly_i <= num_polys; ++poly_i) {
                if (stop_sieve.load(std::memory_order_relaxed)) break;

                std::fill(sieve.begin(), sieve.end(), 0U);
                const u32 M_mod_init = M;

                for (auto& ap : active) {
                    const u32 p   = ap.p;
                    const u32 m_p = M_mod_init % p;
                    u32 st1 = ap.s1 + m_p;
                    if (st1 >= p) st1 -= p;
                    u32 st2 = ap.s2 + m_p;
                    if (st2 >= p) st2 -= p;
                    ap.s1 = st1;
                    ap.s2 = st2;

                    if (p >= MIN_P) {
                        const u16 lp = ap.lp;
                        u16* s_ptr   = sieve.data();
                        for (u32 pos = st1; pos < sieve_size; pos += p) s_ptr[pos] += lp;
                        if (st2 != st1) {
                            for (u32 pos = st2; pos < sieve_size; pos += p) s_ptr[pos] += lp;
                        }
                    }
                }

                for (u32 pos = 0; pos < sieve_size; ++pos) {
                    if (sieve[pos] < thresh) continue;

                    const i64 x_signed = static_cast<i64>(pos) - static_cast<i64>(M);
                    SignedBigInt ax_b  = SignedBigInt::add(
                        SignedBigInt::mul(SignedBigInt(A, false), SignedBigInt(x_signed)),
                        B_val
                    );
                    BigInt ax_b_sq = ax_b.mag * ax_b.mag;
                    SignedBigInt qx_s = (ax_b_sq >= kn)
                                        ? SignedBigInt(ax_b_sq - kn, false)
                                        : SignedBigInt(kn - ax_b_sq, true);

                    if (qx_s.mag.is_zero()) {
                        BigInt g = big_gcd(ax_b.mag, n);
                        if (g > BigInt(1) && g < n) {
                            std::lock_guard<std::mutex> lock(rel_mtx);
                            if (direct_factor.is_one()) direct_factor = std::move(g);
                            stop_sieve.store(true, std::memory_order_relaxed);
                        }
                        break;
                    }

                    BigInt rem = qx_s.mag / A;
                    std::vector<std::pair<u32, u32>> exps;
                    if (qx_s.neg) exps.emplace_back(0U, 1U);

                    for (u32 fi : direct_divs) {
                        u32 p = fb_primes[fi];
                        if ((rem % p) == 0ULL) {
                            u32 e = 0;
                            while ((rem % p) == 0ULL) {
                                rem = BigInt::div_mod_u64(rem, p).first;
                                ++e;
                            }
                            exps.emplace_back(fi, e);
                        }
                    }

                    for (const auto& ap : active) {
                        if (rem.is_one()) break;
                        const u32 p  = ap.p;
                        const u32 d1 = (pos >= ap.s1) ? (pos - ap.s1) : (pos + p - ap.s1);
                        const u32 d2 = (pos >= ap.s2) ? (pos - ap.s2) : (pos + p - ap.s2);
                        if ((d1 * ap.inv_p < ap.inv_p) || (d2 * ap.inv_p < ap.inv_p)) {
                            if ((rem % p) == 0ULL) {
                                u32 e = 0;
                                while ((rem % p) == 0ULL) {
                                    rem = BigInt::div_mod_u64(rem, p).first;
                                    ++e;
                                }
                                exps.emplace_back(ap.fb_idx, e);
                            }
                        }
                    }

                    if (rem.limbs.size() > 1 || rem.low_u64() > lp_bound) continue;

                    for (size_t fi : chosen) exps.emplace_back(static_cast<u32>(fi), 1U);
                    BigInt x_val = ax_b.mod_pos(n);
                    if (x_val.is_zero()) continue;

                    const u64 r_u64 = rem.low_u64();
                    if (r_u64 == 1ULL) {
                        submit_relation(std::move(x_val), std::move(exps), 1ULL, 1ULL);
                    } else if (r_u64 < b_sq || is_prime_u64(r_u64)) {
                        submit_relation(std::move(x_val), std::move(exps), r_u64, 1ULL);
                    } else {
                        u64 l1 = brent_rho_u64(r_u64);
                        if (l1 > 1ULL && l1 < r_u64) {
                            u64 l2 = r_u64 / l1;
                            if (l1 < b_sq && l2 < b_sq && is_prime_u64(l1) && is_prime_u64(l2)) {
                                submit_relation(std::move(x_val), std::move(exps), l1, l2);
                            }
                        }
                    }

                    if (stop_sieve.load(std::memory_order_relaxed)) break;
                }

                for (auto& ap : active) {
                    const u32 p   = ap.p;
                    const u32 m_p = M_mod_init % p;
                    ap.s1 = (ap.s1 >= m_p) ? (ap.s1 - m_p) : (ap.s1 + p - m_p);
                    ap.s2 = (ap.s2 >= m_p) ? (ap.s2 - m_p) : (ap.s2 + p - m_p);
                }

                if (poly_i < num_polys && !stop_sieve.load(std::memory_order_relaxed)) {
                    const u32 v_idx = ctz64(poly_i) + 1U;
                    const auto& delta_vec = b_ainv[v_idx];
                    const BigInt two_Bv   = B_terms[v_idx] << 1;
                    if (signs[v_idx] == 1) {
                        signs[v_idx] = -1;
                        B_val = SignedBigInt::sub(B_val, SignedBigInt(two_Bv, false));
                        for (size_t i = 0; i < active.size(); ++i) {
                            u32 p = active[i].p;
                            u32 d = delta_vec[i];
                            active[i].s1 += d; if (active[i].s1 >= p) active[i].s1 -= p;
                            active[i].s2 += d; if (active[i].s2 >= p) active[i].s2 -= p;
                        }
                    } else {
                        signs[v_idx] = 1;
                        B_val = SignedBigInt::add(B_val, SignedBigInt(two_Bv, false));
                        for (size_t i = 0; i < active.size(); ++i) {
                            u32 p = active[i].p;
                            u32 d = delta_vec[i];
                            active[i].s1 = (active[i].s1 >= d) ? (active[i].s1 - d) : (active[i].s1 + p - d);
                            active[i].s2 = (active[i].s2 >= d) ? (active[i].s2 - d) : (active[i].s2 + p - d);
                        }
                    }
                }
            }

            for (size_t fi : chosen) is_chosen[fi] = 0;
        }
    }

    if (direct_factor > BigInt(1) && direct_factor < n) {
        return direct_factor;
    }

    // -------------------------------------------------------------------------
    // 4) حل جبر خطی با Block Lanczos کلمه‌ای 64 بیتی (حافظه خطی O(|B|))
    // -------------------------------------------------------------------------
    if (relations.size() > fb_len) {
        if (verbose) {
            const double lanczos_mb = static_cast<double>(8 * fb_len * 8 + relations.size() * 8) / (1024.0 * 1024.0);
            std::cout << "  [Block Lanczos F_2] Solving " << relations.size() << " x " << fb_len
                      << " sparse matrix (Lanczos work memory: "
                      << std::fixed << std::setprecision(2) << lanczos_mb << " MB)...\n";
        }
        for (u64 seed = 1ULL; seed <= 3ULL; ++seed) {
            BigInt fac = solve_nullspace_block_lanczos_f2(relations, fb_primes, n, seed * 104729ULL);
            if (fac > BigInt(1) && fac < n) return fac;
        }
    }

    return BigInt(1);
}

// =============================================================================
// 11. ارکستراتور جامع H_Factor_Ultra(N) (T(527) تا T(530))
// =============================================================================

std::map<BigInt, u32> H_Factor_Ultra(const BigInt& n, bool verbose = true) {
    std::map<BigInt, u32> prime_factors;
    if (n < BigInt(2)) return prime_factors;

    BigInt n_rem = layer1a_wheel210_trial_division(n, 400000U, prime_factors);
    if (verbose && !prime_factors.empty()) {
        std::cout << "  [Layer 1A - Wheel-210] Small prime factors extracted.\n";
    }
    if (n_rem.is_one()) return prime_factors;

    std::vector<std::pair<BigInt, u32>> worklist = {{std::move(n_rem), 1U}};

    while (!worklist.empty()) {
        auto [m, mult] = std::move(worklist.back());
        worklist.pop_back();

        auto [root, k_pow] = exact_perfect_power(m);
        if (k_pow >= 2U) {
            if (verbose) std::cout << "  [Layer 0 - Perfect Power] Split exponent ^" << k_pow << "\n";
            worklist.emplace_back(std::move(root), mult * k_pow);
            continue;
        }

        if (is_prime_bpsw(m)) {
            prime_factors[std::move(m)] += mult;
            continue;
        }

        const u32 bits = m.bit_length();

        if (bits <= 70U) {
            BigInt d = layer1b_lehman_fermat(m, 500ULL, 1000ULL, false);
            const char* src = "Layer 1B - Quick Lehman-Fermat";
            if (d.is_one()) {
                d = layer1c_brent_rho(m, 150000ULL);
                src = "Layer 1C - Brent-Montgomery Rho";
            }
            if (d.is_one()) {
                d = layer1b_lehman_fermat(m, 0ULL, 0ULL, true);
                src = "Layer 1B - Deterministic O(N^1/3)";
            }
            if (d > BigInt(1) && d < m) {
                if (verbose) std::cout << "  [" << src << "] Split found\n";
                worklist.emplace_back(m / d, mult);
                worklist.emplace_back(std::move(d), mult);
                continue;
            }
        }

        // لایه 1-ب: لمان-فرما سریع (T(518))
        BigInt d = layer1b_lehman_fermat(m, 2500ULL, 2500ULL, false);
        if (d > BigInt(1) && d < m) {
            if (verbose) std::cout << "  [Layer 1B - Lehman-Fermat T(518)] Split found (" << d.bit_length() << " bits)\n";
            worklist.emplace_back(m / d, mult);
            worklist.emplace_back(std::move(d), mult);
            continue;
        }

        // بودجه‌بندی پویا بر حسب طول بیتی (T(529))
        u64 rho_steps = 300000ULL;
        u32 b1_pm1 = 30000U, b2_pm1 = 600000U;
        std::vector<std::pair<u32, u32>> ecm_stages;
        if (bits <= 130U) {
            rho_steps = 200000ULL; b1_pm1 = 20000U; b2_pm1 = 400000U;
            ecm_stages = {{2000U, 12U}};
        } else if (bits <= 185U) {
            rho_steps = 400000ULL; b1_pm1 = 50000U; b2_pm1 = 1200000U;
            ecm_stages = {{5000U, 16U}, {20000U, 16U}};
        } else if (bits <= 255U) {
            rho_steps = 600000ULL; b1_pm1 = 120000U; b2_pm1 = 3500000U;
            ecm_stages = {{15000U, 24U}, {60000U, 24U}};
        } else {
            rho_steps = 1000000ULL; b1_pm1 = 250000U; b2_pm1 = 7500000U;
            ecm_stages = {{35000U, 32U}, {150000U, 32U}};
        }

        // لایه 1-ج: رو پولارد برنت-مونتگومری
        d = layer1c_brent_rho(m, rho_steps);
        if (d > BigInt(1) && d < m) {
            if (verbose) std::cout << "  [Layer 1C - Brent-Montgomery Rho] Split found (" << d.bit_length() << " bits)\n";
            worklist.emplace_back(m / d, mult);
            worklist.emplace_back(std::move(d), mult);
            continue;
        }

        // لایه 2-الف: دوگانه اویلر-کاسینی p ± 1 روی چرخ 210 (T(519))
        d = layer2a_dual_pm1_wheel210(m, b1_pm1, b2_pm1);
        if (d > BigInt(1) && d < m) {
            if (verbose) std::cout << "  [Layer 2A - Dual p±1 T(519)] Split found (" << d.bit_length() << " bits)\n";
            worklist.emplace_back(m / d, mult);
            worklist.emplace_back(std::move(d), mult);
            continue;
        }

        // لایه 2-ب: منحنی بیضوی ادواردز پیچ‌خورده (موازی OpenMP)
        u32 seed_off = 0U;
        for (auto [b1_e, curves] : ecm_stages) {
            d = layer2b_twisted_edwards_ecm(m, b1_e, b1_e * 25U, curves, seed_off);
            seed_off += curves;
            if (d > BigInt(1) && d < m) break;
        }
        if (d > BigInt(1) && d < m) {
            if (verbose) std::cout << "  [Layer 2B - Twisted Edwards ECM (OMP)] Split found (" << d.bit_length() << " bits)\n";
            worklist.emplace_back(m / d, mult);
            worklist.emplace_back(std::move(d), mult);
            continue;
        }

        // لایه 3-الف: W210-SIQS + DLP + Block Lanczos 64 بیتی (T(520))
        if (verbose) {
            std::cout << "  [Layer 3A - W210-SIQS + DLP + Block Lanczos] Sieving on "
                      << m.to_string().size() << "-digit (" << bits << "-bit) composite...\n";
        }
        d = layer3a_w210_siqs(m, 0U, 1U, verbose);
        if (d.is_one()) {
            for (auto [boost, m_ovr] : std::array<std::pair<u32, u32>, 3>{{{2U, 1U}, {2U, 3U}, {3U, 7U}}}) {
                d = layer3a_w210_siqs(m, m_ovr, boost, verbose);
                if (d > BigInt(1) && d < m) break;
            }
        }
        if (d > BigInt(1) && d < m) {
            if (verbose) std::cout << "  [Layer 3A - W210-SIQS + Block Lanczos] Split found (" << d.bit_length() << " bits)\n";
            worklist.emplace_back(m / d, mult);
            worklist.emplace_back(std::move(d), mult);
            continue;
        }

        throw std::runtime_error("Factorization budget exhausted on composite: " + m.to_string());
    }

    BigInt check(1);
    for (const auto& [p, e] : prime_factors) {
        for (u32 i = 0; i < e; ++i) check *= p;
    }
    assert(check == n);
    return prime_factors;
}

// =============================================================================
// 12. پارس عبارات ریاضی (+، -، *، ^) و رابط خط فرمان تعاملی / بنچمارک
// =============================================================================

BigInt parse_big_expr(std::string_view raw) {
    std::string s;
    for (char ch : raw) {
        if (ch != ' ' && ch != '_' && ch != ',') s.push_back(ch);
    }
    if (s.empty()) throw std::invalid_argument("Empty input.");

    std::vector<std::string> tokens;
    size_t i = 0;
    while (i < s.size()) {
        char ch = s[i];
        if (std::isdigit(static_cast<unsigned char>(ch))) {
            size_t j = i;
            while (j < s.size() && std::isdigit(static_cast<unsigned char>(s[j]))) ++j;
            tokens.push_back(s.substr(i, j - i));
            i = j;
        } else if (ch == '+' || ch == '-' || ch == '*' || ch == '^' || ch == '(' || ch == ')') {
            tokens.emplace_back(1, ch);
            ++i;
        } else {
            throw std::invalid_argument(std::string("Invalid character: ") + ch);
        }
    }

    size_t pos = 0;
    auto parse_expr = [&](auto& self_expr) -> BigInt {
        auto parse_term = [&](auto& self_term) -> BigInt {
            auto parse_pow = [&](auto& self_pow) -> BigInt {
                auto parse_atom = [&]() -> BigInt {
                    if (pos >= tokens.size()) throw std::invalid_argument("Incomplete expression");
                    const std::string& tok = tokens[pos];
                    if (tok == "(") {
                        ++pos;
                        BigInt val = self_expr(self_expr);
                        if (pos >= tokens.size() || tokens[pos] != ")") {
                            throw std::invalid_argument("Unclosed parenthesis");
                        }
                        ++pos;
                        return val;
                    }
                    if (std::isdigit(static_cast<unsigned char>(tok[0]))) {
                        ++pos;
                        return BigInt::from_string(tok);
                    }
                    throw std::invalid_argument("Unexpected token: " + tok);
                };

                BigInt base = parse_atom();
                if (pos < tokens.size() && tokens[pos] == "^") {
                    ++pos;
                    BigInt exp_b = self_pow(self_pow);
                    if (exp_b.limbs.size() > 1 || exp_b.low_u64() > 100000ULL) {
                        throw std::overflow_error("Exponent too large");
                    }
                    u32 exp = static_cast<u32>(exp_b.low_u64());
                    BigInt res(1);
                    BigInt b = base;
                    while (exp > 0U) {
                        if (exp & 1U) res *= b;
                        b *= b;
                        exp >>= 1;
                    }
                    return res;
                }
                return base;
            };

            BigInt val = parse_pow(parse_pow);
            while (pos < tokens.size() && tokens[pos] == "*") {
                ++pos;
                val *= parse_pow(parse_pow);
            }
            return val;
        };

        BigInt val = parse_term(parse_term);
        while (pos < tokens.size() && (tokens[pos] == "+" || tokens[pos] == "-")) {
            bool is_add = (tokens[pos] == "+");
            ++pos;
            BigInt rhs = parse_term(parse_term);
            if (is_add) val += rhs;
            else {
                if (val < rhs) throw std::invalid_argument("Result must be positive");
                val -= rhs;
            }
        }
        return val;
    };

    BigInt res = parse_expr(parse_expr);
    if (pos != tokens.size()) throw std::invalid_argument("Invalid expression syntax");
    return res;
}

void factor_and_print(const BigInt& n, bool verbose) {
    const std::string n_str = n.to_string();
    std::cout << "\nFactoring N = " << n_str
              << "  (" << n_str.size() << " digits | " << n.bit_length() << " bits)...\n";

    const auto t0 = std::chrono::steady_clock::now();
    const auto factors = H_Factor_Ultra(n, verbose);
    const auto t1 = std::chrono::steady_clock::now();
    const double dt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::cout << "--------------------------------------------------------------------\n";
    if (factors.size() == 1 && factors.begin()->second == 1U) {
        std::cout << "Result : " << n_str << " is PRIME.\n";
    } else {
        std::cout << "Result : " << n_str << " = ";
        bool first = true;
        for (const auto& [p, e] : factors) {
            if (!first) std::cout << " * ";
            first = false;
            std::cout << p.to_string();
            if (e > 1U) std::cout << "^" << e;
        }
        std::cout << "\n";
    }
    std::cout << "Time   : " << std::fixed << std::setprecision(3) << dt_ms
              << " ms  |  Verification: OK\n"
              << "--------------------------------------------------------------------\n";
}

int run_benchmark_suite(bool include_80d = false) {
    std::vector<std::pair<std::string, std::string>> suite = {
        {"Layer 1B (Close 41-digit semiprime)", "(10^20 + 39) * (10^20 + 129)"},
        {"Layer 1C (Mersenne M_67 - 21 digits)", "2^67 - 1"},
        {"Layer 2  (Fermat F_7 - 39 digits)", "2^128 + 1"},
        {"Layer 3A (Balanced 50-digit semiprime)", "1000000000000000000000007 * 1000000000000000000000043"},
        {"Layer 3A (Balanced 66-digit semiprime)", "100000000000000000000000000000057 * 100000000000000000000000000000099"},
    };
    if (include_80d) {
        suite.emplace_back(
            "Layer 3A + Block Lanczos (Balanced 80-digit semiprime)",
            "(10^39 + 7) * (10^39 + 193)"
        );
    }

    for (const auto& [label, expr] : suite) {
        std::cout << "\n>>> Test: " << label << "\n";
        BigInt n = parse_big_expr(expr);
        factor_and_print(n, true);
    }
    return 0;
}

int main(int argc, char* argv[]) {
    int num_threads = 1;
#ifdef _OPENMP
    num_threads = omp_get_max_threads();
#endif

    if (argc > 1) {
        for (int i = 1; i < argc; ++i) {
            std::string_view arg(argv[i]);
            if (arg == "--threads") {
                if (i + 1 >= argc) {
                    std::cerr << "Error: --threads requires an integer.\n";
                    return 1;
                }
                int t = std::stoi(argv[++i]);
                if (t >= 1) {
                    num_threads = t;
#ifdef _OPENMP
                    omp_set_num_threads(num_threads);
#endif
                }
                continue;
            }
            if (arg == "--test") {
                std::cout << "Running benchmark suite on " << num_threads << " OpenMP thread(s)...\n";
                return run_benchmark_suite(false);
            }
            if (arg == "--test80") {
                std::cout << "Running full benchmark suite (up to 80 digits) on "
                          << num_threads << " OpenMP thread(s)...\n";
                return run_benchmark_suite(true);
            }
            try {
                BigInt n = parse_big_expr(arg);
                if (n < BigInt(2)) {
                    std::cerr << "Error: N must be >= 2.\n";
                    return 1;
                }
                factor_and_print(n, true);
            } catch (const std::exception& ex) {
                std::cerr << "Error: " << ex.what() << "\n";
                return 1;
            }
        }
        return 0;
    }

    std::cout << "====================================================================\n"
              << "  H_Factor_Ultra(N) - Parallel C++17 Integer Factorization Engine\n"
              << "  Layers: 0 (BPSW) | 1 (W210, Lehman, Rho) | 2 (p±1, ECM)\n"
              << "          3A (W210-SIQS + DLP + 64-bit Block Lanczos over F_2)\n"
              << "  Active OpenMP Threads: " << num_threads << "\n"
              << "  Enter an integer or expression (e.g. 2^128+1, p*q), 'test', 'test80', or 'exit':\n"
              << "====================================================================\n";

    std::string line;
    while (true) {
        std::cout << "\nEnter N to factor: ";
        if (!std::getline(std::cin, line)) break;

        size_t l = 0, r = line.size();
        while (l < r && std::isspace(static_cast<unsigned char>(line[l]))) ++l;
        while (r > l && std::isspace(static_cast<unsigned char>(line[r - 1]))) --r;
        std::string_view trimmed(line.data() + l, r - l);

        if (trimmed.empty() || trimmed == "exit" || trimmed == "quit" || trimmed == "q") {
            std::cout << "Exiting.\n";
            break;
        }
        if (trimmed == "test" || trimmed == "--test") {
            run_benchmark_suite(false);
            continue;
        }
        if (trimmed == "test80" || trimmed == "--test80") {
            run_benchmark_suite(true);
            continue;
        }

        try {
            BigInt n = parse_big_expr(trimmed);
            if (n < BigInt(2)) {
                std::cout << "Input must be an integer >= 2.\n";
                continue;
            }
            factor_and_print(n, true);
        } catch (const std::exception& ex) {
            std::cout << "Input error: " << ex.what() << "\n";
        }
    }
    return 0;
}