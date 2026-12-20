#pragma once

// Self-contained RFC 8032 Ed25519 + FIPS 180-4 SHA-512 (derived from public-domain TweetNaCl)
// Used for offline asymmetric license key verification in Smartass VST Demo
// and offline key generation in Tools/SmartassKeygen.cpp.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace aiautopan::ed25519
{

namespace detail
{

inline constexpr uint64_t kSha512K[80] = {
    0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL,
    0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL,
    0xd807aa98a3030242ULL, 0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
    0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL, 0xc19bf174cf692694ULL,
    0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, 0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
    0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
    0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL,
    0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL, 0x06ca6351e003826fULL, 0x142929670a0e6e70ULL,
    0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
    0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
    0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, 0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL,
    0xd192e819d6ef5218ULL, 0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
    0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL,
    0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, 0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL,
    0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
    0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL,
    0xca273eceea26619cULL, 0xd186b8c721c0c207ULL, 0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL,
    0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
    0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL, 0x431d67c49c100d4cULL,
    0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL
};

inline uint64_t rotr64(uint64_t x, int c) noexcept
{
    return (x >> c) | (x << (64 - c));
}

inline uint64_t loadBe64(const uint8_t* x) noexcept
{
    return (static_cast<uint64_t>(x[0]) << 56) |
           (static_cast<uint64_t>(x[1]) << 48) |
           (static_cast<uint64_t>(x[2]) << 40) |
           (static_cast<uint64_t>(x[3]) << 32) |
           (static_cast<uint64_t>(x[4]) << 24) |
           (static_cast<uint64_t>(x[5]) << 16) |
           (static_cast<uint64_t>(x[6]) << 8)  |
           static_cast<uint64_t>(x[7]);
}

inline void storeBe64(uint8_t* dst, uint64_t u) noexcept
{
    for (int i = 7; i >= 0; --i)
    {
        dst[i] = static_cast<uint8_t>(u & 0xFFU);
        u >>= 8;
    }
}

inline void sha512Blocks(std::array<uint64_t, 8>& state, const uint8_t* in, size_t nbytes) noexcept
{
    while (nbytes >= 128)
    {
        uint64_t w[80];
        for (int i = 0; i < 16; ++i)
            w[i] = loadBe64(in + 8 * i);
        for (int i = 16; i < 80; ++i)
        {
            const uint64_t s0 = rotr64(w[i - 15], 1) ^ rotr64(w[i - 15], 8) ^ (w[i - 15] >> 7);
            const uint64_t s1 = rotr64(w[i - 2], 19) ^ rotr64(w[i - 2], 61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint64_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint64_t e = state[4], f = state[5], g = state[6], h = state[7];

        for (int i = 0; i < 80; ++i)
        {
            const uint64_t S1 = rotr64(e, 14) ^ rotr64(e, 18) ^ rotr64(e, 41);
            const uint64_t ch = (e & f) ^ ((~e) & g);
            const uint64_t temp1 = h + S1 + ch + kSha512K[i] + w[i];
            const uint64_t S0 = rotr64(a, 28) ^ rotr64(a, 34) ^ rotr64(a, 39);
            const uint64_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint64_t temp2 = S0 + maj;

            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }

        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;

        in += 128;
        nbytes -= 128;
    }
}

inline void sha512(uint8_t out[64], const uint8_t* m, size_t n) noexcept
{
    std::array<uint64_t, 8> state = {
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
        0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
        0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL
    };

    const size_t fullBytes = (n / 128) * 128;
    if (fullBytes > 0)
        sha512Blocks(state, m, fullBytes);

    uint8_t pad[256] {};
    const size_t rem = n - fullBytes;
    if (rem > 0)
        std::memcpy(pad, m + fullBytes, rem);
    pad[rem] = 0x80U;

    const size_t padLen = (rem < 112) ? 128 : 256;
    storeBe64(pad + padLen - 8, static_cast<uint64_t>(n) * 8ULL);
    sha512Blocks(state, pad, padLen);

    for (int i = 0; i < 8; ++i)
        storeBe64(out + 8 * i, state[static_cast<size_t>(i)]);
}

using gf = std::array<int64_t, 16>;

inline constexpr gf kGf0 = { 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0 };
inline constexpr gf kGf1 = { 1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0 };
inline constexpr gf kD   = { 0x78a3, 0x1359, 0x4dca, 0x75eb, 0xd8ab, 0x4141, 0x0a4d, 0x0070,
                             0xe898, 0x7779, 0x4079, 0x8cc7, 0xfe73, 0x2b6f, 0x6cee, 0x5203 };
inline constexpr gf kD2  = { 0xf159, 0x26b2, 0x9b94, 0xebd6, 0xb156, 0x8283, 0x149a, 0x00e0,
                             0xd130, 0xeef3, 0x80f2, 0x198e, 0xfce7, 0x56df, 0xd9dc, 0x2406 };
inline constexpr gf kX   = { 0xd51a, 0x8f25, 0x2d60, 0xc956, 0xa7b2, 0x9525, 0xc760, 0x692c,
                             0xdc5c, 0xfdd6, 0xe231, 0xc0a4, 0x53fe, 0xcd6e, 0x36d3, 0x2169 };
inline constexpr gf kY   = { 0x6658, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666,
                             0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666 };
inline constexpr gf kI   = { 0xa0b0, 0x4a0e, 0x1b27, 0xc4ee, 0xe478, 0xad2f, 0x1806, 0x2f43,
                             0xd7a7, 0x3dfb, 0x0099, 0x2b4d, 0xdf0b, 0x4fc1, 0x2480, 0x2b83 };

inline constexpr uint64_t kL[32] = {
    0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58,
    0xd6, 0x9c, 0xf7, 0xa2, 0xde, 0xf9, 0xde, 0x14,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x10
};

inline void car25519(gf& o) noexcept
{
    for (int i = 0; i < 16; ++i)
    {
        o[static_cast<size_t>(i)] += (1LL << 16);
        const int64_t c = o[static_cast<size_t>(i)] >> 16;
        o[static_cast<size_t>((i + 1) * (i < 15))] += c - 1 + 37 * (c - 1) * (i == 15);
        o[static_cast<size_t>(i)] -= (c << 16);
    }
}

inline void sel25519(gf& p, gf& q, int b) noexcept
{
    const int64_t c = ~(static_cast<int64_t>(b) - 1);
    for (size_t i = 0; i < 16; ++i)
    {
        const int64_t t = c & (p[i] ^ q[i]);
        p[i] ^= t;
        q[i] ^= t;
    }
}

inline void pack25519(uint8_t o[32], const gf& n) noexcept
{
    gf m {}, t = n;
    car25519(t);
    car25519(t);
    car25519(t);
    for (int j = 0; j < 2; ++j)
    {
        m[0] = t[0] - 0xffed;
        for (size_t i = 1; i < 15; ++i)
        {
            m[i] = t[i] - 0xffff - ((m[i - 1] >> 16) & 1);
            m[i - 1] &= 0xffff;
        }
        m[15] = t[15] - 0x7fff - ((m[14] >> 16) & 1);
        const int b = static_cast<int>((m[15] >> 16) & 1);
        m[14] &= 0xffff;
        sel25519(t, m, 1 - b);
    }
    for (size_t i = 0; i < 16; ++i)
    {
        o[2 * i]     = static_cast<uint8_t>(t[i] & 0xff);
        o[2 * i + 1] = static_cast<uint8_t>(t[i] >> 8);
    }
}

inline int neq25519(const gf& a, const gf& b) noexcept
{
    uint8_t c[32], d[32];
    pack25519(c, a);
    pack25519(d, b);
    uint32_t diff = 0;
    for (int i = 0; i < 32; ++i)
        diff |= static_cast<uint32_t>(c[i] ^ d[i]);
    return (diff != 0) ? 1 : 0;
}

inline uint8_t par25519(const gf& a) noexcept
{
    uint8_t d[32];
    pack25519(d, a);
    return static_cast<uint8_t>(d[0] & 1U);
}

inline void unpack25519(gf& o, const uint8_t n[32]) noexcept
{
    for (size_t i = 0; i < 16; ++i)
        o[i] = static_cast<int64_t>(n[2 * i]) + (static_cast<int64_t>(n[2 * i + 1]) << 8);
    o[15] &= 0x7fff;
}

inline void A(gf& o, const gf& a, const gf& b) noexcept
{
    for (size_t i = 0; i < 16; ++i) o[i] = a[i] + b[i];
}

inline void Z(gf& o, const gf& a, const gf& b) noexcept
{
    for (size_t i = 0; i < 16; ++i) o[i] = a[i] - b[i];
}

inline void M(gf& o, const gf& a, const gf& b) noexcept
{
    int64_t t[31] {};
    for (size_t i = 0; i < 16; ++i)
        for (size_t j = 0; j < 16; ++j)
            t[i + j] += a[i] * b[j];
    for (size_t i = 0; i < 15; ++i)
        t[i] += 38 * t[i + 16];
    for (size_t i = 0; i < 16; ++i)
        o[i] = t[i];
    car25519(o);
    car25519(o);
}

inline void S(gf& o, const gf& a) noexcept { M(o, a, a); }

inline void inv25519(gf& o, const gf& i) noexcept
{
    gf c = i;
    for (int a = 253; a >= 0; --a)
    {
        S(c, c);
        if (a != 2 && a != 4)
            M(c, c, i);
    }
    o = c;
}

inline void pow2523(gf& o, const gf& i) noexcept
{
    gf c = i;
    for (int a = 250; a >= 0; --a)
    {
        S(c, c);
        if (a != 1)
            M(c, c, i);
    }
    o = c;
}

inline void add(std::array<gf, 4>& p, const std::array<gf, 4>& q) noexcept
{
    gf a, b, c, d, t, e, f, g, h;
    Z(a, p[1], p[0]);
    Z(t, q[1], q[0]);
    M(a, a, t);
    A(b, p[0], p[1]);
    A(t, q[0], q[1]);
    M(b, b, t);
    M(c, p[3], q[3]);
    M(c, c, kD2);
    M(d, p[2], q[2]);
    A(d, d, d);
    Z(e, b, a);
    Z(f, d, c);
    A(g, d, c);
    A(h, b, a);

    M(p[0], e, f);
    M(p[1], h, g);
    M(p[2], g, f);
    M(p[3], e, h);
}

inline void cswap(std::array<gf, 4>& p, std::array<gf, 4>& q, uint8_t b) noexcept
{
    for (size_t i = 0; i < 4; ++i)
        sel25519(p[i], q[i], static_cast<int>(b));
}

inline void pack(uint8_t r[32], const std::array<gf, 4>& p) noexcept
{
    gf tx, ty, zi;
    inv25519(zi, p[2]);
    M(tx, p[0], zi);
    M(ty, p[1], zi);
    pack25519(r, ty);
    r[31] ^= static_cast<uint8_t>(par25519(tx) << 7);
}

inline void scalarmult(std::array<gf, 4>& p, std::array<gf, 4>& q, const uint8_t s[32]) noexcept
{
    p[0] = kGf0;
    p[1] = kGf1;
    p[2] = kGf1;
    p[3] = kGf0;
    for (int i = 255; i >= 0; --i)
    {
        const uint8_t b = static_cast<uint8_t>((s[i / 8] >> (i & 7)) & 1U);
        cswap(p, q, b);
        add(q, p);
        add(p, p);
        cswap(p, q, b);
    }
}

inline void scalarbase(std::array<gf, 4>& p, const uint8_t s[32]) noexcept
{
    std::array<gf, 4> q;
    q[0] = kX;
    q[1] = kY;
    q[2] = kGf1;
    M(q[3], kX, kY);
    scalarmult(p, q, s);
}

inline void modL(uint8_t r[32], int64_t x[64]) noexcept
{
    for (int i = 63; i >= 32; --i)
    {
        int64_t carry = 0;
        int j = i - 32;
        const int k = i - 12;
        for (; j < k; ++j)
        {
            x[j] += carry - 16 * x[i] * static_cast<int64_t>(kL[j - (i - 32)]);
            carry = (x[j] + 128) >> 8;
            x[j] -= carry * 256;
        }
        x[j] += carry;
        x[i] = 0;
    }
    int64_t carry = 0;
    for (int j = 0; j < 32; ++j)
    {
        x[j] += carry - (x[31] >> 4) * static_cast<int64_t>(kL[j]);
        carry = x[j] >> 8;
        x[j] &= 255;
    }
    for (int j = 0; j < 32; ++j)
        x[j] -= carry * static_cast<int64_t>(kL[j]);
    for (int i = 0; i < 32; ++i)
    {
        x[i + 1] += x[i] >> 8;
        r[i] = static_cast<uint8_t>(x[i] & 255);
    }
}

inline void reduce(uint8_t r[64]) noexcept
{
    int64_t x[64] {};
    for (int i = 0; i < 64; ++i)
        x[i] = static_cast<int64_t>(r[i]);
    std::memset(r, 0, 64);
    modL(r, x);
}

inline int unpackneg(std::array<gf, 4>& r, const uint8_t p[32]) noexcept
{
    gf t, chk, num, den, den2, den4, den6;
    r[2] = kGf1;
    unpack25519(r[1], p);
    S(num, r[1]);
    M(den, num, kD);
    Z(num, num, r[2]);
    A(den, r[2], den);

    S(den2, den);
    S(den4, den2);
    M(den6, den4, den2);
    M(t, den6, num);
    M(t, t, den);

    pow2523(t, t);
    M(t, t, num);
    M(t, t, den);
    M(t, t, den);
    M(r[0], t, den);

    S(chk, r[0]);
    M(chk, chk, den);
    if (neq25519(chk, num))
        M(r[0], r[0], kI);

    S(chk, r[0]);
    M(chk, chk, den);
    if (neq25519(chk, num))
        return -1;

    if (par25519(r[0]) == (p[31] >> 7))
        Z(r[0], kGf0, r[0]);

    M(r[3], r[0], r[1]);
    return 0;
}

} // namespace detail

inline void keypairFromSeed(uint8_t publicKey[32], uint8_t secretKey[64], const uint8_t seed[32]) noexcept
{
    uint8_t d[64];
    detail::sha512(d, seed, 32);
    d[0] &= 248U;
    d[31] &= 127U;
    d[31] |= 64U;

    std::array<detail::gf, 4> p;
    detail::scalarbase(p, d);
    detail::pack(publicKey, p);

    std::memcpy(secretKey, seed, 32);
    std::memcpy(secretKey + 32, publicKey, 32);
}

inline void signDetached(uint8_t sig[64], const uint8_t* msg, size_t msgLen, const uint8_t secretKey[64]) noexcept
{
    uint8_t d[64], h[64], r[64];
    detail::sha512(d, secretKey, 32);
    d[0] &= 248U;
    d[31] &= 127U;
    d[31] |= 64U;

    std::vector<uint8_t> buf(32 + msgLen);
    std::memcpy(buf.data(), d + 32, 32);
    if (msgLen > 0)
        std::memcpy(buf.data() + 32, msg, msgLen);
    detail::sha512(r, buf.data(), buf.size());
    detail::reduce(r);

    std::array<detail::gf, 4> p;
    detail::scalarbase(p, r);
    detail::pack(sig, p);

    buf.resize(64 + msgLen);
    std::memcpy(buf.data(), sig, 32);
    std::memcpy(buf.data() + 32, secretKey + 32, 32);
    if (msgLen > 0)
        std::memcpy(buf.data() + 64, msg, msgLen);
    detail::sha512(h, buf.data(), buf.size());
    detail::reduce(h);

    int64_t x[64] {};
    for (int i = 0; i < 32; ++i)
        x[i] = static_cast<int64_t>(r[i]);
    for (int i = 0; i < 32; ++i)
        for (int j = 0; j < 32; ++j)
            x[i + j] += static_cast<int64_t>(h[i]) * static_cast<int64_t>(d[j]);

    detail::modL(sig + 32, x);
}

inline bool verifyDetached(const uint8_t sig[64], const uint8_t* msg, size_t msgLen, const uint8_t publicKey[32]) noexcept
{
    std::array<detail::gf, 4> p, q;
    if (detail::unpackneg(q, publicKey) != 0)
        return false;

    std::vector<uint8_t> buf(64 + msgLen);
    std::memcpy(buf.data(), sig, 32);
    std::memcpy(buf.data() + 32, publicKey, 32);
    if (msgLen > 0)
        std::memcpy(buf.data() + 64, msg, msgLen);

    uint8_t h[64];
    detail::sha512(h, buf.data(), buf.size());
    detail::reduce(h);
    detail::scalarmult(p, q, h);

    detail::scalarbase(q, sig + 32);
    detail::add(p, q);

    uint8_t t[32];
    detail::pack(t, p);

    uint32_t diff = 0;
    for (int i = 0; i < 32; ++i)
        diff |= static_cast<uint32_t>(sig[i] ^ t[i]);
    return diff == 0;
}

} // namespace aiautopan::ed25519
