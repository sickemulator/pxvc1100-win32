#pragma once
#include <cstdint>
#include <cstring>
typedef unsigned char vec_uchar16 __attribute__((vector_size(16)));
typedef unsigned int  vec_uint4   __attribute__((vector_size(16)));
typedef int           vec_int4    __attribute__((vector_size(16)));
typedef float         vec_float4  __attribute__((vector_size(16)));
namespace mk {
inline uint32_t sw(uint32_t v) { return __builtin_bswap32(v); }
template <class V> inline uint32_t gw(const V& v, int i) { uint32_t w; std::memcpy(&w, (const char*)&v + 4 * i, 4); return sw(w); }
template <class V> inline void pw(V& v, int i, uint32_t w) { w = sw(w); std::memcpy((char*)&v + 4 * i, &w, 4); }
inline float f(uint32_t w) { float x; std::memcpy(&x, &w, 4); return x; }
inline uint32_t u(float x) { uint32_t w; std::memcpy(&w, &x, 4); return w; }
}
inline vec_uchar16 spu_splats(unsigned char c) { vec_uchar16 r; for (int i = 0; i < 16; ++i) r[i] = c; return r; }
inline vec_uint4 spu_splats(unsigned int x) { vec_uint4 r; for (int i = 0; i < 4; ++i) mk::pw(r, i, x); return r; }
inline vec_float4 spu_splats(float x) { vec_float4 r; for (int i = 0; i < 4; ++i) mk::pw(r, i, mk::u(x)); return r; }
inline vec_uchar16 spu_and(vec_uchar16 a, vec_uchar16 b) { return a & b; }
inline vec_uint4 spu_and(vec_uint4 a, vec_uint4 b) { return a & b; }
inline vec_uint4 spu_sl(vec_uint4 a, unsigned int n) { vec_uint4 r; for (int i = 0; i < 4; ++i) mk::pw(r, i, mk::gw(a, i) << n); return r; }
inline vec_uint4 spu_rlmask(vec_uint4 a, int n) { vec_uint4 r; for (int i = 0; i < 4; ++i) mk::pw(r, i, mk::gw(a, i) >> (-n)); return r; }
inline vec_uchar16 spu_shuffle(vec_uchar16 a, vec_uchar16 b, vec_uchar16 p) {
    unsigned char cat[32]; std::memcpy(cat, &a, 16); std::memcpy(cat + 16, &b, 16); vec_uchar16 r;
    for (int i = 0; i < 16; ++i) { unsigned c = p[i]; r[i] = (c & 0xC0) == 0x80 ? 0 : (c & 0xE0) == 0xC0 ? 0xFF : (c & 0xE0) == 0xE0 ? 0x80 : cat[c & 31]; }
    return r;
}
inline vec_float4 spu_convtf(vec_uint4 a, int s) { vec_float4 r; for (int i = 0; i < 4; ++i) mk::pw(r, i, mk::u((float)mk::gw(a, i) / (float)(1ULL << s))); return r; }
inline vec_float4 spu_convtf(vec_int4 a, int s) { vec_float4 r; for (int i = 0; i < 4; ++i) mk::pw(r, i, mk::u((float)(int32_t)mk::gw(a, i) / (float)(1ULL << s))); return r; }
inline vec_float4 spu_add(vec_float4 a, vec_float4 b) { vec_float4 r; for (int i = 0; i < 4; ++i) mk::pw(r, i, mk::u(mk::f(mk::gw(a, i)) + mk::f(mk::gw(b, i)))); return r; }
inline vec_float4 spu_mul(vec_float4 a, vec_float4 b) { vec_float4 r; for (int i = 0; i < 4; ++i) mk::pw(r, i, mk::u(mk::f(mk::gw(a, i)) * mk::f(mk::gw(b, i)))); return r; }
inline vec_float4 spu_madd(vec_float4 a, vec_float4 b, vec_float4 c) { vec_float4 r; for (int i = 0; i < 4; ++i) mk::pw(r, i, mk::u(mk::f(mk::gw(a, i)) * mk::f(mk::gw(b, i)) + mk::f(mk::gw(c, i)))); return r; }
inline vec_float4 spu_nmsub(vec_float4 a, vec_float4 b, vec_float4 c) { vec_float4 r; for (int i = 0; i < 4; ++i) mk::pw(r, i, mk::u(mk::f(mk::gw(c, i)) - mk::f(mk::gw(a, i)) * mk::f(mk::gw(b, i)))); return r; }
inline float spu_extract(vec_float4 a, int i) { return mk::f(mk::gw(a, i)); }
inline vec_uchar16 spu_or(vec_uchar16 a, vec_uchar16 b) { return a | b; }
inline vec_uchar16 spu_cmpeq(vec_uchar16 a, vec_uchar16 b) { vec_uchar16 r; for (int i = 0; i < 16; ++i) r[i] = (a[i] == b[i]) ? 0xFFu : 0x00u; return r; }
inline vec_float4 spu_make_f4(float a, float b, float c, float d) { vec_float4 r; mk::pw(r,0,mk::u(a)); mk::pw(r,1,mk::u(b)); mk::pw(r,2,mk::u(c)); mk::pw(r,3,mk::u(d)); return r; }
