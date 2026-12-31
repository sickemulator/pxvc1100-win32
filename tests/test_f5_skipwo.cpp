#include "f5_plan.h"
#include <vector>
#include <cmath>
#include <cstdio>
#include <random>
using V = std::vector<float>;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)
static V mm(const V& W, const V& x, int rows, int cols) { V y(rows); for (int r = 0; r < rows; ++r) { double a = 0; for (int c = 0; c < cols; ++c) a += W[r * cols + c] * x[c]; y[r] = float(a); } return y; }
static V rms(const V& x, const V& g) { double ss = 0; for (float v : x) ss += double(v) * v; float inv = 1.0f / std::sqrt(float(ss / x.size()) + 1e-5f); V o(x.size()); for (size_t i = 0; i < x.size(); ++i) o[i] = g[i] * (inv * x[i]); return o; }
static float silu(float v) { return v / (1.0f + std::exp(-v)); }
struct W { V wo, w1, w3, w2, g; };
static V ref(const W& w, const V& xres, const V& xattn, bool hasWo, int dim, int hid) {
    V r = xres; if (hasWo) { V a = mm(w.wo, xattn, dim, dim); for (int i = 0; i < dim; ++i) r[i] += a[i]; }
    V n = rms(r, w.g), g1 = mm(w.w1, n, hid, dim), g3 = mm(w.w3, n, hid, dim); V h(hid); for (int i = 0; i < hid; ++i) h[i] = silu(g1[i]) * g3[i];
    V d = mm(w.w2, h, dim, hid); for (int i = 0; i < dim; ++i) d[i] += r[i]; return d;
}
static V kernel(const W& w, const V& xres, const V& xattn, unsigned mode, int dim, int hid, int& barriers, int& xattn_fetches) {
    V scratchWo(dim), scratchH(hid), persist(dim); barriers = 0; xattn_fetches = 0; int dp = dim / 4, hp = hid / 4; V res[4];
    if (f5_run_wo(mode)) { ++xattn_fetches; for (int s = 0; s < 4; ++s) { V a = mm(w.wo, xattn, dim, dim); for (int r = 0; r < dp; ++r) scratchWo[s * dp + r] = a[s * dp + r]; } ++barriers; }
    for (int s = 0; s < 4; ++s) {
        res[s] = xres; V xl(dim); bool addwo = f5_run_wo(mode); double ss = 0;
        for (int j = 0; j < dim; ++j) { float v = addwo ? res[s][j] + scratchWo[j] : res[s][j]; res[s][j] = v; ss += double(v) * v; }
        float inv = 1.0f / std::sqrt(float(ss / dim) + 1e-5f); for (int j = 0; j < dim; ++j) xl[j] = w.g[j] * (inv * res[s][j]);
        V g1 = mm(w.w1, xl, hid, dim), g3 = mm(w.w3, xl, hid, dim); for (int r = 0; r < hp; ++r) { int i = s * hp + r; scratchH[i] = silu(g1[i]) * g3[i]; }
    }
    ++barriers;
    for (int s = 0; s < 4; ++s) { V d = mm(w.w2, scratchH, dim, hid); for (int r = 0; r < dp; ++r) persist[s * dp + r] = d[s * dp + r] + res[s][s * dp + r]; }
    ++barriers; return persist;
}
int main() {
    const int dim = 64, hid = 128; std::mt19937 rng(3); auto rnd = [&](size_t n, float sc) { V v(n); for (auto& a : v) a = (int(rng() % 2001) - 1000) / 1000.0f * sc; return v; };
    W w{ rnd(dim * dim, 0.2f), rnd(hid * dim, 0.2f), rnd(hid * dim, 0.2f), rnd(dim * hid, 0.2f), rnd(dim, 1.0f) }; V xres = rnd(dim, 1.0f), xattn = rnd(dim, 1.0f); int bar, fe; double worst = 0;
    for (unsigned mode : { F5_LAYER, F5_LAYER | F5_SKIPWO }) { bool hasWo = (mode & F5_SKIPWO) == 0; V got = kernel(w, xres, xattn, mode, dim, hid, bar, fe), want = ref(w, xres, xattn, hasWo, dim, hid); for (int i = 0; i < dim; ++i) worst = std::fmax(worst, std::fabs(got[i] - want[i])); CHECK(bar == (hasWo ? 3 : 2)); CHECK(fe == (hasWo ? 1 : 0)); }
    CHECK(worst < 1e-4);
    V a = kernel(w, xres, xattn, F5_LAYER, dim, hid, bar, fe), b = kernel(w, xres, xattn, F5_LAYER | F5_SKIPWO, dim, hid, bar, fe); double diff = 0; for (int i = 0; i < dim; ++i) diff += std::fabs(a[i] - b[i]); CHECK(diff > 1e-3);
    CHECK(f5_mode_ok(F5_LAYER) && f5_mode_ok(F5_LAYER | F5_SKIPWO) && f5_mode_ok(F5_LAYER | F5_NEXT) && f5_mode_ok(F5_NEXT | F5_COPYRES) && f5_mode_ok(F5_LAYER | F5_SKIPWO | F5_NEXT | F5_COPYRES));
    CHECK(f5_mode_ok(F5_LAYER | F5_SKIPWO | F5_RAWFFN) && f5_mode_ok(25u));
    CHECK(!f5_mode_ok(0) && !f5_mode_ok(F5_SKIPWO) && !f5_mode_ok(F5_RAWFFN) && !f5_mode_ok(F5_LAYER | F5_RAWFFN) && !f5_mode_ok(F5_RAWFFN | F5_NEXT) && !f5_mode_ok(F5_LAYER | 0x100) && !f5_mode_ok(F5_NEXT | F5_SKIPWO));
    CHECK(f5_run_wo(F5_LAYER) && !f5_run_wo(F5_LAYER | F5_SKIPWO) && !f5_run_wo(F5_NEXT));
    std::printf("test_f5_skipwo: worst=%.3g %s\n", worst, fails ? "FAIL" : "PASS"); return fails != 0;
}