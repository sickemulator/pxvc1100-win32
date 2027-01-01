#include "../include/pxvc_qkv_batch.hpp"
#include <cstdio>
#include <cstdlib>
#include <vector>

struct FakeNode {
    int op;
    void* src0;
    void* src1;
    void* src1_root;
    void* data;
    uint32_t cols;
    uint32_t rows;
    bool on_spurs;
    bool is_mul_mat;
    bool is_view;
    bool is_bypass;
};

static auto make_getter(const std::vector<FakeNode>& g) {
    return [&g](int idx) -> pxvc::QkvNodeView {
        const auto& n = g[idx];
        return pxvc::QkvNodeView{
            n.op, n.src0, n.src1, n.src1_root ? n.src1_root : n.src1,
            n.data, n.data, n.cols, n.rows, n.on_spurs, n.is_mul_mat, n.is_view, n.is_bypass
        };
    };
}

int main() {
    float bufX[896]{}, bufQ[896]{}, bufK[128]{}, bufV[128]{}, bufBq[896]{}, bufBk[128]{}, bufBv[128]{}, bufOther[896]{};
    int wq = 1, wk = 2, wv = 3, wother = 4;

    std::vector<FakeNode> g1 = {
        {1, &wq, bufX, bufX, bufQ, 896, 896, true,  true,  false, false},
        {0, bufQ, nullptr, nullptr, bufQ, 0, 0, false, false, true,  true},
        {2, bufQ, bufBq, bufBq, bufQ, 0, 0, false, false, false, true},
        {3, bufQ, nullptr, nullptr, bufQ, 0, 0, false, false, false, true},
        {1, &wk, bufX, bufX, bufK, 896, 128, true,  true,  false, false},
        {0, bufK, nullptr, nullptr, bufK, 0, 0, false, false, true,  true},
        {2, bufK, bufBk, bufBk, bufK, 0, 0, false, false, false, true},
        {3, bufK, nullptr, nullptr, bufK, 0, 0, false, false, false, true},
        {1, &wv, bufX, bufX, bufV, 896, 128, true,  true,  false, false},
        {2, bufV, bufBv, bufBv, bufV, 0, 0, false, false, false, true},
    };

    std::vector<uint8_t> done(g1.size(), 0);
    auto picked = pxvc::find_qkv_batch_indices(0, int(g1.size()), done, true, 24, 4, make_getter(g1));
    if (picked.size() != 3 || picked[0] != 0 || picked[1] != 4 || picked[2] != 8) {
        std::fprintf(stderr, "FAIL test 1: expected {0,4,8}, got size=%zu\n", picked.size());
        return 1;
    }

    int mulMatExecs = 0, bypassExecs = 0, batchCalls = 0;
    for (int i = 0; i < int(g1.size()); ++i) {
        if (done[i]) continue;
        if (g1[i].is_mul_mat) {
            auto b = pxvc::find_qkv_batch_indices(i, int(g1.size()), done, true, 24, 4, make_getter(g1));
            if (b.size() >= 2) {
                ++batchCalls;
                for (int idx : b) { done[idx] = 1; ++mulMatExecs; }
            } else {
                done[i] = 1; ++mulMatExecs;
            }
        } else {
            ++bypassExecs;
        }
    }
    if (batchCalls != 1 || mulMatExecs != 3 || bypassExecs != 7) {
        std::fprintf(stderr, "FAIL test 2: batchCalls=%d mulMatExecs=%d bypassExecs=%d\n", batchCalls, mulMatExecs, bypassExecs);
        return 1;
    }

    std::fill(done.begin(), done.end(), 0);
    auto pNoLook = pxvc::find_qkv_batch_indices(0, int(g1.size()), done, false, 24, 4, make_getter(g1));
    if (pNoLook.size() != 1 || pNoLook[0] != 0) {
        std::fprintf(stderr, "FAIL test 3: expected solo Q when lookahead disabled\n");
        return 1;
    }

    std::vector<FakeNode> gMut = {
        {1, &wq, bufX, bufX, bufQ, 896, 896, true, true, false, false},
        {2, bufX, bufOther, bufOther, bufX, 0, 0, false, false, false, true},
        {1, &wk, bufX, bufX, bufK, 896, 128, true, true, false, false},
        {1, &wv, bufX, bufX, bufV, 896, 128, true, true, false, false},
    };
    std::vector<uint8_t> doneMut(gMut.size(), 0);
    auto pMut = pxvc::find_qkv_batch_indices(0, int(gMut.size()), doneMut, true, 24, 4, make_getter(gMut));
    if (pMut.size() != 1) {
        std::fprintf(stderr, "FAIL test 4: expected safe fallback to 1 op when src1 mutated, got %zu\n", pMut.size());
        return 1;
    }

    std::vector<FakeNode> gAlias = {
        {1, &wq, bufX, bufX, bufQ, 896, 896, true, true, false, false},
        {1, &wk, bufX, bufX, bufQ, 896, 128, true, true, false, false},
    };
    std::vector<uint8_t> doneAlias(gAlias.size(), 0);
    auto pAlias = pxvc::find_qkv_batch_indices(0, int(gAlias.size()), doneAlias, true, 24, 4, make_getter(gAlias));
    if (pAlias.size() != 1) {
        std::fprintf(stderr, "FAIL test 5: expected output aliasing rejection, got %zu\n", pAlias.size());
        return 1;
    }

    std::vector<FakeNode> gInter = {
        {1, &wq, bufX, bufX, bufQ, 896, 896, true, true, false, false},
        {1, &wother, bufOther, bufOther, bufOther, 896, 896, true, true, false, false},
        {1, &wk, bufX, bufX, bufK, 896, 128, true, true, false, false},
        {1, &wv, bufX, bufX, bufV, 896, 128, true, true, false, false},
    };
    std::vector<uint8_t> doneInter(gInter.size(), 0);
    auto pInter = pxvc::find_qkv_batch_indices(0, int(gInter.size()), doneInter, true, 24, 4, make_getter(gInter));
    if (pInter.size() != 3 || pInter[0] != 0 || pInter[1] != 2 || pInter[2] != 3) {
        std::fprintf(stderr, "FAIL test 6: expected {0,2,3} across independent op, got %zu\n", pInter.size());
        return 1;
    }

    // 7. Execution-order & numerical bias check: Q, ADD(bq), K, ADD(bk), V, ADD(bv) and Q, K, V
    {
        float xIn[32], qOut[32]{}, kOut[32]{}, vOut[32]{}, bq[32], bk[32], bv[32];
        for (int j = 0; j < 32; ++j) { xIn[j] = 1.0f; bq[j] = 0.5f; bk[j] = -0.25f; bv[j] = 2.0f; }
        std::vector<FakeNode> gSeq = {
            {1, &wq, xIn, xIn, qOut, 32, 32, true,  true,  false, false}, // 0: Q
            {2, qOut, bq, bq, qOut, 0, 0, false, false, false, true},     // 1: ADD(Q, bq)
            {1, &wk, xIn, xIn, kOut, 32, 32, true,  true,  false, false}, // 2: K
            {2, kOut, bk, bk, kOut, 0, 0, false, false, false, true},     // 3: ADD(K, bk)
            {1, &wv, xIn, xIn, vOut, 32, 32, true,  true,  false, false}, // 4: V
            {2, vOut, bv, bv, vOut, 0, 0, false, false, false, true},     // 5: ADD(V, bv)
        };
        std::vector<uint8_t> dSeq(gSeq.size(), 0);
        int batches = 0;
        for (int i = 0; i < int(gSeq.size()); ++i) {
            if (dSeq[i]) continue;
            if (gSeq[i].is_mul_mat) {
                auto b = pxvc::find_qkv_batch_indices(i, int(gSeq.size()), dSeq, true, 24, 4, make_getter(gSeq));
                if (b.size() != 3) { std::fprintf(stderr, "FAIL test 7a: expected 3-op batch, got %zu\n", b.size()); return 1; }
                ++batches;
                for (int idx : b) {
                    float* dst = static_cast<float*>(gSeq[idx].data);
                    float val = (idx == 0) ? 10.0f : (idx == 2 ? 20.0f : 30.0f);
                    for (int j = 0; j < 32; ++j) dst[j] = val;
                    dSeq[idx] = 1;
                }
            } else {
                float* a = static_cast<float*>(gSeq[i].src0);
                const float* b = static_cast<const float*>(gSeq[i].src1);
                float* dst = static_cast<float*>(gSeq[i].data);
                for (int j = 0; j < 32; ++j) dst[j] = a[j] + b[j];
            }
        }
        if (batches != 1 || qOut[0] != 10.5f || kOut[0] != 19.75f || vOut[0] != 32.0f) {
            std::fprintf(stderr, "FAIL test 7a values: batches=%d q=%g k=%g v=%g\n", batches, qOut[0], kOut[0], vOut[0]);
            return 1;
        }

        // Uninterleaved Q, K, V -> also one 3-op batch
        std::vector<FakeNode> gFlat = {
            {1, &wq, xIn, xIn, qOut, 32, 32, true, true, false, false},
            {1, &wk, xIn, xIn, kOut, 32, 32, true, true, false, false},
            {1, &wv, xIn, xIn, vOut, 32, 32, true, true, false, false},
        };
        std::vector<uint8_t> dFlat(gFlat.size(), 0);
        auto bFlat = pxvc::find_qkv_batch_indices(0, int(gFlat.size()), dFlat, true, 24, 4, make_getter(gFlat));
        if (bFlat.size() != 3) { std::fprintf(stderr, "FAIL test 7b: expected 3-op flat batch, got %zu\n", bFlat.size()); return 1; }
    }

    std::printf("test_qkv_batch: all 7 Q/K/V lookahead & dependency guards PASS\n");
    return 0;
}
