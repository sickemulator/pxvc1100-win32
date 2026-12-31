#include "pxvc_quant_layout.hpp"
#include "pxvc_xdr_addr.hpp"
#include <cstdio>
#include <unordered_map>
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

int main() {
    const uint32_t types[] = { 2u, 20u, 12u, 14u, 23u, 13u, 8u };
    for (uint32_t tp : types) {
        const auto* f = pxvc::find_spurs_quant(tp, 1024u);
        CHECK(f != nullptr);
        uint32_t stride = f->row_stride(1024u);
        CHECK((stride & 127u) == 0u && size_t(stride) >= f->raw_row_bytes(1024u));
        CHECK(pxvc::find_spurs_quant(tp, 1024u + uint32_t(f->blockElems) - 1u) == nullptr);
    }
    for (uint32_t tp : { 2u, 20u }) {
        for (uint32_t cols : { 32u, 64u, 576u, 1024u }) {
            const auto* f = pxvc::find_spurs_quant(tp, cols);
            CHECK(f != nullptr && size_t(f->row_stride(cols)) >= f->raw_row_bytes(cols) && (f->row_stride(cols) & 127u) == 0u);
        }
    }
    CHECK(pxvc::find_spurs_quant(0u, 1024u) == nullptr && pxvc::find_spurs_quant(6u, 1024u) == nullptr && pxvc::find_spurs_quant(99u, 1024u) == nullptr);

    std::unordered_map<pxvc::TensorKey, int, pxvc::TensorKeyHash> m;
    m[pxvc::TensorKey{1u, 0u}] = 10; m[pxvc::TensorKey{2u, 0u}] = 20; m[pxvc::TensorKey{1u, 512u}] = 30;
    CHECK((m.size() == 3u && m[pxvc::TensorKey{1u, 0u}] == 10 && m[pxvc::TensorKey{2u, 0u}] == 20 && m[pxvc::TensorKey{1u, 512u}] == 30));

    uint32_t ea = 0u;
    CHECK(pxvc::resolve_xdr_ea(4096u, 0x10000000u, 512u, 1024u, ea) && ea == 0x10000200u);
    CHECK(pxvc::resolve_xdr_ea(4096u, 0x10000000u, 3072u, 1024u, ea) && ea == 0x10000C00u); // exact-fit span
    CHECK(pxvc::resolve_xdr_ea(4096u, 0x10000000u, 4096u, 0u, ea) && ea == 0x10001000u);    // empty span at end
    CHECK(!pxvc::resolve_xdr_ea(4096u, 0x10000000u, 4097u, 0u, ea));                          // offset past end
    CHECK(!pxvc::resolve_xdr_ea(4096u, 0x10000000u, 3584u, 1024u, ea));                       // span past end
    CHECK(!pxvc::resolve_xdr_ea(4096u, 0xFFFFFF00u, 512u, 64u, ea));                          // start 32-bit overflow
    CHECK(!pxvc::resolve_xdr_ea(4096u, 0xFFFFFFF0u, 0u, 32u, ea));                            // end 32-bit overflow
    std::printf("[PASS] Gate 1 test_quant_layout_guards\n");
    return 0;
}
