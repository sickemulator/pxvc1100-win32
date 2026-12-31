#include "pxvc_quant_layout.hpp"
#include "pxvc_xdr_addr.hpp"
#include <cassert>
#include <cstdio>
#include <unordered_map>

int main() {
    const uint32_t types[] = { 2u, 20u, 12u, 14u, 23u, 13u, 8u };
    for (uint32_t tp : types) {
        const auto* f = pxvc::find_spurs_quant(tp, 1024u);
        assert(f != nullptr);
        uint32_t stride = f->row_stride(1024u);
        assert((stride & 127u) == 0u);
        assert(size_t(stride) >= f->raw_row_bytes(1024u));
        assert(pxvc::find_spurs_quant(tp, 1024u + uint32_t(f->blockElems) - 1u) == nullptr);
    }
    assert(pxvc::find_spurs_quant(0u, 1024u) == nullptr);
    assert(pxvc::find_spurs_quant(6u, 1024u) == nullptr);
    assert(pxvc::find_spurs_quant(99u, 1024u) == nullptr);

    std::unordered_map<pxvc::TensorKey, int, pxvc::TensorKeyHash> m;
    m[pxvc::TensorKey{1u, 0u}] = 10; m[pxvc::TensorKey{2u, 0u}] = 20; m[pxvc::TensorKey{1u, 512u}] = 30;
    assert((m.size() == 3u && m[pxvc::TensorKey{1u, 0u}] == 10 && m[pxvc::TensorKey{2u, 0u}] == 20 && m[pxvc::TensorKey{1u, 512u}] == 30));

    uint32_t ea = 0u;
    assert(pxvc::resolve_xdr_ea(4096u, 0x10000000u, 512u, 1024u, ea) && ea == 0x10000200u);
    assert(!pxvc::resolve_xdr_ea(4096u, 0x10000000u, 3584u, 1024u, ea)); // past requestedBytes
    assert(!pxvc::resolve_xdr_ea(4096u, 0xFFFFFF00u, 512u, 64u, ea));    // start 32-bit overflow
    assert(!pxvc::resolve_xdr_ea(4096u, 0xFFFFFFF0u, 0u, 32u, ea));      // end 32-bit overflow (0xFFFFFFF0 + 32)
    std::printf("[PASS] Gate 1 test_quant_layout_guards (format lookup, 128B stride, TensorKey, resolve_xdr_ea bounds)\n");
    return 0;
}
