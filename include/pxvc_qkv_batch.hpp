#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace pxvc {

struct QkvNodeView {
    int         op           = 0;
    const void* src0         = nullptr;
    const void* src1         = nullptr;
    const void* src1_root    = nullptr;
    void*       data         = nullptr;
    void*       root_data    = nullptr;
    uint32_t    cols         = 0;
    uint32_t    rows         = 0;
    bool        on_spurs     = false;
    bool        is_mul_mat   = false;
    bool        is_view_op   = false;
    bool        is_bypass_op = false;
};

template <typename NodeGetter>
inline std::vector<int> find_qkv_batch_indices(
    int start_idx, int n_nodes, const std::vector<uint8_t>& completed,
    bool allow_cross_op_lookahead, int max_lookahead, uint32_t max_ops,
    NodeGetter&& get_node)
{
    std::vector<int> picked;
    if (start_idx < 0 || start_idx >= n_nodes || completed[start_idx] || max_ops == 0u) return picked;

    QkvNodeView first = get_node(start_idx);
    if (!first.is_mul_mat || !first.on_spurs || !first.src1 || !first.data) return picked;
    if (first.cols < 32u || first.cols > 2048u || (first.cols & 31u) != 0u) return picked;
    if (first.rows < 4u || first.rows > 262144u || (first.rows & 3u) != 0u) return picked;
    if (first.data == first.src1 || (first.root_data && first.root_data == first.src1_root)) return picked;

    picked.push_back(start_idx);
    const void* act_ptr  = first.src1;
    const void* act_root = first.src1_root ? first.src1_root : first.src1;
    const uint32_t cols  = first.cols;

    const int scan_end = std::min(n_nodes, start_idx + std::max(1, max_lookahead));
    for (int scan = start_idx + 1; scan < scan_end && uint32_t(picked.size()) < max_ops; ++scan) {
        if (completed[scan]) continue;
        QkvNodeView nxt = get_node(scan);

        if (nxt.data && (nxt.data == act_ptr || nxt.data == act_root ||
                         (nxt.root_data && nxt.root_data == act_root))) {
            break;
        }

        if (nxt.is_mul_mat) {
            const void* nxt_root = nxt.src1_root ? nxt.src1_root : nxt.src1;
            const bool same_act = (nxt.src1 == act_ptr) || (nxt_root && nxt_root == act_root);
            if (!same_act) {
                if (!allow_cross_op_lookahead) break;
                bool conflicts = false;
                for (int idx : picked) {
                    QkvNodeView prev = get_node(idx);
                    if (nxt.data == prev.data || nxt.src1 == prev.data || nxt_root == prev.data) { conflicts = true; break; }
                }
                if (conflicts) break;
                continue;
            }

            if (!nxt.on_spurs || !nxt.data || nxt.cols != cols) break;
            if (nxt.rows < 4u || nxt.rows > 262144u || (nxt.rows & 3u) != 0u) break;
            if (nxt.data == act_ptr || (nxt.root_data && nxt.root_data == act_root)) break;

            bool distinct_out = true;
            for (int idx : picked) {
                QkvNodeView prev = get_node(idx);
                if (nxt.data == prev.data || (nxt.root_data && prev.root_data && nxt.root_data == prev.root_data)) {
                    distinct_out = false;
                    break;
                }
            }
            if (!distinct_out) break;

            picked.push_back(scan);
            continue;
        }

        if (nxt.is_view_op) continue;
        if (!allow_cross_op_lookahead || !nxt.is_bypass_op) break;
    }

    return picked;
}

} // namespace pxvc
