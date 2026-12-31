#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
namespace pxvc {
struct TensorKey { uint32_t bufId = 0; size_t offset = 0; bool operator==(const TensorKey& o) const { return bufId == o.bufId && offset == o.offset; } };
struct TensorKeyHash { size_t operator()(const TensorKey& k) const noexcept { return std::hash<uint32_t>{}(k.bufId) ^ (std::hash<size_t>{}(k.offset) * 11400714819323198485ULL); } };
inline bool resolve_xdr_ea(size_t requestedBytes, uint32_t xdrEa, size_t offset, size_t spanBytes, uint32_t& outEa) {
    if (offset > requestedBytes || spanBytes > requestedBytes - offset) return false;
    const size_t max32 = size_t(std::numeric_limits<uint32_t>::max());
    if (offset > max32 || size_t(xdrEa) > max32 - offset) return false;
    uint32_t startEa = xdrEa + uint32_t(offset);
    if (spanBytes > size_t(std::numeric_limits<uint32_t>::max() - startEa)) return false;
    outEa = startEa; return true;
}
} // namespace pxvc
