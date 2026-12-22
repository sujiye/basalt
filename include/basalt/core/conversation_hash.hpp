// include/basalt/core/conversation_hash.hpp - the token-prefix hash every content-addressed conversation key comes from.
//
// Declared here and not in src/core/conversation_store_format.hpp because the serve layer builds keys too (the block
// index behind --kv-block-index-mib) and that header is on no target's include path: `tiers` exports `include/` only
// (cmake/core_libs.cmake:217), and the four translation units that include it live in src/core themselves. The
// definitions stay in src/core/conversation_store_format.cpp, as conversation_store_hash_file's do.
//
// key_of folds the token ids, the pictures that start below the extent and the control-vector bit, and nothing else.
// It carries no model identity and no layer range: two processes that disagree about either collide on one key. The
// disk store carries its identity in the file name and checks it on read (conversation_store_format.hpp:52,
// conversation_store.cpp:148); a per-process index does not need it, and must add it before it is shared across
// processes.
#pragma once

#include "basalt/core/conversation_cache.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::core {
namespace conversation_store_format {

// Streaming XXH64 hasher matching conversation_store_hash() at every byte boundary.
// digest() is non-destructive, so repeated update() + digest() hashes growing prefixes in linear time.
class Xxh64Stream {
public:
    explicit Xxh64Stream(uint64_t seed) noexcept { reset(seed); }

    void reset(uint64_t seed) noexcept;
    void update(const void* data, size_t n) noexcept;
    uint64_t digest() const noexcept;

private:
    uint64_t total_len_ = 0;
    uint64_t seed_ = 0;
    uint64_t v1_ = 0;
    uint64_t v2_ = 0;
    uint64_t v3_ = 0;
    uint64_t v4_ = 0;
    uint8_t buf_[32]{};
    uint32_t buf_len_ = 0;
};

uint64_t key_from_ids_hash(uint64_t ids_hash, size_t n, const std::vector<ConversationImageKey>& imgs);

uint64_t key_of(const int32_t* ids, size_t n, const std::vector<ConversationImageKey>& imgs, bool cvec);

uint64_t key_of(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs, bool cvec);

}  // namespace conversation_store_format
}  // namespace basalt::core