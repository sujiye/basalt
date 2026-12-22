// tests/core/block_index_test.cpp - the RAM block index behind --kv-block-index-mib (CPU only, no device).
//
// Keys differentiate on the tokens, on the control vector and on the pictures below the extent, and not on the ones
// above it; an entry is born and dies with the record that registered it; two records over one prefix share one entry
// and one state by refcount; the epoch refuses a state that was dropped and re-created, while a conversation growing
// invalidates nothing earlier; the byte budget and the count cap bound the index and the least recently used record
// goes first; the age rule drops an idle one; and best()'s cost does not grow with the number of records.
#include "basalt/core/block_index.hpp"
#include "basalt/core/conversation_hash.hpp"

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace {

int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++fails;
    }
}

constexpr int64_t kStride = 16384;   // --prompt-cache-every's default

std::shared_ptr<basalt::core::CheckpointBytes> make_state(size_t n) {
    return std::make_shared<basalt::core::CheckpointBytes>(n, uint8_t(0));
}

std::vector<int32_t> prompt_of(size_t n) {
    std::vector<int32_t> ids(n);
    for (size_t i = 0; i < n; ++i) ids[i] = int32_t(i * 37 - 11);
    return ids;
}

}  // namespace

int main() {
    using namespace basalt::core;
    using basalt::core::conversation_store_format::key_of;
    std::string err;

    {   // open: the off path, and the stride's floor
        BlockIndex idx;
        check(!idx.open(0, kStride, 4, err), "a zero budget leaves the index closed");
        check(!idx.enabled(), "and it is not enabled");
        check(!idx.open(1024, kStride, 0, err), "prompt cache off leaves it closed too");
        check(!idx.open(1024, 0, 4, err), "a zero stride leaves it closed");
        check(!idx.open(1024, kStride / 8, 4, err) && !err.empty(), "a stride below the granule is refused");
        check(idx.open(1024, kStride, 4, err), "a budget, a stride and a prompt cache open it");
        check(idx.enabled() && idx.stride() == kStride && idx.budget() == 1024ULL << 20, "and it reports them");
    }

    {   // keys differentiate on the tokens, on cvec, and on the pictures below the extent only
        const std::vector<int32_t> a = prompt_of(20000);
        std::vector<int32_t> b = a;
        b[19999] += 1;
        check(key_of(a.data(), 16384, {}, true) == key_of(b.data(), 16384, {}, true),
              "a token past the extent does not change its key");
        b[100] += 1;
        check(key_of(a.data(), 16384, {}, true) != key_of(b.data(), 16384, {}, true),
              "a token inside the extent changes its key");
        check(key_of(a.data(), 16384, {}, true) != key_of(a.data(), 16384, {}, false),
              "the control vector changes the key");
        const std::vector<ConversationImageKey> below{{100, 7}};
        const std::vector<ConversationImageKey> above{{19000, 7}};
        check(key_of(a.data(), 16384, below, true) != key_of(a.data(), 16384, {}, true),
              "a picture below the extent changes its key");
        check(key_of(a.data(), 16384, above, true) == key_of(a.data(), 16384, {}, true),
              "a picture at or above it does not");
        // The vector form carries no extent: it names the whole conversation.
        check(key_of(a, {}, true) == key_of(a.data(), a.size(), {}, true), "the vector and pointer forms agree");
    }

    {   // born and die together, and the refcount across two records
        BlockIndex idx;
        check(idx.open(64, kStride, 4, err), "open");
        const std::vector<int32_t> ids = prompt_of(40000);
        const std::vector<ConversationImageKey> no_imgs;
        const uint64_t k0 = key_of(ids.data(), 16384, no_imgs, true);
        const uint64_t k1 = key_of(ids.data(), 32768, no_imgs, true);
        const uint32_t ra = idx.record_for(0, true);
        const uint32_t rb = idx.record_for(1, true);
        check(ra != 0 && rb != 0 && ra != rb, "one record per slot");
        check(idx.record_for(0, true) == ra && idx.record_for(1, true) == rb, "and the same slot gives the same record");
        check(idx.record_for(0, false) != ra, "the other control vector is another record");
        check(idx.put(ra, k0, 16384, 0, true, make_state(1000)) == ra, "the first boundary registers");
        check(idx.put(ra, k1, 32768, 0, true, make_state(1000)) == ra, "and the second");
        check(idx.entries() == 2 && idx.bytes() == 2000, "both entries are held and counted");
        // a second conversation over the same prefix shares the entry
        check(idx.put(rb, k0, 16384, 1, true, make_state(1000)) == rb, "the second record registers the same key");
        check(idx.entries() == 2 && idx.bytes() == 2000, "one entry and one state for two records");
        idx.drop(rb);
        check(idx.entries() == 2 && idx.bytes() == 2000, "one of two owners leaving keeps the entry");
        idx.drop(ra);
        check(idx.entries() == 0 && idx.bytes() == 0, "the last owner takes the entries with it");
        // record_for(0, false) made a third record above, with no keys of its own
        check(idx.records() == 1, "and that record stands on its own");
    }

    {   // the epoch: a drop and a re-create is refused, and a grown conversation invalidates nothing earlier
        BlockIndex idx;
        check(idx.open(64, kStride, 4, err), "open");
        const std::vector<int32_t> ids = prompt_of(60000);
        const std::vector<ConversationImageKey> no_imgs;
        const uint64_t k0 = key_of(ids.data(), 16384, no_imgs, true);
        const uint64_t k1 = key_of(ids.data(), 32768, no_imgs, true);
        const uint32_t r = idx.record_for(0, true);
        check(idx.put(r, k0, 16384, 0, true, make_state(1000)) == r, "the first boundary");
        // read the epoch back through a match, which is what the mount carries
        const BlockMatch m0 = idx.best(ids.data(), 20000, no_imgs, true);
        check(m0.tokens == 16384 && m0.key == k0 && m0.epoch != 0, "a match carries the key and the epoch");
        check(idx.holds(k0, m0.epoch), "the entry holds that epoch");
        idx.drop(r);
        check(!idx.holds(k0, m0.epoch), "a dropped entry is not held");
        check(idx.put(r, k0, 16384, 0, true, make_state(1000)) == 0, "the record is gone with its entries");
        const uint32_t r2 = idx.record_for(0, true);
        check(idx.put(r2, k0, 16384, 0, true, make_state(1000)) == r2, "a new record registers the same key again");
        const BlockMatch m1 = idx.best(ids.data(), 20000, no_imgs, true);
        check(m1.epoch != m0.epoch && idx.holds(k0, m1.epoch) && !idx.holds(k0, m0.epoch),
              "a dropped and re-created entry has a new epoch, and only the new one is held");
        // a conversation growing to the next boundary leaves the earlier one's epoch alone
        check(idx.put(r2, k1, 32768, 0, true, make_state(1000)) == r2, "the conversation grows");
        const BlockMatch again = idx.best(ids.data(), 20000, no_imgs, true);
        check(again.epoch == m1.epoch && idx.holds(k0, m1.epoch), "growing invalidates nothing earlier");
    }

    {   // the byte budget refuses, and the count cap drops the least recently used record
        // The budget is in MiB, so the states have to be MiB-sized to meet it: a 3 MiB budget holds 3 of them.
        BlockIndex idx;
        check(idx.open(1, kStride, 4, err), "a one-MiB budget");
        const std::vector<int32_t> ids = prompt_of(60000);
        const std::vector<ConversationImageKey> no_imgs;
        const uint32_t r = idx.record_for(0, true);
        check(idx.put(r, key_of(ids.data(), 16384, no_imgs, true), 16384, 0, true, make_state(1 << 20)) == r,
              "one fits exactly");
        check(idx.put(r, key_of(ids.data(), 32768, no_imgs, true), 32768, 0, true, make_state(1 << 20)) == 0,
              "a second does not: the budget refuses it");
        check(idx.bytes() == (uint64_t) (1 << 20) && idx.stats().refused == 1, "and the refusal is counted");
        check(idx.entries() == 1, "the index holds the one that fit");
        // the count cap: three records over one key, cap two
        BlockIndex big;
        check(big.open(1 << 30, kStride, 4, err), "open with room");
        const uint32_t a = big.record_for(0, true), b = big.record_for(1, true), c = big.record_for(2, true);
        const uint64_t k = key_of(ids.data(), 16384, no_imgs, true);
        big.put(a, k, 16384, 0, true, make_state(10));
        big.put(b, k, 16384, 1, true, make_state(10));
        big.put(c, k, 16384, 2, true, make_state(10));
        check(big.records() == 3 && big.entries() == 1, "three records share one entry");
        big.touch(a);
        big.touch(b);
        big.touch(c);
        const size_t gone = big.trim(2);
        check(gone == 1 && big.records() == 2, "the count cap drops one record");
        check(big.entries() == 1, "and the shared entry survives because a third owner remains");
        big.drop(b);
        big.drop(c);
        check(big.entries() == 0 && big.bytes() == 0, "the last two owners take it with them");
    }

    {   // the age rule: idle past the deadline goes, and a zero deadline never does
        BlockIndex idx;
        check(idx.open(1 << 30, kStride, 4, err), "open");
        const std::vector<int32_t> ids = prompt_of(20000);
        const std::vector<ConversationImageKey> no_imgs;
        const uint32_t r = idx.record_for(0, true);
        idx.put(r, key_of(ids.data(), 16384, no_imgs, true), 16384, 0, true, make_state(10));
        const auto now = std::chrono::steady_clock::now();
        check(!idx.trim_idle(now + std::chrono::seconds(1700), 1800), "just short of the deadline stays");
        check(idx.trim_idle(now + std::chrono::seconds(1900), 1800), "past it goes");
        check(idx.records() == 0 && idx.bytes() == 0, "and its state goes with it");
        const uint32_t r2 = idx.record_for(0, true);
        idx.put(r2, key_of(ids.data(), 16384, no_imgs, true), 16384, 0, true, make_state(10));
        check(!idx.trim_idle(now + std::chrono::hours(24), 0), "a zero deadline never drops");
        check(idx.records() == 1, "and the record stays");
    }

    {   // best()'s cost does not grow with the number of records, and the match stops below the last token
        BlockIndex idx;
        check(idx.open(1 << 30, kStride, 4, err), "open");
        const std::vector<int32_t> ids = prompt_of(100000);
        const std::vector<ConversationImageKey> no_imgs;
        const uint32_t r = idx.record_for(0, true);
        idx.put(r, key_of(ids.data(), 16384, no_imgs, true), 16384, 0, true, make_state(10));
        idx.put(r, key_of(ids.data(), 32768, no_imgs, true), 32768, 0, true, make_state(10));
        const BlockMatch m = idx.best(ids.data(), 50000, no_imgs, true);
        check(m.tokens == 32768 && m.slot == 0, "the longest boundary below the last token wins");
        const BlockMatch at_edge = idx.best(ids.data(), 16384, no_imgs, true);
        check(at_edge.tokens == 0, "a boundary at the last token is not a match");
        for (int i = 0; i < 17; ++i) idx.record_for(3 + i, true);
        check(idx.records() == 18, "eighteen records");
        const BlockMatch more = idx.best(ids.data(), 50000, no_imgs, true);
        check(more.tokens == m.tokens && more.epoch == m.epoch, "the answer does not depend on how many records there are");
        check(idx.stats().entries == 2, "and the entries are unchanged");
    }

    {   // a closed index answers nothing and takes nothing
        BlockIndex idx;
        const std::vector<int32_t> ids = prompt_of(20000);
        const std::vector<ConversationImageKey> no_imgs;
        check(!idx.enabled(), "closed");
        check(idx.best(ids.data(), 20000, no_imgs, true).tokens == 0, "a closed index matches nothing");
        check(idx.record_for(0, true) == 0, "a closed index registers no record");
        check(idx.put(1, 5, 16384, 0, true, make_state(10)) == 0, "and holds no state");
        check(idx.trim(20) == 0 && !idx.trim_idle(std::chrono::steady_clock::now(), 1800), "and trims nothing");
        check(idx.entries() == 0 && idx.bytes() == 0 && idx.records() == 0, "it holds nothing at all");
    }

    if (fails == 0) std::printf("block_index_test: ok\n");
    return fails == 0 ? 0 : 1;
}