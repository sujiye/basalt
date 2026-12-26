// include/basalt/core/block_index.hpp - the RAM index behind --kv-block-index-mib: a conversation's token prefix to the
// running state held at an absolute block boundary of it.
//
// WHY A STATE PER BOUNDARY, NOT ONE PER CONVERSATION.  A GDN running state is recurrent: the state at extent L is a
// function of the tokens [0, L) and cannot be rewound to a shorter extent, and restore_running_from size-checks it
// (src/program/serve/session_pool.cpp:11).  A hit at a length where no state exists is therefore not mountable, and
// recomputing up to that length IS the prefill the hit was meant to skip.  A slot's own checkpoint chain holds three
// checkpoints at arbitrary lengths (kSlotCheckpoints, include/basalt/program/conv_cache.hpp:51) and the periodic one
// is read-relative (src/program/serve/prompt_parts.hpp:35-37), so the boundaries between them are not resumable today.
// This index makes every multiple of the stride resumable, and deduplicates by content: N conversations over the same
// shared prefix pay one capture, not N.
//
// WHAT IT HOLLS AND WHAT IT DOES NOT.  The index holds STATES, not cells.  A hit needs both, and the cells come only
// from a slot's copy path, so a hit is servable only while the slot that holds those cells is still in VRAM
// (IndexBlock::slot).  A record whose conversation has parked is unreachable; its state stays held until the byte
// budget, the count cap or the age rule reclaims it.  It adds no VRAM residency and cannot name the KV pool's warm
// pages, which are anonymous (include/basalt/core/kv_reservoir.hpp).
//
// WHY KEY EQUALITY IS ENOUGH.  The state at `at` is a pure function of ids[0..at), the pictures below `at` and the
// control-vector bit, which is exactly what key_of folds.  The session's layer carve is gated below the mount by
// restore_running_from's size compare, which scales every part by the DESTINATION session's carve
// (src/models/qwen4exp/serve/slots.cpp:534-548), so nothing here checks it.
//
// Header-only and pure (no engine, no CUDA) so tests/core/block_index_test.cpp can exercise it without a device.
// UNSYNCHRONISED, and every accessor is on one thread: the mutators (put from block_checkpoint inside read_to,
// drop_slot from the park sites) and the readers (best from Request::restore and SessionRequest::held_tokens) all run
// inside the request path, and expire_idle_conversations runs inside Runtime::dispatch on the same serve loop
// (src/program/serve/commands.cpp:218, :253).  A mutex is a Phase 3 decision, taken knowingly.
#pragma once

#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/conversation_hash.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt::core {

/// The store's K/V block size (src/core/conversation_store_format.hpp:28) and the index's own granularity floor: a
/// stride must be a multiple of it, so a block boundary lands on a whole number of store blocks.
constexpr int64_t kIndexGranuleCells = 4096;

/// The records the index keeps at most, whatever the byte budget allows.
constexpr size_t kIndexMaxRecords = 20;

/// One conversation's block boundary: the key that names it, the extent it names, and the state held there.
struct IndexBlock {
    uint64_t key = 0;                            ///< key_of(ids[0..at), the pictures below at, cvec)
    int64_t at = 0;                              ///< the extent: a positive multiple of the stride
    int slot = -1;                               ///< the slot whose VRAM holds those cells; -1: none, unusable
    bool cvec = true;
    uint32_t owner = 0;                          ///< the record that registered it
    uint32_t refs = 0;                           ///< how many records registered this exact key
    uint64_t epoch = 0;                          ///< the index counter when this state was put here
    std::shared_ptr<const CheckpointBytes> state;
};

/// One conversation. One record per slot, dropped when that slot's conversation leaves VRAM.
struct IndexRecord {
    uint32_t id = 0;
    int slot = -1;
    bool cvec = true;
    uint64_t lru = 0;                            ///< monotonic, the same clock the checkpoint chains use
    std::chrono::steady_clock::time_point last_active{};
    std::vector<uint64_t> keys;                  ///< the keys this record registered, in extent order
};

/// What a request gets. `key`/`epoch` are non-zero when it came from the index; the mount validates them.
struct BlockMatch {
    int slot = -1;
    int64_t tokens = 0;
    uint64_t key = 0;
    uint64_t epoch = 0;
    std::shared_ptr<const CheckpointBytes> state;
};

struct IndexStats {
    size_t records = 0, entries = 0;
    uint64_t bytes = 0, budget = 0;
    uint64_t hits = 0, refused = 0, dropped = 0;
    /// How many boundaries were stored, and how many joined a state another conversation already held. `refused` is
    /// `put()`'s own count: a capture the byte budget would not take, at block_index.hpp's overflow check inside put().
    /// It is NOT the lookups `best()` passed over. `stored` and `joined` count the writes `put()` and the join branch
    /// of the capture path made. They are separate because a run that stores nothing and a run whose states are all
    /// shared look alike in `hits` alone.
    uint64_t stored = 0, joined = 0;
};

/// A content-addressed map from a conversation's token prefix to the running state at each of its block boundaries.
///
/// An entry is born with the state that names it and dies with it: it leaves only through the record that registered
/// it (drop, drop_slot) or through a trim that drops that record.  Two conversations over the same prefix share one
/// entry and one state, counted by refs.
class BlockIndex {
public:
    BlockIndex() = default;

    /// Configures the index. `budget_mib` 0 or `prompt_cache` 0 leaves it closed, which is the off path; so does a
    /// stride of 0. False with `err` when the stride is set but is not a multiple of kIndexGranuleCells.
    bool open(int64_t budget_mib, int64_t stride, int prompt_cache, std::string& err) {
        if (budget_mib <= 0 || prompt_cache <= 0) return false;
        if (stride <= 0) return false;
        if (stride % kIndexGranuleCells != 0) {
            err = "the block stride is not a multiple of " + std::to_string(kIndexGranuleCells) + " cells";
            return false;
        }
        budget_ = (uint64_t) budget_mib << 20;
        stride_ = stride;
        return true;
    }
    bool enabled() const { return budget_ != 0 && stride_ > 0; }
    int64_t stride() const { return stride_; }
    uint64_t budget() const { return budget_; }
    /// The bytes of the states held now. Never above budget() after a trim.
    uint64_t bytes() const { return bytes_; }
    size_t records() const { return records_.size(); }
    size_t entries() const { return by_key_.size(); }

    /// Counted by the capture path, so a run can be told apart from one that stored nothing. See IndexStats.
    uint64_t stored() const { return stored_; }
    uint64_t joined() const { return joined_; }
    void note_stored() { ++stored_; }
    void note_joined() { ++joined_; }

    /// Reserves `want` blocks of `per_state` bytes for the states, page-locked through the checkpoint pin. False when
    /// the OS refused part or all: PooledAlloc then prefers a locked block, then a reserved piece, then a free one,
    /// then ordinary memory (include/basalt/core/conversation_cache.hpp:105-111), and every indexed mount pays a
    /// staged copy instead of a pinned one. Slower, not wrong.
    bool reserve_states(size_t per_state, size_t want) {
        return per_state > 0 && want > 0 &&
               CheckpointBytes::allocator_type::reserve(per_state, want, &kCheckpointPin);
    }

    /// The longest boundary of `prompt` the index holds a state for: the largest `at`, a multiple of the stride below
    /// the last prompt token, whose key is present and whose entry still has a state. Whatever slot it names - whether
    /// that slot can still serve the cells is the caller's question, because slot_copy_possible is a Runtime virtual.
    ///
    /// Costs O(n / stride) stream updates, key computations and map probes: the keys are position-independent prefix
    /// hashes, so the longest match needs every boundary probed, not one lookup. Independent of records().
    BlockMatch best(const int32_t* prompt, size_t n, const std::vector<ConversationImageKey>& imgs, bool cvec) const {
        BlockMatch out;
        if (!enabled() || n < 2) return out;
        conversation_store_format::Xxh64Stream s(cvec ? 1 : 2);
        size_t fed = 0;
        for (int64_t at = stride_; at <= (int64_t) n - 1; at += stride_) {
            s.update(prompt + fed, (size_t) (at - fed) * sizeof(int32_t));
            fed = (size_t) at;
            const uint64_t k = conversation_store_format::key_from_ids_hash(s.digest(), (size_t) at, imgs);
            const auto it = by_key_.find(k);
            if (it == by_key_.end() || it->second.at != at || it->second.cvec != cvec || !it->second.state) continue;
            out = BlockMatch{it->second.slot, at, k, it->second.epoch, it->second.state};
            ++hits_;
        }
        return out;
    }

    /// The slot's record, created when it has none. 0 when the index is closed.
    uint32_t record_for(int slot, bool cvec) {
        if (!enabled()) return 0;
        for (size_t i = 0; i < records_.size(); ++i)
            if (records_[i].slot == slot && records_[i].cvec == cvec) return records_[i].id;
        IndexRecord r;
        r.id = ++next_id_;
        r.slot = slot;
        r.cvec = cvec;
        r.lru = ++clock_;
        r.last_active = std::chrono::steady_clock::now();
        records_.push_back(r);
        return r.id;
    }

    /// Registers one boundary's state under `record`. Returns the record, or 0 when the index is closed, the record is
    /// unknown, the state is empty, or the byte budget is full. Re-registering a key the record already holds only
    /// touches it; a key another record holds adds this one to its refs and takes the slot that holds the cells now.
    uint32_t put(uint32_t record, uint64_t key, int64_t at, int slot, bool cvec,
                 std::shared_ptr<const CheckpointBytes> state) {
        // By id, not by position: ids run from 1 and a drop erases an element, so a position is neither.
        if (!enabled() || record == 0) return 0;
        IndexRecord* r = find(record);
        if (r == nullptr) return 0;
        if (!state || state->empty()) return record;
        const auto it = by_key_.find(key);
        if (it != by_key_.end()) {
            IndexBlock& e = it->second;
            // The same key naming another extent, or under the other control vector, is not this entry: refused.
            if (e.at != at || e.cvec != cvec) return 0;
            if (!holds_record(*r, key)) ++e.refs;
            // Recorded either way: drop() gives back only the keys this record lists, so a key it joined without
            // listing would outlive it and stay charged to the budget for ever.
            r->keys.push_back(key);
            e.slot = slot;
            touch_rec(*r);
            return record;
        }
        if (bytes_ + state->size() > budget_) { ++refused_; return 0; }
        IndexBlock e;
        e.key = key;
        e.at = at;
        e.slot = slot;
        e.cvec = cvec;
        e.owner = record;
        e.refs = 1;
        e.epoch = ++epoch_;
        e.state = std::move(state);
        bytes_ += e.state->size();
        by_key_.emplace(key, std::move(e));
        r->keys.push_back(key);
        touch_rec(*r);
        return record;
    }

    /// Gives back every key `record` registered, erasing an entry when its last owner leaves.
    void drop(uint32_t record) {
        for (size_t i = 0; i < records_.size(); ++i) {
            if (records_[i].id != record) continue;
            for (const uint64_t k : records_[i].keys) {
                const auto it = by_key_.find(k);
                if (it == by_key_.end()) continue;
                if (it->second.refs > 1) { --it->second.refs; continue; }
                bytes_ -= it->second.state ? it->second.state->size() : 0;
                by_key_.erase(it);
                ++dropped_;
            }
            records_.erase(records_.begin() + (std::ptrdiff_t) i);
            return;
        }
    }
    /// Every record of a slot: its conversation left VRAM, so no slot can serve its cells any more.
    void drop_slot(int slot) {
        for (size_t i = 0; i < records_.size();) {
            if (records_[i].slot != slot) { ++i; continue; }
            const uint32_t id = records_[i].id;
            drop(id);
        }
    }
    void touch(uint32_t record) {
        if (IndexRecord* r = find(record)) touch_rec(*r);
    }

    /// Whether any entry names `key`, whatever its epoch. The capture deduplicates by content with it: a second
    /// conversation over the same prefix finds the state already there and only joins its refs.
    bool holds_key(uint64_t key) const { return by_key_.find(key) != by_key_.end(); }
    /// Whether the entry `key` names is still the one `epoch` named. False once it is gone, and false once it was
    /// dropped and re-created - which is the case a raw pointer could not see. The bytes themselves stay alive across
    /// a drop through BlockMatch's shared_ptr, so this decides policy and never guards a dangling pointer.
    bool holds(uint64_t key, uint64_t epoch) const {
        const auto it = by_key_.find(key);
        return it != by_key_.end() && it->second.epoch == epoch;
    }

    /// The byte budget, then the count cap. The victim is the record with the lowest lru, ties to the earlier one:
    /// the same ordering the checkpoint chains use with their root pin lifted (include/basalt/program/conv_cache.hpp:38)
    /// - an index record has no root worth protecting. Returns how many records went.
    size_t trim(size_t most) {
        size_t gone = 0;
        while (bytes_ > budget_) {
            const ptrdiff_t v = victim();
            if (v < 0) break;
            drop(records_[(size_t) v].id);
            ++gone;
        }
        while (records_.size() > most) {
            const ptrdiff_t v = victim();
            if (v < 0) break;
            drop(records_[(size_t) v].id);
            ++gone;
        }
        return gone;
    }
    /// Every record idle for `idle_s` or longer. `idle_s` 0 never drops, which is the box's
    /// --conversation-idle-seconds default. Returns whether any went.
    bool trim_idle(std::chrono::steady_clock::time_point now, int idle_s) {
        if (!enabled() || idle_s <= 0) return false;
        bool any = false;
        for (size_t i = 0; i < records_.size();) {
            if (std::chrono::duration<double>(now - records_[i].last_active).count() >= (double) idle_s) {
                const uint32_t id = records_[i].id;
                drop(id);
                any = true;
            } else {
                ++i;
            }
        }
        return any;
    }

    IndexStats stats() const {
        IndexStats s;
        s.records = records_.size();
        s.entries = by_key_.size();
        s.bytes = bytes_;
        s.budget = budget_;
        s.hits = hits_;
        s.refused = refused_;
        s.dropped = dropped_;
        s.stored = stored_;
        s.joined = joined_;
        return s;
    }

private:
    /// A record by id. Ids are not positions: they run from 1 and drop() erases an element out of the middle.
    IndexRecord* find(uint32_t id) {
        for (size_t i = 0; i < records_.size(); ++i)
            if (records_[i].id == id) return &records_[i];
        return nullptr;
    }
    static bool holds_record(const IndexRecord& r, uint64_t key) {
        for (const uint64_t k : r.keys)
            if (k == key) return true;
        return false;
    }
    void touch_rec(IndexRecord& r) {
        r.lru = ++clock_;
        r.last_active = std::chrono::steady_clock::now();
    }
    ptrdiff_t victim() const {
        ptrdiff_t v = -1;
        for (size_t i = 0; i < records_.size(); ++i)
            if (v < 0 || records_[i].lru < records_[(size_t) v].lru) v = (ptrdiff_t) i;
        return v;
    }

    uint64_t budget_ = 0;
    int64_t stride_ = 0;
    uint64_t bytes_ = 0;
    uint64_t epoch_ = 0;
    uint64_t clock_ = 0;
    uint32_t next_id_ = 0;
    // mutable: best() is const and counts what it matched, which stats() reports
    mutable uint64_t hits_ = 0, refused_ = 0, dropped_ = 0;
    // Counted by the capture path (SessionRuntime::block_checkpoint) through note_stored()/note_joined().
    uint64_t stored_ = 0, joined_ = 0;
    std::vector<IndexRecord> records_;
    std::unordered_map<uint64_t, IndexBlock> by_key_;
};

}  // namespace basalt::core