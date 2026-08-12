#pragma once
#include <cstdint>
#include <string>

// ============================================================================
// STABLE ENTITY IDENTITY
//
// An entt::entity is an index into a registry plus a recycling version. It is a
// handle, not a name: clear the registry and re-create the same objects and
// every handle means something different -- or nothing. That is fine for a
// runtime, where nothing outlives the registry, and fatal for an editor, where
// three things routinely have to survive the registry being rebuilt from JSON:
//
//     * the selection, across a Play/Stop round trip
//     * a reference from one entity to another (parenting, when it lands)
//     * anything a tool holds onto between frames
//
// So a UUID is minted once per entity and written into the .scene file. It is
// the only identifier that means the same thing before and after a
// deserialisation, and the only one safe to hold across one.
//
// 64 bits of randomness rather than a full 128-bit RFC 4122 value: the space
// this has to be unique across is one project's scenes, where the collision
// probability at even a million entities is around 3e-8. Halving the width
// keeps the component a single register and the JSON field to 16 characters.
// ============================================================================

namespace core {

    /// A fresh, non-zero identifier. Thread-safe.
    ///
    /// Zero is reserved for "no identity" -- it is what a default-constructed
    /// UUIDComponent holds and what a malformed file field decodes to, so it
    /// must never be handed out as a real id.
    uint64_t makeUUID();

    /// 16 lower-case hex digits, zero padded.
    ///
    /// The wire format is a string rather than a JSON number on purpose: a
    /// uint64 above 2^53 cannot survive a round trip through any reader that
    /// parses numbers as doubles, and .scene files are meant to be readable and
    /// editable by other tools.
    std::string uuidToString(uint64_t value);

    /// Inverse of uuidToString. Returns 0 -- i.e. "no identity", which callers
    /// treat as "mint a new one" -- for anything that is not exactly the format
    /// above, including an out-of-range or partially hex string.
    uint64_t uuidFromString(const std::string& text);
}
