#ifndef ISOLITH_GEO_PLAN
#define ISOLITH_GEO_PLAN
// Byte offsets. Header bytes 128..255 are reserved for publication.
// Slot and removal records are int4(world brick xyz, GPU LOD code).
static const uint GP_BYTES=134217728u;
static const uint GP_MAX_SLOTS=524288u;
static const uint GP_SLOT_BASE=256u;
static const uint GP_REMOVED_BASE=12583424u;
static const uint GP_MAX_JOBS=16384u;
#endif
