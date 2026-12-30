#ifndef ISOLITH_GEO_PLAN
#define ISOLITH_GEO_PLAN
// Byte offsets. Header bytes 128..255 are reserved for publication.
// Slot and removal records are int4(world brick xyz, GPU LOD code).
static const uint GP_BYTES=134217728u;
static const uint GP_MAX_SLOTS=524288u;
static const uint GP_SLOT_BASE=256u;
static const uint GP_REMOVED_BASE=12583424u;
static const uint GP_MAX_JOBS=16384u;
// Region updates live in the unused tail of the existing 128 MiB plan.
// Dirty owners remain addressable by the planner, never by shading.
static const uint GP_DIRTY=97u<<20;
static const uint GP_REFRESH_ORD=99u<<20;
static const uint GP_REFRESH_COUNT=101u<<20;
static const uint GP_REFRESH_PREFIX=GP_REFRESH_COUNT+256u;
static const uint GP_REFRESH_BINS=39u;
static const uint GP_STALE_TAG=0x80000000u;
#endif
