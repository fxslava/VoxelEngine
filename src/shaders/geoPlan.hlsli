#ifndef ISOLITH_GEO_PLAN
#define ISOLITH_GEO_PLAN
// Byte offsets. Header bytes 128..143 are reserved for publication.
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
static const uint GP_REFRESH_PREFIX=GP_REFRESH_COUNT+1024u;
// Three sets of 64 spatial bins for active brush, trajectory and
// filtering boundaries. Coarse-to-fine support and hidden owners follow.
static const uint GP_SUPPORT_BIN=192u, GP_HIDDEN_BIN=205u, GP_REFRESH_BINS=218u;
static const uint GP_VISIBILITY=102u<<20; // uint2 last visible closure, direct tap
static const uint GP_EDIT_HISTORY=106u<<20; // uint2 first dirty, latest core intersection
static const uint GP_LAST_REBAKE=110u<<20;
static const uint GP_RADIUS_BIN=113u<<20; // current stroke footprint
static const uint GP_JOB_VISIBILITY=112u<<20; // per camera admission
// Header words 36..47. Times refer to the latest coalesced revision in
// frames. Publication and retirement share a single ordered direct queue.
static const uint GP_PUBLISHED=144u, GP_UNFINISHED=148u;
static const uint GP_COALESCED=152u, GP_REBAKED=156u;
static const uint GP_DIRECT_WAIT=160u, GP_DIRECT_DONE=164u;
static const uint GP_WAIT_AGE=168u, GP_DONE_AGE=172u;
static const uint GP_SUPPORT_WAIT=176u, GP_SUPPORT_DONE=180u;
static const uint GP_HIDDEN_WAIT=184u, GP_LATEST_DONE=188u;
static const uint GP_EDIT_DISPATCH=192u; // indirect args buffer, after DetailArgs
static const uint GP_STALE_TAG=0x80000000u;
#endif
