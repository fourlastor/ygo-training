/* What a duel of the page's module may take.  The engine reserves a gigabyte for a duel, of which
 * it uses what it needs, 8 MB at the most over 140 duels of ten tournament lists: a page is given
 * all of it in one piece, which a phone does not have.
 * Every file of the engine is compiled after this one, and `ocgapi.cpp` reserves this much.  A
 * duel that wants more ends there, and the play it was is told as one that cannot be played.
 */
#ifndef YGO_AHEAD_ARENA_H_
#define YGO_AHEAD_ARENA_H_
#if defined(__cplusplus) && __has_include("duel_arena.h")
#include "duel_arena.h"
#define duel_arena_capacity (size_t{64} * 1024 * 1024)
#endif
#endif
