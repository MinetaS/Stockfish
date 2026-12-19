/*
  Stockfish, a UCI chess playing engine derived from Glaurung 2.1
  Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)

  Stockfish is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Stockfish is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#include "movepick.h"

#include <algorithm>  // IWYU pragma: keep
#include <cassert>
#include <cstring>  // IWYU pragma: keep
#include <limits>

#include "bitboard.h"
#include "misc.h"
#include "position.h"

namespace Stockfish {

enum Stages : i8 {
    TT,
    INIT_FIRST_STAGE,

    GOOD_CAPTURE,
    GOOD_QUIET,
    BAD_MOVES,

    QSEARCH,

    EVASION,

    PROBCUT,

#ifdef USE_AVX512ICL
    ROUTED_QUIETS,
#endif
};

namespace {

constexpr int kGoodQuietThreshold = -14000;
constexpr int kQuietSortFactor    = -3560;
constexpr int kThreatWeight       = 20;
constexpr int kCheckBonus         = 16384;
constexpr int kCheckThreshold     = -75;

#ifdef USE_AVX512
// Sorts up to 16 moves.
struct MoveSorter {
    static constexpr int MAX_ELEMENTS = 16;

    // Set the uninitialized move values to INT_MIN, so that they sort less than any other move
    __m512i sortedValues = _mm512_set1_epi32(std::numeric_limits<int>::min());
    __m512i sortedMoves  = _mm512_setzero_si512();

    void insert(const ExtMove& m) {
        const __m512i move  = _mm512_set1_epi32(m.raw());
        const __m512i value = _mm512_set1_epi32(m.value);

        assert(m.value > std::numeric_limits<int>::min());
        const u16 below = _mm512_cmplt_epi32_mask(sortedValues, value);

        // min picks the new score at the insertion point and the previous lane's score after it.
        const __m512i predecessors = _mm512_alignr_epi32(sortedValues, value, 15);
        sortedValues = _mm512_mask_min_epi32(sortedValues, below, value, predecessors);
        sortedMoves  = _mm512_mask_expand_epi32(move, _kadd_mask16(below, -1), sortedMoves);
    }

    void write_sorted(ExtMove* moves, isize count) const {
        static_assert(sizeof(ExtMove) == 8);
        assert(count <= MAX_ELEMENTS);

        // Because values and moves are stored separately, we need to reassemble the ExtMoves
        auto write = [&](int offset, const __m512i indices) {
            const isize storeCount = count - offset;

            if (storeCount > 0)
            {
                const __m512i extMoves =
                  _mm512_permutex2var_epi32(sortedMoves, indices, sortedValues);
                _mm512_mask_storeu_epi64(moves + offset, (1 << storeCount) - 1, extMoves);
            }
        };

        write(0, _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23));
        write(8, _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31));
    }
};

    #ifdef USE_AVX512ICL

//   Generated moves                History scores
//          |                             |
//          +------------> Add threat and check bonuses
//          |                             |
//          |                   Compare against limit
//          |                             |
//          |                 +-----------+-----------+
//          |                 |                       |
//          |           Selection mask           Encode keys
//          |                 |                 64 * score - i
//          |                 |                       |
//          |           Expand indices          Compress keys
//          |                 |                       |
//          |           Six parallel            Bitonic sort
//          |           compositions             and merges
//          |                 |                       |
//          |           Suffix indices          Prefix indices
//          |                 |                       |
//          |                 +-----------+-----------+
//          |                             |
//          |                    Final permutation
//          |                             |
//          +----------------+------------+
//                           |
//              Permute moves and phase tags
//                           |
//             Packed moves with good/bad masks

template<int Length, int Step = Length / 2>
sf_always_inline __m512i merge_quiet_keys(__m512i x) {
    constexpr auto Shuffle = Step == 1 || Step == 4 ? _MM_PERM_CDAB : _MM_PERM_BADC;
    constexpr u16  Maxima  = [] {
        u16 mask = 0;
        for (int i = 0; i < 16; ++i)
            if (bool(i & Length) == bool(i & Step))
                mask |= 1 << i;
        return mask;
    }();

    const __m512i y =
      Step < 4 ? _mm512_shuffle_epi32(x, Shuffle) : _mm512_shuffle_i32x4(x, x, Shuffle);
    const __m512i result = _mm512_mask_max_epi32(_mm512_min_epi32(x, y), Maxima, x, y);

    if constexpr (Step > 1)
        return merge_quiet_keys<Length, Step / 2>(result);
    else
        return result;
}

void route_quiets(RoutedQuiets&           dst,
                  const MoveList<QUIETS>& ml,
                  const int*              scores,
                  const Position&         pos,
                  const Bitboard*         threats,
                  Move                    ttMove,
                  int                     limit) {
    static_assert(sizeof(Move) == 2 && sizeof(Piece) == 1 && Move::ToSqShift == 0);

    assert(ml.size() <= 64);

    constexpr int P = 1 << PAWN;
    constexpr int N = 1 << KNIGHT;
    constexpr int B = 1 << BISHOP;
    constexpr int R = 1 << ROOK;
    constexpr int Q = 1 << QUEEN;

    const int     n     = int(ml.size());
    const u64     valid = _bzhi_u64(~u64(0), n);
    const __m512i lo    = _mm512_maskz_loadu_epi16(__mmask32(valid), ml.begin());
    const __m512i hi    = _mm512_maskz_loadu_epi16(__mmask32(valid >> 32), ml.begin() + 32);

    __m512i danger = _mm512_maskz_set1_epi8(threats[QUEEN], Q);
    danger         = _mm512_mask_set1_epi8(danger, threats[ROOK], Q | R);
    danger         = _mm512_mask_set1_epi8(danger, threats[KNIGHT], Q | R | B | N);

    __m512i checks = _mm512_maskz_set1_epi8(pos.check_squares(KNIGHT), N);
    checks         = _mm512_mask_set1_epi8(checks, pos.check_squares(BISHOP), B | Q);
    checks         = _mm512_mask_set1_epi8(checks, pos.check_squares(ROOK), R | Q);
    checks         = _mm512_mask_set1_epi8(checks, pos.check_squares(PAWN), P | B | Q);

    const __m512i even  = _mm512_add_epi8(AllSquares, AllSquares);
    const __m512i to    = _mm512_permutex2var_epi8(lo, even, hi);
    const __m512i from  = _mm512_permutex2var_epi8(_mm512_srli_epi16(lo, Move::FromSqShift), even,
                                                   _mm512_srli_epi16(hi, Move::FromSqShift));
    const __m512i board = _mm512_loadu_si512(pos.piece_array().data());
    const __m512i types =
      _mm512_and_si512(_mm512_permutexvar_epi8(from, board), _mm512_set1_epi8(7));
    const __m512i bits =
      _mm512_broadcast_i32x4(_mm_setr_epi8(0, P, N, B, R, Q, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
    const __m512i moving = _mm512_shuffle_epi8(bits, types);

    u64 bonus = _mm512_mask_test_epi8_mask(valid, moving, _mm512_permutexvar_epi8(to, checks));
    for (u64 pending = bonus; pending;)
    {
        const int j = pop_lsb(pending);
        if (!pos.see_ge(ml.begin()[j], kCheckThreshold))
            bonus ^= u64(1) << j;
    }

    const u64 leaving  = _mm512_test_epi8_mask(moving, _mm512_permutexvar_epi8(from, danger));
    const u64 entering = _mm512_test_epi8_mask(moving, _mm512_permutexvar_epi8(to, danger));

    __m512i adjustments = _mm512_maskz_mov_epi8(
      leaving ^ entering, _mm512_mask_add_epi8(types, entering, types, _mm512_set1_epi8(8)));
    const __m512i values =
      _mm512_mullo_epi32(_mm512_loadu_si512(PieceValue), _mm512_set1_epi32(kThreatWeight));
    const __m512i prices = _mm512_mask_sub_epi32(values, 0xFF00, _mm512_setzero_si512(), values);

    alignas(64) int keys[64 + 16];
    u64             selected = 0, good = 0;
    int             count = 0;
    const __m512i   lanes = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(AllSquares));

    for (int i = 0; i < n; i += 16)
    {
        const __mmask16 mask = __mmask16(valid >> i);
        const __m512i   tag  = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(adjustments));
        adjustments = _mm512_shuffle_i32x4(adjustments, adjustments, _MM_SHUFFLE(0, 3, 2, 1));

        __m512i v = _mm512_add_epi32(_mm512_maskz_load_epi32(mask, scores + i),
                                     _mm512_permutexvar_epi32(tag, prices));
        v = _mm512_mask_add_epi32(v, __mmask16(bonus >> i), v, _mm512_set1_epi32(kCheckBonus));

        const u16 keep = _mm512_mask_cmpge_epi32_mask(mask, v, _mm512_set1_epi32(limit));
        selected |= u64(keep) << i;
        good |= u64(_mm512_mask_cmpgt_epi32_mask(mask, v, _mm512_set1_epi32(kGoodQuietThreshold)))
             << i;

        // The maximum possible quiet move score is 624000 thus every key fits
        // in the 32-bit range (64 * 624000 + 63 ~= 40M).
        const __m512i index = _mm512_add_epi32(lanes, _mm512_set1_epi32(i));
        const __m512i key   = _mm512_sub_epi32(_mm512_slli_epi32(v, 6), index);
        _mm512_storeu_si512(keys + count, _mm512_maskz_compress_epi32(keep, key));
        count += popcount(keep);
    }
    _mm512_storeu_si512(keys + count, _mm512_set1_epi32(std::numeric_limits<int>::min()));

    // Suffix: Compute destinations of the moves that have a score below limit
    __m512i source = _mm512_mask_expand_epi8(AllSquares, selected, AllSquares);
    UNROLLED_FOR (int i = 0; i < 6; ++i)
        source = _mm512_permutexvar_epi8(source, source);

    const __m512i reverse = _mm512_sub_epi32(_mm512_set1_epi32(15), lanes);
    __m512i       sorted[4]{};

    // Prefix: Sort the keys with a bitonic network
    for (int i = 0; i < count; i += 16)
    {
        __m512i first =             //
          merge_quiet_keys<16>(     //
            merge_quiet_keys<8>(    //
              merge_quiet_keys<4>(  //
                merge_quiet_keys<2>(_mm512_load_si512(keys + i)))));

        for (int j = i / 16; j > 0; --j)
        {
            const __m512i last = _mm512_permutexvar_epi32(reverse, first);
            const __m512i prev = sorted[j - 1];
            sorted[j]          = merge_quiet_keys<16>(_mm512_min_epi32(prev, last));
            first              = merge_quiet_keys<16>(_mm512_max_epi32(prev, last));
        }
        sorted[0] = first;
    }

    // Extract the low byte of each key
    const __m512i stride = _mm512_slli_epi32(AllSquares, 2);
    const __m512i prefix =
      _mm512_mask_blend_epi64(0xF0, _mm512_permutex2var_epi8(sorted[0], stride, sorted[1]),
                              _mm512_permutex2var_epi8(sorted[2], stride, sorted[3]));
    const __m512i slots =
      _mm512_mask_sub_epi8(source, _bzhi_u64(~u64(0), count), _mm512_setzero_si512(), prefix);

    const __m512i tt   = _mm512_set1_epi16(ttMove.raw());
    const u64     live = _mm512_mask_cmpneq_epi16_mask(__mmask32(valid), lo, tt)
                   | (u64(_mm512_mask_cmpneq_epi16_mask(__mmask32(valid >> 32), hi, tt)) << 32);
    const __m512i one     = _mm512_maskz_set1_epi8(live, 1);
    const __m512i tags    = _mm512_mask_sub_epi8(one, good, _mm512_setzero_si512(), one);
    const __m512i ordered = _mm512_permutexvar_epi8(slots, tags);

    dst.good = _mm512_movepi8_mask(ordered);
    dst.bad  = _mm512_cmpgt_epi8_mask(ordered, _mm512_setzero_si512());

    const auto emit = [&](int offset, __m256i indices) {
        _mm512_storeu_si512(dst.moves + offset,
                            _mm512_permutex2var_epi16(lo, _mm512_cvtepu8_epi16(indices), hi));
    };

    emit(0, _mm512_castsi512_si256(slots));
    if (n > 32)
        emit(32, _mm512_extracti64x4_epi64(slots, 1));
}

    #endif  // USE_AVX512ICL

#elif defined(__GNUC__) && (defined(USE_SSE2) || defined(USE_NEON))
struct MoveSorter {
    static constexpr int MAX_ELEMENTS = 32;

    #ifdef USE_AVX2
    typedef int Vec __attribute__((vector_size(32)));
    #else
    typedef int Vec __attribute__((vector_size(16)));
    #endif
    static constexpr int LANES = sizeof(Vec) / sizeof(int);

    int     values[MAX_ELEMENTS];
    ExtMove moves[MAX_ELEMENTS];

    MoveSorter() {
        for (int& v : values)
            v = std::numeric_limits<int>::min();
    }

    template<int N>
    void write_ranked(ExtMove* dst, int n) const {
        constexpr int CHUNKS = N / LANES;
        Vec           vals[CHUNKS], index[CHUNKS];

        for (int k = 0; k < CHUNKS; ++k)
        {
            std::memcpy(&vals[k], values + k * LANES, sizeof(Vec));
            for (int l = 0; l < LANES; ++l)
                index[k][l] = k * LANES + l;
        }

        for (int i = 0; i < n; ++i)
        {
            const int v     = values[i];
            Vec       above = {};

            assert(v > std::numeric_limits<int>::min());
            for (int k = 0; k < CHUNKS; ++k)
                above -= Vec(vals[k] > v + Vec(index[k] < i));

            int rank = 0;
            for (int l = 0; l < LANES; ++l)
                rank += above[l];

            dst[rank] = moves[i];
        }
    }

    void write_sorted(ExtMove* dst, isize count) {
        assert(count <= MAX_ELEMENTS);

        if (count < MAX_ELEMENTS)
            values[count] = std::numeric_limits<int>::min();

        if (count <= 8)
            write_ranked<8>(dst, int(count));
        else if (count <= 16)
            write_ranked<16>(dst, int(count));
        else
            write_ranked<32>(dst, int(count));
    }
};
#endif


// Sort moves in descending order up to and including a given limit.
// The order of moves smaller than the limit is left unspecified.
void partial_insertion_sort(ExtMove* begin, ExtMove* end, int limit) {

    if (end - begin <= 1)
        return;

    ExtMove *sortedEnd = begin, *p = begin;

#ifdef USE_AVX512
    MoveSorter sorter;
    for (; p < end; ++p)
        if (p->value >= limit)
        {
            if (sortedEnd - begin >= MoveSorter::MAX_ELEMENTS)  // sorter full
                break;

            sorter.insert(*p);
            *p = *sortedEnd++;
        }
    sorter.write_sorted(begin, sortedEnd - begin);
    // Use scalar implementation for any remaining elements
#elif defined(__GNUC__) && (defined(USE_SSE2) || defined(USE_NEON))
    MoveSorter sorter;
    isize      count = 0;
    for (; p < end && count < MoveSorter::MAX_ELEMENTS; ++p)
    {
        const bool keep = p->value >= limit;

        sorter.values[count] = p->value;
        sorter.moves[count]  = *p;

        *p = p[(begin + count - p) & -isize(keep)];
        count += keep;
    }
    sorter.write_sorted(begin, count);
    sortedEnd = begin + count;
#endif

    for (; p < end; ++p)
        if (p->value >= limit)
        {
            ExtMove tmp = *p, *q;
            *p          = *sortedEnd;
            for (q = sortedEnd++; q != begin && *(q - 1) < tmp; --q)
                *q = *(q - 1);
            *q = tmp;
        }
}

}  // namespace


// Constructors of the MovePicker class. As arguments, we pass information
// to decide which class of moves to emit, to help sorting the (presumably)
// good moves first, and how important move ordering is at the current node.

// MovePicker constructor for the main search and for the quiescence search
MovePicker::MovePicker(const Position&              p,
                       Move                         ttm,
                       Depth                        d,
                       const ButterflyHistory*      mh,
                       const LowPlyHistory*         lph,
                       const CapturePieceToHistory* cph,
                       const PieceToHistory**       ch,
                       const SharedHistories*       sh,
                       int                          pl) :
    pos(p),
    mainHistory(mh),
    lowPlyHistory(lph),
    captureHistory(cph),
    continuationHistory(ch),
    sharedHistory(sh),
    ttMove(ttm),
    depth(d),
    ply(pl) {

    first_stage = pos.checkers() ? EVASION : depth > 0 ? GOOD_CAPTURE : QSEARCH;

    stage = ttm && pos.legal(ttm) ? TT : INIT_FIRST_STAGE;
}

// MovePicker constructor for ProbCut: we generate captures with Static Exchange
// Evaluation (SEE) greater than or equal to the given threshold.
MovePicker::MovePicker(const Position& p, Move ttm, int th, const CapturePieceToHistory* cph) :
    pos(p),
    captureHistory(cph),
    ttMove(ttm),
    threshold(th) {

    assert(!pos.checkers());

    first_stage = PROBCUT;
    stage       = ttm && pos.capture_stage(ttm) && pos.legal(ttm) ? TT : INIT_FIRST_STAGE;
}

// Assigns a numerical value to each move in a list, used for sorting.
// Captures are ordered by Most Valuable Victim (MVV), preferring captures
// with a good history. Quiet moves are ordered using the history tables.
template<GenType Type>
ExtMove* MovePicker::generate_and_score() {

    static_assert(Type == CAPTURES || Type == QUIETS || Type == EVASIONS, "Wrong type");

    const Color us = pos.side_to_move();

    [[maybe_unused]] Bitboard threatByLesser[KING + 1];
    if constexpr (Type == QUIETS)
    {
        threatByLesser[PAWN]   = 0;
        threatByLesser[KNIGHT] = threatByLesser[BISHOP] = pos.threats_by(PAWN);
        threatByLesser[ROOK] =
          pos.threats_by(KNIGHT) | pos.threats_by(BISHOP) | threatByLesser[KNIGHT];
        threatByLesser[QUEEN] = pos.threats_by(ROOK) | threatByLesser[ROOK];
        threatByLesser[KING]  = 0;
    }

    const MoveList<Type> ml(pos);  // move generation

    [[maybe_unused]] const Bitboard threats =
      Type == CAPTURES && ml.size() ? pos.threats_by(ALL_PIECES) : 0;

    const auto* mainHist = Type != CAPTURES ? &(*mainHistory)[us] : nullptr;
    const auto* pawnHist = Type == QUIETS ? &sharedHistory->pawn_entry(pos) : nullptr;
    const auto* ch0      = Type != CAPTURES ? continuationHistory[0] : nullptr;
    const auto* ch1      = Type == QUIETS ? continuationHistory[1] : nullptr;
    const auto* ch2      = Type == QUIETS ? continuationHistory[2] : nullptr;
    const auto* ch3      = Type == QUIETS ? continuationHistory[3] : nullptr;
    const auto* ch5      = Type == QUIETS ? continuationHistory[5] : nullptr;
    const auto* lph =
      Type == QUIETS && ply < LOW_PLY_HISTORY_SIZE ? &(*lowPlyHistory)[ply] : nullptr;

    ExtMove* it = cur;
#ifdef USE_AVX512ICL
    alignas(64) int scores[64];
    int*            out   = scores;
    const bool      route = Type == QUIETS && ml.size() <= 64;
#endif
    for (const Move move : ml)
    {
#ifdef USE_AVX512ICL
        ExtMove  tmp;
        ExtMove& m = route ? tmp : *it++;
#else
        ExtMove& m = *it++;
#endif
        m = move;

        const Square    from          = m.from_sq();
        const Square    to            = m.to_sq();
        const Piece     pc            = pos.moved_piece(m);
        const PieceType pt            = type_of(pc);
        const Piece     capturedPiece = pos.piece_on(to);

        if constexpr (Type == CAPTURES)
            m.value =
              capture_entry(*captureHistory, pos, move, threats) + 7 * PieceValue[capturedPiece];

        else if constexpr (Type == QUIETS)
        {
            // Use a local accumulator to eliminate redundant stores to m.value

            // histories
            int value = 2 * (*mainHist)[m.raw()];
            value += 2 * (*pawnHist)[pc][to];
            value += (*ch0)[pc][to];
            value += (*ch1)[pc][to];
            value += (*ch2)[pc][to];
            value += (*ch3)[pc][to];
            value += (*ch5)[pc][to];

#ifdef USE_AVX512ICL
            if (route)
            {
                *out++ = value;
                continue;
            }
#endif
            // penalty for moving to a square threatened by a lesser piece
            // or bonus for escaping an attack by a lesser piece.
            int v =
              kThreatWeight * (bool(threatByLesser[pt] & from) - bool(threatByLesser[pt] & to));
            value += PieceValue[pt] * v;

            if (lph)
                value += 8 * (*lph)[m.raw()] / (1 + ply);

            // bonus for checks
            if ((pos.check_squares(pt) & to) && pos.see_ge(m, kCheckThreshold))
                value += kCheckBonus;

            m.value = value;
        }

        else  // Type == EVASIONS
        {
            if (pos.capture_stage(m))
                m.value = PieceValue[capturedPiece] + (1 << 28);
            else
                m.value = (*mainHist)[m.raw()] + (*ch0)[pc][to];
        }
    }

#ifdef USE_AVX512ICL
    if constexpr (Type == QUIETS)
    {
        if (route)
        {
            if (lph)
                for (usize i = 0; i < ml.size(); ++i)
                    scores[i] += 8 * (*lph)[ml.begin()[i].raw()] / (1 + ply);

            route_quiets(quiets, ml, scores, pos, threatByLesser, ttMove, kQuietSortFactor * depth);
            return nullptr;
        }
    }
#endif
    return it;
}

// Returns the next move satisfying a predicate function.
// This never returns the TT move, as it was emitted before.
template<typename Pred>
Move MovePicker::select(Pred filter) {

    for (; cur < endCur; ++cur)
        if (*cur != ttMove && filter())
            return *cur++;

    return Move::none();
}

// This is the most important method of the MovePicker class. We emit one
// new legal move on every call until there are no more moves left,
// picking the move with the highest score from a list of generated moves.
Move MovePicker::next_move() {

dispatch:
    switch (stage)
    {

    case TT :
        stage = INIT_FIRST_STAGE;
        return ttMove;

    case INIT_FIRST_STAGE :
        cur = endBadMoves = moves;

        if (first_stage == EVASION)
            endCur = generate_and_score<EVASIONS>();
        else
            endCur = generate_and_score<CAPTURES>();

        partial_insertion_sort(cur, endCur, std::numeric_limits<int>::min());

        stage = first_stage;
        goto dispatch;

    case GOOD_CAPTURE :
        if (Move move = select([&]() {
                if (pos.see_ge(*cur, -cur->value / 18))
                    return true;
                *endBadMoves++ = *cur;
                return false;
            }))
            return move;

        endBadCaptures = endBadMoves;

        if (!skipQuiets)
        {
            // initialize quiet moves
            cur    = endBadMoves;
            endCur = generate_and_score<QUIETS>();

#ifdef USE_AVX512ICL
            if (!endCur)
            {
                stage = ROUTED_QUIETS;
                cur   = moves;
                [[fallthrough]];

            case ROUTED_QUIETS :
                if (quiets.good)
                    return quiets.moves[pop_lsb(quiets.good)];
                if (cur < endBadCaptures)
                    return *cur++;
                return quiets.bad ? quiets.moves[pop_lsb(quiets.bad)] : Move::none();
            }
#endif
            partial_insertion_sort(cur, endCur, kQuietSortFactor * depth);

            stage = GOOD_QUIET;
            [[fallthrough]];

        case GOOD_QUIET :
            if (Move move = select([&]() {
                    if (cur->value > kGoodQuietThreshold)
                        return true;
                    *endBadMoves++ = *cur;
                    return false;
                }))
                return move;
        }

        // Prepare the pointers to loop over the bad captures
        cur    = moves;
        endCur = endBadMoves;

        stage = BAD_MOVES;
        [[fallthrough]];

    case BAD_MOVES :
    case QSEARCH :
    case EVASION :
        return select([]() { return true; });

    case PROBCUT :
        return select([&]() { return pos.see_ge(*cur, threshold); });

    default :
        assert(false);
        sf_unreachable();
    }
}

void MovePicker::skip_quiet_moves() {
    skipQuiets = true;
#ifdef USE_AVX512ICL
    if (stage == ROUTED_QUIETS)
        stage = BAD_MOVES;  // cur already points to the next deferred capture
#endif
    if (stage == BAD_MOVES || stage == GOOD_QUIET)
        endCur = endBadMoves = endBadCaptures;  // discards current-stage and bad quiet moves
}

}  // namespace Stockfish
