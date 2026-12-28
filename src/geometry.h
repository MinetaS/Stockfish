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

#ifndef GEOMETRY_H_INCLUDED
#define GEOMETRY_H_INCLUDED

#include <array>
#include <tuple>

#include "bitboard.h"
#include "types.h"

#ifdef USE_AVX512ICL

namespace Stockfish {
namespace Geometry {

constexpr auto Permuations = []() constexpr {
    constexpr std::array<std::tuple<i8, i8>, 64> offsets{{
      {2, -1},  {1, 0},   {2, 0},   {3, 0},   {4, 0},   {5, 0},   {6, 0},   {7, 0},    // N
      {2, 1},   {1, 1},   {2, 2},   {3, 3},   {4, 4},   {5, 5},   {6, 6},   {7, 7},    // NE
      {1, 2},   {0, 1},   {0, 2},   {0, 3},   {0, 4},   {0, 5},   {0, 6},   {0, 7},    // E
      {-1, 2},  {-1, 1},  {-2, 2},  {-3, 3},  {-4, 4},  {-5, 5},  {-6, 6},  {-7, 7},   // SE
      {-2, 1},  {-1, 0},  {-2, 0},  {-3, 0},  {-4, 0},  {-5, 0},  {-6, 0},  {-7, 0},   // S
      {-2, -1}, {-1, -1}, {-2, -2}, {-3, -3}, {-4, -4}, {-5, -5}, {-6, -6}, {-7, -7},  // SW
      {-1, -2}, {0, -1},  {0, -2},  {0, -3},  {0, -4},  {0, -5},  {0, -6},  {0, -7},   // W
      {1, -2},  {1, -1},  {2, -2},  {3, -3},  {4, -4},  {5, -5},  {6, -6},  {7, -7},   // NW
    }};

    std::array<std::array<Square, SQUARE_NB>, SQUARE_NB> permutations{};
    for (Square focus = SQ_A1; focus <= SQ_H8; ++focus)
    {
        for (int i = 0; i < 64; ++i)
        {
            const auto rank = static_cast<Rank>(rank_of(focus) + std::get<0>(offsets[i]));
            const auto file = static_cast<File>(file_of(focus) + std::get<1>(offsets[i]));
            permutations[focus][i] =
              (rank >= RANK_NB || file >= FILE_NB) ? SQ_NONE : make_square(file, rank);
        }
    }
    return permutations;
}();

struct ContactBit {
    static constexpr u8 from_piece_type(PieceType pt) {
        assert(PAWN <= pt && pt < KING);
        return 1 << (pt - PAWN);
    }

    static constexpr u8 Pawn           = 0x01;
    static constexpr u8 Knight         = 0x02;
    static constexpr u8 Bishop         = 0x04;
    static constexpr u8 Rook           = 0x08;
    static constexpr u8 Queen          = 0x10;
    static constexpr u8 NearWPawn      = 0x20;
    static constexpr u8 NearBPawn      = 0x40;
    static constexpr u8 NearPawnTarget = 0x80;

    static constexpr u8 NearPawns         = NearWPawn | NearBPawn;
    static constexpr u8 OrthogonalSliders = Rook | Queen;
    static constexpr u8 DiagonalSliders   = Bishop | Queen;
    static constexpr u8 NonQueenTargets   = Pawn | Knight | Bishop | Rook;
};

constexpr std::array<u8, PIECE_TYPE_NB> OutgoingTargets{
  0,
  ContactBit::Knight | ContactBit::Rook,            // PAWN
  ContactBit::NonQueenTargets | ContactBit::Queen,  // KNIGHT
  ContactBit::NonQueenTargets,                      // BISHOP
  ContactBit::NonQueenTargets,                      // ROOK
  ContactBit::NonQueenTargets | ContactBit::Queen,  // QUEEN
};

constexpr std::array<u8, PIECE_NB> ContactBits = {
  0,
  ContactBit::Pawn | ContactBit::NearWPawn,         // W_PAWN
  ContactBit::Knight | ContactBit::NearPawnTarget,  // W_KNIGHT
  ContactBit::Bishop,                               // W_BISHOP
  ContactBit::Rook | ContactBit::NearPawnTarget,    // W_ROOK
  ContactBit::Queen,                                // W_QUEEN
  0,                                                // W_KING
  0,
  0,
  ContactBit::Pawn | ContactBit::NearBPawn,         // B_PAWN
  ContactBit::Knight | ContactBit::NearPawnTarget,  // B_KNIGHT
  ContactBit::Bishop,                               // B_BISHOP
  ContactBit::Rook | ContactBit::NearPawnTarget,    // B_ROOK
  ContactBit::Queen,                                // B_QUEEN
  0,                                                // B_KING
};

struct alignas(32) SlotMask {
    std::array<u8, 16> outgoing, direct;
};

constexpr auto SlotMasks = [] {
    std::array<SlotMask, PIECE_NB> masks{};
    for (PieceType pt = PAWN; pt <= QUEEN; ++pt)
    {
        const u8 outgoing = pt == PAWN ? ContactBit::NearPawnTarget : OutgoingTargets[pt];

        // Same-type contacts are already counted as outgoing.
        u8 incoming = 0;
        for (PieceType attacker = PAWN; attacker <= QUEEN; ++attacker)
            if (attacker != pt && (OutgoingTargets[attacker] & ContactBit::from_piece_type(pt)))
                incoming |=
                  attacker == PAWN ? ContactBit::NearPawns : ContactBit::from_piece_type(attacker);

        // Each pair holds a knight slot and a ray slot, clockwise from north.
        for (int i = 0; i < 16; ++i)
        {
            u8 attackers = ContactBit::Knight;
            if (i % 4 == 1)
                attackers = ContactBit::OrthogonalSliders;
            else if (i % 4 == 3)
                attackers = ContactBit::DiagonalSliders
                          | (i == 3 || i == 15 ? ContactBit::NearBPawn : ContactBit::NearWPawn);

            for (Color c : {WHITE, BLACK})
            {
                const Piece pc = make_piece(c, pt);
                // Reversing the attack direction swaps pawn colors.
                if (attackers & ContactBits[~pc])
                    masks[pc].outgoing[i] = outgoing;
                masks[pc].direct[i] = masks[pc].outgoing[i] | (incoming & attackers);
            }
        }
    }
    return masks;
}();

inline u16 discovered_threats(__m512i contacts) {
    constexpr u64 Lines =
      (u64(ContactBit::DiagonalSliders) << 56) | (u64(ContactBit::OrthogonalSliders) << 24);
    constexpr u64 Both = (1ULL << 48) | (1ULL << 16);
    constexpr u64 Q    = Both * ContactBit::Queen;
    constexpr u64 BR   = Both * (ContactBit::Bishop | ContactBit::Rook);

    const __m512i sliders = _mm512_srli_epi32(contacts, 8);
    const __m512i toggle  = _mm512_and_si512(sliders, _mm512_set4_epi64(BR, BR, Q, Q));
    const __m512i allowed =
      _mm512_xor_si512(_mm512_set1_epi32(ContactBit::NonQueenTargets << 16), toggle);
    return _mm512_test_epi32_mask(contacts, _mm512_set1_epi64(Lines))
         & _mm512_test_epi32_mask(contacts, allowed);
}

}  // namespace Geometry
}  // namespace Stockfish

#endif  // USE_AVX512ICL

#endif  // GEOMETRY_H_INCLUDED
