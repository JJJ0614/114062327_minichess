#include <iostream>
#include <cstdint>
#include <cstdlib>
#include <algorithm>
#include <numeric>

#include "./114062327_state.hpp"
#include "config.hpp"
#include "../../policy/game_history.hpp"

/*------------------------------------------------------------
 * Global TT / killer / history tables (extern in state.hpp)
 *-----------------------------------------------------------*/
std::array<TTEntry, TT_SIZE>    g_tt;
std::array<uint64_t, TT_SIZE>   g_tt_keys;
Move                            g_killers[MAX_PLY][2];
int                             g_history[2][HIST_SQ][HIST_SQ] = {};


/*------------------------------------------------------------
 * Flat-index utilities
 * Every board scan uses a single sq = r*BOARD_W+c loop
 * instead of nested r/c loops.
 *-----------------------------------------------------------*/
namespace {

static constexpr int N_SQ = BOARD_H * BOARD_W;

inline int sq_r(int sq) { return sq / BOARD_W; }
inline int sq_c(int sq) { return sq % BOARD_W; }
inline bool on_board(int r, int c) {
    return (unsigned)r < (unsigned)BOARD_H &&
           (unsigned)c < (unsigned)BOARD_W;
}

// Locate king; returns flat square index or -1.
inline int king_sq(const char b[BOARD_H][BOARD_W]) {
    for (int sq = 0; sq < N_SQ; ++sq)
        if (b[sq_r(sq)][sq_c(sq)] == 6) return sq;
    return -1;
}

inline int pst_r(int owner, int r) { return owner == 0 ? r : BOARD_H - 1 - r; }
inline int pst_c(int owner, int c) { return owner == 0 ? c : BOARD_W  - 1 - c; }

} // namespace


/*------------------------------------------------------------
 * Evaluation tables
 *-----------------------------------------------------------*/
namespace tables {

const int mat_kp[7]     = {0, 100, 500, 320, 330, 900, 20000};
const int mat_simple[7] = {0,   1,   5,   3,   3,   9,   100};

// How strongly each piece benefits from being near the board center.
// Replaces lookup PSTs with a single formula: centrality * weight.
const int center_wt[7]  = {0, 0, 2, 7, 5, 4, 0};

// Zone-based king-attack weights.
// zone1 = Chebyshev distance 1 from enemy king, zone2 = distance 2.
const int zone1_wt[7]   = {0, 0, 8, 8, 6, 12, 0};
const int zone2_wt[7]   = {0, 0, 4, 4, 3,  6, 0};

} // namespace tables


/*------------------------------------------------------------
 * Endgame detection
 *-----------------------------------------------------------*/
bool State::is_endgame() const {
    int heavy = 0;
    for (int p = 0; p < 2 && heavy <= 1; ++p) {
        const auto& pb = this->board.board[p];
        for (int sq = 0; sq < N_SQ; ++sq) {
            int pt = pb[sq_r(sq)][sq_c(sq)];
            if (pt == 2 || pt == 5) ++heavy;
        }
    }
    return heavy <= 1;
}


/*------------------------------------------------------------
 * Per-side scoring helpers
 *-----------------------------------------------------------*/
namespace {

bool pawn_is_passed(const char foe[BOARD_H][BOARD_W], int side, int r, int c) {
    const int step = (side == 0) ? -1 : 1;
    for (int row = r + step; row >= 0 && row < BOARD_H; row += step)
        for (int dc = -1; dc <= 1; ++dc) {
            int fc = c + dc;
            if ((unsigned)fc < (unsigned)BOARD_W && foe[row][fc] == 1)
                return false;
        }
    return true;
}

// Positional score for a single piece, replacing PST lookup.
// Uses centralization (how close to the board center) and advancement.
inline int piece_pos_score(int pt, int pr, int pc, bool endgame) {
    using namespace tables;
    // row/col centrality: 0 at edge, 2 at center (for 6x5 board)
    int rc = std::min(pr, BOARD_H - 1 - pr);
    int cc = std::min(pc, BOARD_W - 1 - pc);

    if (pt == 1) {
        // Rank-indexed bonus: big spike at pre-promotion rank (pr=1), mild elsewhere
        static const int pawn_rank[BOARD_H] = {0, 44, 14, 7, 3, 0};
        return pawn_rank[pr] + cc * 5;
    }
    if (pt == 6) {
        // King: safety-first in midgame, centralize in endgame
        if (endgame)
            return (rc + cc) * 8;
        // Rank safety table: back rank safest, front rank most dangerous
        static const int king_rank[BOARD_H] = {-35, -20, -10,  2, 15, 25};
        int edge = std::max(0, 2 - cc);
        return king_rank[pr] + edge * 4;
    }
    // All other pieces: centralization bonus
    return center_wt[pt] * (rc + cc);
}

int tally_side(
    const char own[BOARD_H][BOARD_W],
    const char foe[BOARD_H][BOARD_W],
    int side, bool endgame,
    int foe_kr, int foe_kc
) {
    using namespace tables;
    int total = 0;
    for (int sq = 0; sq < N_SQ; ++sq) {
        int r = sq_r(sq), c = sq_c(sq);
        int pt = own[r][c];
        if (!pt) continue;

        total += mat_kp[pt];

        int pr = pst_r(side, r), pc = pst_c(side, c);
        total += piece_pos_score(pt, pr, pc, endgame);

        // Zone-based king attack: bonus for pieces within 2 squares of enemy king
        if (foe_kr >= 0 && pt != 6) {
            int cheby = std::max(std::abs(r - foe_kr), std::abs(c - foe_kc));
            if      (cheby <= 1) total += zone1_wt[pt];
            else if (cheby <= 2) total += zone2_wt[pt];
        }

        // Passed pawn: quadratic growth (rewards far-advanced pawns more)
        if (pt == 1 && pawn_is_passed(foe, side, r, c)) {
            int adv = BOARD_H - 1 - pr;
            total += 10 + adv * adv * 4;
        }
    }
    return total;
}

int tally_simple(const char own[BOARD_H][BOARD_W]) {
    int total = 0;
    for (int sq = 0; sq < N_SQ; ++sq)
        total += tables::mat_simple[(unsigned char)own[sq_r(sq)][sq_c(sq)]];
    return total;
}

// Two rooks on the board coordinate better than one; rook+queen also synergizes.
int bonus_rook_pair(const Board& bd, int persp) {
    int val = 0;
    for (int pl = 0; pl < 2; ++pl) {
        int sign = (pl == persp) ? 1 : -1;
        int rooks = 0, queens = 0;
        const auto& pb = bd.board[pl];
        for (int sq = 0; sq < N_SQ; ++sq) {
            int pt = pb[sq_r(sq)][sq_c(sq)];
            if (pt == 2) ++rooks;
            if (pt == 5) ++queens;
        }
        if (rooks >= 2)               val += sign * 35;
        else if (rooks >= 1 && queens) val += sign * 15;
    }
    return val;
}

// Two bishops cover both diagonal colors.
int bonus_bishop_pair(const Board& bd, int persp) {
    int val = 0;
    for (int pl = 0; pl < 2; ++pl) {
        int sign = (pl == persp) ? 1 : -1;
        int cnt  = 0;
        const auto& pb = bd.board[pl];
        for (int sq = 0; sq < N_SQ; ++sq)
            cnt += (pb[sq_r(sq)][sq_c(sq)] == 4) ? 1 : 0;
        if (cnt >= 2) val += sign * 30;
    }
    return val;
}

// Bishop activity: count reachable empty diagonal squares within 2 steps.
int bonus_bishop_activity(const Board& bd, int persp) {
    static const int bdr[4] = { 1,  1, -1, -1};
    static const int bdc[4] = { 1, -1,  1, -1};
    int val = 0;
    for (int pl = 0; pl < 2; ++pl) {
        const auto& pb = bd.board[pl];
        const auto& ob = bd.board[1 - pl];
        int sign = (pl == persp) ? 1 : -1;
        for (int sq = 0; sq < N_SQ; ++sq) {
            if (pb[sq_r(sq)][sq_c(sq)] != 4) continue;
            int r = sq_r(sq), c = sq_c(sq);
            for (int d = 0; d < 4; ++d) {
                for (int step = 1; step <= 2; ++step) {
                    int nr = r + bdr[d] * step, nc = c + bdc[d] * step;
                    if (!on_board(nr, nc) || pb[nr][nc]) break;
                    val += sign * 4;
                    if (ob[nr][nc]) break;
                }
            }
        }
    }
    return val;
}

// Pawn chain: reward pawns protected diagonally by a friendly pawn.
// Isolated pawns (no neighbor files at all) are penalized.
int bonus_pawn_chain(const Board& bd, int persp) {
    int val = 0;
    for (int pl = 0; pl < 2; ++pl) {
        const auto& pb = bd.board[pl];
        int sign   = (pl == persp) ? 1 : -1;
        int def_dr = (pl == 0) ? 1 : -1;   // friendly pawn behind defends from this direction
        for (int r = 0; r < BOARD_H; ++r) {
            for (int c = 0; c < BOARD_W; ++c) {
                if (pb[r][c] != 1) continue;
                int br = r + def_dr;
                if (br >= 0 && br < BOARD_H) {
                    if ((c > 0         && pb[br][c-1] == 1) ||
                        (c < BOARD_W-1 && pb[br][c+1] == 1))
                        val += sign * 12;
                }
                bool has_nbr = false;
                for (int rr = 0; rr < BOARD_H && !has_nbr; ++rr)
                    has_nbr = (c > 0         && pb[rr][c-1] == 1) ||
                              (c < BOARD_W-1 && pb[rr][c+1] == 1);
                if (!has_nbr) val += sign * -20;
            }
        }
    }
    return val;
}

// Minor piece activity: bonus for knights/bishops in opponent's half,
// penalty if they can be attacked by an enemy pawn.
int bonus_minor_activity(const Board& bd, int persp) {
    int val = 0;
    for (int pl = 0; pl < 2; ++pl) {
        const auto& pb = bd.board[pl];
        const auto& ob = bd.board[1 - pl];
        int sign   = (pl == persp) ? 1 : -1;
        int atk_dr = (pl == 0) ? -1 : 1;   // enemy pawns threaten from this row offset
        for (int r = 0; r < BOARD_H; ++r) {
            for (int c = 0; c < BOARD_W; ++c) {
                int pt = pb[r][c];
                if (pt != 3 && pt != 4) continue;
                bool in_opp = (pl == 0) ? (r < BOARD_H / 2) : (r >= BOARD_H / 2);
                if (in_opp) val += sign * 10;
                int ar = r + atk_dr;
                if (ar >= 0 && ar < BOARD_H)
                    if ((c > 0         && ob[ar][c-1] == 1) ||
                        (c < BOARD_W-1 && ob[ar][c+1] == 1))
                        val += sign * -8;
            }
        }
    }
    return val;
}

} // namespace


/*------------------------------------------------------------
 * evaluate()
 *-----------------------------------------------------------*/
int State::evaluate(bool use_kp_eval, bool use_mobility, const GameHistory* history) {
    (void)history;

    if (this->game_state == WIN) return P_MAX;

    const auto& sb = this->board.board[this->player];
    const auto& ob = this->board.board[1 - this->player];
    bool eg = is_endgame();

    int s_score, o_score;
    if (use_kp_eval) {
        int ks = king_sq(sb), ko = king_sq(ob);
        int skr = (ks >= 0) ? sq_r(ks) : -1, skc = (ks >= 0) ? sq_c(ks) : -1;
        int okr = (ko >= 0) ? sq_r(ko) : -1, okc = (ko >= 0) ? sq_c(ko) : -1;
        s_score = tally_side(sb, ob, this->player,       eg, okr, okc);
        o_score = tally_side(ob, sb, 1 - this->player,   eg, skr, skc);
    } else {
        s_score = tally_simple(sb);
        o_score = tally_simple(ob);
    }

    int bonus = 0;
    if (use_mobility) {
        int s_mob = (int)this->legal_actions.size();
        State* tmp = new State(this->board, 1 - this->player);
        tmp->get_legal_actions();
        int o_mob = (int)tmp->legal_actions.size();
        delete tmp;
        bonus += 3 * (s_mob - o_mob);
    }

    if (use_kp_eval) {
        bonus += bonus_rook_pair(this->board, this->player);
        bonus += bonus_bishop_pair(this->board, this->player);
        bonus += bonus_bishop_activity(this->board, this->player);
        bonus += bonus_pawn_chain(this->board, this->player);
        bonus += bonus_minor_activity(this->board, this->player);
    }

    return s_score - o_score + bonus;
}


/*------------------------------------------------------------
 * Zobrist hashing  (splitmix64-based initialiser)
 *-----------------------------------------------------------*/
namespace {

uint64_t zob_piece[2][7][BOARD_H][BOARD_W];
uint64_t zob_side;
bool     zob_ready = false;

uint64_t splitmix(uint64_t& s) {
    s += 0x9e3779b97f4a7c15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

void init_zob() {
    uint64_t seed = 0x3A6EF12B8C905D47ULL;
    for (int p = 0; p < 2; ++p)
        for (int t = 0; t < 7; ++t)
            for (int r = 0; r < BOARD_H; ++r)
                for (int c = 0; c < BOARD_W; ++c)
                    zob_piece[p][t][r][c] = splitmix(seed);
    zob_side  = splitmix(seed);
    zob_ready = true;
}

} // namespace

uint64_t State::compute_hash_full() const {
    if (!zob_ready) init_zob();
    uint64_t h = this->player ? zob_side : 0ULL;
    for (int p = 0; p < 2; ++p)
        for (int sq = 0; sq < N_SQ; ++sq) {
            int pt = this->board.board[p][sq_r(sq)][sq_c(sq)];
            if (pt) h ^= zob_piece[p][pt][sq_r(sq)][sq_c(sq)];
        }
    return h;
}


/*------------------------------------------------------------
 * next_state() — apply move, return new State
 *-----------------------------------------------------------*/
State* State::next_state(const Move& mv) {
    if (!zob_ready) init_zob();

    int p = this->player, q = 1 - p;
    Board nb  = this->board;
    int fr = mv.first.first,  fc = mv.first.second;
    int tr = mv.second.first, tc = mv.second.second;

    int8_t orig = nb.board[p][fr][fc];
    int8_t dest = (orig == 1 && (tr == 0 || tr == BOARD_H - 1)) ? 5 : orig;

    uint64_t h = this->hash() ^ zob_side;
    h ^= zob_piece[p][orig][fr][fc];

    int8_t cap = nb.board[q][tr][tc];
    if (cap) {
        h ^= zob_piece[q][cap][tr][tc];
        nb.board[q][tr][tc] = 0;
    }

    h ^= zob_piece[p][dest][tr][tc];
    nb.board[p][fr][fc] = 0;
    nb.board[p][tr][tc] = dest;

    State* ns       = new State(nb, q);
    ns->zobrist_hash  = h;
    ns->zobrist_valid = true;
    return ns;
}


/*------------------------------------------------------------
 * Move scoring & ordering
 *
 * Priority groups (highest first):
 *   0. TT best move
 *   1. Promotions + captures  — sorted by gain formula (no lookup table)
 *   2. Killer quiet moves
 *   3. History-scored quiets  — sorted by history score
 *   4. Remaining quiets
 *-----------------------------------------------------------*/
namespace {

// Per-piece capture weights (replaces 7×7 MVV-LVA table).
const int capt_val[7] = {0, 1, 5, 3, 3, 9, 100};

inline int capture_priority(int vic, int att) {
    return capt_val[vic] * 16 - capt_val[att];
}

} // namespace

int State::move_score_fast(const Move& m, int okr, int okc) const {
    int fr = m.first.first,  fc = m.first.second;
    int tr = m.second.first, tc = m.second.second;
    int att = this->board.board[this->player][fr][fc];
    int vic = this->board.board[1 - this->player][tr][tc];
    if (att <= 0) return 0;

    bool is_promo = (att == 1) && (tr == (this->player == 0 ? 0 : BOARD_H - 1));
    if (is_promo && vic > 0) return 12000 + capture_priority(vic, att);
    if (vic > 0)             return 8000  + capture_priority(vic, att);
    if (is_promo)            return 9500;

    if (att == 1) {
        int adv = (this->player == 0) ? (BOARD_H - 1 - tr) : tr;
        return adv * 12;
    }
    if (okr >= 0 && att != 6) {
        int before = std::max(std::abs(fr - okr), std::abs(fc - okc));
        int after  = std::max(std::abs(tr - okr), std::abs(tc - okc));
        return std::max(0, (before - after) * 25);
    }
    return 0;
}

int State::move_score(const Move& m) const {
    int ko = king_sq(this->board.board[1 - this->player]);
    return move_score_fast(m, (ko >= 0) ? sq_r(ko) : -1,
                              (ko >= 0) ? sq_c(ko) : -1);
}

void State::order_moves(int ply) {
    Move tt_best({-1,-1},{-1,-1});
    if (TTEntry* tte = tt_probe(this->hash())) tt_best = tte->best_move;

    const int me = this->player, you = 1 - me;

    // Five groups assembled in priority order.
    std::vector<Move> g0, g2, g4;
    std::vector<std::pair<int,Move>> g1, g3;

    for (const Move& mv : legal_actions) {
        if (mv == tt_best) { g0.push_back(mv); continue; }

        int fr = mv.first.first,  fc = mv.first.second;
        int tr = mv.second.first, tc = mv.second.second;
        int att = this->board.board[me][fr][fc];
        int vic = this->board.board[you][tr][tc];
        bool promo = (att == 1) && (tr == (me == 0 ? 0 : BOARD_H - 1));

        if (promo || vic > 0) {
            int pri;
            if (promo && vic > 0)
                pri = 12000 + capture_priority(vic, att);  // promoting capture: highest
            else if (vic > 0)
                pri = 8000 + capture_priority(vic, att);   // regular capture
            else
                pri = 9500;                                 // plain promotion: above captures (minichess promotions = +800cp)
            g1.emplace_back(pri, mv);
        } else if (ply < MAX_PLY && killer_match(ply, mv)) {
            g2.push_back(mv);
        } else {
            int h = g_history[me][fr * BOARD_W + fc][tr * BOARD_W + tc];
            if (h > 0) g3.emplace_back(h, mv);
            else       g4.push_back(mv);
        }
    }

    std::sort(g1.begin(), g1.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
    std::sort(g3.begin(), g3.end(), [](const auto& a, const auto& b){ return a.first > b.first; });

    legal_actions.clear();
    for (auto& mv       : g0) legal_actions.push_back(mv);
    for (auto& [p, mv]  : g1) legal_actions.push_back(mv);
    for (auto& mv       : g2) legal_actions.push_back(mv);
    for (auto& [h, mv]  : g3) legal_actions.push_back(mv);
    for (auto& mv       : g4) legal_actions.push_back(mv);
}


/*------------------------------------------------------------
 * Move generation — naive (array-based)
 *
 * A single expand_moves() handles all non-pawn piece types.
 * slides=true  → ray (rook/bishop/queen)
 * slides=false → single step (knight/king)
 * Queen and king share DIR_ALL8; they differ only in slides.
 *-----------------------------------------------------------*/
namespace {

using NB = char[BOARD_H][BOARD_W];

const int DIR_ORTH[4][2] = {{0,1},{0,-1},{1,0},{-1,0}};
const int DIR_DIAG[4][2] = {{1,1},{1,-1},{-1,1},{-1,-1}};
const int DIR_KNGT[8][2] = {{2,1},{2,-1},{-2,1},{-2,-1},{1,2},{1,-2},{-1,2},{-1,-2}};
const int DIR_ALL8[8][2] = {{1,0},{0,1},{-1,0},{0,-1},{1,1},{1,-1},{-1,1},{-1,-1}};

bool expand_moves(int r, int c,
                  const int dirs[][2], int n, bool slides,
                  const NB& own, const NB& foe,
                  std::vector<Move>& out) {
    for (int d = 0; d < n; ++d) {
        int cr = r + dirs[d][0], cc = c + dirs[d][1];
        while (on_board(cr, cc)) {
            if (own[cr][cc]) break;
            out.emplace_back(Point(r,c), Point(cr,cc));
            int v = foe[cr][cc];
            if (v) { if (v == 6) return true; break; }
            if (!slides) break;
            cr += dirs[d][0]; cc += dirs[d][1];
        }
    }
    return false;
}

bool pawn_expand(int r, int c, int side, const NB& own, const NB& foe, std::vector<Move>& out) {
    int nr = r + (side == 0 ? -1 : 1);
    if ((unsigned)nr >= (unsigned)BOARD_H) return false;
    if (!foe[nr][c] && !own[nr][c])
        out.emplace_back(Point(r,c), Point(nr,c));
    for (int dc : {1, -1}) {
        int nc = c + dc;
        if ((unsigned)nc >= (unsigned)BOARD_W) continue;
        int v = foe[nr][nc];
        if (v <= 0) continue;
        out.emplace_back(Point(r,c), Point(nr,nc));
        if (v == 6) return true;
    }
    return false;
}

} // namespace

void State::get_legal_actions_naive() {
    this->game_state = NONE;
    std::vector<Move> moves;
    moves.reserve(64);

    const auto& sb = this->board.board[this->player];
    const auto& ob = this->board.board[1 - this->player];

    for (int sq = 0; sq < N_SQ; ++sq) {
        int r = sq_r(sq), c = sq_c(sq);
        int pt = sb[r][c];
        if (!pt) continue;

        bool hit = false;
        switch (pt) {
            case 1: hit = pawn_expand(r, c, this->player, sb, ob, moves); break;
            case 2: hit = expand_moves(r, c, DIR_ORTH, 4, true,  sb, ob, moves); break;
            case 4: hit = expand_moves(r, c, DIR_DIAG, 4, true,  sb, ob, moves); break;
            case 5: hit = expand_moves(r, c, DIR_ALL8, 8, true,  sb, ob, moves); break;
            case 3: hit = expand_moves(r, c, DIR_KNGT, 8, false, sb, ob, moves); break;
            case 6: hit = expand_moves(r, c, DIR_ALL8, 8, false, sb, ob, moves); break;
        }
        if (hit) {
            this->game_state = WIN;
            this->legal_actions = std::move(moves);
            return;
        }
    }

    this->legal_actions = std::move(moves);
    if (this->legal_actions.empty()) this->game_state = DRAW;
}


/*------------------------------------------------------------
 * Move generation — bitboard
 *-----------------------------------------------------------*/
#define BB_SQ(r, c)  ((r) * BOARD_W + (c))
#define BB_ROW(sq)   ((sq) / BOARD_W)
#define BB_COL(sq)   ((sq) % BOARD_W)

namespace {

uint32_t bb_kn[30];
uint32_t bb_ki[30];
uint32_t bb_pp[2][30];
uint32_t bb_pc[2][30];
bool     bb_ready = false;

const int bb_sdr[8] = {0,  0,  1, -1,  1,  1, -1, -1};
const int bb_sdc[8] = {1, -1,  0,  0,  1, -1,  1, -1};

void bb_init() {
    static const int KN[8][2] = {{2,1},{2,-1},{-2,1},{-2,-1},{1,2},{1,-2},{-1,2},{-1,-2}};
    static const int KI[8][2] = {{1,0},{0,1},{-1,0},{0,-1},{1,1},{1,-1},{-1,1},{-1,-1}};

    for (int sq = 0; sq < 30; ++sq) {
        int r = BB_ROW(sq), c = BB_COL(sq);
        bb_kn[sq] = bb_ki[sq] = 0;
        bb_pp[0][sq] = bb_pp[1][sq] = 0;
        bb_pc[0][sq] = bb_pc[1][sq] = 0;

        for (auto& d : KN) {
            int nr = r+d[0], nc = c+d[1];
            if (nr>=0&&nr<BOARD_H&&nc>=0&&nc<BOARD_W) bb_kn[sq] |= 1u<<BB_SQ(nr,nc);
        }
        for (auto& d : KI) {
            int nr = r+d[0], nc = c+d[1];
            if (nr>=0&&nr<BOARD_H&&nc>=0&&nc<BOARD_W) bb_ki[sq] |= 1u<<BB_SQ(nr,nc);
        }

        if (r > 0) {
            bb_pp[0][sq] = 1u << BB_SQ(r-1,c);
            if (c > 0)         bb_pc[0][sq] |= 1u << BB_SQ(r-1,c-1);
            if (c < BOARD_W-1) bb_pc[0][sq] |= 1u << BB_SQ(r-1,c+1);
        }
        if (r < BOARD_H-1) {
            bb_pp[1][sq] = 1u << BB_SQ(r+1,c);
            if (c > 0)         bb_pc[1][sq] |= 1u << BB_SQ(r+1,c-1);
            if (c < BOARD_W-1) bb_pc[1][sq] |= 1u << BB_SQ(r+1,c+1);
        }
    }
    bb_ready = true;
}

} // namespace

void State::get_legal_actions_bitboard() {
    if (!bb_ready) bb_init();

    this->game_state = NONE;
    this->legal_actions.clear();
    this->legal_actions.reserve(64);

    int me = this->player, you = 1 - me;

    uint32_t my_bb = 0, yo_bb = 0;
    int my_pt[30] = {}, yo_pt[30] = {};

    for (int sq = 0; sq < 30; ++sq) {
        int r = BB_ROW(sq), c = BB_COL(sq);
        if (int pt = this->board.board[me][r][c])  { my_bb |= 1u<<sq; my_pt[sq] = pt; }
        if (int pt = this->board.board[you][r][c]) { yo_bb |= 1u<<sq; yo_pt[sq] = pt; }
    }

    uint32_t all = my_bb | yo_bb;

    for (uint32_t rem = my_bb; rem; ) {
        int sq = __builtin_ctz(rem);
        rem &= rem - 1;
        int r = BB_ROW(sq), c = BB_COL(sq);
        int pt = my_pt[sq];
        uint32_t tgt = 0;

        switch (pt) {
            case 1: {
                uint32_t push = bb_pp[me][sq] & ~all;
                uint32_t cap  = bb_pc[me][sq] & yo_bb;
                for (uint32_t x = cap; x; ) {
                    int to = __builtin_ctz(x); x &= x-1;
                    if (yo_pt[to] == 6) {
                        this->game_state = WIN;
                        this->legal_actions.emplace_back(Point(r,c), Point(BB_ROW(to),BB_COL(to)));
                        return;
                    }
                }
                tgt = push | cap;
                break;
            }
            case 3: {
                tgt = bb_kn[sq] & ~my_bb;
                for (uint32_t x = tgt & yo_bb; x; ) {
                    int to = __builtin_ctz(x); x &= x-1;
                    if (yo_pt[to] == 6) {
                        this->game_state = WIN;
                        this->legal_actions.emplace_back(Point(r,c), Point(BB_ROW(to),BB_COL(to)));
                        return;
                    }
                }
                break;
            }
            case 6: {
                tgt = bb_ki[sq] & ~my_bb;
                for (uint32_t x = tgt & yo_bb; x; ) {
                    int to = __builtin_ctz(x); x &= x-1;
                    if (yo_pt[to] == 6) {
                        this->game_state = WIN;
                        this->legal_actions.emplace_back(Point(r,c), Point(BB_ROW(to),BB_COL(to)));
                        return;
                    }
                }
                break;
            }
            case 2: case 4: case 5: {
                int d0 = (pt == 4) ? 4 : 0;
                int d1 = (pt == 2) ? 4 : 8;
                for (int d = d0; d < d1; ++d) {
                    int cr = r + bb_sdr[d], cc = c + bb_sdc[d];
                    while (cr>=0&&cr<BOARD_H&&cc>=0&&cc<BOARD_W) {
                        int to = BB_SQ(cr,cc);
                        uint32_t tb = 1u << to;
                        if (my_bb & tb) break;
                        if ((yo_bb & tb) && yo_pt[to] == 6) {
                            this->game_state = WIN;
                            this->legal_actions.emplace_back(Point(r,c), Point(cr,cc));
                            return;
                        }
                        tgt |= tb;
                        if (yo_bb & tb) break;
                        cr += bb_sdr[d]; cc += bb_sdc[d];
                    }
                }
                break;
            }
        }

        for (uint32_t x = tgt; x; ) {
            int to = __builtin_ctz(x); x &= x-1;
            this->legal_actions.emplace_back(Point(r,c), Point(BB_ROW(to),BB_COL(to)));
        }
    }

    if (this->legal_actions.empty()) this->game_state = DRAW;
}

void State::get_legal_actions() {
#ifdef USE_BITBOARD
    get_legal_actions_bitboard();
#else
    get_legal_actions_naive();
#endif
}


/*------------------------------------------------------------
 * Output / protocol encoding
 *-----------------------------------------------------------*/
namespace {
const char piece_unicode[2][7][5] = {
    {" ", "♙", "♖", "♘", "♗", "♕", "♔"},
    {" ", "♟", "♜", "♞", "♝", "♛", "♚"}
};
} // namespace

std::string State::encode_output() const {
    std::string out;
    out.reserve(BOARD_H * (BOARD_W * 4 + 1));
    for (int r = 0; r < BOARD_H; ++r) {
        for (int c = 0; c < BOARD_W; ++c) {
            int w = board.board[0][r][c], b = board.board[1][r][c];
            out += w ? piece_unicode[0][w] : (b ? piece_unicode[1][b] : " ");
            out += ' ';
        }
        out += '\n';
    }
    return out;
}

std::string State::encode_state() {
    std::string out;
    out += std::to_string(this->player);
    out += '\n';
    for (int pl = 0; pl < 2; ++pl) {
        for (int r = 0; r < BOARD_H; ++r) {
            for (int c = 0; c < BOARD_W; ++c) {
                out += std::to_string(int(this->board.board[pl][r][c]));
                out += ' ';
            }
            out += '\n';
        }
        out += '\n';
    }
    return out;
}

BaseState* State::create_null_state() const {
    State* s = new State(this->board, 1 - this->player);
    s->get_legal_actions();
    return s;
}


/*------------------------------------------------------------
 * Board FEN-like serialization
 *-----------------------------------------------------------*/
namespace {
const char pc_up[] = ".PRNBQK";
const char pc_lo[] = ".prnbqk";
} // namespace

std::string State::encode_board() const {
    std::string out;
    out.reserve(BOARD_H * (BOARD_W + 1));
    for (int r = 0; r < BOARD_H; ++r) {
        if (r) out += '/';
        for (int c = 0; c < BOARD_W; ++c) {
            int w = board.board[0][r][c], b = board.board[1][r][c];
            if      (w > 0 && w <= 6) out += pc_up[w];
            else if (b > 0 && b <= 6) out += pc_lo[b];
            else                       out += '.';
        }
    }
    return out;
}

void State::decode_board(const std::string& s, int side) {
    player        = side;
    game_state    = UNKNOWN;
    zobrist_valid = false;
    board         = Board{};
    int r = 0, c = 0;
    for (char ch : s) {
        if (ch == '/') { ++r; c = 0; continue; }
        if (r >= BOARD_H || c >= BOARD_W) break;
        if (ch >= 'A' && ch <= 'Z') {
            for (int p = 1; p <= 6; ++p)
                if (pc_up[p] == ch) { board.board[0][r][c] = p; break; }
        } else if (ch >= 'a' && ch <= 'z') {
            for (int p = 1; p <= 6; ++p)
                if (pc_lo[p] == ch) { board.board[1][r][c] = p; break; }
        }
        ++c;
    }
    get_legal_actions();
}


/*------------------------------------------------------------
 * Cell display
 *-----------------------------------------------------------*/
std::string State::cell_display(int row, int col) const {
    int w = board.board[0][row][col], b = board.board[1][row][col];
    if (w) return std::string(" ") + pc_up[w] + " ";
    if (b) return std::string(" ") + pc_lo[b] + " ";
    return " . ";
}


/*------------------------------------------------------------
 * Repetition detection
 *-----------------------------------------------------------*/
bool State::check_repetition(const GameHistory& history, int& out_score) const {
    if (history.count(hash()) >= 2) {
        out_score = 0;
        return true;
    }
    return false;
}
