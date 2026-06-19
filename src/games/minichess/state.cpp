#include <iostream>
#include <sstream>
#include <cstdint>
#include <cstdlib>
#include <algorithm>

#include "./state.hpp"
#include "config.hpp"
#include "../../policy/game_history.hpp"

/*============================================================
 * Section 0: Global search-support tables
 *
 * Declared `extern` in state.hpp, defined once here.
 *============================================================*/
std::array<TTEntry, TT_SIZE>    g_tt;
std::array<uint64_t, TT_SIZE>   g_tt_keys;
Move                            g_killers[MAX_PLY][2];
int                             g_history[2][HIST_SQ][HIST_SQ] = {};


/*============================================================
 * Section 1: Small shared helpers
 *
 * Logic that was previously duplicated inline (king lookup
 * shows up three separate times in the original file) is
 * factored out here so each call site just calls a function.
 *============================================================*/
namespace {

// Locate a player's king on the board. Returns {-1,-1} if absent.
inline std::pair<int,int> find_king(const char board[BOARD_H][BOARD_W]){
    for(int r = 0; r < BOARD_H; r++){
        for(int c = 0; c < BOARD_W; c++){
            if(board[r][c] == 6) return {r, c};
        }
    }
    return {-1, -1};
}

inline int pst_row_for_player(int owner, int r){
    return owner == 0 ? r : BOARD_H - 1 - r;
}

inline int pst_col_for_player(int owner, int c){
    return owner == 0 ? c : BOARD_W - 1 - c;
}

} // namespace


/*============================================================
 * Section 2: Static evaluation data (material, PST, tropism)
 *============================================================*/
namespace eval_tables {

// Material values — large enough that PST bonuses are secondary.
// Index: 0=empty, 1=Pawn, 2=Rook, 3=Knight, 4=Bishop, 5=Queen, 6=King
const int kp_material[7]     = {0, 100, 500, 320, 330, 900, 20000};
const int simple_material[7] = {0,   1,   5,   3,   3,   9,   100};

// Piece-Square Tables (white perspective; mirrored for black).
// Values are intentionally small relative to material so they
// guide positioning without overriding material decisions.
const int pst[6][BOARD_H][BOARD_W] = {
    // Pawn: reward advancement and center control
    {{ 0,  0,  0,  0,  0}, {50, 50, 50, 50, 50}, {10, 15, 20, 15, 10},
     { 5,  8, 12,  8,  5}, { 0,  3,  5,  3,  0}, { 0,  0,  0,  0,  0}},
    // Rook: open files and 7th rank
    {{ 5,  5,  5,  5,  5}, {10, 10, 10, 10, 10}, { 0,  0,  3,  0,  0},
     { 0,  0,  3,  0,  0}, {-3,  0,  3,  0, -3}, { 0,  0,  0,  0,  0}},
    // Knight: centralization
    {{-20,-10,  0,-10,-20}, {-10,  5, 10,  5,-10}, {  0, 10, 15, 10,  0},
     {  0, 10, 15, 10,  0}, {-10,  5, 10,  5,-10}, {-20,-10,  0,-10,-20}},
    // Bishop: long diagonals
    {{-10,  0,  0,  0,-10}, {  0, 10, 12, 10,  0}, {  0, 12, 12, 12,  0},
     {  0, 12, 12, 12,  0}, {  0, 10, 12, 10,  0}, {-10,  0,  0,  0,-10}},
    // Queen: centralize
    {{-10, -5,  0, -5,-10}, { -5,  5, 10,  5, -5}, {  0, 10, 15, 10,  0},
     {  0, 10, 15, 10,  0}, { -5,  5, 10,  5, -5}, {-10, -5,  0, -5,-10}},
    // King middlegame: stay back and safe
    {{-30,-30,-40,-30,-30}, {-20,-20,-30,-20,-20}, {-10,-10,-20,-10,-10},
     { -5, -5,-10, -5, -5}, { 10, 15,  0, 15, 10}, { 20, 25, 10, 25, 20}},
};

// King-safety PST — middlegame only (mirrors pst[5] above).
const int king_safety_pst[BOARD_H][BOARD_W] = {
    {-30,-30,-40,-30,-30},
    {-20,-20,-30,-20,-20},
    {-10,-10,-20,-10,-10},
    { -5, -5,-10, -5, -5},
    { 10, 15,  0, 15, 10},
    { 20, 25, 10, 25, 20},
};

// King endgame PST: centralise instead of hiding in the corner.
const int king_endgame_pst[BOARD_H][BOARD_W] = {
    {-10, -5,  0, -5,-10},
    { -5, 10, 15, 10, -5},
    {  0, 15, 20, 15,  0},
    {  0, 15, 20, 15,  0},
    { -5, 10, 15, 10, -5},
    {-10, -5,  0, -5,-10},
};

// King tropism: reward attacking pieces close to the enemy king.
const int tropism_w[7] = {0, 0, 4, 4, 3, 6, 0};

inline int king_tropism(int piece_type, int pr, int pc, int ekr, int ekc){
    int dist = std::max(std::abs(pr - ekr), std::abs(pc - ekc));
    if(dist <= 2){
        return tropism_w[piece_type] * (3 - dist);
    }
    return 0;
}

} // namespace eval_tables


/*============================================================
 * Section 3: Endgame detection
 *
 * We are in the endgame when the total heavy (rook/queen)
 * material on the board drops to one piece or fewer.
 *============================================================*/
bool State::is_endgame() const {
    int heavy = 0;
    for(int p = 0; p < 2; p++){
        for(int r = 0; r < BOARD_H; r++){
            for(int c = 0; c < BOARD_W; c++){
                int piece = board.board[p][r][c];
                if(piece == 2 || piece == 5) heavy++; // rook or queen
            }
        }
    }
    return heavy <= 1;
}


/*============================================================
 * Section 4: Helpers used only by evaluate()
 *============================================================*/
namespace {

// True if the pawn at (r,c) owned by `owner` has no enemy pawn
// blocking its file or adjacent files between it and promotion.
bool is_passed_pawn(
    const char enemy_board[BOARD_H][BOARD_W],
    int owner, int r, int c
){
    int dir = (owner == 0) ? -1 : 1; // player 0 marches toward row 0
    for(int ahead = r + dir; ahead >= 0 && ahead < BOARD_H; ahead += dir){
        for(int dc = -1; dc <= 1; dc++){
            int fc = c + dc;
            if(fc >= 0 && fc < BOARD_W && enemy_board[ahead][fc] == 1){
                return false;
            }
        }
    }
    return true;
}

int passed_pawn_bonus(int owner, int r){
    int rows_left = (owner == 0) ? r : (BOARD_H - 1 - r);
    return 20 + (BOARD_H - rows_left) * 15;
}

// Score one side's pieces (material + PST + tropism + passed pawns)
// from the perspective of `owner`, with `enemy_kr/kc` as the
// opposing king's square (or -1 if unknown).
int score_side(
    const char owning_board[BOARD_H][BOARD_W],
    const char enemy_board[BOARD_H][BOARD_W],
    int owner, bool endgame, int enemy_kr, int enemy_kc
){
    using namespace eval_tables;
    int score = 0;
    for(int r = 0; r < BOARD_H; r++){
        for(int c = 0; c < BOARD_W; c++){
            int piece = owning_board[r][c];
            if(!piece) continue;

            score += kp_material[piece];
            int pr = pst_row_for_player(owner, r);
            int pc = pst_col_for_player(owner, c);

            if(piece == 6){
                score += endgame ? king_endgame_pst[pr][pc] : king_safety_pst[pr][pc];
            } else {
                score += pst[piece - 1][pr][pc];
            }

            if(enemy_kr >= 0){
                score += king_tropism(piece, r, c, enemy_kr, enemy_kc);
            }

            if(piece == 1 && is_passed_pawn(enemy_board, owner, r, c)){
                score += passed_pawn_bonus(owner, r);
            }
        }
    }
    return score;
}

// Material-only fallback used when use_kp_eval == false.
int score_side_simple(const char owning_board[BOARD_H][BOARD_W]){
    using namespace eval_tables;
    int score = 0;
    for(int r = 0; r < BOARD_H; r++){
        for(int c = 0; c < BOARD_W; c++){
            int piece = owning_board[r][c];
            if(piece) score += simple_material[piece];
        }
    }
    return score;
}

// Rook on the 7th rank (from the rook owner's perspective) is
// dangerous — can trap the king and win material.
int rook_on_seventh_bonus(const Board& board, int perspective_player){
    int bonus = 0;
    for(int pl = 0; pl < 2; pl++){
        auto& pb = board.board[pl];
        int sign = (pl == perspective_player) ? 1 : -1;
        int seventh_rank = (pl == 0) ? 1 : BOARD_H - 2;
        for(int c = 0; c < BOARD_W; c++){
            if(pb[seventh_rank][c] == 2){
                bonus += sign * 40;
            }
        }
    }
    return bonus;
}

// Two bishops cover both diagonal colors — significant advantage.
int bishop_pair_bonus(const Board& board, int perspective_player){
    int bonus = 0;
    for(int pl = 0; pl < 2; pl++){
        auto& pb = board.board[pl];
        int sign = (pl == perspective_player) ? 1 : -1;
        int bishops = 0;
        for(int r = 0; r < BOARD_H; r++)
            for(int c = 0; c < BOARD_W; c++)
                if(pb[r][c] == 4) bishops++;
        if(bishops >= 2) bonus += sign * 30;
    }
    return bonus;
}

// Rook on open file (no pawns) gets +20; semi-open (no own pawn) gets +10.
int rook_open_file_bonus(const Board& board, int perspective_player){
    int bonus = 0;
    for(int pl = 0; pl < 2; pl++){
        auto& pb  = board.board[pl];
        auto& ob  = board.board[1 - pl];
        int sign  = (pl == perspective_player) ? 1 : -1;
        for(int r = 0; r < BOARD_H; r++){
            for(int c = 0; c < BOARD_W; c++){
                if(pb[r][c] != 2) continue;
                bool own_pawn = false, opp_pawn = false;
                for(int rr = 0; rr < BOARD_H; rr++){
                    if(pb[rr][c] == 1) own_pawn = true;
                    if(ob[rr][c] == 1) opp_pawn = true;
                }
                if(!own_pawn && !opp_pawn) bonus += sign * 20;
                else if(!own_pawn)          bonus += sign * 10;
            }
        }
    }
    return bonus;
}

// Knight outpost: knight in opponent's half with no enemy pawn able to
// attack it. Worth +15; +25 if also defended by a friendly pawn.
// Outpost knights are very stable and exert long-term pressure.
int knight_outpost_bonus(const Board& board, int perspective_player){
    int bonus = 0;
    for(int pl = 0; pl < 2; pl++){
        auto& pb   = board.board[pl];
        auto& ob   = board.board[1 - pl];
        int sign   = (pl == perspective_player) ? 1 : -1;
        // Opponent pawn at (r + threat_dr, c±1) can push the knight away.
        // Own pawn    at (r + defend_dr, c±1) defends the outpost square.
        int threat_dr = (pl == 0) ? -1 : 1;   // row of threatening opp pawn relative to knight
        int defend_dr = (pl == 0) ?  1 : -1;  // row of defending own pawn relative to knight

        for(int r = 0; r < BOARD_H; r++){
            for(int c = 0; c < BOARD_W; c++){
                if(pb[r][c] != 3) continue;

                // Must be in opponent's half of the board
                bool in_opp_half = (pl == 0) ? (r < BOARD_H / 2) : (r >= BOARD_H / 2);
                if(!in_opp_half) continue;

                // No enemy pawn on adjacent file one row in threat direction
                int tr = r + threat_dr;
                bool safe = true;
                if(tr >= 0 && tr < BOARD_H){
                    for(int dc : {-1, 1}){
                        int tc = c + dc;
                        if(tc >= 0 && tc < BOARD_W && ob[tr][tc] == 1){
                            safe = false; break;
                        }
                    }
                }
                if(!safe) continue;

                // Base bonus; upgrade if defended by own pawn
                int sq_bonus = 15;
                int dr = r + defend_dr;
                if(dr >= 0 && dr < BOARD_H){
                    for(int dc : {-1, 1}){
                        int dc2 = c + dc;
                        if(dc2 >= 0 && dc2 < BOARD_W && pb[dr][dc2] == 1){
                            sq_bonus = 25; break;
                        }
                    }
                }
                bonus += sign * sq_bonus;
            }
        }
    }
    return bonus;
}

// Doubled pawns (~20cp each beyond the first) and isolated pawns
// (~15cp, no friendly pawn on an adjacent file) are penalized.
int pawn_structure_bonus(const Board& board, int perspective_player){
    int bonus = 0;
    for(int pl = 0; pl < 2; pl++){
        auto& pb = board.board[pl];
        int sign = (pl == perspective_player) ? 1 : -1;
        int pawn_cols[BOARD_W] = {};
        for(int r = 0; r < BOARD_H; r++)
            for(int c = 0; c < BOARD_W; c++)
                if(pb[r][c] == 1) pawn_cols[c]++;

        for(int c = 0; c < BOARD_W; c++){
            if(pawn_cols[c] == 0) continue;
            if(pawn_cols[c] >= 2){
                bonus += sign * -20 * (pawn_cols[c] - 1);
            }
            bool has_neighbor = (c > 0 && pawn_cols[c-1] > 0)
                             || (c < BOARD_W-1 && pawn_cols[c+1] > 0);
            if(!has_neighbor) bonus += sign * -15;
        }
    }
    return bonus;
}

} // namespace


/*============================================================
 * Section 5: evaluate() — runtime-selectable eval strategy
 *============================================================*/
int State::evaluate(
    bool use_kp_eval,
    bool use_mobility,
    const GameHistory* history
){
    (void)history;

    if(this->game_state == WIN){
        return P_MAX;
    }

    auto& self_board = this->board.board[this->player];
    auto& oppn_board = this->board.board[1 - this->player];

    bool endgame = is_endgame();
    int self_score, oppn_score;

    if(use_kp_eval){
        auto [self_kr, self_kc] = find_king(self_board);
        auto [oppn_kr, oppn_kc] = find_king(oppn_board);

        self_score = score_side(self_board, oppn_board, this->player,     endgame, oppn_kr, oppn_kc);
        oppn_score = score_side(oppn_board, self_board, 1 - this->player, endgame, self_kr, self_kc);
    } else {
        self_score = score_side_simple(self_board);
        oppn_score = score_side_simple(oppn_board);
    }

    int bonus = 0;

    // Mobility: skip in quiescence (caller passes use_mobility=false)
    // to avoid O(n) state allocation in every leaf node.
    if(use_mobility){
        int self_mobility = (int)this->legal_actions.size();
        State* oppn_state = new State(this->board, 1 - this->player);
        oppn_state->get_legal_actions();
        int oppn_mobility = (int)oppn_state->legal_actions.size();
        delete oppn_state;
        bonus += 3 * (self_mobility - oppn_mobility);
    }

    if(use_kp_eval){
        bonus += rook_on_seventh_bonus(this->board, this->player);
        bonus += pawn_structure_bonus(this->board, this->player);
        bonus += bishop_pair_bonus(this->board, this->player);
        bonus += rook_open_file_bonus(this->board, this->player);
        bonus += knight_outpost_bonus(this->board, this->player);
    }

    return self_score - oppn_score + bonus;
}


/*============================================================
 * Section 6: Zobrist hashing for the transposition table
 *============================================================*/
namespace {

uint64_t zobrist_piece[2][7][BOARD_H][BOARD_W];
uint64_t zobrist_side;
bool zobrist_ready = false;

void init_zobrist(){
    uint64_t s = 0x7A35C9D1E4F02B68ULL;
    auto rand64 = [&s]() -> uint64_t {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s;
    };
    for(int p = 0; p < 2; p++)
        for(int t = 0; t < 7; t++)
            for(int r = 0; r < BOARD_H; r++)
                for(int c = 0; c < BOARD_W; c++)
                    zobrist_piece[p][t][r][c] = rand64();
    zobrist_side = rand64();
    zobrist_ready = true;
}

} // namespace

uint64_t State::compute_hash_full() const{
    if(!zobrist_ready){
        init_zobrist();
    }
    uint64_t h = 0;
    for(int p = 0; p < 2; p++){
        for(int r = 0; r < BOARD_H; r++){
            for(int c = 0; c < BOARD_W; c++){
                int piece = this->board.board[p][r][c];
                if(piece){
                    h ^= zobrist_piece[p][piece][r][c];
                }
            }
        }
    }
    if(this->player){
        h ^= zobrist_side;
    }
    return h;
}


/*============================================================
 * Section 7: next_state() — apply a move, return a new State
 *============================================================*/
State* State::next_state(const Move& move){
    if(!zobrist_ready){ init_zobrist(); }

    Board next = this->board;
    Point from = move.first, to = move.second;
    int p = this->player;
    int opp = 1 - p;

    int8_t orig_piece = next.board[p][from.first][from.second];
    int8_t moved = orig_piece;

    // Pawn promotion: always promotes to Queen.
    if(moved == 1 && (to.first == BOARD_H - 1 || to.first == 0)){
        moved = 5;
    }

    /* Incremental Zobrist hash update */
    uint64_t h = this->hash();
    h ^= zobrist_side; // toggle side to move

    h ^= zobrist_piece[p][orig_piece][from.first][from.second]; // XOR out source

    int8_t captured = next.board[opp][to.first][to.second];
    if(captured){
        h ^= zobrist_piece[opp][captured][to.first][to.second]; // XOR out capture
        next.board[opp][to.first][to.second] = 0;
    }

    h ^= zobrist_piece[p][moved][to.first][to.second]; // XOR in destination

    next.board[p][from.first][from.second] = 0;
    next.board[p][to.first][to.second] = moved;

    State* ns = new State(next, opp);
    ns->zobrist_hash = h;
    ns->zobrist_valid = true;
    return ns;
}


/*============================================================
 * Section 8: Move ordering
 *
 * Scores and sorts legal_actions so the most promising moves
 * are searched first, maximising alpha-beta cutoffs.
 *
 * Priority (highest first):
 *  1. TT best move (from a previous search of this position).
 *  2. Captures, scored by MVV-LVA (Most Valuable Victim -
 *     Least Valuable Attacker).
 *  3. Killer moves (non-captures that caused beta cutoffs).
 *  4. History-heuristic quiet moves.
 *  5. All other quiet moves (score = 0).
 *============================================================*/
namespace {

// MVV-LVA lookup: victim piece type (1-6) on outer, attacker (1-6) on inner.
// Higher = search first.
const int mvv_lva[7][7] = {
//        _   P   R   N   B   Q   K  (attacker)
/* _ */  {0,  0,  0,  0,  0,  0,  0},
/* P */  {0, 15, 14, 13, 12, 11, 10},  // capturing a pawn
/* R */  {0, 25, 24, 23, 22, 21, 20},  // capturing a rook
/* N */  {0, 35, 34, 33, 32, 31, 30},  // capturing a knight
/* B */  {0, 45, 44, 43, 42, 41, 40},  // capturing a bishop
/* Q */  {0, 55, 54, 53, 52, 51, 50},  // capturing a queen
/* K */  {0, 65, 64, 63, 62, 61, 60},  // capturing a king
};

} // namespace

int State::move_score_fast(const Move& m, int opp_kr, int opp_kc) const {
    const auto& oppn_board = this->board.board[1 - this->player];
    const auto& self_board = this->board.board[this->player];

    int from_r = (int)m.first.first;
    int from_c = (int)m.first.second;
    int to_r   = (int)m.second.first;
    int to_c   = (int)m.second.second;
    int attacker = self_board[from_r][from_c];
    int victim   = oppn_board[to_r][to_c];
    if(attacker <= 0) return 0;

    int score = 0;
    if(victim > 0){
        score += 10000 + mvv_lva[victim][attacker];
    }

    if(attacker == 1){
        int promotion_row = (this->player == 0) ? 0 : BOARD_H - 1;
        int rows_left = (this->player == 0) ? to_r : (BOARD_H - 1 - to_r);
        score += (BOARD_H - rows_left) * 12;
        if(to_r == promotion_row){
            score += 9500;
        }
    }

    if(opp_kr >= 0 && attacker != 6){
        int before = std::max(std::abs(from_r - opp_kr), std::abs(from_c - opp_kc));
        int after  = std::max(std::abs(to_r   - opp_kr), std::abs(to_c   - opp_kc));
        if(after < before){
            score += (before - after) * 25;
        }
    }

    return score;
}

int State::move_score(const Move& m) const {
    auto [opp_kr, opp_kc] = find_king(this->board.board[1 - this->player]);
    return move_score_fast(m, opp_kr, opp_kc);
}

void State::order_moves(int ply) {
    // Probe TT for a best move hint from previous iteration.
    Move tt_move = Move({-1,-1},{-1,-1});
    TTEntry* tte = tt_probe(this->hash());
    if(tte) tt_move = tte->best_move;

    // Cache opponent king position once — move_score searches the whole
    // board for every move otherwise (O(30) x num_moves overhead).
    auto [opp_kr, opp_kc] = find_king(this->board.board[1 - this->player]);

    std::vector<std::pair<int,int>> scored;
    scored.reserve(legal_actions.size());

    for(int i = 0; i < (int)legal_actions.size(); i++){
        const Move& m = legal_actions[i];
        int score = 0;

        if(m == tt_move){
            // TT move: always search first regardless of capture/quiet.
            score = 100000;
        } else {
            score = move_score_fast(m, opp_kr, opp_kc);
            if(ply < MAX_PLY && killer_match(ply, m) && score < 8000){
                score = 8000;
            }
            // History heuristic: boost quiet moves that caused prior cutoffs.
            if(score < 8000){
                int tr = (int)m.second.first, tc = (int)m.second.second;
                if(this->board.board[1 - this->player][tr][tc] == 0){
                    int fr = (int)m.first.first, fc = (int)m.first.second;
                    score += g_history[this->player][fr * BOARD_W + fc][tr * BOARD_W + tc];
                }
            }
        }

        scored.push_back({score, i});
    }

    std::stable_sort(scored.begin(), scored.end(),
        [](const std::pair<int,int>& a, const std::pair<int,int>& b){
            return a.first > b.first;
        });

    std::vector<Move> ordered;
    ordered.reserve(legal_actions.size());
    for(auto& [s, idx] : scored){
        ordered.push_back(legal_actions[idx]);
    }
    legal_actions = std::move(ordered);
}


/*============================================================
 * Section 9: Move generation
 *
 * Two implementations of identical legal-move logic:
 *   - naive: nested loops over the array board (simple, branchy)
 *   - bitboard: 30-square bitmask with bit-scan (faster)
 * State::get_legal_actions() dispatches between them at compile
 * time via USE_BITBOARD.
 *============================================================*/
namespace {

const int move_table_rook_bishop[8][7][2] = {
  {{0, 1}, {0, 2}, {0, 3}, {0, 4}, {0, 5}, {0, 6}, {0, 7}},
  {{0, -1}, {0, -2}, {0, -3}, {0, -4}, {0, -5}, {0, -6}, {0, -7}},
  {{1, 0}, {2, 0}, {3, 0}, {4, 0}, {5, 0}, {6, 0}, {7, 0}},
  {{-1, 0}, {-2, 0}, {-3, 0}, {-4, 0}, {-5, 0}, {-6, 0}, {-7, 0}},
  {{1, 1}, {2, 2}, {3, 3}, {4, 4}, {5, 5}, {6, 6}, {7, 7}},
  {{1, -1}, {2, -2}, {3, -3}, {4, -4}, {5, -5}, {6, -6}, {7, -7}},
  {{-1, 1}, {-2, 2}, {-3, 3}, {-4, 4}, {-5, 5}, {-6, 6}, {-7, 7}},
  {{-1, -1}, {-2, -2}, {-3, -3}, {-4, -4}, {-5, -5}, {-6, -6}, {-7, -7}},
};

const int move_table_knight[8][2] = {
  {2, 1}, {2, -1}, {-2, 1}, {-2, -1},
  {1, 2}, {1, -2}, {-1, 2}, {-1, -2},
};

const int move_table_king[8][2] = {
  {1, 0}, {0, 1}, {-1, 0}, {0, -1},
  {1, 1}, {1, -1}, {-1, 1}, {-1, -1},
};

} // namespace

/*------------------------------------------------------------
 * Naive move generation (array-based)
 *
 * Each piece type's movement pattern is generated by one small
 * helper below. Every helper appends moves to `out` in the same
 * order the original branch-heavy version did, and returns
 * `true` the moment it appends a move that captures the enemy
 * king (so the caller can stop scanning immediately) — this
 * preserves the original's "abort the whole scan as soon as the
 * king falls" short-circuit exactly.
 *-----------------------------------------------------------*/
namespace {

using NaiveBoard = char[BOARD_H][BOARD_W];

bool gen_pawn_naive(
    int i, int j, int owner,
    const NaiveBoard& self_b, const NaiveBoard& oppn_b,
    std::vector<Move>& out
){
    int dir = (owner == 0) ? -1 : 1;
    int ahead = i + dir;
    if(ahead < 0 || ahead >= BOARD_H) return false;

    if(!oppn_b[ahead][j] && !self_b[ahead][j]){
        out.push_back(Move(Point(i, j), Point(ahead, j)));
    }
    for(int dc : {1, -1}){
        int jc = j + dc;
        if(jc < 0 || jc >= BOARD_W) continue;
        int victim = oppn_b[ahead][jc];
        if(victim <= 0) continue;
        out.push_back(Move(Point(i, j), Point(ahead, jc)));
        if(victim == 6) return true;
    }
    return false;
}

bool gen_slider_naive(
    int i, int j, int piece,
    const NaiveBoard& self_b, const NaiveBoard& oppn_b,
    std::vector<Move>& out
){
    int d_start = (piece == 4) ? 4 : 0;          // bishop starts at diagonals
    int d_end   = (piece == 2) ? 4 : 8;           // rook stops before diagonals
    for(int part = d_start; part < d_end; part++){
        auto& ray = move_table_rook_bishop[part];
        for(int k = 0; k < std::max(BOARD_H, BOARD_W); k++){
            int r = i + ray[k][0], c = j + ray[k][1];
            if(r >= BOARD_H || r < 0 || c >= BOARD_W || c < 0) break;
            if(self_b[r][c]) break; // own piece blocks the ray

            out.push_back(Move(Point(i, j), Point(r, c)));

            int victim = oppn_b[r][c];
            if(victim){
                if(victim == 6) return true;
                break; // captured a non-king piece, ray stops here
            }
        }
    }
    return false;
}

bool gen_leaper_naive(
    int i, int j, const int (&table)[8][2],
    const NaiveBoard& self_b, const NaiveBoard& oppn_b,
    std::vector<Move>& out
){
    for(auto& step : table){
        int r = i + step[0], c = j + step[1];
        if(r >= BOARD_H || r < 0 || c >= BOARD_W || c < 0) continue;
        if(self_b[r][c]) continue;

        out.push_back(Move(Point(i, j), Point(r, c)));
        if(oppn_b[r][c] == 6) return true;
    }
    return false;
}

} // namespace

void State::get_legal_actions_naive(){
    this->game_state = NONE;
    std::vector<Move> all_actions;
    all_actions.reserve(64);
    auto& self_board = this->board.board[this->player];
    auto& oppn_board = this->board.board[1 - this->player];

    for(int i = 0; i < BOARD_H; i++){
        for(int j = 0; j < BOARD_W; j++){
            int piece = self_board[i][j];
            if(!piece) continue;

            bool king_captured = false;
            switch(piece){
                case 1: king_captured = gen_pawn_naive(i, j, this->player, self_board, oppn_board, all_actions); break;
                case 2: case 4: case 5:
                        king_captured = gen_slider_naive(i, j, piece, self_board, oppn_board, all_actions); break;
                case 3: king_captured = gen_leaper_naive(i, j, move_table_knight, self_board, oppn_board, all_actions); break;
                case 6: king_captured = gen_leaper_naive(i, j, move_table_king, self_board, oppn_board, all_actions); break;
            }

            if(king_captured){
                this->game_state = WIN;
                this->legal_actions = std::move(all_actions);
                return;
            }
        }
    }

    this->legal_actions = std::move(all_actions);
    if(this->legal_actions.empty()){
        this->game_state = DRAW;
    }
}


/*------------------------------------------------------------
 * Bitboard move generation
 *
 * 6x5 = 30 squares fit in a uint32_t.
 * Square (r,c) -> bit index r*5+c.
 * Precomputed attack masks for leapers (knight, king, pawn).
 * Bit-scan loop (__builtin_ctz) replaces nested array iteration.
 *-----------------------------------------------------------*/
#define BB_SQ(r, c)  ((r) * BOARD_W + (c))
#define BB_ROW(sq)   ((sq) / BOARD_W)
#define BB_COL(sq)   ((sq) % BOARD_W)

namespace {

uint32_t bb_knight[30];       // knight attack mask per square
uint32_t bb_king[30];         // king attack mask per square
uint32_t bb_pawn_push[2][30]; // pawn push target per player/square
uint32_t bb_pawn_cap[2][30];  // pawn capture targets per player/square
bool bb_ready = false;

// Sliding piece direction vectors (0-3: rook, 4-7: bishop, 0-7: queen)
const int bb_dr[8] = {0, 0, 1, -1, 1, 1, -1, -1};
const int bb_dc[8] = {1, -1, 0, 0, 1, -1, 1, -1};

void bb_init(){
    static const int kn_dr[8] = {1, 1, -1, -1, 2, 2, -2, -2};
    static const int kn_dc[8] = {2, -2, 2, -2, 1, -1, 1, -1};
    static const int ki_dr[8] = {1, 0, -1, 0, 1, 1, -1, -1};
    static const int ki_dc[8] = {0, 1, 0, -1, 1, -1, 1, -1};

    for(int r = 0; r < BOARD_H; r++){
        for(int c = 0; c < BOARD_W; c++){
            int sq = BB_SQ(r, c);

            bb_knight[sq] = 0;
            for(int d = 0; d < 8; d++){
                int nr = r + kn_dr[d], nc = c + kn_dc[d];
                if(nr >= 0 && nr < BOARD_H && nc >= 0 && nc < BOARD_W){
                    bb_knight[sq] |= 1u << BB_SQ(nr, nc);
                }
            }

            bb_king[sq] = 0;
            for(int d = 0; d < 8; d++){
                int nr = r + ki_dr[d], nc = c + ki_dc[d];
                if(nr >= 0 && nr < BOARD_H && nc >= 0 && nc < BOARD_W){
                    bb_king[sq] |= 1u << BB_SQ(nr, nc);
                }
            }

            // Pawn (player 0 = white, advances up = row-1)
            bb_pawn_push[0][sq] = 0;
            bb_pawn_cap[0][sq] = 0;
            if(r > 0){
                bb_pawn_push[0][sq] = 1u << BB_SQ(r-1, c);
                if(c > 0) bb_pawn_cap[0][sq] |= 1u << BB_SQ(r-1, c-1);
                if(c < BOARD_W-1) bb_pawn_cap[0][sq] |= 1u << BB_SQ(r-1, c+1);
            }

            // Pawn (player 1 = black, advances down = row+1)
            bb_pawn_push[1][sq] = 0;
            bb_pawn_cap[1][sq] = 0;
            if(r < BOARD_H-1){
                bb_pawn_push[1][sq] = 1u << BB_SQ(r+1, c);
                if(c > 0) bb_pawn_cap[1][sq] |= 1u << BB_SQ(r+1, c-1);
                if(c < BOARD_W-1) bb_pawn_cap[1][sq] |= 1u << BB_SQ(r+1, c+1);
            }
        }
    }
    bb_ready = true;
}

} // namespace

void State::get_legal_actions_bitboard(){
    if(!bb_ready){
        bb_init();
    }

    this->game_state = NONE;
    this->legal_actions.clear();
    this->legal_actions.reserve(64);

    int self = this->player;
    int oppn = 1 - self;

    // Build occupancy bitmasks and piece-type lookup.
    uint32_t self_occ = 0, oppn_occ = 0;
    int self_pt[30] = {};
    int oppn_pt[30] = {};

    for(int r = 0; r < BOARD_H; r++){
        for(int c = 0; c < BOARD_W; c++){
            int sq = BB_SQ(r, c);
            if(this->board.board[self][r][c]){
                self_occ |= 1u << sq;
                self_pt[sq] = this->board.board[self][r][c];
            }
            if(this->board.board[oppn][r][c]){
                oppn_occ |= 1u << sq;
                oppn_pt[sq] = this->board.board[oppn][r][c];
            }
        }
    }

    uint32_t all_occ = self_occ | oppn_occ;

    uint32_t pieces = self_occ;
    while(pieces){
        int sq = __builtin_ctz(pieces);
        pieces &= pieces - 1;
        int r = BB_ROW(sq), c = BB_COL(sq);
        int piece = self_pt[sq];
        uint32_t targets = 0;

        switch(piece){
            case 1: { // Pawn
                uint32_t push = bb_pawn_push[self][sq] & ~all_occ;
                uint32_t cap = bb_pawn_cap[self][sq] & oppn_occ;

                uint32_t cap_scan = cap;
                while(cap_scan){
                    int to = __builtin_ctz(cap_scan);
                    cap_scan &= cap_scan - 1;
                    if(oppn_pt[to] == 6){
                        this->game_state = WIN;
                        this->legal_actions.push_back(
                            Move(Point(r, c), Point(BB_ROW(to), BB_COL(to))));
                        return;
                    }
                }
                targets = push | cap;
                break;
            }

            case 3: { // Knight
                targets = bb_knight[sq] & ~self_occ;
                uint32_t opp_targets = targets & oppn_occ;
                while(opp_targets){
                    int to = __builtin_ctz(opp_targets);
                    opp_targets &= opp_targets - 1;
                    if(oppn_pt[to] == 6){
                        this->game_state = WIN;
                        this->legal_actions.push_back(
                            Move(Point(r, c), Point(BB_ROW(to), BB_COL(to))));
                        return;
                    }
                }
                break;
            }

            case 6: { // King
                targets = bb_king[sq] & ~self_occ;
                uint32_t opp_targets = targets & oppn_occ;
                while(opp_targets){
                    int to = __builtin_ctz(opp_targets);
                    opp_targets &= opp_targets - 1;
                    if(oppn_pt[to] == 6){
                        this->game_state = WIN;
                        this->legal_actions.push_back(
                            Move(Point(r, c), Point(BB_ROW(to), BB_COL(to))));
                        return;
                    }
                }
                break;
            }

            case 2: // Rook
            case 4: // Bishop
            case 5: { // Queen
                int d_start = (piece == 4) ? 4 : 0;
                int d_end   = (piece == 2) ? 4 : 8;
                for(int d = d_start; d < d_end; d++){
                    int cr = r + bb_dr[d], cc = c + bb_dc[d];
                    while(cr >= 0 && cr < BOARD_H && cc >= 0 && cc < BOARD_W){
                        int to = BB_SQ(cr, cc);
                        uint32_t to_bit = 1u << to;
                        if(self_occ & to_bit){
                            break; // own piece blocks
                        }

                        if((oppn_occ & to_bit) && oppn_pt[to] == 6){
                            this->game_state = WIN;
                            this->legal_actions.push_back(
                                Move(Point(r, c), Point(cr, cc)));
                            return;
                        }

                        targets |= to_bit;
                        if(oppn_occ & to_bit){
                            break; // captured, stop sliding
                        }
                        cr += bb_dr[d]; cc += bb_dc[d];
                    }
                }
                break;
            }
        }

        // Convert target bitmask to Move objects.
        while(targets){
            int to = __builtin_ctz(targets);
            targets &= targets - 1;
            this->legal_actions.push_back(
                Move(Point(r, c), Point(BB_ROW(to), BB_COL(to))));
        }
    }

    if(this->legal_actions.empty()){
        this->game_state = DRAW;
    }
}


/*------------------------------------------------------------
 * Dispatcher: pick naive or bitboard generation at compile time
 *-----------------------------------------------------------*/
void State::get_legal_actions(){
    #ifdef USE_BITBOARD
    get_legal_actions_bitboard();
    #else
    get_legal_actions_naive();
    #endif
}


/*============================================================
 * Section 10: Output / protocol encoding
 *============================================================*/
namespace {
const char piece_table[2][7][5] = {
  {" ", "♙", "♖", "♘", "♗", "♕", "♔"},
  {" ", "♟", "♜", "♞", "♝", "♛", "♚"}
};
} // namespace

/**
 * @brief encode the output for command line output
 * @return std::string
 */
std::string State::encode_output() const{
    std::stringstream ss;
    int now_piece;
    for(int i=0; i<BOARD_H; i+=1){
        for(int j=0; j<BOARD_W; j+=1){
            if((now_piece = this->board.board[0][i][j])){
                ss << std::string(piece_table[0][now_piece]);
            }else if((now_piece = this->board.board[1][i][j])){
                ss << std::string(piece_table[1][now_piece]);
            }else{
                ss << " ";
            }
            ss << " ";
        }
        ss << "\n";
    }
    return ss.str();
}

/**
 * @brief encode the state to the format for player
 * @return std::string
 */
std::string State::encode_state(){
    std::stringstream ss;
    ss << this->player;
    ss << "\n";
    for(int pl=0; pl<2; pl+=1){
        for(int i=0; i<BOARD_H; i+=1){
            for(int j=0; j<BOARD_W; j+=1){
                ss << int(this->board.board[pl][i][j]);
                ss << " ";
            }
            ss << "\n";
        }
        ss << "\n";
    }
    return ss.str();
}

BaseState* State::create_null_state() const{
    State* s = new State(this->board, 1 - this->player);
    s->get_legal_actions();
    return s;
}


/*============================================================
 * Section 11: Board <-> FEN-like string serialization
 *============================================================*/
namespace {
const char* piece_chars       = ".PRNBQK";
const char* piece_chars_lower = ".prnbqk";
} // namespace

std::string State::encode_board() const{
    std::string s;
    for(int r = 0; r < BOARD_H; r++){
        if(r > 0){
            s += '/';
        }
        for(int c = 0; c < BOARD_W; c++){
            int w = board.board[0][r][c];
            int b = board.board[1][r][c];
            if(w > 0 && w <= 6){
                s += piece_chars[w];
            }else if(b > 0 && b <= 6){
                s += piece_chars_lower[b];
            }else{
                s += '.';
            }
        }
    }
    return s;
}

void State::decode_board(const std::string& s, int side_to_move){
    player = side_to_move;
    game_state = UNKNOWN;
    zobrist_valid = false;
    board = Board{};
    int r = 0, c = 0;
    for(char ch : s){
        if(ch == '/'){
            r++;
            c = 0;
            continue;
        }
        if(r >= BOARD_H || c >= BOARD_W){
            break;
        }
        if(ch >= 'A' && ch <= 'Z'){
            for(int p = 1; p <= 6; p++){
                if(piece_chars[p] == ch){
                    board.board[0][r][c] = p;
                    break;
                }
            }
        }else if(ch >= 'a' && ch <= 'z'){
            for(int p = 1; p <= 6; p++){
                if(piece_chars_lower[p] == ch){
                    board.board[1][r][c] = p;
                    break;
                }
            }
        }
        c++;
    }
    get_legal_actions();
}


/*============================================================
 * Section 12: Cell display for protocol (d command)
 *============================================================*/
std::string State::cell_display(int row, int col) const{
    int w = static_cast<int>(board.board[0][row][col]);
    int b = static_cast<int>(board.board[1][row][col]);
    if(w){
        const char* names = ".PRNBQK";
        return std::string(" ") + names[w] + " ";
    }else if(b){
        const char* names = ".prnbqk";
        return std::string(" ") + names[b] + " ";
    }else{
        return " . ";
    }
}


/*============================================================
 * Section 13: Repetition handling — hard draw only
 *
 * On the 3rd occurrence of a position, enforce a forced draw
 * (score 0). We deliberately do NOT penalize repetition while
 * ahead (see commented-out alternative below) — the current
 * policy treats every repetition reaching the 3-fold threshold
 * as a plain draw, win or lose.
 *============================================================*/
bool State::check_repetition(const GameHistory& history, int& out_score) const {
    int cnt = history.count(hash());
    if(cnt >= 2){
        // 3-fold: forced draw
        out_score = 0;
        return true;
    }

    return false;
    /*
        // Alternative policy (currently disabled): if materially
        // ahead, treat repetition as a small penalty so the AI
        // avoids shuffling pieces instead of pushing for the win.
        out_score = -50;
        return true;
    */
}