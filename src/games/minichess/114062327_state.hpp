#pragma once
#include <string>
#include <cstdlib>
#include <vector>
#include <utility>
#include <unordered_map>
#include <array>

#include "base_state.hpp"
#include "config.hpp"

/*============================================================
 * Transposition Table
 *
 * Stores previously evaluated positions to avoid re-searching.
 * TTFlag indicates what kind of bound the stored score is:
 *   EXACT  — the true minimax score
 *   LOWER  — a lower bound (alpha was raised, but no cutoff)
 *   UPPER  — an upper bound (beta cutoff occurred)
 *============================================================*/
enum TTFlag { TT_EXACT, TT_LOWER, TT_UPPER };

struct TTEntry {
    int score;
    int depth;
    TTFlag flag;
    Move best_move;
};

// Global transposition table — shared across the whole search.
// 1 << 22 = ~4M entries, each ~40 bytes = ~160MB, well within 4GB limit.
static const int TT_SIZE = 1 << 22;
extern std::array<TTEntry, TT_SIZE> g_tt;
extern std::array<uint64_t, TT_SIZE> g_tt_keys;

inline void tt_clear() {
    g_tt_keys.fill(0);
}
inline TTEntry* tt_probe(uint64_t key) {
    int idx = key & (TT_SIZE - 1);
    if(g_tt_keys[idx] == key) return &g_tt[idx];
    return nullptr;
}
inline void tt_store(uint64_t key, int score, int depth, TTFlag flag, const Move& best) {
    int idx = key & (TT_SIZE - 1);
    // Always-replace: overwrite regardless (simple and effective)
    g_tt_keys[idx] = key;
    g_tt[idx] = {score, depth, flag, best};
}

/*============================================================
 * Killer Move Table
 *
 * Stores up to 2 non-capture moves per ply that caused a beta
 * cutoff. These are tried early in move ordering.
 *============================================================*/
static const int MAX_PLY = 64;
extern Move g_killers[MAX_PLY][2];

inline void killer_clear() {
    for(int i = 0; i < MAX_PLY; i++){
        g_killers[i][0] = g_killers[i][1] = Move({-1,-1},{-1,-1});
    }
}
inline void killer_store(int ply, const Move& m) {
    if(!(g_killers[ply][0] == m)){
        g_killers[ply][1] = g_killers[ply][0];
        g_killers[ply][0] = m;
    }
}
inline bool killer_match(int ply, const Move& m) {
    return g_killers[ply][0] == m || g_killers[ply][1] == m;
}

/*============================================================
 * History Heuristic Table
 *
 * Records quiet moves that caused beta cutoffs.
 * Indexed [player][from_sq][to_sq], sq = row*BOARD_W + col.
 * Cleared once at the start of each 'go' command.
 *============================================================*/
static const int HIST_SQ = 30;  // 6 rows x 5 cols
extern int g_history[2][HIST_SQ][HIST_SQ];

inline void history_clear() {
    for(int p = 0; p < 2; p++)
        for(int i = 0; i < HIST_SQ; i++)
            for(int j = 0; j < HIST_SQ; j++)
                g_history[p][i][j] = 0;
}


class Board {
public:
    char board[2][BOARD_H][BOARD_W] = {{
        {0, 0, 0, 0, 0},
        {0, 0, 0, 0, 0},
        {0, 0, 0, 0, 0},
        {0, 0, 0, 0, 0},
        {1, 1, 1, 1, 1},
        {2, 3, 4, 5, 6},
    }, {
        {6, 5, 4, 3, 2},
        {1, 1, 1, 1, 1},
        {0, 0, 0, 0, 0},
        {0, 0, 0, 0, 0},
        {0, 0, 0, 0, 0},
        {0, 0, 0, 0, 0},
    }};
};


class State : public BaseState {
public:
    Board board;
    int score = 0;
    mutable uint64_t zobrist_hash = 0;
    mutable bool zobrist_valid = false;

    State(){}
    State(int player){
        this->player = player;
    }
    State(Board board): board(board){}
    State(Board board, int player): board(board){
        this->player = player;
    }

    int evaluate(
        bool use_kp_eval = true,
        bool use_mobility = true,
        const GameHistory* history = nullptr
    ) override;
    State* next_state(const Move& move) override;
    void get_legal_actions() override;
    void get_legal_actions_naive();
    void get_legal_actions_bitboard();
    std::string encode_output() const override;
    std::string encode_state();

    bool check_repetition(const GameHistory& history, int& out_score) const override;
    BaseState* create_null_state() const override;

    int piece_at(int player, int row, int col) const override {
        return board.board[player][row][col];
    }
    uint64_t hash() const override {
        if(!zobrist_valid){
            zobrist_hash = compute_hash_full();
            zobrist_valid = true;
        }
        return zobrist_hash;
    }
    uint64_t compute_hash_full() const;
    std::string cell_display(int row, int col) const override;

    std::string encode_board() const override;
    void decode_board(const std::string& s, int side_to_move) override;

    /* === Move ordering === */
    void order_moves(int ply);
    int move_score(const Move& move) const;
    int move_score_fast(const Move& move, int opp_kr, int opp_kc) const;

    /* === Endgame detection === */
    bool is_endgame() const;

    /* === Game description === */
    int board_h() const override { return BOARD_H; }
    int board_w() const override { return BOARD_W; }
    const char* game_name() const override { return "MiniChess"; }
};
