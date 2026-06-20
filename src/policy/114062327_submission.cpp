#include <utility>
#include <chrono>
#include <cmath>
#include <algorithm>
#include "114062327_state.hpp"
#include "114062327_submission.hpp"

static inline int repetition_adjusted_score(
    int score,
    int seen_count,
    int repetition_limit,
    int repetition_penalty,
    int attack_margin
){
    if(repetition_limit < 2){
        repetition_limit = 2;
    }
    if(repetition_penalty < 0){
        repetition_penalty = 0;
    }

    if(seen_count <= 0){
        return score;
    }

    int occurrences_after_move = seen_count + 1;
    if(occurrences_after_move >= repetition_limit){
        return score > 0 ? 0 : score;
    }

    int penalty = repetition_penalty * seen_count;
    if(score > attack_margin){
        return score - penalty;
    }
    if(score > 0){
        int adjusted = score - penalty / 2;
        return adjusted > 0 ? adjusted : 0;
    }
    return score - penalty / 4;
}

static inline int apply_repetition_policy(
    int score,
    const State* child,
    const GameHistory& history,
    const MMParams& p
){
    return repetition_adjusted_score(
        score,
        history.count(child->hash()),
        p.repetition_limit,
        p.repetition_penalty,
        p.repetition_attack_margin
    );
}

static inline int apply_repetition_policy(
    int score,
    const State* child,
    const GameHistory& history,
    const PVSParams& p
){
    return repetition_adjusted_score(
        score,
        history.count(child->hash()),
        p.repetition_limit,
        p.repetition_penalty,
        p.repetition_attack_margin
    );
}


/*============================================================
 * MiniMax — eval_ctx
 *
 * Negamax without pruning. Caller manages memory.
 *============================================================*/
int MiniMax::eval_ctx(
    State *state,
    int depth,
    GameHistory& history,
    int ply,
    SearchContext& ctx,
    const MMParams& p
){
    ctx.nodes++;
    if(ply > ctx.seldepth){
        ctx.seldepth = ply;
    }
    if(ctx.stop){
        return 0;
    }

    /* === Lazy move generation (sets game_state) === */
    if(state->legal_actions.empty() && state->game_state == UNKNOWN){
        state->get_legal_actions();
    }

    /* === Terminal / leaf checks === */

    // [ Hackathon TODO 3-1 ]
    // return the score for a winning terminal state
    // Hint: prefer faster wins by using ply.
    if(state->game_state == WIN){
        return P_MAX - ply;
    }

    if(state->game_state == DRAW){
        return 0;
    }

    /* === Repetition check (game-specific) === */
    int rep_score;
    if(state->check_repetition(history, rep_score)){
        return rep_score;
    }
    history.push(state->hash());

    if(depth <= 0){
        int score = state->evaluate(
            p.use_kp_eval, p.use_eval_mobility, &history
        ); 
        history.pop(state->hash());
        return score;
    }

    /* === Negamax loop === */
    int best_score = M_MAX;

    for(auto& action : state->legal_actions){
        // [ Hackathon TODO 3-2 ]
        // create the child state after applying action
        State* next = state->next_state(action);

        bool same = next->same_player_as_parent();

        // [Hackathon TODO 3-3]
        // search the child one level deeper
        int raw = eval_ctx(next, depth - 1, history, ply + 1, ctx, p);

        // [Hackathon TODO 3-4]
        // convert raw to the current player's perspective.
        int score = same ? raw : -raw;//扣分是對手的步伐
        score = apply_repetition_policy(score, next, history, p);

        delete next;

        // [ Hackathon TODO 3-5 ]
        // update best_score if this child is better.
        if(score > best_score){
            best_score = score;
        }
    }

    history.pop(state->hash());
    return best_score;
}


/*============================================================
 * MiniMax — search
 *
 * Delegates to PVS::search so the registered "minimax" algorithm
 * benefits from all PVS features (alpha-beta, TT, LMR, etc.).
 *============================================================*/
SearchResult MiniMax::search(
    State *state,
    int depth,
    GameHistory& history,
    SearchContext& ctx
){
    return PVS::search(state, depth, history, ctx);
}


/*============================================================
 * MiniMax — default_params / param_defs
 * Delegates to PVS so all PVS options are visible in the GUI.
 *============================================================*/
ParamMap MiniMax::default_params(){
    return PVS::default_params();
}

std::vector<ParamDef> MiniMax::param_defs(){
    return PVS::param_defs();
}


/* ============================================================
 * PVS implementation
 * ============================================================
 *
 * Prerequisites (already in state.hpp / state.cpp):
 *   tt_probe(), tt_store(), TTEntry, TTFlag  — transposition table
 *   tt_clear(), killer_clear()               — reset per root call
 *   state->order_moves(ply)                  — MVV-LVA + TT + killers
 *   killer_store(ply, move)                  — record beta-cutoff move
 *   g_killers[][]                            — killer table
 *   P_MAX, M_MAX                             — score constants
 * ============================================================ */

#include "114062327_submission.hpp"   // already included above, but safe to repeat

/* ----------------------------------------------------------
 * Helper: is a move a capture on this state?
 * ---------------------------------------------------------- */
static inline bool is_capture(const State* state, const Move& m){
    return state->board.board[1 - state->player]
                             [m.second.first][m.second.second] != 0;
}

static inline bool is_promotion(const State* state, const Move& m){
    int piece = state->board.board[state->player][m.first.first][m.first.second];
    return piece == 1 && (m.second.first == 0 || m.second.first == BOARD_H - 1);
}

static inline bool is_tactical(const State* state, const Move& m){
    return is_capture(state, m) || is_promotion(state, m);
}

/* ----------------------------------------------------------
 * Late Move Reduction amount — logarithmic formula.
 *
 * reduction = max(1, log(depth) * log(move_idx) / 2)
 *
 * This matches the shape used by modern engines (Stockfish-style
 * LMR tables): reduction grows smoothly with both remaining depth
 * and how late the move is in the ordered list, instead of the old
 * step function (1, or 2 once depth>=6).
 *
 * Caller is expected to only invoke this when depth >= 3 and
 * move_idx >= 3 (so log(depth) and log(move_idx) are both >= log(3)
 * and never blow up near zero). We still clamp defensively:
 *   - never reduce below 1 ply
 *   - never reduce so much that depth-1-reduction goes negative
 *     (that would skip straight past depth 0 with no benefit)
 * ---------------------------------------------------------- */
static inline int lmr_reduction(int depth, int move_idx){
    double raw = std::log((double)depth) * std::log((double)move_idx) / 2.0;
    int reduction = (int)std::max(1.0, raw);
    int max_allowed = depth - 1;          // keep depth-1-reduction >= 0
    if(max_allowed < 1) max_allowed = 1;
    reduction = std::min(reduction, max_allowed);
    return reduction;
}

/* ----------------------------------------------------------
 * Session-level time management.
 *
 * ubgi always starts iterative deepening at depth=1.  PVS::search
 * detects that first call (max_depth==1) and resets the session
 * timer.  Every subsequent call within the same 'go' command shares
 * that timer, giving us a reliable wall-clock budget across all
 * depth iterations regardless of what ubgi.cpp does internally.
 *
 * check_time() is called every 512 nodes; when the session budget
 * is exhausted it sets ctx.stop=true so the search unwinds cleanly.
 * ---------------------------------------------------------- */
static std::chrono::time_point<std::chrono::high_resolution_clock>
    s_pvs_session_start = std::chrono::high_resolution_clock::now();
static int64_t s_pvs_session_limit_ms = 1900;
static bool    s_pvs_session_expired  = false;
static int     s_pvs_prev_score       = 0;
static Move    s_pvs_last_best        = Move({0,0},{0,0});
static bool    s_pvs_has_last_best    = false;

static inline void check_time(SearchContext& ctx){
    if(s_pvs_session_limit_ms <= 0) return;
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::high_resolution_clock::now() - s_pvs_session_start
    ).count();
    if(elapsed >= s_pvs_session_limit_ms){
        s_pvs_session_expired = true;
        ctx.stop = true;
    }
}

/* Material values used for delta pruning in quiescence */
static const int delta_val[7] = {0, 100, 500, 320, 330, 900, 20000};

/* ----------------------------------------------------------
 * Helper: apply a move and return the child, negamax-flipped.
 * Returns nullptr if ctx.stop.
 * ---------------------------------------------------------- */
static inline State* make_child(State* state, const Move& action){
    return state->next_state(action);
}

/*============================================================
 * quiesce — Quiescence Search
 *
 * At depth == 0 the horizon effect means we might evaluate a
 * position right after our queen was captured, giving a wildly
 * wrong score.  Quiescence search keeps searching CAPTURES
 * (and promotions) until the position is "quiet", then returns
 * the static eval.
 *
 * Stand-pat: the static eval is a lower bound because we can
 * always choose to make no capture ("stand pat").  If it
 * already beats beta, cut off immediately.
 *============================================================*/
int PVS::quiesce(
    State*         state,
    int            alpha,
    int            beta,
    int            qdepth,
    GameHistory&   history,
    int            ply,
    SearchContext& ctx,
    const PVSParams& p
){
    ctx.nodes++;
    if((ctx.nodes & 511) == 0) check_time(ctx);
    if(ctx.stop) return 0;

    /* Terminal checks */
    if(state->legal_actions.empty() && state->game_state == UNKNOWN)
        state->get_legal_actions();
    if(state->game_state == WIN)  return P_MAX - ply;
    if(state->game_state == DRAW) return 0;

    int rep_score;
    if(state->check_repetition(history, rep_score)) return rep_score;

    /* Stand-pat: use fast eval without mobility (avoid O(n) alloc in leaves) */
    int stand_pat = state->evaluate(p.use_kp_eval, false, &history);
    if(stand_pat >= beta) return beta;
    if(stand_pat > alpha) alpha = stand_pat;

    /* If we've exhausted quiescence depth, return */
    if(qdepth <= 0) return alpha;

    /* Generate and order moves, then only search captures */
    if(state->legal_actions.empty())
        state->get_legal_actions();
    state->order_moves(ply);

    history.push(state->hash());
    for(const auto& action : state->legal_actions){
        if(!is_tactical(state, action)) continue;  // skip quiet non-promotions

        /* Delta pruning: skip captures that can't raise alpha even assuming
         * we gain the full piece value plus a 200 cp margin.               */
        int vr = (int)action.second.first, vc = (int)action.second.second;
        int victim = state->board.board[1 - state->player][vr][vc];
        if(victim > 0 && victim < 6){  // skip if capturing king (handled by terminal)
            if(stand_pat + delta_val[victim] + 200 < alpha) continue;
        }

        State* next = make_child(state, action);
        bool same   = next->same_player_as_parent();

        int raw;
        if(same){
            raw = quiesce(next,  alpha,  beta, qdepth-1, history, ply+1, ctx, p);
        } else {
            raw = quiesce(next, -beta, -alpha, qdepth-1, history, ply+1, ctx, p);
        }
        int score = same ? raw : -raw;
        score = apply_repetition_policy(score, next, history, p);
        delete next;

        if(ctx.stop) break;
        if(score >= beta){ history.pop(state->hash()); return beta; }
        if(score > alpha)  alpha = score;
    }
    history.pop(state->hash());
    return alpha;
}


/*============================================================
 * eval_ctx — PVS / Negascout node
 *
 * The key idea: after searching the first (best-guess) move
 * with a full [alpha, beta] window, every subsequent move is
 * searched with a NULL window [alpha, alpha+1].  If it fails
 * high (score > alpha) we re-search with the full window —
 * but in practice this re-search rarely happens when move
 * ordering is good, saving a lot of time.
 *
 * Also integrates:
 *   - TT probe at entry / store at exit
 *   - Killer move storage on beta cutoff
 *   - Quiescence search at depth == 0
 *============================================================*/
int PVS::eval_ctx(
    State*         state,
    int            depth,
    int            alpha,
    int            beta,
    GameHistory&   history,
    int            ply,
    SearchContext& ctx,
    const PVSParams& p
){
    ctx.nodes++;
    if(ply > ctx.seldepth) ctx.seldepth = ply;
    if((ctx.nodes & 511) == 0) check_time(ctx);
    if(ctx.stop) return 0;

    bool is_pv = (beta - alpha > 1);   // true when window is not null
    int original_alpha = alpha;

    /* === Move generation === */
    if(state->legal_actions.empty() && state->game_state == UNKNOWN)
        state->get_legal_actions();

    /* === Terminal checks === */
    if(state->game_state == WIN)  return P_MAX - ply;
    if(state->game_state == DRAW) return 0;

    /* === Repetition check BEFORE TT probe ===
     * Must come before TT: the TT score was stored under a different
     * history context and does not account for the current repetition
     * count.  Returning a stale TT score here would cause the engine
     * to treat a forced-draw position as winning (or vice versa).    */
    int rep_score;
    if(state->check_repetition(history, rep_score)) return rep_score;

    /* === TT probe === */
    TTEntry* tte = tt_probe(state->hash());
    if(tte && tte->depth >= depth && ply > 0){
        if(tte->flag == TT_EXACT)                        return tte->score;
        if(tte->flag == TT_LOWER && tte->score >= beta)  return tte->score;
        if(tte->flag == TT_UPPER && tte->score <= alpha) return tte->score;
    }

    /* === Leaf: quiescence search === */
    if(depth <= 0){
        return quiesce(state, alpha, beta, p.quiescence_depth,
                       history, ply, ctx, p);
    }

    /* === Futility pruning, both directions (shallow, non-PV) ===
     * One static eval call serves both checks:
     *   - alpha side (depth==1 only): if even a free piece can't get us
     *     back up to alpha, skip straight to quiescence.
     *   - beta side / Reverse Futility / Static Null Move Pruning
     *     (depth<=6): if the static eval already clears beta by more
     *     than a pawn's worth of margin per remaining ply, this node
     *     will almost certainly fail high — trust the eval and cut.
     *
     * Endgame caveat: with few pieces left, static eval is less
     * reliable (king activity, zugzwang-like stand-offs, and
     * promotion races aren't fully captured by material+PST).
     * Rather than disabling these prunes outright (which would cost
     * real speed exactly when deeper endgame search matters most),
     * widen the safety margin so we only cut when the eval is
     * confidently outside the window.                                */
    if(!is_pv && depth <= 6){
        int feval = state->evaluate(p.use_kp_eval, false, &history);
        bool endgame = state->is_endgame();

        int alpha_margin = endgame ? 450 : 300;
        if(depth == 1 && feval + alpha_margin <= alpha){
            return quiesce(state, alpha, beta, p.quiescence_depth, history, ply, ctx, p);
        }

        // Razoring (depth == 2): if eval is very far below alpha, verify
        // with quiescence before committing to a full search.
        if(depth == 2){
            int razor_margin = endgame ? 650 : 500;
            if(feval + razor_margin <= alpha){
                int qscore = quiesce(state, alpha, beta, p.quiescence_depth,
                                     history, ply, ctx, p);
                if(qscore <= alpha) return qscore;
            }
        }

        int rfp_per_ply = endgame ? 175 : 100;  // wider margin late game
        int rfp_margin = depth * rfp_per_ply;
        if(feval - rfp_margin >= beta){
            return feval;
        }
    }

    /* === Order moves (TT best move + MVV-LVA + killers) === */
    state->order_moves(ply);

    history.push(state->hash());

    /* === Null Move Pruning ===
     * If we skip our turn (null move) and still fail to improve alpha,
     * the position is so bad we can safely prune without searching moves.
     * Only try in non-PV nodes at decent depth.
     *
     * Disabled in the endgame: with few pieces on a 5x6 board, the
     * "skip a turn and you're still fine" assumption breaks down in
     * zugzwang-like stand-offs, where doing nothing would in fact be
     * the worst option. Unlike RFP above, there's no safe "widen the
     * margin" fix here — the underlying assumption itself doesn't
     * hold, so we just skip the prune entirely once heavy material
     * (rooks/queens) drops to one piece or fewer.
     */
    if(!is_pv && depth >= 3 && !state->legal_actions.empty() && !state->is_endgame()){
        State* null_move = new State(state->board, 1 - state->player);
        /* Do NOT push null_move->hash() into history: the null-move state
         * is a synthetic position (same board, side flipped) whose hash can
         * collide with a real position and trigger a false repetition draw
         * deep in the subtree.  The repetition rule applies to legal game
         * positions only; a null move is neither.                          */

        int raw_null = eval_ctx(null_move, depth - 3, -beta, -beta + 1, history, ply + 1, ctx, p);
        int null_score = -raw_null;

        delete null_move;

        if(null_score >= beta){
            history.pop(state->hash());
            return beta;  /* Prune: position is already too good */
        }
    }


    int  best_score = M_MAX - 10;
    Move best_move  = state->legal_actions[0];
    bool first      = true;
    int  move_idx   = 0;

    for(const auto& action : state->legal_actions){
        State* next = make_child(state, action);
        bool   same = next->same_player_as_parent();

        int score;
        if(first){
            /* First move: full window search */
            int raw;
            if(same) raw = eval_ctx(next, depth-1,  alpha,  beta, history, ply+1, ctx, p);
            else     raw = eval_ctx(next, depth-1, -beta,  -alpha, history, ply+1, ctx, p);
            score = same ? raw : -raw;
            first = false;
        } else {
            /* Late Move Reduction: quiet moves late in the list get searched at
             * reduced depth. If they raise alpha we re-search at full depth.   */
            bool is_quiet = !is_capture(state, action) && !is_promotion(state, action);
            bool is_killer = (ply < MAX_PLY) && killer_match(ply, action);
            int reduction = 0;
            if(is_quiet && !is_killer && move_idx >= 3 && depth >= 3){
                reduction = lmr_reduction(depth, move_idx);
            }

            /* Null-window search (possibly at reduced depth) */
            int raw_nw;
            if(same) raw_nw = eval_ctx(next, depth-1-reduction,  alpha,  alpha+1, history, ply+1, ctx, p);
            else     raw_nw = eval_ctx(next, depth-1-reduction, -alpha-1, -alpha,  history, ply+1, ctx, p);
            int score_nw = same ? raw_nw : -raw_nw;

            /* If reduced search failed high, re-search at full depth null-window */
            if(score_nw > alpha && reduction > 0){
                if(same) raw_nw = eval_ctx(next, depth-1,  alpha,  alpha+1, history, ply+1, ctx, p);
                else     raw_nw = eval_ctx(next, depth-1, -alpha-1, -alpha,  history, ply+1, ctx, p);
                score_nw = same ? raw_nw : -raw_nw;
            }

            /* Re-search with full window if null window failed high (PV node) */
            if(score_nw > alpha && score_nw < beta && is_pv){
                int raw_fw;
                if(same) raw_fw = eval_ctx(next, depth-1,  alpha,  beta, history, ply+1, ctx, p);
                else     raw_fw = eval_ctx(next, depth-1, -beta,  -alpha, history, ply+1, ctx, p);
                score = same ? raw_fw : -raw_fw;
            } else {
                score = score_nw;
            }
        }
        move_idx++;

        score = apply_repetition_policy(score, next, history, p);
        delete next;
        if(ctx.stop) break;

        if(score > best_score){
            best_score = score;
            best_move  = action;
        }

        if(score > alpha){
            alpha = score;
        }

        if(alpha >= beta){
            /* Beta cutoff: update killer and history for quiet moves */
            if(!is_capture(state, action)){
                if(ply < MAX_PLY) killer_store(ply, action);
                int fsq = (int)action.first.first  * BOARD_W + (int)action.first.second;
                int tsq = (int)action.second.first * BOARD_W + (int)action.second.second;
                // History gravity: soft-cap to ~512 so old entries don't dominate
                int& h = g_history[state->player][fsq][tsq];
                int  bonus = depth * depth;
                h += bonus - h * bonus / 512;
            }
            tt_store(state->hash(), alpha, depth, TT_LOWER, action);
            history.pop(state->hash());
            return alpha;
        }
    }

    history.pop(state->hash());
    if(ctx.stop) return best_score;

    /* Store result in TT */
    tt_store(state->hash(), best_score, depth,
             (best_score <= original_alpha) ? TT_UPPER : TT_EXACT,
             best_move);

    return best_score;
}


/*============================================================
 * search — Iterative Deepening driver
 *
 * Searches depth 1, 2, 3, … up to max_depth (or until
 * ctx.stop).  Each completed depth updates `result` so we
 * always have a valid best move even if time runs out mid-
 * search.  The TT carries best-move info from shallower
 * depths to guide move ordering in deeper iterations.
 *============================================================*/
SearchResult PVS::search(
    State*         state,
    int            max_depth,
    GameHistory&   history,
    SearchContext& ctx
){
    ctx.reset();
    PVSParams p = PVSParams::from_map(ctx.params);

    /* Reset the session timer on the first depth call (max_depth==1 means
     * ubgi just started a new 'go' command).  All deeper calls within the
     * same move share this timer, giving a reliable total-time budget.    */
    if(max_depth == 1){
        s_pvs_session_start      = std::chrono::high_resolution_clock::now();
        s_pvs_session_limit_ms   = p.time_limit_ms;
        if(s_pvs_session_limit_ms <= 0 || s_pvs_session_limit_ms > 1900){
            s_pvs_session_limit_ms = 1900;
        }
        s_pvs_session_expired    = false;
        s_pvs_prev_score         = 0;
        s_pvs_has_last_best      = false;
        tt_clear();
        killer_clear();
        history_clear();
    }

    if(state->legal_actions.empty())
        state->get_legal_actions();

    /* Seed best_move from the TT (carries over from the previous outer-loop
     * depth iteration, acting as implicit iterative-deepening warmup).     */
    TTEntry* root_tte = tt_probe(state->hash());
    Move seed_move = state->legal_actions.empty()
                     ? Move({0,0},{0,0})
                     : state->legal_actions[0];
    if(root_tte){
        size_t r = root_tte->best_move.first.first;
        size_t c = root_tte->best_move.first.second;
        if(r < (size_t)BOARD_H && c < (size_t)BOARD_W)
            seed_move = root_tte->best_move;
    }
    if(s_pvs_has_last_best){
        seed_move = s_pvs_last_best;
    }

    SearchResult result;
    result.depth     = 0;
    result.best_move = seed_move;
    result.score     = s_pvs_prev_score;  // sensible default if search aborts early

    if(state->legal_actions.empty() || ctx.stop || s_pvs_session_expired){
        ctx.stop = false;
        return result;
    }

    int total_moves = (int)state->legal_actions.size();

    /* Single-depth PVS root search at max_depth.
     * ubgi's outer iterative-deepening loop (depth=1,2,...) provides the
     * depth schedule; the TT populated by previous outer iterations gives
     * the same move-ordering benefit as an internal IID loop.              */
    state->order_moves(0);

    /* === Aspiration window ===
     * Center the window on the previous depth iteration's score and
     * start narrow (+-50cp). If the root score comes back at or beyond
     * an edge of the window, that edge is only a bound, not the exact
     * score, so the window must be widened and the depth re-searched.
     * Width grows geometrically (x4) each retry and is clamped to the
     * fully-open window, so this can only ever cost a little extra
     * time on a big eval swing — it can never return a wrong score or
     * move, since the final accepted pass is always one whose score
     * lands strictly inside its window (or the window is already
     * fully open).                                                       */
    const int full_alpha = M_MAX - 10;
    const int full_beta  = P_MAX + 10;
    int window    = 50;
    int asp_alpha = (max_depth <= 1) ? full_alpha : s_pvs_prev_score - window;
    int asp_beta  = (max_depth <= 1) ? full_beta  : s_pvs_prev_score + window;
    if(asp_alpha < full_alpha) asp_alpha = full_alpha;
    if(asp_beta  > full_beta)  asp_beta  = full_beta;

    int  best_score = full_alpha;
    Move best_move  = seed_move;

    while(true){
        int  alpha      = asp_alpha;
        int  beta       = asp_beta;
        best_score      = full_alpha;
        best_move       = seed_move;
        bool first      = true;
        int  move_index = 0;

        for(const auto& action : state->legal_actions){
            if(ctx.stop) break;

            State* next = state->next_state(action);
            bool   same = next->same_player_as_parent();

            int score;
            if(first){
                int raw;
                if(same) raw = eval_ctx(next, max_depth-1,  alpha,  beta,  history, 1, ctx, p);
                else     raw = eval_ctx(next, max_depth-1, -beta,  -alpha, history, 1, ctx, p);
                score = same ? raw : -raw;
                first = false;
            } else {
                /* LMR at root: quiet late moves searched at reduced depth first */
                bool is_quiet = !is_capture(state, action) && !is_promotion(state, action);
                int reduction = 0;
                if(is_quiet && move_index >= 3 && max_depth >= 3){
                    reduction = lmr_reduction(max_depth, move_index);
                }

                /* Null window at root (possibly reduced) */
                int raw_nw;
                if(same) raw_nw = eval_ctx(next, max_depth-1-reduction,  alpha,  alpha+1, history, 1, ctx, p);
                else     raw_nw = eval_ctx(next, max_depth-1-reduction, -alpha-1, -alpha,  history, 1, ctx, p);
                int score_nw = same ? raw_nw : -raw_nw;

                /* If reduced search failed high, re-search at full depth null window */
                if(score_nw > alpha && reduction > 0){
                    if(same) raw_nw = eval_ctx(next, max_depth-1,  alpha,  alpha+1, history, 1, ctx, p);
                    else     raw_nw = eval_ctx(next, max_depth-1, -alpha-1, -alpha,  history, 1, ctx, p);
                    score_nw = same ? raw_nw : -raw_nw;
                }

                if(score_nw > alpha && score_nw < beta){
                    int raw_fw;
                    if(same) raw_fw = eval_ctx(next, max_depth-1,  alpha,  beta,  history, 1, ctx, p);
                    else     raw_fw = eval_ctx(next, max_depth-1, -beta,  -alpha, history, 1, ctx, p);
                    score = same ? raw_fw : -raw_fw;
                } else {
                    score = score_nw;
                }
            }
            score = apply_repetition_policy(score, next, history, p);
            delete next;

            if(ctx.stop) break;

            if(score > best_score){
                best_score = score;
                best_move  = action;
                /* Keep result updated incrementally — if timer aborts mid-search,
                 * ubgi still gets the best move found so far at this depth.     */
                result.best_move = best_move;
                result.score     = best_score;
                result.depth     = max_depth;
                s_pvs_last_best = best_move;
                s_pvs_has_last_best = true;

                if(score > alpha) alpha = score;

                if(p.report_partial && ctx.on_root_update)
                    ctx.on_root_update({best_move, best_score, max_depth,
                                        move_index + 1, total_moves});
            }
            move_index++;
        }

        if(ctx.stop) break;  // time's up — accept whatever we found, no more retries

        bool fail_low  = (best_score <= asp_alpha) && (asp_alpha > full_alpha);
        bool fail_high = (best_score >= asp_beta)  && (asp_beta  < full_beta);
        if(!fail_low && !fail_high) break;  // score landed inside window: exact, done

        if(fail_low)  asp_alpha = std::max(full_alpha, asp_alpha - window);
        if(fail_high) asp_beta  = std::min(full_beta,  asp_beta  + window);
        window *= 4;  // widen aggressively so we converge in only 1-2 extra searches
    }

    /* Commit final result if search completed cleanly */
    if(!ctx.stop){
        result.best_move = best_move;
        result.score     = best_score;
        result.depth     = max_depth;
        s_pvs_prev_score    = best_score;
        s_pvs_last_best     = best_move;
        s_pvs_has_last_best = true;
    }

    result.seldepth = ctx.seldepth;
    result.nodes    = ctx.nodes;

    /* Reset ctx.stop so ubgi's alive() returns true and sends bestmove.
     * ubgi's own movetime check (total_ms*2 >= movetime_ms) then breaks
     * the outer depth loop naturally.                                     */
    ctx.stop = false;
    return result;
}


/*============================================================
 * PVS — default_params / param_defs
 *============================================================*/
ParamMap PVS::default_params(){
    return {
        {"UseKPEval",       "true"},
        {"UseEvalMobility", "true"},
        {"ReportPartial",   "false"},
        {"QuiescenceDepth", "4"},
        {"RepetitionLimit", "3"},
        {"RepetitionPenalty", "80"},
        {"RepetitionAttackMargin", "30"},
        {"TimeLimit",       "1900"},
    };
}

std::vector<ParamDef> PVS::param_defs(){
    return {
        {"UseKPEval",       ParamDef::CHECK,  "true"},
        {"UseEvalMobility", ParamDef::CHECK,  "true"},
        {"ReportPartial",   ParamDef::CHECK,  "false"},
        {"QuiescenceDepth", ParamDef::SPIN, "4"},
        {"RepetitionLimit", ParamDef::SPIN, "3"},
        {"RepetitionPenalty", ParamDef::SPIN, "80"},
        {"RepetitionAttackMargin", ParamDef::SPIN, "30"},
        {"TimeLimit",       ParamDef::SPIN, "1900"},
    };
}