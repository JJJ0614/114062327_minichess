#pragma once
#include "search_types.hpp"
#include "game_history.hpp"

struct MMParams {
    bool use_kp_eval = true;
    bool use_eval_mobility = true;
    bool report_partial = true;
    int repetition_limit = 3;
    int repetition_penalty = 80;
    int repetition_attack_margin = 30;

    static MMParams from_map(const ParamMap& m){
        MMParams p;
        p.use_kp_eval       = param_bool(m, "UseKPEval", true);
        p.use_eval_mobility = param_bool(m, "UseEvalMobility", true);
        p.report_partial    = param_bool(m, "ReportPartial", true);
        p.repetition_limit  = param_int (m, "RepetitionLimit", 3);
        p.repetition_penalty = param_int(m, "RepetitionPenalty", 80);
        p.repetition_attack_margin = param_int(m, "RepetitionAttackMargin", 30);
        return p;
    }
};

struct ABParams {
    bool use_kp_eval = true;
    bool use_eval_mobility = true;
    bool report_partial = true;

    static ABParams from_map(const ParamMap& m){
        ABParams p;
        p.use_kp_eval       = param_bool(m, "UseKPEval", true);
        p.use_eval_mobility = param_bool(m, "UseEvalMobility", true);
        p.report_partial    = param_bool(m, "ReportPartial", true);
        return p;
    }
};

class AlphaBeta {
public:
    static int eval_ctx(
        State *state,
        int depth,
        int alpha,
        int beta,
        GameHistory& history,
        int ply,
        SearchContext& ctx,
        const ABParams& p
    );
    static SearchResult search(
        State *state,
        int depth,
        GameHistory& history,
        SearchContext& ctx
    );

    static ParamMap default_params();
    static std::vector<ParamDef> param_defs();
};

/*============================================================
 * PVS Params
 *============================================================*/
struct PVSParams {
    bool use_kp_eval      = true;
    bool use_eval_mobility = true;
    bool report_partial   = false;
    int  quiescence_depth = 4;   // extra plies for quiescence search
    int  repetition_limit = 3;   // position occurrence count that is forced draw
    int  repetition_penalty = 80; // soft penalty before the forced draw
    int  repetition_attack_margin = 30;
    int  time_limit_ms    = 1900; // safe wall-clock budget under the 2s move limit

    static PVSParams from_map(const ParamMap& m){
        PVSParams p;
        p.use_kp_eval        = param_bool(m, "UseKPEval",        true);
        p.use_eval_mobility  = param_bool(m, "UseEvalMobility",  true);
        p.report_partial     = param_bool(m, "ReportPartial",    false);
        p.quiescence_depth   = param_int (m, "QuiescenceDepth",  4);
        p.repetition_limit   = param_int (m, "RepetitionLimit",  3);
        p.repetition_penalty = param_int (m, "RepetitionPenalty", 80);
        p.repetition_attack_margin = param_int(m, "RepetitionAttackMargin", 30);
        p.time_limit_ms      = param_int (m, "TimeLimit",        1900);
        return p;
    }
};

/*============================================================
 * PVS — Principal Variation Search
 *
 * Combines:
 *   - Iterative Deepening (search() drives depth 1..N)
 *   - PVS / Negascout     (eval_ctx)
 *   - Quiescence Search   (quiesce)
 *   - Transposition Table (via tt_probe / tt_store in state.hpp)
 *   - Move ordering       (via state->order_moves(ply))
 *   - Killer heuristic    (via killer_store / killer_match)
 *============================================================*/
class PVS {
public:
    /* Quiescence search — called at depth <= 0 to resolve captures */
    static int quiesce(
        State*        state,
        int           alpha,
        int           beta,
        int           qdepth,   // remaining quiescence plies
        GameHistory&  history,
        int           ply,
        SearchContext& ctx,
        const PVSParams& p
    );

    /* Main negamax + PVS node */
    static int eval_ctx(
        State*        state,
        int           depth,
        int           alpha,
        int           beta,
        GameHistory&  history,
        int           ply,
        SearchContext& ctx,
        const PVSParams& p
    );

    /* Iterative-deepening root: searches depth 1, 2, … up to `max_depth`
     * or until ctx.stop is set by the time-manager.                      */
    static SearchResult search(
        State*        state,
        int           max_depth,
        GameHistory&  history,
        SearchContext& ctx
    );

    static ParamMap              default_params();
    static std::vector<ParamDef> param_defs();
};

class MiniMax{
public:
    static int eval_ctx(
        State *state,
        int depth,
        GameHistory& history,
        int ply,
        SearchContext& ctx,
        const MMParams& p
    );
    static SearchResult search(
        State *state,
        int depth,
        GameHistory& history,
        SearchContext& ctx
    );

    static ParamMap default_params();
    static std::vector<ParamDef> param_defs();
};
