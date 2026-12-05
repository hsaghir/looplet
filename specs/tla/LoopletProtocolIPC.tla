------------------------- MODULE LoopletProtocolIPC -------------------------
(*
 * Formal TLA+ verification model for Looplet IPC, adapter, gateway, state
 * service, RPC queue, and tool-dispatch/permission-snapshot state machines.
 *)
EXTENDS Naturals, Sequences

CONSTANTS
    Mode

ASSUME Mode \in {"buggy", "fixed"}

VARIABLES
    \* MCPToolAdapter startup / close / stderr drain
    mcp_state,          \* "stopped", "ready", "closed"
    mcp_t1_checked,     \* BOOLEAN: thread 1 saw _proc is None before spawn
    mcp_t2_checked,     \* BOOLEAN: thread 2 saw _proc is None before spawn
    mcp_procs,          \* 0..2: spawned subprocess count currently alive
    mcp_orphaned_proc,  \* BOOLEAN: double-spawn or leaked subprocess

    \* ModelGateway & StateService shutdown / handle close / effect uncertainty
    srv_stop,           \* BOOLEAN: shutdown RPC received
    srv_active_conns,   \* 0..2: open client sockets
    gw_loop_ctx_bound,  \* BOOLEAN: ModelGatewayHandle._loop_context still held after close
    gw_closed,          \* BOOLEAN
    state_call_errored, \* BOOLEAN: state/call returned error after possible server mutation
    state_effect_unknown, \* BOOLEAN: StateServiceError carries effect_unknown

    \* RPCServer deferred queue & max_steps restoration
    rpc_watcher_active, \* BOOLEAN
    rpc_deferred_lost,  \* BOOLEAN: _requeue_deferred raced with concurrent _pump_stdin
    rpc_state_mutated,  \* BOOLEAN: DefaultState.max_steps leaked after run

    \* BaseToolRegistry & PermissionHook TOCTOU
    prepared_bound_spec, \* 0..2: spec version bound at prepare_call
    current_spec,        \* 1..2: registry spec version at dispatch
    prepared_args_hash,  \* 1..2: args hash bound at prepare_call
    dispatched_args_hash,\* 1..2: args hash at dispatch (mutated by hook/caller)
    toctou_executed      \* BOOLEAN: dispatch used stale prepared args on changed spec/args

vars == <<
    mcp_state, mcp_t1_checked, mcp_t2_checked, mcp_procs, mcp_orphaned_proc,
    srv_stop, srv_active_conns, gw_loop_ctx_bound, gw_closed,
    state_call_errored, state_effect_unknown,
    rpc_watcher_active, rpc_deferred_lost, rpc_state_mutated,
    prepared_bound_spec, current_spec, prepared_args_hash,
    dispatched_args_hash, toctou_executed
>>

Init ==
    /\ mcp_state = "stopped"
    /\ mcp_t1_checked = FALSE
    /\ mcp_t2_checked = FALSE
    /\ mcp_procs = 0
    /\ mcp_orphaned_proc = FALSE
    /\ srv_stop = FALSE
    /\ srv_active_conns = 1
    /\ gw_loop_ctx_bound = TRUE
    /\ gw_closed = FALSE
    /\ state_call_errored = FALSE
    /\ state_effect_unknown = FALSE
    /\ rpc_watcher_active = TRUE
    /\ rpc_deferred_lost = FALSE
    /\ rpc_state_mutated = FALSE
    /\ prepared_bound_spec = 1
    /\ current_spec = 1
    /\ prepared_args_hash = 1
    /\ dispatched_args_hash = 1
    /\ toctou_executed = FALSE

\* MCPToolAdapter concurrent start / close (two callers racing on _ensure_started)
MCPCheckNotStarted ==
    /\ mcp_state = "stopped"
    /\ ( \/ /\ ~mcp_t1_checked
            /\ mcp_t1_checked' = TRUE
            /\ UNCHANGED mcp_t2_checked
         \/ /\ ~mcp_t2_checked
            /\ mcp_t2_checked' = TRUE
            /\ UNCHANGED mcp_t1_checked
       )
    /\ UNCHANGED <<
        mcp_state, mcp_procs, mcp_orphaned_proc,
        srv_stop, srv_active_conns, gw_loop_ctx_bound, gw_closed,
        state_call_errored, state_effect_unknown,
        rpc_watcher_active, rpc_deferred_lost, rpc_state_mutated,
        prepared_bound_spec, current_spec, prepared_args_hash,
        dispatched_args_hash, toctou_executed
       >>

MCPSpawn ==
    /\ (mcp_t1_checked \/ mcp_t2_checked)
    /\ IF Mode = "buggy"
       THEN \* Bug: no lifecycle lock -> both threads spawn a subprocess, or spawn after close!
            /\ mcp_state' = IF mcp_state = "closed" THEN "closed" ELSE "ready"
            /\ mcp_procs' = mcp_procs + 1
            /\ mcp_orphaned_proc' = (mcp_procs + 1 > 1 \/ mcp_state = "closed")
            /\ IF mcp_t1_checked
               THEN mcp_t1_checked' = FALSE /\ UNCHANGED mcp_t2_checked
               ELSE mcp_t2_checked' = FALSE /\ UNCHANGED mcp_t1_checked
       ELSE \* Fixed: lifecycle lock serializes check + spawn and aborts if closed/ready
            /\ mcp_state = "stopped"
            /\ mcp_state' = "ready"
            /\ mcp_procs' = 1
            /\ mcp_orphaned_proc' = FALSE
            /\ mcp_t1_checked' = FALSE
            /\ mcp_t2_checked' = FALSE
    /\ UNCHANGED <<
        srv_stop, srv_active_conns, gw_loop_ctx_bound, gw_closed,
        state_call_errored, state_effect_unknown,
        rpc_watcher_active, rpc_deferred_lost, rpc_state_mutated,
        prepared_bound_spec, current_spec, prepared_args_hash,
        dispatched_args_hash, toctou_executed
       >>

MCPClose ==
    /\ mcp_state /= "closed"
    /\ mcp_state' = "closed"
    /\ mcp_procs' = 0
    /\ IF Mode = "fixed"
       THEN /\ mcp_t1_checked' = FALSE
            /\ mcp_t2_checked' = FALSE
       ELSE UNCHANGED <<mcp_t1_checked, mcp_t2_checked>>
    /\ UNCHANGED <<
        mcp_orphaned_proc,
        srv_stop, srv_active_conns, gw_loop_ctx_bound, gw_closed,
        state_call_errored, state_effect_unknown,
        rpc_watcher_active, rpc_deferred_lost, rpc_state_mutated,
        prepared_bound_spec, current_spec, prepared_args_hash,
        dispatched_args_hash, toctou_executed
       >>

\* ModelGateway / StateService shutdown RPC
ServerShutdownRPC ==
    /\ ~srv_stop
    /\ srv_stop' = TRUE
    /\ srv_active_conns' = IF Mode = "buggy" THEN srv_active_conns ELSE 0
    /\ UNCHANGED <<
        mcp_state, mcp_t1_checked, mcp_t2_checked, mcp_procs, mcp_orphaned_proc,
        gw_loop_ctx_bound, gw_closed,
        state_call_errored, state_effect_unknown,
        rpc_watcher_active, rpc_deferred_lost, rpc_state_mutated,
        prepared_bound_spec, current_spec, prepared_args_hash,
        dispatched_args_hash, toctou_executed
       >>

GatewayHandleClose ==
    /\ ~gw_closed
    /\ gw_closed' = TRUE
    /\ gw_loop_ctx_bound' = IF Mode = "buggy" THEN TRUE ELSE FALSE
    /\ UNCHANGED <<
        mcp_state, mcp_t1_checked, mcp_t2_checked, mcp_procs, mcp_orphaned_proc,
        srv_stop, srv_active_conns,
        state_call_errored, state_effect_unknown,
        rpc_watcher_active, rpc_deferred_lost, rpc_state_mutated,
        prepared_bound_spec, current_spec, prepared_args_hash,
        dispatched_args_hash, toctou_executed
       >>

StateServiceCallServerError ==
    /\ ~state_call_errored
    /\ state_call_errored' = TRUE
    /\ state_effect_unknown' = (Mode = "fixed")
    /\ UNCHANGED <<
        mcp_state, mcp_t1_checked, mcp_t2_checked, mcp_procs, mcp_orphaned_proc,
        srv_stop, srv_active_conns, gw_loop_ctx_bound, gw_closed,
        rpc_watcher_active, rpc_deferred_lost, rpc_state_mutated,
        prepared_bound_spec, current_spec, prepared_args_hash,
        dispatched_args_hash, toctou_executed
       >>

RPCRequeueAndFinish ==
    /\ rpc_watcher_active
    /\ rpc_watcher_active' = FALSE
    /\ rpc_deferred_lost' = (Mode = "buggy")
    /\ rpc_state_mutated' = (Mode = "buggy")
    /\ UNCHANGED <<
        mcp_state, mcp_t1_checked, mcp_t2_checked, mcp_procs, mcp_orphaned_proc,
        srv_stop, srv_active_conns, gw_loop_ctx_bound, gw_closed,
        state_call_errored, state_effect_unknown,
        prepared_bound_spec, current_spec, prepared_args_hash,
        dispatched_args_hash, toctou_executed
       >>

\* Tool registry spec replacement between prepare_call and dispatch
MutateSpecOrArgs ==
    /\ ~toctou_executed
    /\ current_spec' = 2
    /\ UNCHANGED <<
        mcp_state, mcp_t1_checked, mcp_t2_checked, mcp_procs, mcp_orphaned_proc,
        srv_stop, srv_active_conns, gw_loop_ctx_bound, gw_closed,
        state_call_errored, state_effect_unknown,
        rpc_watcher_active, rpc_deferred_lost, rpc_state_mutated,
        prepared_bound_spec, prepared_args_hash, dispatched_args_hash, toctou_executed
       >>

DispatchWithPreparedCheck ==
    /\ ~toctou_executed
    /\ IF current_spec /= prepared_bound_spec
       THEN IF Mode = "buggy"
            THEN \* Bug: _looplet_prepared_args only checks call.tool! Reuses stale spec prep!
                 /\ toctou_executed' = TRUE
                 /\ UNCHANGED <<prepared_bound_spec, prepared_args_hash>>
            ELSE \* Fixed: invalidates stale preparation when spec identity changes
                 /\ prepared_bound_spec' = current_spec
                 /\ prepared_args_hash' = dispatched_args_hash
                 /\ toctou_executed' = FALSE
       ELSE UNCHANGED <<prepared_bound_spec, prepared_args_hash, toctou_executed>>
    /\ UNCHANGED <<
        mcp_state, mcp_t1_checked, mcp_t2_checked, mcp_procs, mcp_orphaned_proc,
        srv_stop, srv_active_conns, gw_loop_ctx_bound, gw_closed,
        state_call_errored, state_effect_unknown,
        rpc_watcher_active, rpc_deferred_lost, rpc_state_mutated,
        current_spec, dispatched_args_hash
       >>

Stutter ==
    UNCHANGED vars

Next ==
    \/ MCPCheckNotStarted
    \/ MCPSpawn
    \/ MCPClose
    \/ ServerShutdownRPC
    \/ GatewayHandleClose
    \/ StateServiceCallServerError
    \/ RPCRequeueAndFinish
    \/ MutateSpecOrArgs
    \/ DispatchWithPreparedCheck
    \/ Stutter

Spec == Init /\ [][Next]_vars

(* ── Safety Invariants ───────────────────────────────────────── *)

\* 1. MCPToolAdapter never spawns duplicate/orphaned processes or leaves procs after close
Inv_MCPNoOrphanProc ==
    /\ ~mcp_orphaned_proc
    /\ (mcp_state = "closed") => (mcp_procs = 0)

\* 2. Server shutdown closes active connections
Inv_ShutdownClosesConnections ==
    srv_stop => (srv_active_conns = 0)

\* 3. ModelGatewayHandle.close() clears _loop_context binding
Inv_GatewayCloseClearsLoopContext ==
    gw_closed => ~gw_loop_ctx_bound

\* 4. StateService error on state/call signals effect_unknown
Inv_StateCallErrorSignalsUnknown ==
    state_call_errored => state_effect_unknown

\* 5. RPCServer requeue & state restoration leave no lost messages or leaked max_steps
Inv_RPCCleanFinish ==
    ~rpc_deferred_lost /\ ~rpc_state_mutated

\* 6. Prepared tool args never suffer spec/args TOCTOU reuse
Inv_NoPreparedArgsTOCTOU ==
    ~toctou_executed

AllInvariants ==
    /\ Inv_MCPNoOrphanProc
    /\ Inv_ShutdownClosesConnections
    /\ Inv_GatewayCloseClearsLoopContext
    /\ Inv_StateCallErrorSignalsUnknown
    /\ Inv_RPCCleanFinish
    /\ Inv_NoPreparedArgsTOCTOU
=============================================================================
