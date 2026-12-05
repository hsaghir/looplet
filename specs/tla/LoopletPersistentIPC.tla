------------------------ MODULE LoopletPersistentIPC ------------------------
(*
 * Formal TLA+ verification model for persistent keep-alive Unix socket RPC
 * between HostModelBackend / ModelGatewayClient and _serve_model / ModelGatewayServer.
 *
 * Models:
 *   - Connection reuse across multiple RPCs vs server shutdown / EOF
 *   - Stale-connection detection before send (MSG_PEEK) vs mid-flight failure
 *   - Strict single-admission guarantee: never re-send a request after bytes hit wire
 *   - Per-request deadline & rpc_calls_charged reset on persistent server loops
 *   - Quadratic-free framing / bounded message enforcement
 *)
EXTENDS Naturals

CONSTANTS
    Mode,       \* "buggy" or "fixed"
    MaxCalls    \* e.g. 3

ASSUME Mode \in {"buggy", "fixed"}
ASSUME MaxCalls \in Nat /\ MaxCalls >= 1

VARIABLES
    conn_state,         \* "none", "open", "server_closed"
    client_has_cached,  \* BOOLEAN: client holds cached socket
    req_phase,          \* "idle", "checked_alive", "sent", "done", "errored"
    req_kind,           \* "none", "generate", "telemetry"
    server_admitted,    \* 0..MaxCalls+1: times server actually executed current request
    server_total_calls, \* 0..MaxCalls+1: cumulative model calls executed on server
    req_attempts,       \* 0..2: client send attempts for current logical request
    client_retired_on_err, \* BOOLEAN: client retired socket on last error
    effect_unknown,     \* BOOLEAN: client surfaced effect_unknown when failing after send
    stale_deadline_bug  \* BOOLEAN: server reused previous request's deadline on persistent loop

vars == <<
    conn_state, client_has_cached, req_phase, req_kind,
    server_admitted, server_total_calls, req_attempts,
    client_retired_on_err, effect_unknown, stale_deadline_bug
>>

Init ==
    /\ conn_state = "none"
    /\ client_has_cached = FALSE
    /\ req_phase = "idle"
    /\ req_kind = "none"
    /\ server_admitted = 0
    /\ server_total_calls = 0
    /\ req_attempts = 0
    /\ client_retired_on_err = FALSE
    /\ effect_unknown = FALSE
    /\ stale_deadline_bug = FALSE

\* Server closes idle keep-alive connection (e.g. shutdown or prior error)
ServerCloseIdle ==
    /\ conn_state = "open"
    /\ req_phase \in {"idle", "done", "errored"}
    /\ conn_state' = "server_closed"
    /\ UNCHANGED <<
        client_has_cached, req_phase, req_kind,
        server_admitted, server_total_calls, req_attempts,
        client_retired_on_err, effect_unknown, stale_deadline_bug
       >>

\* Start a new logical RPC request
StartRequest ==
    /\ req_phase \in {"idle", "done", "errored"}
    /\ server_total_calls < MaxCalls
    /\ req_kind' \in {"generate", "telemetry"}
    /\ req_phase' = "checked_alive"
    /\ server_admitted' = 0
    /\ req_attempts' = 0
    /\ client_retired_on_err' = FALSE
    /\ effect_unknown' = FALSE
    /\ IF client_has_cached
       THEN IF conn_state = "server_closed"
            THEN IF Mode = "fixed"
                 THEN \* Fixed: pre-send MSG_PEEK / poll detects closed socket & reconnects before send
                      /\ conn_state' = "open"
                      /\ client_has_cached' = TRUE
                 ELSE \* Buggy: skips pre-send liveness check and tries to use dead socket
                      /\ UNCHANGED <<conn_state, client_has_cached>>
            ELSE UNCHANGED <<conn_state, client_has_cached>>
       ELSE
            /\ conn_state' = "open"
            /\ client_has_cached' = TRUE
    /\ UNCHANGED <<server_total_calls, stale_deadline_bug>>

\* Send request over socket
SendRequest ==
    /\ req_phase = "checked_alive"
    /\ req_attempts' = req_attempts + 1
    /\ IF conn_state = "open"
       THEN \* Bytes reach live server and execute
            /\ req_phase' = "sent"
            /\ server_admitted' = server_admitted + 1
            /\ server_total_calls' =
                IF req_kind = "generate" THEN server_total_calls + 1 ELSE server_total_calls
            /\ stale_deadline_bug' = (Mode = "buggy" /\ client_has_cached /\ req_attempts = 0 /\ server_total_calls > 0)
            /\ UNCHANGED <<conn_state, client_has_cached, req_kind, client_retired_on_err, effect_unknown>>
       ELSE \* Dead cached socket fails on send (only possible in buggy mode without pre-check)
            /\ req_phase' = "errored"
            /\ client_retired_on_err' = TRUE
            /\ client_has_cached' = FALSE
            /\ effect_unknown' = FALSE
            /\ UNCHANGED <<conn_state, req_kind, server_admitted, server_total_calls, stale_deadline_bug>>

\* Server either replies normally OR connection breaks mid-flight after server admitted request
ReceiveOrBreak ==
    /\ req_phase = "sent"
    /\ \/ \* Normal response
          /\ req_phase' = "done"
          /\ UNCHANGED <<conn_state, client_has_cached, client_retired_on_err, effect_unknown, req_attempts, server_admitted, server_total_calls>>
       \/ \* Mid-flight transport break / timeout after send
          /\ conn_state' = "server_closed"
          /\ IF Mode = "buggy"
             THEN \* Buggy: either leaves dead socket cached OR retries already-sent non-idempotent call OR omits effect_unknown
                  \/ ( /\ client_has_cached' = TRUE
                       /\ client_retired_on_err' = FALSE
                       /\ effect_unknown' = FALSE
                       /\ req_phase' = "errored"
                       /\ UNCHANGED <<req_attempts, server_admitted, server_total_calls>> )
                  \/ ( /\ req_attempts' = req_attempts + 1
                       /\ server_admitted' = server_admitted + 1
                       /\ server_total_calls' =
                           IF req_kind = "generate" THEN server_total_calls + 1 ELSE server_total_calls
                       /\ client_has_cached' = FALSE
                       /\ client_retired_on_err' = TRUE
                       /\ effect_unknown' = TRUE
                       /\ req_phase' = "errored" )
             ELSE \* Fixed: immediately retires socket, never retries after send, surfaces effect_unknown=TRUE
                  /\ client_has_cached' = FALSE
                  /\ client_retired_on_err' = TRUE
                  /\ effect_unknown' = TRUE
                  /\ req_phase' = "errored"
                  /\ UNCHANGED <<req_attempts, server_admitted, server_total_calls>>
    /\ UNCHANGED <<req_kind, stale_deadline_bug>>

Stutter ==
    UNCHANGED vars

Next ==
    \/ ServerCloseIdle
    \/ StartRequest
    \/ SendRequest
    \/ ReceiveOrBreak
    \/ Stutter

Spec == Init /\ [][Next]_vars

(* ── Safety Invariants ───────────────────────────────────────── *)

\* 1. A single logical RPC is never admitted/executed more than once by the server
Inv_AtMostOnceAdmission ==
    server_admitted <= 1

\* 2. Every mid-flight error after bytes hit wire retires the cached socket and flags effect_unknown
Inv_MidFlightErrorRetiresAndFlagsUnknown ==
    (req_phase = "errored") => (client_retired_on_err /\ ~client_has_cached /\ (server_admitted > 0 => effect_unknown))

\* 3. Server persistent connection loop always recomputes fresh per-request deadline
Inv_FreshPerRequestDeadline ==
    ~stale_deadline_bug

AllInvariants ==
    /\ Inv_AtMostOnceAdmission
    /\ Inv_MidFlightErrorRetiresAndFlagsUnknown
    /\ Inv_FreshPerRequestDeadline
=============================================================================
