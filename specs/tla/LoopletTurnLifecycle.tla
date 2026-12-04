------------------------ MODULE LoopletTurnLifecycle ------------------------
(*
 * Formal TLA+ verification model for the Looplet loop turn lifecycle,
 * speculative streaming, permission & pre-dispatch gating, post-dispatch
 * receipt durability, parse recovery, deadline/cancel enforcement, terminal
 * done() handling, async compaction cancellation, finalizer hook chaining,
 * and checkpoint/resume terminal safety.
 *
 * Parameter Mode \in {"buggy", "fixed"} switches between the pre-fix
 * codebase behavior and the repaired transition guards.
 *)
EXTENDS Naturals, FiniteSets

CONSTANTS
    Mode,               \* "buggy" or "fixed"
    MaxSteps,           \* Maximum step budget (e.g., 2)
    MaxParseRecovery    \* Maximum consecutive parse recovery attempts (e.g., 1)

ASSUME Mode \in {"buggy", "fixed"}
ASSUME MaxSteps \in Nat /\ MaxSteps >= 1
ASSUME MaxParseRecovery \in Nat /\ MaxParseRecovery >= 1

CallIds == {"reg1", "done1"}

VARIABLES
    run_status,         \* "created", "running", "completed", "stopped", "failed", "cancelled"
    run_phase,          \* "starting", "prompting", "llm", "dispatching", "finalizing", "terminal"
    step_num,           \* 0..MaxSteps
    parse_failures,     \* 0..MaxParseRecovery+1
    parse_recovered,    \* BOOLEAN: current LLM turn came from parse recovery
    has_turns_ctx,      \* BOOLEAN: whether TurnState/turns is present (FALSE in plain text path)
    has_ckpt_store,     \* BOOLEAN: whether CheckpointHook / checkpoint_store is active
    cancel_requested,   \* BOOLEAN: external CancelToken triggered
    deadline_expired,   \* BOOLEAN: step/wall deadline expired
    speculative_hook_safe, \* BOOLEAN: FALSE when subclass overrides passive hook method
    speculative_on,     \* BOOLEAN: speculative streaming active this turn
    pending_ckpt,       \* SUBSET CallIds: calls durably written to step_N_pending
    executed_effects,   \* SUBSET CallIds: calls whose tool body actually ran
    committed_receipts, \* SUBSET CallIds: calls durably appended to state.steps
    speculative_receipts, \* SUBSET CallIds: drained speculative receipts recorded on state.metadata
    perm_checked,       \* SUBSET CallIds: calls checked by pre_dispatch/check_permission
    pending_call,       \* {"none", "reg1", "done1"}: call chosen by LLM for current turn
    done_rejected,      \* BOOLEAN: terminal tool ran but rejected / denied
    stop_hook_armed,    \* BOOLEAN: a should_stop hook wants to stop after step
    stop_honored,       \* BOOLEAN: whether stop_reason/should_stop ran after rejected done
    end_hooks_left,     \* 0..2: remaining on_loop_end hooks
    end_hooks_ran,      \* 0..2: how many on_loop_end hooks actually executed
    end_hook1_failed,   \* BOOLEAN: first end hook threw an exception
    compact_mutated,    \* BOOLEAN: run_compact_async already mutated conversation before cancel
    compact_reset_marked, \* BOOLEAN: _mark_provider_compaction recorded reset
    ckpt_terminal_no_turnstate, \* BOOLEAN: terminal checkpoint saved without TURN_STATE_KEY
    ckpt_pending_unresolved,    \* BOOLEAN: terminal checkpoint still carries pending_calls
    resume_outcome      \* "none", "resumed", "short_circuit", "uncertain_error", "restarted_bug"

vars == <<
    run_status, run_phase, step_num, parse_failures, parse_recovered,
    has_turns_ctx, has_ckpt_store, cancel_requested, deadline_expired,
    speculative_hook_safe, speculative_on, pending_ckpt, executed_effects,
    committed_receipts, speculative_receipts, perm_checked, pending_call,
    done_rejected, stop_hook_armed, stop_honored, end_hooks_left,
    end_hooks_ran, end_hook1_failed, compact_mutated,
    compact_reset_marked, ckpt_terminal_no_turnstate,
    ckpt_pending_unresolved, resume_outcome
>>

TerminalStatuses == {"completed", "stopped", "failed", "cancelled"}

Init ==
    /\ run_status = "created"
    /\ run_phase = "starting"
    /\ step_num = 0
    /\ parse_failures = 0
    /\ parse_recovered = FALSE
    /\ has_turns_ctx \in {TRUE, FALSE}
    /\ has_ckpt_store \in {TRUE, FALSE}
    /\ cancel_requested = FALSE
    /\ deadline_expired = FALSE
    /\ speculative_hook_safe \in {TRUE, FALSE}
    /\ speculative_on = FALSE
    /\ pending_ckpt = {}
    /\ executed_effects = {}
    /\ committed_receipts = {}
    /\ speculative_receipts = {}
    /\ perm_checked = {}
    /\ pending_call = "none"
    /\ done_rejected = FALSE
    /\ stop_hook_armed \in {TRUE, FALSE}
    /\ stop_honored = FALSE
    /\ end_hooks_left = 2
    /\ end_hooks_ran = 0
    /\ end_hook1_failed = FALSE
    /\ compact_mutated = FALSE
    /\ compact_reset_marked = FALSE
    /\ ckpt_terminal_no_turnstate = FALSE
    /\ ckpt_pending_unresolved = FALSE
    /\ resume_outcome = "none"

\* External cancellation or deadline expiration before/during LLM
TriggerCancelOrDeadline ==
    /\ run_status \in {"created", "running"}
    /\ run_phase \in {"starting", "prompting", "llm"}
    /\ \/ (cancel_requested' = TRUE /\ UNCHANGED deadline_expired)
       \/ (deadline_expired' = TRUE /\ UNCHANGED cancel_requested)
    /\ UNCHANGED <<
        run_status, run_phase, step_num, parse_failures, parse_recovered,
        has_turns_ctx, has_ckpt_store, speculative_hook_safe, speculative_on,
        pending_ckpt, executed_effects, committed_receipts,
        speculative_receipts, perm_checked, pending_call, done_rejected,
        stop_hook_armed, stop_honored, end_hooks_left, end_hooks_ran,
        end_hook1_failed, compact_mutated, compact_reset_marked,
        ckpt_terminal_no_turnstate, ckpt_pending_unresolved, resume_outcome
       >>

\* Start loop -> prompting
StartLoop ==
    /\ run_status = "created"
    /\ run_phase = "starting"
    /\ run_status' = "running"
    /\ run_phase' = "prompting"
    /\ UNCHANGED <<
        step_num, parse_failures, parse_recovered, has_turns_ctx,
        has_ckpt_store, cancel_requested, deadline_expired,
        speculative_hook_safe, speculative_on, pending_ckpt,
        executed_effects, committed_receipts, speculative_receipts,
        perm_checked, pending_call, done_rejected, stop_hook_armed,
        stop_honored, end_hooks_left, end_hooks_ran, end_hook1_failed,
        compact_mutated, compact_reset_marked, ckpt_terminal_no_turnstate,
        ckpt_pending_unresolved, resume_outcome
       >>

\* Enter LLM phase; decide whether speculative streaming is enabled
BeginLLM ==
    /\ run_status = "running"
    /\ run_phase = "prompting"
    /\ step_num < MaxSteps
    /\ ~cancel_requested
    /\ ~deadline_expired
    /\ run_phase' = "llm"
    /\ parse_recovered' = FALSE
    /\ done_rejected' = FALSE
    /\ speculative_on' =
        IF Mode = "buggy"
        THEN (has_turns_ctx /\ ~has_ckpt_store) \* Bug: passive subclass check allows unsafe hook
        ELSE (has_turns_ctx /\ ~has_ckpt_store /\ speculative_hook_safe)
    /\ UNCHANGED <<
        run_status, step_num, parse_failures, has_turns_ctx, has_ckpt_store,
        cancel_requested, deadline_expired, speculative_hook_safe,
        pending_ckpt, executed_effects, committed_receipts,
        speculative_receipts, perm_checked, pending_call, stop_hook_armed,
        stop_honored, end_hooks_left, end_hooks_ran, end_hook1_failed,
        compact_mutated, compact_reset_marked, ckpt_terminal_no_turnstate,
        ckpt_pending_unresolved, resume_outcome
       >>

\* Speculative streaming execution of reg1 during LLM phase
SpeculativeExecute ==
    /\ run_status = "running"
    /\ run_phase = "llm"
    /\ speculative_on
    /\ "reg1" \notin executed_effects
    /\ IF Mode = "buggy"
       THEN \* Bug: executes even if cancel/deadline happened mid-stream or hook is unsafe
            /\ executed_effects' = executed_effects \cup {"reg1"}
            /\ pending_call' = "reg1"
            /\ perm_checked' = IF speculative_hook_safe THEN perm_checked \cup {"reg1"} ELSE perm_checked
       ELSE \* Fixed: checks cancel/deadline before submitting; safe hooks guaranteed
            /\ ~cancel_requested
            /\ ~deadline_expired
            /\ speculative_hook_safe
            /\ perm_checked' = perm_checked \cup {"reg1"}
            /\ executed_effects' = executed_effects \cup {"reg1"}
            /\ pending_call' = "reg1"
    /\ UNCHANGED <<
        run_status, run_phase, step_num, parse_failures, parse_recovered,
        has_turns_ctx, has_ckpt_store, cancel_requested, deadline_expired,
        speculative_hook_safe, speculative_on, pending_ckpt,
        committed_receipts, speculative_receipts, done_rejected,
        stop_hook_armed, stop_honored, end_hooks_left, end_hooks_ran,
        end_hook1_failed, compact_mutated, compact_reset_marked,
        ckpt_terminal_no_turnstate, ckpt_pending_unresolved, resume_outcome
       >>

\* LLM fails to parse, enters parse recovery and recovers a valid call
ParseFailAndRecover ==
    /\ run_status = "running"
    /\ run_phase = "llm"
    /\ pending_call = "none"
    /\ parse_failures < MaxParseRecovery
    /\ parse_failures' = parse_failures + 1
    /\ parse_recovered' = TRUE
    /\ pending_call' \in {"reg1", "done1"}
    /\ UNCHANGED <<
        run_status, run_phase, step_num, has_turns_ctx, has_ckpt_store,
        cancel_requested, deadline_expired, speculative_hook_safe,
        speculative_on, pending_ckpt, executed_effects, committed_receipts,
        speculative_receipts, perm_checked, done_rejected, stop_hook_armed,
        stop_honored, end_hooks_left, end_hooks_ran, end_hook1_failed,
        compact_mutated, compact_reset_marked, ckpt_terminal_no_turnstate,
        ckpt_pending_unresolved, resume_outcome
       >>

\* LLM produces a direct valid tool call
LLMProducesCall ==
    /\ run_status = "running"
    /\ run_phase = "llm"
    /\ pending_call = "none"
    /\ pending_call' \in {"reg1", "done1"}
    /\ parse_failures' = 0
    /\ parse_recovered' = FALSE
    /\ UNCHANGED <<
        run_status, run_phase, step_num, has_turns_ctx, has_ckpt_store,
        cancel_requested, deadline_expired, speculative_hook_safe,
        speculative_on, pending_ckpt, executed_effects, committed_receipts,
        speculative_receipts, perm_checked, done_rejected, stop_hook_armed,
        stop_honored, end_hooks_left, end_hooks_ran, end_hook1_failed,
        compact_mutated, compact_reset_marked, ckpt_terminal_no_turnstate,
        ckpt_pending_unresolved, resume_outcome
       >>

\* Transition from LLM output into dispatch or post-LLM cancellation/deadline exit
PostLLMTransition ==
    /\ run_status = "running"
    /\ run_phase = "llm"
    /\ pending_call /= "none"
    /\ IF (deadline_expired \/ (has_turns_ctx /\ cancel_requested))
       THEN IF Mode = "buggy" /\ has_turns_ctx
            THEN \* Bug: line 1705 gated deadline on `turns is None` and failed to drain stream executor
                 /\ run_phase' = "dispatching"
                 /\ UNCHANGED <<run_status, parse_failures, pending_call, end_hooks_left, speculative_receipts>>
            ELSE
                 /\ run_status' = IF cancel_requested THEN "cancelled" ELSE "stopped"
                 /\ run_phase' = "finalizing"
                 /\ pending_call' = "none"
                 /\ speculative_receipts' =
                      IF Mode = "fixed"
                      THEN speculative_receipts \cup (executed_effects \cap {"reg1"})
                      ELSE speculative_receipts
                 /\ UNCHANGED <<parse_failures, end_hooks_left>>
       ELSE
            /\ run_phase' = "dispatching"
            /\ IF Mode = "fixed" /\ parse_recovered
               THEN parse_failures' = 0
               ELSE UNCHANGED parse_failures
            /\ UNCHANGED <<run_status, pending_call, end_hooks_left, speculative_receipts>>
    /\ UNCHANGED <<
        step_num, parse_recovered, has_turns_ctx, has_ckpt_store,
        cancel_requested, deadline_expired, speculative_hook_safe,
        speculative_on, pending_ckpt, executed_effects, committed_receipts,
        perm_checked, done_rejected, stop_hook_armed, stop_honored,
        end_hooks_ran, end_hook1_failed, compact_mutated,
        compact_reset_marked, ckpt_terminal_no_turnstate,
        ckpt_pending_unresolved, resume_outcome
       >>

\* Dispatch regular tool: checkpoint pending -> permission -> execute -> post_dispatch -> commit receipt
DispatchRegular ==
    /\ run_status = "running"
    /\ run_phase = "dispatching"
    /\ pending_call = "reg1"
    /\ \/ \* Normal post_dispatch succeeds
          /\ pending_ckpt' = pending_ckpt \cup {"reg1"}
          /\ perm_checked' = perm_checked \cup {"reg1"}
          /\ executed_effects' = executed_effects \cup {"reg1"}
          /\ committed_receipts' = committed_receipts \cup {"reg1"}
          /\ step_num' = step_num + 1
          /\ pending_call' = "none"
          /\ run_phase' = IF step_num + 1 >= MaxSteps \/ stop_hook_armed THEN "finalizing" ELSE "prompting"
          /\ run_status' = IF step_num + 1 >= MaxSteps \/ stop_hook_armed THEN "stopped" ELSE "running"
       \/ \* post_dispatch hook raises after tool executed
          /\ pending_ckpt' = pending_ckpt \cup {"reg1"}
          /\ perm_checked' = perm_checked \cup {"reg1"}
          /\ executed_effects' = executed_effects \cup {"reg1"}
          /\ pending_call' = "none"
          /\ run_phase' = "finalizing"
          /\ run_status' = "failed"
          /\ IF Mode = "buggy"
             THEN UNCHANGED <<committed_receipts, step_num>> \* Bug: receipt lost!
             ELSE /\ committed_receipts' = committed_receipts \cup {"reg1"}
                  /\ step_num' = step_num + 1
    /\ UNCHANGED <<
        parse_failures, parse_recovered, has_turns_ctx, has_ckpt_store,
        cancel_requested, deadline_expired, speculative_hook_safe,
        speculative_on, speculative_receipts, done_rejected, stop_hook_armed,
        stop_honored, end_hooks_left, end_hooks_ran, end_hook1_failed,
        compact_mutated, compact_reset_marked, ckpt_terminal_no_turnstate,
        ckpt_pending_unresolved, resume_outcome
       >>

\* Dispatch terminal tool done1 (accepted or rejected)
DispatchDone ==
    /\ run_status = "running"
    /\ run_phase = "dispatching"
    /\ pending_call = "done1"
    /\ \/ \* Terminal tool accepted
          /\ pending_ckpt' = pending_ckpt \cup {"done1"}
          /\ perm_checked' = IF Mode = "buggy" THEN perm_checked ELSE perm_checked \cup {"done1"}
          /\ executed_effects' = executed_effects \cup {"done1"}
          /\ committed_receipts' = committed_receipts \cup {"done1"}
          /\ step_num' = step_num + 1
          /\ pending_call' = "none"
          /\ done_rejected' = FALSE
          /\ run_status' = "completed"
          /\ run_phase' = "finalizing"
          /\ UNCHANGED stop_honored
       \/ \* Terminal tool runs, rejected in result/post_dispatch
          /\ pending_ckpt' = pending_ckpt \cup {"done1"}
          /\ perm_checked' = IF Mode = "buggy" THEN perm_checked ELSE perm_checked \cup {"done1"}
          /\ executed_effects' = executed_effects \cup {"done1"}
          /\ committed_receipts' = committed_receipts \cup {"done1"}
          /\ step_num' = step_num + 1
          /\ pending_call' = "none"
          /\ done_rejected' = TRUE
          /\ IF Mode = "buggy"
             THEN \* Bug: `continue` bypasses should_stop and leaves stop_honored FALSE even if armed
                  /\ stop_honored' = FALSE
                  /\ run_phase' = IF step_num + 1 >= MaxSteps THEN "finalizing" ELSE "prompting"
                  /\ run_status' = IF step_num + 1 >= MaxSteps THEN "stopped" ELSE "running"
             ELSE
                  /\ stop_honored' = stop_hook_armed
                  /\ run_phase' = IF step_num + 1 >= MaxSteps \/ stop_hook_armed THEN "finalizing" ELSE "prompting"
                  /\ run_status' = IF step_num + 1 >= MaxSteps \/ stop_hook_armed THEN "stopped" ELSE "running"
    /\ UNCHANGED <<
        parse_failures, parse_recovered, has_turns_ctx, has_ckpt_store,
        cancel_requested, deadline_expired, speculative_hook_safe,
        speculative_on, speculative_receipts, stop_hook_armed,
        end_hooks_left, end_hooks_ran, end_hook1_failed, compact_mutated,
        compact_reset_marked, ckpt_terminal_no_turnstate,
        ckpt_pending_unresolved, resume_outcome
       >>

\* Async compaction runs and gets cancelled mid-flight after mutating conversation
AsyncCompactCancel ==
    /\ run_status = "running"
    /\ run_phase = "prompting"
    /\ ~compact_mutated
    /\ compact_mutated' = TRUE
    /\ cancel_requested' = TRUE
    /\ compact_reset_marked' = (Mode = "fixed")
    /\ run_status' = "cancelled"
    /\ run_phase' = "finalizing"
    /\ UNCHANGED <<
        step_num, parse_failures, parse_recovered, has_turns_ctx,
        has_ckpt_store, deadline_expired, speculative_hook_safe,
        speculative_on, pending_ckpt, executed_effects, committed_receipts,
        speculative_receipts, perm_checked, pending_call, done_rejected,
        stop_hook_armed, stop_honored, end_hooks_left, end_hooks_ran,
        end_hook1_failed, ckpt_terminal_no_turnstate,
        ckpt_pending_unresolved, resume_outcome
       >>

\* Finalizer runs 2 on_loop_end hooks; hook 1 may fail
RunEndHooks ==
    /\ run_phase = "finalizing"
    /\ end_hooks_left > 0
    /\ IF end_hooks_left = 2
       THEN \/ \* Hook 1 succeeds
               /\ end_hooks_ran' = end_hooks_ran + 1
               /\ end_hooks_left' = 1
               /\ UNCHANGED end_hook1_failed
            \/ \* Hook 1 fails
               /\ end_hooks_ran' = end_hooks_ran + 1
               /\ end_hook1_failed' = TRUE
               /\ end_hooks_left' = IF Mode = "buggy" THEN 0 ELSE 1 \* Bug: remaining hooks stranded
       ELSE
            /\ end_hooks_ran' = end_hooks_ran + 1
            /\ end_hooks_left' = 0
            /\ UNCHANGED end_hook1_failed
    /\ UNCHANGED <<
        run_status, run_phase, step_num, parse_failures, parse_recovered,
        has_turns_ctx, has_ckpt_store, cancel_requested, deadline_expired,
        speculative_hook_safe, speculative_on, pending_ckpt,
        executed_effects, committed_receipts, speculative_receipts,
        perm_checked, pending_call, done_rejected, stop_hook_armed,
        stop_honored, compact_mutated, compact_reset_marked,
        ckpt_terminal_no_turnstate, ckpt_pending_unresolved, resume_outcome
       >>

FinishFinalize ==
    /\ run_phase = "finalizing"
    /\ end_hooks_left = 0
    /\ run_phase' = "terminal"
    /\ ckpt_terminal_no_turnstate' \in {TRUE, FALSE}
    /\ ckpt_pending_unresolved' \in {TRUE, FALSE}
    /\ UNCHANGED <<
        run_status, step_num, parse_failures, parse_recovered,
        has_turns_ctx, has_ckpt_store, cancel_requested, deadline_expired,
        speculative_hook_safe, speculative_on, pending_ckpt,
        executed_effects, committed_receipts, speculative_receipts,
        perm_checked, pending_call, done_rejected, stop_hook_armed,
        stop_honored, end_hooks_left, end_hooks_ran, end_hook1_failed,
        compact_mutated, compact_reset_marked, resume_outcome
       >>

\* Resume from saved terminal checkpoint
ResumeFromCheckpoint ==
    /\ run_phase = "terminal"
    /\ resume_outcome = "none"
    /\ resume_outcome' =
        IF ckpt_pending_unresolved
        THEN IF Mode = "buggy" /\ ckpt_terminal_no_turnstate
             THEN "restarted_bug" \* Bug: load_latest_for_resume returned None, hiding pending_calls!
             ELSE "uncertain_error"
        ELSE IF ckpt_terminal_no_turnstate
             THEN IF Mode = "buggy"
                  THEN "restarted_bug" \* Bug: finalize_checkpoint_restore ignored terminal w/o TURN_STATE_KEY
                  ELSE "short_circuit"
             ELSE "short_circuit"
    /\ UNCHANGED <<
        run_status, run_phase, step_num, parse_failures, parse_recovered,
        has_turns_ctx, has_ckpt_store, cancel_requested, deadline_expired,
        speculative_hook_safe, speculative_on, pending_ckpt,
        executed_effects, committed_receipts, speculative_receipts,
        perm_checked, pending_call, done_rejected, stop_hook_armed,
        stop_honored, end_hooks_left, end_hooks_ran, end_hook1_failed,
        compact_mutated, compact_reset_marked, ckpt_terminal_no_turnstate,
        ckpt_pending_unresolved
       >>

TerminatingStutter ==
    /\ run_phase = "terminal"
    /\ resume_outcome /= "none"
    /\ UNCHANGED vars

Next ==
    \/ TriggerCancelOrDeadline
    \/ StartLoop
    \/ BeginLLM
    \/ SpeculativeExecute
    \/ ParseFailAndRecover
    \/ LLMProducesCall
    \/ PostLLMTransition
    \/ DispatchRegular
    \/ DispatchDone
    \/ AsyncCompactCancel
    \/ RunEndHooks
    \/ FinishFinalize
    \/ ResumeFromCheckpoint
    \/ TerminatingStutter

Spec == Init /\ [][Next]_vars

(* ── Safety Invariants ───────────────────────────────────────── *)

\* 1. Every executed effect under checkpointing must be backed by a durable pending checkpoint
Inv_NoUncheckpointedEffect ==
    has_ckpt_store => (executed_effects \subseteq pending_ckpt)

\* 2. Every executed regular/done/speculative tool must have a committed or drained receipt before finalizing
Inv_NoLostReceiptAfterExecution ==
    (run_phase \in {"finalizing", "terminal"}) => (executed_effects \subseteq (committed_receipts \cup speculative_receipts))

\* 3. Every executed tool (including terminal done tool) passed pre_dispatch/permission checks
Inv_AllExecutedToolsPermissionChecked ==
    executed_effects \subseteq perm_checked

\* 4. Speculative execution never runs when a hook overrides passive check
Inv_SpeculativeOnlyWhenSafe ==
    speculative_on => speculative_hook_safe

\* 5. Successful parse recovery resets consecutive parse failure counter before dispatch
Inv_ParseRecoveryResetsStreak ==
    (run_phase = "dispatching") => (parse_failures = 0)

\* 6. Deadline-expired runs (and cancelled turns-managed runs) never enter tool dispatch
Inv_NoDispatchAfterCancelOrDeadline ==
    (deadline_expired \/ (has_turns_ctx /\ cancel_requested)) => (run_phase /= "dispatching")

\* 7. Rejected done() still evaluates should_stop
Inv_RejectedDoneHonorsStop ==
    (done_rejected /\ stop_hook_armed /\ run_phase = "prompting") => stop_honored

\* 8. All on_loop_end hooks run even if an earlier one fails
Inv_AllEndHooksRun ==
    (run_phase = "terminal") => (end_hooks_ran = 2)

\* 9. Async compaction cancellation after mutating conversation preserves provider reset marker
Inv_CompactCancelPreservesResetMarker ==
    compact_mutated => compact_reset_marked

\* 10. Resuming a terminal checkpoint never silently restarts or hides unresolved pending_calls
Inv_TerminalResumeSafe ==
    /\ resume_outcome /= "restarted_bug"
    /\ (ckpt_pending_unresolved /\ resume_outcome /= "none") => (resume_outcome = "uncertain_error")

AllInvariants ==
    /\ Inv_NoUncheckpointedEffect
    /\ Inv_NoLostReceiptAfterExecution
    /\ Inv_AllExecutedToolsPermissionChecked
    /\ Inv_SpeculativeOnlyWhenSafe
    /\ Inv_ParseRecoveryResetsStreak
    /\ Inv_NoDispatchAfterCancelOrDeadline
    /\ Inv_RejectedDoneHonorsStop
    /\ Inv_AllEndHooksRun
    /\ Inv_CompactCancelPreservesResetMarker
    /\ Inv_TerminalResumeSafe
=============================================================================
