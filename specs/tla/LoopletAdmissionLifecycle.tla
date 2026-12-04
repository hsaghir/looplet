--------------------- MODULE LoopletAdmissionLifecycle ---------------------
(*
 * Formal TLA+ verification model for AgentPreset, AgentRuntime, and RunStore
 * single-use admission, fork/close synchronization, runtime start rollback,
 * and monotonic RunRecord lifecycle state machines.
 *)
EXTENDS Naturals

CONSTANTS
    Mode

ASSUME Mode \in {"buggy", "fixed"}

VARIABLES
    \* AgentPreset state
    preset_claimed,     \* BOOLEAN
    preset_started,     \* BOOLEAN: execution has started (even if 0 steps yielded)
    preset_active_runs, \* 0..2: active running execution count
    preset_closed,      \* BOOLEAN
    preset_runs_completed, \* 0..3: total runs that executed (even 0-step)
    fork_corrupted,     \* BOOLEAN: fork copied partially closed resources

    \* AgentRuntime state
    rt_started,         \* BOOLEAN
    rt_closed,          \* BOOLEAN
    rt_active_tokens,   \* 0..1
    rt_submit_failed,   \* BOOLEAN: executor.submit() failed during start()
    rt_unowned_bypass,  \* BOOLEAN: run(_claimed=True) bypassed ownership

    \* RunStore state
    store_status,       \* "none", "created", "running", "completed", "stopped", "failed", "cancelled"
    store_complete_count, \* 0..2: number of accepted terminal completions
    store_post_terminal_ckpt \* BOOLEAN: checkpoint mutated terminal record

vars == <<
    preset_claimed, preset_started, preset_active_runs, preset_closed,
    preset_runs_completed, fork_corrupted,
    rt_started, rt_closed, rt_active_tokens, rt_submit_failed, rt_unowned_bypass,
    store_status, store_complete_count, store_post_terminal_ckpt
>>

TerminalStatuses == {"completed", "stopped", "failed", "cancelled"}

Init ==
    /\ preset_claimed = FALSE
    /\ preset_started = FALSE
    /\ preset_active_runs = 0
    /\ preset_closed = FALSE
    /\ preset_runs_completed = 0
    /\ fork_corrupted = FALSE
    /\ rt_started = FALSE
    /\ rt_closed = FALSE
    /\ rt_active_tokens = 0
    /\ rt_submit_failed = FALSE
    /\ rt_unowned_bypass = FALSE
    /\ store_status = "none"
    /\ store_complete_count = 0
    /\ store_post_terminal_ckpt = FALSE

\* Preset run enters execution (claims preset)
PresetEnterRun ==
    /\ ~preset_closed
    /\ ~preset_claimed
    /\ preset_claimed' = TRUE
    /\ preset_active_runs' = preset_active_runs + 1
    /\ preset_started' = IF Mode = "buggy" THEN FALSE ELSE TRUE
    /\ UNCHANGED <<
        preset_closed, preset_runs_completed, fork_corrupted,
        rt_started, rt_closed, rt_active_tokens, rt_submit_failed, rt_unowned_bypass,
        store_status, store_complete_count, store_post_terminal_ckpt
       >>

\* Preset yields first step (sets _started=True in buggy mode)
PresetYieldStep ==
    /\ preset_active_runs > 0
    /\ ~preset_started
    /\ preset_started' = TRUE
    /\ UNCHANGED <<
        preset_claimed, preset_active_runs, preset_closed,
        preset_runs_completed, fork_corrupted,
        rt_started, rt_closed, rt_active_tokens, rt_submit_failed, rt_unowned_bypass,
        store_status, store_complete_count, store_post_terminal_ckpt
       >>

\* Preset finishes (either after yielding >=1 step OR 0 steps / early exception)
PresetFinishRun ==
    /\ preset_active_runs > 0
    /\ preset_active_runs' = preset_active_runs - 1
    /\ preset_runs_completed' = preset_runs_completed + 1
    /\ preset_claimed' =
        IF Mode = "buggy"
        THEN preset_started \* Bug: 0-step or early-error run clears _run_claimed!
        ELSE TRUE
    /\ UNCHANGED <<
        preset_started, preset_closed, fork_corrupted,
        rt_started, rt_closed, rt_active_tokens, rt_submit_failed, rt_unowned_bypass,
        store_status, store_complete_count, store_post_terminal_ckpt
       >>

\* Concurrent Preset.close() or Preset.fork()
PresetClose ==
    /\ ~preset_closed
    /\ IF Mode = "buggy"
       THEN preset_closed' = TRUE
       ELSE /\ preset_active_runs = 0
            /\ preset_closed' = TRUE
    /\ UNCHANGED <<
        preset_claimed, preset_started, preset_active_runs,
        preset_runs_completed, fork_corrupted,
        rt_started, rt_closed, rt_active_tokens, rt_submit_failed, rt_unowned_bypass,
        store_status, store_complete_count, store_post_terminal_ckpt
       >>

PresetFork ==
    /\ ~preset_closed
    /\ IF Mode = "buggy"
       THEN \* Bug: fork() races with close() without lock
            /\ fork_corrupted' = (preset_active_runs > 0)
       ELSE /\ preset_active_runs = 0
            /\ fork_corrupted' = FALSE
    /\ UNCHANGED <<
        preset_claimed, preset_started, preset_active_runs, preset_closed,
        preset_runs_completed,
        rt_started, rt_closed, rt_active_tokens, rt_submit_failed, rt_unowned_bypass,
        store_status, store_complete_count, store_post_terminal_ckpt
       >>

\* AgentRuntime.start(): executor.submit() can succeed or fail
RuntimeStart ==
    /\ ~rt_closed
    /\ ~rt_started
    /\ rt_active_tokens = 0
    /\ ( \/ \* submit succeeds (clears transient failure marker so retry succeeds cleanly)
            /\ rt_started' = TRUE
            /\ rt_active_tokens' = 1
            /\ rt_submit_failed' = FALSE
         \/ \* submit raises before worker starts
            /\ rt_submit_failed' = TRUE
            /\ rt_active_tokens' = 0
            /\ rt_started' = (Mode = "buggy") \* Bug: leaves _started=True after failed submit!
       )
    /\ UNCHANGED <<
        preset_claimed, preset_started, preset_active_runs, preset_closed,
        preset_runs_completed, fork_corrupted,
        rt_closed, rt_unowned_bypass,
        store_status, store_complete_count, store_post_terminal_ckpt
       >>

\* Caller calls runtime.run(_claimed=True) without owning claim
RuntimeUnownedBypass ==
    /\ ~rt_closed
    /\ ~rt_started
    /\ Mode = "buggy" \* Bug: public _claimed=True skips _claim()
    /\ rt_unowned_bypass' = TRUE
    /\ UNCHANGED <<
        preset_claimed, preset_started, preset_active_runs, preset_closed,
        preset_runs_completed, fork_corrupted,
        rt_started, rt_closed, rt_active_tokens, rt_submit_failed,
        store_status, store_complete_count, store_post_terminal_ckpt
       >>

\* RunStore transitions
StoreCreate ==
    /\ store_status = "none"
    /\ store_status' = "created"
    /\ UNCHANGED <<
        preset_claimed, preset_started, preset_active_runs, preset_closed,
        preset_runs_completed, fork_corrupted,
        rt_started, rt_closed, rt_active_tokens, rt_submit_failed, rt_unowned_bypass,
        store_complete_count, store_post_terminal_ckpt
       >>

StoreAppendEvent ==
    /\ store_status = "created"
    /\ store_status' = "running"
    /\ UNCHANGED <<
        preset_claimed, preset_started, preset_active_runs, preset_closed,
        preset_runs_completed, fork_corrupted,
        rt_started, rt_closed, rt_active_tokens, rt_submit_failed, rt_unowned_bypass,
        store_complete_count, store_post_terminal_ckpt
       >>

StoreComplete ==
    /\ store_status /= "none"
    /\ store_complete_count < 2
    /\ \/ \* Valid terminal status
          \E s \in TerminalStatuses :
            IF Mode = "buggy"
            THEN \* Bug: allows overwriting already-terminal record!
                 /\ store_status' = s
                 /\ store_complete_count' = store_complete_count + 1
            ELSE \* Fixed: terminal record rejects second complete()
                 /\ store_status \notin TerminalStatuses
                 /\ store_status' = s
                 /\ store_complete_count' = store_complete_count + 1
       \/ \* Non-terminal status passed to complete()
          /\ Mode = "buggy" \* Bug: complete() accepts non-terminal RunStatus.RUNNING!
          /\ store_status' = "running"
          /\ store_complete_count' = store_complete_count + 1
    /\ UNCHANGED <<
        preset_claimed, preset_started, preset_active_runs, preset_closed,
        preset_runs_completed, fork_corrupted,
        rt_started, rt_closed, rt_active_tokens, rt_submit_failed, rt_unowned_bypass,
        store_post_terminal_ckpt
       >>

StoreSaveCheckpointAfterTerminal ==
    /\ store_status \in TerminalStatuses
    /\ Mode = "buggy" \* Bug: save_checkpoint mutates terminal RunRecord!
    /\ store_post_terminal_ckpt' = TRUE
    /\ UNCHANGED <<
        preset_claimed, preset_started, preset_active_runs, preset_closed,
        preset_runs_completed, fork_corrupted,
        rt_started, rt_closed, rt_active_tokens, rt_submit_failed, rt_unowned_bypass,
        store_status, store_complete_count
       >>

Stutter ==
    UNCHANGED vars

Next ==
    \/ PresetEnterRun
    \/ PresetYieldStep
    \/ PresetFinishRun
    \/ PresetClose
    \/ PresetFork
    \/ RuntimeStart
    \/ RuntimeUnownedBypass
    \/ StoreCreate
    \/ StoreAppendEvent
    \/ StoreComplete
    \/ StoreSaveCheckpointAfterTerminal
    \/ Stutter

Spec == Init /\ [][Next]_vars

(* ── Safety Invariants ───────────────────────────────────────── *)

\* 1. Single-use preset never executes more than 1 run
Inv_PresetSingleUse ==
    (preset_runs_completed <= 1) /\ (preset_active_runs <= 1)

\* 2. Preset close/fork never races with an active run
Inv_PresetNoRaceOnCloseOrFork ==
    /\ ~(preset_closed /\ preset_active_runs > 0)
    /\ ~fork_corrupted

\* 3. Failed Runtime.start() never permanently bricks an unstarted runtime
Inv_RuntimeFailedStartNotBricked ==
    rt_submit_failed => ~rt_started

\* 4. Runtime run() cannot bypass ownership claim
Inv_RuntimeNoUnownedBypass ==
    ~rt_unowned_bypass

\* 5. RunStore terminal state is monotonic and single-completion
Inv_RunStoreTerminalMonotonic ==
    /\ store_complete_count <= 1
    /\ (store_complete_count = 1) => (store_status \in TerminalStatuses)
    /\ ~store_post_terminal_ckpt

AllInvariants ==
    /\ Inv_PresetSingleUse
    /\ Inv_PresetNoRaceOnCloseOrFork
    /\ Inv_RuntimeFailedStartNotBricked
    /\ Inv_RuntimeNoUnownedBypass
    /\ Inv_RunStoreTerminalMonotonic
=============================================================================
