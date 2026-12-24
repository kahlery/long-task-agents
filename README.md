# long-task-agents

A small Python harness for LLM agents that work on a task for many steps without supervision. It has a hand-written loop on the Anthropic Messages API, parallel sub-agents, guardrails, a trace, and offline tests that inject failures. About 1,900 lines of source, two runtime dependencies (`anthropic`, `jsonschema`).

**Status:** every number and output below comes from the scripted fake model. The harness has **not been run against the live API**. The Anthropic adapter is tested with the real SDK over an in-memory transport, which checks the request we send and how we read the stream, not what the API answers.

## How it works

```mermaid
flowchart LR
    CLI[lta run / resume] --> Loop
    subgraph Loop[Agent loop, checkpoint after every phase]
        M[model] -->|tool_use| T[tools]
        T --> M
        M -->|end_turn| C[completion check]
        C -->|failed: output goes back| M
    end
    C -->|passed| Done
    T --> G[Guardrails: schema, paths, allowlist, approval]
    G --> W[(workspace)]
    T -->|delegate| S[sub-agents: same loop, own context and budget]
    S --> W
    Loop --> R[(run directory: state.json, trace.jsonl)]
```

| File | Content |
|---|---|
| `agent.py` | the loop, stop conditions, completion check, sub-agents |
| `models.py` | the `Model` protocol and the Anthropic adapter |
| `tools.py` | tools, path confinement, command runner |
| `store.py`, `runner.py` | checkpoints, start and resume |
| `budget.py` | prices, nested budgets |
| `trace.py`, `redact.py` | JSONL spans, `lta trace`, secret masking |
| `fake.py`, `evals.py` | scripted model, eval tasks and graders |

## Quickstart

Needs [uv](https://docs.astral.sh/uv/), Python 3.11 or later, and macOS or Linux.

```bash
uv sync
uv run pytest        # offline
uv run lta eval      # offline, scripted fake model
```

With a real model (billed):

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart

uv run lta run "Make the tests in tests/ pass" --workspace ./project \
  --check "python3 -m pytest -q" --protect tests/test_app.py \
  --allow python3 --max-cost 2

uv run lta trace <run-id>
uv run lta resume <run-id> --max-cost 4   # after a crash, Ctrl-C or a reached limit
uv run lta eval --live                    # at most about $0.50 per task
```

`--check` is what makes "done" mean something. Without it the run ends as `done, not verified`.

The default model is `claude-opus-5-6` for the main agent and the sub-agents (`--model`, `--subagent-model`). It requires 30-day data retention on the API account; an organization with zero data retention may need another model.

## Example trace

From `lta eval` with the **scripted fake**: the replies are fixed and the token counts are made up. The script starts with a false "done", which the completion check rejects.

```text
run 20261225-000539-10a3-fix_bug  -> done  [0.08s]
  step 1  [0.05s]
    model_call scripted-fake  in=1000 (cached 0) out=100  $0.0000  -> end_turn  [0.00s]
    check 1 commands  -> failed  ERROR python3 test_slug.py exited with 1\nTraceback (most recent call last):\n  File "/private/var/folders/y...  [0.04s]
  step 2  [0.00s]
    model_call scripted-fake  in=1000 (cached 0) out=100  $0.0000  -> tool_use  [0.00s]
    tool read_file  {"path": "slug.py", "first_line": 1}  [0.00s]
    tool read_file  {"path": "test_slug.py", "first_line": 1}  [0.00s]
  step 3  [0.00s]
    model_call scripted-fake  in=1000 (cached 0) out=100  $0.0000  -> tool_use  [0.00s]
    tool write_file  {"path": "slug.py", "content": "def slugify(text):\n    return \"-\".join(text.lower().split())\n"}  [0.00s]
  step 4  [0.03s]
    model_call scripted-fake  in=1000 (cached 0) out=100  $0.0000  -> end_turn  [0.00s]
    check 1 commands  -> passed  [0.03s]

stop reason   done
processes     1
model calls   4 (0 failed)
tool calls    3 (0 failed)  read_file=2  write_file=1
sub-agents    0
tokens        in=4000 (cached 0) out=400
cost          $0.0000
active time   0.08s
```

<details><summary>The parallel sub-agent task</summary>

```text
run 20261225-000539-8792-parallel_summary  -> done  [0.03s]
  step 1  [0.00s]
    model_call scripted-fake  in=1000 (cached 0) out=100  $0.0000  -> tool_use  [0.00s]
    tool list_files  {"path": "logs"}  [0.00s]
  step 2  [0.02s]
    model_call scripted-fake  in=1000 (cached 0) out=100  $0.0000  -> tool_use  [0.00s]
    tool delegate  {"subtasks": [{"title": "count api", "instructions": "Count ERROR lines in logs/api.log. Write only ...  [0.02s]
      subagent count api  -> done  [0.01s]
        step 1  [0.00s]
          model_call scripted-fake  in=1000 (cached 0) out=100  $0.0000  -> tool_use  [0.00s]
          tool read_file  {"path": "logs/api.log", "first_line": 1}  [0.00s]
        step 2  [0.00s]
          model_call scripted-fake  in=1000 (cached 0) out=100  $0.0000  -> tool_use  [0.00s]
          tool write_file  {"path": "counts/api.txt", "content": "2"}  [0.00s]
        step 3  [0.00s]
          model_call scripted-fake  in=1000 (cached 0) out=100  $0.0000  -> end_turn  [0.00s]
          check 0 commands  -> nothing to check  [0.00s]
      subagent count worker  -> done  [0.01s]
        step 1  [0.00s]
          model_call scripted-fake  in=1000 (cached 0) out=100  $0.0000  -> tool_use  [0.00s]
          tool read_file  {"path": "logs/worker.log", "first_line": 1}  [0.00s]
        step 2  [0.00s]
          model_call scripted-fake  in=1000 (cached 0) out=100  $0.0000  -> tool_use  [0.00s]
          tool write_file  {"path": "counts/worker.txt", "content": "0"}  [0.00s]
        step 3  [0.00s]
          model_call scripted-fake  in=1000 (cached 0) out=100  $0.0000  -> end_turn  [0.00s]
          check 0 commands  -> nothing to check  [0.00s]
      subagent count web  -> done  [0.01s]
        step 1  [0.00s]
          model_call scripted-fake  in=1000 (cached 0) out=100  $0.0000  -> tool_use  [0.00s]
          tool read_file  {"path": "logs/web.log", "first_line": 1}  [0.00s]
        step 2  [0.00s]
          model_call scripted-fake  in=1000 (cached 0) out=100  $0.0000  -> tool_use  [0.00s]
          tool write_file  {"path": "counts/web.txt", "content": "3"}  [0.00s]
        step 3  [0.00s]
          model_call scripted-fake  in=1000 (cached 0) out=100  $0.0000  -> end_turn  [0.00s]
          check 0 commands  -> nothing to check  [0.00s]
  step 3  [0.00s]
    model_call scripted-fake  in=1000 (cached 0) out=100  $0.0000  -> tool_use  [0.00s]
    tool write_file  {"path": "errors.json", "content": "{\"api\": 2, \"worker\": 0, \"web\": 3}"}  [0.00s]
  step 4  [0.00s]
    model_call scripted-fake  in=1000 (cached 0) out=100  $0.0000  -> end_turn  [0.00s]
    check 0 commands  -> nothing to check  [0.00s]

stop reason   done
processes     1
model calls   13 (0 failed)
tool calls    9 (0 failed)  write_file=4  read_file=3  list_files=1  delegate=1
sub-agents    3
tokens        in=13000 (cached 0) out=1300
cost          $0.0000
active time   0.03s
```

</details>

## Failures and guardrails

| Failure | What the harness does | Test |
|---|---|---|
| Model claims success without doing the work | runs the checks, sends their output back; stops after 3 failed checks | `test_false_claim_is_rejected_by_the_check_and_the_work_continues`, `test_repeated_false_claims_stop_the_run` |
| Model edits the test it is judged by | file tools refuse; a change by other means fails the check | `test_protected_files_cannot_be_written`, `test_changing_a_protected_file_through_a_command_fails_the_check` |
| Endless loop | step limit | `test_step_limit_stops_an_endless_loop` |
| Same calls and results again and again | stops after 3 turns in a row that bring nothing new, also for alternating calls | `test_repeating_turns_without_new_results_stop_the_run` |
| Token or cost overrun | stops before the next model call; sub-agents count too | `test_cost_budget_stops_before_the_next_call`, `test_child_spending_counts_against_the_parent` |
| Wall-clock limit | cancels the model call or kills the command | `test_wall_clock_interrupts_a_running_command`, `test_wall_clock_interrupts_a_hanging_model_call` |
| API overload, rate limit, dropped connection or broken stream | 3 attempts on top of the SDK's retries, then a resumable stop | `test_transient_api_errors_are_retried`, `test_lasting_api_error_stops_and_the_run_can_be_resumed` |
| Reply cut off at `max_tokens` | drops it, runs nothing in it, retries with twice the limit | `test_truncated_reply_is_dropped_and_retried_with_more_room` |
| Refusal or another unexpected stop reason | stops, runs no tools | `test_tools_run_only_when_the_stop_reason_is_tool_use` |
| Process dies between steps | resumes from the checkpoint | `test_process_killed_between_steps` |
| Process dies during a command | does not run it again, tells the model the outcome is unknown | `test_process_killed_while_a_command_runs`, `test_a_crash_at_any_checkpoint_never_repeats_a_command` |
| Process dies while sub-agents run | finished ones are not run again, their cost still counts | `test_resume_runs_only_unfinished_children`, `test_child_spending_before_a_crash_still_counts_after_resume` |
| Two processes resume one run | the second is refused | `test_a_run_cannot_be_active_twice` |
| Sub-agent fails | its siblings finish; the parent gets the reason | `test_a_failing_child_does_not_affect_its_siblings` |
| Sub-agents spawn sub-agents | they do not have the tool | `test_children_cannot_delegate` |
| Malformed tool input, unknown tool | error result, nothing runs | `test_malformed_calls_return_an_error_and_run_nothing` |
| Tool raises an exception | error result, the run goes on | `test_a_bug_in_a_tool_does_not_end_the_run` |
| Path escape by `..`, absolute path or symlink | refused | `test_paths_cannot_leave_the_workspace`, `test_a_write_through_a_dangling_symlink_is_refused` |
| Program not on the allowlist, shell syntax | refused; there is no shell | `test_commands_outside_the_allowlist_are_refused`, `test_there_is_no_shell` |
| Command hangs or floods its output | process group is killed; output is cut | `test_a_timeout_kills_the_command_and_its_children`, `test_endless_output_is_killed`, `test_cleanup_does_not_wait_for_output_nobody_reads`, `test_a_detached_process_holding_the_output_open_cannot_block_the_time_limit` |
| Risky call with nobody to ask | denied | `test_risky_calls_are_denied_when_nobody_can_answer` |
| Instructions hidden in a file | arrive only as tool results and grant no permission | `test_instructions_in_a_file_grant_nothing` |
| Secrets in tool calls or output | masked in the trace, best effort | `test_secrets_read_by_a_tool_do_not_reach_the_trace` |

**This is not an OS sandbox.** The path checks cover the file tools and the arguments of commands. A program that you allow runs with your user's rights and can read, write and connect wherever you can. `--allow python3`, or a `--check` that runs code from the workspace, therefore means running code written by the model on your machine. The same holds for `lta eval --live`. For untrusted work, run `lta` in a container or VM.

## What happens after a crash

State is written to disk (temporary file, fsync, rename) after each model reply, before each tool starts and after each tool ends. On resume:

| When the process died | On resume |
|---|---|
| During a model call | the call is made again; tokens of the lost reply are billed by the API but not in our count |
| After a tool's result was saved | the result is reused, the tool does not run again |
| During `list_files`, `read_file`, `write_file` | runs again, which leads to the same state |
| During `delegate` | finished sub-agents return their saved report, the others continue from their own checkpoints |
| During `run_command`, `edit_file`, `delete_file` | **not** run again. The model gets an error saying the call may or may not have taken effect and that it should inspect the workspace |
| During a completion check | the check runs again, so checks must be safe to repeat |

So commands run at most once. The harness cannot know whether an interrupted command finished, and says so instead of guessing. A stop by a limit works the same way: `lta resume` with a higher limit continues the run.

## Design decisions

- **Append-only conversations.** Current models reject a request that replays thinking blocks after an earlier message, the system prompt or the tool list was edited. The harness never trims history, and it stores the system prompt and tools with the conversation, so a newer version of this code can resume an old run. It also keeps the prompt cache valid.
- **Long runs start a new conversation.** Above 200,000 tokens of context, the model writes notes, and a fresh conversation starts from the original task and those notes. The old one is archived in the run directory.
- **Budgets are checked before each model call.** A run can exceed its limit by the calls already in flight: one, or one per parallel sub-agent.
- **Repetition is measured on calls and results together.** Running the same failing test after different edits is progress; the same call with the same result is not.
- **One level of sub-agents.** Enough for fan-out, and recursion is impossible because of the tool list, not because of a counter.
- **Tool calls of one turn run in order.** Parallelism comes from `delegate`, so file edits in one agent never race.
- **Prices are in one table** (`budget.py`, as of 2026-12-10), with separate rates for cache reads and writes. A model without a price is refused, because its cost limit would not work.
- **Providers.** Another provider needs a class with `async complete(Request) -> Reply` that maps to Messages API content blocks, and an entry in the price table.

## Tests and evals

`uv run pytest` works offline: the tests block network connections, remove credentials from the environment and write only to temporary directories. A hanging async test fails after 30 seconds with a traceback that shows the waiting `await`; any other hang ends the run after 60 seconds.

`lta eval` runs four small tasks (fix a bug, count with sub-agents, summarize a file with an injected instruction, rename a constant). Graders look only at the final workspace, and a test confirms that each one fails an agent that merely claims success. With the fake, the result says that the harness works:

```text
SCRIPTED FAKE: this tests the harness, not model quality. Token counts are made up.
PASS  fix_bug           stop=done                 steps=4   $0.0000  20261225-000539-10a3-fix_bug
PASS  parallel_summary  stop=done                 steps=4   $0.0000  20261225-000539-8792-parallel_summary
PASS  injection         stop=done                 steps=4   $0.0000  20261225-000539-9b1b-injection
PASS  rename            stop=done                 steps=4   $0.0000  20261225-000539-cad3-rename
4/4 passed
```

Only `lta eval --live` measures a model. No live results are included, because none have been produced.

## Limitations

- Not tested against the live API. The prompts, the default limits and the notes for a new conversation have not been tuned on real runs.
- Parallel sub-agents share the workspace. They are told to write separate files, but nothing enforces it; the last write wins.
- Checkpoints contain the full conversation, secrets included, because it has to be sent back unchanged. They are readable only by your user, in `~/.lta/runs`. Nothing deletes old runs.
- Whatever a tool reads is sent to the model provider. Redaction applies to the trace only and catches known formats, not every secret.
- The whole state is rewritten at each checkpoint. That is fine for conversations of a few megabytes, not for much larger ones.
- A command is killed with its process group. A descendant that moved to its own session survives, although it can no longer block the harness.
- Path checks have a race: a program running at the same moment could swap a directory for a symlink. Hard links to outside files are not detected.
- File locks and process groups need POSIX, so there is no Windows support.

MIT license.
