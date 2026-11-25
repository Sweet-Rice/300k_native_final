# Harness

The harness benchmarks how well an LLM-guided agent can recover an unknown
instruction set. It has three stages (proposal Fig. 1, `workspace/proposal.tex`):

1. **Benchmark generation** (exists): scramble a known RV32I/RV32IMC binary into a
   blind binary and hidden ground truth.
2. **Blind agent execution** (planned): an isolated agent inspects the blind binary
   through narrow tools and submits candidate SLEIGH specifications.
3. **Evaluation** (planned): score the candidate against the ground-truth language.

## Components

| Component | Status | Location | Entry point |
|---|---|---|---|
| Scrambler | Exists | `src/harness/scrambler/` | `scramble`, `scramble-batch`, `unscramble`, `sleigh-disasm` |
| Operator tools | Exists | `src/harness/scrambler/tools.py` | `call_tool("scramble_binary", ...)` |
| Initial-pass decode survey | Exists | `src/accelerated_dragon/initial_pass/` | `initial-pass` |
| SLEIGH equivalence check | Exists (test only) | `tests/harness/scrambler/test_scrambler_ghidra.py` | `pytest` |
| Blind agent tools | Planned | `src/harness/agent/tools.py` | |
| Responses API agent loop | Planned | `src/harness/agent/loop.py` | |
| Evaluator | Planned | `src/harness/evaluator/` | |
| Hydra validation heads | Planned | proposal Fig. 2 | |
| Container sandbox | Planned | Podman/Docker profiles | |

The scrambler, its CLIs and the operator tools are documented in the
[scrambler README](scrambler/README.md). The initial-pass survey is documented in
the [root README](../../README.md#initial-pass-decode-survey).

Planned build order: agent tools (`read_words`, `submit_sleigh`, `disassemble`
first), evaluator CLI, agent loop, container runner, then the Hydra heads.

## Keeping the agent blind

A run is invalid if the agent learns anything about the hidden transform. Rules that
apply to the existing tools:

- Only `DIR/blind/` may enter the agent's environment. `DIR/truth/` (mapping and
  language), the seed, the level, the `--randomize` flag and the corpus register
  profile are ground truth.
- Operator tools and their output (including seed and code ranges) stay on the
  operator side. `scramble`, `scramble-batch`, `unscramble`, `sleigh-disasm` and
  `harness.scrambler.tools` are never registered as agent tools; agent tools will
  live in a separate module, `harness.agent.tools`.
- Prompts, error strings and file paths must not leak the seed or the language ID.
  See the scrambler README for [output naming](scrambler/README.md#output).

Planned isolation for the runner:

- **Tool surface.** No shell, filesystem or network tools. The tool server sees only
  `DIR/blind` and a scratch directory, and rejects paths outside them, `..` and
  symlinks.
- **Container.** The tool server runs in Podman or Docker with `DIR/blind` mounted
  read-only, scratch read-write, `DIR/truth` not mounted, and `--network=none`. The
  host-side driver talks to the LLM and forwards tool calls over stdin/stdout. If the
  driver itself runs in a container, its network egress is limited to
  `LLM_API_ENDPOINT`.
- **Separate evaluation.** Scoring runs after the agent exits, in a separate process
  or container that mounts `DIR/truth` and the candidate output.
- **Transcript audit.** Every request, response and tool call is logged to the run
  directory and scanned for truth hashes, seeds and mapping keywords before a run is
  accepted.

## Blind agent tools (planned)

Raw bytes are exposed in small pieces rather than dumped into the model context.

| Tool | Description |
|---|---|
| `binary_info()` | Binary size and any explicitly supplied priors; assumes no instruction width or byte order. |
| `read_words(offset, count)` | Up to 64 raw 32-bit chunks from a 4-byte-aligned offset, as hex. Chunks are not instruction boundaries. |
| `field_histogram(lo, hi, where)` | Value distribution of bits `[lo, hi]` over words matching an optional bitmask filter `where`. |
| `submit_sleigh(slaspec)` | Write a candidate `.slaspec` to scratch and compile it with `SLEIGH_COMPILER_PATH`; returns errors or a `candidate_id`. |
| `disassemble(candidate_id, offset, count)` | Up to 64 instructions using the candidate's lengths, with operands and raw P-code. |
| `survey(candidate_id)` | Initial-pass survey of `blind/scrambled.bin` with the candidate language: decode percentage and unmapped pattern counts. |
| `check_cfg(candidate_id)` | Check that branch and jump targets land on aligned, decodable instruction boundaries. |
| `final_answer(candidate_id)` | End the run and submit the candidate. |

## Agent loop (planned)

A custom, standard-library loop (no agent framework, no MCP) against the OpenAI
Responses API at `LLM_API_ENDPOINT`. It sends the prompt and the blind tool
declarations as `function` tools, runs each returned `function_call`, and appends a
`function_call_output` with the same `call_id`. It replays the full conversation on
each request (stateful endpoints may use `previous_response_id` instead) and stops
on `final_answer` or when the turn or token budget runs out. The driver receives the
blind tool list and a dispatch callback; it never imports operator tools.

## Evaluator (planned)

The evaluator will adapt the comparison in
`tests/harness/scrambler/test_scrambler_ghidra.py`. It walks the mapping's
**output** `code_ranges` using the truth language's instruction lengths (2/4 bytes,
or 2/4/6/8 with `--randomize`; instructions may start at 2 mod 4, so never split the
stream into 32-bit words). At each truth boundary it decodes the same bounded window
with the candidate and with `DIR/truth/sleigh/scrambled.sla`, and checks:

- decode parity: the candidate decodes exactly where the truth does;
- length, mnemonic and disassembly text (operands, register names, addressing);
- P-code, after normalizing `unique` temporaries and matching constant, register and
  RAM offsets.

It reports the P-code recovery rate, the mnemonic (syntax) recovery rate, and a
failure map by format and constructor (including compressed forms) that separates
immediate/address errors, register-map errors and unsupported encodings. The failure
map is the feedback intended for the Hydra heads.
