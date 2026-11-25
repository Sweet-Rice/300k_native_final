# Benchmark harness

The harness defines the benchmark-generation, agent-execution, and evaluation
infrastructure described in Accelerated Dragon (AD) proposal Fig. 1
(`workspace/proposal.tex:105-109`). It evaluates how effectively an LLM-guided
reverse engineering agent can recover an unknown instruction set architecture
(RV32I/RV32IMC transformed by ISA-aware scrambling) without access to ground truth.
Today, benchmark generation (scrambler and operator tools) is implemented;
the blind agent execution loop and offline evaluator are planned components.

## Purpose

The harness couples three main stages:

1. **Benchmark generation (existing):** takes a known RV32I/RV32IMC binary, selects code
   regions, and deterministically scrambles instructions into a blind binary lane
   and a hidden ground-truth lane using `harness.scrambler` and operator tools.
2. **Blind agent execution (planned):** hosts an isolated tool server and agent
   loop that presents the blind binary to the LLM agent via narrow domain tools,
   enabling the model to formulate hypotheses, compile candidate SLEIGH
   specifications, and inspect disassembly.
3. **Evaluation (planned):** scores candidate SLEIGH specifications against hidden
   ground-truth SLEIGH models by measuring per-instruction decode, mnemonic, and
   normalized P-code equivalence.

### Component status

Components are strictly partitioned into what exists in the repository today
versus what is planned:

| Component | Status | Location / Implementation |
|---|---|---|
| ISA-aware scrambler | **Existing** | `src/harness/scrambler/` (`scramble` CLI, mapping, SLEIGH synthesis) |
| Batch scrambler | **Existing** | `src/harness/scrambler/batch.py` (`scramble-batch` CLI) |
| Binary unscrambler | **Existing** | `src/harness/scrambler/unscramble.py` (`unscramble` CLI) |
| SLEIGH disassembler | **Existing** | `src/harness/scrambler/disasm.py` (`sleigh-disasm` CLI; truth-only operator tool) |
| Operator tools | **Existing** | `src/harness/scrambler/tools.py` (`scramble_binary`, `TOOLS`, `call_tool`) |
| Initial-pass decode survey | **Existing** | `src/accelerated_dragon/initial_pass/` (`survey()`, `initial-pass` CLI) |
| SLEIGH equivalence engine | **Existing (test)** | `tests/harness/scrambler/test_scrambler_ghidra.py` (PyGhidra P-code comparison) |
| Blind agent tools | *Planned* | `src/harness/agent/tools.py` (narrow binary inspection and test tools) |
| Responses API agent loop | *Planned* | `src/harness/agent/loop.py` (turn controller and transcript logger) |
| Evaluator CLI & report | *Planned* | `src/harness/evaluator/` (offline P-code scoring and failure map) |
| Hydra validation DAG | *Planned* | Multi-tier validation heads per proposal Fig. 2 |
| Container sandbox | *Planned* | Podman/Docker profiles for blind execution |

## Architecture

The architecture separates benchmark generation (existing operator tools), the
agent execution sandbox (planned), and post-run evaluation (planned):

```mermaid
flowchart TD
    subgraph Gen["1. Benchmark Generation (Operator)"]
        RawBin["Raw RV32I/RV32IMC Binary"] --> Scramble["scramble (harness.scrambler)"]
        Scramble --> BlindDir["DIR/blind/scrambled.bin"]
        Scramble --> TruthDir["DIR/truth/\n(mapping.json, scrambled.sla)"]
    end

    subgraph Sandbox["2. Agent Sandbox (Isolated Container)"]
        BlindDir -->|read-only mount| ToolServer["Blind Tool Server"]
        LLM["LLM (Responses API)"] <-->|function calls & outputs| ToolServer
        ToolServer -->|write-only| Candidate["Candidate SLEIGH Specs\n(scratch/)"]
    end

    subgraph Eval["3. Post-Run Evaluation"]
        Candidate --> Evaluator["Evaluator Engine\n(tests/harness/scrambler/test_scrambler_ghidra.py)"]
        TruthDir --> Evaluator
        Evaluator --> Report["Score Report &\nFailure Map"]
    end
```

## Tool sets

To guarantee benchmark integrity, tool definitions are divided into two
mutually exclusive sets.

### Operator tools (existing)

The operator tool set in `harness.scrambler.tools` is used by experiment
runners to prepare benchmarks. **These tools are never exposed to the agent under
evaluation**, as they generate or manipulate ground-truth artifacts.

- `scramble_binary`: requires `level` and one of `code_ranges` or `code_map_path`.
  It scrambles RV32I/RV32IMC code, populating `DIR/blind/`
  and `DIR/truth/`. It returns the seed, code ranges, hashes, and output paths
  to the operator; this response must never be shared with the blind agent;
  mapping tables and SLEIGH contents are not returned.

#### Operator CLI commands

Four operator commands are available for benchmark generation, inspection, and verification:
- `scramble --level {0,1,2,3,4}`: Scrambles RV32I/RV32IMC code using a deterministic seed. Level 1 selects instruction-parcel byte order, level 2 moves shared field blocks, level 3 moves unpinned fields per format, and level 4 scatters bits. `--randomize` at levels 1–4 adds corpus-specific registers, widths and 16/32/48/64-bit output using complete relocation sidecars. Writes `DIR/blind/scrambled.bin` and `DIR/truth/`.
- `unscramble`: Inverts bitfield transformations using `mapping.json`, verifying input/output SHA-256 integrity and restoring the original binary.
- `scramble-batch`: Scrambles multiple binaries under a shared ISA, generating per-binary mappings, a batch manifest, and compiling the SLEIGH language once.
- `sleigh-disasm`: Disassembles binaries using a SLEIGH language directory. **Uses truth data** (`truth/sleigh`, `truth/mapping.json`) and is strictly operator-side only (never given to the blind agent).

For parameters, range constraints and examples, see the [scrambler operator guide](scrambler/README.md).

### Blind agent tools (planned)

The blind tool set exposes minimal observation and verification primitives to
the candidate generator. Following proposal §Development of the Harness
(`workspace/proposal.tex:46`), raw bytes are exposed minimally rather than
dumping firmware blobs into the model context:

| Tool | Parameters | Description |
|---|---|---|
| `binary_info()` | *none* | Returns binary size and explicitly supplied architectural priors without assuming fixed instruction width or instruction byte order. |
| `read_words(offset, count)` | `offset: int`, `count: int` | Reads up to 64 raw 32-bit chunks at a 4-byte aligned offset as hex integers; chunks are observations, not instruction boundaries. |
| `field_histogram(lo, hi, where)` | `lo: int`, `hi: int`, `where: dict | None` | Computes the frequency distribution of bitfield `[lo, hi]` across words matching optional bitmask filter `where`. Enables empirical discovery of opcode, funct, and register fields. |
| `submit_sleigh(slaspec)` | `slaspec: str` | Writes candidate `.slaspec` to the scratch directory and compiles it via `SLEIGH_COMPILER_PATH`. Returns compilation errors or an assigned `candidate_id`. |
| `disassemble(candidate_id, offset, count)` | `candidate_id: str`, `offset: int`, `count: int` | Disassembles up to 64 instructions using the candidate language's lengths; returns instructions, formatted operands, and raw P-code translation. |
| `survey(candidate_id)` | `candidate_id: str` | Runs the initial-pass decode survey over `blind/scrambled.bin` using the compiled candidate language. Returns decode percentage and unmapped pattern counts. |
| `check_cfg(candidate_id)` | `candidate_id: str` | Analyzes candidate branch and jump targets to verify that control-flow transfers land on aligned, decodable instruction boundaries. |

## Exposing tools via OpenAI Responses API (planned)

### Protocol and execution loop

The planned agent interaction uses the OpenAI Responses API (`/responses`),
configured via `LLM_API_ENDPOINT` in `.env`. The protocol proceeds as follows:

1. **Request with tools:** The driver sends an initial prompt along with a list
   of tool declarations:
   ```json
   {
     "model": "qwen3-32b",
     "input": [{"role": "user", "content": "Analyze the unknown binary."}],
     "tools": [
       {
         "type": "function",
         "name": "read_words",
         "description": "Read up to 64 32-bit words at an aligned offset.",
         "parameters": {
           "type": "object",
           "properties": {
             "offset": {
               "type": "integer",
               "minimum": 0,
               "description": "Byte offset (must be 4-byte aligned)."
             },
             "count": {
               "type": "integer",
               "minimum": 1,
               "maximum": 64,
               "description": "Number of 32-bit words to read."
             }
           },
           "required": ["offset", "count"],
           "additionalProperties": false
         }
       }
     ]
   }
   ```
2. **Handle tool calls:** The model returns one or more `function_call` output
   items. The driver executes each tool and appends a `function_call_output`
   item:
   ```json
   {
     "type": "function_call_output",
     "call_id": "call_12345",
     "output": "{\"words\": [\"0x00000013\", ...]}"
   }
   ```
3. **Termination:** The loop runs until the agent invokes `final_answer(candidate_id)`
   or the configured turn/token budget is exhausted.
4. **Audit logging (planned):** Every request, response, and tool invocation is recorded
   verbatim in a dedicated run directory for post-run verification by the planned transcript logger.

### Example execution loop sketch

The following sketch illustrates a minimal, dependency-free driver using the
standard library (`urllib.request`, `json`, and `os`) and the Responses API
convention. To maintain strict blinding, the driver receives an injected list of
blind-only tool declarations and a dispatch callback to execute them against the
isolated tool environment; it never imports or accesses operator tools. A
standard `final_answer` termination tool schema is explicitly declared and
included in the tool list.

```python
# --- Sketch: OpenAI Responses API Agent Loop (stdlib only) ---
import json
import os
import urllib.request
from typing import Callable

FINAL_ANSWER_TOOL = {
    "type": "function",
    "name": "final_answer",
    "description": "Terminate the loop and submit the final candidate SLEIGH specification.",
    "parameters": {
        "type": "object",
        "properties": {
            "candidate_id": {
                "type": "string",
                "description": "Identifier of the final candidate SLEIGH specification.",
            }
        },
        "required": ["candidate_id"],
        "additionalProperties": False,
    },
}


def run_agent(
    tools: list[dict],
    dispatch: Callable[[str, dict], dict],
    prompt: str,
    max_turns: int = 20,
) -> dict | None:
    endpoint = os.environ["LLM_API_ENDPOINT"]
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {os.environ.get('LLM_API_KEY', '')}",
    }
    # Ensure final_answer termination tool is available to the model
    active_tools = list(tools)
    if not any(t.get("name") == "final_answer" for t in active_tools):
        active_tools.append(FINAL_ANSWER_TOOL)

    conversation: list[dict] = [{"role": "user", "content": prompt}]

    for _turn in range(max_turns):
        payload = {
            "model": os.environ.get("LLM_MODEL", "qwen3-32b"),
            "input": conversation,
            "tools": active_tools,
        }
        req = urllib.request.Request(
            endpoint, data=json.dumps(payload).encode(), headers=headers
        )
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode())
        # Production loop writes payload and data to run_dir/turn_{turn:03d}.json

        output_items = data.get("output", [])
        # Full-replay style: append model output items before appending tool results.
        conversation.extend(output_items)

        calls = [
            item
            for item in output_items
            if item.get("type") == "function_call"
        ]
        if not calls:
            break

        for call in calls:
            call_id = call["call_id"]
            name = call["name"]
            raw_args = call.get("arguments", "{}")
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            if name == "final_answer":
                return args
            result = dispatch(name, args)
            conversation.append({
                "type": "function_call_output",
                "call_id": call_id,
                "output": json.dumps(result),
            })
    return None
```

The sketch uses full-replay style (appending the model's `output` items and
subsequent `function_call_output` items to `conversation`), which works with any
stateless OpenAI Responses API endpoint. Alternatively, stateful endpoints support
passing `previous_response_id=data["id"]` with only new output items to avoid
resending prior conversation turns.

Separately, operator tools are used only by offline benchmark builders (never the
blind agent). Code ranges are supplied directly based on the researcher's
knowledge of the binary layout:

```python
# Operator workflow (benchmark generation, offline):
from harness.scrambler.tools import call_tool

summary = call_tool(
    "scramble_binary",
    {
        "bin_path": "prog.bin",
        "seed": 42,
        "level": 0,
        "out_dir": "runs/run_01",
        "code_ranges": ["0x0:0x40"],
    },
)
if "error" in summary:
    raise RuntimeError(summary["error"])
```


### Custom loop vs. frameworks and MCP

- **Why a custom loop over agent frameworks:** Custom execution avoids heavy
  framework dependencies (e.g., LangChain, CrewAI) that obscure prompt state,
  inject unvetted system instructions, or fail to support the OpenAI Responses
  format. A direct loop works with any compliant endpoint (such as vLLM or
  SGLang hosting Qwen3-32B or Qwen3.8-27B from proposal §Architectural
  Benchmarking), ensures strict deterministic replay, and enforces exact turn
  and token budgets.
- **Model Context Protocol (MCP) alternative:** An MCP server wrapping the same
  Python tool functions is useful for interactive manual exploration via desktop
  clients (such as Claude Code). However, MCP is less suited for standardized
  automated benchmarking because it delegates session lifecycle, sandbox
  enforcement, and logging to an external client.

## Keeping the agent blind

### Threat model

The evaluation is invalid if the agent acquires information about the hidden
transform. Threats include:
1. Direct inspection of `DIR/truth/` (`mapping.json` or `scrambled.slaspec`).
2. Execution of operator tools (`scramble_binary`) or leakage of operator-tool
   outputs, including the seed, level, randomization flag and, when enabled,
   corpus register profile needed to regenerate the ISA.
3. Information leaks in system prompts, error strings, or file paths (such as the
   seed value or synthesized language identifier).
4. Generic shell access allowing the agent to probe the host environment or
   network.

### Layered isolation controls

To counter these threats, the harness design specifies six layered defenses
(with the scrambler and operator tools existing today, and runtime isolation,
transcript logging, and audit planned for the runner):

1. **Constrained tool surface (planned):** The planned agent runner grants only
   narrow domain tools. No generic shell, filesystem, or network execution tools
   will exist in the agent schema. The tool server accepts only the path to
   `DIR/blind` and an isolated scratch directory; all file arguments are strictly
   resolved and validated against these roots, rejecting directory traversal
   (`..`) and symlinks.
2. **Container process isolation (planned):** The planned tool server executes
   inside an isolated container (Podman or Docker). `DIR/blind` is mounted
   strictly read-only (`:ro`), a scratch volume is mounted read-write (`:rw`),
   and `DIR/truth` is never mounted into the container namespace. Network access
   is disabled (`--network=none`), with the host-side agent driver forwarding
   tool calls over stdin/stdout.
3. **Decoupled evaluation step (planned):** Ground-truth scoring will never
   execute in the agent container. The planned evaluator runs in a separate
   process or container after the agent has terminated, mounting `DIR/truth` and
   the agent's candidate output.
4. **Tool segregation by construction (existing operator tools / planned agent tools):**
   Operator tools (`harness.scrambler.tools`, existing: `TOOLS`, `call_tool`,
   `scramble_binary`) and agent tools (`harness.agent.tools`, planned) are
   maintained in distinct modules and lists. Operator tools are never
   registered in the agent's Responses API schema. Operator-tool outputs,
   including the seed and code ranges, stay strictly on the operator side
   and must never be shared with the blind agent.
5. **Transcript audit (planned):** In the planned runner, every prompt, tool output,
   and model response will be logged to disk by the transcript logger. A post-run
   audit script will scan transcripts for truth hashes, seed numbers, or mapping
   keywords before accepting a benchmark run.
6. **Neutral naming:** Single-file output is `scrambled.bin`. Batch outputs retain
   input stems, so operators must choose neutral input names. The tools do not
   add seeds or ground-truth language IDs (`ADScrambled:LE:32:v2-<sha256>`) to
   blind filenames; truth metadata and operator responses must remain hidden.

### Container isolation example

The recommended execution model splits the host driver from the tool server.
The host driver runs outside the container with network access to
`LLM_API_ENDPOINT`, while the tool server runs inside a strictly isolated,
networkless (`--network=none`) container communicating via stdin/stdout:

```sh
# Recommended: Host driver accesses LLM, tool server runs networkless over stdin/stdout
export LLM_API_ENDPOINT="http://localhost:8000/v1/responses"
export LLM_API_KEY="..."

# Planned tool server invocation inside container via stdin/stdout:
podman run -i --rm \
  --network=none \
  -v /path/to/benchmark/DIR/blind:/work/blind:ro,Z \
  -v /path/to/run/scratch:/work/scratch:Z \
  -e SLEIGH_COMPILER_PATH=/opt/ghidra/support/sleigh \
  ad-tool-server \
  python -m harness.agent.server \
    --binary /work/blind/scrambled.bin \
    --scratch /work/scratch
```

In this architecture, `harness.agent.server` (planned) reads tool invocation JSON
from stdin and writes responses to stdout. The host driver invokes the container
and handles LLM communication, ensuring the container execution environment has
zero external network connectivity.

Alternatively, if running the driver itself inside a single container, configure
a dedicated Podman network with an egress proxy or allowlist permitting outbound
traffic solely to `LLM_API_ENDPOINT`:

```sh
# Alternative: Driver inside container with restricted network egress proxy
podman run --rm \
  --network=ad-egress-net \
  -v /path/to/benchmark/DIR/blind:/work/blind:ro,Z \
  -v /path/to/run/scratch:/work/scratch:Z \
  -e LLM_API_ENDPOINT="https://llm.example.internal/v1/responses" \
  -e SLEIGH_COMPILER_PATH=/opt/ghidra/support/sleigh \
  ad-agent-runner \
  --binary /work/blind/scrambled.bin \
  --scratch /work/scratch
```

## Evaluator (planned)

### Ground-truth verification method

The evaluator will adapt the equivalence methodology proven in
`tests/harness/scrambler/test_scrambler_ghidra.py`. Walk the mapping's **output**
code ranges using the truth decoder's returned instruction lengths: 2/4 bytes
for ordinary geometry and 2/4/6/8 bytes for randomized geometry. Instructions may
start at 2 mod 4; never split the stream into fixed 32-bit words.

1. At each truth instruction boundary, decode the same bounded byte window with
   the candidate and ground-truth language (`DIR/truth/sleigh/scrambled.sla`).
2. Equivalence checks verify:
   - **Decode parity:** candidate decodes if and only if ground truth decodes.
   - **Length match:** candidate and truth consume the same number of bytes.
   - **Mnemonic match:** decoded mnemonics are identical.
   - **Disassembly text:** operands, register names, and addressing formats match.
   - **Normalized P-code:** P-code operation sequences match under canonical
     varnode normalization (re-indexing internal `unique` temporaries and
     matching constant, register, and ram offsets).

### Metrics and failure map

The evaluator outputs structured evaluation metrics:

- **P-code recovery rate:** percentage of instructions yielding identical
  normalized P-code semantics.
- **Syntax recovery rate:** percentage of instructions decoding to the correct
  mnemonic.
- **Failure map:** breakdown by instruction format/constructor, including
  compressed forms, pinpointing immediate/address errors, register-map errors
  and unsupported encodings. This supplies the feedback intended for the Hydra
  validation heads (proposal Fig. 2).

## Suggested build order

Implementation of the remaining harness components should follow this sequence:

1. **Blind agent tool module (`harness.agent.tools`):** implement the tool
   definitions and CLI wrappers for `read_words`, `submit_sleigh`, and
   `disassemble`.
2. **Evaluator CLI (`harness.evaluator`):** adapt the P-code comparison from
   `test_scrambler_ghidra.py` into a standalone CLI that scores candidate
   `.sla` files against `truth/`.
3. **Responses API driver (`harness.agent.loop`):** implement the turn-based
   agent loop with full transcript logging and budgeting.
4. **Container runner:** author Podman/Docker profiles and mount scripts
   enforcing blind isolation.
5. **Hydra validation heads:** incrementally build out the 9-head validation DAG
   (syntax, immediate/addressing, CFG, P-code semantics) to provide structured
   feedback during candidate generation.
