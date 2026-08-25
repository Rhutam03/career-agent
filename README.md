# Career agent

A chatbot that answers questions about me on my website. It retrieves from my own profile
documents, and every reply is graded by a second model before it goes out. If the reply claims
something the retrieved passages do not support, it gets sent back with feedback and rewritten.

The point of it is the second half. Retrieval keeps a model close to the source documents, but it
does not stop it filling in the parts the documents leave out, and a short profile leaves out a
lot. The evaluator is what catches that, and the log is what shows whether the evaluator is any
good.

## How a question flows through it

```
visitor question
      |
      +-- profile search (ChromaDB) ----+   concurrent
      +-- visitor memory lookup --------+
      |
      v  evidence passages + what the profile does not cover
      |
   responder  (answers as me, holds the recording and memory tools)
      |
      v  draft reply
      |
   evaluator  (Gemini, a different vendor from the model that wrote it)
      |
      +-- score >= 7 and grounded --> send
      |
      +-- otherwise --> feedback goes back to the responder, up to 3 attempts
      |
      v
   logs/evaluations.jsonl   (every attempt, passed or failed)
```

## Two runtimes, same pipeline

The same loop is built twice, which is the most interesting part of the repository.

**`orchestrator.py`** runs it imperatively with the OpenAI Agents SDK. A research agent decides for
itself which searches to run, reaching them as tools on a FastMCP server over stdio. Retrieval,
visitor memory and push notifications all live behind that one server rather than being wired into
the agent code, so anything else speaking MCP can use them too.

**`graph.py`** runs it as a LangGraph state machine, `plan -> gather -> respond -> check`, with a
conditional edge from `check` back to `respond` when the draft is rejected. Two things change.
Retrieval stops depending on what the model chooses to call, because `plan` writes the query list
and `gather` runs all of it. And the graph is checkpointed to SQLite, so a conversation is a thread
id you can pick up later instead of a process that has to stay alive.

The agent version is better when the question needs judgment about what to look for. The graph
version is better when you want the same question to retrieve the same way twice.

## Files

| File | What it does |
| --- | --- |
| `profile_server.py` | FastMCP server: `search_profile`, `remember_about_visitor`, `recall_about_visitor`, `record_user_details`, `record_unknown_question` |
| `knowledge.py` | Chunks the LinkedIn PDF and summary, embeds with OpenAI, stores and searches a local ChromaDB collection |
| `memory_store.py` | SQLite notes about the visitor, so what they said survives a page refresh |
| `evaluation.py` | Gemini scores the draft out of 10 and sets a separate `grounded` flag |
| `prompts.py` | The system prompts, plus `REVISIONS`: what changed and the logged failure behind it |
| `orchestrator.py` | The Agents SDK runtime and the retry loop |
| `graph.py` | The LangGraph runtime and the retry edge |
| `scorelog.py` | Append only JSONL of every evaluator verdict |
| `score_report.py` | Reads the log back: scores, grounding rate, retry rate, common rejection terms |
| `app.py` | Gradio chat interface, one MCP connection held open across turns |

## Running it

```
cp .env.example .env      # then fill in OPENAI_API_KEY
uv sync
```

```
uv run pytest                                # offline tests: chunking, memory, the log
uv run python -m career_agent.knowledge      # build the vector index, then show a sample search
uv run python -m career_agent.app            # chat interface
uv run python -m career_agent.score_report   # what the evaluator has been saying
```

One question straight through either runtime, which is what I use when changing a prompt:

```
uv run python -m career_agent.orchestrator "What did he do at InternPe?"
uv run python -m career_agent.graph "What did he do at InternPe?"
```

`profile_server.py` also runs standalone over stdio if you want to point another MCP client at it:

```
uv run python -m career_agent.profile_server
```

### Keys

`OPENAI_API_KEY` is required, for the agents and the embeddings. `GOOGLE_API_KEY` puts Gemini in the
evaluator seat; without it the evaluator falls back to OpenAI, which still works but is a weaker
check, since the writer and the grader are then the same vendor. `PUSHOVER_USER` and
`PUSHOVER_TOKEN` are optional, and notifications print to the console when they are absent.

Profile documents are read from `profile/`, override with `PROFILE_DIR`.

## What the log is for

`prompts.REVISIONS` records each prompt change next to the failure in the log that caused it. The
second entry is the loop catching a bug in itself: the evaluator was marking every honest "I do not
have that detail" as ungrounded, so retries pushed the responder toward inventing the missing fact
instead of away from it. Over the four questions that surfaced it, before the fix: 2.50 attempts per
run, first attempt mean 4.75 out of 10, grounded on 0 of 4. Same four questions after: 1.00 attempt
per run, first attempt mean 8.50, grounded on 4 of 4.

`logs/evaluations.jsonl` is committed as a starting baseline. It grows as you use the app.

## Credit

I started this while working through Ed Donner's agentic AI course, and the idea of a profile
chatbot with an evaluator comes from its first week. The course version is a single notebook: one
model writes, one model says acceptable or not. Everything here past that point is mine, including
the MCP server, the ChromaDB retrieval, the scored evaluator, the two runtimes and the log that
drives the prompts. My working copy of the course exercises lives in a separate fork.
