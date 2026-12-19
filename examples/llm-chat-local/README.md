# llm-chat-local

Chat with a model served on your own machine by `tpt-serve`, using the
OpenAI chat API. No cloud service and no API key are needed.

**Read this first:** the CI fixture in this example is **not a language model**.
`make_fixture.py` writes a GGUF file with a tokenizer and hyper-parameters but
no weights, so replies are placeholder tokens. CI uses it to check that the
serving pipeline works end to end. For real answers, point `tpt-serve` at a
real GGUF model (see below).

## Run it

From the repository root:

```
cargo build -p tpt-gpu-serve
python examples/llm-chat-local/make_fixture.py /tmp/tiny.gguf   # Windows: a path such as %TEMP%\tiny.gguf
target/debug/tpt-serve --model /tmp/tiny.gguf --port 8080
```

In a second terminal:

```
python examples/llm-chat-local/chat.py --message "hello"
python examples/llm-chat-local/chat.py                # interactive
```

Expected: `chat.py --message` prints one line of text and exits 0. The text is
placeholder tokens from the fixture's four-word vocabulary, so it is not
meaningful.

### With a real model

```
tpt run hf:TheBloke/Llama-2-7B-GGUF/llama-2-7b.Q4_K_M.gguf --port 8080
python examples/llm-chat-local/chat.py --message "Explain GPU caches in one sentence."
```

`tpt run hf:` downloads the file once into `~/.tpt/models/` and starts the server.
That needs network access, so it is not run in CI.

### Using the OpenAI SDK

Any client that speaks the OpenAI API works. Point its base URL at the server:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
reply = client.chat.completions.create(
    model="local",
    messages=[{"role": "user", "content": "hello"}],
    max_tokens=32,
)
print(reply.choices[0].message.content)
```

The `openai` package is not needed for this example; this snippet is for when
you want to use it.

## Keep it private

`tpt-serve` binds to `127.0.0.1` by default. To listen on another interface you
must set an API key, or it refuses to start:

```
TPT_SERVE_API_KEY=choose-a-long-secret target/debug/tpt-serve --model ... --host 0.0.0.0
TPT_SERVE_API_KEY=choose-a-long-secret python examples/llm-chat-local/chat.py --url http://<host>:8080 --message hello
```

`/metrics` also requires the key when one is set. `/health` does not.

## Files

| File | What it does |
|---|---|
| `make_fixture.py` | writes the tiny GGUF used by CI (stdlib only) |
| `chat.py` | one-shot or interactive chat client (stdlib only) |

CI runs this example through `tools/run-examples.sh`: it starts `tpt-serve` on
the fixture, sends one message, and fails if no reply comes back.
