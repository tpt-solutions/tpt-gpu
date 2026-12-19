#!/usr/bin/env python3
"""Chat with a local `tpt-serve` over its OpenAI-compatible API.

Standard library only, so there is nothing to install.

    python chat.py                          # interactive chat
    python chat.py --message "hello"        # one turn, prints the reply
    TPT_SERVE_API_KEY=... python chat.py    # when the server needs a key

Exits 1 on an HTTP error or a response without a reply.
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request


def chat_once(url, messages, max_tokens, api_key):
    body = json.dumps(
        {"model": "local", "messages": messages, "max_tokens": max_tokens}
    ).encode("utf-8")
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=body,
        headers={"content-type": "application/json"},
        method="POST",
    )
    if api_key:
        req.add_header("authorization", f"Bearer {api_key}")
    with urllib.request.urlopen(req, timeout=120) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    try:
        return payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise RuntimeError(f"no reply in response: {payload!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--message", help="send one message and exit")
    parser.add_argument("--max-tokens", type=int, default=32)
    args = parser.parse_args()
    api_key = os.environ.get("TPT_SERVE_API_KEY") or None

    try:
        if args.message is not None:
            reply = chat_once(
                args.url,
                [{"role": "user", "content": args.message}],
                args.max_tokens,
                api_key,
            )
            print(reply)
            return 0 if reply.strip() else 1

        history = []
        print("Type a message. Ctrl-D or an empty line quits.")
        while True:
            try:
                text = input("you> ").strip()
            except EOFError:
                print()
                return 0
            if not text:
                return 0
            history.append({"role": "user", "content": text})
            reply = chat_once(args.url, history, args.max_tokens, api_key)
            history.append({"role": "assistant", "content": reply})
            print(f"model> {reply}")
    except (urllib.error.URLError, RuntimeError, OSError) as e:
        print(f"chat: error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
