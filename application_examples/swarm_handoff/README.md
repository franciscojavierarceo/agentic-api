# Swarm artifact handoff (alpha)

This local example uses two separate Responses conversations and two mailbox worker identities. One model turn
requests `broadcast_artifact` and the client-executed function tool calls the alpha mailbox over REST. A second model
turn requests `pull_artifact`. The client claims the delivery, searches the vector store, records the function call
output in the receiver's conversation, and starts a continuation. The receiver model extracts a random verification
string from the saved passage. The receiver completes the delivery after checking the answer. The mailbox message
body carries only the file and vector store IDs.

## Run

1. Start the [alpha mailbox](../../docs/design/swarm-mailbox-alpha.md#running-the-example) with exactly two fresh
   workers, `worker-a` and `worker-b`, in a fresh database. Use the tokens from your mailbox config.
2. Start Agentic API on loopback with database storage enabled and a tool-capable upstream model that supports named
   function tool choice. Use a scratch database and file storage directory. No embeddings or MCP are required.
3. Run from the repository root:

   ```sh
   export SWARM_DEMO_SENDER_TOKEN='<worker-a token>'
   export SWARM_DEMO_RECEIVER_TOKEN='<worker-b token>'
   python3 application_examples/swarm_handoff/demo.py --model '<gateway model name>'
   ```

The defaults are `http://127.0.0.1:3000/v1` for the gateway and `http://127.0.0.1:8089` for the mailbox.
Use `--gateway`, `--mailbox`, and `--swarm` to override them. Set `SWARM_DEMO_GATEWAY_TOKEN` if the
gateway requires a token. The runner prints IDs for the broadcast, delivery, conversations, file, vector store,
function call output, and receiver answer. Scratch files and conversations persist for inspection.
Use `--replay-after-append` to exercise lease expiry and redelivery within a single process.

## Run the producer and receiver separately

From a private scratch directory, use an unused checkpoint path. The producer only needs the sender token.

```sh
python3 /path/to/agentic-api/application_examples/swarm_handoff/demo.py \
  --model '<gateway model name>' --prepare ./handoff.json
```

Run the receiver with the receiver token and the same checkpoint. The first invocation saves its conversation
and function call IDs before claiming. To exercise lease expiry, stop after the append, then restart after the
printed `expires_at_unix_seconds` time.

```sh
python3 /path/to/agentic-api/application_examples/swarm_handoff/demo.py \
  --receive ./handoff.json --stop-after-append
python3 /path/to/agentic-api/application_examples/swarm_handoff/demo.py \
  --receive ./handoff.json
```

The new process checks the receiver's history before writing a function call output again. It can also recover
a saved model answer. If the receiver saved a receipt before exiting, it retries completion with that receipt
before claiming more work. This leaves later messages queued when only the completion response was lost.
Keep one receiver process per checkpoint.
If a request is still in flight during restart, the history read can race that request. Recovery begins after the
producer successfully writes its checkpoint and assumes the same gateway, broker, and receiver attempt.

The alpha is for a trusted local deployment. Conversation management uses the default tenant at this base.
An ID is not authorization, and search returns passages rather than exact file bytes. Shared identity and
resource permissions, the PostgreSQL mailbox, and Kubernetes deployment are separate work.

## Test

Build both processes, then run the smoke test. It starts a clean gateway and broker and scripts only the upstream
inference responses. It starts separate producer and receiver processes, lets the receiver exit after a confirmed
append, waits for lease expiry, and starts a new receiver. It verifies real Files ingestion, keyword search,
conversation persistence and redelivery, with one function call output, one artifact-derived answer, and one
settlement. The test checks that an invalid receiver token fails before the next model turn. It also queues a
direct follow-up, discards the cached settlement, and verifies that replay leaves the follow-up unclaimed.
The inference fixture reads the verification string from the rehydrated function call output and rejects it if it
appears elsewhere in the input.

```sh
cargo build -p agentic-server --bin agentic-server --example swarm_mailbox_alpha
python3 application_examples/swarm_handoff/test_demo.py \
  target/debug/agentic-server target/debug/examples/swarm_mailbox_alpha
```
