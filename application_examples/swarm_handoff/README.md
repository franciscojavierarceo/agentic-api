# Swarm artifact handoff (alpha)

This local example uses two separate Responses Conversations and two mailbox worker identities. One model turn
requests `broadcast_artifact`; the client-executed function tool calls the alpha mailbox over REST. A second model
turn requests `pull_artifact`; the client claims the delivery, searches the referenced vector store, records the
function call output in the receiver's Conversation, and acknowledges the delivery. The broker never sees the
artifact text or the Conversation body. It only carries the file and vector store IDs.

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
Use `--gateway`, `--mailbox`, and `--swarm` to override them; use `SWARM_DEMO_GATEWAY_TOKEN` if the
gateway requires a token. The runner prints IDs for the broadcast, delivery, two Conversations, the file and store,
and the receiver's function call output. Scratch files and Conversations persist for inspection.

Use `--replay-after-append` to leave the first lease unacknowledged, wait for it to expire, and re-claim. The example
checks the receiver's history for a correlation marker before appending again and completes only with the new
receipt. This demo uses a single writer per receiver Conversation and a controlled replay after a confirmed
append. Concurrent writers or an original append that's still in flight can race the check. This is not an
exactly-once guarantee or a restartable agent runtime.

The alpha is for a trusted local deployment. Conversation management uses the default tenant at this base.
An ID is not authorization, and search returns passages rather than exact file bytes. Shared identity and
resource permissions, the PostgreSQL mailbox, and Kubernetes deployment are separate work.

## Test

Build both processes, then run the smoke test. It starts clean gateway and broker instances and scripts only
the upstream inference responses. It exercises real HTTP routes, Files ingestion, keyword search, Conversation
persistence, lease expiry and redelivery, and asserts one history output and one settlement.

```sh
cargo build -p agentic-server --bin agentic-server --example swarm_mailbox_alpha
python3 application_examples/swarm_handoff/test_demo.py \
  target/debug/agentic-server target/debug/examples/swarm_mailbox_alpha
```
