"""Executable HTTP smoke test; only the inference upstream is scripted."""

import argparse
from contextlib import ExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import time
from uuid import uuid4

from demo import API, save_checkpoint


class ModelFixture(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/v1/responses":
            self.send_error(404)
            return
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        identifier = uuid4().hex
        choice = request.get("tool_choice")
        if isinstance(choice, dict):
            name = choice["name"]
            message = request["input"][-1]["content"]
            prompt = message if isinstance(message, str) else message[0]["text"]
            if name == "broadcast_artifact":
                args = json.loads(prompt.split("exact IDs: ", 1)[1])
            elif name == "pull_artifact":
                args = {"keyword": re.search(r"swarm[0-9a-f]{32}", prompt)[0]}
            else:
                self.send_error(400, "unexpected tool")
                return
            item = {
                "type": "function_call", "id": f"fc_{identifier}", "call_id": f"call_{identifier}",
                "name": name, "arguments": json.dumps(args), "status": "completed",
            }
        else:
            outputs = [item for item in request["input"] if item["type"] == "function_call_output"]
            if len(outputs) != 1:
                self.send_error(400, "expected one rehydrated function call output")
                return
            passage = json.loads(outputs[0]["output"])["passage"]
            proof = re.search(r"proof: ([0-9a-f]{32})", passage)[1]
            if any(proof in json.dumps(item) for item in request["input"] if item != outputs[0]):
                self.send_error(400, "artifact proof was supplied outside the function call output")
                return
            item = {
                "type": "message", "id": f"msg_{identifier}", "role": "assistant", "status": "completed",
                "content": [{"type": "output_text", "text": proof, "annotations": []}],
            }
        response = json.dumps({
            "id": f"resp_{identifier}", "object": "response", "created_at": 1, "status": "completed",
            "model": request["model"], "output": [item],
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(response)


def free_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


@contextmanager
def service(command, port, directory, env):
    log_path = directory / f"{Path(command[0]).name}.log"
    with log_path.open("w+") as log, subprocess.Popen(command, cwd=directory, env=env, stdout=log, stderr=log) as proc:
        try:
            for _ in range(100):
                if proc.poll() is not None:
                    raise RuntimeError("service exited before starting")
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.25):
                        break
                except OSError:
                    time.sleep(0.1)
            else:
                raise RuntimeError("service did not start")
            yield
        except Exception:
            log.seek(0)
            print(log.read(), file=sys.stderr)
            raise
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)


def smoke(gateway_binary, mailbox_binary):
    with ExitStack() as cleanup:
        root = Path(cleanup.enter_context(TemporaryDirectory()))
        upstream = cleanup.enter_context(ThreadingHTTPServer(("127.0.0.1", 0), ModelFixture))
        thread = Thread(target=upstream.serve_forever, daemon=True)
        thread.start()
        cleanup.callback(thread.join)
        cleanup.callback(upstream.shutdown)
        gateway_port, mailbox_port = free_port(), free_port()
        while gateway_port == mailbox_port:
            mailbox_port = free_port()
        reviewer, sender, receiver = [secrets.token_hex(32) for _ in range(3)]
        config = root / "mailbox.json"
        config.touch(mode=0o600)
        config.write_text(json.dumps({
            "swarm": "demo", "reviewer_token": reviewer,
            "agents": [
                {"id": "worker-a", "attempt_id": "a1", "generation": 1, "token": sender},
                {"id": "worker-b", "attempt_id": "b1", "generation": 1, "token": receiver},
            ],
        }))
        gateway, mailbox = f"http://127.0.0.1:{gateway_port}/v1", f"http://127.0.0.1:{mailbox_port}"
        env = {
            "PATH": os.environ["PATH"], "HOME": str(root), "AGENTIC_API_HOME": str(root),
            "AGENTIC_FILES_STORAGE_DIR": str(root / "files"), "DATABASE_URL": f"sqlite://{root / 'gateway.db'}",
        }
        cleanup.enter_context(service([
            gateway_binary, "--gateway-host", "127.0.0.1", "--gateway-port", str(gateway_port),
            "--llm-api-base", f"http://127.0.0.1:{upstream.server_port}", "--skip-llm-ready-check",
        ], gateway_port, root, env))
        env.update(
            SWARM_ALPHA_BIND=f"127.0.0.1:{mailbox_port}", SWARM_ALPHA_CONFIG=str(config),
            SWARM_ALPHA_DATABASE=f"sqlite://{root / 'mailbox.db'}",
            SWARM_DEMO_SENDER_TOKEN=sender, SWARM_DEMO_RECEIVER_TOKEN=receiver,
        )
        cleanup.enter_context(service([mailbox_binary], mailbox_port, root, env))
        demo = [sys.executable, str(Path(__file__).with_name("demo.py").resolve())]
        checkpoint = root / "handoff.json"
        sender_env = {key: value for key, value in env.items() if key != "SWARM_DEMO_RECEIVER_TOKEN"}
        subprocess.run([
            *demo, "--gateway", gateway, "--mailbox", mailbox, "--model", "fixture", "--prepare", str(checkpoint),
        ], cwd=root, env=sender_env, timeout=90, check=True, stdout=subprocess.DEVNULL)
        prepared = json.loads(checkpoint.read_text())
        assert "receiver_conversation_id" not in prepared
        resume = [*demo, "--receive", str(checkpoint)]
        receiver_env = {key: value for key, value in env.items() if key != "SWARM_DEMO_SENDER_TOKEN"}
        first = json.loads(subprocess.check_output(
            [*resume, "--stop-after-append"], cwd=root, env=receiver_env, timeout=90,
        ))
        state = json.loads(checkpoint.read_text())
        receiver_items = f"/conversations/{state['receiver_conversation_id']}/items"
        gateway_api = API(gateway)
        before = gateway_api.request("GET", receiver_items)["data"]
        before_outputs = [item for item in before if item["type"] == "function_call_output"]
        assert [item["id"] for item in before_outputs] == [first["receiver_output_item_id"]]
        assert all(item.get("role") != "assistant" for item in before)
        proof = re.search(r"proof: ([0-9a-f]{32})", json.loads(before_outputs[0]["output"])["passage"])[1]
        assert proof not in checkpoint.read_text()
        # An unrecognized receiver must fail before running another model turn.
        invalid_token = secrets.token_hex(32)
        denied = subprocess.run(
            resume, cwd=root, env={**receiver_env, "SWARM_DEMO_RECEIVER_TOKEN": invalid_token},
            timeout=10, capture_output=True, text=True,
        )
        assert denied.returncode != 0 and not denied.stdout
        assert denied.stderr.strip() == "Swarm handoff failed: POST /deliveries/claim returned HTTP 403"
        assert json.loads(checkpoint.read_text()) == state
        assert gateway_api.request("GET", receiver_items)["data"] == before
        time.sleep(max(0, first["expires_at_unix_seconds"] - time.time() + 1))
        result = json.loads(subprocess.check_output(resume, cwd=root, env=receiver_env, timeout=90))
        assert result["message_id"] == first["message_id"]
        assert result["receiver_output_item_id"] == first["receiver_output_item_id"]
        assert result["receiver_answer"].strip() == proof
        # Emulate an exit after the broker commits completion, before the worker saves its result.
        state = json.loads(checkpoint.read_text())
        # A later directed task must remain untouched when retrying this broadcast.
        mailbox_url = mailbox + "/v1alpha1/swarms/demo"
        followup = API(mailbox_url, sender).request(
            "POST", "/messages", {"recipient": "worker-b", "content": "next task"}, key="followup",
        )
        del state["settled"]
        save_checkpoint(checkpoint, state)
        assert json.loads(subprocess.check_output(resume, cwd=root, env=receiver_env, timeout=90)) == result
        assert result["producer_conversation_id"] != result["receiver_conversation_id"]
        history = gateway_api.request("GET", receiver_items)["data"]
        items = [item for item in history if item["type"] == "function_call_output"]
        assert [item["id"] for item in items] == [result["receiver_output_item_id"]]
        calls = [item["call_id"] for item in history if item["type"] == "function_call"]
        assert calls == [items[0]["call_id"]]
        assert json.loads(items[0]["output"])["file_id"] == result["file_id"]
        answers = [item for item in history if item.get("role") == "assistant"]
        assert [item["id"] for item in answers] == [result["receiver_answer_item_id"]]
        review = API(mailbox + "/v1alpha1/swarms/demo", reviewer)
        timeline = review.request("GET", "/events")["data"]
        assert [event["kind"] for event in timeline if event["message_id"] == result["message_id"]] == [
            "message_queued", "delivery_claimed", "delivery_claimed", "delivery_completed",
        ]
        assert [event["kind"] for event in timeline if event["message_id"] == followup["id"]] == ["message_queued"]
        print("PASS: denied access, restart, one output, verified answer, one settlement, follow-up still queued")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gateway_binary", type=Path)
    parser.add_argument("mailbox_binary", type=Path)
    args = parser.parse_args()
    smoke(str(args.gateway_binary.resolve()), str(args.mailbox_binary.resolve()))
