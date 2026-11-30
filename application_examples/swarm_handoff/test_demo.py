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

from demo import API


class ModelFixture(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/v1/responses":
            self.send_error(404)
            return
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        choice = request["tool_choice"]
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
        identifier = uuid4().hex
        response = json.dumps({
            "id": f"resp_{identifier}", "object": "response", "created_at": 1, "status": "completed",
            "model": request["model"], "output": [{
                "type": "function_call", "id": f"fc_{identifier}", "call_id": f"call_{identifier}",
                "name": name, "arguments": json.dumps(args), "status": "completed",
            }],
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
        result = json.loads(subprocess.check_output([
            sys.executable, str(Path(__file__).with_name("demo.py").resolve()),
            "--gateway", gateway, "--mailbox", mailbox, "--model", "fixture", "--replay-after-append",
        ], cwd=root, env=env, timeout=90))
        assert result["producer_conversation_id"] != result["receiver_conversation_id"]
        response = API(gateway).request("GET", f"/conversations/{result['receiver_conversation_id']}/items")
        items = [item for item in response["data"] if item["type"] == "function_call_output"]
        assert [item["id"] for item in items] == [result["receiver_output_item_id"]]
        calls = [item["call_id"] for item in response["data"] if item["type"] == "function_call"]
        assert calls == [items[0]["call_id"]]
        assert json.loads(items[0]["output"])["file_id"] == result["file_id"]
        review = API(mailbox + "/v1alpha1/swarms/demo", reviewer)
        timeline = review.request("GET", "/events")["data"]
        assert [event["kind"] for event in timeline if event["message_id"] == result["message_id"]] == [
            "message_queued", "delivery_claimed", "delivery_claimed", "delivery_completed",
        ]
        print("PASS: two Conversations, indexed artifact, redelivery, one history output, one settlement")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gateway_binary", type=Path)
    parser.add_argument("mailbox_binary", type=Path)
    args = parser.parse_args()
    smoke(str(args.gateway_binary.resolve()), str(args.mailbox_binary.resolve()))
