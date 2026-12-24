#!/usr/bin/env python3
"""Run a two-agent artifact handoff against a local gateway and the alpha mailbox."""

import argparse
import ipaddress
import json
import os
from pathlib import Path
import random
import re
import sys
from tempfile import NamedTemporaryFile
import time
from urllib.error import HTTPError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from uuid import uuid4


class NoRedirect(HTTPRedirectHandler):
    """Keep both gateway and mailbox credentials on their configured origins."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


HTTP = build_opener(ProxyHandler({}), NoRedirect())


def segment(value):
    return quote(value, safe="")


def save_checkpoint(path, checkpoint, *, create=False):
    with NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(checkpoint, handle)
            handle.flush()
            os.fsync(handle.fileno())
            if create:
                os.link(temporary, path)
            else:
                temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


class RequestError(RuntimeError):
    def __init__(self, method, path, status):
        self.status = status
        super().__init__(f"{method} {path.split('?')[0]} returned HTTP {status}")


class API:
    def __init__(self, base, token=None):
        parsed = urlsplit(base)
        if (
            parsed.scheme != "http"
            or not parsed.hostname
            or not ipaddress.ip_address(parsed.hostname).is_loopback
            or parsed.username is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("provide a local http:// loopback IP URL")
        self.base = base.rstrip("/")
        self.token = token

    def request(self, method, path, payload=None, *, key=None, media_type="application/json"):
        headers = {}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if key:
            headers["Idempotency-Key"] = key
        if payload is not None:
            headers["Content-Type"] = media_type
            if not isinstance(payload, bytes):
                payload = json.dumps(payload).encode()
        request = Request(self.base + path, data=payload, headers=headers, method=method)
        try:
            with HTTP.open(request, timeout=60) as response:
                return None if response.status == 204 else json.load(response)
        except HTTPError as error:
            error.close()
            raise RequestError(method, path, error.code) from None


class Conversation:
    def __init__(self, api, model, worker, *, conversation_id=None):
        self.api = api
        self.model = model
        if conversation_id is None:
            conversation_id = api.request("POST", "/conversations", {"metadata": {"worker": worker}})["id"]
        self.id = conversation_id
        self.items = f"/conversations/{segment(self.id)}/items"

    def call(self, name, description, prompt, expected):
        result = self.api.request(
            "POST",
            "/responses",
            {
                "model": self.model,
                "conversation": self.id,
                "input": prompt,
                "tools": [{
                    "type": "function",
                    "name": name,
                    "description": description,
                    "parameters": {
                        "type": "object",
                        "properties": {key: {"type": "string"} for key in expected},
                        "required": list(expected),
                        "additionalProperties": False,
                    },
                }],
                "tool_choice": {"type": "function", "name": name},
                "parallel_tool_calls": False,
            },
        )
        calls = [item for item in result["output"] if item["type"] == "function_call"]
        if len(calls) != 1 or calls[0]["name"] != name or json.loads(calls[0]["arguments"]) != expected:
            raise RuntimeError(f"expected exactly one {name} call for this fixture")
        return calls[0]

    def append_output(self, call_id, result):
        return self.api.request(
            "POST", self.items,
            {"items": [{"type": "function_call_output", "call_id": call_id, "output": json.dumps(result)}]},
        )

    def history(self):
        query = {"limit": 20, "order": "desc"}
        while True:
            page = self.api.request("GET", f"{self.items}?{urlencode(query)}")
            yield from page["data"]
            if not page["has_more"]:
                break
            query["after"] = page["last_id"]

    def find_output(self, correlation, call_id):
        matches = []
        for item in self.history():
            if item["type"] != "function_call_output" or item["call_id"] != call_id:
                continue
            try:
                result = json.loads(item["output"])
            except (json.JSONDecodeError, TypeError):
                continue
            if isinstance(result, dict) and result.get("swarm_delivery") == correlation:
                matches.append(item)
        if len(matches) > 1:
            raise RuntimeError("multiple history items for the same swarm delivery")
        return matches[0] if matches else None

    def finish(self, proof):
        existing = [item for item in self.history() if assistant_text(item).strip() == proof]
        if len(existing) > 1:
            raise RuntimeError("multiple receiver answers for the same artifact")
        if existing:
            return existing[0]
        result = self.api.request("POST", "/responses", {
            "model": self.model,
            "conversation": self.id,
            "input": "Read the retrieved passage in your pull_artifact function call output. "
                     "Return only the 32 lowercase hexadecimal characters that follow 'proof:' in the passage. "
                     "Do not add quotes, Markdown, or any other text.",
            "tool_choice": "none",
            "temperature": 0,
            "max_output_tokens": 512,
        })
        answers = [item for item in result["output"] if assistant_text(item).strip() == proof]
        if result["status"] != "completed" or len(answers) != 1:
            raise RuntimeError("receiver model did not return the proof from the artifact")
        return answers[0]


def assistant_text(item):
    if item["type"] == "message" and item["role"] == "assistant":
        return "".join(part["text"] for part in item["content"] if part["type"] == "output_text")
    return ""


def upload(api, keyword, proof):
    boundary = uuid4().hex
    multipart = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nassistants\r\n"
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"handoff.md\"\r\n"
        f"Content-Type: text/markdown\r\n\r\n{keyword} proof: {proof}\r\n--{boundary}--\r\n"
    ).encode()
    file_id = api.request("POST", "/files", multipart, media_type=f"multipart/form-data; boundary={boundary}")["id"]
    store_id = api.request("POST", "/vector_stores", {"name": "Swarm handoff example"})["id"]
    attachment = api.request("POST", f"/vector_stores/{segment(store_id)}/files", {"file_id": file_id})
    if attachment["status"] != "completed":
        raise RuntimeError("file was not fully indexed")
    return {"file_id": file_id, "vector_store_id": store_id}


def retrieve(api, reference, keyword):
    store = segment(reference["vector_store_id"])
    # A broadcast can temporarily exhaust the gateway's file search permits.
    # Retry just this read, with jitter so the receivers do not retry in lockstep.
    retries = 5
    for attempt in range(retries + 1):
        try:
            results = api.request("POST", f"/vector_stores/{store}/search", {"query": keyword, "search_mode": "keyword"})
            break
        except RequestError as error:
            if error.status != 503 or attempt == retries:
                raise
            time.sleep(random.uniform(0.025, 0.05) * 2**attempt)
    for result in results["data"]:
        if result["file_id"] == reference["file_id"]:
            for content in result["content"]:
                if content["type"] == "text" and keyword in content["text"]:
                    return content["text"]
    raise RuntimeError("referenced text is unavailable")


def publish(sender, worker, reference, key):
    prompt = "Call broadcast_artifact with these exact IDs: " + json.dumps(reference)
    call = worker.call("broadcast_artifact", "Publish references to an indexed artifact.", prompt, reference)
    receipt = sender.request(
        "POST", "/broadcasts", {"content": json.dumps(json.loads(call["arguments"]), sort_keys=True)}, key=key
    )
    worker.append_output(call["call_id"], {"broadcast_id": receipt["id"]})
    return receipt


def record(worker, message, checkpoint):
    marker = {"swarm": checkpoint["swarm"], "message_id": message["id"], "conversation_id": worker.id}
    call_id = checkpoint["receiver_call_id"]
    item = worker.find_output(marker, call_id)
    reference = json.loads(message["content"])
    if reference != checkpoint["reference"]:
        raise RuntimeError("delivery did not contain the published reference")
    if item is None:
        passage = retrieve(worker.api, reference, checkpoint["keyword"])
        result = {"swarm_delivery": marker, "file_id": reference["file_id"], "passage": passage}
    else:
        result = json.loads(item["output"])
    match = re.fullmatch(rf"{re.escape(checkpoint['keyword'])} proof: ([0-9a-f]{{32}})", result["passage"].strip())
    if result["file_id"] != reference["file_id"] or match is None:
        raise RuntimeError("function call output does not carry the referenced artifact proof")
    if item is None:
        item, = worker.append_output(call_id, result)["data"]
    return item, match[1]


def complete(receiver, delivery):
    message_id = delivery["message"]["id"]
    return receiver.request(
        "POST", f"/messages/{segment(message_id)}/complete", {"receipt": delivery["receipt"]}, key=message_id
    )


def prepare(gateway, sender, model, swarm, mailbox):
    keyword, proof = "swarm" + uuid4().hex, uuid4().hex
    producer = Conversation(gateway, model, "worker-a")
    reference = upload(gateway, keyword, proof)
    broadcast = publish(sender, producer, reference, keyword)
    return {
        "broadcast_id": broadcast["id"],
        "producer_conversation_id": producer.id,
        "reference": reference,
        "keyword": keyword,
        "model": model,
        "swarm": swarm,
        "gateway": gateway.base,
        "mailbox": mailbox,
    }


def claim(receiver, checkpoint):
    query = urlencode({"expected_broadcast_id": checkpoint["broadcast_id"]})
    delivery = receiver.request("POST", f"/deliveries/claim?{query}", {})
    if delivery is None:
        raise RuntimeError("no delivery for the receiver")
    if delivery["message"].get("broadcast_id") != checkpoint["broadcast_id"]:
        raise RuntimeError("receiver queue contains an unexpected broadcast")
    return delivery


def receive(gateway, receiver, checkpoint, *, path=None, stop_after_append=False):
    if "settled" in checkpoint:
        return checkpoint["settled"]
    worker = Conversation(
        gateway, checkpoint["model"], os.environ.get("SWARM_DEMO_RECEIVER_ID", "worker-b"),
        conversation_id=checkpoint.get("receiver_conversation_id"),
    )
    if "receiver_call_id" not in checkpoint:
        arguments = {"keyword": checkpoint["keyword"]}
        call = worker.call(
            "pull_artifact", "Claim the pending artifact reference and search for this keyword.",
            "Call pull_artifact with these exact arguments: " + json.dumps(arguments), arguments,
        )
        checkpoint.update(receiver_conversation_id=worker.id, receiver_call_id=call["call_id"])
        if path is not None:
            save_checkpoint(path, checkpoint)
    # A saved receipt can refer to an already settled message. Claiming first
    # would lease the next task and break recovery of the original completion.
    delivery = checkpoint.get("delivery") or claim(receiver, checkpoint)
    item, proof = record(worker, delivery["message"], checkpoint)
    if stop_after_append:
        return {
            "message_id": delivery["message"]["id"],
            "receiver_output_item_id": item["id"],
            "expires_at_unix_seconds": delivery["expires_at_unix_seconds"],
        }
    answer = worker.finish(proof)
    if path is not None and "delivery" not in checkpoint:
        checkpoint["delivery"] = delivery
        save_checkpoint(path, checkpoint)
    try:
        settlement = complete(receiver, delivery)
    except RequestError as error:
        if error.status != 409:
            raise
        # Inference or a restart can outlast a lease. Retry only the same message.
        renewed = claim(receiver, checkpoint)
        if renewed["message"]["id"] != delivery["message"]["id"] or renewed["receipt"] == delivery["receipt"]:
            raise
        delivery = renewed
        if path is not None:
            checkpoint["delivery"] = delivery
            save_checkpoint(path, checkpoint)
        settlement = complete(receiver, delivery)
    if complete(receiver, delivery) != settlement:
        raise RuntimeError("completion replay is inconsistent")
    result = {
        "broadcast_id": checkpoint["broadcast_id"],
        **settlement,
        "producer_conversation_id": checkpoint["producer_conversation_id"],
        "receiver_conversation_id": worker.id,
        "receiver_output_item_id": item["id"],
        "receiver_answer_item_id": answer["id"],
        "receiver_answer": assistant_text(answer),
        **checkpoint["reference"],
    }
    if path is not None:
        checkpoint["settled"] = result
        save_checkpoint(path, checkpoint)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gateway", default="http://127.0.0.1:3000/v1")
    parser.add_argument("--mailbox", default="http://127.0.0.1:8089")
    parser.add_argument("--swarm", default="demo")
    parser.add_argument("--model")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", type=Path, metavar="CHECKPOINT", help="publish once and save receiver state")
    mode.add_argument("--receive", type=Path, metavar="CHECKPOINT", help="receive or resume from saved state")
    mode.add_argument("--replay-after-append", action="store_true", help="wait for one lease expiry and recover in place")
    parser.add_argument("--stop-after-append", action="store_true", help="exit after the function call output commits")
    args = parser.parse_args()
    if args.stop_after_append and not args.receive:
        parser.error("--stop-after-append requires --receive")
    if not args.prepare and not os.environ.get("SWARM_DEMO_RECEIVER_TOKEN", "").strip():
        parser.error("SWARM_DEMO_RECEIVER_TOKEN is required to receive a handoff")
    if args.receive:
        checkpoint = json.loads(args.receive.read_text(encoding="utf-8"))
        if not isinstance(checkpoint, dict):
            parser.error("expected a JSON object in the receiver checkpoint")
        gateway = API(checkpoint["gateway"], os.environ.get("SWARM_DEMO_GATEWAY_TOKEN"))
        receiver = API(checkpoint["mailbox"], os.environ["SWARM_DEMO_RECEIVER_TOKEN"])
        result = receive(gateway, receiver, checkpoint, path=args.receive, stop_after_append=args.stop_after_append)
        print(json.dumps(result, indent=2))
        return

    if not args.model:
        parser.error("provide --model to start a new handoff")
    if args.prepare and args.prepare.exists():
        parser.error("checkpoint already exists")
    if not os.environ.get("SWARM_DEMO_SENDER_TOKEN", "").strip():
        parser.error("SWARM_DEMO_SENDER_TOKEN is required to publish a handoff")
    gateway = API(args.gateway, os.environ.get("SWARM_DEMO_GATEWAY_TOKEN"))
    mailbox = f"{args.mailbox.rstrip('/')}/v1alpha1/swarms/{segment(args.swarm)}"
    sender = API(mailbox, os.environ["SWARM_DEMO_SENDER_TOKEN"])
    checkpoint = prepare(gateway, sender, args.model, args.swarm, mailbox)
    if args.prepare:
        save_checkpoint(args.prepare, checkpoint, create=True)
        print(json.dumps({"broadcast_id": checkpoint["broadcast_id"], "checkpoint": str(args.prepare)}, indent=2))
        return
    receiver = API(mailbox, os.environ["SWARM_DEMO_RECEIVER_TOKEN"])
    if args.replay_after_append:
        first = receive(gateway, receiver, checkpoint, stop_after_append=True)
        time.sleep(max(0, first["expires_at_unix_seconds"] - time.time() + 1))
    print(json.dumps(receive(gateway, receiver, checkpoint), indent=2))


if __name__ == "__main__":
    try:
        main()
    except KeyError as error:
        sys.exit(f"Missing required setting or field: {error.args[0]}")
    except (RuntimeError, ValueError, OSError) as error:
        sys.exit(f"Swarm handoff failed: {error}")
