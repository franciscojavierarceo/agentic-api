#!/usr/bin/env python3
"""Run a two-agent artifact handoff against a local gateway and the alpha mailbox."""

import argparse
import ipaddress
import json
import os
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
            raise RuntimeError(f"{method} {path.split('?')[0]} returned HTTP {error.code}") from None


class Conversation:
    def __init__(self, api, model, worker):
        self.api = api
        self.model = model
        result = api.request("POST", "/conversations", {"metadata": {"worker": worker}})
        self.id = result["id"]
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

    def append_output(self, call, result):
        return self.api.request(
            "POST", self.items,
            {"items": [{"type": "function_call_output", "call_id": call["call_id"], "output": json.dumps(result)}]},
        )

    def find_output(self, correlation):
        matches = []
        query = {"limit": 20, "order": "desc"}
        while True:
            page = self.api.request("GET", f"{self.items}?{urlencode(query)}")
            for item in page["data"]:
                if item["type"] != "function_call_output" or not isinstance(item["output"], str):
                    continue
                try:
                    result = json.loads(item["output"])
                except json.JSONDecodeError:
                    continue
                if isinstance(result, dict) and result.get("swarm_delivery") == correlation:
                    matches.append(item)
            if not page["has_more"]:
                break
            query["after"] = page["last_id"]
        if len(matches) > 1:
            raise RuntimeError("multiple history items for the same swarm delivery")
        return matches[0] if matches else None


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
    results = api.request("POST", f"/vector_stores/{store}/search", {"query": keyword, "search_mode": "keyword"})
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
    worker.append_output(call, {"broadcast_id": receipt["id"]})
    return receipt


def record(receiver, worker, call, swarm, keyword):
    delivery = receiver.request("POST", "/deliveries/claim", {})
    if delivery is None:
        raise RuntimeError("no delivery for the receiver")
    message = delivery["message"]
    marker = {"swarm": swarm, "message_id": message["id"], "conversation_id": worker.id}
    item = worker.find_output(marker)
    if item is None:
        reference = json.loads(message["content"])
        passage = retrieve(worker.api, reference, keyword)
        result = {"swarm_delivery": marker, "file_id": reference["file_id"], "passage": passage}
        item, = worker.append_output(call, result)["data"]
    return delivery, item


def complete(receiver, delivery):
    message_id = delivery["message"]["id"]
    return receiver.request(
        "POST", f"/messages/{segment(message_id)}/complete", {"receipt": delivery["receipt"]}, key=message_id
    )


def run(gateway, sender, receiver, args):
    keyword, proof = "swarm" + uuid4().hex, uuid4().hex
    producer = Conversation(gateway, args.model, "worker-a")
    consumer = Conversation(gateway, args.model, "worker-b")
    reference = upload(gateway, keyword, proof)
    broadcast = publish(sender, producer, reference, keyword)
    call = consumer.call(
        "pull_artifact", "Claim the pending artifact reference and search for this keyword.",
        "Call pull_artifact with these exact arguments: " + json.dumps({"keyword": keyword}), {"keyword": keyword},
    )
    keyword = json.loads(call["arguments"])["keyword"]
    prior = None
    if args.replay_after_append:
        # Leave the first lease unacknowledged, emulating an exit after the append commits.
        prior, _ = record(receiver, consumer, call, args.swarm, keyword)
        time.sleep(max(0, prior["expires_at_unix_seconds"] - time.time() + 1))
    delivery, item = record(receiver, consumer, call, args.swarm, keyword)
    if prior is not None and (
        delivery["message"]["id"] != prior["message"]["id"] or delivery["receipt"] == prior["receipt"]
    ):
        raise RuntimeError("expected a fresh receipt for the same delivery")
    if delivery["message"]["broadcast_id"] != broadcast["id"] or proof not in json.loads(item["output"])["passage"]:
        raise RuntimeError("receiver did not retrieve the sender's artifact")
    settlement = complete(receiver, delivery)
    if complete(receiver, delivery) != settlement or receiver.request("POST", "/deliveries/claim", {}) is not None:
        raise RuntimeError("completion replay or receiver queue is inconsistent")
    return {
        "broadcast_id": broadcast["id"],
        **settlement,
        "producer_conversation_id": producer.id,
        "receiver_conversation_id": consumer.id,
        "receiver_output_item_id": item["id"],
        **reference,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gateway", default="http://127.0.0.1:3000/v1")
    parser.add_argument("--mailbox", default="http://127.0.0.1:8089")
    parser.add_argument("--swarm", default="demo")
    parser.add_argument("--model", required=True)
    parser.add_argument("--replay-after-append", action="store_true", help="wait for one lease expiry and recover")
    args = parser.parse_args()
    gateway = API(args.gateway, os.environ.get("SWARM_DEMO_GATEWAY_TOKEN"))
    mailbox = f"{args.mailbox.rstrip('/')}/v1alpha1/swarms/{segment(args.swarm)}"
    sender = API(mailbox, os.environ["SWARM_DEMO_SENDER_TOKEN"])
    receiver = API(mailbox, os.environ["SWARM_DEMO_RECEIVER_TOKEN"])
    print(json.dumps(run(gateway, sender, receiver, args), indent=2))


if __name__ == "__main__":
    main()
