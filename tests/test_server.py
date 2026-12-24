"""Security tests for the local web server.

The server runs on an ephemeral loopback port and `debate.converse` is replaced
by a fake generator, so no provider is contacted and no API key is read.
"""

import http.client
import json
import threading
import unittest
from unittest import mock

import server


def fake_converse(calls):
    def converse(args):
        calls.append(args)
        yield {"type": "meta", "mode": args.mode, "agents": [], "rounds": args.rounds}
        yield {"type": "turn", "speaker": "Ada", "text": "hello"}
    return converse


class ServerTestCase(unittest.TestCase):
    def setUp(self):
        self.calls = []
        patcher = mock.patch.object(server.debate, "converse", fake_converse(self.calls))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.httpd = server.make_server("127.0.0.1", 0)
        self.port = self.httpd.server_address[1]
        thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        self.addCleanup(self._stop)

    def _stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def request(self, method, path, host="default", origin=None, body=None,
                content_type=None):
        if host == "default":
            host = f"127.0.0.1:{self.port}"
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.putrequest(method, path, skip_host=True)
            if host is not None:
                conn.putheader("Host", host)
            if origin is not None:
                conn.putheader("Origin", origin)
            data = None
            if body is not None:
                data = body if isinstance(body, bytes) else json.dumps(body).encode()
                conn.putheader("Content-Length", str(len(data)))
            if content_type:
                conn.putheader("Content-Type", content_type)
            conn.endheaders(data)
            resp = conn.getresponse()
            return resp.status, dict(resp.getheaders()), resp.read()
        finally:
            conn.close()

    def origin(self, name="127.0.0.1"):
        return f"http://{name}:{self.port}"

    def post_run(self, body=None, **kw):
        kw.setdefault("origin", self.origin())
        kw.setdefault("content_type", "application/json")
        return self.request("POST", "/api/stream",
                            body={"topic": "tabs or spaces"} if body is None else body, **kw)


class HostCheck(ServerTestCase):
    def test_foreign_host_rejected_on_every_route(self):
        for path in ("/", "/api/history", "/api/history/x", "/api/config"):
            status, _, _ = self.request("GET", path, host="evil.example.com")
            self.assertEqual(status, 403, path)

    def test_foreign_host_with_our_port_rejected(self):
        status, _, _ = self.request("GET", "/api/history", host=f"evil.example.com:{self.port}")
        self.assertEqual(status, 403)

    def test_rebound_host_cannot_start_a_run(self):
        status, _, _ = self.post_run(host=f"evil.example.com:{self.port}",
                                     origin=f"http://evil.example.com:{self.port}")
        self.assertEqual(status, 403)
        self.assertEqual(self.calls, [])

    def test_wrong_port_rejected(self):
        status, _, _ = self.request("GET", "/api/history", host="127.0.0.1:1")
        self.assertEqual(status, 403)

    def test_missing_port_rejected(self):
        status, _, _ = self.request("GET", "/api/history", host="127.0.0.1")
        self.assertEqual(status, 403)

    def test_loopback_names_accepted(self):
        for name in ("127.0.0.1", "localhost", "[::1]", "LOCALHOST"):
            status, _, _ = self.request("GET", "/api/history", host=f"{name}:{self.port}")
            self.assertEqual(status, 200, name)

    def test_head_checks_host(self):
        status, _, _ = self.request("HEAD", "/", host="evil.example.com")
        self.assertEqual(status, 403)


class OriginCheck(ServerTestCase):
    def test_foreign_origin_rejected_on_reads(self):
        status, _, _ = self.request("GET", "/api/history", origin="http://evil.example.com")
        self.assertEqual(status, 403)

    def test_foreign_origin_cannot_start_a_run(self):
        status, _, _ = self.post_run(origin="http://evil.example.com")
        self.assertEqual(status, 403)
        self.assertEqual(self.calls, [])

    def test_null_origin_cannot_start_a_run(self):
        status, _, _ = self.post_run(origin="null")
        self.assertEqual(status, 403)
        self.assertEqual(self.calls, [])

    def test_missing_origin_cannot_start_a_run(self):
        status, _, _ = self.request("POST", "/api/stream", body={"topic": "x"},
                                    content_type="application/json")
        self.assertEqual(status, 403)
        self.assertEqual(self.calls, [])

    def test_preflight_is_not_granted(self):
        status, headers, _ = self.request("OPTIONS", "/api/stream",
                                          origin="http://evil.example.com")
        self.assertIn(status, (403, 405))
        self.assertNotIn("Access-Control-Allow-Origin", headers)


class RunTrigger(ServerTestCase):
    def test_get_does_not_start_a_run(self):
        status, headers, _ = self.request("GET", "/api/stream?topic=x")
        self.assertEqual(status, 405)
        self.assertEqual(headers.get("Allow"), "POST")
        self.assertEqual(self.calls, [])

    def test_form_style_post_rejected(self):
        for ctype in ("text/plain", "application/x-www-form-urlencoded", None):
            status, _, _ = self.post_run(content_type=ctype)
            self.assertEqual(status, 415, ctype)
        self.assertEqual(self.calls, [])

    def test_bad_json_and_missing_topic(self):
        status, _, _ = self.post_run(body=b"{nope")
        self.assertEqual(status, 400)
        status, _, _ = self.post_run(body=[1, 2])
        self.assertEqual(status, 400)
        status, _, _ = self.post_run(body={"topic": "   "})
        self.assertEqual(status, 400)
        self.assertEqual(self.calls, [])

    def test_oversized_body_rejected(self):
        status, _, _ = self.post_run(body=b'{"topic": "' + b"a" * 100_000 + b'"}')
        self.assertEqual(status, 413)
        self.assertEqual(self.calls, [])

    def test_same_origin_run_reaches_the_handler(self):
        status, headers, body = self.post_run(body={
            "topic": "  tabs or spaces  ", "mode": "council", "rounds": "99",
            "no_fallback": "1", "temperature": "0.3",
        })
        self.assertEqual(status, 200)
        self.assertTrue(headers["Content-Type"].startswith("text/event-stream"))
        events = [json.loads(line[6:]) for line in body.decode().split("\n\n")
                  if line.startswith("data: ")]
        self.assertEqual([e["type"] for e in events], ["meta", "turn", "done"])
        self.assertEqual(len(self.calls), 1)
        args = self.calls[0]
        self.assertEqual(args.topic, "tabs or spaces")
        self.assertEqual(args.mode, "council")
        self.assertTrue(args.no_fallback)
        self.assertEqual(args.temperature, 0.3)
        self.assertLessEqual(args.rounds, server.debate.MAX_COUNCIL_ROUNDS)

    def test_localhost_origin_also_accepted(self):
        status, _, _ = self.post_run(host=f"localhost:{self.port}",
                                     origin=self.origin("localhost"))
        self.assertEqual(status, 200)
        self.assertEqual(len(self.calls), 1)


class ReadRoutes(ServerTestCase):
    def test_history_list_works_for_the_page(self):
        status, _, body = self.request("GET", "/api/history", origin=self.origin())
        self.assertEqual(status, 200)
        self.assertIsInstance(json.loads(body), list)

    def test_index_served(self):
        status, _, body = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b"Counterpoint", body)


if __name__ == "__main__":
    unittest.main()
