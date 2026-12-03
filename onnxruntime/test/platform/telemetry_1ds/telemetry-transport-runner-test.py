# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Regression tests for the isolated loopback collector."""

import importlib.util
import pathlib
import socket
import threading
import unittest.mock

spec = importlib.util.spec_from_file_location(
    "telemetry_transport_runner", pathlib.Path(__file__).with_name("telemetry-transport-test.py")
)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class CollectorTest(unittest.TestCase):
    def test_bind_does_not_resolve_hostname(self):
        with (
            unittest.mock.patch.object(socket, "getfqdn", side_effect=AssertionError("Unexpected DNS lookup")),
            runner.Collector("upload") as collector,
        ):
            self.assertEqual(collector.server_address[0], "127.0.0.1")
            self.assertEqual(collector.server_name, "127.0.0.1")
            self.assertGreater(collector.server_port, 0)
            self.assertEqual(collector.socket.getsockname(), collector.server_address)

    def test_close_drains_pending_handler(self):
        with runner.Collector("pending") as collector:
            serving = threading.Thread(target=collector.serve_forever, kwargs={"poll_interval": 0.01})
            closing = threading.Event()
            closed = threading.Event()

            def close():
                collector.shutdown()
                closing.set()
                collector.server_close()
                closed.set()

            closer = threading.Thread(target=close)
            serving.start()
            try:
                with socket.create_connection(collector.server_address, timeout=2) as connection:
                    connection.sendall(b"POST /collect HTTP/1.0\r\nContent-Length: 1\r\n\r\nx")
                    self.assertTrue(collector.received.wait(2), "Handler did not receive the request")
                    closer.start()
                    self.assertTrue(closing.wait(2), "Collector did not start closing")
                    self.assertFalse(closed.wait(0.1), "Collector closed with an active handler")
                    collector.release.set()
                    self.assertTrue(closed.wait(2), "Collector did not drain the released handler")
            finally:
                collector.release.set()
                collector.shutdown()
                serving.join()
                if closer.ident is not None:
                    closer.join()

    def test_close_bounds_an_incomplete_request(self):
        self.assertIsNotNone(runner.Handler.timeout)
        with (
            unittest.mock.patch.object(runner.Handler, "timeout", 0.25),
            runner.Collector("upload") as collector,
            socket.create_connection(collector.server_address, timeout=2) as connection,
        ):
            accepted = threading.Event()
            original = collector.finish_request

            def finish_request(*args):
                accepted.set()
                original(*args)

            with unittest.mock.patch.object(collector, "finish_request", side_effect=finish_request):
                serving = threading.Thread(target=collector.serve_forever, kwargs={"poll_interval": 0.01})
                closed = threading.Event()

                def close():
                    collector.shutdown()
                    collector.server_close()
                    closed.set()

                closer = threading.Thread(target=close)
                serving.start()
                try:
                    connection.sendall(b"POST /collect HTTP/1.0\r\n")
                    self.assertTrue(accepted.wait(2), "Collector did not accept the incomplete request")
                    closer.start()
                    self.assertEqual(connection.recv(1), b"", "Incomplete request was not closed")
                    self.assertTrue(closed.wait(2), "Incomplete request prevented collector shutdown")
                finally:
                    connection.close()
                    collector.shutdown()
                    serving.join()
                    if closer.ident is not None:
                        closer.join()


if __name__ == "__main__":
    unittest.main()
