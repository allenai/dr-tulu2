from unittest import TestCase

from fastapi.testclient import TestClient

from drtulu2.services.terminal_app import create_terminal_app


class TerminalPipesTest(TestCase):
    def test_grep_patterns_and_pipeline_boundaries(self):
        with TestClient(create_terminal_app()) as client:
            for command, expected in [
                (r'grep -n -i "a\|b"', "1:A\n3:B"),
                (r"""grep -n -i 'a\|b'""", "1:A\n3:B"),
                (r'grep -n -i "a\|b" | head -n 1', "1:A"),
                (r'grep -F "a|b"', ""),
                (r'grep -n -i a\\\|b | head -n1', "1:A"),
                ('tail --lines=1', "B"),
                ('head -c1', "A"),
                ('tail --bytes=2', "B"),
            ]:
                with self.subTest(command=command):
                    response = client.post("/terminal", json={"command": command, "contents": "A\nskip\nB\n"})
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertEqual(response.json()["stdout"].rstrip("\n"), expected)
            for command in ("grep a|head", "head -n5 file", "tail --bytes=x", "grep a\x00b"):
                with self.subTest(command=command):
                    response = client.post("/terminal", json={"command": command, "contents": "a"})
                    self.assertEqual(response.status_code, 400)
