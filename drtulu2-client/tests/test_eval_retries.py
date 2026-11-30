import asyncio
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

from drtulu2.eval import generate
from drtulu2.eval.evaluation_records import usable_generation


class QuestionRetryTest(IsolatedAsyncioTestCase):
    async def test_rollout_failures_are_retried_without_cancelling_peers(self):
        attempts = Counter()
        final_failure = asyncio.Event()
        saved = []

        async def run(client, checkpoint, policy, task_idx):
            attempts[task_idx] += 1
            # The third question finishes only after the first exhausts its retries.
            if task_idx == 2:
                await asyncio.wait_for(final_failure.wait(), timeout=10)
            fails = task_idx == 0 or (task_idx == 1 and attempts[1] == 1)
            trace = Mock(ok=not fails, info={"tool_outcomes": {"search": {"service_failures": 1}}})
            trace.record_error.side_effect = lambda error: setattr(trace, "ok", False)
            trace.question = task_idx
            return [trace]

        def write(config, attempt_id, trace, seen):
            saved.append((trace.question, trace.ok))
            if trace.question == 0 and attempts[0] == 3:
                final_failure.set()

        env = SimpleNamespace(run=run, start=AsyncMock(), shutdown=Mock(),
                              _env_server_process=None, examples=[{"task_idx": i} for i in range(3)])
        config = dict(benchmark="browsecomp", count=3, environment={}, sampling={}, model_url="http://localhost",
                      renderer=None, checkpoint="test", execution={"client_pool_size": 1}, state=str(Path.cwd()),
                      step=0, run_id="test", concurrency=3)
        with patch.object(generate, "EvalEnv", return_value=env), patch.object(generate, "EvalSourceConfig"), \
             patch.object(generate, "TrainClientConfig"), patch.object(generate, "EvalRunInfo"), \
             patch.object(generate, "write_trajectory", side_effect=write):
            with self.assertRaisesRegex(RuntimeError, "three times for question 0"):
                await generate.generate(config)
        self.assertEqual(attempts, {0: 3, 1: 2, 2: 1})
        self.assertCountEqual(saved, [(0, False)] * 3 + [(1, False), (1, True), (2, True)])
        env.shutdown.assert_called_once()

    def test_completed_answer_with_failed_search_is_gradable(self):
        payload = {"ok": True, "info": {"tool_outcomes": {"search": {"service_failures": 1}}},
                   "nodes": [{"message": {"role": "tool", "content": "Search request failed: connection refused"}}]}
        self.assertTrue(usable_generation(payload))
        self.assertFalse(usable_generation({**payload, "ok": False}))
