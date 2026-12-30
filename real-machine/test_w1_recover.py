"""Exercise recovery decisions without talking to cloud or GPU nodes."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import w1_recover as recovery
from test_w1_nodes import JOB_ID, NETWORK, job


def instances(seq):
    doc = job()
    for i, pod in enumerate(doc["Pods"]):
        pod.update(PodUid=f"{seq}-{i}", GmtStartTime=f"2000-01-01T0{seq}:00:00Z")
    return recovery.generation(doc, JOB_ID, NETWORK)


class Recovery(unittest.TestCase):
    def setUp(self):
        self.state = dict(job="w15b", nodes=instances(0), phase="running")
        self.current = instances(1)
        for name in ("record", "log", "read_nodes", "invoke", "fanout", "STOP"):
            p = patch.object(recovery, name)
            setattr(self, name, p.start())
            self.addCleanup(p.stop)
        self.record.side_effect = lambda state: setattr(self, "state", deepcopy(state))
        self.read_nodes.return_value = self.current
        self.invoke.return_value = "OK"

    def test_no_duplicate_or_partial_restart(self):
        partial = deepcopy(self.current)
        partial["worker-1"] = self.state["nodes"]["worker-1"]
        changed_ip = instances(0)
        changed_ip["master-0"]["ip"] = "192.0.2.250"
        for roster in (instances(0), partial, changed_ip):
            recovery.reconcile(self.state, roster)
        self.fanout.assert_not_called()
        self.invoke.assert_not_called()
        self.record.assert_not_called()

    def test_require_confirmed_generation(self):
        self.read_nodes.return_value = instances(2)
        with self.assertRaises(RuntimeError):
            recovery.reconcile(self.state, self.current)
        self.fanout.assert_called_once()
        self.record.assert_not_called()
        self.invoke.assert_not_called()

    def test_failed_worker_ack_does_not_repeat_prepare(self):
        self.fanout.side_effect = [None, TimeoutError(), None]
        with self.assertRaises(TimeoutError):
            recovery.reconcile(self.state, self.current)
        self.assertEqual(self.state["phase"], "starting")
        recovery.reconcile(self.state, self.current)
        recovery.reconcile(self.state, self.current)
        self.assertEqual(self.state["phase"], "running")
        self.assertEqual(self.state["previous"], "w15b")
        self.invoke.assert_called_once()
        self.assertEqual([c.args[0] for c in self.fanout.call_args_list], ["check","start","start"])
        self.assertEqual(self.fanout.call_args_list[1], self.fanout.call_args_list[2])

    def test_failed_prepare_preserves_attempt(self):
        self.invoke.side_effect = [TimeoutError(), "OK"]
        with self.assertRaises(TimeoutError):
            recovery.reconcile(self.state, self.current)
        self.assertEqual(self.state["phase"], "preparing")
        recovery.reconcile(self.state, self.current)
        self.assertEqual(self.invoke.call_args_list[0], self.invoke.call_args_list[1])
        self.assertEqual(self.state["phase"], "running")

    def test_completed_job_does_not_launch_workers(self):
        self.invoke.return_value = "COMPLETE"
        recovery.reconcile(self.state, self.current)
        self.STOP.touch.assert_called_once()
        self.fanout.assert_called_once()
        self.assertEqual(self.fanout.call_args.args[0], "check")
