"""Exercise DLC inventory changes with documentation-only IP addresses."""
from contextlib import redirect_stdout
from ipaddress import IPv4Network
import io
import json
import unittest
from unittest.mock import patch

import w1_nodes as nodes


JOB_ID = "dlc-test"
CIDR = "192.0.2.0/24"
NETWORK = IPv4Network(CIDR)


def job():
    pods = []
    for i, role in enumerate(nodes.ROLES):
        pods.append(dict(PodId=f"{JOB_ID}-{role}", Status="Running",
                         Ip=f"198.51.100.{i+1}",
                         PodIps=[dict(Ip=f"192.0.2.{100+i}"), dict(Ip="fe80::1")],
                         HistoryPods=[dict(Ip="192.0.2.222", Status="Running")]))
    return dict(JobId=JOB_ID, Status="Running", Pods=pods)


class TestW1Nodes(unittest.TestCase):
    def test_sdk_inventory_only(self):
        doc = job()
        doc["Pods"][2].update(Ip="203.0.113.212", PodIps=[
            dict(InterfaceName="eth0", Ip="198.51.100.64"),
            dict(InterfaceName="net0", Ip="192.0.2.215")])
        doc["UserCommand"] = "must not be printed"
        output = io.StringIO()
        with patch.object(nodes, "sdk_job", return_value=doc) as get, \
                patch("sys.argv", ["w1_nodes.py", "--sdk", "--job-id", JOB_ID, "--vpc-cidr", CIDR]), \
                redirect_stdout(output):
            nodes.main()
        get.assert_called_once_with(JOB_ID)
        self.assertIn("| worker-1 | 192.0.2.215 |", output.getvalue())
        self.assertNotIn(doc["UserCommand"], output.getvalue())
        self.assertEqual(len(output.getvalue().splitlines()), 14)

    def test_sdk_checks_active_profile(self):
        config = {"current": "active", "profiles": [
            dict(name="active", region_id="other", mode="CredentialsURI", credentials_uri="dummy")]}
        with patch.object(nodes.Path, "read_text", return_value=json.dumps(config)):
            with self.assertRaisesRegex(ValueError, "CredentialsURI"):
                nodes.sdk_job(JOB_ID)

    def test_requires_explicit_target(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(ValueError, "DLC job ID"):
                nodes.target()
            with self.assertRaisesRegex(ValueError, "CIDR"):
                nodes.target(JOB_ID)
        with patch.dict("os.environ", {"W1_DLC_JOB_ID": JOB_ID, "W1_VPC_CIDR": CIDR}):
            self.assertEqual(nodes.target(), (JOB_ID, NETWORK))

    def test_running_order_and_primary_ip(self):
        doc = job()
        doc["Pods"][0].update(Ip="192.0.2.200", PodIps=None)
        doc["Pods"].reverse()
        rows = nodes.inventory(doc, JOB_ID, NETWORK)
        self.assertEqual(tuple(rows), nodes.ROLES)
        self.assertEqual(rows["master-0"], "192.0.2.200")
        self.assertEqual(rows["worker-10"], "192.0.2.111")

    def test_fail_closed(self):
        for change in (dict(Status="Pending"), dict(SubStatus="Evicted"),
                       dict(GmtFinishTime="2000-01-01T00:01:00Z"),
                       dict(PodId="different-job-worker-1"), dict(PodId="master-0"),
                       dict(PodIps=[]), dict(Ip="192.0.2.250"),
                       dict(PodIps=[dict(Ip="192.0.2.255")])):
            with self.subTest(change=change):
                doc = job()
                doc["Pods"][2].update(change)
                with self.assertRaises(ValueError):
                    nodes.inventory(doc, JOB_ID, NETWORK)
        for change in (dict(JobId="other"), dict(Status="Restarting"), dict(Pods=job()["Pods"][:-1])):
            with self.assertRaises(ValueError):
                nodes.inventory(dict(job(), **change), JOB_ID, NETWORK)

    def test_print_local_vpc(self):
        name = JOB_ID + "-worker-1"
        with patch("socket.gethostname", return_value=name), patch(
                "subprocess.check_output", return_value="198.51.100.64 192.0.2.215"):
            self.assertEqual(nodes.local_node(JOB_ID, NETWORK), name + " 192.0.2.215")
            with self.assertRaises(ValueError):
                nodes.local_node("another-job", NETWORK)
