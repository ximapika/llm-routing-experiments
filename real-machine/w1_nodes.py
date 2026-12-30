"""Read the current DLC node inventory without launching workers."""
import argparse
import ipaddress
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys


ROLES = ("master-0", *(f"worker-{i}" for i in range(11)))

def target(job_id=None, cidr=None):
    job_id = job_id or os.environ.get("W1_DLC_JOB_ID")
    cidr = cidr or os.environ.get("W1_VPC_CIDR")
    if not job_id or not re.fullmatch(r"dlc[a-zA-Z0-9-]+", job_id):
        raise ValueError("Set a valid DLC job ID with --job-id or W1_DLC_JOB_ID")
    if not cidr:
        raise ValueError("Set the IPv4 CIDR with --vpc-cidr or W1_VPC_CIDR")
    return job_id, ipaddress.IPv4Network(cidr)


def vpc_address(values, role, network):
    addresses = set()
    for value in values:
        if not value:
            continue
        ip = ipaddress.ip_address(value)
        if ip in network and ip not in (network.network_address, network.broadcast_address):
            addresses.add(str(ip))
    if len(addresses) != 1:
        raise ValueError(f"{role} 需要恰好一个 {network} 地址，当前有 {len(addresses)} 个")
    return addresses.pop()


def inventory(doc, job_id, network):
    if doc.get("JobId") != job_id or doc.get("Status") != "Running":
        raise ValueError(f"仅接受运行中的任务 {job_id}")
    nodes = {}
    for pod in doc.get("Pods") or []:
        name = pod["PodId"]
        role = name.removeprefix(job_id + "-")
        if role not in ROLES or role in nodes:
            raise ValueError(f"节点编号不符或重复 {name}")
        if (pod.get("Status") != "Running" or pod.get("GmtFinishTime")
                or pod.get("SubStatus") == "Evicted"):
            raise ValueError(f"{name} 尚未就绪")
        ips = [nic.get("Ip") for nic in pod.get("PodIps") or []]
        nodes[role] = vpc_address([pod.get("Ip"), *ips], role, network)
    missing = [name for name in ROLES if name not in nodes]
    if missing:
        raise ValueError("缺少节点 " + ", ".join(missing))
    if len(set(nodes.values())) != len(ROLES):
        raise ValueError("不同节点的 VPC 地址重复")
    return {role: nodes[role] for role in ROLES}


def local_node(job_id, network):
    name = socket.gethostname()
    if name not in {f"{job_id}-{role}" for role in ROLES}:
        raise ValueError("当前主机不属于指定的 DLC 任务")
    ips = subprocess.check_output(["hostname", "-I"], text=True).split()
    return f"{name} {vpc_address(ips, name, network)}"


def sdk_job(job_id):
    """Keep the DSW identity and the raw response on the jump host."""
    config = json.loads((Path.home() / ".aliyun/config.json").read_text())
    profile = next((p for p in config["profiles"] if p["name"] == config["current"]), {})
    region = profile.get("region_id", "")
    if (profile.get("mode") != "CredentialsURI" or not profile.get("credentials_uri")
            or not isinstance(region, str) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)+", region)):
        raise ValueError("需要具备有效地域配置的 DSW CredentialsURI 配置")
    try:
        from alibabacloud_credentials.client import Client as Credential
        from alibabacloud_credentials.models import Config as CredentialConfig
        from alibabacloud_tea_openapi import models
        from alibabacloud_tea_openapi.client import Client
        from alibabacloud_tea_util.models import RuntimeOptions

        credential = Credential(CredentialConfig(type="credentials_uri",
                                                 credentials_uri=profile["credentials_uri"]))
        client = Client(models.Config(credential=credential, region_id=region,
                                       endpoint=f"pai-dlc-vpc.{region}.aliyuncs.com"))
        params = models.Params(action="GetJob", version="2020-12-03", protocol="HTTPS",
                               method="GET", pathname=f"/api/v1/jobs/{job_id}", auth_type="AK",
                               style="ROA", req_body_type="json", body_type="json")
        req = models.OpenApiRequest(query={"NeedDetail": "true"})
        runtime = RuntimeOptions(read_timeout=10000, connect_timeout=4500, autoretry=False)
        return client.call_api(params, req, runtime)["body"]
    except Exception as exc:
        # SDK exceptions can contain the credential provider URI or response body.
        raise ValueError(f"GetJob 调用失败（{type(exc).__name__}）") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-id")
    parser.add_argument("--vpc-cidr")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--region", help="DLC 所在地域，使用当前已授权的 aliyun CLI 配置")
    mode.add_argument("--sdk", action="store_true", help="使用跳板机现有的 Python SDK 和 DSW 身份")
    mode.add_argument("--stdin", action="store_true", help="从标准输入读取 GetJob JSON")
    mode.add_argument("--local", action="store_true", help="在容器启动日志中打印本机地址")
    args = parser.parse_args()
    try:
        job_id, network = target(args.job_id, args.vpc_cidr)
        if args.local:
            print(local_node(job_id, network))
            return
        if args.stdin:
            doc = json.load(sys.stdin)
        elif args.sdk:
            doc = sdk_job(job_id)
        else:
            raw = subprocess.check_output(
                ["aliyun", "pai-dlc", "GET", f"/api/v1/jobs/{job_id}",
                 "--region", args.region, "--NeedDetail", "true"], timeout=30)
            doc = json.loads(raw)
        nodes = inventory(doc, job_id, network)
    except (ValueError, KeyError, TypeError, AttributeError, OSError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"无法确认当前地址，未生成清单。{exc}\n")
    print("| 节点 | 内网 IP |\n|---|---|")
    for name, address in nodes.items():
        print(f"| {name} | {address} |")


if __name__ == "__main__":
    main()
