"""Run actual image update/rollback and Compose healthchecks, without training."""
import json
import os
import subprocess
import time

from src.prepare import ROOT, sha256, write_json
from src.verify import check


def command(*args, env=None):
    result = subprocess.run(args, cwd=ROOT, env=env, text=True, capture_output=True, encoding="utf-8", errors="replace")
    with (ROOT / "results/docker.log").open("a", encoding="utf-8") as stream:
        stream.write("$ " + " ".join(args) + "\n" + result.stdout + result.stderr + "\n")
    result.check_returncode()
    return result.stdout.strip()


def wait_healthy(container):
    for _ in range(90):
        state = json.loads(command("docker", "inspect", container))[0]["State"]
        health = state.get("Health", {}).get("Status")
        if health == "healthy":
            return health
        if health == "unhealthy" or state["Status"] in ("exited", "dead"):
            raise RuntimeError(f"Container failed: {state}")
        time.sleep(1)
    raise TimeoutError("Container healthcheck timed out")


def main():
    (ROOT / "results").mkdir(exist_ok=True)
    command("docker", "info")
    before = {tag: sha256(ROOT / f"models/{tag}/pipeline.joblib") for tag in ("v1", "v2")}
    images = []
    for tag in ("v1", "v2"):
        command("docker", "build", "--build-arg", f"MODEL={tag}", "-t", f"sms-filter:{tag}", ".")
        image = json.loads(command("docker", "image", "inspect", f"sms-filter:{tag}"))[0]
        images.append({"tag": f"sms-filter:{tag}", "id": image["Id"], "size_bytes": image["Size"]})
    steps = []
    for phase, tag in (("initial", "v1"), ("update", "v2"), ("rollback", "v1")):
        command("docker", "run", "--detach", "--name", "sms-variant2-demo", "-p", "127.0.0.1:8000:8000", f"sms-filter:{tag}")
        try:
            health = wait_healthy("sms-variant2-demo")
            steps.append({"phase": phase, "container_health": health, **check("http://127.0.0.1:8000", tag)})
        finally:
            command("docker", "rm", "--force", "sms-variant2-demo")
    env = {**os.environ, "MODEL": "v2"}
    command("docker", "compose", "-p", "sms-variant2", "config", env=env)
    try:
        command("docker", "compose", "-p", "sms-variant2", "up", "--detach", "--wait", env=env)
        compose_ps = command("docker", "compose", "-p", "sms-variant2", "ps", "--format", "json", env=env)
        compose_check = check("http://127.0.0.1:8000", "v2")
        assert json.loads(compose_ps)["Health"] == "healthy"
    finally:
        command("docker", "compose", "-p", "sms-variant2", "down", env=env)
    after = {tag: sha256(ROOT / f"models/{tag}/pipeline.joblib") for tag in ("v1", "v2")}
    assert before == after
    write_json(ROOT / "results/deployment.json", {"status": "passed", "images": images, "steps": steps,
        "compose_ps": json.loads(compose_ps), "compose_check": compose_check, "model_hashes_unchanged": before == after})
    print("Docker v1 -> v2 -> v1 and Compose: all checks passed")


if __name__ == "__main__":
    main()
