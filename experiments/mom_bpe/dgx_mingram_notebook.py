"""CPU-only helpers for independently executed, commit-verified notebook stages."""
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path


def available_memory_bytes():
    reported = next(int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
                    if line.startswith("MemAvailable:"))
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        if line.startswith("0::"):
            path = Path("/sys/fs/cgroup") / line[3:].lstrip("/")
            groups = [path, *path.parents]
            for group in groups:
                limit = group / "memory.max"
                current = group / "memory.current"
                if limit.is_file() and current.is_file():
                    maximum = limit.read_text().strip()
                    if maximum != "max":
                        reported = min(reported, max(0, int(maximum) - int(current.read_text())))
    return reported


def prepare_stage(state, state_path):
    repo_dir = Path(state["REPO_DIR"])
    target = state["PINNED_COMMIT"]
    if not all(type(value) is bool for value in state["flags"].values()):
        raise ValueError("Notebook approvals must be explicit booleans")

    def git(*args):
        return subprocess.check_output(["git", "--no-replace-objects", "-C", str(repo_dir), *args])

    if git("rev-parse", "--verify", "HEAD").decode().strip() != target:
        raise RuntimeError("Git HEAD differs from the explicitly approved source")
    # Hash actual file bytes against the pinned tree. This also catches ignored index flags.
    for entry in git("ls-tree", "-r", "-z", target).split(b"\0"):
        if not entry:
            continue
        info, rel = entry.split(b"\t", 1)
        mode, kind, blob = info.split()
        path = repo_dir / os.fsdecode(rel)
        if kind != b"blob" or mode not in (b"100644", b"100755") or not path.resolve().is_relative_to(repo_dir.resolve()) or path.is_symlink() or not path.is_file():
            raise RuntimeError(f"Missing or unsafe tracked path: {os.fsdecode(rel)}")
        content = path.read_bytes()
        header = f"blob {len(content)}".encode() + b"\0"
        if hashlib.sha1(header + content).hexdigest().encode() != blob:
            raise RuntimeError(f"Tracked content does not match the approved Git tree: {os.fsdecode(rel)}")
    if git("ls-files", "--others", "-z", "--exclude-standard", "--", "mltok", "experiments", "scripts", "configs"):
        raise RuntimeError("Untracked files in executable source directories")

    if not Path(state["PY_BIN"]).is_file():
        raise FileNotFoundError("Approved DGX Python environment is absent")
    py = state["PY_BIN"]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1",
           "HF_HUB_DISABLE_XET": "1", "PYTHONPATH": str(repo_dir)}
    env.pop("PYTHONSTARTUP", None)

    def run(args, **kwargs):
        subprocess.run([py, "-P", *args[1:]], cwd=repo_dir, env=env, **kwargs)

    def require_resources(*, production_fit=False):
        resource_path = state_path.with_name("dgx-mingram-resources.json")
        resource = json.loads(resource_path.read_bytes())
        work = Path(state["WORK_ROOT"])
        volume = next(p for p in [work, *work.parents] if p.is_dir())
        memory = available_memory_bytes()
        free = shutil.disk_usage(volume).free
        if (resource["source"] != target or resource["work_root"] != str(work)
                or free < 10 * 2**30 or memory < 8 * 2**30):
            raise RuntimeError("Valid CPU, memory and storage readiness receipt required")
        if production_fit:
            for budget in (100, 300):
                name = f"dgx_profile_mingram_{budget}mb"
                profile = work.parent / f"profile-{budget}mb" / "runs" / name / "profile_receipt.json"
                report = json.loads(profile.read_bytes())
                peak = report["peak_rss_bytes"]
                if (report["config_name"] != name or report["fit_mode"] != "cold"
                        or not 0 < report["accepted_canonical_train_bytes"] <= budget * 10**6
                        or not 0 < peak < memory):
                    raise RuntimeError("Review both comparable cold CPU profiles before production fit")

    def hub_sets(mode):
        if mode == "disabled":
            return ["store=none", "sync.enabled=false"]
        if not state["HF_REPO"]:
            raise ValueError("An approved private Hub destination is required")
        spec = {"type": "hf_hub", "repo": state["HF_REPO"], "private": True,
                "read_only": mode == "restore", "prefix": state["HUB_PREFIX"]}
        return ["store=" + json.dumps(spec), "sync.enabled=true", "hub_access=" + mode,
                "sync.restore=" + ("true" if mode == "restore" else "false")]

    def clean_sets(config_path="configs/dgx_final_mingram.yaml"):
        import yaml
        config = yaml.safe_load((repo_dir / config_path).read_bytes())
        for f in config["filters"]:
            if f["type"] == "decontaminate":
                f["paths"] = [state["HELDOUT_JSONL"]]
        return ["filters=" + json.dumps(config["filters"])]

    return py, run, require_resources, hub_sets, clean_sets
