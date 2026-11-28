"""Render a workflow for an existing registry image and optional pull secret."""

import argparse
import json
from pathlib import Path
import re
from string import Template


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="Existing authorized registry image reference.")
    parser.add_argument("--pull-secret", help="Existing AI Core Docker Registry Secret name.")
    parser.add_argument("--output", type=Path, default=Path("rendered/aicore-training-smoke.yaml"))
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._:/@-]*", args.image) or "://" in args.image:
        parser.error("Use a container image reference without URL credentials or whitespace.")
    if args.pull_secret and not re.fullmatch(r"[a-z0-9]([a-z0-9.-]*[a-z0-9])?", args.pull_secret):
        parser.error("The pull secret must be a Kubernetes-compatible resource name.")
    pull_secrets = (
        "  imagePullSecrets:\n    - name: " + json.dumps(args.pull_secret) + "\n"
        if args.pull_secret else ""
    )
    source = Path(__file__).parent / "workflow" / "aicore-training-smoke.yaml.in"
    rendered = Template(source.read_text()).substitute(
        image=json.dumps(args.image), image_pull_secrets=pull_secrets
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered)
    print(f"Workflow written to {args.output}")


if __name__ == "__main__":
    main()
