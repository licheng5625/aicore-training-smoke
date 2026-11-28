# SAP AI Core PyTorch Training Smoke Test

This project verifies a real CPU training loop with PyTorch. A successful local run does not establish SAP AI Core execution: cloud acceptance requires a synchronized workflow, a completed remote execution, and remote container logs containing `TRAINING_SMOKE_PASS`.

The script generates 256 deterministic random samples with eight input features, trains `torch.nn.Linear(8, 1)` for 200 full-batch steps with `MSELoss` and Adam, and requires at least a 90% reduction in loss. It verifies finite nonzero initial gradients, an actual optimizer parameter update, finite trained weights, and identical weights and predictions after saving and reloading `/tmp/aicore-smoke-model.pt`. The model remains inside the training container; no output artifact or object storage is required.

## Build and run

Use your authorized public Docker Hub namespace for `IMAGE`. Authenticate locally with Docker Hub before publishing; credentials must remain outside the repository and build context. The image contains Python 3.11 and a pinned CPU-only PyTorch build. Explicitly select Linux AMD64 when building on Apple Silicon.

```sh
IMAGE='docker.io/<your-docker-hub-account>/aicore-training-smoke:1.0'
docker buildx build --platform linux/amd64 --load --tag "$IMAGE" .
docker run --rm --platform linux/amd64 "$IMAGE"
docker push "$IMAGE"
```

The container runs as UID 10001 by default and writes only to `/tmp`. Its application files are readable by arbitrary non-root UIDs. All validation failures produce a nonzero exit status. Successful validation emits JSON events, a `TRAINING_SMOKE_RESULT` JSON line, and the final `TRAINING_SMOKE_PASS` marker.

## Remote acceptance

The SAP AI Core workflow must use the `starter` resource plan and the `default` resource group, with scenario ID and workflow name `aicore-training-smoke` and version `1.0`. Use an existing Git repository and application for synchronization and an existing registry secret when the image is private. No serving deployment, GPU, resource deletion, or output artifact is part of this test.

Render the public-image workflow after its image reference has been selected:

```sh
python3 render_workflow.py --image "$IMAGE" --output workflows/aicore-training-smoke.yaml
```

Public images omit `imagePullSecrets` and do not require a private registry secret. For a private image, explicitly pass `--pull-secret` with an existing secret name. Commit the generated `workflows/aicore-training-smoke.yaml` to the workflow directory monitored by the selected existing AI Core application. The source `.yaml.in` file contains placeholders and must not be synchronized directly. No Git repository, application, or registry secret is provisioned by this project.

The scenario ID and version are top-level labels. The `starter` plan is a label on the `train-model` template. The plan is documented as a CPU plan; actual availability and allocation remain unverified until a remote execution is admitted and its details are inspected. The tested `/v2/resourcePlans` and `/v2/admin/resourcePlans` paths are not established listing APIs, so their 404 responses do not demonstrate that the plan is unavailable.

## Execute and collect evidence

Keep the SAP AI Core service key outside this repository. After the workflow has synchronized, run:

```sh
python3 aicore_api.py --service-key /path/to/service-key.json inspect
python3 aicore_api.py --service-key /path/to/service-key.json run
```

The runner verifies the scenario and training executable, creates a configuration and execution, saves their IDs, polls the execution, and collects remote container logs. It requires a `COMPLETED` execution together with the expected training events, numeric loss reduction, model save/reload checks, and `TRAINING_SMOKE_PASS`. A scheduled or running execution is not a passing result. Sanitized evidence is written to `results/cloud-result.json`, which is excluded from Git.

If polling is interrupted, resume the same execution without creating another one:

```sh
python3 aicore_api.py --service-key /path/to/service-key.json run --execution-id '<existing-execution-id>'
```

The runner does not stop or delete remote resources on timeout. Inspect the saved IDs before retrying any creation request that failed without a response.

References:

- [SAP AI Core Hello World training tutorial](https://developers.sap.com/tutorials/ai-core-helloworld.html)
- [SAP AI Core resource plans](https://help.sap.com/docs/sap-ai-core/sap-ai-core-service-guide/choose-resource-plan-c58d4e584a5b40a2992265beb9b6be3c)
- [SAP AI Core API reference](https://api.sap.com/api/AI_CORE_API/overview)
