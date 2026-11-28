"""Inspect SAP AI Core or run the prepared training smoke workflow."""

import argparse
import base64
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request


SCENARIO = EXECUTABLE = "aicore-training-smoke"
RESOURCE_GROUP = "default"
TERMINAL_STATUSES = {"COMPLETED", "DEAD", "STOPPED"}
SENSITIVE_KEY = re.compile(
    r"^(client.?id|client.?secret|.*password|.*token|authorization|"
    r"credentials?|private.?key|dockerconfigjson|\.dockerconfigjson)$", re.I
)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        raise RuntimeError("HTTP redirects are disabled for authenticated requests.")


class AIError(RuntimeError):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


class AICore:
    def __init__(self, service_key):
        self.secrets = []
        self.token = None
        self.token_expires = 0
        self.opener = urllib.request.build_opener(NoRedirect())
        data = json.loads(service_key.read_text())
        self.credentials = data.get("credentials", data)
        for name in ("clientid", "clientsecret", "url"):
            if not isinstance(self.credentials.get(name), str) or not self.credentials[name]:
                raise ValueError(f"The service key is missing {name}.")
        self.secrets.extend([self.credentials["clientid"], self.credentials["clientsecret"]])
        self.base = self.credentials.get("serviceurls", {}).get("AI_API_URL", "").rstrip("/")
        self.auth_url = self.credentials["url"].rstrip("/") + "/oauth/token"
        for url in (self.base, self.auth_url):
            parsed = urllib.parse.urlsplit(url)
            if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
                raise ValueError("Service URLs must use HTTPS without embedded credentials.")

    def redact(self, value):
        if isinstance(value, dict):
            return {key: "[REDACTED]" if SENSITIVE_KEY.match(key) else self.redact(item)
                    for key, item in value.items()}
        if isinstance(value, list):
            return [self.redact(item) for item in value]
        if not isinstance(value, str):
            return value
        for secret in sorted(self.secrets, key=len, reverse=True):
            value = value.replace(secret, "[REDACTED]")
        value = re.sub(r"(?i)\b(Bearer|Basic)\s+[^\s\"']+", r"\1 [REDACTED]", value)
        value = re.sub(r"(https?://)[^/@\s]+:[^/@\s]+@", r"\1[REDACTED]@", value)
        return value

    def _send(self, request):
        try:
            with self.opener.open(request, timeout=30) as response:
                body = response.read().decode("utf-8")
                return json.loads(body) if body else {}
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", errors="replace")
            try:
                body = json.dumps(self.redact(json.loads(body)))
            except ValueError:
                body = self.redact(body)
            raise AIError(f"HTTP {error.code}: {body}", error.code) from None
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise AIError(self.redact(str(error))) from None

    def _access_token(self):
        if self.token and time.monotonic() < self.token_expires:
            return self.token
        basic = base64.b64encode(
            (self.credentials["clientid"] + ":" + self.credentials["clientsecret"]).encode()
        ).decode()
        self.secrets.append(basic)
        request = urllib.request.Request(
            self.auth_url,
            data=urllib.parse.urlencode({"grant_type": "client_credentials"}).encode(),
            headers={"Authorization": "Basic " + basic, "Accept": "application/json"},
        )
        result = self._send(request)
        token = result.get("access_token")
        if not isinstance(token, str) or not token:
            raise AIError("OAuth response did not contain an access token.")
        self.token = token
        self.secrets.append(token)
        self.token_expires = time.monotonic() + max(1, float(result.get("expires_in", 300)) - 30)
        return self.token

    def call(self, path, body=None):
        method = "GET" if body is None else "POST"
        for attempt in range(2):
            headers = {"Authorization": "Bearer " + self._access_token(),
                       "AI-Resource-Group": RESOURCE_GROUP, "Accept": "application/json"}
            data = None
            if body is not None:
                data = json.dumps(body).encode()
                headers["Content-Type"] = "application/json"
            try:
                return self._send(urllib.request.Request(self.base + path, data=data,
                                                       headers=headers, method=method))
            except AIError as error:
                if method == "GET" and error.status == 401 and attempt == 0:
                    self.token = None
                    continue
                raise


def emit(client, event, **fields):
    print(json.dumps(client.redact({"event": event, "timestamp": utc_now(), **fields}),
                     sort_keys=True, allow_nan=False), flush=True)


def inspect(client):
    endpoints = {
        "resource_groups": ("/v2/admin/resourceGroups",
                            {"resourceGroupId", "status", "statusMessage"}),
        "repositories": ("/v2/admin/repositories", {"name", "url", "status"}),
        "applications": ("/v2/admin/applications",
                         {"applicationName", "name", "repositoryUrl", "path", "revision"}),
        "registry_secret_names": ("/v2/admin/dockerRegistrySecrets", {"name"}),
    }
    failures = 0
    for name, (path, allowed) in endpoints.items():
        try:
            response = client.call(path)
            resources = [{key: value for key, value in row.items() if key in allowed}
                         for row in response.get("resources", [])]
            emit(client, "INSPECTION", check=name, count=response.get("count"), resources=resources)
        except AIError as error:
            failures += 1
            emit(client, "INSPECTION_ERROR", check=name, error=str(error))
    try:
        response = client.call("/v2/lm/meta")
        api = response.get("aiApi", {})
        capabilities = {key: value for key, value in api.get("capabilities", {}).items()
                        if isinstance(value, bool)}
        emit(client, "INSPECTION", check="api_meta",
             runtime_version=response.get("runtimeApiVersion"),
             api_version=api.get("version"), capabilities=capabilities)
    except AIError as error:
        failures += 1
        emit(client, "INSPECTION_ERROR", check="api_meta", error=str(error))
    return 1 if failures else 0


def save_result(client, path, evidence):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(client.redact(evidence), indent=2, sort_keys=True,
                                    allow_nan=False) + "\n")
    temporary.chmod(0o600)
    temporary.replace(path)


def collect_logs(client, execution_id, evidence, seen):
    response = client.call(f"/v2/lm/executions/{execution_id}/logs")
    rows = response.get("data", response)
    rows = rows.get("result", []) if isinstance(rows, dict) else rows
    if not isinstance(rows, list):
        raise AIError("Unexpected execution logs response shape.")
    for row in rows:
        if not isinstance(row, dict):
            continue
        message = row.get("msg", row.get("message"))
        if not isinstance(message, str):
            continue
        item = client.redact({"timestamp": row.get("timestamp"), "message": message})
        key = (str(item["timestamp"]), item["message"])
        if key not in seen:
            seen.add(key)
            evidence["remote_logs"].append(item)
            emit(client, "REMOTE_LOG", log=item)


def positive_number(value, allow_zero=False):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and (value >= 0 if allow_zero else value > 0))


def acceptance(evidence):
    events, result, pass_marker = {}, {}, False
    for log in evidence["remote_logs"]:
        for line in log["message"].splitlines():
            line = line.strip()
            if line == "TRAINING_SMOKE_PASS":
                pass_marker = True
            try:
                if line.startswith("TRAINING_SMOKE_RESULT "):
                    candidate = json.loads(line.split(" ", 1)[1])
                    if isinstance(candidate, dict):
                        result = candidate
                elif line.startswith("{"):
                    item = json.loads(line)
                    if isinstance(item, dict) and isinstance(item.get("event"), str):
                        events[item["event"]] = item
            except ValueError:
                continue
    start = events.get("CONTAINER_STARTED", {})
    imported = events.get("PYTORCH_IMPORTED", {})
    backward = events.get("FORWARD_BACKWARD_PASS", {})
    optimizer = events.get("OPTIMIZER_UPDATED_WEIGHTS", {})
    reload = events.get("MODEL_SAVE_LOAD_PASS", {})
    initial, final = result.get("initial_loss"), result.get("final_loss")
    correct_workload = (result.get("status") == "PASS" and result.get("device") == "cpu"
                        and result.get("samples") == 256 and result.get("input_dim") == 8
                        and result.get("training_steps") == 200
                        and positive_number(result.get("training_seconds")))
    checks = {
        "Workflow Synced": evidence.get("workflow_executable_visible") is True,
        "Training Execution Created": bool(evidence.get("execution_id")),
        "Remote Container Started": (start.get("operating_system") == "Linux"
                                     and start.get("architecture") == "x86_64"
                                     and str(start.get("python_version", "")).startswith("3.11.")),
        "PyTorch Imported": (imported.get("device") == "cpu"
                              and "cuda_build_version" in imported
                              and imported["cuda_build_version"] is None
                              and str(imported.get("torch_version", "")).endswith("+cpu")),
        "Forward + Backward": (result.get("forward_backward_pass") is True
                               and positive_number(backward.get("gradient_norm"))),
        "Optimizer Updated Weights": (result.get("optimizer_updated_weights") is True
                                      and positive_number(optimizer.get("max_parameter_delta"))),
        "Loss Reduced by 90%": (positive_number(initial) and positive_number(final, True)
                                and final <= initial * 0.1),
        "Model Save / Load": (result.get("model_save_load_pass") is True
                               and reload.get("weights_identical") is True
                               and reload.get("predictions_identical") is True
                               and positive_number(reload.get("file_size_bytes"))
                               and reload.get("model_path") == "/tmp/aicore-smoke-model.pt"),
        "Execution Completed": evidence.get("status") == "COMPLETED",
    }
    evidence["checks"] = {name: "PASS" if passed else "FAIL" for name, passed in checks.items()}
    evidence["training_result"] = result or None
    evidence["training_pass_marker"] = pass_marker
    evidence["workload_parameters_valid"] = correct_workload
    evidence["passed"] = all(checks.values()) and pass_marker and correct_workload
    return evidence["passed"]


def run(client, args):
    output = args.output.resolve()
    if output == args.service_key.resolve():
        raise ValueError("The result path must not overwrite the service key.")
    if output.exists() and not args.execution_id:
        previous = json.loads(output.read_text())
        if previous.get("execution_id"):
            raise ValueError("An execution ID is already recorded in the result file. "
                             "Use --execution-id to resume it, or choose a new --output file.")
    evidence = {"started_at": utc_now(), "resource_group": RESOURCE_GROUP,
                "scenario_id": SCENARIO, "executable_id": EXECUTABLE,
                "requested_resource_plan": "starter", "actual_resource_plan": None,
                "remote_logs": [], "log_errors": []}
    try:
        scenario = client.call(f"/v2/lm/scenarios/{SCENARIO}")
        executable = client.call(f"/v2/lm/scenarios/{SCENARIO}/executables/{EXECUTABLE}")
        if scenario.get("id") != SCENARIO or executable.get("id") != EXECUTABLE:
            raise AIError("The expected scenario and executable are not visible.")
        if executable.get("deployable") is True:
            raise AIError("The executable is deployable; a training workflow is required.")
        evidence["workflow_executable_visible"] = True
        if args.execution_id:
            execution_id = urllib.parse.quote(args.execution_id, safe="")
            execution = client.call(f"/v2/lm/executions/{execution_id}")
            configuration_id = execution.get("configurationId")
            if not configuration_id:
                raise AIError("The execution has no configuration ID to verify.")
            configuration = client.call(
                "/v2/lm/configurations/" + urllib.parse.quote(configuration_id, safe=""))
            if (configuration.get("scenarioId") != SCENARIO
                    or configuration.get("executableId") != EXECUTABLE):
                raise AIError("The requested execution does not belong to this smoke workflow.")
            evidence.update(execution_id=args.execution_id, configuration_id=configuration_id)
        else:
            name = SCENARIO + "-" + datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%S%f")
            configuration = client.call("/v2/lm/configurations",
                                        {"name": name, "scenarioId": SCENARIO,
                                         "executableId": EXECUTABLE})
            if not configuration.get("id"):
                raise AIError("Configuration creation returned no ID.")
            evidence["configuration_id"] = configuration["id"]
            save_result(client, output, evidence)
            emit(client, "CONFIGURATION_CREATED", configuration_id=configuration["id"])
            execution = client.call("/v2/lm/executions", {"configurationId": configuration["id"]})
            if not execution.get("id"):
                raise AIError("Execution creation returned no ID; inspect executions before retrying.")
            evidence["execution_id"] = execution["id"]
            execution_id = urllib.parse.quote(execution["id"], safe="")
        save_result(client, output, evidence)
        emit(client, "EXECUTION_TRACKED", execution_id=evidence["execution_id"])
        seen = set()
        deadline, terminal_deadline = time.monotonic() + args.timeout, None
        previous_status = None
        while True:
            execution = client.call(f"/v2/lm/executions/{execution_id}")
            status = str(execution.get("status", "UNKNOWN")).upper()
            evidence.update(status=status, execution=client.redact(execution), updated_at=utc_now())
            plan = execution.get("resourcePlan")
            if isinstance(plan, str):
                evidence["actual_resource_plan"] = plan
            if status != previous_status:
                emit(client, "EXECUTION_STATUS", execution_id=evidence["execution_id"], status=status)
                previous_status = status
            try:
                collect_logs(client, execution_id, evidence, seen)
            except AIError as error:
                message = client.redact(str(error))
                if message not in evidence["log_errors"]:
                    evidence["log_errors"].append(message)
                    emit(client, "LOG_COLLECTION_ERROR", error=message)
            passed = acceptance(evidence)
            save_result(client, output, evidence)
            now = time.monotonic()
            if status in TERMINAL_STATUSES:
                if terminal_deadline is None:
                    terminal_deadline = now + args.log_grace
                if passed or now >= terminal_deadline:
                    break
            elif now >= deadline:
                raise AIError("Polling timed out before a terminal state. Resume with --execution-id; "
                              "the remote execution has not been stopped or deleted.")
            time.sleep(min(args.poll_interval, max(0.1, (terminal_deadline or deadline) - now)))
        evidence["finished_at"] = utc_now()
        if not evidence["passed"]:
            evidence["error"] = ("Remote acceptance failed: a COMPLETED execution, all validation "
                                  "events, a valid training result, and TRAINING_SMOKE_PASS are required.")
        save_result(client, output, evidence)
        emit(client, "CLOUD_ACCEPTANCE", passed=evidence["passed"], checks=evidence["checks"],
             execution_id=evidence["execution_id"], result_file=str(output))
        return 0 if evidence["passed"] else 1
    except Exception as error:
        evidence["error"] = client.redact(str(error))
        acceptance(evidence)
        evidence["passed"] = False
        save_result(client, output, evidence)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service-key", type=Path, required=True, help="Path to a local SAP AI Core service key JSON.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("inspect", help="Read existing resource and capability metadata only.")
    execution = commands.add_parser("run", help="Create a configuration and training execution, or resume one.")
    execution.add_argument("--execution-id", help="Resume polling an existing smoke execution without POST requests.")
    execution.add_argument("--output", type=Path,
                           default=Path(__file__).resolve().parent / "results/cloud-result.json")
    execution.add_argument("--timeout", type=float, default=1800, help="Nonterminal polling timeout in seconds.")
    execution.add_argument("--poll-interval", type=float, default=10, help="Polling interval: 0.1 to 15 seconds.")
    execution.add_argument("--log-grace", type=float, default=60, help="Wait for delayed logs after a terminal state.")
    args = parser.parse_args()
    if args.command == "run" and (not 0.1 <= args.poll_interval <= 15
                                  or not positive_number(args.timeout)
                                  or not positive_number(args.log_grace, True)):
        parser.error("Use a polling interval from 0.1 to 15, a positive timeout, and a nonnegative log grace.")
    client = None
    try:
        client = AICore(args.service_key)
        return inspect(client) if args.command == "inspect" else run(client, args)
    except Exception as error:
        message = client.redact(str(error)) if client else "Unable to load a valid service key: " + type(error).__name__
        print(json.dumps({"event": "ERROR", "error": message}), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
