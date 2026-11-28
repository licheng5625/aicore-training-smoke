"""Run and verify a deterministic CPU-only PyTorch training smoke test."""

import json
import math
import os
import platform
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path


SEED = 20261128
SAMPLES = 256
INPUT_DIM = 8
TRAINING_STEPS = 200
LEARNING_RATE = 0.05
MODEL_PATH = Path("/tmp/aicore-smoke-model.pt")


def emit(event, **fields):
    """Write one flushed JSON event for remote container log collection."""
    print(
        json.dumps(
            {
                "event": event,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                **fields,
            },
            sort_keys=True,
            allow_nan=False,
        ),
        flush=True,
    )


def require(condition, message):
    """Keep validation active even when Python optimization is enabled."""
    if not condition:
        raise RuntimeError(message)


def main():
    process_started = time.perf_counter()
    emit(
        "CONTAINER_STARTED",
        python_version=platform.python_version(),
        architecture=platform.machine(),
        operating_system=platform.system(),
        effective_uid=os.geteuid(),
    )

    import torch

    emit(
        "PYTORCH_IMPORTED",
        torch_version=torch.__version__,
        device="cpu",
        cuda_build_version=torch.version.cuda,
    )
    require(torch.version.cuda is None, "Expected a CPU-only PyTorch build.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cpu")

    inputs = torch.randn(SAMPLES, INPUT_DIM, device=device)
    target_weights = torch.randn(INPUT_DIM, 1, device=device)
    target_bias = torch.randn(1, device=device)
    noise = 0.01 * torch.randn(SAMPLES, 1, device=device)
    targets = inputs @ target_weights + target_bias + noise
    model = torch.nn.Linear(INPUT_DIM, 1, device=device)
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    initial_parameters = {
        name: value.detach().clone() for name, value in model.state_dict().items()
    }
    require(
        all(parameter.device.type == "cpu" for parameter in model.parameters()),
        "All model parameters must be on the CPU.",
    )
    with torch.no_grad():
        initial_loss = criterion(model(inputs), targets).item()
    require(
        math.isfinite(initial_loss) and initial_loss > 0,
        "Initial loss must be finite and positive.",
    )
    emit(
        "TRAINING_STARTED",
        samples=SAMPLES,
        input_dim=INPUT_DIM,
        model="torch.nn.Linear(8, 1)",
        loss="MSELoss",
        optimizer="Adam",
        learning_rate=LEARNING_RATE,
        training_steps=TRAINING_STEPS,
        seed=SEED,
        initial_loss=initial_loss,
    )

    model.train()
    training_started = time.perf_counter()
    first_gradient_norm = None
    first_step_parameter_delta = None
    for step in range(1, TRAINING_STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        predictions = model(inputs)
        loss = criterion(predictions, targets)
        require(torch.isfinite(loss).item(), f"Non-finite loss at step {step}.")
        loss.backward()
        require(
            all(
                parameter.grad is not None
                and torch.isfinite(parameter.grad).all().item()
                for parameter in model.parameters()
            ),
            f"Missing or non-finite gradients at step {step}.",
        )
        if step == 1:
            first_gradient_norm = math.sqrt(
                sum(
                    parameter.grad.square().sum().item()
                    for parameter in model.parameters()
                )
            )
            require(first_gradient_norm > 0, "Backward pass produced zero gradients.")
            emit("FORWARD_BACKWARD_PASS", gradient_norm=first_gradient_norm)
        optimizer.step()
        if step == 1:
            first_step_parameter_delta = max(
                (value - initial_parameters[name]).abs().max().item()
                for name, value in model.state_dict().items()
            )
            require(
                first_step_parameter_delta > 0,
                "The first optimizer step did not update any parameters.",
            )
            emit(
                "OPTIMIZER_UPDATED_WEIGHTS",
                max_parameter_delta=first_step_parameter_delta,
            )
        if step in (1, 25, 50, 100, 150, TRAINING_STEPS):
            with torch.no_grad():
                updated_loss = criterion(model(inputs), targets).item()
            emit("TRAINING_PROGRESS", step=step, loss=updated_loss)
    training_seconds = time.perf_counter() - training_started

    model.eval()
    with torch.no_grad():
        expected_outputs = model(inputs)
        final_loss = criterion(expected_outputs, targets).item()
    require(math.isfinite(final_loss), "Final loss is not finite.")
    loss_reduction_fraction = 1 - final_loss / initial_loss
    require(
        final_loss <= initial_loss * 0.10,
        f"Loss reduction was below 90%: initial={initial_loss}, final={final_loss}.",
    )
    require(
        all(torch.isfinite(value).all().item() for value in model.state_dict().values()),
        "Trained model parameters contain non-finite values.",
    )
    require(
        any(
            not torch.equal(value, initial_parameters[name])
            for name, value in model.state_dict().items()
        ),
        "Final model parameters are unchanged.",
    )
    emit(
        "LOSS_REDUCTION_PASS",
        initial_loss=initial_loss,
        final_loss=final_loss,
        loss_reduction_percent=100 * loss_reduction_fraction,
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "seed": SEED,
            "training_steps": TRAINING_STEPS,
            "initial_loss": initial_loss,
            "final_loss": final_loss,
        },
        MODEL_PATH,
    )
    require(MODEL_PATH.is_file() and MODEL_PATH.stat().st_size > 0, "Model file is empty.")
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    reloaded_model = torch.nn.Linear(INPUT_DIM, 1, device=device)
    reloaded_model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    reloaded_model.eval()
    require(
        all(
            torch.equal(value, reloaded_model.state_dict()[name])
            for name, value in model.state_dict().items()
        ),
        "Reloaded model weights differ from the trained weights.",
    )
    with torch.no_grad():
        reloaded_outputs = reloaded_model(inputs)
    require(
        torch.equal(expected_outputs, reloaded_outputs),
        "Reloaded model predictions differ from the original predictions.",
    )
    emit(
        "MODEL_SAVE_LOAD_PASS",
        model_path=str(MODEL_PATH),
        file_size_bytes=MODEL_PATH.stat().st_size,
        weights_identical=True,
        predictions_identical=True,
    )

    result = {
        "status": "PASS",
        "device": "cpu",
        "torch_version": torch.__version__,
        "samples": SAMPLES,
        "input_dim": INPUT_DIM,
        "training_steps": TRAINING_STEPS,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "loss_reduction_percent": 100 * loss_reduction_fraction,
        "training_seconds": training_seconds,
        "process_seconds": time.perf_counter() - process_started,
        "forward_backward_pass": True,
        "first_gradient_norm": first_gradient_norm,
        "optimizer_updated_weights": True,
        "first_step_parameter_delta": first_step_parameter_delta,
        "model_save_load_pass": True,
        "model_path": str(MODEL_PATH),
    }
    print("TRAINING_SMOKE_RESULT " + json.dumps(result, sort_keys=True, allow_nan=False), flush=True)
    print("TRAINING_SMOKE_PASS", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        emit("TRAINING_SMOKE_FAIL", error_type=type(error).__name__, error=str(error))
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)
