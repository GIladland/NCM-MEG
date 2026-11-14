#!/usr/bin/env python3
"""CPU worker preflight for the pinned clean-T5 runtime and gradient path."""

import datetime
import json
import os
from pathlib import Path
import socket
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from brainncm.t5_prefix import ADAT5Prefix
from validate_clean_t5 import sha, validate


def main() -> None:
    from transformers import AutoTokenizer, T5ForConditionalGeneration
    from transformers.modeling_outputs import BaseModelOutput

    manifest_path = ROOT / "experiment-manifests/NCM-247.json"
    manifest = validate(manifest_path, pending=True)
    asset = ROOT / "artifacts/t5-small"
    tokenizer = AutoTokenizer.from_pretrained(asset, local_files_only=True)
    model = T5ForConditionalGeneration.from_pretrained(asset, local_files_only=True)
    bridge = ADAT5Prefix(prefix_tokens=16, model_dim=model.config.d_model)
    values = torch.randn(2, 1536)
    prefix, mask = bridge(values)
    labels = tokenizer(["A door opened.", "The man looked back."], padding=True, return_tensors="pt")["input_ids"]
    labels[labels == tokenizer.pad_token_id] = -100
    loss = model(inputs_embeds=prefix, attention_mask=mask, labels=labels).loss
    loss.backward()
    bridge_grad = sum(float(parameter.grad.float().square().sum()) for parameter in bridge.parameters() if parameter.grad is not None) ** .5
    t5_grad = sum(float(parameter.grad.float().square().sum()) for parameter in model.parameters() if parameter.grad is not None) ** .5
    if not bridge_grad > 0 or not t5_grad > 0:
        raise FloatingPointError({"bridge_grad": bridge_grad, "t5_grad": t5_grad})
    model.eval(); bridge.eval()
    with torch.no_grad():
        prefix, mask = bridge(values)
        encoded = model.encoder(inputs_embeds=prefix, attention_mask=mask, return_dict=True)
        generated = model.generate(encoder_outputs=BaseModelOutput(last_hidden_state=encoded.last_hidden_state),
                                   attention_mask=mask, do_sample=False, num_beams=1, max_new_tokens=4)
    receipt = {
        "status": "PASSED", "checked_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "manifest_sha256": sha(manifest_path), "experiment_id": manifest["experiment_id"],
        "torch": torch.__version__, "model_dim": model.config.d_model, "tokenizer_size": len(tokenizer),
        "bridge_grad_norm": bridge_grad, "t5_grad_norm": t5_grad,
        "generation_rows": int(generated.shape[0]), "generation_used_labels": False,
        "final_test_opened": False,
    }
    output = ROOT / "campaign-status/clean_t5_control_20261108/worker_preflight.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    temporary.replace(output)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
