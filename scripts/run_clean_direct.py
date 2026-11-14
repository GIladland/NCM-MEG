#!/usr/bin/env python3
"""Build and run the immutable fresh-XSum direct-training kernel."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def build_source() -> str:
    path = ROOT / "scripts/train_content_word_auxiliary.py"
    source = path.read_text()

    def replace(old: str, new: str) -> None:
        nonlocal source
        if source.count(old) != 1:
            raise ValueError("Trainer kernel site changed: " + old[:100])
        source = source.replace(old, new)

    replace(
        "from validate_content_word_auxiliary import validate",
        "from validate_clean_direct import validate\n"
        "from brainncm.clean_direct_objective import training_step\n"
        "from brainncm.joint_lexical_objective import LocalGateRun, paired_validation_epoch_row\n"
        "validation_epoch_row = paired_validation_epoch_row",
    )
    replace(
        '"1-content-word-smoke", "2a-content-word-capacity4",\n'
        '        "2b-content-word-capacity32", "3-content-word-fixed60k",',
        '"1-direct-smoke", "2a-direct-capacity4",\n'
        '        "2b-direct-capacity32", "3-direct-fixed60k",',
    )
    replace(
        'if stage in {"1-content-word-smoke", "2a-content-word-capacity4"}:',
        'if stage in {"1-direct-smoke", "2a-direct-capacity4"}:',
    )
    replace(
        'elif stage == "2b-content-word-capacity32":',
        'elif stage == "2b-direct-capacity32":',
    )
    begin = source.index('    parent = Path(m["parents"]["ncm034_epoch20"]["path"])')
    end = source.index("    for q in tk.vqvae.parameters()", begin)
    source = (
        source[:begin]
        + "    # Released XSum NCM/VQ and fresh bridge only; no fitted local parent.\n"
        + source[end:]
    )
    replace(
        "    content_head = ContentWordHead(len(vocabulary)).to(device)\n"
        "    lexical_grad_seen = False\n"
        '    groups = {"conformer": list(conformer.parameters()), "bridge": list(bridge.parameters()), "ncm": list(net.parameters()), "content_head": list(content_head.parameters())}',
        "    content_head = ContentWordHead(len(vocabulary)).to(device)\n"
        "    for q in content_head.parameters(): q.requires_grad_(False)\n"
        "    lexical_grad_seen = False\n"
        '    groups = {"conformer": list(conformer.parameters()), "bridge": list(bridge.parameters()), "ncm": list(net.parameters())}',
    )
    replace(
        '        {"params": groups["content_head"], "lr": float(m["optimizer"]["bridge_learning_rate"])},\n',
        "",
    )
    begin = source.index("    import wandb\n")
    end = source.index('    print("W&B: "', begin)
    original = source[begin:end]
    source = (
        source[:begin]
        + "    if stage.startswith(\"3-\"):\n"
        + "".join("    " + line + "\n" for line in original.rstrip().splitlines())
        + "    else:\n        run = LocalGateRun()\n"
        + source[end:]
    )
    replace(
        '    print("W&B: " + run.url, flush=True)',
        '    print(("W&B: " if stage.startswith("3-") else "Local gate: ") + run.url, flush=True)',
    )
    replace(
        '"content_word_auxiliary_weight":.20, "schema":m["wandb"]["schema"]',
        '"objective":m["objective"], "schema":m["wandb"]["schema"]',
    )
    train_begin = source.index(
        "            signals=signals.to(device,non_blocking=True);"
    )
    train_end = source.index("            norms={", train_begin)
    source = source[:train_begin] + '''            loss,code,cosine,cont,lexical = training_step(
                conformer=conformer,net=net,bridge=bridge,head=content_head,
                signals=signals,target_ada=target_ada,positions=positions,lengths=lengths,
                train_codes=train_codes,targets=content_targets,domain_ids=train_domain_ids,
                condition=condition,tk=tk,optimizer_spec=m["optimizer"],objective=m["objective"],
                inputs_from_codes=inputs_from_codes,forward=forward_with_soft_prefix,
                contrastive=contrastive,device=device)
''' + source[train_end:]
    replace(
        '            lexical_grad_seen = lexical_grad_seen or norms["content_head"] > 0\n',
        "",
    )
    replace(
        '"train/content_word_presence":float(lexical),"train/epoch":epoch}',
        '"train/direct_auxiliary":0.0,"train/epoch":epoch}',
    )
    replace(
        '        if not lexical_grad_seen: raise AssertionError("no observed lexical-head gradient")\n',
        "",
    )
    replace(
        '        if stage=="1-content-word-smoke":',
        '        if stage=="1-direct-smoke":',
    )
    replace(
        '"text_overlap_audit":m["data"]["text_overlap_audit"],',
        '"text_overlap_audit":m["data"]["text_overlap_audit"],"initialization_exposure":m["initialization"],',
    )
    if "saved_parent" in source or "ncm034_epoch20" in source:
        raise ValueError("Forbidden fitted initialization remains")
    compile(source, str(path), "exec")
    return source


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-only", action="store_true")
    args, rest = parser.parse_known_args()
    source = build_source()
    if args.build_only:
        print("VALID clean-direct fresh-XSum kernel; no fitted-parent loading")
        return
    namespace = {
        "__name__": "clean_direct_runtime",
        "__file__": str(Path(__file__).resolve()),
    }
    exec(
        compile(source, str(ROOT / "scripts/train_content_word_auxiliary.py"), "exec"),
        namespace,
    )
    sys.argv = [str(Path(__file__).resolve()), *rest]
    namespace["main"]()


if __name__ == "__main__":
    main()
