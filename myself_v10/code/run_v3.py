"""Launch a fresh joint GRPO run on eight 2080s from four independent rank-8 adapters."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser()
    root = Path("/data1/beichen/shiyan/memoryr2_v1")
    paths = {'extractor': '/data1/beichen/shiyan/memoryr2_v1/outputs/memoryr2_fixed_20261211_223016/grpo/checkpoint-0014-validated/extractor', 'matcher': '/data1/beichen/shiyan/memoryr2_v1/outputs/memoryr2_fixed_20261211_223016/grpo/checkpoint-0014-validated/matcher', 'manager': '/data1/beichen/shiyan/memoryr2_v1/outputs/memoryr2_fixed_20261211_223016/grpo/checkpoint-0014-validated/manager', 'qa_reranker': '/data1/beichen/shiyan/memoryr2_v1/outputs/qa_reranker_20261214_160941/adapter'}
    for role, path in paths.items():
        p.add_argument("--"+role.replace("_","-")+"-sft", type=Path, default=Path(path))
    p.add_argument("--epochs", type=int, help="Default 15 with --selector-sft, 12 with --retention, otherwise 0")
    p.add_argument("--selector-sft", action="store_true", help="Warm up the Manager selector on synthetic data only")
    p.add_argument("--competition", action="store_true")
    p.add_argument("--residual-v2", action="store_true")
    p.add_argument("--duo", action="store_true")
    p.add_argument("--v4", action="store_true",help="Paired counterfactual RL from duo SFT")
    p.add_argument("--v5-ac", action="store_true", help="Compare V5-A and V5-C without optimization")
    p.add_argument("--v5-bd", action="store_true", help="Compare V5-B and V5-D without optimization")
    p.add_argument("--v6", action="store_true", help="Compare fixed read assistance and fact transfer")
    p.add_argument("--v7", action="store_true", help="Train the memory read gate on fixed V4/V6 alternatives")
    p.add_argument("--v8", action="store_true", help="Residual write SFT and paired offline RL")
    p.add_argument("--audit-v3", type=Path,help="Optional fixed V3 checkpoint for evaluation only")
    p.add_argument("--selector-init", type=Path, help="Initialize retention after baseline from a selector SFT run")
    p.add_argument("--output-dir", type=Path, help="Fresh run directory")
    p.add_argument("--retention", action="store_true", help="Train the quote selector on frozen write trajectories")
    p.add_argument("--resume-retention", type=Path, help="Continue a retention run from its latest saved epoch")
    p.add_argument("--score-retention", type=Path, help="Re-evaluate a trained retention checkpoint")
    p.add_argument("--background", action="store_true", help="Linux: detach and save stdout/stderr to run.log")
    p.add_argument("--check", action="store_true")
    p.add_argument("--audit-only", action="store_true")
    args = p.parse_args()
    if sum((args.v5_ac,args.v5_bd,args.v6,args.v7,args.v8))>1:
        p.error("Choose one study")
    study = args.v5_ac or args.v5_bd or args.v6 or args.v7 or args.v8
    if study and (not args.v4 or not args.selector_init or not args.output_dir or
                       args.resume_retention or args.score_retention or args.audit_v3 or args.background):
        p.error("Study requires --v4, --selector-init and a fresh --output-dir")
    if args.audit_only and not args.audit_v3:
        p.error("--audit-only requires --audit-v3")
    if args.resume_retention and args.score_retention:
        p.error("Choose either resume or score")
    if args.resume_retention or args.score_retention:
        args.retention = True
        if args.output_dir or args.selector_init:
            p.error("Resume/score uses the original output and selector initialization")
    if args.selector_sft and args.retention:
        p.error("Use separate launches for selector SFT and retention")
    if args.selector_init and not args.retention:
        p.error("--selector-init requires --retention")
    if args.v7 or args.v8:
        if args.epochs not in (None,15):
            p.error("Use a 15 epoch cap per stage")
        args.epochs=15
    if args.epochs is None:
        args.epochs = 15 if args.selector_sft else 12 if args.retention else 0
    if args.epochs < int(args.selector_sft or bool(args.selector_init)):
        p.error("SFT or initialized RL needs at least one epoch")
    if args.duo and (args.residual_v2 or not (args.selector_sft or args.retention and args.competition)):
        p.error("Use --duo for selector SFT or retention competition only")
    if args.v4 and not (args.duo and args.retention and args.competition and
                        (args.resume_retention or args.score_retention or args.selector_init)):
        p.error("--v4 requires duo competition and --selector-init or a V4 run to resume")
    if args.audit_v3 and not args.v4:
        p.error("--audit-v3 requires --v4")
    code = Path(__file__).resolve().parent
    if args.v7:
        subprocess.run([sys.executable,str(code.parent/"v7_sft/build.py"),"--check"],check=True)
    if args.v8:
        subprocess.run([sys.executable,str(code.parent/"v8_sft/build.py"),"--check"],check=True)
    if args.duo and not args.selector_sft:
        from frozen_v2 import verified_core
        verified_core()
    adapters = []
    original_files = []
    for role in paths:
        path = getattr(args, role+"_sft").resolve()
        for filename in ("adapter_config.json", "adapter_model.safetensors"):
            original_files.append(path/filename)
            if not (path/filename).is_file():
                p.error(f"Missing {path/filename}")
        if json.loads((path/"adapter_config.json").read_text())["r"] != 8:
            p.error(f"Expected rank 8 for {role}")
        adapters.extend(["--"+role.replace("_","-")+"-sft", str(path)])
    model = root.parent / "models/Qwen2.5-1.5B"
    data = root / "locomo_2train1val7test"
    encoder = root / "models/all-MiniLM-L6-v2"
    cuda = Path("/data1/beichen/shiyan/.cuda-12.4.1")
    required = [model/"config.json"]
    if args.selector_sft:
        check = [str(code.parent/"residual_sft_v2/build.py"), "--check"] if args.residual_v2 else [str(code.parent/"retention_sft/check_set.py")]
        if args.duo:
            check = [str(code.parent/"duo_sft/build.py"), "--check"]
        subprocess.run([sys.executable, *check], check=True)
    else:
        required.extend([data/"CHUNK_all.csv", data/"COV_all.csv", data/"QA_all.csv", encoder/"config.json"])
    if args.selector_init:
        required.extend([args.selector_init/"best.json", args.selector_init/"selector.safetensors"])
    if args.v4 and args.selector_init:
        required.append(args.selector_init/"train_config.json")
    if study:
        original_files.append(args.selector_init/"selector.safetensors")
    if args.audit_v3:
        required.extend([args.audit_v3/"saved.json",args.audit_v3/"selector.safetensors"])
    for path in required:
        if not path.is_file():
            p.error(f"Missing {path}")
    if (cuda/"bin/nvcc").is_file():
        os.environ.update(CUDA_HOME=str(cuda), PATH=str(cuda/"bin")+":"+os.environ["PATH"])
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    import torch
    if torch.cuda.device_count() != 8:
        p.error("Expected eight GPUs")
    selector = args.retention or args.selector_sft
    imports = "import train_retention, selector_sft" if selector else "import train, evaluate"
    subprocess.run([sys.executable,"-c",imports], cwd=code, check=True)
    if args.duo:
        import hashlib
        def fingerprint():
            return {str(file):hashlib.sha256(file.read_bytes()).hexdigest() for file in original_files}
        audit=code.parent/("outputs_v8" if args.v8 else "outputs_v7" if args.v7 else "outputs_v6" if args.v6 else "outputs_v5_bd" if args.v5_bd else "outputs_v5" if args.v5_ac else "outputs_v4" if args.v4 else "outputs_duo")/"source_adapters.json"
        audit.parent.mkdir(exist_ok=True)
        before=fingerprint()
        if args.v6 or args.v7 or args.v8:
            expected = json.loads((code/"configs/v6_source_hashes.json").read_bytes())
            actual = {role:dict((f,before[str(getattr(args,role+"_sft").resolve()/f)])
                                for f in ("adapter_config.json","adapter_model.safetensors")) for role in paths}
            actual["selector"] = before[str(args.selector_init/"selector.safetensors")]
            if actual!=expected:
                p.error("Expected the same four source adapters and selector as V5-B/D")
        if audit.exists() and json.loads(audit.read_bytes())!=before:
            p.error("Source adapter paths or weights changed. Use a separate experiment folder.")
        if not audit.exists():
            audit.write_text(json.dumps(before,indent=2),encoding="utf8")
        subprocess.run([sys.executable,"-c","import duo_training"], cwd=code, check=True)
        if study:
            module = "v8_train" if args.v8 else "v7_train" if args.v7 else "v6_study" if args.v6 else "v5_bd_study" if args.v5_bd else "v5_study"
            subprocess.run([sys.executable,"-c","import "+module], cwd=code, check=True)
    if args.check:
        print("Inputs, GPU count and imports OK")
        return
    extra = []
    if args.resume_retention:
        out = args.resume_retention.resolve(strict=True)
        extra = ["--resume"]
    elif args.score_retention:
        checkpoint = args.score_retention.resolve(strict=True)
        out = checkpoint.parent
        extra = ["--score", str(checkpoint)]
    else:
        prefix = "selector_sft" if args.selector_sft else "retention" if args.retention else "private8"
        out = (args.output_dir.resolve() if args.output_dir else
               code.parent/"outputs"/(prefix + datetime.now().strftime("_%Y%m%d_%H%M%S_%f")))
        out.mkdir(parents=True)
        if args.selector_sft:
            extra = ["--selector-sft"]
        if args.selector_init:
            extra = ["--selector-init", str(args.selector_init.resolve())]
    if args.residual_v2:
        if not (args.selector_sft or args.competition and selector):
            p.error("Use v2 with selector SFT or retention competition")
        extra.append("--residual-v2")
    if args.competition:
        extra.append("--competition")
    if args.duo:
        extra.append("--duo")
    if args.v5_ac:
        extra.append("--v5-ac")
    if args.v5_bd:
        extra.append("--v5-bd")
    if args.v6:
        extra.append("--v6")
    if args.v7:
        extra.append("--v7")
    if args.v8:
        extra.append("--v8")
    if args.v4:
        extra.append("--v4")
        if args.audit_v3:
            extra.extend(["--audit-v3",str(args.audit_v3.resolve())])
        if args.audit_only:
            extra.append("--audit-only")
    print("Output", out, flush=True)
    command = [sys.executable, "-m", "accelerate.commands.launch", "--config_file",
                    "configs/accelerate_ddp.yaml", "train_retention.py" if selector else "train.py",
                    "--config", "configs/train.json", *extra,
                    "--joint-config", "configs/independent_2080.json", *adapters,
                    "--model-path", str(model), "--encoder-path", str(encoder),
                    "--data-dir", str(data), "--epochs", str(args.epochs),
                    "--output-dir", str(out), "--log-dir", str(code.parent/"log")]
    if args.background:
        if os.name != "posix":
            p.error("--background is for the Linux training server")
        log = out / "run.log"
        with log.open("a", encoding="utf-8") as stream:
            process = subprocess.Popen(command, cwd=code, start_new_session=True,
                                       stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
        print(f"Started launcher PID {process.pid}. Monitor with: tail -f '{log}'", flush=True)
    else:
        subprocess.run(command, cwd=code, check=True)
        if study:
            verified_core()
        if args.duo and fingerprint()!=before:
            raise RuntimeError("Original adapter hashes changed during the run")
        if args.duo:
            print("[done] Verified four unchanged source adapters",flush=True)


if __name__ == "__main__":
    main()
