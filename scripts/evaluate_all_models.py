"""
Comprehensive evaluation script for all 5 core benchmark models.
Runs in a single dataset pass across the full 20,030-sample unseen test set.
Computes complete per-emotion results for all 5 emotions (neutral, happy, angry, sad, surprise),
global EER + 95% bootstrap CI, detection accuracy, per-system EER (S3-S7),
and updates all results CSVs, JSONs, and markdown reports.
"""

import os
import sys
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import AudioSpoofEmotionDataset, INV_EMOTION_MAP
from data.preprocessing import AudioPreprocessor
from models.factory import create_model
from models.metrics import evaluate_predictions, compute_eer
from analysis.visualize import plot_per_emotion_eer_bar


MODELS_CONFIG = [
    {
        "name": "Ablation 1 (No Emotion Head)",
        "short_name": "ablation1_no_emotion",
        "ckpt": "runs/ablation1_no_emotion/best.pt",
        "has_probe": False,
        "probe_file": None,
    },
    {
        "name": "Ablation 2 (Emotion Head, No GRL)",
        "short_name": "ablation2_no_grl",
        "ckpt": "runs/ablation2_no_grl/best.pt",
        "has_probe": True,
        "probe_file": "runs/ablation2_no_grl/probe_results.json",
    },
    {
        "name": "Proposed Model (Scheduled GRL, lambda_max=0.5)",
        "short_name": "proposed_grl_scheduled",
        "ckpt": "runs/proposed_grl_scheduled/best.pt",
        "has_probe": True,
        "probe_file": "runs/proposed_grl_scheduled/probe_results.json",
    },
    {
        "name": "Proposed Model (Fixed GRL, lambda=0.5)",
        "short_name": "proposed_grl_fixed",
        "ckpt": "runs/proposed_grl_fixed/best.pt",
        "has_probe": True,
        "probe_file": "runs/proposed_grl_fixed/probe_results.json",
    },
    {
        "name": "Proposed Model (Advanced: Scheduled GRL + RawBoost)",
        "short_name": "proposed_grl_advanced",
        "ckpt": "runs/proposed_grl_advanced/best.pt",
        "has_probe": True,
        "probe_file": "runs/proposed_grl_advanced/probe_results.json",
    },
]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 70)
    print("EVALUATING ALL 5 BENCHMARK MODELS ON UNSEEN TEST SET (20,030 SAMPLES)")
    print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print("=" * 70)

    # 1. Load models
    models = []
    for m_cfg in MODELS_CONFIG:
        ckpt_p = PROJECT_ROOT / m_cfg["ckpt"]
        print(f"Loading {m_cfg['name']} from {ckpt_p}")
        ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
        cfg = ckpt.get("config", {})
        arch = cfg.get("architecture", "proposed_cnn_bilstm")
        model = create_model(arch, cfg, device)
        model.load_state_dict(ckpt.get("model_state", ckpt), strict=False)
        model.eval()
        models.append((m_cfg, model))

    # 2. Setup DataLoader (single pass)
    manifest_p = PROJECT_ROOT / "data" / "manifest_emofake.csv"
    prep = AudioPreprocessor(target_sr=16000, target_samples=64000)
    test_dataset = AudioSpoofEmotionDataset(
        manifest_path=manifest_p,
        split="test",
        preprocessor=prep,
        return_raw=True,
        feature_type="combined"
    )
    print(f"\nTest set size: {len(test_dataset)} samples")

    loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=4,
        pin_memory=torch.cuda.is_available()
    )

    all_scores = {m_cfg["name"]: [] for m_cfg, _ in models}
    all_spoof_lbls = []
    all_emo_lbls = []
    all_systems = []
    all_paths = []

    t0 = time.time()
    print("Running forward passes across all models simultaneously...")
    with torch.no_grad():
        for b_idx, batch in enumerate(loader):
            inp = batch["wav"].to(device)

            for m_cfg, model in models:
                res = model(inp)
                if isinstance(res, tuple):
                    logits_spoof = res[1]
                else:
                    logits_spoof = res
                probs = torch.softmax(logits_spoof, dim=1)
                # P(bona_fide) score
                scores = probs[:, 1].cpu().numpy().tolist()
                all_scores[m_cfg["name"]].extend(scores)

            all_spoof_lbls.extend(batch["spoof_label"].numpy().tolist())
            all_emo_lbls.extend(batch["emotion_label"].numpy().tolist())
            all_systems.extend(batch["system"])
            all_paths.extend(batch["path"])

            if (b_idx + 1) % 100 == 0 or (b_idx + 1) == len(loader):
                elapsed = time.time() - t0
                n_done = len(all_spoof_lbls)
                rate = n_done / elapsed if elapsed > 0 else 0
                print(f"Processed {n_done}/{len(test_dataset)} samples ({rate:.1f} samples/s)")

    print(f"\nInference completed in {time.time() - t0:.1f}s.")

    emo_names = [INV_EMOTION_MAP.get(e, "unknown") for e in all_emo_lbls]
    spoof_arr = np.array(all_spoof_lbls)

    eval_results = {}
    main_rows = []
    per_emo_rows = []
    per_sys_rows = []
    bar_data = {}

    for m_cfg, _ in models:
        name = m_cfg["name"]
        short = m_cfg["short_name"]
        scores_arr = np.array(all_scores[name])

        res = evaluate_predictions(
            scores=scores_arr,
            spoof_labels=spoof_arr,
            emotion_labels=emo_names,
            systems=all_systems,
            compute_ci=True
        )
        eval_results[name] = res

        # Compute accuracy at threshold
        thresh = res["threshold"]
        pred_bona = (scores_arr >= thresh).astype(int)
        acc = float(np.mean(pred_bona == spoof_arr)) * 100.0
        res["accuracy"] = acc

        # Load probe accuracy if available
        pr_acc = "N/A"
        if m_cfg["has_probe"] and m_cfg["probe_file"]:
            pr_file = PROJECT_ROOT / m_cfg["probe_file"]
            if pr_file.exists():
                with open(pr_file) as f:
                    pr_data = json.load(f)
                    pr_acc = f"{pr_data.get('probe_accuracy', np.nan):.2f}%"

        est = res.get("emotion_stats", {})
        main_rows.append({
            "Model": name,
            "Accuracy (%)": f"{acc:.2f}",
            "Global EER (%)": f"{res['global_eer']:.2f}",
            "95% CI": f"[{res['ci_95'][0]:.2f}, {res['ci_95'][1]:.2f}]",
            "Emotion Mean EER (%)": f"{est.get('mean', 0.0):.2f}",
            "Emotion Std Sigma (%)": f"{est.get('sigma', 0.0):.2f}",
            "Emotion Range (%)": f"{est.get('range', 0.0):.2f}",
            "Probe Accuracy (%)": pr_acc.replace("%", "")
        })

        # Per-emotion accuracies & EERs
        emo_row = {"Model": name}
        bar_data[name] = {}
        for emo in ["neutral", "happy", "angry", "sad", "surprise"]:
            e_eer = res["per_emotion"].get(emo, 0.0)
            bar_data[name][emo] = e_eer
            emo_row[emo.capitalize()] = f"{e_eer:.2f}%"
        per_emo_rows.append(emo_row)

        # Per-system row
        sys_row = {"Model": name}
        for s in ["S3", "S4", "S5", "S6", "S7"]:
            sys_row[s] = f"{res['per_system'].get(s, 0.0):.2f}%"
        per_sys_rows.append(sys_row)

        # Save eval_test.json in model's run directory
        run_dir = PROJECT_ROOT / Path(m_cfg["ckpt"]).parent
        clean_ev = {
            "global_eer": res["global_eer"],
            "accuracy": acc,
            "threshold": res["threshold"],
            "ci_95": list(res["ci_95"]),
            "n_bonafide": res["n_bonafide"],
            "n_spoof": res["n_spoof"],
            "per_emotion": res["per_emotion"],
            "per_system": res["per_system"],
            "emotion_stats": res.get("emotion_stats", {})
        }
        with open(run_dir / "eval_test.json", "w") as f:
            json.dump(clean_ev, f, indent=2)

    # Save CSVs
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    df_main = pd.DataFrame(main_rows)
    df_main.to_csv(results_dir / "main_table.csv", index=False)
    print("\nSaved results/main_table.csv:")
    print(df_main.to_string(index=False))

    df_emo = pd.DataFrame(per_emo_rows)
    df_emo.to_csv(results_dir / "per_emotion_table.csv", index=False)
    print("\nSaved results/per_emotion_table.csv:")
    print(df_emo.to_string(index=False))

    df_sys = pd.DataFrame(per_sys_rows)
    df_sys.to_csv(results_dir / "per_system_table.csv", index=False)
    print("\nSaved results/per_system_table.csv:")
    print(df_sys.to_string(index=False))

    # Update bar chart
    plot_per_emotion_eer_bar(bar_data, PROJECT_ROOT / "analysis" / "per_emotion_eer_bar.png")

    print("\nEvaluation and table export complete!")


if __name__ == "__main__":
    main()
