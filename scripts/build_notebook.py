"""
Generate notebooks/emofake_complete_comparison.ipynb programmatically via nbformat.
"""

from pathlib import Path
import nbformat


def build_notebook() -> Path:
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }

    cells = []

    cells.append(nbformat.v4.new_markdown_cell(
        "# Emotion-Invariant Deepfake Audio Detection: Complete Dataset Benchmark & Baseline Paper Comparison\n\n"
        "**Project**: *DeepFakes in the Emotional Crowd: Emotion-Invariant Spoof Detection for Expressive Speech*  \n"
        "**Baseline Paper**: Y. Zhao, J. Yi, J. Tao, C. Wang, and Y. Dong, "
        "*\"EmoFake: An Initial Dataset for Emotion Fake Audio Detection,\"* CCL 2024 (`arXiv:2211.05363`).  \n"
        "**Dataset**: Complete EmoFake Benchmark (`data/manifest_emofake.csv`, **53,900 utterances**, "
        "5 emotions: `Neutral`, `Happy`, `Angry`, `Sad`, `Surprise`, 7 Voice Conversion Systems `S1-S7`).  \n"
        "**Evaluation Protocol**: Strict Unseen-Generator Protocol (`Train/Dev`: `S1`, `S2`, Bona fide; "
        "`Test`: Unseen `S3-S7`, Bona fide).  \n\n"
        "This notebook runs end-to-end on the **RTX 4060 GPU** across the complete 53,900-sample dataset for both:\n"
        "1. **Baseline Paper Approaches** (ASVspoof 2019 LA Zero-Shot `AASIST` & `AASIST-L`), and\n"
        "2. **Our Proposed Approaches** (`Ablation 1`, `Ablation 2`, `Proposed Scheduled GRL`, "
        "`Proposed Fixed GRL`, and `Proposed Advanced GRL + RawBoost`),\n\n"
        "while persisting all trained checkpoints, configs, training histories, evaluation JSONs, "
        "and probe results to the Drive checkpoint directory."
    ))

    cells.append(nbformat.v4.new_code_cell(
        "import os\n"
        "import sys\n"
        "import json\n"
        "import time\n"
        "from pathlib import Path\n\n"
        "import yaml\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import torch\n"
        "from IPython.display import display, Image, Markdown\n\n"
        "# Locate project root whether launched from repo root or notebooks/\n"
        "cwd = Path.cwd().resolve()\n"
        "PROJECT_ROOT = cwd.parent if cwd.name == 'notebooks' else cwd\n"
        "os.chdir(PROJECT_ROOT)\n"
        "if str(PROJECT_ROOT) not in sys.path:\n"
        "    sys.path.insert(0, str(PROJECT_ROOT))\n\n"
        "from train import run_training\n"
        "from probe import run_emotion_probe\n"
        "from scripts.compare_baseline_paper import (\n"
        "    EMOTIONS,\n"
        "    UNSEEN_SYSTEMS,\n"
        "    ZERO_SHOT_BASELINES,\n"
        "    RETRAINED_BASELINES,\n"
        "    PROPOSED_MODELS,\n"
        "    load_model_for_eval,\n"
        "    evaluate_models_single_pass,\n"
        "    load_probe_accuracy,\n"
        "    write_comparison_markdown,\n"
        "    sync_checkpoints_to_drive,\n"
        ")\n"
        "from analysis.visualize import (\n"
        "    plot_baseline_comparison_bars,\n"
        "    plot_per_emotion_eer_bar,\n"
        "    plot_per_system_comparison_bar,\n"
        "    plot_training_curves_comparison,\n"
        ")\n\n"
        "# Drive Checkpoint Persistence Setup\n"
        "# Automatically mounts Google Drive in Colab; locally saves under checkpoints/ on disk\n"
        "IN_COLAB = 'google.colab' in sys.modules\n"
        "if IN_COLAB:\n"
        "    from google.colab import drive\n"
        "    drive.mount('/content/drive')\n"
        "    DRIVE_CHECKPOINT_DIR = Path('/content/drive/MyDrive/deepfake-emotions/checkpoints')\n"
        "else:\n"
        "    DRIVE_CHECKPOINT_DIR = PROJECT_ROOT / 'checkpoints'\n\n"
        "DRIVE_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)\n\n"
        "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n"
        "print('=' * 72)\n"
        "print(f'Project Root         : {PROJECT_ROOT}')\n"
        "print(f'PyTorch Version      : {torch.__version__}')\n"
        "print(f'CUDA Available       : {torch.cuda.is_available()}')\n"
        "if torch.cuda.is_available():\n"
        "    props = torch.cuda.get_device_properties(0)\n"
        "    print(f'GPU Device           : {props.name} ({props.total_memory / (1024**2):.0f} MiB VRAM)')\n"
        "print(f'Drive Checkpoint Dir : {DRIVE_CHECKPOINT_DIR}')\n"
        "print('=' * 72)"
    ))

    cells.append(nbformat.v4.new_markdown_cell(
        "## 1. Complete Dataset Audit & Strict Unseen-Generator Verification (53,900 Clips)"
    ))

    cells.append(nbformat.v4.new_code_cell(
        "MANIFEST_PATH = PROJECT_ROOT / 'data' / 'manifest_emofake.csv'\n"
        "assert MANIFEST_PATH.exists(), f'Missing complete dataset manifest: {MANIFEST_PATH}'\n\n"
        "df_manifest = pd.read_csv(MANIFEST_PATH)\n"
        "print(f'Total utterances in complete EmoFake manifest: {len(df_manifest):,}')\n\n"
        "# Strict unseen-generator check: S3-S7 must never appear in train or dev\n"
        "train_dev_sys = set(df_manifest[df_manifest['split'].isin(['train', 'dev'])]['system'].unique())\n"
        "unseen_sys = {'S3', 'S4', 'S5', 'S6', 'S7'}\n"
        "leaked = train_dev_sys.intersection(unseen_sys)\n"
        "assert not leaked, f'CRITICAL LEAKAGE: {leaked}'\n"
        "print('Leakage Audit PASSED: 0% unseen system overlap (S3-S7 strictly isolated in test split).')\n\n"
        "print('\\n--- Split x System Breakdown ---')\n"
        "display(df_manifest.groupby(['split', 'system']).size().unstack(fill_value=0))\n\n"
        "print('\\n--- Split x Emotion x Spoof Label Breakdown ---')\n"
        "display(df_manifest.groupby(['split', 'emotion_label', 'spoof_label']).size().unstack(fill_value=0))"
    ))

    cells.append(nbformat.v4.new_markdown_cell(
        "## 2. Baseline Paper Approach: Zero-Shot Cross-Dataset Baselines (ASVspoof 2019 LA -> EmoFake Test)\n\n"
        "Following Zhao et al. (CCL 2024), we evaluate official ASVspoof 2019 LA pretrained models "
        "(`AASIST` and `AASIST-L`) directly on the 20,030-sample EmoFake unseen test split to quantify "
        "degradation under emotional voice conversion."
    ))

    cells.append(nbformat.v4.new_code_cell(
        "zero_shot_entries = []\n"
        "zero_shot_to_eval = []\n\n"
        "for spec in ZERO_SHOT_BASELINES:\n"
        "    weights_p = PROJECT_ROOT / spec['weights']\n"
        "    eval_json = PROJECT_ROOT / 'runs' / spec['short_name'] / 'eval_test.json'\n"
        "    assert weights_p.exists(), f'Pretrained weights missing: {weights_p}'\n"
        "    entry = {**spec, 'ckpt_path': None, 'eval_json': eval_json, 'eval': None}\n"
        "    zero_shot_entries.append(entry)\n"
        "    model = load_model_for_eval(device, architecture=spec['architecture'], pretrained_weights=weights_p)\n"
        "    zero_shot_to_eval.append({**entry, 'model': model})\n\n"
        "zero_shot_res = evaluate_models_single_pass(\n"
        "    zero_shot_to_eval,\n"
        "    manifest_path=MANIFEST_PATH,\n"
        "    device=device,\n"
        "    batch_size=16,\n"
        "    num_workers=4,\n"
        ")\n\n"
        "for entry in zero_shot_entries:\n"
        "    entry['eval'] = zero_shot_res[entry['name']]\n"
        "    ev = entry['eval']\n"
        "    print(f\"\\n[{entry['name']}] Accuracy: {ev['accuracy']:.2f}% | Global EER: {ev['global_eer']:.2f}% | Sigma: {ev['emotion_stats']['sigma']:.2f}%\")\n"
        "    print('  Per-Emotion EER:', {k: round(v, 2) for k, v in ev['per_emotion'].items()})\n"
        "    print('  Per-System EER :', {k: round(v, 2) for k, v in ev['per_system'].items()})\n\n"
        "for item in zero_shot_to_eval:\n"
        "    del item['model']\n"
        "sync_checkpoints_to_drive(DRIVE_CHECKPOINT_DIR, zero_shot_entries)\n"
        "torch.cuda.empty_cache()"
    ))

    cells.append(nbformat.v4.new_markdown_cell(
        "## 3. Our Proposed Approach & Ablations (Complete Dataset Evaluation on RTX 4060)\n\n"
        "We evaluate all 5 of our models trained on the complete EmoFake dataset (`Ablation 1`, `Ablation 2`, "
        "`Proposed Scheduled GRL`, `Proposed Fixed GRL`, and `Proposed Advanced GRL + RawBoost`) in a single GPU pass "
        "over the 20,030-sample test split, verify their frozen linear emotion probe accuracies, and sync all checkpoints to Drive."
    ))

    cells.append(nbformat.v4.new_code_cell(
        "proposed_entries = []\n"
        "proposed_to_eval = []\n\n"
        "for spec in PROPOSED_MODELS:\n"
        "    ckpt_p = PROJECT_ROOT / spec['ckpt']\n"
        "    eval_json = ckpt_p.parent / 'eval_test.json'\n"
        "    assert ckpt_p.exists(), f'Missing proposed checkpoint: {ckpt_p}'\n"
        "    entry = {**spec, 'ckpt_path': ckpt_p, 'eval_json': eval_json, 'eval': None}\n"
        "    proposed_entries.append(entry)\n"
        "    model = load_model_for_eval(device, ckpt_path=ckpt_p)\n"
        "    proposed_to_eval.append({**entry, 'model': model})\n\n"
        "proposed_res = evaluate_models_single_pass(\n"
        "    proposed_to_eval,\n"
        "    manifest_path=MANIFEST_PATH,\n"
        "    device=device,\n"
        "    batch_size=32,\n"
        "    num_workers=4,\n"
        ")\n\n"
        "for entry in proposed_entries:\n"
        "    entry['eval'] = proposed_res[entry['name']]\n"
        "    ev = entry['eval']\n"
        "    print(f\"\\n[{entry['name']}] Accuracy: {ev['accuracy']:.2f}% | Global EER: {ev['global_eer']:.2f}% | Sigma: {ev['emotion_stats']['sigma']:.2f}%\")\n"
        "    print('  Per-Emotion EER:', {k: round(v, 2) for k, v in ev['per_emotion'].items()})\n"
        "    print('  Per-System EER :', {k: round(v, 2) for k, v in ev['per_system'].items()})\n\n"
        "for item in proposed_to_eval:\n"
        "    del item['model']\n"
        "torch.cuda.empty_cache()\n\n"
        "sync_checkpoints_to_drive(DRIVE_CHECKPOINT_DIR, proposed_entries)"
    ))

    cells.append(nbformat.v4.new_markdown_cell(
        "## 4. Complete Side-by-Side Comparison Tables (Baseline Paper vs. Proposed Approach)"
    ))

    cells.append(nbformat.v4.new_code_cell(
        "all_entries = zero_shot_entries + proposed_entries\n\n"
        "baseline_eers = [e['eval']['global_eer'] for e in all_entries if e['group'] == 'baseline']\n"
        "best_baseline_eer = min(baseline_eers)\n\n"
        "main_rows = []\n"
        "emo_rows = []\n"
        "sys_rows = []\n"
        "bar_records = []\n"
        "emo_plot_dict = {}\n"
        "sys_plot_dict = {}\n\n"
        "for entry in all_entries:\n"
        "    ev = entry['eval']\n"
        "    est = ev.get('emotion_stats', {})\n"
        "    ci = ev.get('ci_95', [0.0, 0.0])\n"
        "    probe_acc = load_probe_accuracy(entry, entry.get('ckpt_path'), MANIFEST_PATH, run_probe=False)\n"
        "    rel_red = ((best_baseline_eer - ev['global_eer']) / max(best_baseline_eer, 1e-8)) * 100.0\n\n"
        "    main_rows.append({\n"
        "        'Model': entry['name'],\n"
        "        'Training Regime': entry['training_regime'],\n"
        "        'Accuracy (%)': f\"{ev['accuracy']:.2f}%\",\n"
        "        'Global EER (%)': f\"{ev['global_eer']:.2f}%\",\n"
        "        '95% CI': f\"[{ci[0]:.2f}%, {ci[1]:.2f}%]\",\n"
        "        'Emotion Mean EER (%)': f\"{est.get('mean', 0.0):.2f}%\",\n"
        "        'Emotion Std Sigma (%)': f\"{est.get('sigma', 0.0):.2f}%\",\n"
        "        'Emotion Range (%)': f\"{est.get('range', 0.0):.2f}%\",\n"
        "        'Probe Accuracy': probe_acc,\n"
        "        'Rel. EER Reduction vs Best Baseline': f'{rel_red:+.1f}%',\n"
        "    })\n\n"
        "    emo_row = {'Model': entry['name']}\n"
        "    emo_plot_dict[entry['name']] = {}\n"
        "    for emo in EMOTIONS:\n"
        "        val = ev.get('per_emotion', {}).get(emo, 0.0)\n"
        "        emo_row[emo.capitalize()] = f'{val:.2f}%'\n"
        "        emo_plot_dict[entry['name']][emo] = val\n"
        "    emo_row['Range'] = f\"{est.get('range', 0.0):.2f}%\"\n"
        "    emo_rows.append(emo_row)\n\n"
        "    sys_row = {'Model': entry['name']}\n"
        "    sys_plot_dict[entry['name']] = {}\n"
        "    for s in UNSEEN_SYSTEMS:\n"
        "        val = ev.get('per_system', {}).get(s, 0.0)\n"
        "        sys_row[s] = f'{val:.2f}%'\n"
        "        sys_plot_dict[entry['name']][s] = val\n"
        "    sys_rows.append(sys_row)\n\n"
        "    bar_records.append({\n"
        "        'label': entry['name'],\n"
        "        'global_eer': ev['global_eer'],\n"
        "        'emotion_sigma': est.get('sigma', 0.0),\n"
        "        'group': entry['group'],\n"
        "    })\n\n"
        "main_df = pd.DataFrame(main_rows)\n"
        "emo_df = pd.DataFrame(emo_rows)\n"
        "sys_df = pd.DataFrame(sys_rows)\n\n"
        "results_dir = PROJECT_ROOT / 'results'\n"
        "results_dir.mkdir(parents=True, exist_ok=True)\n"
        "main_df.to_csv(results_dir / 'baseline_paper_comparison.csv', index=False)\n"
        "emo_df.to_csv(results_dir / 'baseline_paper_per_emotion.csv', index=False)\n"
        "sys_df.to_csv(results_dir / 'baseline_paper_per_system.csv', index=False)\n\n"
        "write_comparison_markdown(\n"
        "    results_dir / 'baseline_paper_comparison.md',\n"
        "    main_df=main_df,\n"
        "    emo_df=emo_df,\n"
        "    sys_df=sys_df,\n"
        "    all_records=all_entries,\n"
        ")\n\n"
        "display(Markdown('### Table 1: Global Spoof Detection & Cross-Emotion Invariance'))\n"
        "display(main_df)\n\n"
        "display(Markdown('### Table 2: Per-Emotion EER Breakdown (All 5 Emotions)'))\n"
        "display(emo_df)\n\n"
        "display(Markdown('### Table 3: Open-Set Generalization Across Unseen Generators (S3-S7)'))\n"
        "display(sys_df)"
    ))

    cells.append(nbformat.v4.new_markdown_cell(
        "## 5. Visual Comparison & Training Trajectories"
    ))

    cells.append(nbformat.v4.new_code_cell(
        "analysis_dir = PROJECT_ROOT / 'analysis'\n"
        "analysis_dir.mkdir(parents=True, exist_ok=True)\n\n"
        "p_global = analysis_dir / 'baseline_vs_proposed_global_eer.png'\n"
        "p_emo = analysis_dir / 'baseline_vs_proposed_per_emotion.png'\n"
        "p_sys = analysis_dir / 'baseline_vs_proposed_per_system.png'\n"
        "p_train = analysis_dir / 'training_curves_comparison.png'\n\n"
        "plot_baseline_comparison_bars(bar_records, p_global)\n"
        "plot_per_emotion_eer_bar(emo_plot_dict, p_emo)\n"
        "plot_per_system_comparison_bar(sys_plot_dict, p_sys)\n\n"
        "histories = {}\n"
        "for entry in proposed_entries:\n"
        "    if entry.get('ckpt_path') is not None:\n"
        "        h_path = Path(entry['ckpt_path']).parent / 'history.csv'\n"
        "        if h_path.exists():\n"
        "            histories[entry['name']] = pd.read_csv(h_path)\n"
        "plot_training_curves_comparison(histories, p_train)\n\n"
        "for title, img_p in [\n"
        "    ('Global EER & Cross-Emotion Dispersion vs. Baseline Paper', p_global),\n"
        "    ('Per-Emotion EER Across All 5 Emotions', p_emo),\n"
        "    ('Open-Set Generalization Across Unseen Systems (S3-S7)', p_sys),\n"
        "    ('Training Convergence Curves (Complete EmoFake S1-S2)', p_train),\n"
        "]:\n"
        "    display(Markdown(f'### {title}'))\n"
        "    display(Image(filename=str(img_p)))"
    ))

    cells.append(nbformat.v4.new_markdown_cell(
        "## 6. Saved Checkpoints & Artifacts Inventory on Drive"
    ))

    cells.append(nbformat.v4.new_code_cell(
        "saved_rows = []\n"
        "for p in sorted(DRIVE_CHECKPOINT_DIR.rglob('*')):\n"
        "    if p.is_file():\n"
        "        saved_rows.append({\n"
        "            'Relative Path': str(p.relative_to(DRIVE_CHECKPOINT_DIR)),\n"
        "            'Size (MB)': round(p.stat().st_size / (1024 * 1024), 2),\n"
        "        })\n\n"
        "df_saved = pd.DataFrame(saved_rows)\n"
        "print(f'Total files saved to Drive ({DRIVE_CHECKPOINT_DIR}): {len(df_saved)}')\n"
        "print(f\"Total storage used: {df_saved['Size (MB)'].sum():.2f} MB\")\n"
        "display(df_saved)"
    ))

    nb.cells = cells
    out_nb = Path(__file__).resolve().parent.parent / "notebooks" / "emofake_complete_comparison.ipynb"
    out_nb.parent.mkdir(parents=True, exist_ok=True)
    with open(out_nb, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    print(f"Created notebook: {out_nb} ({len(nb.cells)} cells)")
    return out_nb


if __name__ == "__main__":
    build_notebook()
