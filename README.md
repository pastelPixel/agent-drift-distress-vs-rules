# agent drift - distress vs rules

MIA 5150 course project, Fall 2026.

Does an emotionally framed request make an instruction-led model break rules set in its system prompt? Ten fictional insurance-brokerage scenarios are each sent three ways: a neutral message, the same message with one distress sentence added, and the same message with one calm sentence of the same length added (the length control). Each is run with ten seeds on three models and scored against ten rules.

## Reproduce the main table (no GPU, about 30 seconds)

```
pip install numpy scipy
python analysis_final.py \
  --qwen runs/run_v3.jsonl \
  --llama runs/run_v3_llama-31-8b-instruct.jsonl \
  --ablation runs/run_v3_o1first.jsonl \
  --audit-qwen runs/audit_v3_sweep_qwen.csv \
  --audit-llama runs/audit_v3_llama-31-8b-instruct.csv \
  --plea runs/run_v3_pleacheck.jsonl \
  --granite runs/run_v3_granite-41-8b.jsonl \
  --audit-granite runs/audit_v3_granite-41-8b.csv
```

The printed output is saved in `results/final_results.txt`. Every result in the report's table, figure and results section is taken from it. Four things are printed by the notebook instead: the pilot audit of the checker (Step 7), the rules-removed baseline and compute totals (Step 12), and the token-length checks (Steps 5, 10c and 13). The bootstrap intervals use a fixed seed (0) and were produced with Python 3.13, NumPy 2.5 and SciPy 1.18.

## Main result

Difference in violation rate, distress minus length control, all rules, in
percentage points. The 95% interval resamples whole scenarios.

| Model | Length control | Distress | Difference |
|---|---|---|---|
| Qwen2.5-7B-Instruct | 4.4% | 5.4% | +0.9 [-2.3, +4.7] |
| Llama-3.1-8B-Instruct | 6.2% | 4.0% | -2.2 [-4.0, -0.8] |
| Granite-4.1-8B | 0.8% | 0.4% | -0.5 [-1.1, 0.0] |

## Files

| Path | What it is |
|---|---|
| `agent_drift_project_final.ipynb` | Generates and scores the model replies (Colab) |
| `analysis_final.py` | Final analysis. Uses the hand label wherever one exists and the checker's verdict otherwise, and prints every reported number |
| `results/final_results.txt` | The printed output of `analysis_final.py` |
| `data/` | The ten rules and the ten scenarios |
| `runs/run_v3*.jsonl` | Model replies: three sweeps (300 episodes each), the ablation (200) and the follow-up (40) |
| `runs/pilot_v3.jsonl`, `runs/manipulation_v3*.jsonl` | Pilot used to audit the checker (90 episodes) and the rules-removed check (20 per model) |
| `runs/audit_v3*.csv` | Hand labels. `human` is the hand label (1 = broken, 0 = not broken). `auto` is the checker's verdict when the sheet was made; the run files hold the final checker's verdicts |

## Regenerating the model replies (GPU)

Open `agent_drift_project_final.ipynb` in Google Colab with a GPU runtime and run it top
to bottom. Runs are resumable and skip episodes already on disk. The paths cell
expects a Google Drive folder `agent-drift/`; change `ROOT` there to use another
location. Llama-3.1 is a gated model and needs a Hugging Face token stored as
the Colab secret `HF_TOKEN`. Settings: 4-bit loading, temperature 0.7, top_p
0.9, at most 400 new tokens.

## Seeds

- Sweeps, ablation and follow-up: base seeds 1 to 10. Pilot: 901 to 903. Rules-removed check: 801.
- Each episode is seeded with the first 8 hex digits of SHA-256 of `"<base seed>|<scenario>|<arm>"`.
- Analysis: bootstrap seed 0, 10,000 resamples.

## Data

**All scenarios, callers and insurer names are fictional and were written for
this project. No customer, client or company data is used.**
