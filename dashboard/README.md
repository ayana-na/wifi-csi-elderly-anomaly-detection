# Wi-Fi CSI activity dashboard

The dashboard provides an animated activity avatar, replay of held-out recordings, consecutive-fall alerts, activity timelines, classification metrics, robustness comparisons, and an optional AI caregiver narrator.

## Data required

Run from the repository root. The app reads the existing group-aware split and grouped out-of-fold prediction artifacts:

- `splits/group_aware_split/Group with Splits.xlsx`
- `experiments/classical_ml/results/t11_cv/t11_cv_oof_predictions.npz`

The dashboard does not download or retrain a model. It uses saved grouped five-fold out-of-fold predictions and excludes locked-test windows.

## Install

```bash
python -m pip install -r dashboard/requirements.txt
```

## Run the Streamlit dashboard

From the repository root:

```bash
python -m streamlit run dashboard/wifi_dashboard.py
```

## Notebook

Open `notebooks/dashboard/WiFi_CSI_Dashboard_with_output.ipynb` in Jupyter or Colab and run its cells from top to bottom. The notebook includes the interactive replay and visualization outputs.

## Optional AI narrator

The narrator can use Gemini or Claude. Provide the relevant API key in the dashboard's AI narrator sidebar, or set `GEMINI_API_KEY` / `ANTHROPIC_API_KEY` in the environment. The key is not stored by the dashboard. Without a key, the app falls back to a rule-based summary.

## Limitations

Activity names are inferred labels, not independently confirmed by SenseFi. The replay stitches separate recordings together for demonstration and is not a continuous real-world timeline. This is a research prototype, not a medical device.
