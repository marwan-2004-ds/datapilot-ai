# DataPilot AI

**[Try it live](https://datapilot-marwan.streamlit.app)**

<img src="assets/icon.png" width="96" alt="DataPilot AI icon">

Turn a raw CSV or Excel file into a quality report, cleaned data, charts, findings and a predictive model in one click, then automate it for every new file.

## Hand-over and discovery

- **Find data**: describe the need in Arabic or English; searches Hugging Face, UCI and the World Bank.
- **Transform**: filter, calculate, split dates, rename, drop and group, or export an ML-ready table.
- **Deep learning**: a four-layer network (scikit-learn) with training curves, compared with the other models.
- **One ZIP**: Excel workbook with charts, web report, cleaned data, model card and a Power BI project (`.pbip`).
- **Visualization**: a library of 47 chart types (comparison, distribution, relationship, time, part of a whole, flow, maps).
- **Analysis steps**: every operation done to the data, explained, in the app and in the reports.
- **Change log**: every cell and row the cleaning changed, with the value before and after (`changes.csv`).
- **Autopilot** in the app, and `python -m datapilot watch` for folders.

- **Open in Power BI** (local app on Windows with Power BI Desktop): one button, or a sidebar switch to do it after each analysis. Press **Refresh now** in Power BI to load the data.

Checked with Power BI Desktop 2.149 on the demo dataset; the ZIP also includes a manual fallback.

## Features

- **Model lab**: choose regression, classification or clustering, pick the algorithm and its settings, and compare your runs.
- **Network designer**: choose layers, neurons, activation, optimizer, learning rate and epochs.
- **Plot my features**: pick one, two, three or more columns and choose from the plots that suit them.
- **Data quality**: type detection, quality score, replayable JSON cleaning recipe
- **Analysis**: plain-language findings, automatic and custom charts, anomaly detection (Isolation Forest)
- **AutoML**: baseline vs. linear vs. random forest vs. gradient boosting vs. a small neural network, held-out metrics, permutation importance
- **Decision lab**: what-if simulator, group fairness audit, model card, backtested forecasting
- **Privacy shield**: finds personal data, pseudonymises it, and hides it from the AI chat
- **Compare my work**: a fair hidden-test challenge for your own ML/DL model, plus cleaning and analysis comparison
- **Monitoring**: scoring of new rows with a data-drift check (PSI)
- **Ask your data**: Claude with a fixed set of validated tools; offline fallback for simple English/Arabic questions
- **Automation**: CLI and watch-folder; HTML report

## Run
Windows: double-click `run.bat`, or run `create_shortcut.ps1` once to get a desktop icon.

```
pip install -r requirements.txt
streamlit run app.py
```
Command line:
```
python -m datapilot sample
python -m datapilot run sample_data/customers.csv
python -m datapilot watch inbox
python -m datapilot predict outputs/<run>/model.joblib new.csv
```
Docker: `docker build -t datapilot .` then `docker run -p 8501:8501 datapilot`.
AI chat: set `ANTHROPIC_API_KEY` or paste a key in the sidebar.

## Design decisions
- **No data leakage**: only structural cleaning happens before the train/test split; imputation and scaling are fitted inside cross-validation. Columns that reproduce the target are excluded.
- **No generated code is executed**: the assistant can only call whitelisted functions. Tool results (which can include a few rows) are sent to the API.
- **One engine, three front ends**: GUI, CLI and watcher share `run_pipeline`.

## Limits
Free-text columns are not used as model features; models train on at most 20,000 rows; the HTML report loads Plotly from a CDN; only open `model.joblib` files you created.

## Tests
```
python -m pytest -q
```
