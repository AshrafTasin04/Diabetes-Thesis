# Identifying the Key Risk Factors of Diabetes Among Regional Populations Using Geographical Data and Feature Selection Techniques

Final Year Design Project (thesis), Department of Computer Science and Engineering, Daffodil International University.

This repository holds the final thesis report and all the code behind its results, so that every figure and
table can be checked and re-run.

**Read the report:** [`report/Thesis_Report_Diabetes_Risk_Factors.pdf`](report/Thesis_Report_Diabetes_Risk_Factors.pdf)
(the Word version is in the same folder).

**See the code with all outputs, no setup needed:** open
[`notebooks/Thesis_Report_All_Code.ipynb`](notebooks/Thesis_Report_All_Code.ipynb) on GitHub, or download
[`notebooks/Thesis_Report_All_Code.html`](notebooks/Thesis_Report_All_Code.html) and open it in a browser.

**Run it yourself:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AshrafTasin04/diabetes-risk-factors-thesis/blob/main/notebooks/Thesis_Report_All_Code.ipynb)

## Repository contents

| Path | What it is |
| --- | --- |
| `report/` | Final thesis report (PDF and DOCX). |
| `notebooks/Thesis_Report_All_Code.ipynb` | **Main notebook.** All the code behind the report, already executed with outputs. Each heading names the report Figure or Table it produces (for example "Figure 4.7" or "Table 4.15"). Step 17 compares the key numbers of the run with the report. |
| `notebooks/Thesis_Report_All_Code.html` | The same notebook as a web page, for reading without Jupyter or Colab. |
| `notebooks/figures/` | Every figure produced by the main notebook, named by report figure number. The figures in the report were redrawn at print size from these same results. |
| `notebooks/results/` | Every result table produced by the main notebook (CSV), named by report table number. `check_against_report.csv` is the Step 17 comparison. |
| `notebooks/data/` | Input data for the notebooks (see [Data](#data)). |
| `notebooks/extra/Bangladesh_Diabetes_Map_Colab.ipynb` | Interactive district map of Bangladesh (Section 4.4.2 of the report). It uses the Stacking model, as the report explains; the final AdaBoost model can be loaded the same way. |
| `notebooks/extra/Thesis_Pipeline_Earlier.ipynb` | Earlier version of the full pipeline, kept for reference. It selected models with 5-fold CV (final models Stacking and CatBoost). The report's final numbers come from the main notebook, not this one. |
| `web_app/` | Streamlit web prototype (Section 4.4.1): predicts diabetes risk for one person and explains it with SHAP. It uses models saved during development (Logistic Regression, Decision Tree, Random Forest, XGBoost), as the report states. |
| `requirements.txt` | Python packages for running the notebooks locally. |
| `archive/Phase 2 New (old)/` | Files uploaded earlier in the project (old report draft and an earlier, quicker run). Superseded by the files above; kept only for history. |

## Final results (held-out test sets)

| Dataset | Final model (selected by 10-fold CV) | Accuracy | Balanced accuracy | ROC AUC |
| --- | --- | --- | --- | --- |
| Regional (11,500 records) | AdaBoost, threshold 0.52 | 0.891 | 0.945 | 0.963 |
| UCI Sylhet (520 records) | Soft Voting, threshold 0.68 | 0.824 | 0.871 | 0.971 |

Source: `notebooks/results/Table12_final_models.csv` (Table 4.10 in the report).

## How to run the main notebook in Google Colab

1. Click the **Open in Colab** badge above.
2. Choose **Runtime > Run all**. The first cell installs the extra packages.
3. Step 0b connects Google Drive and shows a **Choose Files** button. Download these four files from
   `notebooks/data/` in this repository and select them together:
   `diabetes_dataset_11500.csv`, `diabetes_data_upload.csv`, `data_extended.csv`, `bd_districts.geojson`.
   They are saved to `My Drive/thesis_diabetes/data/`, so you upload them only once.
4. A full run takes about 30 to 60 minutes (14 models are tuned and evaluated with 5-fold and 10-fold CV).
   Results and figures are written to `My Drive/thesis_diabetes/`.

The map notebook in `notebooks/extra/` runs the same way and asks for `diabetes_dataset_11500.csv`
(or `Bangladesh_64_Districts_Diabetes_Synthetic.xlsx`).

## How to run the web prototype

```
cd web_app
pip install -r requirements.txt
streamlit run app.py
```

The app reads the saved models in `web_app/models/`, the result tables in `web_app/results/`, and the
cleaned data in `web_app/data/`. It is for research and teaching only and does not give a diagnosis.

## Data

| File | Source |
| --- | --- |
| `diabetes_data_upload.csv` | Early Stage Diabetes Risk Prediction dataset (Sylhet, Bangladesh, 520 records), UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/529/early+stage+diabetes+risk+prediction+dataset (Islam et al., 2020). |
| `diabetes_dataset_11500.csv` | Regional dataset (11,500 records) obtained by the project group. It has no published source, and as Section 3.2.1 of the report states, it may have been synthetically generated. Results on it should be read with that in mind. |
| `data_extended.csv` | The regional dataset with 19 added lifestyle columns, used for the lifestyle analysis (Section 4.3.8). Same provenance as the regional dataset. |
| `Bangladesh_64_Districts_Diabetes_Synthetic.xlsx` | Synthetic district-level dataset used only as an alternative input to the map notebook. |
| `bd_districts.geojson` | Bangladesh district boundaries from geoBoundaries (gbOpen BGD, CC BY 4.0), dissolved to the 64 districts. |
| `clean_*.csv`, `*_split.csv` | Cleaned data and train/test split written by the pipeline (inputs to the web app). |

## Citation

If you use this work, please cite the thesis report in `report/`.
