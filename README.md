# DS4021 Final Project: Predicting Global Temperature Anomalies

**Research question:** Can atmospheric greenhouse gas concentrations (CO2, CH4, and N2O), along with other climate indicators (both natural drivers and other greenhouse gases), accurately predict global temperature anomalies, and which model predicts best?

**Group 3:** Gelila Solomon, Prisha Bahl, Abel Addis

## Repository contents
This repository holds a descriptive analysis (exploratory plots and summary statistics), three individually trained and tuned modeling notebooks (ElasticNet and SVR, Random Forest and Gradient Boosting, and a PyTorch neural network), and a final reporting-set evaluation that fits the best model on the full training set and tests it on the reporting data.

The data are monthly observations from 1983 to 2008 of 10 numeric climate indicators (greenhouse gas concentrations, solar irradiance, aerosols, and El Niño index, among others) and the target `Temp` (global temperature anomaly, °C). `Data/climate_change.csv` is the original full dataset (308 observations). It was randomly split 80/20 (`random_state=42`) into `training_data.csv` (246 rows) and `reporting_data.csv` (62 rows). All models use the same training set and the same 5-fold shuffled cross-validation (`random_state=42`), and are compared on RMSE, MAE, and R².

## 1. Software and platform
- **Python:** 3.13
- **Environment:** Jupyter notebooks (JupyterLab 4.6.6, or VS Code with the Jupyter extension)
- **Packages:** pandas 3.1.1, numpy 2.5.5, scikit-learn 1.9.1, matplotlib 3.11.2, seaborn 0.13.2, PyTorch 2.15.0 (exact versions in `Data/requirements.txt`)
- **Operating system:** Windows 11 and macOS (members worked on different systems; the code is platform-independent)
- **To run:** `pip install -r Data/requirements.txt`, then open a notebook from the `NOTEBOOKS/` folder (data paths are relative: `../Data/training_data.csv`). **Note:** `02_EnsembleMethods_PrishaBahl.ipynb` defaults to `DATA_PATH = 'training_data.csv'` and `OUTPUT_DIR = 'OUTPUT'`. When running it from `NOTEBOOKS/`, change these two lines to `'../Data/training_data.csv'` and `'../OUTPUT'`, as described in its Setup section.
- **Reproducibility:** random seed 42 is used for the train/reporting split, the cross-validation folds, and the models.

## 2. Documentation map
```
DS4021_Final_Project/
├── README.md
├── final_report.pdf
├── Data/
│   ├── climate_change.csv
│   ├── reporting_data.csv
│   ├── requirements.txt
│   └── training_data.csv       
├── NOTEBOOKS/
│   ├── 01_descriptive_analysis.ipynb
│   ├── 02_EnsembleMethods_PrishaBahl.ipynb
|   ├── 03_Final_Reporting-Set_Evaluation.ipynb           
│   ├── Student1_ElasticNet_SVR_AbelAddis.ipynb  
│   └── Student3_PyTorch_GelilaSolomon.ipynb      
└── OUTPUT/
    ├── cv_best_ensemble_models.csv
    └── final_reporting_results.csv                   
```

## 3. Group member responsibilities
| Group member | Assigned modeling task | Notebook |
|---|---|---|
| Abel Addis (Student 1) | Penalized linear model (ElasticNet) and Support Vector Machine (SVR) | `Student1_ElasticNet_SVR_AbelAddis.ipynb` |
| Prisha Bahl (Student 2) | Two ensemble methods: Random Forest (bagging) and Gradient Boosting (boosting) | `02_EnsembleMethods_PrishaBahl.ipynb` |
| Gelila Solomon (Student 3) | One neural network implemented and trained in PyTorch | `Student3_PyTorch_GelilaSolomon.ipynb` |


