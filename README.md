# MachineLearningStats

A Python desktop application for statistical data assessment, regression modelling, and Gaussian-Copula Monte Carlo feature-selection analysis.

**Developed by A. M. Sadek, PhD.**

## Main features

- Import and inspect datasets.
- Examine distributions, correlations, and potential outliers.
- Fit probability distributions to individual variables.
- Train and compare regression models.
- Generate synthetic regression problems.
- Perform reference Monte Carlo feature-selection analysis (Ref-GCMC).
- Apply the developed GCMC using selected regression models.
- Visualize feature weights and baseline/perturbed response distributions.
- Save projects and export figures.

## Requirements

The development environment uses Windows and Python 3.14. Other environments have not yet been verified.

The required Python packages and recorded development versions are listed in `requirements.txt`.

This is a desktop application. Download and run it locally; the application does not run directly on the GitHub webpage.

## Installation

1. Select **Code → Download ZIP** on this repository page.
2. Extract the downloaded ZIP.
3. Open a PowerShell terminal in the extracted project folder.
4. Run these commands:

```powershell
# Create an isolated environment using Python 3.14.
py -3.14 -m venv .venv
# Update pip.
.\.venv\Scripts\python.exe -m pip install --upgrade pip
# Install the application dependencies.
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# Register the environment as a Jupyter kernel.
.\.venv\Scripts\python.exe -m ipykernel install --user --name machinelearningstats --display-name "MachineLearningStats"
# Start JupyterLab from the project folder.
.\.venv\Scripts\python.exe -m jupyter lab
```

These commands use the environment directly; activation is not required.

## Starting the application

1. In JupyterLab, open `MachineLearningStats.ipynb`.
2. Select the **MachineLearningStats** kernel.
3. Run the application startup cell.
4. The application opens in a separate desktop window.

Alternatively, open the project folder and notebook in VS Code, select the same kernel, and run the startup cell.

Keep the notebook kernel running while using the application.

Keep the `.py` modules, `.ui` files, and required image in their original locations. Start the notebook from the project folder so it can locate the interface files.

## Preparing your dataset

For Excel input:

- Each row represents an observation.
- The first row contains column names.
- Each input feature occupies one column.
- The response variable must be the **last column**.
- The data used for modelling should be numerical.

For example, a dataset with five input features should have the columns:

`x1, x2, x3, x4, x5, y`

## Basic workflow

### 1. Import or generate data

Use **Import Data** to open an Excel dataset or a supported `.mlstats` project.

Alternatively, use **Create Problem** to generate a synthetic regression problem with a stored mathematical response function.

### 2. Assess data quality

Use the data-quality controls to inspect distributions, correlations, outliers, and other available representations.

Review observations before removing them: extreme values may be valid observations.

### 3. Train regression models

Open the regression-model toolbox, select a learner, configure its parameters and validation settings, and train the model.

Compare the available performance results using RMSE and R-squared. Select the trained models you want to use in GCMC.

### 4. Apply GCMC

In the regression window, open the Monte Carlo feature-selection operation.

Configure the perturbation factor, Monte Carlo sample size, selection threshold, and other available settings. Run the analysis and inspect the model-specific and aggregated feature weights.

Enable the response-distribution plotting option when you want to compare baseline and perturbed predictions.

### 5. Compare with reference features

For an app-generated problem, run **Standard MC-FSA / Ref-GCMC** to evaluate reference feature sensitivities.

Choose the appropriate reference source when comparing feature-selection results.

For ordinary imported data without reference informative features, select **None** as the ground-truth source. Precision, recall, and F1-score require an available reference set.

## Interpreting feature weights

GCMC evaluates the ratio of the perturbed response standard deviation to the corresponding model-predicted baseline standard deviation.

- A value above one indicates increased response dispersion.
- A value near one indicates little change in dispersion.
- A value below one indicates reduced dispersion.

These weights measure sensitivity to the specified perturbation. They are not percentages of explained variance, and a value near one does not prove that a feature has no effect on the response.

Results depend on the data, fitted distributions, regression models, perturbation settings, and selection criterion.

## Saving results

Use the application's save controls to save supported project information or export data.

Saved fitted models may require compatible package versions when reopened. Only open serialized project files from sources you trust.

## Troubleshooting

- **Missing module:** Check that the correct notebook kernel is selected and that dependencies were installed in that environment.
- **Missing interface or image:** Run from the project folder and retain the supplied filenames.
- **Frozen or missing GUI:** Restart the kernel and run the startup cell. Keep the PyQt6/Qt event-loop initialization enabled.
- **Autoreload error:** The `%load_ext autoreload` and `%reload_ext autoreload` lines are development conveniences and can be commented out.
- **No reference formula:** Ref-GCMC requires the stored mathematical function of an app-generated problem; importing an ordinary Excel dataset does not provide that metadata.

## Reproducibility

When reporting results, record the application version, dataset, selected models, validation procedure, distribution-selection criterion, perturbation factor, Monte Carlo sample count, random seeds, and threshold rule.

## Feedback

Report problems through the repository's **Issues** tab:

https://github.com/AmrMSadek/MachineLearningStats/issues

Include your Python version, package versions, reproduction steps, and complete error traceback.