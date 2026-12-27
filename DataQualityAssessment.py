from PyQt6 import QtWidgets

import io
import matplotlib.pyplot as plt
from PyQt6 import QtCore, QtGui, QtWidgets

import io
import ast
import pandas as pd
import numpy as np
from scipy import stats
import re


import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from PlotsLib import  my_fig, create_axes, PlotDistResults
from AppStyleConfiguations import get_table_data



def data_quality_assessment(window):
    Test = window.DataQualityAssessment.currentText()
    D = getattr(window, "D_cleaned", None)
    if D is None:D = window.Data
    Dv = D.to_numpy(); X = Dv[:, :-1]; y = Dv[:, -1];
    if D is None or D.empty:
        raise ValueError("Please import data first.") 
    Test = window.DataQualityAssessment.currentText()
    print(Test)
    match Test:
        case "Error-bar representation":
            Dbar = np.average(Dv, axis=0); s = np.std(Dv, axis = 0); x = np.arange(len(Dbar)) +1 ;
            ax = create_axes(window.Axes01); ax.clear();
            ax.errorbar(x, Dbar, yerr = s, fmt = 'o', markersize = 3.5, markerfacecolor = "black");
            ax.set_xlabel("Variable Index"); ax.set_ylabel("Mean ± SD "); ax.set_title("Error-bar Representation");
            ax.set_yscale("linear"); ax.grid(); ax.set_xticks(x);
        
        case "Identify distribution":
            run_dist_ident(window, True)

        case "Data size assessment":
            StdDev = [];
            for i in range(len(y)):
                yi = y[0:i]; si = np.std(yi); StdDev.append(si);
            StdDev = np.delete(StdDev, [0,1] );
            x = np.arange(0, len(StdDev));
            ax = create_axes(window.Axes01); ax.clear();
            ax.plot(x, StdDev, color = "#2a82de");
            ax.set_xlabel("Sample size"); ax.set_ylabel("Std. Dev.",labelpad=5); ax.set_title("Data Size Assessment")

        case "Box-chart representation":
            z = stats.zscore(Dv, axis=0); x = np.arange(z.shape[1])+1;
            ax = create_axes(window.Axes01); ax.clear();
            box = ax.boxplot(z, patch_artist=True, boxprops={"facecolor": "#2a82da"}, medianprops={"color": "red"}, flierprops={"marker": "+", "markersize": 3.0, "markeredgecolor": "red"})
            ax.set_xlabel("Variable Index"); ax.set_ylabel("z-score"); ax.set_title("Box-Chart (z-score Normalization)")
            ax.set_xticks(x); 
            Outliers = []; IDX = []; Action = [];
            print(range(z.shape[1]))
            for i in range(z.shape[1]):
                outliers = box["fliers"][i].get_ydata(); 
                idx = np.flatnonzero(np.isin(z[:, i], outliers))
                IDX.append(idx.tolist())

            outlier_indices = pd.DataFrame({ "Outlier indices": IDX});
            tbl = window.CharTbl;
            for row in range(len(outlier_indices)):
                text = str(outlier_indices.iat[row, 0]);
                tbl.setItem(row, 2, QtWidgets.QTableWidgetItem(text));
    
            tbl.resizeColumnsToContents();
            tbl.horizontalHeader().setStretchLastSection(True) 
            
        case "Correlation matrix":
            rho = np.corrcoef(Dv, rowvar=False)
            x = np.arange(rho.shape[1])
            ax = create_axes(window.Axes01); ax.clear(); fig = ax.figure
            heatmap = ax.imshow(rho, cmap = "viridis", aspect = "auto")
            fig.colorbar(heatmap, ax=ax, label = "Value")
            threshold = (rho.min() + rho.max()) / 2  # Define a midpoint for choosing readable text colors
            if rho.shape[1] < 10:
                for i in range(rho.shape[0]):  # Iterate over the rows
                    for j in range(rho.shape[1]):  # Iterate over the columns
                        text_color = "white" if rho[i, j] < threshold else "black"  # Choose text color according to cell brightness
                        ax.text(j, i, f"{rho[i, j]:.2f}", ha="center", va="center", color=text_color)  # Write the value inside each cell
            ax.set_xlabel("Vairable Index")  # Label the horizontal axis
            ax.set_ylabel("Variable Index")  # Label the vertical axis
            ax.set_title("Pearson Correlation Matrix")  # Set the plot title

        case "Correlation plot":
            print(Test)

    app = QtWidgets.QApplication.instance(); app.AdjustFigure01 = (ax.figure, ax); ax.figure.tight_layout();
    ax.figure.canvas.draw_idle()
    window.DataQualityAssessment.setCurrentText("Select")

def distribution_representation(window):
    try:
        D = getattr(window, "D_cleaned", None);
        if D is None or D.empty:
            D = getattr(window, "Data", None);
        if D is None or D.empty:
            raise ValueError("Please import data first.")
        idx = window.variable_idx.value() ;
        Dnp = D.to_numpy(); y = Dnp[:, idx-1]; 
        ybar = np.average(y); s = np.std(y);
        f = stats.gaussian_kde(y);
        kx = np.linspace(ybar - 6*s, ybar + 6*s, 300);
        ky = f(kx);
        ax = create_axes(window.Axes01); ax.clear();
        ax.plot(kx,ky)
        ax.fill_between(kx,ky,0, alpha = 0.5)
        ax.set_xlabel(D.columns[idx-1]); ax.set_ylabel("pdf"); ax.set_title(f"Variable : {idx} Distribution");
        app = QtWidgets.QApplication.instance(); app.AdjustFigure01 = (ax.figure, ax); ax.figure.canvas.draw_idle()

    except Exception as error:
        err_msg = f"{type(error).__name__}: {error}";
        QtWidgets.QMessageBox.critical(window, "Distribution Representation", err_msg)

def data_cleaning(window, checked = False):
    try:
        D = window.RawData;    Summary = window.SummaryData;
        Char= get_table_data(window.CharTbl); # Getting updated data from the table

        if not checked:  # Check whether outlier removal is disabled
            D_cleaned = D.copy()  # Restore the complete original dataset
            window.D_cleaned = D_cleaned  # Store the restored dataset
            val = QtWidgets.QTableWidgetItem(str(D_cleaned.shape)); window.SummaryTbl.setItem(2,1,val);
            return  # Stop before executing the outlier-removal code
    
        window.D = D; window.Char = Char;
        RemoveOutliers = Char["Remove outliers"]; outliers_indices = Char["Outlier indices"]; 
        idr = [];
        for i in range(len(RemoveOutliers)):
            remove_value = str(RemoveOutliers.iloc[i]).strip().lower();
            if remove_value == "true":
                idr.append(i);

        idr = [int(i) for i in idr];  # Convert to integers
        window.idr = idr;

        idx = [];
        for i in idr:
            idx_str = outliers_indices.iloc[i];
            idx_values = [int(x) for x in re.findall(r'\d+', str(idx_str))];  # Extract integers from the string
            idx.extend(idx_values);

        idx = sorted(set(idx));  # Remove duplicates and sort the indices
        window.idx = idx;
        D_cleaned = D.drop(idx, axis=0).reset_index(drop=True);  # Drop rows with outlier indices and reset index
        window.D_cleaned = D_cleaned;  # Store the cleaned dataset;

## Applying feature selection to the cleaned dataset

        FeatureSelection = Char["Feature selection"]; idy = [];
        for i in range(len(FeatureSelection)):
            select_value = str(FeatureSelection.iloc[i]).strip().lower();
            if select_value == "false":
                idy.append(i);
        D_reduced = D_cleaned.drop(D_cleaned.columns[idy], axis=1);  # Drop columns if not selected
        window.D_cleaned = D_reduced;
        print(f"D_cleaned: {window.D_cleaned.shape}");
        val = QtWidgets.QTableWidgetItem(str(window.D_cleaned.shape)); window.SummaryTbl.setItem(2,1,val);

        window.D_cleaned = D_reduced;  # Store the cleaned dataset;
        window.CharData = get_table_data(window.CharTbl)
        
    

    except Exception as error:
        QtWidgets.QMessageBox.critical(window, "Data Extraction Error", f"An error occurred while extracting data from the table: {error}")
        return pd.DataFrame()  # Return an empty DataFrame on erro


def run_dist_ident(window, checked=True):
    if not checked:return
    if not hasattr(window, "Data"):
        QtWidgets.QMessageBox.warning(window,"No Data","Please import an Excel dataset first.")
        return
    if window.Data is None or window.Data.empty:
        QtWidgets.QMessageBox.warning(window,"Empty Dataset","The imported dataset is empty.")
        return
    try:

        DI, ResultTable, criterion = dis_ident(window, window.Data) # 2. RUN DISTRIBUTION IDENTIFICATION
        window.DistributionIdentification = DI # 3. STORE THE RESULTS IN THE APPLICATION
        window.ResultTable = ResultTable
        print("\nDistribution-identification results:\n")
        print(ResultTable.to_string(index=False))

        if hasattr(window, "DistResultsTbl"):

            resultsWidget = window.DistResultsTbl
            resultsWidget.clear()
            resultsWidget.setRowCount(ResultTable.shape[0])
            resultsWidget.setColumnCount(ResultTable.shape[1])
            resultsWidget.setHorizontalHeaderLabels([str(column) for column in ResultTable.columns])

            # Insert all result values.
            for row in range(ResultTable.shape[0]):
                for column in range(ResultTable.shape[1]):
                    value = ResultTable.iat[row,column]
                    if pd.isna(value):displayedValue = ""
                    elif isinstance(value,(float, np.floating)):
                        displayedValue = f"{value:.6g}"
                    else:displayedValue = str(value)
                    item = QtWidgets.QTableWidgetItem(displayedValue)
                    resultsWidget.setItem(row,column,item)

            # Adjust the table appearance.
            resultsWidget.resizeColumnsToContents()
            resultsWidget.setAlternatingRowColors(True)
            resultsWidget.horizontalHeader().setStretchLastSection(True)

        summaryLines = []

        for _, resultRow in ResultTable.iterrows():
            summaryLines.append(f"{resultRow['Variable']}: "f"{resultRow['Distribution']}")

        summaryText = "\n".join(summaryLines)
        PlotDistResults(DI,window.Data.columns,criterion)
        
    except Exception as error:
        QtWidgets.QMessageBox.critical(window,"Distribution Identification Error",str(error))

def dis_ident(window, Data):
    inputs = QtWidgets.QDialog(window); inputs.setWindowTitle("Inputs")
    layout = QtWidgets.QFormLayout(inputs)

    criterion = QtWidgets.QComboBox(); criterion.addItems(["p-value","BIC"]); criterion.setCurrentText("p-value")
    layout.addRow("Criterion:", criterion)

    OK_button = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
    OK_button.accepted.connect(inputs.accept); OK_button.rejected.connect(inputs.reject)
    layout.addRow(OK_button)
    inputs.adjustSize()

    if inputs.exec() !=QtWidgets.QDialog.DialogCode.Accepted:return

    criterion=criterion.currentText()

    # Candidate probability distributions.
    DistList = {"Normal": stats.norm,"tLocationScale": stats.t,"Logistic": stats.logistic,"ExtremeValue": stats.gumbel_r,"GeneralizedExtremeValue": stats.genextreme,
        "Lognormal": stats.lognorm,"Gamma": stats.gamma,"Weibull": stats.weibull_min,"Exponential": stats.expon}

    DistNames = list(DistList.keys()); numDists = len(DistNames); numVars = Data.shape[1]

    # Store BIC and diagnostic p-values.
    BIC = np.full((numDists, numVars), np.inf)
    PValues = np.full((numDists, numVars), np.nan)

    # Store fitted distribution information.
    PDstore = np.empty((numDists, numVars),dtype=object)
    PDstore[:] = None

    # Store fitting messages.
    FitMessages = np.full((numDists, numVars),"",dtype=object)

    # Distributions requiring strictly positive data.
    positiveOnly = {"Lognormal","Gamma","Weibull","Exponential"}

    # Process every variable.
    for j in range(numVars):
        variableName = str(Data.columns[j])
        # Convert the column to numerical values.
        x = pd.to_numeric(Data.iloc[:, j],errors="coerce").to_numpy(dtype=float)
        # Remove missing and infinite values.
        x = x[np.isfinite(x)]

        # Fit every candidate distribution.
        for i, distributionName in enumerate(DistNames):
            distribution = DistList[distributionName]
            # Apply the positive-domain requirement.
            if (distributionName in positiveOnly and np.any(x <= 0)):
                FitMessages[i, j] = ("Distribution requires positive data")
                continue
            try:
                # For positive distributions, force location to zero
                # to remain consistent with the usual MATLAB forms.
                if distributionName in positiveOnly:
                    parameters = distribution.fit(x,floc=0)
                    # Location is fixed and is therefore not counted
                    # as an estimated BIC parameter.
                    numberOfParameters = len(parameters) - 1
                else:
                    parameters = distribution.fit(x)
                    numberOfParameters = len(parameters)
                # Calculate the log-likelihood directly using logpdf.
                logDensity = distribution.logpdf(x,*parameters)
                # Reject invalid fitted densities.
                if not np.all(np.isfinite(logDensity)):
                    raise ValueError("The fitted log-density is not finite.")

                logLikelihood = np.sum(logDensity)
                sampleSize = x.size
                # Bayesian Information Criterion.
                BIC[i, j] = (-2.0 * logLikelihood+ numberOfParameters * np.log(sampleSize))
                # KS p-value: diagnostic only.
                ksResult = stats.kstest(x,distribution.cdf,args=parameters)
                PValues[i, j] = ksResult.pvalue

                # Determine parameter names.
                if distribution.shapes is None:shapeNames = []
                else:shapeNames = [name.strip() for name in distribution.shapes.split(",")]

                parameterNames = (shapeNames + ["loc", "scale"])
                # Create readable parameter text.
                parameterText = "; ".join(f"{name} = {value:.6g}" for name, value in zip(parameterNames, parameters))

                # Store the fitted result.
                PDstore[i, j] = {"DistributionName": distributionName,"Distribution": distribution,"Parameters": parameters,"ParameterText": parameterText}

            except Exception as error:
                BIC[i, j] = np.inf
                PValues[i, j] = np.nan
                PDstore[i, j] = None
                FitMessages[i, j] = str(error)

    # ========================================================
    # Select the minimum-BIC distribution for each variable.
    # ========================================================

    results = []

    BestDistIndex = np.full(numVars, -1, dtype=int)
    BestPD = [None] * numVars
    BestBIC = np.full(numVars, np.nan)
    BestPValue = np.full(numVars, np.nan)

    for j in range(numVars):
        if criterion == "BIC":
            validIndices = np.where(np.isfinite(BIC[:, j]))[0]
        elif criterion == "p-value":
            validIndices = np.flatnonzero(np.isfinite(PValues[:, j]))

        variableName = str(Data.columns[j])

        localIndex = np.argmax(PValues[validIndices, j])
        bestIndex = validIndices[localIndex]
        bestFit = PDstore[bestIndex, j]

        BestDistIndex[j] = bestIndex
        BestPD[j] = bestFit
        BestBIC[j] = BIC[bestIndex, j]
        BestPValue[j] = PValues[bestIndex, j]

        results.append({"Variable": variableName,"Distribution":bestFit["DistributionName"],"Parameters":bestFit["ParameterText"],
                        "PValue":PValues[bestIndex, j],"BIC":BIC[bestIndex, j],"DistributionIndex":bestIndex + 1})

    # Create the summary DataFrame.
    ResultTable = pd.DataFrame(results)

    # Package the complete fitting results.
    DistributionIdentification = {"PDstore": PDstore,"pvals": PValues,"bic": BIC,"FitMessages": FitMessages,"BestDistIndex": BestDistIndex,"BestPD": BestPD,
                                  "BestPValue": BestPValue,"BestBIC": BestBIC,"DistList": DistList,"ResultTable": ResultTable}

    if hasattr(window, "CharTbl"):
        tbl = window.CharTbl
        for i in range(len(ResultTable)):
            value = ResultTable.iloc[i, 1]
            tbl.setItem(i, 1, QtWidgets.QTableWidgetItem(str(value)))

    return DistributionIdentification, ResultTable, criterion


def apply_FSA(window):
    D = getattr(window, "D_cleaned", None)
    if D is None or D.empty:
        D = getattr(window, "Data", None)
    if D is None or D.empty:
        QtWidgets.QMessageBox.information(window, "Error", "No data is available!")
        return
    D0 = D.copy()
    if window.ApplyFSA.isChecked():
        tbl = get_table_data(window.SummaryTbl)
        row_names = np.array(tbl.iloc[:,0])
        i=0
        for row_name in row_names:
            if row_name == "MC informative features" or row_name=="Informative features":
                idx = i;
            else:
                i = i+1

        ref_gcmc = tbl.iloc[idx, 1 ]
        ref_gcmc = ast.literal_eval(ref_gcmc)
        ref_gcmc = np.asarray(ref_gcmc, dtype = int)
        D_new = pd.concat([D.iloc[:, ref_gcmc-1], D.iloc[:,[-1]]], axis=1)
        window.D_cleaned = D_new
    else:
        D_new = getattr(window, "Data")
        window.D_cleaned = D_new

    window.SummaryTbl.setItem(2,1,QtWidgets.QTableWidgetItem(str(D_new.shape)))
