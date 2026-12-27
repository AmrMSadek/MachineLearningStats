from PyQt6 import QtWidgets, QtCore
import joblib
import pandas as pd
from torch import layout
from AppStyleConfiguations import get_table_data
import numpy as np
import pandas as pd
from scipy import stats, special


def import_file(window, checked = False):
    file_path,selected_filters = QtWidgets.QFileDialog.getOpenFileName(window,"Select file","", "Supported files (*.xlsx *.xls *.mlstats)"); 
    if not file_path: return
    
    if file_path.endswith(".xlsx") or file_path.endswith(".xls"):
        try: 
            window.FilePath = file_path; 
            D = pd.read_excel(file_path); # Importing the excel file into a pandas dataframe
            window.RawData = D.copy(deep=True); window.Data = D.copy(deep=True); # Copying the imported data into the window object for further processing
            Dv = D.to_numpy();
        
        
            ## Setting characterization table
            tbl = window.CharTbl;
            CharData =pd.DataFrame({"Variable":D.columns, "Distribution": ["None"]*D.shape[1], "Outlier indices": [None]*D.shape[1], "Remove outliers": [False]*D.shape[1], "Feature selection": [True]*D.shape[1]});
            tbl.setRowCount(D.shape[1]); tbl.setColumnCount(5);
            tbl.setHorizontalHeaderLabels(["Variable","Distribution","Outlier indices","Remove outliers","Feature selection"]);
            for i in range(D.shape[1]):
                for j in range(5):
                    value = str(CharData.iat[i,j]);
                    value =QtWidgets.QTableWidgetItem(value); 
                    tbl.setItem(i,j,value)
            window.CharData = CharData.copy(deep = True);

            tbl = window.SummaryTbl;
            SummaryData = pd.DataFrame({"Parameter": ["File", "Raw data size", "Cleaned data size", "Informative features"], "Value": [window.FilePath, D.shape, D.shape, np.nan]})  # Create the summary DataFrame
            tbl.setRowCount(SummaryData.shape[0]); tbl.setColumnCount(SummaryData.shape[1]);
            for j in range(SummaryData.shape[1]):
                for i in range(SummaryData.shape[0]):
                    val = str(SummaryData.iat[i,j]);
                    val = QtWidgets.QTableWidgetItem(val);
                    tbl.setItem(i,j, val);
                    tbl.resizeColumnsToContents(); tbl.resizeRowsToContents();
            window.SummaryData = SummaryData.copy(deep = True);


            window.DataQualityAssessment.setCurrentText("Error-bar representation")

            
        except Exception as error:
            QtWidgets.QMessageBox.critical(window, "Import Error", str(error))

    if file_path.endswith(".mlstats"):
        try:
            
            window.FilePath = file_path; 
            project_state = joblib.load(file_path)
            window.RawData = project_state["RawData"]
            window.Data = project_state["CleanedData"]
            window.CharData = project_state["CharData"]
            window.SummaryData = project_state["SummaryData"]
            window.SummaryData.iat[0,1] = file_path
            window.GeneratedXClean = project_state.get("GeneratedXClean")  # Restore the clean input matrix
            window.GeneratedYClean = project_state.get("GeneratedYClean")  # Restore the clean response
            window.GeneratedFormula = project_state.get("GeneratedFormula")  # Restore the mathematical formulation
            window.GeneratedEquation = project_state.get("GeneratedEquation")  # Restore the readable equation
            window.GeneratedDistributions = project_state.get("GeneratedDistributions")  # Restore the exact marginal distributions
            window.GeneratedDistributionTable = project_state.get("GeneratedDistributionTable")  # Restore the distribution summary
            window.GeneratedLatentCorrelation = project_state.get("GeneratedLatentCorrelation")  # Restore the exact latent correlation matrix


            formula = project_state.get("GeneratedFormula")
            informative_indices = formula.get("informative_indices") if isinstance(formula, dict) else None
            if informative_indices is None:
                informative_indices = project_state.get("InformativeFeatureIndices")
            if informative_indices is None:
                informative_numbers = project_state.get("InformativeFeatureNumbers")
                if informative_numbers is not None:
                    informative_indices = np.asarray(informative_numbers, dtype=int).reshape(-1) - 1
            window.InformativeFeatureIndices = None if informative_indices is None else np.asarray(informative_indices, dtype=int).reshape(-1).copy()
            window.InformativeFeatureIndicesZeroBased = None if window.InformativeFeatureIndices is None else window.InformativeFeatureIndices.copy()
            window.InformativeFeatureNumbers = None if window.InformativeFeatureIndices is None else window.InformativeFeatureIndices + 1



            window.BackgroundNoisePercentage = project_state.get("BackgroundNoisePercentage")  # Restore the background percentage
            window.BackgroundNoiseFraction = project_state.get("BackgroundNoiseFraction")  # Restore the background fraction
            required_ground_truth = ["GeneratedXClean", "GeneratedYClean", "GeneratedFormula", "GeneratedDistributions", "GeneratedLatentCorrelation"]  # Define the required information
            missing_ground_truth = [name for name in required_ground_truth if getattr(window, name, None) is None]  # Identify missing information

            if missing_ground_truth:
                print("Ground-truth information unavailable:", ", ".join(missing_ground_truth))  # Report missing information
            else:
                reconstructed_y = evaluate_regression_formula(window.GeneratedXClean, window.GeneratedFormula)  # Reconstruct the clean response
                saved_y = np.asarray(window.GeneratedYClean, dtype=float).reshape(-1)  # Convert the saved response to a vector
                reconstruction_error = float(np.max(np.abs(reconstructed_y - saved_y)))  # Calculate the maximum reconstruction error
                window.GroundTruthReconstructionError = reconstruction_error  # Store the verification result

            Dv = window.Data.to_numpy();
        
            ## Setting characterization table
            tbl = window.CharTbl;
            CharData = window.CharData.copy(deep=True);
            tbl.setRowCount(CharData.shape[0]); tbl.setColumnCount(CharData.shape[1]);
            tbl.setHorizontalHeaderLabels(["Variable","Distribution","Outlier indices","Remove outliers","Feature selection"]);
            for i in range(CharData.shape[0]):
                for j in range(CharData.shape[1]):
                    value = str(CharData.iat[i,j]);
                    value =QtWidgets.QTableWidgetItem(value); 
                    tbl.setItem(i,j,value)

            tbl = window.SummaryTbl; 
            SummaryData = window.SummaryData.copy(deep=True);
            tbl.setRowCount(SummaryData.shape[0]); tbl.setColumnCount(SummaryData.shape[1]);
            for j in range(SummaryData.shape[1]):
                for i in range(SummaryData.shape[0]):
                    val = str(SummaryData.iat[i,j]);
                    val = QtWidgets.QTableWidgetItem(val);
                    tbl.setItem(i,j, val);
                    tbl.resizeColumnsToContents(); tbl.resizeRowsToContents();
            window.SummaryData = SummaryData.copy(deep = True);

            
            window.DataQualityAssessment.setCurrentText("Error-bar representation")

        except Exception as error:
            QtWidgets.QMessageBox.critical(window, "Import Error", str(error))

def save_file(window, checked = False):
    SaveOptions = window.SaveDataOptions.currentText();
    match SaveOptions:
        case "Save to mlstat file":
            file_path, selected_filter = QtWidgets.QFileDialog.getSaveFileName(window, "Save file", "", "Machine Learning Statistics (*.mlstats)")
            if not file_path: return
            if not file_path.endswith(".mlstats"): file_path += ".mlstats"
            CharData = get_table_data(window.CharTbl); window.CharData = CharData.copy(deep=True);
            SummaryData = get_table_data(window.SummaryTbl); window.SummaryData = SummaryData.copy(deep=True);
            project_state = {
            "FormatVersion": 1,
            "RawData": getattr(window, "RawData", window.Data),
            "CleanedData": getattr(window, "D_cleaned", window.Data),
            "CharData": CharData,
            "SummaryData": SummaryData,
            "GeneratedXClean": getattr(window, "GeneratedXClean", None),
            "GeneratedYClean": getattr(window, "GeneratedYClean", None),
            "GeneratedFormula": getattr(window, "GeneratedFormula", None),
            "GeneratedEquation": getattr(window, "GeneratedEquation", None),
            "GeneratedDistributions": getattr(window, "GeneratedDistributions", None),
            "GeneratedDistributionTable": getattr(window, "GeneratedDistributionTable", None),
            "GeneratedLatentCorrelation": getattr(window, "GeneratedLatentCorrelation", None),
            "InformativeFeatureIndices": getattr(window, "InformativeFeatureIndices", None),
            "InformativeFeatureNumbers": getattr(window, "InformativeFeatureNumbers", None),
            "BackgroundNoisePercentage": getattr(window, "BackgroundNoisePercentage", None),
            "BackgroundNoiseFraction": getattr(window, "BackgroundNoiseFraction", None)
                }


            joblib.dump(project_state, file_path)
            QtWidgets.QMessageBox.information(window, "Save Successful", f"Project state saved to {file_path}")

        case "Export to xlsx file":
            Data = getattr(window, "D_cleaned", None)
            if Data is None: Data = getattr(window, "Data");
            file_path, selected_filter = QtWidgets.QFileDialog.getSaveFileName(window, "Save file", "", "Excel file (*.xlsx)")
            if not file_path: return
            # Export data to excel
            Data.to_excel(file_path, index = False)

def create_problem(window, checked=False):  # Create a synthetic nonlinear regression problem
    try:
        inputs = QtWidgets.QDialog(window); inputs.setWindowTitle("Problem features")  # Create the input dialog
        layout = QtWidgets.QFormLayout(inputs)  # Create the dialog layout

        number_features = QtWidgets.QLineEdit(); number_features.setText("20"); number_features.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)  # Create the feature-number input
        layout.addRow("Number of features:", number_features)  # Add the feature-number input

        informative_features = QtWidgets.QLineEdit(); informative_features.setText("10"); informative_features.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)  # Create the informative-feature input
        layout.addRow("Number of informative features:", informative_features)  # Add the informative-feature input

        replicates = QtWidgets.QLineEdit(); replicates.setText("100"); replicates.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)  # Create the observation-number input
        layout.addRow("Number of replicates:", replicates)  # Add the observation-number input

        minimum_mean_input = QtWidgets.QLineEdit(); minimum_mean_input.setText("1.0"); minimum_mean_input.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)  # Create the minimum-mean input
        layout.addRow("Minimum feature mean:", minimum_mean_input)  # Add the minimum-mean input

        maximum_mean_input = QtWidgets.QLineEdit(); maximum_mean_input.setText("100.0"); maximum_mean_input.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)  # Create the maximum-mean input
        layout.addRow("Maximum feature mean:", maximum_mean_input)  # Add the maximum-mean input

        noise_level = QtWidgets.QLineEdit(); noise_level.setText("0"); noise_level.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)  # Create the background-noise input
        layout.addRow("Background noise level (%):", noise_level)  # Add the background-noise input

        diff_distributions = QtWidgets.QCheckBox(); diff_distributions.setChecked(True)  # Create the distribution option
        layout.addRow("Apply different feature distributions:", diff_distributions)  # Add the distribution option

        apply_correlations = QtWidgets.QCheckBox(); apply_correlations.setChecked(True)  # Create the correlation option
        layout.addRow("Apply correlations between features:", apply_correlations)  # Add the correlation option

        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel)  # Create the dialog buttons
        buttons.accepted.connect(inputs.accept); buttons.rejected.connect(inputs.reject)  # Connect the dialog buttons
        layout.addRow(buttons)  # Add the dialog buttons

        if inputs.exec() != QtWidgets.QDialog.DialogCode.Accepted: return  # Stop when the user presses Cancel

        N = int(number_features.text())  # Read the total number of features
        N_informative = int(informative_features.text())  # Read the number of informative features
        n = int(replicates.text())  # Read the number of observations
        mean_minimum = float(minimum_mean_input.text())  # Read the minimum feature mean
        mean_maximum = float(maximum_mean_input.text())  # Read the maximum feature mean
        noise_percentage = float(noise_level.text())  # Read the background-noise percentage
        noise_fraction = noise_percentage / 100.0  # Convert the percentage to a fraction
        apply_correlation_value = apply_correlations.isChecked()  # Read the correlation setting
        different_distributions_value = diff_distributions.isChecked()  # Read the distribution setting

        if N < 1: raise ValueError("The number of features must be positive.")  # Validate the feature number
        if N_informative < 1 or N_informative > N: raise ValueError("The number of informative features must be between 1 and the total number of features.")  # Validate the informative-feature number
        if n < 3: raise ValueError("At least three observations are required.")  # Validate the observation number
        if not np.isfinite(mean_minimum) or mean_minimum <= 0: raise ValueError("The minimum feature mean must be a positive finite number.")  # Validate the minimum mean
        if not np.isfinite(mean_maximum) or mean_maximum <= mean_minimum: raise ValueError("The maximum feature mean must exceed the minimum feature mean.")  # Validate the maximum mean
        if not np.isfinite(noise_percentage) or noise_percentage < 0: raise ValueError("The background-noise percentage must be a nonnegative finite number.")  # Validate the noise percentage

        window.BackgroundNoisePercentage = noise_percentage  # Store the entered noise percentage
        window.BackgroundNoiseFraction = noise_fraction  # Store the noise fraction used in calculations
        window.BackgroundNoiseLevel = f"{noise_percentage:g}%"  # Store the formatted noise level
        window.FilePath = "Synthetic Data"  # Identify the source of the data

        X, distribution_table, distributions, Rlatent = generate_input_features(N, n, apply_correlation_value, different_distributions_value, mean_minimum, mean_maximum)  # Generate the clean features once
        if X is None: raise RuntimeError("The input-feature generation process failed.")  # Stop if feature generation failed

        y_clean, formula, equation = generate_regression_formula(X, N_informative)  # Generate the clean response once
        y_reconstructed = evaluate_regression_formula(X, formula)  # Reconstruct the response from the stored formula
        maximum_error = float(np.max(np.abs(y_clean - y_reconstructed)))  # Calculate the maximum reconstruction error
        if not np.allclose(y_clean, y_reconstructed, rtol=1e-12, atol=1e-12): raise RuntimeError(f"The generated response could not be reconstructed; maximum error = {maximum_error:.6g}.")  # Verify the stored formula

        X_background = induce_background_noise(X, distributions, noise_fraction)  # Apply background noise using the fraction
        if X_background is None: raise RuntimeError("The background-noise generation process failed.")  # Stop if noise generation failed
        if X_background.shape != X.shape: raise RuntimeError("The background-contaminated matrix does not have the expected dimensions.")  # Verify the contaminated matrix size

        y_from_background = evaluate_regression_formula(X_background, formula)  # Evaluate the formula using the contaminated features
        response_correlation = float(np.corrcoef(y_clean, y_from_background)[0, 1])  # Quantify the retained clean/background relationship

        window.GeneratedX = X.copy(deep=True)  # Store the clean input matrix
        window.GeneratedXClean = X.copy(deep=True)  # Preserve the clean input matrix explicitly
        window.GeneratedXBackground = X_background.copy(deep=True)  # Store the contaminated input matrix
        window.GeneratedLatentCorrelation = Rlatent.copy()  # Store the latent correlation matrix
        window.GeneratedDistributions = distributions  # Store the feature distributions
        window.GeneratedDistributionTable = distribution_table.copy(deep=True)  # Store the distribution summary
        window.GeneratedYClean = y_clean.copy()  # Store the clean response
        window.GeneratedFormula = formula  # Store the reusable mathematical formulation
        window.GeneratedEquation = equation  # Store the readable equation
        informative_indices_zero_based = np.asarray(formula["informative_indices"], dtype=int).reshape(-1)
        informative_feature_numbers = informative_indices_zero_based + 1
        window.InformativeFeatureIndices = informative_indices_zero_based.copy()
        window.InformativeFeatureIndicesZeroBased = informative_indices_zero_based.copy()
        window.InformativeFeatureNumbers = informative_feature_numbers.copy()

        window.GeneratedCleanData = X.copy(deep=True)  # Create the clean regression dataset
        window.GeneratedCleanData["y"] = y_clean  # Add the clean response to the clean features

        window.GeneratedData = X_background.copy(deep=True)  # Create the observed regression dataset
        window.GeneratedData["y"] = y_clean  # Retain the response generated from the clean features

        window.RawData = window.GeneratedData.copy(deep=True)  # Store the initial observed dataset
        window.Data = window.GeneratedData.copy(deep=True)  # Store the active dataset
        window.D_cleaned = window.GeneratedData.copy(deep=True)  # Initialize the cleaned dataset

        data_summary = pd.DataFrame({"Parameter": ["File", "Raw data size", "Cleaned data size", "Problem informative features", "Reference informative features","Informative features" , "Background-noise level", "Mathematical formulation"], "Value": ["Synthetic Data", window.RawData.shape, window.D_cleaned.shape, informative_feature_numbers.tolist(), np.nan, np.nan, window.BackgroundNoiseLevel, equation]})  # Store one-based informative-feature numbers
        window.SummaryData = data_summary.copy(deep=True)  # Store the summary data

        tbl = window.SummaryTbl  # Reference the summary table
        tbl.clear()  # Remove previously displayed information
        tbl.setRowCount(data_summary.shape[0]); tbl.setColumnCount(data_summary.shape[1])  # Set the summary-table dimensions
        tbl.setHorizontalHeaderLabels([str(column) for column in data_summary.columns])  # Set the summary-table headers

        for i in range(data_summary.shape[0]):
            for j in range(data_summary.shape[1]):
                item = QtWidgets.QTableWidgetItem(str(data_summary.iat[i, j]))  # Create the summary-table item
                item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)  # Center the item text
                tbl.setItem(i, j, item)  # Insert the item

        tbl.resizeColumnsToContents(); tbl.resizeRowsToContents()  # Resize the summary table

        distribution_values = distribution_table["Distribution"].astype(str).tolist() + ["Generated response"]  # Define the distributions for all dataset columns
        data_characterization = pd.DataFrame({"Variable": window.Data.columns, "Distribution": distribution_values, "Outlier indices": [None] * window.Data.shape[1], "Remove outliers": [False] * window.Data.shape[1], "Feature selection": [True] * window.Data.shape[1]})  # Create the characterization data
        window.CharData = data_characterization.copy(deep=True)  # Store the characterization data

        tbl = window.CharTbl  # Reference the characterization table
        tbl.clear()  # Remove previously displayed information
        tbl.setRowCount(data_characterization.shape[0]); tbl.setColumnCount(data_characterization.shape[1])  # Set the characterization-table dimensions
        tbl.setHorizontalHeaderLabels([str(column) for column in data_characterization.columns])  # Set the characterization-table headers

        for i in range(data_characterization.shape[0]):
            for j in range(data_characterization.shape[1]):
                item = QtWidgets.QTableWidgetItem(str(data_characterization.iat[i, j]))  # Create the characterization-table item
                item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)  # Center the item text
                tbl.setItem(i, j, item)  # Insert the item

        tbl.resizeColumnsToContents(); tbl.resizeRowsToContents()  # Resize the characterization table

        if hasattr(window, "DataTbl"):
            tbl = window.DataTbl  # Reference the data table
            tbl.clear()  # Remove previously displayed data
            tbl.setRowCount(window.Data.shape[0]); tbl.setColumnCount(window.Data.shape[1])  # Set the data-table dimensions
            tbl.setHorizontalHeaderLabels([str(column) for column in window.Data.columns])  # Set the data-table headers

            for i in range(window.Data.shape[0]):
                for j in range(window.Data.shape[1]):
                    value = window.Data.iat[i, j]  # Obtain the current data value
                    displayed_value = "" if pd.isna(value) else f"{float(value):.6g}"  # Format the data value
                    item = QtWidgets.QTableWidgetItem(displayed_value)  # Create the data-table item
                    item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)  # Center the item text
                    tbl.setItem(i, j, item)  # Insert the item

            tbl.resizeColumnsToContents(); tbl.resizeRowsToContents()  # Resize the data table

        if hasattr(window, "variable_idx"): window.variable_idx.setMaximum(window.Data.shape[1]); window.variable_idx.setValue(window.Data.shape[1])  # Update the variable selector
        window.DataQualityAssessment.setCurrentText("Error-bar representation")

        # save the file
        window.SaveDataOptions.setCurrentText("Save to mlstat file")
        window.SaveData.click()
        window.ImportExcelFileButton.click();

    except Exception as error:
        error_message = f"{type(error).__name__}: {error}"  # Construct the error description
        print("Create Problem Error:", error_message)  # Display the error in the notebook
        QtWidgets.QMessageBox.critical(window, "Create Problem Error", error_message)  # Display the error in the application


def generate_input_features(number_features, replicates, apply_correlations, diff_distributions, mean_minimum, mean_maximum):
    try:
        rng = np.random.default_rng()  # Create the random-number generator
        feature_means = 10.0 ** rng.uniform(np.log10(mean_minimum), np.log10(mean_maximum), number_features)  # Generate log-uniform target means
        if apply_correlations:
            loadings = rng.uniform(0.30, 0.80, number_features) * rng.choice([-1.0, 1.0], number_features)  # Generate one loading for each feature
            latent_correlations = np.outer(loadings, loadings)  # Construct a valid factor-based correlation matrix
            np.fill_diagonal(latent_correlations, 1.0)  # Set every diagonal element to one
        else:
            latent_correlations = np.eye(number_features)  # Generate an identity matrix for independent features
        Z = rng.multivariate_normal(np.zeros(number_features), latent_correlations, size=replicates)  # Generate latent Gaussian variables
        U = stats.norm.cdf(Z)  # Transform the latent variables to uniform probabilities
        U = np.clip(U, 1e-10, 1.0 - 1e-10)  # Prevent infinite inverse-CDF values
        distribution_names = ["Normal", "tLocationScale", "Logistic", "ExtremeValue", "GeneralizedExtremeValue", "Lognormal", "Gamma", "Weibull", "Exponential"]  # Define the available distributions
        if diff_distributions:
            selected_distribution_names = rng.choice(distribution_names, size=number_features, replace=True)  # Randomly assign one distribution to each feature
        else:
            selected_distribution_names = np.array(["Normal"] * number_features)  # Assign normal distributions to all features
        X_values = np.zeros((replicates, number_features))  # Preallocate the input-feature matrix
        fitted_distributions = []  # Store the frozen distribution objects
        distribution_information = []  # Store information about each generated feature
        for j, distribution_name in enumerate(selected_distribution_names):
            target_mean = feature_means[j]  # Obtain the target mean for the current feature
            probability_distribution = create_feature_distribution(str(distribution_name), target_mean)  # Create the feature distribution
            X_values[:, j] = probability_distribution.ppf(U[:, j])  # Generate physical feature values
            fitted_distributions.append(probability_distribution)  # Store the distribution object
            sample_mean = float(np.mean(X_values[:, j]))  # Calculate the realized sample mean
            sample_sd = float(np.std(X_values[:, j], ddof=1))  # Calculate the realized sample standard deviation
            distribution_information.append({"Feature": f"x{j + 1}", "Distribution": str(distribution_name), "Target mean": target_mean, "Sample mean": sample_mean, "Sample SD": sample_sd, "Parameters": str(probability_distribution.kwds)})  # Store the feature information
        feature_names = [f"x{j + 1}" for j in range(number_features)]  # Generate the feature names
        X = pd.DataFrame(X_values, columns=feature_names)  # Convert the generated matrix to a DataFrame
        distribution_table = pd.DataFrame(distribution_information)  # Create the distribution-information table
        return X, distribution_table, fitted_distributions, latent_correlations  # Return the generated information
    
    except Exception as error:
        QtWidgets.QMessageBox.critical(None, "Synthetic Data Generation Error", f"{type(error).__name__}: {error}")
        return None, None, None, None

def create_feature_distribution(distribution_name, target_mean, coefficient_variation=0.10):  # Create a distribution with a specified mean
    target_sd = max(target_mean * coefficient_variation, 1e-9)  # Define the standard deviation as a fraction of the mean
    if distribution_name == "Normal": return stats.norm(loc=target_mean, scale=target_sd)  # Create a normal distribution
    if distribution_name == "tLocationScale":
        degrees_freedom = 5.0  # Define the degrees of freedom
        scale = target_sd / np.sqrt(degrees_freedom / (degrees_freedom - 2.0))  # Convert the desired SD to the t scale
        return stats.t(df=degrees_freedom, loc=target_mean, scale=scale)  # Create a Student's t distribution
    if distribution_name == "Logistic":
        scale = target_sd * np.sqrt(3.0) / np.pi  # Convert the desired SD to the logistic scale
        return stats.logistic(loc=target_mean, scale=scale)  # Create a logistic distribution
    if distribution_name == "ExtremeValue":
        scale = target_sd * np.sqrt(6.0) / np.pi  # Convert the desired SD to the Gumbel scale
        location = target_mean - 0.5772156649 * scale  # Adjust the location to obtain the requested mean
        return stats.gumbel_r(loc=location, scale=scale)  # Create an extreme-value distribution
    if distribution_name == "GeneralizedExtremeValue":
        shape = 0.10  # Define the GEV shape parameter
        base_mean, base_variance = stats.genextreme.stats(shape, moments="mv")  # Obtain the standardized GEV moments
        scale = target_sd / np.sqrt(float(base_variance))  # Calculate the required scale
        location = target_mean - scale * float(base_mean)  # Calculate the required location
        return stats.genextreme(c=shape, loc=location, scale=scale)  # Create a GEV distribution
    if distribution_name == "Lognormal":
        log_sigma = np.sqrt(np.log(1.0 + coefficient_variation**2))  # Calculate the log-domain standard deviation
        log_scale = target_mean / np.exp(0.5 * log_sigma**2)  # Calculate the scale required for the target mean
        return stats.lognorm(s=log_sigma, scale=log_scale)  # Create a lognormal distribution
    if distribution_name == "Gamma":
        shape = 1.0 / coefficient_variation**2  # Calculate the gamma shape
        scale = target_mean / shape  # Calculate the gamma scale
        return stats.gamma(a=shape, scale=scale)  # Create a gamma distribution
    if distribution_name == "Weibull":
        shape = 5.0  # Define the Weibull shape
        scale = target_mean / special.gamma(1.0 + 1.0 / shape)  # Calculate the scale required for the target mean
        return stats.weibull_min(c=shape, scale=scale)  # Create a Weibull distribution
    if distribution_name == "Exponential": return stats.expon(scale=target_mean)  # Create an exponential distribution having the target mean
    raise ValueError(f"Unsupported distribution: {distribution_name}")  # Reject unsupported distributions


# Creating a synthetic regression problem with a nonlinear mathematical formulation

def transform_formula_feature(z, transformation):  # Apply a selected mathematical transformation
    if transformation == "Linear": return z  # Apply a linear effect
    if transformation == "Quadratic": return z**2 - 1.0  # Apply a centered quadratic effect
    if transformation == "Sine": return np.sin(z)  # Apply a periodic nonlinear effect
    if transformation == "HyperbolicTangent": return np.tanh(z)  # Apply a bounded nonlinear effect
    if transformation == "Absolute": return np.abs(z)  # Apply an absolute-value effect
    raise ValueError(f"Unknown transformation: {transformation}")  # Reject unsupported transformations

def evaluate_regression_formula(X, formula):  # Evaluate a previously generated mathematical formula    
    if isinstance(X, pd.DataFrame): X_values = X.loc[:, formula["feature_names"]].to_numpy(dtype=float)  # Preserve the original feature order
    else: X_values = np.asarray(X, dtype=float)  # Convert an input array to numerical form
    Z = (X_values - formula["means"]) / formula["standard_deviations"]  # Standardize the physical input features
    y = np.full(X_values.shape[0], formula["intercept"], dtype=float)  # Initialize the response using the intercept
    for term in formula["main_terms"]: y += term["coefficient"] * transform_formula_feature(Z[:, term["index"]], term["transformation"])  # Apply every main feature effect
    for term in formula["interaction_terms"]: y += term["coefficient"] * Z[:, term["index_1"]] * Z[:, term["index_2"]]  # Apply every feature interaction
    return y  # Return the calculated response

def generate_regression_formula(X, number_informative, seed=13579):  # Generate a reproducible nonlinear mathematical formulation
    rng = np.random.default_rng(seed)  # Create a reproducible random-number generator
    number_features = X.shape[1]  # Determine the total number of features
    informative_indices = np.sort(rng.choice(number_features, size=number_informative, replace=False))  # Select the true informative features
    means = X.mean(axis=0).to_numpy(dtype=float)  # Calculate the feature means
    standard_deviations = X.std(axis=0, ddof=1).to_numpy(dtype=float)  # Calculate the feature standard deviations
    standard_deviations[standard_deviations < 1e-12] = 1.0  # Protect against constant features
    transformations = ["Linear", "Quadratic", "Sine", "HyperbolicTangent", "Absolute"]  # Define the possible feature effects
    intercept = float(rng.uniform(10.0, 50.0))  # Generate the response intercept
    main_terms = []  # Store the main feature effects
    interaction_terms = []  # Store the interaction effects

    for feature_index in informative_indices:
        transformation = str(rng.choice(transformations))  # Select a random transformation
        coefficient = float(rng.uniform(0.50, 3.00) * rng.choice([-1.0, 1.0]))  # Generate a nonzero coefficient
        main_terms.append({"index": int(feature_index), "feature": str(X.columns[feature_index]), "transformation": transformation, "coefficient": coefficient})  # Store the main effect

    possible_pairs = [(int(informative_indices[a]), int(informative_indices[b])) for a in range(len(informative_indices)) for b in range(a + 1, len(informative_indices))]  # Generate the possible interaction pairs
    rng.shuffle(possible_pairs)  # Randomize the interaction-pair order
    number_interactions = min(len(possible_pairs), max(1, number_informative // 3))  # Select a limited number of interactions

    for index_1, index_2 in possible_pairs[:number_interactions]:
        coefficient = float(rng.uniform(0.25, 1.50) * rng.choice([-1.0, 1.0]))  # Generate an interaction coefficient
        interaction_terms.append({"index_1": index_1, "index_2": index_2, "feature_1": str(X.columns[index_1]), "feature_2": str(X.columns[index_2]), "coefficient": coefficient})  # Store the interaction
    formula = {"feature_names": list(X.columns), "informative_indices": informative_indices, "means": means, "standard_deviations": standard_deviations, "intercept": intercept, "main_terms": main_terms, "interaction_terms": interaction_terms, "seed": seed}  # Package the mathematical formulation
    y = evaluate_regression_formula(X, formula)  # Evaluate the clean response

    
    equation_parts = [f"{intercept:.4g}"]  # Start the readable equation with the intercept
    transformation_symbols = {"Linear": "z", "Quadratic": "(z² − 1)", "Sine": "sin(z)", "HyperbolicTangent": "tanh(z)", "Absolute": "|z|"}  # Define readable transformation symbols

    for term in main_terms:
        sign = "+" if term["coefficient"] >= 0 else "−"  # Determine the coefficient sign
        expression = transformation_symbols[term["transformation"]].replace("z", f"z{term['index'] + 1}")  # Create the main-effect expression
        equation_parts.append(f"{sign} {abs(term['coefficient']):.4g}×{expression}")  # Add the main effect

    for term in interaction_terms:
        sign = "+" if term["coefficient"] >= 0 else "−"  # Determine the interaction-coefficient sign
        feature_1 = term["index_1"] + 1  # Convert the first feature index to one-based numbering
        feature_2 = term["index_2"] + 1  # Convert the second feature index to one-based numbering
        equation_parts.append(f"{sign} {abs(term['coefficient']):.4g}×z{feature_1}×z{feature_2}")  # Add the interaction effect

    equation = "y = " + " ".join(equation_parts)  # Construct the complete readable equation
    standardization_note = "where zj = (xj − mean(xj)) / SD(xj)"  # Explain the standardized variables
    equation = equation + f"\n{standardization_note}"  # Add the standardization definition
    return y, formula, equation  # Return the response and its exact formulation


def induce_background_noise(X, fitted_distributions, noise_fraction, seed = 97531):
    if noise_fraction < 0: raise ValueError("Noise fraction must be non-negative")  # Validate the noise fraction
    if noise_fraction == 0: return X.copy()  # Return the original data if no noise is requested
    rng = np.random.default_rng(seed)  # Create a reproducible random-number generator
    X_background = np.zeros(X.shape)  # Preallocate the background-noise matrix
    for j in range(X.shape[1]):
        distribution = fitted_distributions[j]  # Retrieve the fitted distribution
        U  = distribution.cdf(X.iloc[:, j].to_numpy(dtype=float))  # Transform the feature values to uniform probabilities
        U = np.clip(U, 1e-10, 1.0 - 1e-10)  # Prevent infinite inverse-CDF values
        Z = stats.norm.ppf(U)  # Transform the uniform probabilities to latent Gaussian variables   
        random_background = rng.standard_normal(size=X.shape[0])  # Generate random Gaussian noise
        Z_background = (Z + noise_fraction * random_background) / np.sqrt(1.0 + noise_fraction**2)  # Combine the latent variables with the background noise
        U_background = stats.norm.cdf(Z_background)  # Transform the latent variables back to
        X_background[:, j] = distribution.ppf(U_background)  # Transform the uniform probabilities back to physical feature values
    return pd.DataFrame(X_background, columns=X.columns)  # Return the background-noise data as a DataFrame
