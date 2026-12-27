# Model Performance
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from scipy.stats import norm

from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import KFold, cross_validate
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.metrics import r2_score, root_mean_squared_error
from copy import deepcopy

from PlotsLib import create_axes, MyFig
from PyQt6 import QtCore, QtWidgets
import statsmodels.api as sm


def get_selected_models(MLApp):
    selected_names = []  # Store the names for display
    selected_models = []  # Store the actual trained model objects
    name_role = int(QtCore.Qt.ItemDataRole.UserRole)  # Role containing the learner name
    index_role = name_role + 1  # Role containing the model index

    for row in range(MLApp.MDLsList.topLevelItemCount()):
        item = MLApp.MDLsList.topLevelItem(row)  # Obtain the current tree item

        if item.checkState(0) == QtCore.Qt.CheckState.Checked:
            learner_name = item.data(0, name_role)  # Retrieve the learner name
            model_index = item.data(0, index_role)  # Retrieve the model index
            selected_names.append(learner_name)  # Store the name
            selected_models.append(MLApp.MDLs[model_index])  # Store the actual model

    MLApp.SelectedModelNames = selected_names  # Store the selected learner names
    MLApp.SelectedModels = selected_models  # Store the selected model objects

    if len(selected_names) == 0:
        displayed_names = "No model is selected."  # Create the empty-selection message
    else:
        displayed_names = ", ".join(selected_names)  # Combine the names into readable text

    return selected_models, selected_names  # Return the actual trained models

def summarize_fold_predictions(fold_models, full_predictions):  # Summarize predictions from all fitted fold models
    Yp = np.vstack(full_predictions)  # Combine the predictions as K models × n observations
    yp_average = np.mean(Yp, axis=0)  # Calculate the mean fold-model prediction
    yp_standard_uncertainty = np.std(Yp, axis=0, ddof=1)  # Calculate the standard uncertainty
    yp_expanded_uncertainty = 2.0 * yp_standard_uncertainty  # Calculate the expanded uncertainty
    yp_lower = yp_average - yp_expanded_uncertainty  # Calculate the lower uncertainty limit
    yp_upper = yp_average + yp_expanded_uncertainty  # Calculate the upper uncertainty limit
    return {"models": fold_models, "predictions": Yp, "average": yp_average, "standard_uncertainty": yp_standard_uncertainty, "expanded_uncertainty": yp_expanded_uncertainty, "lower": yp_lower, "upper": yp_upper}  # Return the fold-model results

def evaluate_model_performance(mdl, learner, X, y, yp, model_parameters=None, number_folds=5, random_seed=1729):  # Evaluate regression-model performance
    K = np.nan  # Initialize the parameter count
    log_likelihood = np.nan  # Initialize the log-likelihood
    fold_prediction_results = None  # Initialize the fold-model prediction results
    if model_parameters is None: model_parameters = {}  # Use an empty configuration dictionary when necessary

    if learner in ("OLS", "WLS", "GLS", "GLM", "RLM", "QuantReg"):
        X_values = np.asarray(X, dtype=float)  # Convert the predictors into a numerical matrix
        y_values = np.asarray(y, dtype=float).reshape(-1)  # Convert the response into a numerical vector
        X_all = sm.add_constant(X_values, has_constant="add")  # Add the intercept to the complete predictor matrix
        cv_method = KFold(n_splits=number_folds, shuffle=True, random_state=random_seed)  # Create the K-fold partitions
        test_r2 = []; test_rmse = []; train_r2 = []; train_rmse = []  # Initialize the fold-performance lists
        fold_models = []  # Store the fitted statsmodels fold models
        full_predictions = []  # Store each fold model's complete-data prediction

        def subset_parameter(value, indices):  # Subset observation-level model settings
            if value is None or np.isscalar(value): return value  # Return scalar settings unchanged
            value_array = np.asarray(value)  # Convert the setting into an array
            if value_array.ndim == 1 and value_array.size == len(y_values): return value_array[indices]  # Subset observation-level vectors
            if value_array.ndim == 2 and value_array.shape == (len(y_values), len(y_values)): return value_array[np.ix_(indices, indices)]  # Subset covariance matrices
            return value  # Return coefficient-level settings unchanged

        for train_indices, test_indices in cv_method.split(X_values):
            X_train = sm.add_constant(X_values[train_indices], has_constant="add")  # Extract the training predictors
            X_test = sm.add_constant(X_values[test_indices], has_constant="add")  # Extract the testing predictors
            y_train = y_values[train_indices]  # Extract the training responses
            y_test = y_values[test_indices]  # Extract the testing responses
            fold_offset = None  # Initialize the training-fold GLM offset
            test_offset = None  # Initialize the testing-fold GLM offset
            full_offset = None  # Initialize the complete GLM offset

            match learner:
                case "OLS":
                    fold_model = sm.OLS(y_train, X_train, missing=model_parameters.get("missing", "none")).fit(method=model_parameters.get("method", "pinv"), cov_type=model_parameters.get("cov_type", "nonrobust"), cov_kwds=model_parameters.get("cov_kwds", None), use_t=model_parameters.get("use_t", None))  # Fit OLS

                case "WLS":
                    fold_weights = subset_parameter(model_parameters.get("weights", 1.0), train_indices)  # Obtain the training-fold weights
                    fold_model = sm.WLS(y_train, X_train, weights=fold_weights, missing=model_parameters.get("missing", "none")).fit(method=model_parameters.get("method", "pinv"), cov_type=model_parameters.get("cov_type", "nonrobust"), cov_kwds=model_parameters.get("cov_kwds", None), use_t=model_parameters.get("use_t", None))  # Fit WLS

                case "GLS":
                    fold_sigma = subset_parameter(model_parameters.get("sigma", None), train_indices)  # Obtain the training-fold covariance matrix
                    fold_model = sm.GLS(y_train, X_train, sigma=fold_sigma, missing=model_parameters.get("missing", "none")).fit(method=model_parameters.get("method", "pinv"), cov_type=model_parameters.get("cov_type", "nonrobust"), cov_kwds=model_parameters.get("cov_kwds", None), use_t=model_parameters.get("use_t", None))  # Fit GLS

                case "GLM":
                    family_name = model_parameters.get("family", "Gaussian")  # Obtain the stored family name
                    family_classes = {"Gaussian": sm.families.Gaussian, "Binomial": sm.families.Binomial, "Poisson": sm.families.Poisson, "Gamma": sm.families.Gamma, "InverseGaussian": sm.families.InverseGaussian, "NegativeBinomial": sm.families.NegativeBinomial, "Tweedie": sm.families.Tweedie}  # Define the supported GLM families
                    if family_name not in family_classes: raise ValueError(f"Unsupported GLM family: {family_name}")  # Validate the family name
                    fold_family = family_classes[family_name]()  # Create the GLM family object
                    offset = model_parameters.get("offset", None)  # Obtain the complete offset vector
                    freq_weights = model_parameters.get("freq_weights", None)  # Obtain the complete frequency weights
                    var_weights = model_parameters.get("var_weights", None)  # Obtain the complete variance weights
                    full_offset = None if offset is None else np.asarray(offset, dtype=float)  # Convert the complete offset
                    fold_offset = None if full_offset is None else full_offset[train_indices]  # Obtain the training offsets
                    test_offset = None if full_offset is None else full_offset[test_indices]  # Obtain the testing offsets
                    fold_freq_weights = None if freq_weights is None else np.asarray(freq_weights)[train_indices]  # Obtain the training frequency weights
                    fold_var_weights = None if var_weights is None else np.asarray(var_weights)[train_indices]  # Obtain the training variance weights
                    fold_model = sm.GLM(y_train, X_train, family=fold_family, missing=model_parameters.get("missing", "none"), offset=fold_offset, freq_weights=fold_freq_weights, var_weights=fold_var_weights).fit(method=model_parameters.get("method", "IRLS"), cov_type=model_parameters.get("cov_type", "nonrobust"), use_t=model_parameters.get("use_t", None), full_output=model_parameters.get("full_output", True), disp=model_parameters.get("disp", False), start_params=model_parameters.get("start_params", None), maxiter=model_parameters.get("maxiter", 100), tol=model_parameters.get("tol", 1e-8), cov_kwds=model_parameters.get("cov_kwds", None), max_start_irls=model_parameters.get("max_start_irls", 3))  # Fit GLM

                case "RLM":
                    fold_norm = model_parameters.get("M", sm.robust.norms.HuberT())  # Obtain the robust norm
                    fold_model = sm.RLM(y_train, X_train, M=fold_norm, missing=model_parameters.get("missing", "none")).fit(maxiter=model_parameters.get("maxiter", 50), tol=model_parameters.get("tol", 1e-8), scale_est=model_parameters.get("scale_est", "mad"), cov=model_parameters.get("cov", "H1"), update_scale=model_parameters.get("update_scale", True), conv=model_parameters.get("conv", "dev"))  # Fit RLM

                case "QuantReg":
                    fold_model = sm.QuantReg(y_train, X_train).fit(q=model_parameters.get("q", 0.5), vcov=model_parameters.get("vcov", "robust"), kernel=model_parameters.get("kernel", "epa"), bandwidth=model_parameters.get("bandwidth", "hsheather"), max_iter=model_parameters.get("max_iter", 1000), p_tol=model_parameters.get("p_tol", 1e-6))  # Fit quantile regression

            if learner == "GLM" and fold_offset is not None:
                yp_train = fold_model.predict(X_train, offset=fold_offset)  # Predict the training responses with offsets
                yp_test = fold_model.predict(X_test, offset=test_offset)  # Predict the testing responses with offsets
                yp_all = fold_model.predict(X_all, offset=full_offset)  # Predict all responses with offsets
            else:
                yp_train = fold_model.predict(X_train)  # Predict the training responses
                yp_test = fold_model.predict(X_test)  # Predict the testing responses
                yp_all = fold_model.predict(X_all)  # Predict the complete dataset

            yp_train = np.asarray(yp_train, dtype=float).reshape(-1)  # Convert the training prediction into a vector
            yp_test = np.asarray(yp_test, dtype=float).reshape(-1)  # Convert the testing prediction into a vector
            yp_all = np.asarray(yp_all, dtype=float).reshape(-1)  # Convert the complete prediction into a vector

            fold_models.append(fold_model)  # Store the fitted fold model
            full_predictions.append(yp_all)  # Store its complete-data prediction
            test_r2.append(r2_score(y_test, yp_test))  # Store the testing R²
            test_rmse.append(root_mean_squared_error(y_test, yp_test))  # Store the testing RMSE
            train_r2.append(r2_score(y_train, yp_train))  # Store the training R²
            train_rmse.append(root_mean_squared_error(y_train, yp_train))  # Store the training RMSE

        fold_prediction_results = summarize_fold_predictions(fold_models, full_predictions)  # Summarize the statsmodels fold predictions
        test_r2 = np.asarray(test_r2, dtype=float)  # Convert testing R² to an array
        test_rmse = np.asarray(test_rmse, dtype=float)  # Convert testing RMSE to an array
        train_r2 = np.asarray(train_r2, dtype=float)  # Convert training R² to an array
        train_rmse = np.asarray(train_rmse, dtype=float)  # Convert training RMSE to an array
        n = len(y_values)  # Obtain the complete sample size

        if learner == "RLM":
            log_likelihood = np.nan  # Conventional likelihood is unavailable for RLM
            K = np.nan  # Conventional AIC and BIC are unavailable for RLM
        else:
            try:
                log_likelihood = float(mdl.llf)  # Obtain the full-model log-likelihood
                K = int(np.asarray(mdl.params).size + 1)  # Count the fitted coefficients and residual variance
            except (AttributeError, NotImplementedError, TypeError, ValueError):
                log_likelihood = np.nan  # Mark the likelihood as unavailable
                K = np.nan  # Mark the parameter count as unavailable

    elif learner == "LinearGAM":
        X_values = np.asarray(X, dtype=float)  # Convert the predictors into a numerical matrix
        y_values = np.asarray(y, dtype=float).reshape(-1)  # Convert the response into a numerical vector
        cv_method = KFold(n_splits=number_folds, shuffle=True, random_state=random_seed)  # Create the K-fold partitions
        test_r2 = []; test_rmse = []; train_r2 = []; train_rmse = []  # Initialize the fold-performance lists
        fold_models = []  # Store the fitted LinearGAM fold models
        full_predictions = []  # Store every fold model's complete-data predictions

        for train_indices, test_indices in cv_method.split(X_values):
            X_train = X_values[train_indices]  # Extract the training predictors
            X_test = X_values[test_indices]  # Extract the testing predictors
            y_train = y_values[train_indices]  # Extract the training responses
            y_test = y_values[test_indices]  # Extract the testing responses
            fold_model = deepcopy(mdl)  # Create an independent copy of the configured LinearGAM
            fold_model.fit(X_train, y_train)  # Fit the copied model using the training fold
            yp_train = np.asarray(fold_model.predict(X_train), dtype=float).reshape(-1)  # Predict the training responses
            yp_test = np.asarray(fold_model.predict(X_test), dtype=float).reshape(-1)  # Predict the testing responses
            yp_all = np.asarray(fold_model.predict(X_values), dtype=float).reshape(-1)  # Predict the complete dataset
            fold_models.append(fold_model)  # Store the fitted fold model
            full_predictions.append(yp_all)  # Store its complete-data prediction
            train_r2.append(r2_score(y_train, yp_train))  # Store the training R²
            test_r2.append(r2_score(y_test, yp_test))  # Store the testing R²
            train_rmse.append(root_mean_squared_error(y_train, yp_train))  # Store the training RMSE
            test_rmse.append(root_mean_squared_error(y_test, yp_test))  # Store the testing RMSE

        fold_prediction_results = summarize_fold_predictions(fold_models, full_predictions)  # Summarize the LinearGAM fold predictions
        test_r2 = np.asarray(test_r2, dtype=float)  # Convert testing R² into an array
        test_rmse = np.asarray(test_rmse, dtype=float)  # Convert testing RMSE into an array
        train_r2 = np.asarray(train_r2, dtype=float)  # Convert training R² into an array
        train_rmse = np.asarray(train_rmse, dtype=float)  # Convert training RMSE into an array
        n = len(y_values)  # Obtain the complete sample size

        try:
            log_likelihood = float(mdl.statistics_.get("loglikelihood", np.nan))  # Obtain the pyGAM log-likelihood
            K = float(mdl.statistics_.get("edof", np.nan)) + 1.0  # Obtain the effective parameter count
        except (AttributeError, TypeError, ValueError):
            log_likelihood = np.nan  # Mark the likelihood as unavailable
            K = np.nan  # Mark the parameter count as unavailable

    else:
        cv_method = KFold(n_splits=number_folds, shuffle=True, random_state=random_seed)  # Create the K-fold partitions
        scoring = {"R2": "r2", "MSE": "neg_mean_squared_error"}  # Define the CV metrics
        cv_results = cross_validate(mdl, X, y, cv=cv_method, scoring=scoring, return_train_score=True, return_estimator=True, n_jobs=1, error_score="raise")  # Fit and return every fold model
        test_rmse = np.sqrt(-cv_results["test_MSE"])  # Calculate testing-fold RMSE
        train_rmse = np.sqrt(-cv_results["train_MSE"])  # Calculate training-fold RMSE
        test_r2 = cv_results["test_R2"]  # Obtain testing-fold R²
        train_r2 = cv_results["train_R2"]  # Obtain training-fold R²
        fold_models = cv_results["estimator"]  # Obtain the fitted fold models
        full_predictions = [np.asarray(fold_model.predict(X), dtype=float).reshape(-1) for fold_model in fold_models]  # Predict the complete dataset using each fold model
        fold_prediction_results = summarize_fold_predictions(fold_models, full_predictions)  # Summarize the scikit-learn fold predictions

        residual = np.asarray(y, dtype=float).reshape(-1) - np.asarray(yp, dtype=float).reshape(-1)  # Calculate full-model residuals
        n = residual.size  # Obtain the sample size
        RSS = np.sum(residual**2)  # Calculate the residual sum of squares
        residual_variance = max(RSS / n, np.finfo(float).tiny)  # Estimate the residual variance
        log_likelihood = -0.5 * n * (np.log(2.0 * np.pi) + np.log(residual_variance) + 1.0)  # Calculate the Gaussian log-likelihood

        if isinstance(mdl, GaussianProcessRegressor):
            log_likelihood = float(mdl.log_marginal_likelihood_value_)  # Obtain the Gaussian-process marginal likelihood
            K = int(mdl.kernel_.theta.size)  # Count the optimized kernel hyperparameters
        elif hasattr(mdl, "coef_"):
            k = np.asarray(mdl.coef_).size  # Count the fitted coefficients
            if getattr(mdl, "fit_intercept", False): k += np.asarray(mdl.intercept_).size  # Include the fitted intercept
            K = k + 1  # Include the residual variance
        elif hasattr(mdl, "coefs_"):
            k = sum(weights.size for weights in mdl.coefs_) + sum(biases.size for biases in mdl.intercepts_)  # Count neural-network weights and biases
            K = k + 1  # Include the residual variance

    if np.isfinite(K) and np.isfinite(log_likelihood):
        AIC = -2.0 * log_likelihood + 2.0 * K  # Calculate AIC
        BIC = -2.0 * log_likelihood + K * np.log(n)  # Calculate BIC
        AIC_corrected = AIC + (2.0 * K * (K + 1.0)) / (n - K - 1.0) if n > K + 1.0 else np.nan  # Calculate corrected AIC
    else:
        AIC = np.nan  # Mark AIC as unavailable
        BIC = np.nan  # Mark BIC as unavailable
        AIC_corrected = np.nan  # Mark corrected AIC as unavailable

    metrics = {"CV_R2": np.mean(test_r2), "CV_R2_SD": np.std(test_r2, ddof=1), "CV_RMSE": np.mean(test_rmse), "CV_RMSE_SD": np.std(test_rmse, ddof=1), "Train_R2": np.mean(train_r2), "Train_R2_SD": np.std(train_r2, ddof=1), "Train_RMSE": np.mean(train_rmse), "Train_RMSE_SD": np.std(train_rmse, ddof=1), "R2-Gap": np.mean(train_r2) - np.mean(test_r2), "AIC": AIC, "BIC": BIC, "AIC_corrected": AIC_corrected}  # Package the scalar metrics
    return metrics, fold_prediction_results  # Return the model metrics and fold-model predictions

def consensus_prediction(MLApp):
    try:
        selected_models = get_selected_models(MLApp)  # Obtain the checked trained models
        selected_names = MLApp.SelectedModelNames  # Obtain their corresponding learner names
        if len(selected_models) == 0: raise ValueError("Please select at least one model.")  # Require a selected model

        X = MLApp.Data.iloc[:, :-1].copy()  # Extract the input features
        y = pd.to_numeric(MLApp.Data.iloc[:, -1]).to_numpy(dtype=float)  # Extract the observed response
        prediction_columns = []  # Store predictions from individual models
        statsmodels_learners = {"OLS", "WLS", "GLS", "GLM", "RLM", "QuantReg"}  # Define statsmodels learners

        for learner_name, mdl in zip(selected_names, selected_models):
            if learner_name in statsmodels_learners:
                X_prediction = sm.add_constant(X, has_constant="add")  # Add the statsmodels intercept column
                model_prediction = mdl.predict(X_prediction)  # Generate the statsmodels prediction
            else:
                model_prediction = mdl.predict(X)  # Generate the scikit-learn prediction

            model_prediction = np.asarray(model_prediction, dtype=float).reshape(-1)  # Convert the prediction to a vector
            prediction_columns.append(model_prediction)  # Store the current prediction

        predictions = np.column_stack(prediction_columns)  # Combine predictions as observations × models
        number_models = predictions.shape[1]  # Determine the number of models
        yp = np.mean(predictions, axis=1)  # Calculate the consensus mean prediction

        if number_models > 1:
            StdErr = np.std(predictions, axis=1, ddof=1) / np.sqrt(number_models)  # Calculate the consensus standard error
        else:
            StdErr = np.zeros(len(y))  # Use zero when only one model is selected

        ax = create_axes(MLApp.Axes01)  # Obtain the embedded axes
        sample_number = np.arange(1, len(y) + 1)  # Create the sample numbers
        ax.plot(sample_number, y, color="#2a82da", marker=".", markersize=3, linestyle="None", label="Observed response")  # Plot observations
        ax.errorbar(sample_number, yp, yerr=StdErr, capsize=0, linewidth=0.7, color="red", label="Consensus prediction ± SE")  # Plot consensus results
        ax.set_xlabel("Sample number")  # Set the x-axis label
        ax.set_ylabel("Response, y")  # Set the y-axis label
        ax.set_title(f"Consensus Prediction ({number_models} Models)")  # Set the title
        ax.legend(fontsize=7)  # Display the legend
        app = QtWidgets.QApplication.instance(); app.AdjustFigure = (ax.figure, ax);
        ax.figure.canvas.draw_idle()  # Refresh the figure

        MLApp.ConsensusPrediction = yp  # Store the consensus prediction
        MLApp.ConsensusStandardError = StdErr  # Store its standard error
        MLApp.SelectedModelPredictions = predictions  # Store individual predictions

    except Exception as error:
        err_msg = f"{type(error).__name__}: {error}"  # Construct the error message
        QtWidgets.QMessageBox.critical(MLApp, "Consensus Prediction", err_msg)  # Display the error


def plot_model_performance(MLApp, performance_parameter = "R2"):
    # Get the model evaluation results
    models = MLApp.ModelResults; 
    selected_models, selected_names = get_selected_models(MLApp)
    print(selected_models, selected_names)
    match performance_parameter:
        case "R2":
            R2 = []; Model_Names=[]; 

            for mdl, mdl_name in zip(selected_models, selected_names):
                model_name = mdl_name;  X= MLApp.X; y = MLApp.y
                if model_name in ("OLS","WLS","GLS","GLM","RLM","QuantReg"):
                    X = sm.add_constant(X, has_constant = "add")
                    y_pred = np.asarray(mdl.predict(X), dtype=float).reshape(-1) 
                else:
                    y_pred = mdl.predict(X);

                r2 = np.round(r2_score(y_true=y, y_pred=y_pred),2)
                R2.append(r2)
                Model_Names.append(model_name)
            R2 = np.asarray(R2); Model_Names=np.asarray(Model_Names);
            R2_idx = np.argsort(R2); R2_sroted = R2[R2_idx]; Model_Names_sorted=Model_Names[R2_idx]; print(selected_models, Model_Names, Model_Names_sorted)
            ax = create_axes(MLApp.Axes02)
            idx = np.arange(len(R2)) + 1
            bars = ax.barh(idx, R2_sroted)
            ax.set_yticks(idx); ax.set_xlabel(performance_parameter); ax.set_title(f"Model Performance Comparison: Best CV fold {performance_parameter}")
            ax.set_yticklabels(Model_Names_sorted);
            l=np.arange(len(R2))+1; 
            for idxi, r2i in zip(l, R2_sroted): 
                ax.text(r2i, idxi, f"{r2i:.2f}", ha="left", va = "center")

            app = QtWidgets.QApplication.instance(); app.AdjustFigure03 = (ax.figure, ax); 
            ax.figure.canvas.draw_idle() 
            ax.figure.tight_layout()

        case "RMSE":
            RMSE = []; Model_Names=[]; 
            for mdl, mdl_name in zip(selected_models, selected_names):
                model_name = mdl_name; X= MLApp.X; y = MLApp.y
                if model_name in ("OLS","WLS","GLS","GLM","RLM","QuantReg"):
                    X = sm.add_constant(X, has_constant = "add")
                    y_pred = np.asarray(mdl.predict(X), dtype=float).reshape(-1) 
                else:
                    y_pred = mdl.predict(X);
                
                rmse = mean_squared_error(y_true=y, y_pred=y_pred); 
                RMSE.append(rmse)
                Model_Names.append(model_name)
            RMSE = np.asarray(RMSE); Model_Names=np.asarray(Model_Names);
            RMSE_idx = np.argsort(RMSE); RMSE_idx = np.flipud(RMSE_idx); RMSE_sroted = RMSE[RMSE_idx]; Model_Names_sorted=Model_Names[RMSE_idx];
            ax = create_axes(MLApp.Axes02)
            idx = np.arange(len(RMSE)) + 1
            bars = ax.barh(idx, RMSE_sroted)
            ax.set_yticks(idx); ax.set_xlabel(performance_parameter); ax.set_title(f"Model Performance Comparison: Best CV fold {performance_parameter}")
            ax.set_yticklabels(Model_Names_sorted);
            l=np.arange(len(RMSE))+1; 
            for idxi, rmsei in zip(l, RMSE_sroted): 
                ax.text(rmsei, idxi, f"{rmsei:.2f}", ha="left", va = "center")

            app = QtWidgets.QApplication.instance(); app.AdjustFigure03 = (ax.figure, ax);
            ax.figure.canvas.draw_idle()
            ax.figure.tight_layout()
            

        case "AIC"|"BIC":
            AIC = []; BIC=[];  Model_Names = []; 
            for mdl in selected_models:
                model_name=type(mdl).__name__; X= MLApp.X; y = MLApp.y
                if model_name in ("RegressionResultsWrapper","GLMResultsWrapper", "RLMResultsWrapper"):
                    X = sm.add_constant(X, has_constant = "add")
                    y_pred = np.asarray(mdl.predict(X), dtype=float).reshape(-1) 
                else:
                    y_pred = mdl.predict(X);
                
                residual = y_pred - y; mu, sigma = norm.fit(residual); 
                l = norm.logpdf(residual, loc = mu, scale = sigma).sum()
                n = residual.size
                match model_name:
                    case "LinearRegression"| "Lasso"| "Ridge"| "ElasticNet"| "SGDRegressor"|"LinearSVR":
                        k_coefficients = mdl.coef_.size+ mdl.intercept_.size + 1
                    case "SVR"|"NuSVR":
                        if mdl.kernel =="linear":
                            k_coefficients = mdl.coef_.size + mdl.intercept_.size
                        else:
                            k_coefficients = mdl.dual_coef_.shape[1] +  mdl.intercept_.size
                    case "GaussianProcessRegressor":
                        k_coefficients = mdl.kernel_.theta
                        if k_coefficients.size == 0: k_coefficients = 0
                        l = mdl.log_marginal_likelihood_value_
                    case "MLPRegressor":
                        w_size = []; b_size =[]
                        for weights in mdl.coefs_: weights_size = weights.size; w_size.append(weights_size)
                        for biases in mdl.intercepts_: biases_size = biases.size; b_size.append(biases_size)
                        w_size = np.asarray(w_size, dtype = int).sum();
                        b_size = np.asarray(b_size, dtype= int).sum();
                        k_coefficients = w_size+ b_size + 1
                    case "DecisionTreeRegressor" | "ExtraTreeRegressor" | "RandomForestRegressor" | "ExtraTreesRegressor" | "GradientBoostingRegressor" | "AdaBoostRegressor" | "BaggingRegressor" | "HistGradientBoostingRegressor":
                        continue
                    case "RegressionResultsWrapper" | "GLMResultsWrapper"|"RLMResultsWrapper":
                        k_coefficients = mdl.params.size; 
                        l = mdl.llf
                    case "LinearGAM":
                        k_coefficients = mdl.statistics_["edof"]

                aic = -2*l + 2*k_coefficients
                bic = -2*l + k_coefficients* np.log(n)
                
                AIC.append(aic)
                BIC.append(bic)
                Model_Names.append(model_name)
            
            if performance_parameter =="AIC":
                Par = AIC
            elif performance_parameter =="BIC":
                Par = BIC

            Par = np.asarray(Par); Model_Names=np.asarray(Model_Names);
            Par_idx = np.argsort(Par); Par_idx = np.flipud(Par_idx); Par_sroted = Par[Par_idx]; Model_Names_sorted=Model_Names[Par_idx];
            ax = create_axes(MLApp.Axes02)
            idx = np.arange(len(Par)) + 1
            bars = ax.barh(idx, Par_sroted)
            ax.set_yticks(idx); ax.set_xlabel(performance_parameter); ax.set_title(f"Model Performance Comparison: Best CV fold {performance_parameter}")
            ax.set_yticklabels(Model_Names_sorted);
            app = QtWidgets.QApplication.instance(); app.AdjustFigure03 = (ax.figure, ax);
            ax.figure.tight_layout()
            


                        

                        
        



