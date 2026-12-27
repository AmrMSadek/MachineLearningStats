from PyQt6 import QtWidgets, QtCore
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import joblib
import os

from matplotlib import pyplot as plt
from scipy.stats import t
from sklearn.linear_model import(LinearRegression, Lasso, Ridge, ElasticNet, SGDRegressor)
from sklearn.svm import(SVR, NuSVR, LinearSVR)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (RBF, Matern, RationalQuadratic, DotProduct, Exponentiation, ExpSineSquared, WhiteKernel, ConstantKernel,
                                              PairwiseKernel)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neural_network import MLPRegressor
from sklearn.tree import(DecisionTreeRegressor, ExtraTreeRegressor)
from sklearn.ensemble import(RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor,
AdaBoostRegressor, BaggingRegressor, HistGradientBoostingRegressor)
from sklearn.metrics import r2_score, root_mean_squared_error, mean_absolute_error, mean_squared_error
from sklearn.model_selection import cross_val_predict, KFold

import statsmodels.api as sm
import ast
from pygam import LinearGAM

from PlotsLib import MyFig, create_axes
from ModelPerformance import  plot_model_performance, get_selected_models


def initialize_models_tree(MLApp):
    MLApp.MDLs = [];
    MLApp.MDLsList.clear();
    MLApp.MDLsList.setHeaderLabel("Available ML Models")

def add_model_to_tree(MLApp, mdl):
    name_role = int(QtCore.Qt.ItemDataRole.UserRole)  # Role used to store the learner name
    index_role = name_role + 1  # Role used to store the model index
    learner_name = MLApp.Learner.currentText().strip()  # Obtain the selected learner name

    for row in range(MLApp.MDLsList.topLevelItemCount()):
        item = MLApp.MDLsList.topLevelItem(row)  # Obtain an existing tree item
        if item.data(0, name_role) == learner_name:
            model_index = item.data(0, index_role)  # Obtain the existing model index
            MLApp.MDLs[model_index] = mdl  # Replace the previous trial with the latest model
            item.setText(0, f"{model_index}. {learner_name}")  # Refresh the displayed name
            return  # Stop because the model has been replaced

    model_index = len(MLApp.MDLs)  # Determine the index for a new learner
    MLApp.MDLs.append(mdl)  # Store the new model
    item = QtWidgets.QTreeWidgetItem([f"{model_index}. {learner_name}"])  # Create its tree item
    item.setFlags(item.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)  # Enable its checkbox
    item.setCheckState(0, QtCore.Qt.CheckState.Checked)  # Select the model initially
    item.setData(0, name_role, learner_name)  # Store the learner name
    item.setData(0, index_role, model_index)  # Store the model index
    MLApp.MDLsList.addTopLevelItem(item)  # Add the learner to the tree


def save_load_results(MLApp):
    action = MLApp.SaveLoadResults.currentText()

    if action not in ("Save Results", "Load Results"):
        return

    window = MLApp.MainWindow
    temp_path = None

    # Use the same roles as add_model_to_tree().
    name_role = int(QtCore.Qt.ItemDataRole.UserRole)
    index_role = name_role + 1

    try:
        # FilePath must include the filename and extension.
        FilePath = getattr(window, "FilePath", None)

        if not FilePath:
            raise ValueError("Please save or load a project first.")

        path = Path(FilePath)

        if not path.is_file() or path.suffix.lower() != ".mlstats":
            raise ValueError(
                "FilePath must refer to an existing .mlstats file."
            )

        project_state = joblib.load(path)

        if not isinstance(project_state, dict):
            raise ValueError("The selected file is not a project dictionary.")

        match action:
            case "Save Results":

                # Collect every model currently displayed in the tree.
                # This preserves loaded models when another model is added.
                models = {}
                model_list = getattr(MLApp, "MDLs", [])

                for row in range(MLApp.MDLsList.topLevelItemCount()):
                    item = MLApp.MDLsList.topLevelItem(row)

                    learner_name = item.data(0, name_role)
                    model_index = item.data(0, index_role)

                    if learner_name is None or model_index is None:
                        raise ValueError(
                            f"Model item {row} has missing name/index data."
                        )

                    learner_name = str(learner_name).strip()
                    model_index = int(model_index)

                    if not learner_name:
                        raise ValueError(f"Model item {row} has no learner name.")

                    if not 0 <= model_index < len(model_list):
                        raise ValueError(
                            f"Invalid model index for {learner_name}."
                        )

                    if learner_name in models:
                        raise ValueError(
                            f"Duplicate learner name: {learner_name}"
                        )

                    models[learner_name] = model_list[model_index]

                if not models:
                    QtWidgets.QMessageBox.warning(
                        MLApp, "No models", "No models are available to save."
                    )
                    return

                X = MLApp.X
                y = MLApp.y

                results = {
                    "ModelResults": models,
                    "X": X,
                    "y": y,
                }

                # Update model information while preserving existing project data.
                project_state["ml_mdls"] = models
                project_state["X"] = X
                project_state["y"] = y
                project_state["ml_results"] = results

                # Protect the original file if serialization fails.
                with tempfile.NamedTemporaryFile(
                    dir=path.parent,
                    suffix=".tmp",
                    delete=False
                ) as temporary_file:
                    temp_path = temporary_file.name

                joblib.dump(project_state, temp_path)
                os.replace(temp_path, path)

                # Keep application attributes synchronized.
                MLApp.ModelResults = dict(models)
                window.MLResults = results

                QtWidgets.QMessageBox.information(
                    MLApp,
                    "Save successful",
                    f"Saved {len(models)} trained model(s)."
                )

            case "Load Results":

                # Support the model sections used by earlier save versions.
                results = (
                    project_state.get("ml_results")
                    or project_state.get("MLResults")
                    or {}
                )

                if not isinstance(results, dict):
                    raise ValueError("The saved ML results have an invalid format.")

                saved_models = project_state.get("ml_mdls")

                if saved_models is None:
                    saved_models = results.get("ModelResults")

                if not saved_models:
                    QtWidgets.QMessageBox.warning(
                        MLApp,
                        "No saved models",
                        "This file has no saved ML models."
                    )
                    return

                if isinstance(saved_models, dict):
                    models = dict(saved_models)

                elif isinstance(saved_models, list):
                    # Older files stored models without learner names.
                    # Recover labels from class names and retain duplicates.
                    models = {}

                    for model in saved_models:
                        base_name = type(model).__name__
                        learner_name = base_name
                        suffix = 2

                        while learner_name in models:
                            learner_name = f"{base_name} ({suffix})"
                            suffix += 1

                        models[learner_name] = model

                else:
                    raise ValueError("The saved models have an invalid format.")

                # Validate and read the data before changing the interface.
                X = (
                    project_state["X"]
                    if "X" in project_state
                    else results["X"]
                )
                y = (
                    project_state["y"]
                    if "y" in project_state
                    else results["y"]
                )

                # Rebuild the model list and tree together.
                # Clearing first prevents duplicate entries on repeated loads.
                MLApp.MDLsList.clear()
                MLApp.MDLs = []

                restored_models = {}

                for model_index, (learner_name, model) in enumerate(
                    models.items()
                ):
                    learner_name = str(learner_name)

                    MLApp.MDLs.append(model)
                    restored_models[learner_name] = model

                    item = QtWidgets.QTreeWidgetItem(
                        [f"{model_index}. {learner_name}"]
                    )

                    item.setFlags(
                        item.flags()
                        | QtCore.Qt.ItemFlag.ItemIsUserCheckable
                    )

                    item.setCheckState(
                        0, QtCore.Qt.CheckState.Checked
                    )

                    item.setData(0, name_role, learner_name)
                    item.setData(0, index_role, model_index)

                    MLApp.MDLsList.addTopLevelItem(item)

                MLApp.ModelResults = restored_models
                MLApp.X = X
                MLApp.y = y

                window.MLResults = {
                    "ModelResults": restored_models,
                    "X": X,
                    "y": y,
                }

    except Exception as error:
        QtWidgets.QMessageBox.critical(
            MLApp,
            "Save/load error",
            str(error)
        )

        

def evaluate_ML_model(regressionwindow):
    MLApp = regressionwindow; 
    K_fold = int(MLApp.KFoldValue.text());
    running = QtWidgets.QProgressDialog("Running model evaluation","",0,0,MLApp)
    running.setWindowTitle("Model Evaluation"); running.setCancelButton(None)
    running.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
    running.setMinimumDuration(0); running.show(); QtWidgets.QApplication.processEvents();
    try:
        learner = MLApp.Learner.currentText()
        X = MLApp.Data.iloc[:, :-1]
        y = MLApp.Data.iloc[:, -1]
        cv_method = KFold(n_splits =K_fold, shuffle = True, random_state = 1729)
        
        MDL = []; R2 = [];
        match learner:
            case "LinearRegression":
                fit_intercept = MLApp.Function01.currentText() == "True"
                copy_X = MLApp.Function02.currentText() == "True"
                positive = MLApp.Function03.currentText() == "True"
                tol = float(MLApp.Parameter01.text())
                n_jobs = MLApp.Parameter02.text().strip()
                if n_jobs.lower() == "none":
                    n_jobs = None
                else:
                    n_jobs = int(n_jobs)
                for train_idx, test_idx in cv_method.split(X=X, y=y):
                    X_train = X.iloc[train_idx]; y_train = y.iloc[train_idx]; 
                    mdl = LinearRegression(fit_intercept=fit_intercept, copy_X=copy_X, positive=positive, n_jobs=n_jobs, tol=tol)
                    mdl.fit(X_train, y_train); 
                    X_test = X.iloc[test_idx]; y_true = y.iloc[test_idx]
                    y_pred = mdl.predict(X_test)
                    r2 = r2_score(y_true = y_true, y_pred = y_pred)
                    MDL.append(mdl); R2.append(r2)
                idx = np.argmax(R2);
                mdl = MDL[idx];
            case "Lasso":
                fit_intercept = MLApp.Function01.currentText() == "True";
                copy_X = MLApp.Function02.currentText() == "True";
                positive = MLApp.Function03.currentText() == "True";
                precpompute = MLApp.Function04.currentText() == "True";
                warm_start = MLApp.Function05.currentText() == "True";
                selection = MLApp.Function06.currentText();

                alpha = float(MLApp.Parameter01.text());
                max_iter = float(MLApp.Parameter02.text());
                tol = float(MLApp.Parameter03.text());
                random_state = MLApp.Parameter04.text();
                if random_state == "None":
                    random_state = None;
                else:
                    random_state = float(MLApp.Parameter04.text());
                for train_idx, test_idx in cv_method.split(X=X, y=y):
                    X_train = X.iloc[train_idx]; y_train = y.iloc[train_idx]; 
                    mdl = Lasso(fit_intercept = fit_intercept, copy_X = copy_X, positive = positive, warm_start = warm_start, selection = selection)
                    mdl.fit(X_train, y_train); 
                    X_test = X.iloc[test_idx]; y_true = y.iloc[test_idx]
                    y_pred = mdl.predict(X_test)
                    r2 = r2_score(y_true = y_true, y_pred = y_pred)
                    MDL.append(mdl); R2.append(r2)
                idx = np.argmax(R2);
                mdl = MDL[idx];
                
            case "Ridge":
                fit_intercept = MLApp.Function01.currentText() == "True";
                copy_X = MLApp.Function02.currentText() == "True";
                positive = MLApp.Function03.currentText() == "True";
                solver = MLApp.Function04.currentText();
                
                alpha = float(MLApp.Parameter01.text());
                max_iter =MLApp.Parameter02.text(); 
                if max_iter == "None":
                    max_iter = None;
                else:
                    max_iter = float(max_iter);
                for train_idx, test_idx in cv_method.split(X=X, y=y):
                    X_train = X.iloc[train_idx]; y_train = y.iloc[train_idx];
                    mdl = Ridge(fit_intercept = fit_intercept, copy_X = copy_X, positive = positive, solver = solver, alpha = alpha, max_iter = max_iter);
                    mdl.fit(X_train, y_train);
                    X_test = X.iloc[test_idx]; y_true = y.iloc[test_idx]
                    y_pred = mdl.predict(X_test)
                    r2 = r2_score(y_true = y_true, y_pred = y_pred)
                    MDL.append(mdl); R2.append(r2)
                idx = np.argmax(R2);
                mdl = MDL[idx];
            case "ElasticNet":
                fit_intercept = MLApp.Function01.currentText() == "True";
                copy_X = MLApp.Function02.currentText() == "True";
                positive = MLApp.Function03.currentText() == "True";
                precompute = MLApp.Function04.currentText() == "True";
                warm_start = MLApp.Function05.currentText() == "True";
                selection = MLApp.Function06.currentText();  

                alpha = float(MLApp.Parameter01.text());
                max_iter = int(float(MLApp.Parameter02.text()));
                tol = float(MLApp.Parameter03.text());
                random_state = MLApp.Parameter04.text();
                if random_state == "None":
                    random_state = None;
                else:
                    random_state = float(MLApp.Parameter04.text());
                l1_ratio = float(MLApp.Parameter05.text());
                for train_idx, test_idx in cv_method.split(X=X, y=y):
                    X_train = X.iloc[train_idx]; y_train = y.iloc[train_idx];  
                    mdl = ElasticNet(fit_intercept = fit_intercept, copy_X = copy_X, positive = positive, precompute = precompute, warm_start = warm_start, selection = selection,
                                                    alpha = alpha, max_iter = max_iter, tol = tol, random_state = random_state, l1_ratio = l1_ratio);
                    mdl.fit(X_train, y_train);  
                    X_test = X.iloc[test_idx]; y_true = y.iloc[test_idx]
                    y_pred = mdl.predict(X_test)
                    r2 = r2_score(y_true = y_true, y_pred = y_pred)
                    MDL.append(mdl); R2.append(r2)
                idx = np.argmax(R2);
                mdl = MDL[idx];
            case "SGDRegressor":
                fit_intercept = MLApp.Function01.currentText() == "True";
                loss = MLApp.Function02.currentText();
                penalty = MLApp.Function03.currentText();
                shuffle = MLApp.Function04.currentText() == "True";
                learning_rate = MLApp.Function05.currentText();
                early_stopping = MLApp.Function06.currentText() == "True";
                warm_start = MLApp.Function07.currentText() == "True";
                average = MLApp.Function08.currentText() == "True";

                alpha = float(MLApp.Parameter01.text());
                l1_ratio = float(MLApp.Parameter02.text());
                max_iter = int(float(MLApp.Parameter03.text()));
                verbose = int(float(MLApp.Parameter04.text()));
                epsilon = float(MLApp.Parameter05.text());
                random_state = MLApp.Parameter06.text();
                if random_state.lower() == "none":
                    random_state = None;
                else:
                    random_state = float(random_state);
                eta0 = float(MLApp.Parameter07.text());
                power_t = float(MLApp.Parameter08.text());
                validation_fraction = float(MLApp.Parameter09.text());
                n_iter_no_change = int(float(MLApp.Parameter10.text()));
                for train_idx, test_idx in cv_method.split(X=X, y=y):
                    X_train = X.iloc[train_idx]; y_train = y.iloc[train_idx];  
                    mdl = SGDRegressor(fit_intercept=fit_intercept, loss= loss, penalty = penalty, shuffle = shuffle, 
                                                       learning_rate = learning_rate, early_stopping = early_stopping, warm_start = warm_start, average = average,
                                                      alpha = alpha, l1_ratio = l1_ratio, max_iter = max_iter, verbose = verbose, epsilon = epsilon, random_state = random_state,
                                                      eta0 = eta0, power_t = power_t, validation_fraction = validation_fraction, n_iter_no_change = n_iter_no_change);
                    mdl.fit(X_train, y_train);  
                    X_test = X.iloc[test_idx]; y_true = y.iloc[test_idx]
                    y_pred = mdl.predict(X_test)
                    r2 = r2_score(y_true = y_true, y_pred = y_pred)
                    MDL.append(mdl); R2.append(r2)
                idx = np.argmax(R2);
                mdl = MDL[idx];
                
            case "SVR":
                kernel = MLApp.Function01.currentText();
                gamma = MLApp.Function02.currentText();
                shrinking = MLApp.Function03.currentText() == "True";
                verbose = MLApp.Function04.currentText() == "True"; 

                degree = int(float(MLApp.Parameter01.text()));
                coef0 = float(MLApp.Parameter02.text());
                epsilon = float(MLApp.Parameter03.text());
                C = float(MLApp.Parameter04.text());
                cache_size = int(float(MLApp.Parameter05.text()));
                max_iter = int(float(MLApp.Parameter06.text()));
                tol = float(MLApp.Parameter07.text());
                for train_idx, test_idx in cv_method.split(X=X, y=y):
                    X_train = X.iloc[train_idx]; y_train = y.iloc[train_idx];  
                    mdl = SVR(kernel = kernel, gamma = gamma, shrinking = shrinking, verbose = verbose, 
                                             degree = degree, coef0 = coef0, epsilon = epsilon, C = C, cache_size = cache_size, max_iter = max_iter, tol = tol);
                    mdl.fit(X_train, y_train);  
                    X_test = X.iloc[test_idx]; y_true = y.iloc[test_idx]
                    y_pred = mdl.predict(X_test)
                    r2 = r2_score(y_true = y_true, y_pred = y_pred)
                    MDL.append(mdl); R2.append(r2)
                idx = np.argmax(R2);
                mdl = MDL[idx];
        
            case "NuSVR":
                kernel = MLApp.Function01.currentText();
                gamma = MLApp.Function02.currentText();
                shrinking = MLApp.Function03.currentText() == "True";
                verbose = MLApp.Function04.currentText() == "True";  

                degree = int(float(MLApp.Parameter01.text()));
                coef0 = float(MLApp.Parameter02.text());
                nu = float(MLApp.Parameter03.text());
                C = float(MLApp.Parameter04.text());
                cache_size = int(float(MLApp.Parameter05.text()));
                max_iter = int(float(MLApp.Parameter06.text()));
                tol = float(MLApp.Parameter07.text());
                for train_idx, test_idx in cv_method.split(X=X, y=y):
                    X_train = X.iloc[train_idx]; y_train = y.iloc[train_idx];  
                    mdl =NuSVR(kernel = kernel, gamma = gamma, shrinking = shrinking, verbose = verbose, 
                                             degree = degree, coef0 = coef0, nu = nu, C = C, cache_size = cache_size, max_iter = max_iter, tol = tol);
                    mdl.fit(X_train, y_train);  
                    X_test = X.iloc[test_idx]; y_true = y.iloc[test_idx]
                    y_pred = mdl.predict(X_test)
                    r2 = r2_score(y_true = y_true, y_pred = y_pred)
                    MDL.append(mdl); R2.append(r2)
                idx = np.argmax(R2);
                mdl = MDL[idx];
                

            case "LinearSVR":
                loss = MLApp.Function01.currentText();
                fit_intercept = MLApp.Function02.currentText() == "True";
                dual = MLApp.Function03.currentText();

                epsilon = float(MLApp.Parameter01.text());
                intercept_scaling = int(float(MLApp.Parameter02.text()));
                verbose = int(float(MLApp.Parameter03.text()));
                C = float(MLApp.Parameter04.text());
                random_state = MLApp.Parameter05.text();
                if random_state.lower() == "none":
                    random_state = None;
                else:
                    random_state = float(random_state);
                max_iter = int(float(MLApp.Parameter06.text()));
                tol = float(MLApp.Parameter07.text());
                for train_idx, test_idx in cv_method.split(X=X, y=y):
                    X_train = X.iloc[train_idx]; y_train = y.iloc[train_idx];  
                    mdl = LinearSVR(loss = loss, fit_intercept = fit_intercept, dual = dual,
                                                   epsilon = epsilon, intercept_scaling = intercept_scaling, verbose = verbose, C = C, random_state = random_state,
                                                   max_iter = max_iter, tol = tol);
                    mdl.fit(X_train, y_train);  
                    X_test = X.iloc[test_idx]; y_true = y.iloc[test_idx]
                    y_pred = mdl.predict(X_test)
                    r2 = r2_score(y_true = y_true, y_pred = y_pred)
                    MDL.append(mdl); R2.append(r2)
                idx = np.argmax(R2);
                mdl = MDL[idx];
            case "GaussianProcessRegressor":
                kernel_name = MLApp.Function01.currentText();
                kernel_map = {"None": None, "RBF": RBF(), "Matern": Matern(), "RationalQuadratic": RationalQuadratic(), "DotProduct": DotProduct(),
                              "WhiteKernel": WhiteKernel(), "ConstantKernel": ConstantKernel(),"ExpSineSquared": ExpSineSquared(), "PairwiseKernel": PairwiseKernel()};
                kernel = kernel_map[kernel_name];
                
                optimizer_name = MLApp.Function02.currentText();
                available_optimizer = {"fmin_l_bfgs_b":"fmin_l_bfgs_b", "callable":callable, "None": None}
                optimizer = available_optimizer[optimizer_name];
                
                normalize_y = MLApp.Function03.currentText() == "True";
                copy_X_train = MLApp.Function04.currentText() == "True";

                alpha = float(MLApp.Parameter01.text());
                n_restarts_optimizer = int(float(MLApp.Parameter02.text()));
                n_targets = MLApp.Parameter03.text()
                if n_targets.lower() == "none":
                    n_targets = None;
                else:
                    n_targets = int(float(n_targets))
                random_state = MLApp.Parameter04.text()
                if random_state.lower() == "none":
                    random_state = None;
                else:
                    random_state = int(float(random_state))
                for train_idx, test_idx in cv_method.split(X=X, y=y):
                    X_train = X.iloc[train_idx]; y_train = y.iloc[train_idx];  
                    gpr = GaussianProcessRegressor(kernel = kernel, optimizer = optimizer, normalize_y = normalize_y, copy_X_train = copy_X_train,
                                                                  alpha = alpha, n_restarts_optimizer = n_restarts_optimizer, n_targets = n_targets, random_state = random_state)
                    mdl = make_pipeline(StandardScaler(), gpr)
                    mdl.fit(X_train, y_train);  
                    X_test = X.iloc[test_idx]; y_true = y.iloc[test_idx]
                    y_pred = mdl.predict(X_test)
                    r2 = r2_score(y_true = y_true, y_pred = y_pred)
                    MDL.append(mdl); R2.append(r2)
                idx = np.argmax(R2);
                mdl = MDL[idx];
                
            case "MLPRegressor":
                loss = MLApp.Function01.currentText();
                activation = MLApp.Function02.currentText()
                solver = MLApp.Function03.currentText();
                learning_rate = MLApp.Function04.currentText();
                shuffle = MLApp.Function05.currentText() == "True";
                verbose = MLApp.Function06.currentText() == "True";
                warm_start = MLApp.Function07.currentText() == "True";
                nesterovs_momentum = MLApp.Function08.currentText() == "True";
                early_stopping = MLApp.Function09.currentText() == "True";
                batch_size = MLApp.Function10.currentText();

                hidden_layer_sizes = ast.literal_eval(MLApp.Parameter01.text().strip());
                alpha = float(MLApp.Parameter02.text());
                learning_rate_init = float(MLApp.Parameter03.text());
                power_t = float(MLApp.Parameter04.text());
                max_iter = int(float(MLApp.Parameter05.text()));
                random_state = MLApp.Parameter06.text();
                if random_state.lower() == "none":
                    random_state = None;
                else:
                    random_state = int(float(random_state))
                tol = float(MLApp.Parameter07.text());
                validation_fraction = float(MLApp.Parameter08.text());
                beta_1 = float(MLApp.Parameter09.text());
                beta_2 =float(MLApp.Parameter10.text());
                epsilon = float(MLApp.Parameter11.text());
                n_iter_no_change = int(float(MLApp.Parameter12.text()));
                for train_idx, test_idx in cv_method.split(X=X, y=y):
                    X_train = X.iloc[train_idx]; y_train = y.iloc[train_idx];  
                    mdl = MLPRegressor(loss = loss, activation = activation, solver = solver, learning_rate = learning_rate, shuffle = shuffle,
                                                     verbose = verbose, warm_start = warm_start, nesterovs_momentum = nesterovs_momentum, early_stopping = early_stopping,
                                                     batch_size = batch_size, hidden_layer_sizes = hidden_layer_sizes, alpha = alpha, learning_rate_init = learning_rate_init,
                                                     power_t = power_t, max_iter = max_iter, random_state = random_state, tol = tol, validation_fraction = validation_fraction,
                                                     beta_1 = beta_1, beta_2 = beta_2, epsilon = epsilon, n_iter_no_change = n_iter_no_change);
                    mdl.fit(X_train, y_train);  
                    X_test = X.iloc[test_idx]; y_true = y.iloc[test_idx]
                    y_pred = mdl.predict(X_test)
                    r2 = r2_score(y_true = y_true, y_pred = y_pred)
                    MDL.append(mdl); R2.append(r2)
                idx = np.argmax(R2);
                mdl = MDL[idx];
            case "DecisionTreeRegressor":
                criterion = MLApp.Function01.currentText();
                splitter = MLApp.Function02.currentText();

                max_depth = MLApp.Parameter01.text();
                if max_depth.lower() == "none":
                    max_depth = None;
                else:
                    max_depth=float(max_depth)
                    
                min_samples_split = int(float(MLApp.Parameter02.text()));
                min_samples_leaf = int(float(MLApp.Parameter03.text()));
                min_weight_fraction_leaf = float(MLApp.Parameter04.text());
                
                random_state = MLApp.Parameter05.text();
                if random_state.lower() == "none":
                    random_state = None;
                else:
                    random_state = int(float(random_state))
                    
                max_leaf_nodes  = MLApp.Parameter06.text();
                if max_leaf_nodes .lower() == "none":
                    max_leaf_nodes  = None;
                else:
                    max_leaf_nodes  = int(float(random_state))
                    
                min_impurity_decrease = float(MLApp.Parameter07.text());
                ccp_alpha = float(MLApp.Parameter08.text());

                monotonic_cst = MLApp.Parameter09.text();
                if monotonic_cst.lower() == "none":
                    monotonic_cst = None;
                else:
                    monotonic_cst = (float(random_state))
                for train_idx, test_idx in cv_method.split(X=X, y=y):
                    X_train = X.iloc[train_idx]; y_train = y.iloc[train_idx];  
                    mdl = DecisionTreeRegressor(criterion = criterion, splitter = splitter, max_depth = max_depth, min_samples_split = min_samples_split,
                                                               min_samples_leaf = min_samples_leaf, min_weight_fraction_leaf = min_weight_fraction_leaf,
                                                               random_state = random_state, max_leaf_nodes = max_leaf_nodes, min_impurity_decrease = min_impurity_decrease,
                                                               ccp_alpha = ccp_alpha, monotonic_cst = monotonic_cst);
                    mdl.fit(X_train, y_train);  
                    X_test = X.iloc[test_idx]; y_true = y.iloc[test_idx]
                    y_pred = mdl.predict(X_test)
                    r2 = r2_score(y_true = y_true, y_pred = y_pred)
                    MDL.append(mdl); R2.append(r2)
                idx = np.argmax(R2);
                mdl = MDL[idx];
            case "ExtraTreeRegressor":
                criterion = MLApp.Function01.currentText();
                splitter = MLApp.Function02.currentText();

                max_depth = MLApp.Parameter01.text();
                if max_depth.lower() == "none":
                    max_depth = None;
                else:
                    max_depth=float(max_depth)
                    
                min_samples_split = int(float(MLApp.Parameter02.text()));
                min_samples_leaf = int(float(MLApp.Parameter03.text()));
                min_weight_fraction_leaf = float(MLApp.Parameter04.text());
                
                random_state = MLApp.Parameter05.text();
                if random_state.lower() == "none":
                    random_state = None;
                else:
                    random_state = int(float(random_state))
                    
                max_leaf_nodes  = MLApp.Parameter06.text();
                if max_leaf_nodes .lower() == "none":
                    max_leaf_nodes  = None;
                else:
                    max_leaf_nodes  = int(float(random_state))
                    
                min_impurity_decrease = float(MLApp.Parameter07.text());
                ccp_alpha = float(MLApp.Parameter08.text());

                monotonic_cst = MLApp.Parameter09.text();
                if monotonic_cst.lower() == "none":
                    monotonic_cst = None;
                else:
                    monotonic_cst = (float(random_state))
                for train_idx, test_idx in cv_method.split(X=X, y=y):
                    X_train = X.iloc[train_idx]; y_train = y.iloc[train_idx];  
                    mdl = DecisionTreeRegressor(criterion = criterion, splitter = splitter, max_depth = max_depth, min_samples_split = min_samples_split,
                                                               min_samples_leaf = min_samples_leaf, min_weight_fraction_leaf = min_weight_fraction_leaf,
                                                               random_state = random_state, max_leaf_nodes = max_leaf_nodes, min_impurity_decrease = min_impurity_decrease,
                                                               ccp_alpha = ccp_alpha, monotonic_cst = monotonic_cst);
                    mdl.fit(X_train, y_train);  
                    X_test = X.iloc[test_idx]; y_true = y.iloc[test_idx]
                    y_pred = mdl.predict(X_test)
                    r2 = r2_score(y_true = y_true, y_pred = y_pred)
                    MDL.append(mdl); R2.append(r2)
                idx = np.argmax(R2);
                mdl = MDL[idx];
                
            case "RandomForestRegressor":
                criterion = MLApp.Function01.currentText()
                bootstrap = MLApp.Function02.currentText() == "True"
                oob_score = MLApp.Function03.currentText() == "True"
                warm_start = MLApp.Function04.currentText() == "True"
                n_estimators = int(MLApp.Parameter01.text())
                max_depth = MLApp.Parameter02.text().strip()
                if max_depth.lower() == "none":
                    max_depth = None
                else:
                    max_depth = int(max_depth)
                min_samples_split = int(float(MLApp.Parameter03.text().strip()))
                min_samples_leaf = int(float(MLApp.Parameter04.text().strip()))
                max_features = float(MLApp.Parameter05.text().strip())
                max_leaf_nodes = MLApp.Parameter06.text().strip()
                if max_leaf_nodes.lower() == "none":
                    max_leaf_nodes = None
                else:
                    max_leaf_nodes = int(float(max_leaf_nodes))
                    
                min_impurity_decrease = float(MLApp.Parameter07.text())
                
                n_jobs = MLApp.Parameter08.text().strip()
                if n_jobs.lower() == "none":
                    n_jobs = None
                else:
                    n_jobs = int(float(n_jobs))
                    
                random_state = MLApp.Parameter09.text().strip()
                if random_state.lower() == "none":
                    random_state = None
                else:
                    random_state = int(float(random_state))
                    
                verbose = int(float(MLApp.Parameter10.text()))
                ccp_alpha = float(MLApp.Parameter11.text())
                
                max_samples = MLApp.Parameter12.text().strip()
                if max_samples.lower() == "none":
                    max_samples = None
                else:
                    max_samples = int(float(max_samples))
                for train_idx, test_idx in cv_method.split(X=X, y=y):
                    X_train = X.iloc[train_idx]; y_train = y.iloc[train_idx];  
                    mdl = RandomForestRegressor(criterion=criterion, bootstrap=bootstrap, oob_score=oob_score, warm_start=warm_start, n_estimators=n_estimators,
                                                    max_depth=max_depth, min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf, 
                                                    max_features=max_features, max_leaf_nodes=max_leaf_nodes, min_impurity_decrease=min_impurity_decrease,
                                                    n_jobs=n_jobs, random_state=random_state, verbose=verbose, ccp_alpha=ccp_alpha, max_samples=max_samples)
                    mdl.fit(X_train, y_train);  
                    X_test = X.iloc[test_idx]; y_true = y.iloc[test_idx]
                    y_pred = mdl.predict(X_test)
                    r2 = r2_score(y_true = y_true, y_pred = y_pred)
                    MDL.append(mdl); R2.append(r2)
                idx = np.argmax(R2);
                mdl = MDL[idx];         
            case "ExtraTreesRegressor":
                criterion = MLApp.Function01.currentText()
                bootstrap = MLApp.Function02.currentText() == "True"
                oob_score = MLApp.Function03.currentText() == "True"
                warm_start = MLApp.Function04.currentText() == "True"
                n_estimators = int(MLApp.Parameter01.text())
                max_depth = MLApp.Parameter02.text().strip()
                if max_depth.lower() == "none":
                    max_depth = None
                else:
                    max_depth = int(max_depth)
                min_samples_split = int(float(MLApp.Parameter03.text().strip()))
                min_samples_leaf = int(float(MLApp.Parameter04.text().strip()))
                max_features = float(MLApp.Parameter05.text().strip())
                max_leaf_nodes = MLApp.Parameter06.text().strip()
                if max_leaf_nodes.lower() == "none":
                    max_leaf_nodes = None
                else:
                    max_leaf_nodes = int(float(max_leaf_nodes))
                    
                min_impurity_decrease = float(MLApp.Parameter07.text())
                
                n_jobs = MLApp.Parameter08.text().strip()
                if n_jobs.lower() == "none":
                    n_jobs = None
                else:
                    n_jobs = int(float(n_jobs))
                    
                random_state = MLApp.Parameter09.text().strip()
                if random_state.lower() == "none":
                    random_state = None
                else:
                    random_state = int(float(random_state))
                    
                verbose = int(float(MLApp.Parameter10.text()))
                ccp_alpha = float(MLApp.Parameter11.text())
                
                max_samples = MLApp.Parameter12.text().strip()
                if max_samples.lower() == "none":
                    max_samples = None
                else:
                    max_samples = int(float(max_samples))
                for train_idx, test_idx in cv_method.split(X=X, y=y):
                    X_train = X.iloc[train_idx]; y_train = y.iloc[train_idx];  
                    mdl = ExtraTreesRegressor(criterion=criterion, bootstrap=bootstrap, oob_score=oob_score, warm_start=warm_start, n_estimators=n_estimators,
                                            max_depth=max_depth, min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf, 
                                             max_features=max_features, max_leaf_nodes=max_leaf_nodes, min_impurity_decrease=min_impurity_decrease,
                                            n_jobs=n_jobs, random_state=random_state, verbose=verbose, ccp_alpha=ccp_alpha, max_samples=max_samples)
                    mdl.fit(X_train, y_train);  
                    X_test = X.iloc[test_idx]; y_true = y.iloc[test_idx]
                    y_pred = mdl.predict(X_test)
                    r2 = r2_score(y_true = y_true, y_pred = y_pred)
                    MDL.append(mdl); R2.append(r2)
                idx = np.argmax(R2);
                mdl = MDL[idx];     
            case "GradientBoostingRegressor":
                loss = MLApp.Function01.currentText()
                warm_start = MLApp.Function02.currentText() == "True"

                n_estimators = int(MLApp.Parameter01.text())
                subsample = (float(MLApp.Parameter02.text().strip()))
                min_samples_split = int(float(MLApp.Parameter03.text().strip()))
                min_samples_leaf = int(float(MLApp.Parameter04.text().strip()))
                min_weight_fraction_leaf = (float(MLApp.Parameter05.text().strip()))
                min_impurity_decrease = float(MLApp.Parameter06.text())
                max_features = float(MLApp.Parameter07.text().strip())
                alpha = float(MLApp.Parameter08.text().strip())

                max_leaf_nodes = MLApp.Parameter09.text().strip()
                if max_leaf_nodes.lower() == "none":
                    max_leaf_nodes = None
                else:
                    max_leaf_nodes = int(float(max_leaf_nodes))

                validation_fraction = float(MLApp.Parameter10.text().strip())
                ccp_alpha = float(MLApp.Parameter11.text())
                learning_rate = float(MLApp.Parameter12.text())
                for train_idx, test_idx in cv_method.split(X=X, y=y):
                    X_train = X.iloc[train_idx]; y_train = y.iloc[train_idx];  
                    mdl = GradientBoostingRegressor(loss=loss, warm_start=warm_start, n_estimators=n_estimators, subsample=subsample,
                                                                    min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf, 
                                                                    min_weight_fraction_leaf=min_weight_fraction_leaf, min_impurity_decrease=min_impurity_decrease, 
                                                                    max_features=max_features, alpha=alpha, max_leaf_nodes=max_leaf_nodes, 
                                                                    validation_fraction=validation_fraction, ccp_alpha=ccp_alpha, learning_rate=learning_rate)
                    mdl.fit(X_train, y_train);  
                    X_test = X.iloc[test_idx]; y_true = y.iloc[test_idx]
                    y_pred = mdl.predict(X_test)
                    r2 = r2_score(y_true = y_true, y_pred = y_pred)
                    MDL.append(mdl); R2.append(r2)
                idx = np.argmax(R2);
                mdl = MDL[idx];   
            case "AdaBoostRegressor":
                loss = MLApp.Function01.currentText()
                estimator = MLApp.Parameter01.text().strip()
                if estimator.lower() == "none":
                    estimator = None
                else:
                    estimator = int(float(estimator))

                n_estimators = int(float(MLApp.Parameter02.text().strip()));
                learning_rate = float(MLApp.Parameter03.text())

                random_state = MLApp.Parameter04.text().strip()
                if random_state.lower() == "none":
                    random_state = None
                else:
                    random_state = int(float(max_leaf_nodes))
                for train_idx, test_idx in cv_method.split(X=X, y=y):
                    X_train = X.iloc[train_idx]; y_train = y.iloc[train_idx];  
                    mdl = AdaBoostRegressor(loss = loss, estimator = estimator, n_estimators = n_estimators, learning_rate = learning_rate ,random_state = random_state)
                    mdl.fit(X_train, y_train);  
                    X_test = X.iloc[test_idx]; y_true = y.iloc[test_idx]
                    y_pred = mdl.predict(X_test)
                    r2 = r2_score(y_true = y_true, y_pred = y_pred)
                    MDL.append(mdl); R2.append(r2)
                idx = np.argmax(R2);
                mdl = MDL[idx];
            case "BaggingRegressor":
                bootstrap = MLApp.Function01.currentText() == "True"
                bootstrap_features = MLApp.Function02.currentText() == "True"
                oob_score = MLApp.Function03.currentText() == "True"
                warm_start = MLApp.Function04.currentText() == "True"

                estimator = MLApp.Parameter01.text().strip()
                if estimator.lower() == "none":
                    estimator = None

                n_estimators = int(MLApp.Parameter02.text())
                
                max_samples = MLApp.Parameter03.text().strip()
                if max_samples.lower() == "none":
                    max_samples = None
                else:
                    max_samples = (float(max_samples))

                max_features = (float(MLApp.Parameter04.text().strip()));

                n_jobs = MLApp.Parameter05.text().strip()
                if n_jobs.lower() == "none":
                    n_jobs = None
                else:
                    n_jobs = int(float(n_jobs))   

                random_state = MLApp.Parameter06.text().strip()
                if random_state.lower() == "none":
                    random_state = None
                else:
                    random_state = int(float(random_state))
                
                verbose = int(float(MLApp.Parameter07.text()))                
                for train_idx, test_idx in cv_method.split(X=X, y=y):
                    X_train = X.iloc[train_idx]; y_train = y.iloc[train_idx];  
                    mdl = BaggingRegressor(estimator=estimator, n_estimators=n_estimators, max_samples=max_samples, max_features=max_features, 
                                                           bootstrap=bootstrap, bootstrap_features=bootstrap_features, oob_score=oob_score, warm_start=warm_start,
                                                           n_jobs=n_jobs, random_state=random_state, verbose=verbose)
                    mdl.fit(X_train, y_train);  
                    X_test = X.iloc[test_idx]; y_true = y.iloc[test_idx]
                    y_pred = mdl.predict(X_test)
                    r2 = r2_score(y_true = y_true, y_pred = y_pred)
                    MDL.append(mdl); R2.append(r2)
                idx = np.argmax(R2);
                mdl = MDL[idx];                  
            case "HistGradientBoostingRegressor":
                loss = MLApp.Function01.currentText().strip()
                early_stopping_text = MLApp.Function02.currentText().strip()
                early_stopping = {"auto": "auto", "True": True, "False": False}[early_stopping_text]
                scoring = MLApp.Function03.currentText().strip()
                if scoring.lower() == "none":
                    scoring = None
                warm_start = MLApp.Function04.currentText() == "True"
                interaction_cst = MLApp.Function05.currentText().strip()
                if interaction_cst.lower() == "none":
                    interaction_cst = None                

                quantile_text = MLApp.Parameter01.text().strip()
                if quantile_text.lower() == "none":
                    quantile = None
                else:
                    quantile = float(quantile_text)
                    
                if loss == "quantile" and (quantile is None or not 0 < quantile < 1):
                    raise ValueError("For quantile loss, enter a quantile strictly between 0 and 1.")
                    
                learning_rate = float(MLApp.Parameter02.text());
                max_iter = int(float(MLApp.Parameter03.text()));
                
                max_leaf_nodes = MLApp.Parameter04.text().strip();
                if max_leaf_nodes.lower() == "none":
                    max_leaf_nodes = None;
                else: 
                    max_leaf_nodes = int(float(max_leaf_nodes))
                
                max_depth = MLApp.Parameter05.text().strip();
                if max_depth.lower() == "none":
                    max_depth = None;
                else: 
                    max_depth = int(float(max_leaf_nodes))

                
                min_samples_leaf = int(float(MLApp.Parameter06.text()));
                l2_regularization = float(MLApp.Parameter07.text())
                max_features = float(MLApp.Parameter08.text())
                max_bins = int(float(MLApp.Parameter09.text()))

                monotonic_cst = MLApp.Parameter10.text().strip();
                if monotonic_cst.lower() == "none":
                    monotonic_cst = None;

                validation_fraction = float(MLApp.Parameter11.text().strip())
                n_iter_no_change = int(float(MLApp.Parameter12.text()))
                for train_idx, test_idx in cv_method.split(X=X, y=y):
                    X_train = X.iloc[train_idx]; y_train = y.iloc[train_idx];  
                    mdl = HistGradientBoostingRegressor(loss=loss, early_stopping=early_stopping, scoring=scoring, warm_start=warm_start, 
                                                                        interaction_cst=interaction_cst, quantile=quantile, learning_rate=learning_rate, 
                                                                        max_iter=max_iter, max_leaf_nodes=max_leaf_nodes, max_depth=max_depth, 
                                                                        min_samples_leaf=min_samples_leaf, l2_regularization=l2_regularization, 
                                                                        max_features=max_features, max_bins=max_bins, monotonic_cst=monotonic_cst, 
                                                                        validation_fraction=validation_fraction, n_iter_no_change=n_iter_no_change,)
                    mdl.fit(X_train, y_train);  
                    X_test = X.iloc[test_idx]; y_true = y.iloc[test_idx]
                    y_pred = mdl.predict(X_test)
                    r2 = r2_score(y_true = y_true, y_pred = y_pred)
                    MDL.append(mdl); R2.append(r2)
                idx = np.argmax(R2);
                mdl = MDL[idx];                
            case "OLS":
                missing = MLApp.Function01.currentText().strip();
                method = MLApp.Function02.currentText().strip();
                cov_type = MLApp.Function03.currentText().strip();
                use_t = MLApp.Function04.currentText().strip();
                if use_t.lower() == "none":
                    use_t = None;
                else:
                    use_t=use_t == "True";
                    
                cov_kwds = MLApp.Parameter01.text().strip();
                if cov_kwds.lower() == 'none':
                    cov_kwds = None
                X = MLApp.Data.iloc[:, :-1]
                y = pd.to_numeric(MLApp.Data.iloc[:, -1])
                for train_idx, test_idx in cv_method.split(X=X, y=y):
                    X_train = X.iloc[train_idx]; y_train = y.iloc[train_idx];  
                    X_OLS = sm.add_constant(X_train, has_constant="add")
                    mdl = sm.OLS(y_train, X_OLS, missing=missing).fit(method=method, cov_type=cov_type, cov_kwds=cov_kwds, use_t=use_t)

                    X_test = X.iloc[test_idx]; y_true = y.iloc[test_idx]
                    X_test = sm.add_constant(X_test, has_constant = "add")
                    y_pred = np.asarray(mdl.predict(X_test), dtype=float).reshape(-1) 
                    r2 = r2_score(y_true = y_true, y_pred = y_pred)
                    MDL.append(mdl); R2.append(r2)
                idx = np.argmax(R2);
                mdl = MDL[idx];    
                MLApp.OLSParameters = {"missing": missing, "method": method, "cov_type": cov_type, "cov_kwds": cov_kwds, "use_t": use_t}   
                
            case "WLS":
                missing = MLApp.Function01.currentText().strip();
                method = MLApp.Function02.currentText().strip();
                cov_type = MLApp.Function03.currentText().strip();
                use_t = MLApp.Function04.currentText().strip();
                if use_t.lower() == "none":
                    use_t = None;
                else:
                    use_t == use_t == "True";
                cov_kwds = MLApp.Parameter01.text().strip();
                if cov_kwds.lower() == 'none':
                    cov_kwes = None
                weights = float(MLApp.Parameter02.text());
                X = MLApp.Data.iloc[:, :-1]
                y = pd.to_numeric(MLApp.Data.iloc[:, -1])
                for train_idx, test_idx in cv_method.split(X=X, y=y):
                    X_train = X.iloc[train_idx]; y_train = y.iloc[train_idx];  
                    X_WLS = sm.add_constant(X_train, has_constant="add")
                    mdl = sm.WLS(y_train, X_WLS, missing=missing).fit(method=method, cov_type=cov_type, cov_kwds=cov_kwds, use_t=use_t, weights = weights)
                    X_test = X.iloc[test_idx]; y_true = y.iloc[test_idx]
                    X_test = sm.add_constant(X_test, has_constant = "add")
                    y_pred = np.asarray(mdl.predict(X_test), dtype=float).reshape(-1) 
                    r2 = r2_score(y_true = y_true, y_pred = y_pred)
                    MDL.append(mdl); R2.append(r2)
                idx = np.argmax(R2);
                mdl = MDL[idx];  
                MLApp.WLSParameters = {"missing": missing, "method": method, "cov_type": cov_type, "cov_kwds": cov_kwds, "use_t": use_t, "weights": weights}   
               
            case "GLS":
                missing = MLApp.Function01.currentText().strip();
                method = MLApp.Function02.currentText().strip();
                cov_type = MLApp.Function03.currentText().strip();
                use_t = MLApp.Function04.currentText().strip();
                if use_t.lower() == "none":
                    use_t = None;
                else:
                    use_t == use_t == "True";
                    
                    
                cov_kwds = MLApp.Parameter01.text().strip();
                if cov_kwds.lower() == 'none':
                    cov_kwds = None
                sigma = float(MLApp.Parameter02.text());
                X = MLApp.Data.iloc[:, :-1]
                y = pd.to_numeric(MLApp.Data.iloc[:, -1])
                for train_idx, test_idx in cv_method.split(X=X, y=y):
                    X_train = X.iloc[train_idx]; y_train = y.iloc[train_idx];  
                    X_GLS = sm.add_constant(X_train, has_constant="add")
                    mdl = sm.GLS(y_train, X_GLS, missing=missing).fit(method=method, cov_type=cov_type, cov_kwds=cov_kwds, use_t=use_t, sigma = sigma)
                    X_test = X.iloc[test_idx]; y_true = y.iloc[test_idx]
                    X_test = sm.add_constant(X_test, has_constant = "add")
                    y_pred = np.asarray(mdl.predict(X_test), dtype=float).reshape(-1) 
                    r2 = r2_score(y_true = y_true, y_pred = y_pred)
                    MDL.append(mdl); R2.append(r2)
                idx = np.argmax(R2);
                mdl = MDL[idx];
                
                MLApp.GLSParameters = {"missing": missing, "method": method, "cov_type": cov_type, "cov_kwds": cov_kwds, "use_t": use_t, "sigma": sigma}   

            case "GLM":
                family_name = MLApp.Function01.currentText().strip()
                family_classes = {"Gaussian": sm.families.Gaussian, "Binomial": sm.families.Binomial, "Poisson": sm.families.Poisson, "Gamma": sm.families.Gamma, "InverseGaussian": sm.families.InverseGaussian, "NegativeBinomial": sm.families.NegativeBinomial, "Tweedie": sm.families.Tweedie}
                family = family_classes[family_name]()
                method = MLApp.Function02.currentText().strip()
                cov_type = MLApp.Function03.currentText().strip()
                use_t = MLApp.Function04.currentText().strip()
                if use_t.lower() == "none":
                    use_t = None
                else:
                    use_t = use_t == "True"
                missing = MLApp.Function05.currentText().strip()
                full_output = MLApp.Function06.currentText().strip() == "True"
                disp = MLApp.Function07.currentText().strip() == "True"
                offset_text = MLApp.Parameter01.text().strip()
                offset = None if offset_text.lower() == "none" else np.asarray(ast.literal_eval(offset_text), dtype=float)
                freq_weights_text = MLApp.Parameter02.text().strip()
                freq_weights = None if freq_weights_text.lower() == "none" else np.asarray(ast.literal_eval(freq_weights_text), dtype=float)
                var_weights_text = MLApp.Parameter03.text().strip()
                var_weights = None if var_weights_text.lower() == "none" else np.asarray(ast.literal_eval(var_weights_text), dtype=float)
                start_params_text = MLApp.Parameter04.text().strip()
                start_params = None if start_params_text.lower() == "none" else np.asarray(ast.literal_eval(start_params_text), dtype=float)
                maxiter = int(float(MLApp.Parameter05.text()))
                tol = float(MLApp.Parameter06.text())
                cov_kwds_text = MLApp.Parameter07.text().strip()
                cov_kwds = None if cov_kwds_text.lower() == "none" else ast.literal_eval(cov_kwds_text)
                max_start_irls = int(float(MLApp.Parameter08.text()))
                X = MLApp.Data.iloc[:, :-1]
                y = pd.to_numeric(MLApp.Data.iloc[:, -1])
                for parameter_name, values in (("offset", offset), ("freq_weights", freq_weights), ("var_weights", var_weights)):
                    if values is not None and (values.ndim != 1 or len(values) != len(y)):
                        raise ValueError(f"{parameter_name} must contain one value per data row.")
                if start_params is not None and (start_params.ndim != 1 or len(start_params) != X_GLM.shape[1]):
                    raise ValueError("start_params must contain one value per coefficient, including the intercept.")
                for train_idx, test_idx in cv_method.split(X=X, y=y):
                    X_train = X.iloc[train_idx]; y_train = y.iloc[train_idx];  
                    X_GLM = sm.add_constant(X_train, has_constant="add")
                    mdl = sm.GLM(y_train, X_GLM, family=family, missing=missing, offset=offset, freq_weights=freq_weights, var_weights=var_weights).fit(method=method, cov_type=cov_type, use_t=use_t, full_output=full_output, disp=disp, start_params=start_params, maxiter=maxiter, tol=tol, cov_kwds=cov_kwds, max_start_irls=max_start_irls)
                    X_test = X.iloc[test_idx]; y_true = y.iloc[test_idx]
                    X_test = sm.add_constant(X_test, has_constant = "add")
                    y_pred = np.asarray(mdl.predict(X_test), dtype=float).reshape(-1) 
                    r2 = r2_score(y_true = y_true, y_pred = y_pred)
                    MDL.append(mdl); R2.append(r2)
                idx = np.argmax(R2);
                mdl = MDL[idx];
                MLApp.GLMParameters = {"family": family_name, "method": method, "cov_type": cov_type, "use_t": use_t, "missing": missing, "full_output": full_output, "disp": disp, "offset": offset, "freq_weights": freq_weights, "var_weights": var_weights, "start_params": start_params, "maxiter": maxiter, "tol": tol, "cov_kwds": cov_kwds, "max_start_irls": max_start_irls}

            case "RLM":
                M_name = MLApp.Function01.currentText().strip()
                if M_name == "Hample":
                    M_name = "Hampel"
                M_class = getattr(sm.robust.norms, M_name, None)
                if M_class is None:
                    raise ValueError(f"The robust function '{M_name}' is unavailable in your statsmodels version.")
                if M_name == "MQuantileNorm":
                    M = M_class(q=0.5, base_norm=sm.robust.norms.HuberT())
                else:
                    M = M_class()
                missing = MLApp.Function02.currentText().strip()
                scale_est_name = MLApp.Function03.currentText().strip()
                if scale_est_name.lower() == "mad":
                    scale_est = "mad"
                elif scale_est_name == "HuberScale":
                    scale_est = sm.robust.scale.HuberScale()
                else:
                    raise ValueError("Select mad or HuberScale for scale_est.")
                cov = MLApp.Function04.currentText().strip()
                update_scale = MLApp.Function05.currentText().strip() == "True"
                conv = MLApp.Function06.currentText().strip()
                maxiter_value = float(MLApp.Parameter01.text().strip())
                if not maxiter_value.is_integer() or maxiter_value < 1:
                    raise ValueError("maxiter must be a positive integer.")
                maxiter = int(maxiter_value)
                tol = float(MLApp.Parameter02.text().strip())
                start_params_text = MLApp.Parameter03.text().strip()
                if start_params_text.lower() == "none":
                    start_params = None
                else:
                    start_params = np.asarray(ast.literal_eval(start_params_text), dtype=float)
                start_scale_text = MLApp.Parameter04.text().strip()
                if start_scale_text.lower() == "none":
                    start_scale = None
                else:
                    start_scale = float(start_scale_text)
                    if start_scale <= 0:
                        raise ValueError("start_scale must be positive.")
                X = MLApp.Data.iloc[:, :-1]
                y = pd.to_numeric(MLApp.Data.iloc[:, -1])
                if start_params is not None:
                    if start_params.ndim != 1 or len(start_params) != X_RLM.shape[1]:
                        raise ValueError("start_params must contain one value per coefficient, including the intercept.")
                for train_idx, test_idx in cv_method.split(X=X, y=y):
                    X_train = X.iloc[train_idx]; y_train = y.iloc[train_idx];  
                    X_RLM = sm.add_constant(X_train, has_constant="add")
                    mdl = sm.RLM(y_train, X_RLM, M=M, missing=missing).fit(maxiter=maxiter, tol=tol, scale_est=scale_est, cov=cov, update_scale=update_scale, conv=conv, start_params=start_params)
                    X_test = X.iloc[test_idx]; y_true = y.iloc[test_idx]
                    X_test = sm.add_constant(X_test, has_constant = "add")
                    y_pred = np.asarray(mdl.predict(X_test), dtype=float).reshape(-1) 
                    r2 = r2_score(y_true = y_true, y_pred = y_pred)
                    MDL.append(mdl); R2.append(r2)
                idx = np.argmax(R2);
                mdl = MDL[idx];
                MLApp.RLMParameters = {"M_name": M_name, "M": M, "missing": missing, "scale_est": scale_est, "cov": cov, "update_scale": update_scale, "conv": conv, "maxiter": maxiter, "tol": tol, "start_params": start_params}
           
            case "QuantReg":
                vcov = MLApp.Function01.currentText().strip()
                kernel = MLApp.Function02.currentText().strip()
                bandwidth = MLApp.Function03.currentText().strip()
                q = float(MLApp.Parameter01.text().strip())
                if not 0 < q < 1:
                    raise ValueError("q must be strictly between 0 and 1.")
                max_iter_value = float(MLApp.Parameter02.text().strip())
                if not max_iter_value.is_integer() or max_iter_value < 1:
                    raise ValueError("max_iter must be a positive integer.")
                max_iter = int(max_iter_value)
                p_tol = float(MLApp.Parameter03.text().strip())
                if not np.isfinite(p_tol) or p_tol <= 0:
                    raise ValueError("p_tol must be a finite positive number.")
                X = MLApp.Data.iloc[:, :-1]
                y = pd.to_numeric(MLApp.Data.iloc[:, -1])
                for train_idx, test_idx in cv_method.split(X=X, y=y):
                    X_train = X.iloc[train_idx]; y_train = y.iloc[train_idx];  
                    X_QuantReg = sm.add_constant(X_train, has_constant="add")
                    mdl = sm.QuantReg(y_train, X_QuantReg).fit(q=q, vcov=vcov, kernel=kernel, bandwidth=bandwidth, max_iter=max_iter, p_tol=p_tol)
                    X_test = X.iloc[test_idx]; y_true = y.iloc[test_idx]
                    X_test = sm.add_constant(X_test, has_constant = "add")
                    y_pred = np.asarray(mdl.predict(X_test), dtype=float).reshape(-1) 
                    r2 = r2_score(y_true = y_true, y_pred = y_pred)
                    MDL.append(mdl); R2.append(r2)
                idx = np.argmax(R2);
                mdl = MDL[idx];
                MLApp.QuantRegParameters = {"q": q, "vcov": vcov, "kernel": kernel, "bandwidth": bandwidth, "max_iter": max_iter, "p_tol": p_tol}

            case "LinearGAM":
                terms = MLApp.Function01.currentText().strip()
                if terms != "auto":
                    raise ValueError("Select 'auto'. Explicit terms require a defined pyGAM term expression.")
                callbacks = [MLApp.Function02.currentText().strip()]
                fit_intercept = MLApp.Function03.currentText().strip() == "True"
                verbose = MLApp.Function04.currentText().strip() == "True"
                max_iter_value = float(MLApp.Parameter01.text().strip())
                if not max_iter_value.is_integer() or max_iter_value < 1:
                    raise ValueError("max_iter must be a positive integer.")
                max_iter = int(max_iter_value)
                tol = float(MLApp.Parameter02.text().strip())
                if not np.isfinite(tol) or tol <= 0:
                    raise ValueError("tol must be a finite positive number.")
                scale_text = MLApp.Parameter03.text().strip()
                if scale_text.lower() == "none":
                    scale = None
                else:
                    scale = float(scale_text)
                    if not np.isfinite(scale) or scale <= 0:
                        raise ValueError("scale must be None or a finite positive number.")
                X = MLApp.Data.iloc[:, :-1]
                y = pd.to_numeric(MLApp.Data.iloc[:, -1])
                for train_idx, test_idx in cv_method.split(X=X, y=y):
                    X_train = X.iloc[train_idx]; y_train = y.iloc[train_idx];  
                    mdl = LinearGAM(terms=terms, callbacks=callbacks, fit_intercept=fit_intercept, verbose=verbose, max_iter=max_iter, tol=tol, scale=scale)
                    mdl.fit(X_train, y_train)
                    X_test = X.iloc[test_idx]; y_true = y.iloc[test_idx]
                    y_pred = mdl.predict(X_test)
                    r2 = r2_score(y_true = y_true, y_pred = y_pred)
                    MDL.append(mdl); R2.append(r2)
                idx = np.argmax(R2);
                mdl = MDL[idx];
                

                
            case _:
                raise ValueError("Please select model.")

        MLApp = regressionwindow
        learner = MLApp.Learner.currentText()
        X = MLApp.Data.iloc[:, :-1]
        y = pd.to_numeric(MLApp.Data.iloc[:, -1])
        

        # Train the model and calculate predicted responses.
        if learner in ("OLS","WLS","GLS","GLM","RLM","QuantReg"):
            X_prediction = sm.add_constant(X, has_constant = "add")
            y_pred = np.asarray(mdl.predict(X_prediction), dtype=float).reshape(-1) 
            parameters = getattr(MLApp, f"{learner}Parameters").copy()
        else:
            y_pred = mdl.predict(X);
            parameters = mdl.get_params()

        # Save results:
        R2_model = np.round(r2_score(y_true = y, y_pred=y_pred),2)
        if getattr(MLApp, "ModelResults", None) is None:
            MLApp.ModelResults = {}
        MLApp.ModelResults[learner] = mdl;
        MLApp.X = X.copy()
        MLApp.y = y.copy()

        # Updating model list
        add_model_to_tree(MLApp, mdl);

        # Plotting model response:
        ax = create_axes(MLApp.Axes01)  # Create or clear the plotting axes
        fig = ax.figure
        sample_number = np.arange(1, len(y) + 1)  # Create the sample numbers
        ax.scatter(sample_number, y, color="#2a82da", s=8, label="Observed response", zorder=3)  # Plot the observed responses
        ax.plot(sample_number, y_pred, color="black", linewidth=1.2, label="Model prediction", zorder=3)  # Plot the mean prediction in black
        ax.set_xlabel("Sample number")  # Set the horizontal-axis label
        ax.set_ylabel("Response, y")  # Set the vertical-axis label
        ax.set_title(f"{learner}: Best CV Fold (R2 = {R2_model})")  # Set the figure title
        ax.legend(fontsize=7)  # Display the legend
        app = QtWidgets.QApplication.instance(); app.AdjustFigure02 = (ax.figure, ax); fig.tight_layout()
        running.close()
        plot_model_performance(MLApp, performance_parameter = "RMSE")
        MLApp.CrossValidatedRMSE.setChecked(True)

    except Exception as error:
        error_message = f"{type(error).__name__}: {error}"
        print("ERROR:", error_message)
        QtWidgets.QMessageBox.critical(MLApp, "Evaluation Error", error_message)