import numpy as np
import pandas as pd
import ast
from matplotlib import pyplot as plt
from PyQt6 import QtWidgets, QtCore
from sklearn.feature_selection import f_regression, mutual_info_regression, RFECV, SequentialFeatureSelector
from skrebate.relieff import ReliefF
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LassoCV, ElasticNetCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from PlotsLib import MyFig
from AppStyleConfiguations import get_table_data

def evaluate_features(window):
    method = window.FeatureSelectionAnalysis.currentText();
    D = getattr(window, "D_cleaned", None);
    if D  is None: D = getattr(window, "Data", None); 
    if D is None: QtWidgets.QMessageBox.critical(window, "Data error", "Data is not available"); return

    X = D.iloc[:, :-1]; y = D.iloc[:, -1]; feature_names=X.columns;
    

    # Create inputs dialog
    inputs = QtWidgets.QDialog(window); inputs.setWindowTitle(f"{method} inputs:"); layout =QtWidgets.QFormLayout(inputs);
    inputs_button = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
    inputs_button.accepted.connect(inputs.accept);
    inputs_button.rejected.connect(inputs.reject);
    layout.addRow(inputs_button)


    def get_input_parameter_value(input_pars, input_values):
        Inputs =[]
        Vals = []
        for i in np.arange(len(input_pars)):
            input = QtWidgets.QLineEdit(); input.setText(input_values[i]); input.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            layout.addRow(input_pars[i], input)
            Inputs.append(input)
        ground_truth_source = QtWidgets.QComboBox(); ground_truth_source.addItems(["None","Problem informative features", "Reference informative features"]);ground_truth_source.setCurrentText("None")
        layout.addRow("ground truth:", ground_truth_source)

        if inputs.exec() != inputs.DialogCode.Accepted: return
        for i in np.arange(len(Inputs)):
            val = Inputs[i].text().strip(); 
            if val.lower() == "true": val = True
            elif val.lower() == "false": val = False
            elif val.lower() == "none" : val = None
            else:
                try: val = int(val)
                except ValueError:  
                    try: val = float(val)
                    except ValueError: val = val
            
            Vals.append(val)

        Vals.append(ground_truth_source.currentText())

        return Vals

    def evaluate_method_performance(window,method_name, w_sorted, w_idx_zerobase, selected_features, ground_truth_source):
        # Plotting the method results:
        w_idx = w_idx_zerobase + 1; 
        selected_features_idx = np.isin(w_idx, selected_features);
        fig, ax = plt.subplots(nrows=1, ncols=1, figsize = (4,2))
        x=np.arange(len(w_sorted))+1;
        ax.bar(x, w_sorted, alpha = 0.7, label = "Feature Weight")
        ax.bar(x[selected_features_idx],  w_sorted[selected_features_idx], color = "green", alpha = 0.5, label = "Selected features")
        ax.set_xticks(x, labels=w_idx);
        ax.set_xlabel("Feature Index"); ax.set_ylabel("Feature Weight"); 
        ax.set_title(f"{method_name}")

        # Import ground truth
        tbl = window.SummaryTbl
        tbl = get_table_data(tbl); r,c = tbl.shape; 
        row_names = np.array(tbl.iloc[:,0])
        if ground_truth_source != "None" and ("MC informative features" in row_names or "Reference informative features"  in row_names or "Problem informative features"  in row_names):
            idx_ground_truth = []
            for i in np.arange(r): 
                var_i = tbl.iloc[i,0]
                if var_i == ground_truth_source:
                    idx_ground_truth.append(i)
                    
            ground_truth = tbl.iloc[idx_ground_truth[0], 1]
            ground_truth = ast.literal_eval(ground_truth)
            ground_truth = np.asarray(ground_truth, dtype=int)
    
            # Find the position of the ground-truth in the plots
            ground_truth_idx = np.isin(w_idx,ground_truth); ground_truth_idx =np.flatnonzero(ground_truth_idx )+1; 
            ymin, ymax = ax.get_ylim();
            ax.vlines(ground_truth_idx, ymin=ymin, ymax=ymax, color = 'red', linestyles= "--", linewidth =0.5, label ="Gound-Truth")
            ax.set_ylim(ymin, ymax)

            # Performance matrix evaluation
            TP = len(np.intersect1d(selected_features, ground_truth))
            FP = len(np.setdiff1d(selected_features, ground_truth))
            FN = len(np.setdiff1d(ground_truth, selected_features))
            TN = len(w) - TP - FP - FN;

            precision = TP / (TP+FP) if TP+FP > 0 else 0.0; precision = round(precision, 1);
            recall = TP/(TP+FN) if TP+FN > 0 else 0.0; recall = round(recall, 1);
            F1 = 2*precision*recall/(precision+recall) if precision + recall > 0 else 0; F1 = round(F1, 1)
            ax.set_title(f"{method_name} (precision= {precision}, recall= {recall}, F1= {F1})")


        MyFig(None, fig=ax.figure, ax=ax, show_external=False)
        performance_matrix={"Method": method_name, "Precision":precision, "Recall":recall, "F1":F1};
        return performance_matrix

        
    match method:
        
        case "Select":
            return
        case "f_regression":
            method_name="F-Score";
            input_pars = ["center", "force_finite","Threshold"];
            input_values=["True", "True", "0.5"];

            # Prepating the inputs of the selected methof-------------------------------------------------------------
            Vals = get_input_parameter_value(input_pars, input_values); 
            running = QtWidgets.QProgressDialog(f"{method} is running", "", 0, 0, window); 
            running.setWindowTitle("Feature selection analysis") ; running.setMinimumDuration(0)   
            running.show(); 
            pause_loop = QtCore.QEventLoop()  # Keep Qt processing events during the pause
            QtCore.QTimer.singleShot(100, pause_loop.quit)  # End the pause after 100 ms
            pause_loop.exec()  # Wait without blocking the dialog from drawing
            
            w,pval = f_regression(X,y, center=Vals[0], force_finite=Vals[1]); 
            w = w/np.max(w)
            idx = np.argsort(w); idx = np.flipud(idx)
            w_sorted = w[idx]; x = np.arange(len(w));
            Threshold = Vals[2];
            selected_features = np.where(w > Threshold)[0]+1; running.close();
            ground_truth_source = Vals[-1]; performance_matrix = evaluate_method_performance(window=window, method_name=method_name, w_sorted = w_sorted, w_idx_zerobase = idx, selected_features=selected_features, ground_truth_source=ground_truth_source)
            

        case "mutual_info_regression":
            method_name="Mututal Information Regression";
            input_pars = ["n_neighbors", "random_state","n_jobs","Threshold (Fraction of Wmax)"];
            input_values=["3", "None", "None", "0.25"];

            Vals = get_input_parameter_value(input_pars, input_values)
            running = QtWidgets.QProgressDialog(f"{method} is running", "", 0, 0, window); 
            running.setWindowTitle("Feature selection analysis") ; running.setMinimumDuration(0)   
            running.show(); 
            pause_loop = QtCore.QEventLoop()  # Keep Qt processing events during the pause
            QtCore.QTimer.singleShot(100, pause_loop.quit)  # End the pause after 100 ms
            pause_loop.exec()  # Wait without blocking the dialog from drawing

            w = mutual_info_regression(X, y, n_neighbors=Vals[0], random_state=Vals[1], n_jobs = Vals[2])
            w = w/np.max(w)
            idx = np.argsort(w); idx = np.flipud(idx); 
            w_sorted = w[idx]; x=np.arange(len(w)); Threshold=Vals[3]; 
            selected_features = np.where(w > Threshold)[0]+1
            running.close();
            ground_truth_source = Vals[-1]; performance_matrix = evaluate_method_performance(window=window, method_name=method_name, w_sorted = w_sorted, w_idx_zerobase = idx, selected_features=selected_features, ground_truth_source=ground_truth_source)


        case "LassoCV":
            method_name = "Lasso"
            input_pars = ["cv","fit_intercept","n_jobs","eps","alphas","random_state","positive","verbose","Threshold"]
            input_values=["5","True","None","0.001","100","None","False","False","0.5"]
            Vals = get_input_parameter_value(input_pars, input_values)
            running = QtWidgets.QProgressDialog(f"{method} is running", "", 0, 0, window); 
            running.setWindowTitle("Feature selection analysis") ; running.setMinimumDuration(0)   
            running.show(); 
            pause_loop = QtCore.QEventLoop()  # Keep Qt processing events during the pause
            QtCore.QTimer.singleShot(100, pause_loop.quit)  # End the pause after 100 ms
            pause_loop.exec()  # Wait without blocking the dialog from drawing

            LassoMdl = LassoCV(cv=Vals[0], fit_intercept=Vals[1], n_jobs=Vals[2], eps=Vals[3], alphas=Vals[4], random_state=Vals[5],
                               positive=Vals[6], verbose=Vals[7]);
            mdl = make_pipeline(StandardScaler(), LassoMdl)
            mdl.fit(X,y)

            w = mdl.named_steps["lassocv"].coef_; w= np.abs(w); w = w/np.max(w)
            idx = np.argsort(w); idx = np.flipud(idx); x=np.arange(len(idx));
            w_sorted = w[idx]
            Threshold = Vals[-2]
            selected_features = np.where(w>Threshold)[0]+1
            running.close();
            ground_truth_source = Vals[-1]; performance_matrix = evaluate_method_performance(window=window, method_name=method_name, w_sorted = w_sorted, w_idx_zerobase = idx, selected_features=selected_features, ground_truth_source=ground_truth_source)


        case "ElasticNetCV":
            method_name = "Elastic Net"
            input_pars = ["l1_ratio","cv","fit_intercept","n_jobs","eps","alphas","random_state","positive","verbose","Threshold"]
            input_values=["0.5","5","True","None","0.001","100","None","False","False","0.5"]
            Vals = get_input_parameter_value(input_pars, input_values); Threshold = Vals[-2];
            running = QtWidgets.QProgressDialog(f"{method} is running", "", 0, 0, window); 
            running.setWindowTitle("Feature selection analysis") ; running.setMinimumDuration(0)   
            running.show(); 
            pause_loop = QtCore.QEventLoop()  # Keep Qt processing events during the pause
            QtCore.QTimer.singleShot(100, pause_loop.quit)  # End the pause after 100 ms
            pause_loop.exec()  # Wait without blocking the dialog from drawing

            ElasticNetMdl = ElasticNetCV(l1_ratio=Vals[0], cv=Vals[1], fit_intercept=Vals[2], n_jobs=Vals[3], eps=Vals[4], alphas=Vals[5], random_state=Vals[6],
                               positive=Vals[7], verbose=Vals[8])
            
            mdl = make_pipeline(StandardScaler(), ElasticNetMdl)
            mdl.fit(X,y)
            w = mdl.named_steps["elasticnetcv"].coef_; w = np.abs(w);  w = w/np.max(w)
            idx = np.argsort(w); idx = np.flipud(idx); x=np.arange(len(idx));
            selected_features = np.where(w>Threshold)[0]+1
            w_sorted = w[idx];
            running.close();
            ground_truth_source = Vals[-1]; performance_matrix = evaluate_method_performance(window=window, method_name=method_name, w_sorted = w_sorted, w_idx_zerobase = idx, selected_features=selected_features, ground_truth_source=ground_truth_source)


        case "RandomForestRegressor":
            method_name = "Random Forest"
            input_pars = ["n_estimators", "max_depth","min_sample_split","min_sample_leaf","min_weight_fraction_leaf","max_features","max_leaf_nodes",
                          "min_impurity_decrease","bootstrap","oob_score","n_jobs","random_state","verbose","warm_start","ccp_alpha", "max_samples",
                          "Threshold"]
            input_values=["500","None","2","1","0","1","None","0","True","False","None","None","0","False","0","None","0.5"]
            Vals = get_input_parameter_value(input_pars, input_values); Threshold = Vals[-2];
            running = QtWidgets.QProgressDialog(f"{method} is running", "", 0, 0, window); 
            running.setWindowTitle("Feature selection analysis") ; running.setMinimumDuration(0)   
            running.show(); 
            pause_loop = QtCore.QEventLoop()  # Keep Qt processing events during the pause
            QtCore.QTimer.singleShot(100, pause_loop.quit)  # End the pause after 100 ms
            pause_loop.exec()  # Wait without blocking the dialog from drawing

            mdl = RandomForestRegressor(n_estimators=Vals[0], max_depth=Vals[1], min_samples_split=Vals[2], min_samples_leaf=Vals[3],
                                                    min_weight_fraction_leaf=Vals[4], max_features=Vals[5], max_leaf_nodes=Vals[6], min_impurity_decrease=Vals[7],
                                                    bootstrap=Vals[8], oob_score=Vals[9], n_jobs=Vals[10], random_state=Vals[11], verbose=Vals[12],
                                                    warm_start=Vals[13], ccp_alpha=Vals[14], max_samples=Vals[15]); 

            mdl.fit(X,y)
            w = mdl.feature_importances_;  w = w/np.max(w)
            idx = np.argsort(w); idx = np.flipud(idx); x = np.arange(len(idx)); 
            selected_features = np.where(w>Threshold)[0]+1
            w_sorted = w[idx];
            running.close();
            ground_truth_source = Vals[-1]; performance_matrix = evaluate_method_performance(window=window, method_name=method_name, w_sorted = w_sorted, w_idx_zerobase = idx, selected_features=selected_features, ground_truth_source=ground_truth_source)

        case "RFECV_Random_Forest":
            method_name = "RFECV"
            input_pars = ["n_estimators", "max_depth","min_sample_split","min_sample_leaf","min_weight_fraction_leaf","max_features","max_leaf_nodes",
                          "min_impurity_decrease","bootstrap","oob_score","n_jobs","random_state","verbose","warm_start","ccp_alpha", "max_samples",
                          "min_features_to_select","cv","n_jobs","verbose"]
            input_values=["500","None","2","1","0","1","None","0","True","False","None","None","0","False","0","None",
                          "1","5","None","0"]
            Vals = get_input_parameter_value(input_pars, input_values); Threshold = Vals[-2];
            running = QtWidgets.QProgressDialog(f"{method} is running", "", 0, 0, window); 
            running.setWindowTitle("Feature selection analysis") ; running.setMinimumDuration(0)   
            running.show(); 
            pause_loop = QtCore.QEventLoop()  # Keep Qt processing events during the pause
            QtCore.QTimer.singleShot(100, pause_loop.quit)  # End the pause after 100 ms
            pause_loop.exec()  # Wait without blocking the dialog from drawing

            estimator = RandomForestRegressor(n_estimators=Vals[0], max_depth=Vals[1], min_samples_split=Vals[2], min_samples_leaf=Vals[3],
                                                    min_weight_fraction_leaf=Vals[4], max_features=Vals[5], max_leaf_nodes=Vals[6], min_impurity_decrease=Vals[7],
                                                    bootstrap=Vals[8], oob_score=Vals[9], n_jobs=Vals[10], random_state=Vals[11], verbose=Vals[12],
                                                    warm_start=Vals[13], ccp_alpha=Vals[14], max_samples=Vals[15]); 
            
            mdl = RFECV(estimator=estimator, min_features_to_select=Vals[16], cv=Vals[17], n_jobs=Vals[18], verbose=Vals[19]).fit(X,y)
            selected_features = np.where(mdl.support_)[0] + 1 ; 
            w = 1.0/mdl.ranking_.astype(float); w = w/np.max(w)
            idx = np.argsort(w); idx = np.flipud(idx); x = np.arange(len(idx)); 
            w_sorted = w[idx]; running.close();
            ground_truth_source = Vals[-1]; performance_matrix = evaluate_method_performance(window=window, method_name=method_name, w_sorted = w_sorted, w_idx_zerobase = idx, selected_features=selected_features, ground_truth_source=ground_truth_source)


        case "permutation_importance":
            method_name = "Permutation Importance"
            input_pars = ["n_estimators", "max_depth","min_sample_split","min_sample_leaf","min_weight_fraction_leaf","max_features","max_leaf_nodes",
                          "min_impurity_decrease","bootstrap","oob_score","n_jobs","random_state","verbose","warm_start","ccp_alpha", "max_samples",
                          "n_repeats(int)","n_jbos(int)","max_samples(int)","random_state(int)","Threshold(float)"]
            input_values=["500","None","2","1","0","1","None","0","True","False","None","None","0","False","0","None",
                          "20","None","1.0","1729","0.25"]
            Vals = get_input_parameter_value(input_pars, input_values); Threshold = Vals[-2];
            running = QtWidgets.QProgressDialog(f"{method} is running", "", 0, 0, window); 
            running.setWindowTitle("Feature selection analysis") ; running.setMinimumDuration(0)   
            running.show(); 
            pause_loop = QtCore.QEventLoop()  # Keep Qt processing events during the pause
            QtCore.QTimer.singleShot(100, pause_loop.quit)  # End the pause after 100 ms
            pause_loop.exec()  # Wait without blocking the dialog from drawing

            estimator = RandomForestRegressor(n_estimators=Vals[0], max_depth=Vals[1], min_samples_split=Vals[2], min_samples_leaf=Vals[3],
                                                    min_weight_fraction_leaf=Vals[4], max_features=Vals[5], max_leaf_nodes=Vals[6], min_impurity_decrease=Vals[7],
                                                    bootstrap=Vals[8], oob_score=Vals[9], n_jobs=Vals[10], random_state=Vals[11], verbose=Vals[12],
                                                    warm_start=Vals[13], ccp_alpha=Vals[14], max_samples=Vals[15]).fit(X,y); 
            
            mdl = permutation_importance(estimator=estimator, X=X, y=y, n_repeats=Vals[16], n_jobs=Vals[17], max_samples=Vals[18], random_state=Vals[19])
            w = mdl.importances_mean; w = np.abs(w);  w = w/np.max(w)
            selected_features = np.where(w>Threshold)[0] + 1; 
            idx = np.argsort(w); idx = np.flipud(idx); x = np.arange(len(idx));
            w_sorted = w[idx]; running.close()
            ground_truth_source = Vals[-1]; performance_matrix = evaluate_method_performance(window=window, method_name=method_name, w_sorted = w_sorted, w_idx_zerobase = idx, selected_features=selected_features, ground_truth_source=ground_truth_source)


        case "GradientboostingRegressor":
            method_name = "Gradient boosting"
            input_pars = ["loss","learning_rate","n_estimators", "subsample","criterion", "min_samples_split", "min_samples_leaf", "min_weight_fraction_leaf",
                          "max_depth", "min_impurity_decrease", "random_state", "max_features","alpha","warm_start","Threshold"]
            input_values=["squared_error","0.1","500","1.0","friedman_mse","2","1","0","3","0","None","None","0.9","False","0.5"]
            Vals = get_input_parameter_value(input_pars, input_values); Threshold = Vals[-2];
            
            running = QtWidgets.QProgressDialog(f"{method} is running", "", 0, 0, window); 
            running.setWindowTitle("Feature selection analysis") ; running.setMinimumDuration(0)   
            running.show(); 
            pause_loop = QtCore.QEventLoop()  # Keep Qt processing events during the pause
            QtCore.QTimer.singleShot(100, pause_loop.quit)  # End the pause after 100 ms
            pause_loop.exec()  # Wait without blocking the dialog from drawing
            mdl = GradientBoostingRegressor(loss=Vals[0], learning_rate=Vals[1], n_estimators=Vals[2], subsample=Vals[3], criterion=Vals[4],
                                            min_samples_split=Vals[5], min_samples_leaf=Vals[6],min_weight_fraction_leaf=Vals[7],
                                            max_depth=Vals[8], min_impurity_decrease=Vals[9], random_state=Vals[10], max_features=Vals[11], 
                                            alpha=Vals[12], warm_start=Vals[13])

            mdl.fit(X,y)
            w = mdl.feature_importances_; w = w/np.max(w)
            idx = np.argsort(w); idx = np.flipud(idx); x = np.arange(len(idx)); 
            selected_features = np.where(w>Threshold)[0]+1
            w_sorted = w[idx]; running.close()
            ground_truth_source = Vals[-1]; performance_matrix = evaluate_method_performance(window=window, method_name=method_name, w_sorted = w_sorted, w_idx_zerobase = idx, selected_features=selected_features, ground_truth_source=ground_truth_source)


        case "ExtraTreesRegressor":
            method_name = "Extra trees"            
            input_pars = ["n_estimators","criterion","max_depth",  "min_samples_split", "min_samples_leaf", "min_weight_fraction_leaf",
                          "max_features","max_leaf_nodes", "min_impurity_decrease","bootstrap","oob_score","N_jobs","random_state","warm_start",
                          "ccp_alpha","max_samples","Threshold"]
            input_values=["500","squared_error","None","2","1","0","1","None","0","False","False","None","None","False","0","None","0.5"]
            Vals = get_input_parameter_value(input_pars, input_values); Threshold = Vals[-2];
            running = QtWidgets.QProgressDialog(f"{method} is running", "", 0, 0, window); 
            running.setWindowTitle("Feature selection analysis") ; running.setMinimumDuration(0)   
            running.show(); 
            pause_loop = QtCore.QEventLoop()  # Keep Qt processing events during the pause
            QtCore.QTimer.singleShot(100, pause_loop.quit)  # End the pause after 100 ms
            pause_loop.exec()  # Wait without blocking the dialog from drawing
            mdl = ExtraTreesRegressor(n_estimators=Vals[0], criterion=Vals[1], max_depth=Vals[2], min_samples_split=Vals[3], min_samples_leaf=Vals[4],
                                      min_weight_fraction_leaf=Vals[5], max_features=Vals[6], max_leaf_nodes=Vals[7], min_impurity_decrease=Vals[8],
                                      bootstrap=Vals[9],oob_score=Vals[10], n_jobs=Vals[11], random_state=Vals[12], warm_start=Vals[13], ccp_alpha=Vals[14],
                                      max_samples=Vals[15])

            mdl.fit(X,y)
            w = mdl.feature_importances_; w = w/np.max(w)
            idx = np.argsort(w); idx = np.flipud(idx); x = np.arange(len(idx)); 
            selected_features = np.where(w>Threshold)[0]+1
            w_sorted = w[idx]; running.close()
            ground_truth_source = Vals[-1]; performance_matrix = evaluate_method_performance(window=window, method_name=method_name, w_sorted = w_sorted, w_idx_zerobase = idx, selected_features=selected_features, ground_truth_source=ground_truth_source)


        case "GaussianProcessRegressor":
            method_name = "Gaussian process"            
            input_pars = ["alpha","optimizer","n_restrarts_optimizer", "normalize_y","normalize_X", "n_targets", "random_state","Threshold"]
            input_values=["1e-10","fmin_l_bfgs_b","2","True","True","None","1729","0.5"]
            Vals = get_input_parameter_value(input_pars, input_values); Threshold = Vals[-2];
            running = QtWidgets.QProgressDialog(f"{method} is running", "", 0, 0, window); 
            running.setWindowTitle("Feature selection analysis") ; running.setMinimumDuration(0)   
            running.show(); 
            pause_loop = QtCore.QEventLoop()  # Keep Qt processing events during the pause
            QtCore.QTimer.singleShot(100, pause_loop.quit)  # End the pause after 100 ms
            pause_loop.exec()  # Wait without blocking the dialog from drawing

            kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(length_scale=np.ones(X.shape[1]), length_scale_bounds=(1e-3, 1e3)) + WhiteKernel(1e-3, (1e-8, 1e1))
            mdl=GaussianProcessRegressor(kernel=kernel, alpha=Vals[0], optimizer=Vals[1], n_restarts_optimizer=Vals[2],
                                         normalize_y=Vals[3], n_targets=Vals[5], random_state=Vals[6]);

            if Vals[4] == True:
                X_scaled = StandardScaler().fit_transform(X); 
                mdl.fit(X_scaled, y);
            else: mdl.fit(X,y);

            length_scale =  mdl.kernel_.k1.k2.length_scale; length_scale=np.asarray(length_scale, dtype=float);
            w=1/length_scale ;  w = w/np.max(w)
            idx = np.argsort(w); idx = np.flipud(idx); x = np.arange(len(idx)); 
            selected_features = np.where(w>Threshold)[0]+1
            w_sorted = w[idx]; running.close()
            ground_truth_source = Vals[-1]; performance_matrix = evaluate_method_performance(window=window, method_name=method_name, w_sorted = w_sorted, w_idx_zerobase = idx, selected_features=selected_features, ground_truth_source=ground_truth_source)         


        case "SequentialFeatureSelector":
            method_name = "Sequential Feature Selection (Random Forest)"
            
            input_pars = ["n_estimators", "max_depth","min_sample_split","min_sample_leaf","min_weight_fraction_leaf","max_features","max_leaf_nodes",
                            "min_impurity_decrease","bootstrap","oob_score","n_jobs","random_state","verbose","warm_start","ccp_alpha", "max_samples",
                            "n_features_to_select","tol", "direction", "scoring",  "n_jbos"]
            input_values=["500","None","2","1","0","1","None","0","True","False","None","None","0","False","0","None",
                            "auto", "0.01", "forward","neg_root_mean_squared_error",  "None"]
            Vals = get_input_parameter_value(input_pars, input_values);
            running = QtWidgets.QProgressDialog(f"{method} is running", "", 0, 0, window); 
            running.setWindowTitle("Feature selection analysis") ; running.setMinimumDuration(0)   
            running.show(); 
            pause_loop = QtCore.QEventLoop()  # Keep Qt processing events during the pause
            QtCore.QTimer.singleShot(100, pause_loop.quit)  # End the pause after 100 ms
            pause_loop.exec()  # Wait without blocking the dialog from drawing

            estimator = RandomForestRegressor(n_estimators=Vals[0], max_depth=Vals[1], min_samples_split=Vals[2], min_samples_leaf=Vals[3],
                                                        min_weight_fraction_leaf=Vals[4], max_features=Vals[5], max_leaf_nodes=Vals[6], min_impurity_decrease=Vals[7],
                                                        bootstrap=Vals[8], oob_score=Vals[9], n_jobs=Vals[10], random_state=Vals[11], verbose=Vals[12],
                                                        warm_start=Vals[13], ccp_alpha=Vals[14], max_samples=Vals[15]); 

            
            mdl = SequentialFeatureSelector(estimator=estimator, n_features_to_select= Vals[16], tol=Vals[17], direction= Vals[18], scoring= Vals[19],
                                                 n_jobs=Vals[20])
           
            mdl.fit(X, y)
            w = mdl.get_support().astype(int)
            w = w/np.max(w)
            selected_features = np.flatnonzero(w) +1 
            idx = np.argsort(-w, kind = "stable")
            x = np.arange(w.size)
            w_sorted = w[idx]; running.close()
            ground_truth_source = Vals[-1]; performance_matrix = evaluate_method_performance(window=window, method_name=method_name, w_sorted = w_sorted, w_idx_zerobase = idx, selected_features=selected_features, ground_truth_source=ground_truth_source)


        case "ReliefF":
            method_name = "ReliefF" ;      
            input_pars = ["n_features_to_select","n_neighbors","verbose","Threshold"]
            input_values=["10","10","False", "0.5"]
            Vals = get_input_parameter_value(input_pars, input_values); Threshold = Vals[-2];
            running = QtWidgets.QProgressDialog(f"{method} is running", "", 0, 0, window); 
            running.setWindowTitle("Feature selection analysis") ; running.setMinimumDuration(0)   
            running.show(); 
            pause_loop = QtCore.QEventLoop()  # Keep Qt processing events during the pause
            QtCore.QTimer.singleShot(100, pause_loop.quit)  # End the pause after 100 ms
            pause_loop.exec()  # Wait without blocking the dialog from drawing

            mdl = ReliefF(n_features_to_select=Vals[0], n_neighbors=Vals[1], verbose=Vals[2])
            mdl.fit(np.asarray(X, dtype = float), np.asarray(y, dtype = float))
            w = mdl.feature_importances_;  w = w/np.max(w)
            idx = np.argsort(w); idx = np.flipud(idx); x = np.arange(len(idx)); 
            w_sorted = w[idx]
            selected_features = np.where(w>Threshold)[0] + 1; running.close()
            ground_truth_source = Vals[-1]; performance_matrix = evaluate_method_performance(window=window, method_name=method_name, w_sorted = w_sorted, w_idx_zerobase = idx, selected_features=selected_features, ground_truth_source=ground_truth_source)


   
    results = getattr(window,"FSA_Performance_Results", None);
    if results is None:
        results = [];
    results.append(performance_matrix)
    window.FSA_Performance_Results = results
    performance_table = pd.DataFrame(window.FSA_Performance_Results, columns=["Method", "Precision", "Recall", "F1"])
    print(performance_table)
    window.FeatureSelectionAnalysis.setCurrentText("Select")        
   



            

            




        
