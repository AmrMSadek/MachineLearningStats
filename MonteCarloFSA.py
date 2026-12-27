
from PyQt6 import QtWidgets, QtCore
from ModelPerformance import get_selected_models
from DataQualityAssessment import dis_ident
from ImportSaveFile import evaluate_regression_formula  # Import the exact mathematical response evaluator
from AppStyleConfiguations import get_table_data

import pandas as pd
import numpy as np
import re
import ast; 
import statsmodels.api as sm # To support predictions from fitted statsmodels models
from matplotlib import pyplot as plt

from scipy import stats

from PlotsLib import MyFig, my_fig


def plot_feature_selection_audit(Informative_features, selected_features, N, show_fig = True):  # Compare ground truth against MC-FSA selection
    all_features = np.arange(1, N + 1)  # Create one-based feature numbers
    truth_mask = np.isin(all_features, Informative_features)  # Identify ground-truth informative features
    selected_mask = np.isin(all_features, selected_features)  # Identify MC-FSA-selected features
    true_positive = truth_mask & selected_mask  # Identify correctly selected informative features
    false_positive = ~truth_mask & selected_mask  # Identify false discoveries
    false_negative = truth_mask & ~selected_mask  # Identify missed informative features
    true_negative = ~truth_mask & ~selected_mask  # Identify correctly excluded features

    TP = int(np.sum(true_positive)); FP = int(np.sum(false_positive)); FN = int(np.sum(false_negative)); TN = int(np.sum(true_negative))  # Calculate outcome counts
    precision = TP / (TP + FP) if TP + FP > 0 else np.nan  # Calculate selection precision
    recall = TP / (TP + FN) if TP + FN > 0 else np.nan  # Calculate informative-feature recall
    F1 = 2.0 * precision * recall / (precision + recall) if np.isfinite(precision) and np.isfinite(recall) and precision + recall > 0 else np.nan  # Calculate F1 score

    if show_fig == True:
        fig, axes = plt.subplots(2, 1, figsize=(10, 4.8), gridspec_kw={"height_ratios": [3.0, 1.0]})  # Create the audit figure
        ax = axes[0]  # Obtain the feature-comparison axes

        ax.scatter(all_features, np.ones(N), color="#d9dde1", marker="o", s=25, zorder=1)  # Show all candidate features in the ground-truth row
        ax.scatter(all_features, np.zeros(N), color="#d9dde1", marker="s", s=25, zorder=1)  # Show all candidate features in the selected-feature row

        ax.scatter(all_features[true_positive], np.ones(TP), color="#159f69", marker="o", s=55, label="True informative feature selected", zorder=3)  # Plot true positives in the truth row
        ax.scatter(all_features[true_positive], np.zeros(TP), color="#159f69", marker="s", s=55, zorder=3)  # Plot true positives in the selected row
        ax.scatter(all_features[false_positive], np.zeros(FP), color="#dc5548", marker="s", s=55, label="False discovery", zorder=3)  # Plot false positives
        ax.scatter(all_features[false_negative], np.ones(FN), color="#8c5cc4", marker="o", s=55, label="Missed informative feature", zorder=3)  # Plot false negatives

        for feature_number in all_features[true_positive]:
            ax.plot([feature_number, feature_number], [0.08, 0.92], color="#159f69", linewidth=1.2, alpha=0.65, zorder=2)  # Connect matching ground-truth and selected features

        ax.set_yticks([0, 1]); ax.set_yticklabels(["Developed MC-FSA", "Ground truth"])  # Label the two feature rows
        ax.set_xlim(0.5, N + 0.5); ax.set_ylim(-0.35, 1.35)  # Set the feature-map limits
        ax.set_xlabel("Original feature number")  # Label the horizontal axis
        ax.set_title(f"Feature Selection Audit — {N} Candidate Features")  # Set the figure title
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=7, frameon=False)  # Display the outcome legend

        summary_ax = axes[1]  # Obtain the classification-summary axes
        categories = ["True positive", "False positive", "False negative", "True negative"]  # Define outcome categories
        counts = np.array([TP, FP, FN, TN], dtype=float)  # Collect outcome counts
        colors = ["#159f69", "#dc5548", "#8c5cc4", "#aeb5bb"]  # Define original outcome colors
        left_position = 0.0  # Initialize the stacked-bar position

        for category, count, color in zip(categories, counts, colors):
            summary_ax.barh(["Selection outcome"], [count], left=left_position, color=color, height=0.45, label=category)  # Add the current outcome segment
            if count > 0: summary_ax.text(left_position + count / 2.0, 0, f"{category}\n{int(count)}", ha="center", va="center", fontsize=6, color="black")  # Display the category and count
            left_position += count  # Advance the stacked-bar position

        fig.tight_layout(pad=1.0)  # Adjust subplot spacing
        
        #MyFig(None, fig=ax.figure, ax=ax, show_external=True)  # Apply your formatting and enable high-resolution copying

        summary_ax.set_xlim(0, N); summary_ax.set_xlabel("Number of features")  # Configure the summary axis
        summary_ax.set_title(f"Precision = {precision:.3f}    Recall = {recall:.3f}    F1 = {F1:.3f}", fontsize=8)  # Display the selection-performance metrics
        summary_ax.tick_params(axis="y", labelsize=7)  # Format the summary label

    return precision, recall, F1

def latent_to_physical(Z, X, DI):
    n_samples, n_features = Z.shape  # Obtain the dimensions of the latent matrix
    X_MC = np.zeros((n_samples, n_features), dtype=float)  # Initialize the physical matrix

    for j in range(n_features):
        U = stats.norm.cdf(Z[:, j])  # Convert latent-normal values to uniform probabilities
        U = np.clip(U, 1e-9, 1.0 - 1e-9)  # Prevent probabilities of exactly zero or one
        best_fit = DI["BestPD"][j]  # Obtain the selected fitted distribution

        if best_fit is None:
            x_original = X.iloc[:, j].dropna().to_numpy(dtype=float)  # Obtain original feature values
            X_MC[:, j] = np.quantile(x_original, U)  # Use the empirical inverse CDF
        else:
            distribution = best_fit["Distribution"]  # Obtain the SciPy distribution object
            parameters = best_fit["Parameters"]  # Obtain the fitted distribution parameters
            X_MC[:, j] = distribution.ppf(U, *parameters)  # Transform probabilities to physical values

    return pd.DataFrame(X_MC, columns=X.columns)  # Return the generated matrix as a DataFrame

def predict_mc_model(learner_name, mdl, X_MC):
    statsmodels_learners = {"OLS", "WLS", "GLS", "GLM", "RLM", "QuantReg"}  # Define statsmodels learners

    if learner_name in statsmodels_learners:
        X_prediction = sm.add_constant(X_MC, has_constant="add")  # Add the intercept column
        prediction = mdl.predict(X_prediction)  # Generate statsmodels predictions
    else:
        prediction = mdl.predict(X_MC)  # Generate scikit-learn predictions

    return np.asarray(prediction, dtype=float).reshape(-1)  # Return predictions as a vector

def Monte_Carlo_FSA(MLApp, checked = False):
    try:
        [selected_models, selected_names] = get_selected_models(MLApp)  # Obtain selected trained models
        selected_names = MLApp.SelectedModelNames  # Obtain their names
        if len(selected_models) == 0: raise ValueError("Please select at least one model.")  # Require selected models
        # Getting data:
        D = getattr(MLApp, "D_cleaned", None); 
        if D is None: D = getattr(MLApp, "Data")


        X = D.iloc[:, :-1].apply(pd.to_numeric, errors="coerce")  # Extract numerical features
        y = pd.to_numeric(D.iloc[:, -1], errors="coerce").to_numpy(dtype=float)  # Extract the response
        feature_names = list(X.columns)  # Store feature names
        n, N = X.shape  # Obtain sample and feature counts

        # Setting input
        inputs = QtWidgets.QDialog(MLApp); inputs.setWindowTitle("Developed Monte Carlo Inputs:");
        layout = QtWidgets.QFormLayout(inputs); inputs.resize(100, 50)

        k_sigma_input = QtWidgets.QLineEdit(); k_sigma_input.setText("3.0"); k_sigma_input.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        layout.addRow("k_sigma:", k_sigma_input);

        nMC_input = QtWidgets.QSpinBox(); nMC_input.setRange(1000,int(1e6));nMC_input.setValue(max(1000, n)); 
        nMC_input.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        layout.addRow("nMC:", nMC_input)

        threshold_input = QtWidgets.QLineEdit(); 
        threshold_input.setText("1.05"); threshold_input.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter);
        layout.addRow("threshold:", threshold_input)

        ground_truth_source = QtWidgets.QComboBox(); ground_truth_source.addItems(["None","Problem informative features", "Reference informative features"]);ground_truth_source.setCurrentText("None")
        layout.addRow("ground truth:", ground_truth_source)

        criterion = QtWidgets.QComboBox(); criterion.addItems(['weight value only', 'weight value and uncertainty']); criterion.setCurrentText("weight value only")
        layout.addRow("criterion:", criterion)


        mc_seed_input = QtWidgets.QSpinBox(); 
        mc_seed_input.setRange(100, int(1e6)); mc_seed_input.setValue(1729);
        mc_seed_input.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter);
        layout.addRow("mc seed:", mc_seed_input)

        fig_size = QtWidgets.QLineEdit();
        fig_size.setText("(5,4)"); fig_size.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        layout.addRow("figure size:", fig_size)

        show_fig = QtWidgets.QCheckBox();
        show_fig.setChecked(False)
        layout.addRow("show performance figure:", show_fig)

        PlotPerturbedResponse = QtWidgets.QCheckBox(); PlotPerturbedResponse.setChecked(False)
        layout.addRow("Plot distribution of y and y†:", PlotPerturbedResponse) 

        PlotModelResult = QtWidgets.QCheckBox(); PlotModelResult.setChecked(False)
        layout.addRow("Plot weights evaluated by each model", PlotModelResult )

        apply_button = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        apply_button.accepted.connect(inputs.accept)
        apply_button.rejected.connect(inputs.reject)
        layout.addRow(apply_button)
        inputs.adjustSize();

        if inputs.exec() !=QtWidgets.QDialog.DialogCode.Accepted:
            return

        running = QtWidgets.QProgressDialog(f"Monte-Carlo is running", "", 0, 0, MLApp); 
        running.setWindowTitle("Gaussian-Copula Monte-Carlo") ; running.setMinimumDuration(0)   
        running.show(); 
        pause_loop = QtCore.QEventLoop()  # Keep Qt processing events during the pause
        QtCore.QTimer.singleShot(100, pause_loop.quit)  # End the pause after 100 ms
        pause_loop.exec()  # Wait without blocking the dialog from drawing
        
        k_sigma = float(k_sigma_input.text());
        nMC =nMC_input.value()
        Threshold = float(threshold_input.text())
        mc_seed = mc_seed_input.value();
        width, height = ast.literal_eval(fig_size.text()); 
        threshold_criterion = criterion.currentText();
        ground_truth_source = ground_truth_source.currentText();
        
       
        DI, ResultTable, criterion = dis_ident(MLApp, X)  # Identify the marginal distribution of each feature

        Rs = X.corr(method="spearman").to_numpy(dtype=float)  # Calculate the Spearman rank-correlation matrix
        Rs[~np.isfinite(Rs)] = 0.0  # Replace undefined correlations with zero
        Rs = (Rs + Rs.T) / 2.0  # Enforce matrix symmetry
        np.fill_diagonal(Rs, 1.0)  # Set the diagonal to one

        Rlatent = 2.0 * np.sin((np.pi / 6.0) * Rs)  # Convert Spearman correlations to latent Gaussian correlations
        Rlatent = (Rlatent + Rlatent.T) / 2.0  # Restore numerical symmetry
        np.fill_diagonal(Rlatent, 1.0)  # Set the diagonal to one

        eigenvalues, eigenvectors = np.linalg.eigh(Rlatent)  # Decompose the latent correlation matrix
        eigenvalues = np.maximum(eigenvalues, 1e-10)  # Replace negative or nearly zero eigenvalues
        Rlatent = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T  # Reconstruct a positive-definite matrix
        latent_sd = np.sqrt(np.maximum(np.diag(Rlatent), 1e-12))  # Obtain diagonal scaling factors
        Rlatent = Rlatent / np.outer(latent_sd, latent_sd)  # Normalize the matrix to correlation form
        Rlatent = np.clip(Rlatent, -1.0, 1.0)  # Restrict correlations to their valid range
        np.fill_diagonal(Rlatent, 1.0)  # Restore the exact unit diagonal

        rng = np.random.default_rng(mc_seed)  # Create a reproducible random-number generator
        Z_base = rng.multivariate_normal(np.zeros(N), Rlatent, size=nMC)  # Generate the common latent baseline matrix
        X_base_MC = latent_to_physical(Z_base, X, DI)  # Map the baseline matrix to the physical feature distributions

        ## Baseline predictions and standard deviations for each selected model

        number_models = len(selected_models)  # Obtain the number of selected models
        YSD0 = np.full(number_models, np.nan)  # Store baseline prediction standard deviations
        BaselinePredictionMean = np.full(number_models, np.nan)  # Store baseline prediction means
        valid_models = np.ones(number_models, dtype=bool)  # Track valid models
        y_base_mat = []
        for i, (learner_name, mdl) in enumerate(zip(selected_names, selected_models)):
            Y_base_pred = predict_mc_model(learner_name, mdl, X_base_MC)  # Predict the baseline response
            YSD0[i] = np.std(Y_base_pred, ddof=1); BaselinePredictionMean[i] = np.mean(Y_base_pred)  # Calculate baseline prediction mean value and standard deviation
            y_base_mat.append(Y_base_pred)


        ## Perturb each feature and calculate the variance-amplification index for each model
        YSD1 = np.full((number_models, N), np.nan)  # Store perturbed prediction standard deviations
        ImportanceByModel = np.full((number_models, N), np.nan)  # Store feature weights for every model
        model_figures = []  # Store one figure for each model
        model_axes = []  # Store each model's subplot grid

        if PlotPerturbedResponse.isChecked():
            ncols = int(np.ceil(np.sqrt(N)))  # Automatically choose the number of columns
            nrows = int(np.ceil(N / ncols))  # Automatically choose the number of rows
            for learner_name in selected_names:  # Create a separate figure for each model
                fig0, axes = plt.subplots(nrows, ncols, squeeze=False, figsize=(3.5 * ncols, 2.8 * nrows))  # Create the subplot grid
                fig0.suptitle(f"{learner_name}: Baseline and Perturbed Responses")  # Identify the model
                model_figures.append(fig0)  # Store this model's figure
                model_axes.append(axes)  # Store this model's axes

        for j in range(N):
            Z_pert = Z_base.copy()  # Start with the same common latent baseline matrix
            Z_pert[:, j] = Z_pert[:, j] * k_sigma  # Perturb only feature j in latent Gaussian space
            X_pert = latent_to_physical(Z_pert, X, DI)  # Return the perturbed matrix to the physical feature domains

            for i, (learner_name, mdl) in enumerate(zip(selected_names, selected_models)):
                Y_pert = predict_mc_model(learner_name, mdl, X_pert)  # Predict the perturbed response
                Y_pert_valid = Y_pert[np.isfinite(Y_pert)]  # Retain finite predictions
                YSD1[i, j] = np.std(Y_pert_valid, ddof=1)  # Calculate perturbed response standard deviation
                ImportanceByModel[i, j] = YSD1[i, j] / YSD0[i]  # Calculate the variance-amplification index
                if PlotPerturbedResponse.isChecked():
                    ax = model_axes[i].flat[j]  # Select feature j's subplot in model i's figure
                    Y_base_valid = y_base_mat[i][np.isfinite(y_base_mat[i])]  # Retain finite baseline predictions
                    bins = np.histogram_bin_edges(np.concatenate([Y_base_valid, Y_pert_valid]), bins=30)  # Use identical bin edges for both histograms
                    ax.hist(Y_base_valid, bins=bins, alpha=0.5, color="blue", edgecolor="black", label="$y-baseline$")  # Plot the baseline distribution
                    ax.hist(Y_pert_valid, bins=bins, alpha=0.5, color="red", edgecolor="black", label="$y^{\dagger}-perturbed$")  # Plot the perturbed distribution
                    ax.set_title(f"Perturbed feature: {X.columns[j]}")  # Identify the perturbed feature; X is your DataFrame
                    ax.set_xlabel("Response")  # Label the horizontal axis
                    ax.set_ylabel("Frequency")  # Label the vertical axis
                    ax.legend(fontsize=8)  # Identify the two distributions
                    MyFig(None, model_figures[i], ax, show_external=True, use_default=True, displaylegend=True, figwidth=9, figheight=6)
                
                    


        # Figure 01: Plotting models' results
        if PlotModelResult.isChecked():
            fig, ax = plt.subplots()
        for i,(gy, learner_name) in enumerate(zip(ImportanceByModel, selected_names)):
            gx = np.arange(len(gy)) +1
            gy = np.array(gy, dtype = float)
            if PlotModelResult.isChecked():
                ax.plot(gx,gy, marker = "o", markersize = 3.5, linestyle = "--", label = learner_name)


        # Ig_sorted calculations:
        Ig = np.mean(ImportanceByModel, axis=0); ug = np.std(ImportanceByModel, axis=0)
        idx = np.argsort(Ig); idx = np.flipud(idx);
        Ig_sorted = Ig[idx]; ug_sorted = ug[idx]
        # Ig_selected calculations:
        if threshold_criterion == "weight value only":
            idx_selected = np.where(Ig_sorted > Threshold)[0];
        elif criterion == "weight value and uncertainty" :
            threshold_criterion = np.where(Ig_sorted-ug_sorted > Threshold)[0];
        Ig_selected = np.full(len(Ig), np.nan); Ig_selected[idx_selected] = Ig_sorted[idx_selected]

        # Getting the ground-truth selected features:
        tbl = MLApp.MainWindow.SummaryTbl
        tbl = get_table_data(tbl); r,c = tbl.shape; 
        row_names = np.array(tbl.iloc[:, 0])
        if ground_truth_source != "None" and ("MC informative features" in row_names or "Problem informative features" in row_names or "Reference informative features" in row_names):
            idx_ground_truth = []
            for i in np.arange(r): 
                var_i = tbl.iloc[i,0]
                if var_i == ground_truth_source:
                    idx_ground_truth.append(i)

            ground_truth = np.nan;
            if idx_ground_truth:
                value = tbl.iloc[idx_ground_truth[0], 1]
                if isinstance(value, str):
                    value=value.strip()
                if value.lower() in ("","nan","none","n/a"):
                    value = None
                else:
                    value = ast.literal_eval(value)
                    ground_truth = np.asarray(value, dtype=int).reshape(-1)


            # Find the position of the mc informative features in the plots
            idx_gx_mc = np.isin(gx,ground_truth); idx_gx_mc=np.flatnonzero(idx_gx_mc)+1
            # Evaluations of precision, recall and F1:
            ranked_features = gx[idx]; gcmc_detected_features = ranked_features[idx_selected]
            precision, recall, f1 = plot_feature_selection_audit(ground_truth,gcmc_detected_features, N, show_fig=False)
            precision = np.round(precision,1); recall = np.round(recall, 1 ); f1=np.round(f1,1);
            print(f"ground_truth = {ground_truth}, mc_selected_features = {gcmc_detected_features}, precision = {precision}, recall = {recall}, f1 = {f1}")
        
        # Figure 1 - continue:
        if PlotModelResult.isChecked():
            ymin,ymax = ax.get_ylim(); ax.vlines(idx_gx_mc, ymin=ymin, ymax=ymax, colors = "#00a841", linestyles = "--", alpha = 0.5, label = "Ground truth"); ax.set_ylim(ymin,ymax)
            ax.set_xlabel("Feature Index"); ax.set_ylabel("Feature Weight"); ax.set_title("GCMC FSA")
            ax.set_xticks(gx)
            ax.grid(True, axis="x"); ax.legend(); fig.tight_layout(); fig.canvas.draw_idle()
            MyFig(None, fig=fig, ax=ax, show_external=True)

        
        # Figure 2:
        fig,ax = plt.subplots()
        ax.errorbar(gx, Ig_sorted, ug_sorted, marker = "o", markersize = 3.5, markerfacecolor = "black", color = "black", capsize = 0, linestyle = "None", label = "Mean Weight ± StdErr")
        ax.plot(gx, Ig_selected, marker = "o", markersize = 6, markerfacecolor = "None", color = "#a80909", linestyle = "None", linewidth = 2 , label = "GCMC informative features") 
        xmin,xmax = ax.get_xlim(); ax.hlines(Threshold, xmin=xmin, xmax = xmax, colors = "red", linestyle = "--"); ax.set_xlim(xmin, xmax)
        ax.set_title(f"GCMC FSA, {len(selected_names)} ML Models")
        xlabels = gx[idx]
        for i in idx_selected: 
            ax.text(gx[i], Ig_sorted[i]+ ug_sorted[i], s=str(xlabels[i]), fontsize=8, color = "#1808f5", ha="center", va="bottom", bbox=dict(facecolor="white", edgecolor="none", pad=1), zorder=5)
            
        if ground_truth_source != "None" and ("MC informative features" in row_names or "Problem informative features" in row_names or "Reference informative features" in row_names):
            idx_xlabels_mc = np.isin(xlabels, ground_truth); idx_xlabels_mc=np.flatnonzero(idx_xlabels_mc) +1;
            ymin,ymax = ax.get_ylim(); ax.vlines(idx_xlabels_mc, ymin=ymin, ymax=ymax,colors = "#4ef88f", linestyles = "--", alpha = 0.5, label = "Ground truth"); ax.set_ylim(ymin,ymax)
            ax.set_xlabel("Feature index"); ax.set_ylabel("Feature weight") ; ax.set_title(f"GCMC FSA, {len(selected_names)} ML Models:  Precision = {precision}, Recall = {recall}, F1 = {f1}")

        ax.set_xlabel("Feature index"); ax.set_ylabel("Feature weight") ; 
        ax.set_xticks(gx, labels = xlabels)
        ax.grid(True, axis = "x")
        ax.legend()
        fig.tight_layout()
        running.close()
        MyFig(None, fig, ax, show_external=True) # More figure settings
        
        return


        ## Aggregate feature weights across valid models and rank features
        Ivalid = ImportanceByModel[valid_models, :]  # Retain results from valid models only
        valid_model_names = [name for name, valid in zip(selected_names, valid_models) if valid]  # Retain valid model names
        number_valid_models = Ivalid.shape[0]  # Count valid models

        Ig = np.full(N, np.nan)  # Store aggregated feature weights
        u = np.zeros(N, dtype=float)  # Store standard errors between models

        for j in range(N):
            available_weights = Ivalid[:, j]  # Obtain model weights for feature j
            available_weights = available_weights[np.isfinite(available_weights)]  # Remove invalid weights

            if len(available_weights) == 0: continue  # Leave the feature result as NaN
            Ig[j] = np.mean(available_weights)  # Calculate the mean feature weight

            if len(available_weights) > 1:
                u[j] = np.std(available_weights, ddof=1) / np.sqrt(len(available_weights))  # Calculate model standard error
            else:
                u[j] = 0.0  # Use zero when only one valid model is available

        sorting_values = np.where(np.isfinite(Ig), Ig, -np.inf)  # Place invalid results at the end
        ranking_index = np.argsort(sorting_values)[::-1]  # Sort feature indices by descending importance

        Ig_sorted = Ig[ranking_index]  # Sort aggregated importance values
        u_sorted = u[ranking_index]  # Sort standard errors
        sorted_feature_names = np.asarray(feature_names)[ranking_index]  # Sort feature names

        FeatureRankingTable = pd.DataFrame({
                    "Rank": np.arange(1, N + 1),  # Create ranking positions
                 "OriginalFeatureNumber": ranking_index + 1,  # Store one-based original feature indices
                "Feature": sorted_feature_names,  # Store sorted feature names
                 "Importance": Ig_sorted,  # Store sorted feature weights
                 "ModelStandardError": u_sorted,  # Store sorted standard errors
                 "LowerBound": Ig_sorted - u_sorted  # Calculate the lower uncertainty bound
                 })

        MLApp.MonteCarloAggregatedImportance = Ig  # Store weights in original feature order
        MLApp.MonteCarloModelStandardError = u  # Store uncertainties in original feature order
        MLApp.MonteCarloRankingIndex = ranking_index  # Store the ranking indices
        MLApp.MonteCarloRankingTable = FeatureRankingTable  # Store the complete ranking table
        MLApp.MonteCarloValidModelNames = valid_model_names  # Store valid model names

        # Select features using Ig > Threshold
        if criterion == "weight value only":
            significant_mask = np.isfinite(Ig) & (Ig > Threshold)
        elif criterion == "weight value and uncertainty":
            significant_mask = np.isfinite(Ig) & np.isfinite(u) & ((Ig - u) > Threshold)
        else:
            raise ValueError(f"Unknown selection criterion: {criterion}")
        MLApp.MonteCarloCriterion = criterion

        significant_indices_zero_based = np.flatnonzero(significant_mask)
        significant_indices_zero_based_ranked = ranking_index[significant_mask[ranking_index]]
        significant_feature_numbers_ranked = significant_indices_zero_based_ranked + 1
        significant_feature_numbers_display = np.sort(significant_feature_numbers_ranked)
        significant_text = ", ".join(map(str, significant_feature_numbers_display)) if significant_feature_numbers_display.size else "No feature exceeded the threshold"
        FeatureRankingTable["Significant"] = significant_mask[ranking_index]
        MLApp.MonteCarloRankingTable = FeatureRankingTable
        MLApp.MonteCarloSignificantIndicesZeroBased = significant_indices_zero_based_ranked.copy()
        MLApp.MonteCarloSignificantFeatureNumbers = significant_feature_numbers_ranked.copy()
        MLApp.MonteCarloThreshold = Threshold


        print("\nMonte Carlo feature ranking:")
        print(FeatureRankingTable.to_string(index=False, max_rows=None, max_cols=None))
        print("MC-FSA selected features:", significant_feature_numbers_display.tolist())
        results_dialog = QtWidgets.QDialog(MLApp)
        results_dialog.setWindowTitle("MC-FSA complete feature-ranking results")
        results_dialog.resize(1000, 600)
        results_layout = QtWidgets.QVBoxLayout(results_dialog)
        results_table = QtWidgets.QTableWidget(results_dialog)
        results_table.setRowCount(len(FeatureRankingTable))
        results_table.setColumnCount(len(FeatureRankingTable.columns))
        results_table.setHorizontalHeaderLabels(FeatureRankingTable.columns.astype(str).tolist())
        results_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        for row_number, row_values in enumerate(FeatureRankingTable.itertuples(index=False, name=None)):
            for column_number, value in enumerate(row_values):
                results_table.setItem(row_number, column_number, QtWidgets.QTableWidgetItem(str(value)))
        results_table.resizeColumnsToContents()
        results_layout.addWidget(results_table)
        MLApp.MonteCarloResultsDialog = results_dialog
        results_dialog.show()

        ### Create a figure to visualize the feature ranking and uncertainties
        fig, ax = plt.subplots(figsize=(width, height))  # Create the ranking figure
        rank_positions = np.arange(1, N + 1)  # Create feature-ranking positions

        ax.errorbar(rank_positions, Ig_sorted, yerr=u_sorted, marker="o", markersize=4, markerfacecolor="black", markeredgecolor="black", color="black", capsize=0, linestyle="None")  # Plot weights and uncertainties
        ax.axhline(Threshold, color="red", linewidth=1.2, linestyle="--", label=f"Threshold = {Threshold:g}")  # Plot the threshold
        ax.set_xticks(rank_positions)  # Set feature-rank positions
        ax.set_xticklabels(ranking_index+1, rotation=45, ha="right")  # Display sorted feature names
        ax.set_xlim(0.5, N + 0.5)  # Set horizontal limits
        ax.set_xlabel("Feature index")  # Set the x-axis label
        ax.set_ylabel("Variance-amplification index")  # Set the y-axis label

        # Denosting the significant feautre numbers
        significant = FeatureRankingTable["Significant"].to_numpy(dtype=bool)
        x=np.array(rank_positions[significant],dtype = int)
        y=np.array(Ig_sorted[significant], dtype = float)
        feature_numbers = (ranking_index+1)[significant]
        for i in range(len(x)): ax.text(x[i], y[i]+ y[i]*1.5/100, s=str(feature_numbers[i]), fontsize=8, ha="center", va="bottom", bbox=dict(facecolor="white", edgecolor="none", pad=1), zorder=5)
                                


        
        window = MLApp.MainWindow  # Obtain the main application window

        # Obtain the current ground-truth features from the displayed Summary table
        window = MLApp.MainWindow
        summary_table = get_table_data(window.SummaryTbl)

        informative_row = summary_table[
            summary_table.iloc[:, 0].astype(str).str.strip()
            == "Informative features"
        ]

        if informative_row.empty: raise ValueError("The Summary table does not contain an 'Informative features' row.")
        informative_text = informative_row.iloc[0, 1]
        informative_feature_numbers = np.array([int(value) for value in re.findall(r"\d+", str(informative_text))],dtype=int)
        
        # Remove duplicates while retaining the displayed feature order
        informative_feature_numbers = np.array(list(dict.fromkeys(informative_feature_numbers)),dtype=int)
        if informative_feature_numbers.size == 0:raise ValueError("No ground-truth informative features were found.")
        if np.any(informative_feature_numbers < 1) or np.any(informative_feature_numbers > N):
            raise ValueError(f"Ground-truth feature numbers must be between 1 and {N}.")
        # Synchronize the main-window attributes with the Summary table
        window.InformativeFeatureNumbers = informative_feature_numbers.copy()
        window.InformativeFeatureIndices = informative_feature_numbers - 1
        print("Ground-truth informative features:",informative_feature_numbers.tolist())
        

        selected_features = MLApp.MonteCarloSignificantFeatureNumbers.copy() 
        precision, recall, f1 = plot_feature_selection_audit(informative_feature_numbers, selected_features=selected_features, N=N, show_fig=False)
        precision = np.round(precision, 1); recall = np.round(recall, 1); f1 = np.round(f1, 1);
        
        ymin,ymax = ax.get_ylim()
        ranking_index_1 = ranking_index + 1;
        idx = np.isin(ranking_index_1,informative_feature_numbers)


        print("Reference features:", informative_feature_numbers.tolist())
        print("Features receiving vertical lines:", ranking_index_1[idx].tolist())
        for position, feature_number in zip(rank_positions[idx], ranking_index_1[idx]):
            print(f"Vertical line at rank {position}: feature {feature_number}")

        ax.vlines(x=rank_positions[idx], ymin=ymin, ymax=ymax, colors="green", linestyles="--", label = "Ground-Truth", linewidth=0.8, alpha=0.5, zorder=0,)
        ax.set_title(f"GCMC FSA: {number_valid_models} Models, Precision = {precision} , Recall = {recall}, F1 = {f1}")  # Set the title
        ax.set_ylim(ymin, ymax)
        running.close()
        MyFig(None, fig=ax.figure, ax=ax, show_external=True)




        if show_fig.isChecked():

            # ranking_index is zero-based, so convert it once to feature numbers
            ranked_feature_numbers = ranking_index + 1

            # Find the rank position occupied by each informative feature
            informative_rank_positions = (np.flatnonzero(np.isin(ranked_feature_numbers,informative_feature_numbers)) + 1)

            # Plot each ground-truth feature once
            for line_number, rank_position in enumerate(
                informative_rank_positions
            ):
                line_label = (
                    "Ground-truth informative feature"
                    if line_number == 0
                    else None
                )
                ax.axvline(
                    x=rank_position,
                    color="#2a82da",
                    linewidth=1.0,
                    linestyle=":",
                    alpha=0.75,
                    label=line_label,
                    zorder=0
                )

            ax.legend(fontsize=7)
            MyFig(None, fig=ax.figure, ax=ax, show_external=True)

            # Both arrays passed to the audit are one-based feature numbers
            selected_feature_numbers = np.asarray(MLApp.MonteCarloSignificantFeatureNumbers,dtype=int).reshape(-1)
            print("MC-FSA selected features:",selected_feature_numbers.tolist())
            plot_feature_selection_audit(informative_feature_numbers,selected_feature_numbers,N)
            
    except Exception as error:
        err_msg = f"{type(error).__name__}:{error}";
        QtWidgets.QMessageBox.critical(MLApp, "Monte_Carlo_FSA", err_msg)

def standard_monte_carlo(window, checked=False):
    tbl = get_table_data(window.SummaryTbl)
    row_names = tbl.iloc[:, 0]; row_names = np.array(row_names)

    if  "MC informative features" not in row_names and "Reference informative features" not in row_names and "Problem informative features" not in row_names:
        QtWidgets.QMessageBox.information(window, "Missing information", "Mathematicl formula describing the dataset is not exist"); return

    try:
        required_fields = ["GeneratedXClean", "GeneratedFormula", "GeneratedDistributions", "GeneratedLatentCorrelation"]  # Define the required ground-truth information
        missing_fields = [name for name in required_fields if getattr(window, name, None) is None]  # Identify missing information
        if missing_fields: raise ValueError("Missing ground-truth information: " + ", ".join(missing_fields))  # Stop if ground truth is incomplete

        default_nMC = max(5000, 10 * window.GeneratedXClean.shape[0])  # Determine the default number of Monte Carlo samples
        inputs = QtWidgets.QDialog(window); inputs.setWindowTitle("Ground-Truth Monte Carlo")  # Create the settings dialog
        layout = QtWidgets.QFormLayout(inputs)  # Create the dialog layout

        perturbation_input = QtWidgets.QLineEdit(); perturbation_input.setText("3.0"); perturbation_input.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)  # Create the perturbation input
        layout.addRow("Perturbation factor, k_sigma:", perturbation_input)  # Add the perturbation input

        samples_input = QtWidgets.QLineEdit(); samples_input.setText(str(default_nMC)); samples_input.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)  # Create the sample-number input
        layout.addRow("Samples per iteration:", samples_input)  # Add the sample-number input

        iterations_input = QtWidgets.QLineEdit(); iterations_input.setText("100"); iterations_input.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)  # Create the iteration-number input
        layout.addRow("Number of iterations:", iterations_input)  # Add the iteration-number input

        threshold_input = QtWidgets.QLineEdit(); threshold_input.setText("1.05"); threshold_input.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)  # Create the significance-threshold input
        layout.addRow("Significance threshold:", threshold_input)  # Add the threshold input

        seed_input = QtWidgets.QLineEdit(); seed_input.setText("9137"); seed_input.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)  # Create the seed input
        layout.addRow("Random seed:", seed_input)  # Add the seed input

        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel)  # Create the dialog buttons
        buttons.accepted.connect(inputs.accept); buttons.rejected.connect(inputs.reject)  # Connect the dialog buttons
        layout.addRow(buttons)  # Add the buttons

        if inputs.exec() != QtWidgets.QDialog.DialogCode.Accepted: return  # Stop if the dialog is cancelled

        running = QtWidgets.QProgressDialog(f"Monte-Carlo is running", "", 0, 0, window); 
        running.setWindowTitle("Standard Monte-Carlo") ; running.setMinimumDuration(0)   
        running.show(); 
        pause_loop = QtCore.QEventLoop()  # Keep Qt processing events during the pause
        QtCore.QTimer.singleShot(100, pause_loop.quit)  # End the pause after 100 ms
        pause_loop.exec()  # Wait without blocking the dialog from drawing

        perturbation_factor = float(perturbation_input.text())  # Read the perturbation factor
        nMC = int(samples_input.text())  # Read the number of samples
        number_iterations = int(iterations_input.text())  # Read the number of iterations
        threshold = float(threshold_input.text())  # Read the significance threshold
        standard_mc_seed = int(seed_input.text())  # Read the random seed

        if perturbation_factor <= 0: raise ValueError("The perturbation factor must be positive.")  # Validate the perturbation
        if nMC < 3: raise ValueError("The number of samples must be at least three.")  # Validate the sample count
        if number_iterations < 1: raise ValueError("The number of iterations must be at least one.")  # Validate the iteration count
        if not np.isfinite(threshold): raise ValueError("The significance threshold must be finite.")  # Validate the threshold

        window.StandardMCSettings = {"perturbation_factor": perturbation_factor, "samples_per_iteration": nMC, "number_iterations": number_iterations, "threshold": threshold, "seed": standard_mc_seed}  # Store the settings
        results = calculate_ground_truth_mc(window, window.StandardMCSettings)  # Calculate the reference feature weights
        print("Informative features detected by Standard Monte Carlo:", window.StandardMCSignificantFeatureNumbers.tolist())
        rank_position = np.arange(1, len(results) + 1)  # Create the ranking positions
        mean_importance = results["Mean importance"].to_numpy(dtype=float)  # Obtain the sorted feature weights
        standard_error = results["Standard error"].to_numpy(dtype=float)  # Obtain the sorted uncertainties
        feature_names = results["Feature"].astype(str).to_list()  # Obtain the sorted feature names
        significant = results["Significant"].to_numpy(dtype=bool)  # Obtain the significance decisions
        rank_order = results["Feature index"].to_numpy(dtype=int)

        fig, ax = plt.subplots(figsize=(9, 4.5))  # Create the feature-weight figure
        ax.errorbar(rank_position, mean_importance, yerr=standard_error, marker="o", markersize=4, markerfacecolor="black", markeredgecolor="black", color="#2a82da", capsize=0, linestyle="none", linewidth=1)  # Plot weights and uncertainties
        ax.axhline(threshold, color="red", linestyle="--", linewidth=1.5, label=f"Threshold = {threshold:.3g}")  # Plot the threshold
        ax.scatter(rank_position[significant], mean_importance[significant], s=25, facecolor="#2a82da", edgecolor="black", linewidth=0.5, zorder=3, label="Significant")  # Highlight significant features
        ax.set_xticks(rank_position, labels = rank_order)  # Set one tick for each ranked feature
        #ax.set_xticklabels(feature_names, rotation=45, ha="right")  # Display the sorted feature names
        ax.set_xlim(0.5, len(results) + 0.5)  # Set the horizontal limits
        ax.set_xlabel("Feature rank")  # Set the horizontal-axis label
        ax.set_ylabel("Std.Dev.-amplification weight")  # Set the vertical-axis label
        ax.set_title(f"Ref-GCMC: {window.StandardMCSettings['number_iterations']} Iterations, $𝓀$ = {perturbation_factor}")  # Set the title
        ax.legend(fontsize=7)  # Display the legend
        feature_numbers = results["Feature index"].to_numpy(dtype=int)

        for x_position, weight, feature_number in zip(rank_position[significant], mean_importance[significant], feature_numbers[significant]):
            ax.annotate(f"{np.round(weight,1)}", xy=(x_position, weight), xytext=(0, 6), textcoords="offset points", ha="center", va="bottom", fontsize=8)


        fig.tight_layout()
        MyFig(None, fig=ax.figure, ax=ax, show_external=True)
        
        running.close()


    except Exception as error:
        import traceback
        traceback.print_exc()
        QtWidgets.QMessageBox.critical(window, "Ground-Truth Monte Carlo Error", f"{type(error).__name__}: {error}")


def calculate_ground_truth_mc(window, settings):
    perturbation_factor = settings["perturbation_factor"]  # Obtain the perturbation factor
    nMC = settings["samples_per_iteration"]  # Obtain the samples per iteration
    number_iterations = settings["number_iterations"]  # Obtain the iteration count
    threshold = settings["threshold"]  # Obtain the significance threshold
    standard_mc_seed = settings["seed"]  # Obtain the base random seed
    formula = window.GeneratedFormula  # Obtain the exact mathematical formula
    distributions = window.GeneratedDistributions  # Obtain the exact marginal distributions
    feature_names = list(formula["feature_names"])  # Obtain the original feature order
    number_features = len(feature_names)  # Determine the total number of features
    latent_correlation = np.asarray(window.GeneratedLatentCorrelation, dtype=float)  # Obtain the exact latent correlation matrix


    if len(distributions) != number_features: raise ValueError("The number of stored distributions does not match the number of features.")  # Validate the distributions
    if latent_correlation.shape != (number_features, number_features): raise ValueError("The latent correlation matrix has invalid dimensions.")  # Validate the correlation matrix

    latent_correlation = (latent_correlation + latent_correlation.T) / 2.0  # Enforce symmetry
    correlation_scale = np.sqrt(np.maximum(np.diag(latent_correlation), 1e-12))  # Obtain the diagonal scale
    latent_correlation = latent_correlation / np.outer(correlation_scale, correlation_scale)  # Normalize to correlation form
    latent_correlation = np.clip(latent_correlation, -1.0, 1.0)  # Restrict the correlation values
    np.fill_diagonal(latent_correlation, 1.0)  # Restore the unit diagonal

    eigenvalues, eigenvectors = np.linalg.eigh(latent_correlation)  # Decompose the correlation matrix
    eigenvalues = np.maximum(eigenvalues, 0.0)  # Remove small negative numerical eigenvalues
    latent_factor = eigenvectors @ np.diag(np.sqrt(eigenvalues))  # Construct a stable correlation square root

    importance_by_iteration = np.full((number_iterations, number_features), np.nan)  # Preallocate the feature weights

    for iteration in range(number_iterations):
        QtWidgets.QApplication.processEvents()  # Keep the interface responsive
        rng = np.random.default_rng(standard_mc_seed + iteration)  # Create an iteration-specific random generator
        independent_normal = rng.standard_normal((nMC, number_features))  # Generate independent latent samples
        Z_base = independent_normal @ latent_factor.T  # Generate correlated latent-normal samples
        X_base_values = np.zeros((nMC, number_features), dtype=float)  # Preallocate the physical baseline matrix

        for j in range(number_features):
            U_base = stats.norm.cdf(Z_base[:, j])  # Convert the baseline latent values to probabilities
            U_base = np.clip(U_base, 1e-10, 1.0 - 1e-10)  # Protect against infinite inverse-CDF values
            X_base_values[:, j] = distributions[j].ppf(U_base)  # Transform to the physical marginal distribution

        X_base = pd.DataFrame(X_base_values, columns=feature_names)  # Create the physical baseline DataFrame
        Y_base = np.asarray(evaluate_regression_formula(X_base, formula), dtype=float).reshape(-1)  # Evaluate the exact baseline response
        baseline_sd = float(np.std(Y_base[np.isfinite(Y_base)], ddof=1))  # Calculate the baseline response standard deviation
        if not np.isfinite(baseline_sd) or baseline_sd <= 1e-12: continue  # Skip invalid baseline iterations

        for target_feature in range(number_features):
            X_perturbed_values = X_base_values.copy()  # Create a paired copy of the baseline matrix
            Z_target_perturbed = perturbation_factor * Z_base[:, target_feature]  # Perturb only the selected latent feature
            U_target_perturbed = stats.norm.cdf(Z_target_perturbed)  # Convert the perturbed values to probabilities
            U_target_perturbed = np.clip(U_target_perturbed, 1e-10, 1.0 - 1e-10)  # Protect against infinite inverse-CDF values
            X_perturbed_values[:, target_feature] = distributions[target_feature].ppf(U_target_perturbed)  # Replace only the target physical feature
            X_perturbed = pd.DataFrame(X_perturbed_values, columns=feature_names)  # Create the perturbed DataFrame
            Y_perturbed = np.asarray(evaluate_regression_formula(X_perturbed, formula), dtype=float).reshape(-1)  # Evaluate the exact perturbed response
            perturbed_values = Y_perturbed[np.isfinite(Y_perturbed)]  # Retain finite response values
            if perturbed_values.size < 2: continue  # Skip invalid perturbed responses
            perturbed_sd = float(np.std(perturbed_values, ddof=1))  # Calculate the perturbed response standard deviation
            if np.isfinite(perturbed_sd): importance_by_iteration[iteration, target_feature] = perturbed_sd / baseline_sd  # Calculate the feature weight

    available_results = np.sum(np.isfinite(importance_by_iteration), axis=0)  # Count the valid results for every feature
    mean_importance = np.nanmean(importance_by_iteration, axis=0)  # Calculate the mean feature weights
    standard_error = np.zeros(number_features, dtype=float)  # Initialize the Monte Carlo standard errors

    for j in range(number_features):
        valid_weights = importance_by_iteration[np.isfinite(importance_by_iteration[:, j]), j]  # Obtain the valid weights
        if valid_weights.size > 1: standard_error[j] = np.std(valid_weights, ddof=1) / np.sqrt(valid_weights.size)  # Calculate the standard error

    lower_importance = mean_importance - standard_error  # Calculate the conservative lower importance bound
    significant = np.isfinite(mean_importance) & (lower_importance > threshold)  # Apply the same criterion used by the developed approach
    informative_indices = np.asarray(window.InformativeFeatureIndices, dtype=int)  # Obtain the known informative-feature indices
    known_informative = np.isin(np.arange(number_features), informative_indices)  # Identify the true informative features
    rank_order = np.argsort(np.where(np.isfinite(mean_importance), mean_importance, -np.inf))[::-1]  # Rank features by descending importance

    ranking_table = pd.DataFrame({"Rank": np.arange(1, number_features + 1), "Feature index": rank_order + 1, "Feature": np.asarray(feature_names)[rank_order], "Known informative": known_informative[rank_order], "Mean importance": mean_importance[rank_order], "Standard error": standard_error[rank_order], "Lower importance": lower_importance[rank_order], "Significant": significant[rank_order], "Available iterations": available_results[rank_order]})  # Create the ranking table

    window.StandardMCImportanceByIteration = importance_by_iteration  # Store the iteration-level results
    window.StandardMCMeanImportance = mean_importance  # Store the mean weights
    window.StandardMCStandardError = standard_error  # Store the standard errors
    window.StandardMCLowerImportance = lower_importance  # Store the conservative importance bounds
    window.StandardMCSignificant = significant  # Store the significance decisions
    window.StandardMCRankOrder = rank_order  # Store the ranking order
    window.StandardMCRankingTable = ranking_table  # Store the complete results table
    window.StandardMCSignificantFeatureNumbers = np.flatnonzero(significant) + 1  # Store the one-based significant feature numbers

    print("\nGround-truth Monte Carlo ranking:\n")  # Display the results heading
    print(ranking_table.to_string(index=False))  # Display the complete ranking table
    print("\nKnown informative features:", (informative_indices + 1).tolist())  # Display the true informative features
    print("Detected significant features:", window.StandardMCSignificantFeatureNumbers.tolist())  # Display the detected features
    return ranking_table  # Return the ranking table


# def plot_ground_truth_mc(window):
#     results = window.StandardMCRankingTable.copy()  # Obtain the sorted ground-truth results
#     threshold = window.StandardMCSettings["threshold"]  # Obtain the significance threshold
#     rank_position = np.arange(1, len(results) + 1)  # Create the ranking positions
#     mean_importance = results["Mean importance"].to_numpy(dtype=float)  # Obtain the sorted feature weights
#     standard_error = results["Standard error"].to_numpy(dtype=float)  # Obtain the sorted uncertainties
#     feature_names = results["Feature"].astype(str).to_list()  # Obtain the sorted feature names
#     significant = results["Significant"].to_numpy(dtype=bool)  # Obtain the significance decisions

#     fig, ax = plt.subplots(figsize=(9, 4.5))  # Create the feature-weight figure
#     ax.errorbar(rank_position, mean_importance, yerr=standard_error, marker="o", markersize=4, markerfacecolor="black", markeredgecolor="black", color="#2a82da", capsize=0, linestyle="none", linewidth=1)  # Plot weights and uncertainties
#     ax.axhline(threshold, color="red", linestyle="--", linewidth=1.5, label=f"Threshold = {threshold:.3g}")  # Plot the threshold
#     ax.scatter(rank_position[significant], mean_importance[significant], s=25, facecolor="#2a82da", edgecolor="black", linewidth=0.5, zorder=3, label="Significant")  # Highlight significant features
#     ax.set_xticks(rank_position)  # Set one tick for each ranked feature
#     ax.set_xticklabels(feature_names, rotation=45, ha="right")  # Display the sorted feature names
#     ax.set_xlim(0.5, len(results) + 0.5)  # Set the horizontal limits
#     ax.set_xlabel("Feature rank")  # Set the horizontal-axis label
#     ax.set_ylabel("Variance-amplification weight")  # Set the vertical-axis label
#     ax.set_title(f"Ground-Truth Monte Carlo: {window.StandardMCSettings['number_iterations']} Iterations")  # Set the title
#     ax.legend(fontsize=7)  # Display the legend
#     feature_numbers = results["Feature index"].to_numpy(dtype=int)
#     for x_position, weight, feature_number in zip(rank_position[significant], mean_importance[significant], feature_numbers[significant]):
#         ax.annotate(str(feature_number), xy=(x_position, weight), xytext=(0, 6), textcoords="offset points", ha="center", va="bottom", fontsize=8)

#     MyFig(None, fig=ax.figure, ax=ax, show_external=True)

#     window.StandardMCFigure = fig  # Store the figure
#     window.StandardMCAxes = ax  # Store the axes