import pandas as pd
from PyQt6 import QtWidgets, QtGui, QtCore

def app_style_configurations(app):
    app.setStyle(QtWidgets.QStyleFactory.create("Fusion"))  # Apply the Fusion widget style
    app.setStyleSheet("")  # Remove previously applied stylesheets
    dark_palette = QtGui.QPalette()  # Create the dark application palette
    Role = QtGui.QPalette.ColorRole; Group = QtGui.QPalette.ColorGroup  # Define short enumeration aliases
    dark_palette.setColor(Role.Window, QtGui.QColor(53, 53, 53))  # Set the window background color
    dark_palette.setColor(Role.WindowText, QtGui.QColor("white"))  # Set the window text color
    dark_palette.setColor(Role.Base, QtGui.QColor(35, 35, 35))  # Set the edit-field background color
    dark_palette.setColor(Role.AlternateBase, QtGui.QColor(53, 53, 53))  # Set alternate-row color
    dark_palette.setColor(Role.Text, QtGui.QColor("white"))  # Set the primary text color
    dark_palette.setColor(Role.Button, QtGui.QColor(53, 53, 53))  # Set the button background color
    dark_palette.setColor(Role.ButtonText, QtGui.QColor("white"))  # Set the button text color
    dark_palette.setColor(Role.ToolTipBase, QtGui.QColor(53, 53, 53))  # Set the tooltip background color
    dark_palette.setColor(Role.ToolTipText, QtGui.QColor("white"))  # Set the tooltip text color
    dark_palette.setColor(Role.Highlight, QtGui.QColor(42, 130, 218))  # Set the selected-item color
    dark_palette.setColor(Role.HighlightedText, QtGui.QColor("white"))  # Set selected-item text color
    dark_palette.setColor(Group.Disabled, Role.Text, QtGui.QColor(130, 130, 130))  # Set disabled text color
    dark_palette.setColor(Group.Disabled, Role.ButtonText, QtGui.QColor(130, 130, 130))  # Set disabled button-text color
    app.setPalette(dark_palette)  # Apply the palette to the application

# Get data from tables
def get_table_data(table):
    try:
        num_rows = table.rowCount()  # Obtain the number of rows
        num_cols = table.columnCount()  # Obtain the number of columns
        data = []  # Initialize the extracted-data list

        for row in range(num_rows):
            row_data = []  # Initialize the current row
            for col in range(num_cols):
                item = table.item(row, col)  # Obtain the current table item
                row_data.append(item.text() if item is not None else None)  # Store its text or None
            data.append(row_data)  # Store the completed row

        headers = []  # Initialize the column-heading list
        for col in range(num_cols):
            header_item = table.horizontalHeaderItem(col)  # Obtain the current heading
            headers.append(header_item.text() if header_item is not None else f"Column {col + 1}")  # Store its text or a default heading

        return pd.DataFrame(data, columns=headers)  # Return the extracted table as a DataFrame

    except Exception as error:
        QtWidgets.QMessageBox.critical(table.window(), "Data Extraction Error", f"{type(error).__name__}: {error}")  # Use the table's parent window
        return pd.DataFrame()  # Return an empty DataFrame after failure

def set_feature_selection_analysis_configuration(window):
    DropDown = window.FeatureSelectionAnalysis
    DropDown.addItems(["Select","f_regression","mutual_info_regression","LassoCV","ElasticNetCV","RandomForestRegressor","RFECV_Random_Forest",
                       "permutation_importance","GradientboostingRegressor","ExtraTreesRegressor","GaussianProcessRegressor","SequentialFeatureSelector",
                       "ReliefF"])

def configure_center_alignment(regressionwindow):
    for number in range(1, 13):
        parameter = getattr(regressionwindow, f"Parameter{number:02d}", None)  # Obtain the learner parameter field
        if parameter is not None: parameter.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)  # Center its displayed value


def reset_learner_configurations(regressionwindow, value=None):
    configure_center_alignment(regressionwindow)  # Apply center alignment to all editable numerical fields
    for number in range(1, 13):
        function = getattr(regressionwindow, f"Function{number:02d}")  # Obtain the categorical configuration field
        function.clear(); function.addItem("")  # Reset its available values
        parameter = getattr(regressionwindow, f"Parameter{number:02d}")  # Obtain the numerical parameter field
        parameter.setText("")  # Clear the numerical value
        function_label = getattr(regressionwindow, f"Fcn{number:02d}_label", None)  # Obtain the categorical label
        if function_label is not None: function_label.setText("")  # Clear the categorical label
        parameter_label = getattr(regressionwindow, f"Par{number:02d}_label", None)  # Obtain the numerical label
        if parameter_label is not None: parameter_label.setText("")  # Clear the numerical label

def set_learner_configurations(regressionwindow, value=None):
    MLApp = regressionwindow  # Define the regression-window reference
    
    learnerVal = MLApp.Learner.currentText()  # Read the selected learner
    reset_learner_configurations(MLApp, value)  # Reset and center all configuration fields
    match learnerVal:
        case 'Select': reset_learner_configurations(MLApp, value)  # Keep all fields empty
        case 'LinearRegression':
            fit_intercept = ["True","False"]; MLApp.Function01.addItems(fit_intercept); MLApp.Function01.setCurrentText(fit_intercept[0]); MLApp.Fcn01_label.setText('fit_intercept')
            copy_X = ["True","False"]; MLApp.Function02.addItems(copy_X); MLApp.Function02.setCurrentText(copy_X[0]); MLApp.Fcn02_label.setText('copy_X')
            positive = ["True","False"]; MLApp.Function03.addItems(positive); MLApp.Function03.setCurrentText(positive[1]); MLApp.Fcn03_label.setText('positive')
            tol = 1e-6; MLApp.Parameter01.setText(str(tol)); MLApp.Par01_label.setText('tol')
            n_jobs = None; MLApp.Parameter02.setText(str(n_jobs)); MLApp.Par02_label.setText('n_jobs')
        case 'Lasso':
            fit_intercept = ["True","False"]; MLApp.Function01.addItems(fit_intercept); MLApp.Function01.setCurrentText(fit_intercept[0]); MLApp.Fcn01_label.setText('fit_intercept')
            copy_X = ["True","False"]; MLApp.Function02.addItems(copy_X); MLApp.Function02.setCurrentText(copy_X[0]); MLApp.Fcn02_label.setText('copy_X')
            positive = ["True","False"]; MLApp.Function03.addItems(positive); MLApp.Function03.setCurrentText(positive[1]); MLApp.Fcn03_label.setText('positive')
            precompute = ["True","False"]; MLApp.Function04.addItems(precompute); MLApp.Function04.setCurrentText(precompute[1]); MLApp.Fcn04_label.setText('precompute')
            warm_start = ["True","False"]; MLApp.Function05.addItems(warm_start); MLApp.Function05.setCurrentText(warm_start[1]); MLApp.Fcn05_label.setText('warm_start')
            selection = ["cyclic","random"]; MLApp.Function06.addItems(selection); MLApp.Function06.setCurrentText(selection[0]); MLApp.Fcn06_label.setText('selection')
            alpha = 1.0; MLApp.Parameter01.setText(str(alpha)); MLApp.Par01_label.setText('alpha')
            max_iter = 1e3; MLApp.Parameter02.setText(str(max_iter)); MLApp.Par02_label.setText('max_iter')
            tol = 1e-4; MLApp.Parameter03.setText(str(tol)); MLApp.Par03_label.setText('tol')
            random_state = None; MLApp.Parameter04.setText(str(random_state)); MLApp.Par04_label.setText('random_state')
        case 'Ridge':
            fit_intercept = ["True","False"]; MLApp.Function01.addItems(fit_intercept); MLApp.Function01.setCurrentText(fit_intercept[0]); MLApp.Fcn01_label.setText('fit_intercept')
            copy_X = ["True","False"]; MLApp.Function02.addItems(copy_X); MLApp.Function02.setCurrentText(copy_X[0]); MLApp.Fcn02_label.setText('copy_X')
            positive = ["True","False"]; MLApp.Function03.addItems(positive); MLApp.Function03.setCurrentText(positive[1]); MLApp.Fcn03_label.setText('positive')
            solver = ["auto","svd","cholesky","lsqr","sparse_cg","sag","saga","lbfgs"]; MLApp.Function04.addItems(solver); MLApp.Function04.setCurrentText(solver[0]); MLApp.Fcn04_label.setText('solver')
            alpha = 1.0; MLApp.Parameter01.setText(str(alpha)); MLApp.Par01_label.setText('alpha')
            max_iter = None; MLApp.Parameter02.setText(str(max_iter)); MLApp.Par02_label.setText('max_iter')
        case 'ElasticNet':
            fit_intercept = ["True","False"]; MLApp.Function01.addItems(fit_intercept); MLApp.Function01.setCurrentText(fit_intercept[0]); MLApp.Fcn01_label.setText('fit_intercept')
            copy_X = ["True","False"]; MLApp.Function02.addItems(copy_X); MLApp.Function02.setCurrentText(copy_X[0]); MLApp.Fcn02_label.setText('copy_X')
            positive = ["True","False"]; MLApp.Function03.addItems(positive); MLApp.Function03.setCurrentText(positive[1]); MLApp.Fcn03_label.setText('positive')
            precompute = ["True","False"]; MLApp.Function04.addItems(precompute); MLApp.Function04.setCurrentText(precompute[1]); MLApp.Fcn04_label.setText('precompute')
            warm_start = ["True","False"]; MLApp.Function05.addItems(warm_start); MLApp.Function05.setCurrentText(warm_start[1]); MLApp.Fcn05_label.setText('warm_start')
            selection = ["cyclic","random"]; MLApp.Function06.addItems(selection); MLApp.Function06.setCurrentText(selection[0]); MLApp.Fcn06_label.setText('selection')
            alpha = 1.0; MLApp.Parameter01.setText(str(alpha)); MLApp.Par01_label.setText('alpha')
            max_iter = 1e3; MLApp.Parameter02.setText(str(max_iter)); MLApp.Par02_label.setText('max_iter')
            tol = 1e-4; MLApp.Parameter03.setText(str(tol)); MLApp.Par03_label.setText('tol')
            random_state = None; MLApp.Parameter04.setText(str(random_state)); MLApp.Par04_label.setText('random_state')
            l1_ratio = 0.5; MLApp.Parameter05.setText(str(l1_ratio)); MLApp.Par05_label.setText('l1_ratio')
        case 'SGDRegressor':
            fit_intercept = ["True","False"]; MLApp.Function01.addItems(fit_intercept); MLApp.Function01.setCurrentText(fit_intercept[0]); MLApp.Fcn01_label.setText('fit_intercept')
            loss = ["squared_error","huber","epsilon_insensitive","squared_epsilon_insensitive"]; MLApp.Function02.addItems(loss); MLApp.Function02.setCurrentText(loss[0]); MLApp.Fcn02_label.setText('loss')
            penalty = ["l2","l1","elasticnet","None"]; MLApp.Function03.addItems(penalty); MLApp.Function03.setCurrentText(penalty[0]); MLApp.Fcn03_label.setText('penalty')
            shuffle = ["True","False"]; MLApp.Function04.addItems(shuffle); MLApp.Function04.setCurrentText(shuffle[0]); MLApp.Fcn04_label.setText('shuffle')
            learning_rate = ["constant","optimal","invscaling","adaptive"]; MLApp.Function05.addItems(learning_rate); MLApp.Function05.setCurrentText(learning_rate[2]); MLApp.Fcn05_label.setText('learning_rate')
            early_stopping = ["True","False"]; MLApp.Function06.addItems(early_stopping); MLApp.Function06.setCurrentText(early_stopping[1]); MLApp.Fcn06_label.setText('early_stopping')
            warm_start = ["True","False"]; MLApp.Function07.addItems(warm_start); MLApp.Function07.setCurrentText(warm_start[1]); MLApp.Fcn07_label.setText('warm_start')
            average = ["True","False"]; MLApp.Function08.addItems(average); MLApp.Function08.setCurrentText(average[1]); MLApp.Fcn08_label.setText('average')
            alpha = 0.0001; MLApp.Parameter01.setText(str(alpha)); MLApp.Par01_label.setText('alpha')
            l1_ratio = 0.5; MLApp.Parameter02.setText(str(l1_ratio)); MLApp.Par02_label.setText('l1_ratio')
            max_iter = 1e3; MLApp.Parameter03.setText(str(max_iter)); MLApp.Par03_label.setText('max_iter')
            verbose = 1; MLApp.Parameter04.setText(str(verbose)); MLApp.Par04_label.setText('verbose')
            epsilon = 0.1; MLApp.Parameter05.setText(str(epsilon)); MLApp.Par05_label.setText('epsilon')
            random_state = None; MLApp.Parameter06.setText(str(random_state)); MLApp.Par06_label.setText('random_state')
            eta0 = 0.01; MLApp.Parameter07.setText(str(eta0)); MLApp.Par07_label.setText('eta0')
            power_t = 0.25; MLApp.Parameter08.setText(str(power_t)); MLApp.Par08_label.setText('power_t')
            validation_fraction = 0.1; MLApp.Parameter09.setText(str(validation_fraction)); MLApp.Par09_label.setText('validation_fraction')
            n_iter_no_change = 5; MLApp.Parameter10.setText(str(n_iter_no_change)); MLApp.Par10_label.setText('n_iter_no_change')
        case 'SVR':
            kernel = ["linear","poly","rbf","sigmoid","precomputed","callable"]; MLApp.Function01.addItems(kernel); MLApp.Function01.setCurrentText(kernel[2]); MLApp.Fcn01_label.setText('kernel')
            gamma = ["scale","auto","numerical value"]; MLApp.Function02.addItems(gamma); MLApp.Function02.setCurrentText(gamma[0]); MLApp.Fcn02_label.setText('gamma')
            shrinking = ["True","False"]; MLApp.Function03.addItems(shrinking); MLApp.Function03.setCurrentText(shrinking[0]); MLApp.Fcn03_label.setText('shrinking')
            verbose = ["True","False"]; MLApp.Function04.addItems(verbose); MLApp.Function04.setCurrentText(verbose[0]); MLApp.Fcn04_label.setText('verbose')
            degree = 3.0; MLApp.Parameter01.setText(str(degree)); MLApp.Par01_label.setText('degree')
            coef0 = 0.0; MLApp.Parameter02.setText(str(coef0)); MLApp.Par02_label.setText('coef0')
            epsilon = 0.1; MLApp.Parameter03.setText(str(epsilon)); MLApp.Par03_label.setText('epsilon')
            C = 1.0; MLApp.Parameter04.setText(str(C)); MLApp.Par04_label.setText('C')
            cache_size = 200; MLApp.Parameter05.setText(str(cache_size)); MLApp.Par05_label.setText('cache_size')
            max_iter = -1.0; MLApp.Parameter06.setText(str(max_iter)); MLApp.Par06_label.setText('max_iter')
            tol = 0.001; MLApp.Parameter07.setText(str(tol)); MLApp.Par07_label.setText('tol')
        case 'NuSVR':
            kernel = ["linear","poly","rbf","sigmoid","precomputed","callable"]; MLApp.Function01.addItems(kernel); MLApp.Function01.setCurrentText(kernel[2]); MLApp.Fcn01_label.setText('kernel')
            gamma = ["scale","auto","numerical value"]; MLApp.Function02.addItems(gamma); MLApp.Function02.setCurrentText(gamma[0]); MLApp.Fcn02_label.setText('gamma')
            shrinking = ["True","False"]; MLApp.Function03.addItems(shrinking); MLApp.Function03.setCurrentText(shrinking[0]); MLApp.Fcn03_label.setText('shrinking')
            verbose = ["True","False"]; MLApp.Function04.addItems(verbose); MLApp.Function04.setCurrentText(verbose[0]); MLApp.Fcn04_label.setText('verbose')
            degree = 3.0; MLApp.Parameter01.setText(str(degree)); MLApp.Par01_label.setText('degree')
            coef0 = 0.0; MLApp.Parameter02.setText(str(coef0)); MLApp.Par02_label.setText('coef0')
            nu = 0.1; MLApp.Parameter03.setText(str(nu)); MLApp.Par03_label.setText('nu')
            C = 1.0; MLApp.Parameter04.setText(str(C)); MLApp.Par04_label.setText('C')
            cache_size = 200; MLApp.Parameter05.setText(str(cache_size)); MLApp.Par05_label.setText('cache_size')
            max_iter = -1.0; MLApp.Parameter06.setText(str(max_iter)); MLApp.Par06_label.setText('max_iter')
            tol = 0.001; MLApp.Parameter07.setText(str(tol)); MLApp.Par07_label.setText('tol')
        case 'LinearSVR':
            loss = ["epsilon_insensitive","squared_epsilon_insensitive"]; MLApp.Function01.addItems(loss); MLApp.Function01.setCurrentText(loss[0]); MLApp.Fcn01_label.setText('loss')
            fit_intercept = ["True","False"]; MLApp.Function02.addItems(fit_intercept); MLApp.Function02.setCurrentText(fit_intercept[0]); MLApp.Fcn02_label.setText('fit_intercept')
            dual = ["auto","True","False"]; MLApp.Function03.addItems(dual); MLApp.Function03.setCurrentText(dual[0]); MLApp.Fcn03_label.setText('dual')
            epsilon = 0.0; MLApp.Parameter01.setText(str(epsilon)); MLApp.Par01_label.setText('epsilon')
            intercept_scaling = 1.0; MLApp.Parameter02.setText(str(intercept_scaling)); MLApp.Par02_label.setText('intercept_scaling')
            verbose = 0; MLApp.Parameter03.setText(str(verbose)); MLApp.Par03_label.setText('verbose')
            C = 1.0; MLApp.Parameter04.setText(str(C)); MLApp.Par04_label.setText('C')
            random_state = None; MLApp.Parameter05.setText(str(random_state)); MLApp.Par05_label.setText('random_state')
            max_iter = 1000; MLApp.Parameter06.setText(str(max_iter)); MLApp.Par06_label.setText('max_iter')
            tol = 0.0001; MLApp.Parameter07.setText(str(tol)); MLApp.Par07_label.setText('tol')
        case 'LinearGAM':
            terms = ["auto","explicit"]; MLApp.Function01.addItems(terms); MLApp.Function01.setCurrentText(terms[0]); MLApp.Fcn01_label.setText('terms')
            callbacks = ["deviance","diffs"]; MLApp.Function02.addItems(callbacks); MLApp.Function02.setCurrentText(callbacks[0]); MLApp.Fcn02_label.setText('callbacks')
            fit_intercept = ["True","False"]; MLApp.Function03.addItems(fit_intercept); MLApp.Function03.setCurrentText(fit_intercept[0]); MLApp.Fcn03_label.setText('fit_intercept')
            verbose = ["True","False"]; MLApp.Function04.addItems(verbose); MLApp.Function04.setCurrentText(verbose[0]); MLApp.Fcn04_label.setText('verbose')
            max_iter = 100; MLApp.Parameter01.setText(str(max_iter)); MLApp.Par01_label.setText('max_iter')
            tol = 0.0001; MLApp.Parameter02.setText(str(tol)); MLApp.Par02_label.setText('tol')
            scale = None; MLApp.Parameter03.setText(str(scale)); MLApp.Par03_label.setText('scale')
        case 'GaussianProcessRegressor':
            kernel = ["None","RBF","Matern","RationalQuadratic","ExpSineSquared","DotProduct","WhiteKernel","PairwiseKernel"]; MLApp.Function01.addItems(kernel); MLApp.Function01.setCurrentText(kernel[0]); MLApp.Fcn01_label.setText('kernel')
            optimizer = ["fmin_l_bfgs_b","callable","None"]; MLApp.Function02.addItems(optimizer); MLApp.Function02.setCurrentText(optimizer[0]); MLApp.Fcn02_label.setText('optimizer')
            normalize_y = ["True","False"]; MLApp.Function03.addItems(normalize_y); MLApp.Function03.setCurrentText(normalize_y[0]); MLApp.Fcn03_label.setText('normalize_y')
            copy_X_train = ["True","False"]; MLApp.Function04.addItems(copy_X_train); MLApp.Function04.setCurrentText(copy_X_train[0]); MLApp.Fcn04_label.setText('copy_X_train')
            alpha = 1e-10; MLApp.Parameter01.setText(str(alpha)); MLApp.Par01_label.setText('alpha')
            n_restarts_optimizer = 0; MLApp.Parameter02.setText(str(n_restarts_optimizer)); MLApp.Par02_label.setText('n_restarts_optimizer')
            n_targets = None; MLApp.Parameter03.setText(str(n_targets)); MLApp.Par03_label.setText('n_targets')
            random_state = None; MLApp.Parameter04.setText(str(random_state)); MLApp.Par04_label.setText('random_state')
        case 'MLPRegressor':
            loss = ["squared_error","poisson"]; MLApp.Function01.addItems(loss); MLApp.Function01.setCurrentText(loss[0]); MLApp.Fcn01_label.setText('loss')
            activation = ["identity","logistic","tanh","relu"]; MLApp.Function02.addItems(activation); MLApp.Function02.setCurrentText(activation[3]); MLApp.Fcn02_label.setText('activation')
            solver = ["lbfgs","sgd","adam"]; MLApp.Function03.addItems(solver); MLApp.Function03.setCurrentText(solver[2]); MLApp.Fcn03_label.setText('solver')
            learning_rate = ["constant","invscaling","adaptive"]; MLApp.Function04.addItems(learning_rate); MLApp.Function04.setCurrentText(learning_rate[0]); MLApp.Fcn04_label.setText('learning_rate')
            shuffle = ["True","False"]; MLApp.Function05.addItems(shuffle); MLApp.Function05.setCurrentText(shuffle[0]); MLApp.Fcn05_label.setText('shuffle')
            verbose = ["True","False"]; MLApp.Function06.addItems(verbose); MLApp.Function06.setCurrentText(verbose[0]); MLApp.Fcn06_label.setText('verbose')
            warm_start = ["True","False"]; MLApp.Function07.addItems(warm_start); MLApp.Function07.setCurrentText(warm_start[1]); MLApp.Fcn07_label.setText('warm_start')
            nesterovs_momentum = ["True","False"]; MLApp.Function08.addItems(nesterovs_momentum); MLApp.Function08.setCurrentText(nesterovs_momentum[0]); MLApp.Fcn08_label.setText('nesterovs_momentum')
            early_stopping = ["True","False"]; MLApp.Function09.addItems(early_stopping); MLApp.Function09.setCurrentText(early_stopping[1]); MLApp.Fcn09_label.setText('early_stopping')
            batch_size = ["auto"]; MLApp.Function10.addItems(batch_size); MLApp.Function10.setCurrentText(batch_size[0]); MLApp.Fcn10_label.setText('batch_size')
            hidden_layer_sizes = (100,); MLApp.Parameter01.setText(str(hidden_layer_sizes)); MLApp.Par01_label.setText('hidden_layer_sizes')
            alpha = 0.0001; MLApp.Parameter02.setText(str(alpha)); MLApp.Par02_label.setText('alpha')
            learning_rate_init = 0.001; MLApp.Parameter03.setText(str(learning_rate_init)); MLApp.Par03_label.setText('learning_rate_init')
            power_t = 0.5; MLApp.Parameter04.setText(str(power_t)); MLApp.Par04_label.setText('power_t')
            max_iter = 200; MLApp.Parameter05.setText(str(max_iter)); MLApp.Par05_label.setText('max_iter')
            random_state = None; MLApp.Parameter06.setText(str(random_state)); MLApp.Par06_label.setText('random_state')
            tol = 0.0001; MLApp.Parameter07.setText(str(tol)); MLApp.Par07_label.setText('tol')
            validation_fraction = 0.1; MLApp.Parameter08.setText(str(validation_fraction)); MLApp.Par08_label.setText('validation_fraction')
            beta_1 = 0.9; MLApp.Parameter09.setText(str(beta_1)); MLApp.Par09_label.setText('beta_1')
            beta_2 = 0.999; MLApp.Parameter10.setText(str(beta_2)); MLApp.Par10_label.setText('beta_2')
            epsilon = 1e-8; MLApp.Parameter11.setText(str(epsilon)); MLApp.Par11_label.setText('epsilon')
            n_iter_no_change = 10; MLApp.Parameter12.setText(str(n_iter_no_change)); MLApp.Par12_label.setText('n_iter_no_change')
        case 'DecisionTreeRegressor':
            criterion = ["squared_error","absolute_error","poisson"]; MLApp.Function01.addItems(criterion); MLApp.Function01.setCurrentText(criterion[0]); MLApp.Fcn01_label.setText('criterion')
            splitter = ["best","random"]; MLApp.Function02.addItems(splitter); MLApp.Function02.setCurrentText(splitter[0]); MLApp.Fcn02_label.setText('splitter')
            max_depth = None; MLApp.Parameter01.setText(str(max_depth)); MLApp.Par01_label.setText('max_depth')
            min_samples_split = 2; MLApp.Parameter02.setText(str(min_samples_split)); MLApp.Par02_label.setText('min_samples_split')
            min_samples_leaf = 1; MLApp.Parameter03.setText(str(min_samples_leaf)); MLApp.Par03_label.setText('min_samples_leaf')
            min_weight_fraction_leaf = 0.0; MLApp.Parameter04.setText(str(min_weight_fraction_leaf)); MLApp.Par04_label.setText('min_weight_fraction_leaf')
            max_features = None; MLApp.Parameter05.setText(str(max_features)); MLApp.Par05_label.setText('max_features')
            random_state = None; MLApp.Parameter05.setText(str(random_state)); MLApp.Par05_label.setText('random_state')
            max_leaf_nodes = None; MLApp.Parameter06.setText(str(max_leaf_nodes)); MLApp.Par06_label.setText('max_leaf_nodes')
            min_impurity_decrease = 0.0; MLApp.Parameter07.setText(str(min_impurity_decrease)); MLApp.Par07_label.setText('min_impurity_decrease')
            ccp_alpha = 0.0; MLApp.Parameter08.setText(str(ccp_alpha)); MLApp.Par08_label.setText('ccp_alpha')
            monotonic_cst = None; MLApp.Parameter09.setText(str(monotonic_cst)); MLApp.Par09_label.setText('monotonic_cst')
        case 'ExtraTreeRegressor':
            criterion = ["squared_error","absolute_error","poisson"]; MLApp.Function01.addItems(criterion); MLApp.Function01.setCurrentText(criterion[0]); MLApp.Fcn01_label.setText('criterion')
            splitter = ["best","random"]; MLApp.Function02.addItems(splitter); MLApp.Function02.setCurrentText(splitter[1]); MLApp.Fcn02_label.setText('splitter')
            max_depth = None; MLApp.Parameter01.setText(str(max_depth)); MLApp.Par01_label.setText('max_depth')
            min_samples_split = 2; MLApp.Parameter02.setText(str(min_samples_split)); MLApp.Par02_label.setText('min_samples_split')
            min_samples_leaf = 1; MLApp.Parameter03.setText(str(min_samples_leaf)); MLApp.Par03_label.setText('min_samples_leaf')
            min_weight_fraction_leaf = 0.0; MLApp.Parameter04.setText(str(min_weight_fraction_leaf)); MLApp.Par04_label.setText('min_weight_fraction_leaf')
            max_features = None; MLApp.Parameter05.setText(str(max_features)); MLApp.Par05_label.setText('max_features')
            random_state = None; MLApp.Parameter05.setText(str(random_state)); MLApp.Par05_label.setText('random_state')
            max_leaf_nodes = None; MLApp.Parameter06.setText(str(max_leaf_nodes)); MLApp.Par06_label.setText('max_leaf_nodes')
            min_impurity_decrease = 0.0; MLApp.Parameter07.setText(str(min_impurity_decrease)); MLApp.Par07_label.setText('min_impurity_decrease')
            ccp_alpha = 0.0; MLApp.Parameter08.setText(str(ccp_alpha)); MLApp.Par08_label.setText('ccp_alpha')
            monotonic_cst = None; MLApp.Parameter09.setText(str(monotonic_cst)); MLApp.Par09_label.setText('monotonic_cst')
        case 'RandomForestRegressor':
            criterion = ["squared_error","absolute_error","poisson"]; MLApp.Function01.addItems(criterion); MLApp.Function01.setCurrentText(criterion[0]); MLApp.Fcn01_label.setText('criterion')
            bootstrap = ["True","False"]; MLApp.Function02.addItems(bootstrap); MLApp.Function02.setCurrentText(bootstrap[0]); MLApp.Fcn02_label.setText('bootstrap')
            oob_score = ["True","False"]; MLApp.Function03.addItems(oob_score); MLApp.Function03.setCurrentText(oob_score[1]); MLApp.Fcn03_label.setText('oob_score')
            warm_start = ["True","False"]; MLApp.Function04.addItems(warm_start); MLApp.Function04.setCurrentText(warm_start[1]); MLApp.Fcn04_label.setText('warm_start')
            n_estimators = 100; MLApp.Parameter01.setText(str(n_estimators)); MLApp.Par01_label.setText('n_estimators')
            max_depth = None; MLApp.Parameter02.setText(str(max_depth)); MLApp.Par02_label.setText('max_depth')
            min_samples_split = 2; MLApp.Parameter03.setText(str(min_samples_split)); MLApp.Par03_label.setText('min_samples_split')
            min_samples_leaf = 1.0; MLApp.Parameter04.setText(str(min_samples_leaf)); MLApp.Par04_label.setText('min_samples_leaf')
            min_weigt_fraction_leaf = 0.0; MLApp.Parameter05.setText(str(min_weigt_fraction_leaf)); MLApp.Par05_label.setText('min_weigt_fraction_leaf')
            max_features = 1.0; MLApp.Parameter05.setText(str(max_features)); MLApp.Par05_label.setText('max_features')
            max_leaf_nodes = None; MLApp.Parameter06.setText(str(max_leaf_nodes)); MLApp.Par06_label.setText('max_leaf_nodes')
            min_impurity_decrease = 0.0; MLApp.Parameter07.setText(str(min_impurity_decrease)); MLApp.Par07_label.setText('min_impurity_decrease')
            n_jobs = None; MLApp.Parameter08.setText(str(n_jobs)); MLApp.Par08_label.setText('n_jobs')
            random_state = None; MLApp.Parameter09.setText(str(random_state)); MLApp.Par09_label.setText('random_state')
            verbos = 0; MLApp.Parameter10.setText(str(verbos)); MLApp.Par10_label.setText('verbos')
            ccp_alpha = 0.0; MLApp.Parameter11.setText(str(ccp_alpha)); MLApp.Par11_label.setText('ccp_alpha')
            max_samples = None; MLApp.Parameter12.setText(str(max_samples)); MLApp.Par12_label.setText('max_samples')
        case 'ExtraTreesRegressor':
            criterion = ["squared_error","absolute_error","poisson"]; MLApp.Function01.addItems(criterion); MLApp.Function01.setCurrentText(criterion[0]); MLApp.Fcn01_label.setText('criterion')
            bootstrap = ["True","False"]; MLApp.Function02.addItems(bootstrap); MLApp.Function02.setCurrentText(bootstrap[1]); MLApp.Fcn02_label.setText('bootstrap')
            oob_score = ["True","False"]; MLApp.Function03.addItems(oob_score); MLApp.Function03.setCurrentText(oob_score[1]); MLApp.Fcn03_label.setText('oob_score')
            warm_start = ["True","False"]; MLApp.Function04.addItems(warm_start); MLApp.Function04.setCurrentText(warm_start[0]); MLApp.Fcn04_label.setText('warm_start')
            n_estimators = 100; MLApp.Parameter01.setText(str(n_estimators)); MLApp.Par01_label.setText('n_estimators')
            max_depth = None; MLApp.Parameter02.setText(str(max_depth)); MLApp.Par02_label.setText('max_depth')
            min_samples_split = 2; MLApp.Parameter03.setText(str(min_samples_split)); MLApp.Par03_label.setText('min_samples_split')
            min_samples_leaf = 1; MLApp.Parameter04.setText(str(min_samples_leaf)); MLApp.Par04_label.setText('min_samples_leaf')
            min_weigt_fraction_leaf = 0.0; MLApp.Parameter05.setText(str(min_weigt_fraction_leaf)); MLApp.Par05_label.setText('min_weigt_fraction_leaf')
            max_features = 1.0; MLApp.Parameter05.setText(str(max_features)); MLApp.Par05_label.setText('max_features')
            max_leaf_nodes = None; MLApp.Parameter06.setText(str(max_leaf_nodes)); MLApp.Par06_label.setText('max_leaf_nodes')
            min_impurity_decrease = 0.0; MLApp.Parameter07.setText(str(min_impurity_decrease)); MLApp.Par07_label.setText('min_impurity_decrease')
            n_jobs = None; MLApp.Parameter08.setText(str(n_jobs)); MLApp.Par08_label.setText('n_jobs')
            random_state = None; MLApp.Parameter09.setText(str(random_state)); MLApp.Par09_label.setText('random_state')
            verbos = 0; MLApp.Parameter10.setText(str(verbos)); MLApp.Par10_label.setText('verbos')
            ccp_alpha = 0.0; MLApp.Parameter11.setText(str(ccp_alpha)); MLApp.Par11_label.setText('ccp_alpha')
            max_samples = None; MLApp.Parameter12.setText(str(max_samples)); MLApp.Par12_label.setText('max_samples')
        case 'GradientBoostingRegressor':
            loss = ["squared_error","absolute_error","huber","quantile"]; MLApp.Function01.addItems(loss); MLApp.Function01.setCurrentText(loss[0]); MLApp.Fcn01_label.setText('loss')
            warm_start = ["True","False"]; MLApp.Function02.addItems(warm_start); MLApp.Function02.setCurrentText(warm_start[0]); MLApp.Fcn02_label.setText('warm_start')
            n_estimators = 100; MLApp.Parameter01.setText(str(n_estimators)); MLApp.Par01_label.setText('n_estimators')
            subsample = 1.0; MLApp.Parameter02.setText(str(subsample)); MLApp.Par02_label.setText('subsample')
            min_samples_split = 2; MLApp.Parameter03.setText(str(min_samples_split)); MLApp.Par03_label.setText('min_samples_split')
            min_samples_leaf = 1.0; MLApp.Parameter04.setText(str(min_samples_leaf)); MLApp.Par04_label.setText('min_samples_leaf')
            min_weigt_fraction_leaf = 0.0; MLApp.Parameter05.setText(str(min_weigt_fraction_leaf)); MLApp.Par05_label.setText('min_weigt_fraction_leaf')
            min_impurity_decrease = 0.0; MLApp.Parameter06.setText(str(min_impurity_decrease)); MLApp.Par06_label.setText('min_impurity_decrease')
            max_features = 1.0; MLApp.Parameter07.setText(str(max_features)); MLApp.Par07_label.setText('max_features')
            alpha = 0.9; MLApp.Parameter08.setText(str(alpha)); MLApp.Par08_label.setText('alpha')
            max_leaf_nodes = None; MLApp.Parameter09.setText(str(max_leaf_nodes)); MLApp.Par09_label.setText('max_leaf_nodes')
            validation_fraction = 0.1; MLApp.Parameter10.setText(str(validation_fraction)); MLApp.Par10_label.setText('validation_fraction')
            ccp_alpha = 0.0; MLApp.Parameter11.setText(str(ccp_alpha)); MLApp.Par11_label.setText('ccp_alpha')
            learning_rate = 0.1; MLApp.Parameter12.setText(str(learning_rate)); MLApp.Par12_label.setText('learning_rate')
        case 'HistGradientBoostingRegressor':
            loss = ["squared_error","absolute_error","gamma","poisson","quantile"]; MLApp.Function01.addItems(loss); MLApp.Function01.setCurrentText(loss[0]); MLApp.Fcn01_label.setText('loss')
            early_stopping = ["auto","True","False"]; MLApp.Function02.addItems(early_stopping); MLApp.Function02.setCurrentText(early_stopping[0]); MLApp.Fcn02_label.setText('early_stopping')
            scoring = ["loss","None"]; MLApp.Function03.addItems(scoring); MLApp.Function03.setCurrentText(scoring[0]); MLApp.Fcn03_label.setText('scoring')
            warm_start = ["True","False"]; MLApp.Function04.addItems(warm_start); MLApp.Function04.setCurrentText(warm_start[1]); MLApp.Fcn04_label.setText('warm_start')
            interaction_cst = ["None","pairwise","no_interactions"]; MLApp.Function05.addItems(interaction_cst); MLApp.Function05.setCurrentText(interaction_cst[1]); MLApp.Fcn05_label.setText('interaction_cst')
            quantile = None; MLApp.Parameter01.setText(str(quantile)); MLApp.Par01_label.setText('quantile')
            learning_rate = 0.1; MLApp.Parameter02.setText(str(learning_rate)); MLApp.Par02_label.setText('learning_rate')
            max_iter = 100; MLApp.Parameter03.setText(str(max_iter)); MLApp.Par03_label.setText('max_iter')
            max_leaf_nodes = None; MLApp.Parameter04.setText(str(max_leaf_nodes)); MLApp.Par04_label.setText('max_leaf_nodes')
            max_depth = None; MLApp.Parameter05.setText(str(max_depth)); MLApp.Par05_label.setText('max_depth')
            min_samples_leaf = 1; MLApp.Parameter06.setText(str(min_samples_leaf)); MLApp.Par06_label.setText('min_samples_leaf')
            l2_regularization = 0.0; MLApp.Parameter07.setText(str(l2_regularization)); MLApp.Par07_label.setText('l2_regularization')
            max_features = 1.0; MLApp.Parameter08.setText(str(max_features)); MLApp.Par08_label.setText('max_features')
            max_bins = 255; MLApp.Parameter09.setText(str(max_bins)); MLApp.Par09_label.setText('max_bins')
            monotonic_cst = None; MLApp.Parameter10.setText(str(monotonic_cst)); MLApp.Par10_label.setText('monotonic_cst')
            validation_fraction = 0.1; MLApp.Parameter11.setText(str(validation_fraction)); MLApp.Par11_label.setText('validation_fraction')
            n_iter_change = 10; MLApp.Parameter12.setText(str(n_iter_change)); MLApp.Par12_label.setText('n_iter_change')
        case 'BaggingRegressor':
            bootstrap = ["True","False"]; MLApp.Function01.addItems(bootstrap); MLApp.Function01.setCurrentText(bootstrap[0]); MLApp.Fcn01_label.setText('bootstrap')
            bootstrap_features = ["True","False"]; MLApp.Function02.addItems(bootstrap_features); MLApp.Function02.setCurrentText(bootstrap_features[1]); MLApp.Fcn02_label.setText('bootstrap_features')
            oob_score = ["True","False"]; MLApp.Function03.addItems(oob_score); MLApp.Function03.setCurrentText(oob_score[1]); MLApp.Fcn03_label.setText('oob_score')
            warm_start = ["True","False"]; MLApp.Function04.addItems(warm_start); MLApp.Function04.setCurrentText(warm_start[1]); MLApp.Fcn04_label.setText('warm_start')
            estimator = None; MLApp.Parameter01.setText(str(estimator)); MLApp.Par01_label.setText('estimator')
            n_estimators = 10; MLApp.Parameter02.setText(str(n_estimators)); MLApp.Par02_label.setText('n_estimators')
            max_samples = None; MLApp.Parameter03.setText(str(max_samples)); MLApp.Par03_label.setText('max_samples')
            max_features = 1.0; MLApp.Parameter04.setText(str(max_features)); MLApp.Par04_label.setText('max_features')
            n_jobs = None; MLApp.Parameter05.setText(str(n_jobs)); MLApp.Par05_label.setText('n_jobs')
            random_state = None; MLApp.Parameter06.setText(str(random_state)); MLApp.Par06_label.setText('random_state')
            verbose = 1.0; MLApp.Parameter07.setText(str(verbose)); MLApp.Par07_label.setText('verbose')
        case 'AdaBoostRegressor':
            loss = ["linear","square","exponential"]; MLApp.Function01.addItems(loss); MLApp.Function01.setCurrentText(loss[0]); MLApp.Fcn01_label.setText('loss')
            estimator = None; MLApp.Parameter01.setText(str(estimator)); MLApp.Par01_label.setText('estimator')
            n_estimators = 50; MLApp.Parameter02.setText(str(n_estimators)); MLApp.Par02_label.setText('n_estimators')
            learning_rate = 1.0; MLApp.Parameter03.setText(str(learning_rate)); MLApp.Par03_label.setText('learning_rate')
            random_state = None; MLApp.Parameter04.setText(str(random_state)); MLApp.Par04_label.setText('random_state')
        case 'OLS':
            missing = ["none","drop","raise"]; MLApp.Function01.addItems(missing); MLApp.Function01.setCurrentText(missing[0]); MLApp.Fcn01_label.setText('missing')
            method = ["pinv","qr"]; MLApp.Function02.addItems(method); MLApp.Function02.setCurrentText(method[0]); MLApp.Fcn02_label.setText('method')
            cov_type = ["nonrobust","HC0","HC1","HC2","HC3","HAC","cluster","hac-groupsum","hac-panel"]; MLApp.Function03.addItems(cov_type); MLApp.Function03.setCurrentText(cov_type[0]); MLApp.Fcn03_label.setText('cov_type')
            use_t = ["None","True","False"]; MLApp.Function04.addItems(use_t); MLApp.Function04.setCurrentText(use_t[0]); MLApp.Fcn04_label.setText('use_t')
            cov_kwds = None; MLApp.Parameter01.setText(str(cov_kwds)); MLApp.Par01_label.setText('cov_kwds')
        case 'WLS':
            missing = ["none","drop","raise"]; MLApp.Function01.addItems(missing); MLApp.Function01.setCurrentText(missing[0]); MLApp.Fcn01_label.setText('missing')
            method = ["pinv","qr"]; MLApp.Function02.addItems(method); MLApp.Function02.setCurrentText(method[0]); MLApp.Fcn02_label.setText('method')
            cov_type = ["nonrobust","HC0","HC1","HC2","HC3","HAC","cluster","hac-groupsum","hac-panel"]; MLApp.Function03.addItems(cov_type); MLApp.Function03.setCurrentText(cov_type[0]); MLApp.Fcn03_label.setText('cov_type')
            use_t = ["None","True","False"]; MLApp.Function04.addItems(use_t); MLApp.Function04.setCurrentText(use_t[0]); MLApp.Fcn04_label.setText('use_t')
            cov_kwds = None; MLApp.Parameter01.setText(str(cov_kwds)); MLApp.Par01_label.setText('cov_kwds')
            weights = 1.0; MLApp.Parameter02.setText(str(weights)); MLApp.Par02_label.setText('weights')
        case 'GLS':
            missing = ["none","drop","raise"]; MLApp.Function01.addItems(missing); MLApp.Function01.setCurrentText(missing[0]); MLApp.Fcn01_label.setText('missing')
            method = ["pinv","qr"]; MLApp.Function02.addItems(method); MLApp.Function02.setCurrentText(method[0]); MLApp.Fcn02_label.setText('method')
            cov_type = ["nonrobust","HC0","HC1","HC2","HC3","HAC","cluster","hac-groupsum","hac-panel"]; MLApp.Function03.addItems(cov_type); MLApp.Function03.setCurrentText(cov_type[0]); MLApp.Fcn03_label.setText('cov_type')
            use_t = ["None","True","False"]; MLApp.Function04.addItems(use_t); MLApp.Function04.setCurrentText(use_t[0]); MLApp.Fcn04_label.setText('use_t')
            cov_kwds = None; MLApp.Parameter01.setText(str(cov_kwds)); MLApp.Par01_label.setText('cov_kwds')
            sigma = 1.0; MLApp.Parameter02.setText(str(sigma)); MLApp.Par02_label.setText('sigma')
        case 'GLM':
            family = ["Gaussian","Binomial","Poisson","Gamma","InverseGaussian","NegativeBinomial","Tweedie"]; MLApp.Function01.addItems(family); MLApp.Function01.setCurrentText(family[0]); MLApp.Fcn01_label.setText('family')
            method = ["IRLS"]; MLApp.Function02.addItems(method); MLApp.Function02.setCurrentText(method[0]); MLApp.Fcn02_label.setText('method')
            cov_type = ["nonrobust","HC0","HC1","HC2","HC3","HAC","cluster","hac-groupsum","hac-panel"]; MLApp.Function03.addItems(cov_type); MLApp.Function03.setCurrentText(cov_type[0]); MLApp.Fcn03_label.setText('cov_type')
            use_t = ["None","True","False"]; MLApp.Function04.addItems(use_t); MLApp.Function04.setCurrentText(use_t[0]); MLApp.Fcn04_label.setText('use_t')
            missing = ["none","drop","raise"]; MLApp.Function05.addItems(missing); MLApp.Function05.setCurrentText(missing[0]); MLApp.Fcn05_label.setText('missing')
            full_output = ["True","False"]; MLApp.Function06.addItems(full_output); MLApp.Function06.setCurrentText(full_output[0]); MLApp.Fcn06_label.setText('full_output')
            disp = ["True","False"]; MLApp.Function07.addItems(disp); MLApp.Function07.setCurrentText(disp[0]); MLApp.Fcn07_label.setText('disp')
            offset = None; MLApp.Parameter01.setText(str(offset)); MLApp.Par01_label.setText('offset')
            freq_weights = None; MLApp.Parameter02.setText(str(freq_weights)); MLApp.Par02_label.setText('freq_weights')
            var_weights = None; MLApp.Parameter03.setText(str(var_weights)); MLApp.Par03_label.setText('var_weights')
            start_params = None; MLApp.Parameter04.setText(str(start_params)); MLApp.Par04_label.setText('start_params')
            maxiter = 100; MLApp.Parameter05.setText(str(maxiter)); MLApp.Par05_label.setText('maxiter')
            tol = 1e-8; MLApp.Parameter06.setText(str(tol)); MLApp.Par06_label.setText('tol')
            cov_kwds = None; MLApp.Parameter07.setText(str(cov_kwds)); MLApp.Par07_label.setText('cov_kwds')
            max_start_irls = 3; MLApp.Parameter08.setText(str(max_start_irls)); MLApp.Par08_label.setText('max_start_irls')
        case 'RLM':
            M = ["HuberT","LeastSquares","RamsayE","AndrewWave","TrimmedMean","Hample","TukeyBiweight", "TukeyQuartic", "StudentT", "MQuantileNorm"]; MLApp.Function01.addItems(M); MLApp.Function01.setCurrentText(M[0]); MLApp.Fcn01_label.setText('family')
            missing = ["none","drop","raise"]; MLApp.Function02.addItems(missing); MLApp.Function02.setCurrentText(missing[0]); MLApp.Fcn02_label.setText('missing')
            scale_est = ["mad","HuberScale"]; MLApp.Function03.addItems(scale_est); MLApp.Function03.setCurrentText(scale_est[0]); MLApp.Fcn03_label.setText('scale_est')
            cov = ["H1","H2","H3"]; MLApp.Function04.addItems(cov); MLApp.Function04.setCurrentText(cov[0]); MLApp.Fcn04_label.setText('cov')
            update_scale = ["True","False"]; MLApp.Function05.addItems(update_scale); MLApp.Function05.setCurrentText(update_scale[0]); MLApp.Fcn05_label.setText('update_scale')
            conv = ["dev","coefs","weights","sresid"]; MLApp.Function06.addItems(conv); MLApp.Function06.setCurrentText(conv[0]); MLApp.Fcn06_label.setText('conv')
            matrix = 50; MLApp.Parameter01.setText(str(matrix)); MLApp.Par01_label.setText('matrix')
            tol = 1e-8; MLApp.Parameter02.setText(str(tol)); MLApp.Par02_label.setText('tol')
            start_params = None; MLApp.Parameter03.setText(str(start_params)); MLApp.Par03_label.setText('start_params')
            start_scale = None; MLApp.Parameter04.setText(str(start_scale)); MLApp.Par04_label.setText('start_scale')
        case 'QuantReg':
            vcov = ["robust","iid"]; MLApp.Function01.addItems(vcov); MLApp.Function01.setCurrentText(vcov[0]); MLApp.Fcn01_label.setText('vcov')
            kernel = ["epa","biw","cos","gau","par"]; MLApp.Function02.addItems(kernel); MLApp.Function02.setCurrentText(kernel[0]); MLApp.Fcn02_label.setText('kernel')
            bandwidth = ["hsheather","bofinger","chamberlain"]; MLApp.Function03.addItems(bandwidth); MLApp.Function03.setCurrentText(bandwidth[0]); MLApp.Fcn03_label.setText('bandwidth')
            q = 0.5; MLApp.Parameter01.setText(str(q)); MLApp.Par01_label.setText('q')
            max_iter = 1000; MLApp.Parameter02.setText(str(max_iter)); MLApp.Par02_label.setText('max_iter')
            p_tol = 1e-6; MLApp.Parameter03.setText(str(p_tol)); MLApp.Par03_label.setText('p_tol')
