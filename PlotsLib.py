import numpy as np
import pandas as pd
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.ticker import AutoLocator
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
import io
import ast
from PyQt6 import QtCore, QtGui, QtWidgets

from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


def my_fig(fig, ax, fig_width = 4, fig_height = 3, layout_pad = 0.5, grid = True, legend = True, font_name = "DejaVu Sans", font_size = 9, legend_loc = "upper right", bbox_to_anchor_x= 1, bbox_to_anchor_y = 1):
    from IPython import get_ipython
    shell = get_ipython()
    if shell is not None:
        shell.run_line_magic("gui", "qt6")


    for axis in (ax.xaxis, ax.yaxis):
        axis.label.set_fontname(font_name)
        axis.label.set_fontsize(font_size)
        axis.get_offset_text().set_fontname(font_name)
        axis.get_offset_text().set_fontsize(font_size)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontname(font_name)
        label.set_fontsize(font_size)
    ax.title.set_fontsize(font_size)
    fig.set_size_inches(fig_width,fig_height)
    fig.tight_layout(pad=layout_pad)
    if grid:
        ax.grid(True, axis="both")
    if legend:
        ax.legend(loc = legend_loc, bbox_to_anchor = (bbox_to_anchor_x,bbox_to_anchor_y))
    copy_vector_figure(fig=fig)

def create_axes(widget):
    if not hasattr(widget, "FigureCanvas"):  # Create the plotting components only once
        widget.Figure = Figure()  # Create a Matplotlib figure
        widget.FigureCanvas = FigureCanvasQTAgg(widget.Figure)  # Create the Qt canvas
        widget.PlotAxes = widget.Figure.add_subplot(111)  # Create the plotting axes
        plot_layout = widget.layout()  # Get the existing QWidget layout
        if plot_layout is None:
            plot_layout = QtWidgets.QVBoxLayout(widget)  # Create a layout when none exists
        plot_layout.setContentsMargins(0, 0, 0, 0)  # Remove margins around the plot
        plot_layout.addWidget(widget.FigureCanvas)  # Add the canvas to the QWidget
    widget.PlotAxes.clear()  # Clear any previous plot
    widget.Figure.clear()
    widget.PlotAxes = widget.Figure.add_subplot(111)  # Create fresh plotting axes
    return widget.PlotAxes  # Return the Matplotlib axes


 #def copy_vector_figure(fig):  # Copy the figure to the clipboard as editable SVG data
    with io.BytesIO() as buffer:  # Create a temporary binary memory buffer
        with mpl.rc_context({"svg.fonttype": "none"}):  # Preserve figure text as editable text
            fig.savefig(buffer, format="svg", facecolor="white", bbox_inches="tight")  # Save the figure as SVG in memory
        svg_data = buffer.getvalue()  # Read the SVG data from the memory buffer
    mime_data = QtCore.QMimeData()  # Create a clipboard data container
    mime_data.setData("image/svg+xml", QtCore.QByteArray(svg_data))  # Store the SVG data using its MIME type
    QtWidgets.QApplication.clipboard().setMimeData(mime_data)  # Copy the SVG data to the system clipboard
    

def copy_vector_figure(fig):
    canvas = fig.canvas  # Keep the original Qt canvas

    try:
        with io.BytesIO() as buffer:
            with mpl.rc_context({"svg.fonttype": "none"}):
                fig.savefig(
                    buffer,
                    format="svg",
                    facecolor="white",
                    bbox_inches="tight"
                )

            svg_data = buffer.getvalue()

        mime_data = QtCore.QMimeData()
        mime_data.setData(
            "image/svg+xml",
            QtCore.QByteArray(svg_data)
        )

        QtWidgets.QApplication.clipboard().setMimeData(mime_data)
        print("Figure copied as svg")

    finally:
        # Refresh the Qt canvas after SVG export.
        # draw_idle() alone does not resolve this pending-redraw issue.
        canvas.draw()
        

def MyFig(window, fig, ax, show_external=True, use_default = False, figwidth = 4.0, figheight = 3, layoutpad = 0.5, 
          displaylegend = True, legend_loc = "upper right", bbox_to_anchor_x= 1.0, bbox_to_anchor_y = 1.0,
          setgrid = True, fontsize = 9.0, xticksmode = False, ythicksmode = False, xtickrotation = 0, x_scale = "linear", y_scale = "linear"):  # Format either an external or embedded figure


    inputs = QtWidgets.QDialog(window); inputs.setWindowTitle("Figure properties");
    layout = QtWidgets.QFormLayout(inputs);

    fig_width = QtWidgets.QLineEdit(); fig_width.setText(str(figwidth)); fig_width.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter);
    layout.addRow("fig_width:", fig_width)

    fig_height = QtWidgets.QLineEdit(); fig_height.setText(str(figheight)); fig_height.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter);
    layout.addRow("fig_height:", fig_height)

    layout_pad = QtWidgets.QLineEdit(); layout_pad.setText(str(layoutpad)); layout_pad.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
    layout.addRow("layout pad:", layout_pad)

    display_legend = QtWidgets.QCheckBox(window); display_legend.setChecked(displaylegend)
    layout.addRow("legend:", display_legend)


    grid = QtWidgets.QCheckBox(window); grid.setChecked(setgrid)
    layout.addRow("grid:", grid)

    legend_location = QtWidgets.QLineEdit(); legend_location.setText(legend_loc); legend_location.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
    layout.addRow("legend location:", legend_location)

    x_bbox_to_achore =  QtWidgets.QLineEdit(); x_bbox_to_achore.setText(str(bbox_to_anchor_x)); x_bbox_to_achore.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
    layout.addRow("x_bbox_to_achore:", x_bbox_to_achore)

    y_bbox_to_achore =  QtWidgets.QLineEdit(); y_bbox_to_achore.setText(str(bbox_to_anchor_y)); y_bbox_to_achore.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
    layout.addRow("y_bbox_to_achore:", y_bbox_to_achore)

    xticks_mode = QtWidgets.QCheckBox(); xticks_mode.setChecked(xticksmode)
    layout.addRow("Automatic xticks:", xticks_mode)

    xlim = ax.get_xlim()
    xlim_min = QtWidgets.QLineEdit(); xlim_min.setText(str(xlim[0])); xlim_min.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
    layout.addRow("xlim_min:", xlim_min)

    xlim_max = QtWidgets.QLineEdit(); xlim_max.setText(str(xlim[1])); xlim_max.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
    layout.addRow("xlim_max:", xlim_max)

    xscale = QtWidgets.QComboBox(); xscale.addItems(["linear","log","symlog", "logit"]); xscale.setCurrentText(x_scale)
    layout.addRow("xscale:", xscale)

    xticks_original = ax.get_xticks()
    xticks = QtWidgets.QLineEdit(); xticks.setText(str(xticks_original.tolist()));
    layout.addRow("xticks:", xticks)

    xticklabels = ax.get_xticklabels(); xticklabels_original = []
    for item in xticklabels: xticklabels_original.append(item.get_text());
    xtick_labels = QtWidgets.QLineEdit(); xtick_labels.setText(str(xticklabels_original))
    layout.addRow("xtick_labels:", xtick_labels)

    xtick_length = QtWidgets.QLineEdit(); xtick_length.setText("10"); xtick_length.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
    layout.addRow("xtick_length:", xtick_length)   

    xtick_rotation = QtWidgets.QLineEdit(); xtick_rotation.setText(str(xtickrotation)); xtick_rotation.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
    layout.addRow("xtick_rotation:", xtick_rotation)

    yticks_mode = QtWidgets.QCheckBox(); yticks_mode.setChecked(ythicksmode)
    layout.addRow("Automatic yticks:", yticks_mode)

    ylim = ax.get_ylim()
    ylim_min = QtWidgets.QLineEdit(); ylim_min.setText(str(ylim[0])); ylim_min.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
    layout.addRow("ylim_min:", ylim_min)

    ylim_max = QtWidgets.QLineEdit(); ylim_max.setText(str(ylim[1])); ylim_max.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
    layout.addRow("ylim_max:", ylim_max)

    yscale = QtWidgets.QComboBox(); yscale.addItems(["linear","log","symlog", "logit"]); yscale.setCurrentText(y_scale)
    layout.addRow("yscale:", yscale)

    yticks_original = ax.get_yticks()
    yticks = QtWidgets.QLineEdit(); yticks.setText(str(yticks_original.tolist()));
    layout.addRow("yticks:", yticks)

    yticklabels = ax.get_yticklabels(); y_tick_labels = []
    for item in yticklabels: y_tick_labels.append(item.get_text())
    ytick_labels = QtWidgets.QLineEdit(); ytick_labels.setText(str(y_tick_labels))
    layout.addRow("ytick_labels:", ytick_labels)

    font_name = QtWidgets.QComboBox();  font_name.addItems(['DejaVu Sans', 'Calibri', 'Arial', 'Arial Rounded MT Bold', 'Arabic Typesetting' ,'Cambria', 'Century']); font_name.setCurrentText("DejaVu Sans")
    layout.addRow("font name:", font_name)

    font_size = QtWidgets.QLineEdit(); font_size.setText(str(fontsize)); font_size.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter);
    layout.addRow("Font size:", font_size)

    xlabel = QtWidgets.QLineEdit(); xlabel.setText(ax.get_xlabel()); xlabel.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter);
    layout.addRow("xlabel:", xlabel)

    ylabel = QtWidgets.QLineEdit(); ylabel.setText(ax.get_ylabel()); ylabel.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter);
    layout.addRow("ylabel:", ylabel)

    title = QtWidgets.QLineEdit(); title.setText(ax.get_title()); title.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter);
    layout.addRow("title:", title)


    def parse_ticks(text):
        import re
        match = re.fullmatch(r"np\.(arange|linspace)\(\s*([^()]*)\)\s*(?:\+\s*(\d+))?", text.strip())
        if match:
            arguments = ast.literal_eval("[" + match.group(2) + "]")
            function = {"arange": np.arange, "linspace": np.linspace}[match.group(1)]
            values = function(*arguments) + int(match.group(3) or 0)
        else:
            values = ast.literal_eval(text)
        return np.asarray(values, dtype=float).reshape(-1)

    xticklabels_original = [label.get_text() for label in ax.get_xticklabels()]
    yticklabels_original = [label.get_text() for label in ax.get_yticklabels()]
    def apply_settings():
        try:
            selected_font = font_name.currentText()
            selected_size = float(font_size.text())
            canvas = fig.canvas
            if show_external:
                fig.set_size_inches(float(fig_width.text()) ,float(fig_height.text()))
            else:
                ratio = canvas.device_pixel_ratio
                width = canvas.width()*ratio/fig.dpi
                height = canvas.height() * ratio/fig.dpi
            fig.tight_layout(pad = float(layout_pad.text()))
            canvas.draw()
            canvas.update()
            
            ax.set_xscale(xscale.currentText())
            ax.set_yscale(yscale.currentText())
            ax.set_xlabel(xlabel.text())
            ax.set_ylabel(ylabel.text())

            if not xticks_mode.isChecked():
                xticks_vals = parse_ticks(xticks.text())
                xticklabels_val = ast.literal_eval(xtick_labels.text())
                ax.set_xticks(xticks_vals, labels=xticklabels_val,rotation=int(xtick_rotation.text()))
            else:
                xticklabels = np.array(xticklabels_original)
                xticks_vals = np.arange(len(xticklabels))
                max_disp = int(float(xtick_length.text()))
                n = len(xticklabels)
                idx = np.round(np.linspace(0, n-1, min(n, max_disp))).astype(int)
                ax.set_xticks(xticks_vals[idx], labels=xticklabels[idx],rotation=int(xtick_rotation.text()))
                

            if not yticks_mode.isChecked():
                yticks_vals = parse_ticks(yticks.text())
                ax.set_yticks(yticks_vals, labels = ast.literal_eval(ytick_labels.text()))

            ax.set_xlim(float(xlim_min.text()), float(xlim_max.text()))
            ax.set_ylim(float(ylim_min.text()), float(ylim_max.text()))

            ax.set_title(title.text(), fontname=selected_font, fontsize=selected_size)
            ax.tick_params(axis="both", labelsize=selected_size)
            for axis in (ax.xaxis, ax.yaxis):
                axis.label.set_fontname(selected_font)
                axis.label.set_fontsize(selected_size)
                axis.get_offset_text().set_fontname(selected_font)
                axis.get_offset_text().set_fontsize(selected_size)
            for label in ax.get_xticklabels() + ax.get_yticklabels():
                label.set_fontname(selected_font)
                label.set_fontsize(selected_size)
            if grid.isChecked():
                ax.grid(True, alpha=0.25)
            else:
                ax.grid(False)
            if display_legend.isChecked():
                handles, labels = ax.get_legend_handles_labels()
                if handles:
                    x_bbox = float(x_bbox_to_achore.text()); y_bbox = float(y_bbox_to_achore.text())
                    ax.legend(loc = legend_location.text(), bbox_to_anchor = (x_bbox,y_bbox), prop={"family": selected_font, "size": selected_size})
            else:
                existing_legend = ax.get_legend()
                if existing_legend is not None:
                    existing_legend.remove()
            fig.tight_layout(pad=float(layout_pad.text()))
            fig.canvas.draw_idle()
            return True
        except (ValueError, TypeError, SyntaxError) as error:
            QtWidgets.QMessageBox.warning(inputs, "Invalid figure settings", str(error))
            return False
    ok_button = QtWidgets.QDialogButtonBox(
        QtWidgets.QDialogButtonBox.StandardButton.Apply |
        QtWidgets.QDialogButtonBox.StandardButton.Ok |
        QtWidgets.QDialogButtonBox.StandardButton.Cancel
    )
    ok_button.button(QtWidgets.QDialogButtonBox.StandardButton.Apply).clicked.connect(apply_settings)
    ok_button.accepted.connect(lambda: inputs.accept() if apply_settings() else None)
    ok_button.rejected.connect(inputs.reject)
    layout.addRow(ok_button)
    if use_default:
        ok_button.clicked

    if not hasattr(fig, "_copy_svg_action"):
        action_class = getattr(QtGui, "QAction", None) or QtWidgets.QAction
        copy_svg_action = action_class("Copy figure — editable SVG", fig.canvas)
        copy_svg_action.triggered.connect(lambda checked=False: copy_vector_figure(fig))
        fig.canvas.addAction(copy_svg_action)
        fig._copy_svg_action = copy_svg_action
    fig.canvas.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.ActionsContextMenu)


    if show_external and not use_default:
        plt.show(block=False)  # Show the figure while the user adjusts its settings
    if use_default:
        if not apply_settings():  # Apply the preset values and stop if validation fails
            return
    elif inputs.exec() != QtWidgets.QDialog.DialogCode.Accepted:
        return  # Stop if the user cancels the dialog
    fig.canvas.draw_idle()  # Refresh the figure after applying the settings
    if show_external:
        plt.show()  # Display the finished figure
 

def adjust_figure(window, checked, figure_number = 1):
    app = QtWidgets.QApplication.instance();
    fig, ax = getattr(app,f"AdjustFigure{figure_number:02d}", None)
    MyFig(window, fig, ax, show_external=False)

def PlotDistResults(DI, variableNames, criterion):

    pvalues = np.asarray( DI["pvals"],dtype=float)
    distNames = list(DI["DistList"].keys())
    bestIndices = np.asarray(DI["BestDistIndex"],dtype=int)

    # Convert variable names to strings.
    variableNames = [str(name) for name in variableNames]
    # Mask unavailable p-values.
    maskedPValues = np.ma.masked_invalid(pvalues)

    fig, ax = plt.subplots(figsize=(12, 6))
    colorMap = plt.cm.summer.copy()
    colorMap.set_bad(color="#D9D9D9")

    # Plot the p-value matrix.
    heatmap = ax.imshow(maskedPValues,cmap=colorMap,vmin=0,vmax=1,aspect="auto",interpolation="nearest",origin="upper")

    # Place a black star at the distribution selected
    # by minimum BIC for each variable.
    for variableIndex, distributionIndex in enumerate(bestIndices):
        if distributionIndex >= 0:
            ax.plot(variableIndex,distributionIndex,marker="*",markersize=11,markerfacecolor="black",markeredgecolor="black",linestyle="none")

    ax.set_xticks(np.arange(len(variableNames))); ax.set_xticklabels(variableNames,rotation=45,horizontalalignment="right"); ax.set_xticks(np.arange(-0.5, len(variableNames), 1),minor=True)
    ax.set_yticks(np.arange(len(distNames))); ax.set_yticklabels(distNames); ax.set_yticks(np.arange(-0.5, len(distNames), 1),minor=True)
    ax.grid(which="minor",color="gray",linewidth=0.4,alpha=0.55)
    ax.tick_params(which="minor",bottom=False,left=False); ax.tick_params(which="major",direction="in",top=True,right=True)
    ax.set_xlabel("Input Features and Response Variable"); ax.set_ylabel("Candidate Distributions")

    if criterion == "p-value":
        ax.set_title("Goodness-of-Fit Landscape ""(★ denotes Selected Winner via p-value)")
    else:
        ax.set_title("Goodness-of-Fit Landscape ""(★ denotes Selected Winner via BIC)")

    # Add the p-value color bar.
    colorBar = fig.colorbar(heatmap,ax=ax,pad=0.015); colorBar.set_label("p-value"); colorBar.set_ticks(np.linspace(0, 1, 11))

    # Adjust spacing.
    fig.tight_layout()
    # Display the figure without blocking the application.
    plt.show(block=False)

    fig.tight_layout(); fig.canvas.draw(); plt.show(block=False)
    MyFig(None, fig, ax, show_external=True)

    # Attempt to bring the figure window forward.
    try:
        figureWindow = fig.canvas.manager.window; figureWindow.show(); figureWindow.raise_(); figureWindow.activateWindow()
    except Exception:
        # This is unnecessary for non-Qt Matplotlib backends.
        pass
    # Preserve the figure in the application.
    return fig