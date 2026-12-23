# Snailfit — an open automatic tool for measuring biophysical parameters from electrophysiological recordings.
<p align="center">
<img align = "center" src="https://github.com/asenicos/snailfit/blob/dc58641c8dd34f2dac9e4b0add6f38e6828239ef/snailfit_logo.jpg">
<p>
Snailfit is an open Python 3-written neuroinformatic tool with optional PySide6/Qt graphic user interface for automatic calculation of electrophysiological signatures from recordings.

## Keywords
electrophysiology, neuroinformatic tool, spike detection, passive membrane properties, spikes’ kinetic.

## Current status
Snailfit is uploaded to GitHub for community review, not published yet.

## Installation
If you don't planning to deploy a Python environment, but want to run a program, use executable files for SnailFit ver. 1.0 for Win10 x64, Linux and MacOS (appears later) from <a href=https://github.com/asenicos/snailfit/releases/tag/SnailFit>release</a> (links at the right side of the window).

To run the code, you need Python 3 installed in your system (we wrote and tested tool in Python 3.8 and 3.14). If you do not have Python on your PC, we recommend downloading and installing the Miniconda package:

 `install miniconda`

Additional installation of PySide6/Qt package is needed for GUI, type in prompt shell:

 `pip3 install pyside6`
 
Snailfit have dependencies on the PyABF, SciPy, NumPy, and Matplotlib libraries for correct functioning, so you will need to install them:

 `pip3 install matplotlib scipy pyabf numpy`

## Usage
After successful run you have options to load electrophysiological recordings from ABF or CSV file. Then choose the voltage and optionally current channels, press "Apply channels". Check the "Options" — set the correct coefficients of voltage and current channels, name the cell and conditions you analyze. Additional parameters are availilable for fine tuning to parameters of your preparation. If you have current channel in your recording, you can set markers for calculating Rin, C and Tau from hyperpolarizing step ("Apply markers"). Then press "Detect APs" - use it again if you change any options for update. Voltage trace(s) will be shown with red dots marked detected APs. 

![ap_first_window](https://github.com/asenicos/snailfit/blob/c81397afe3ea657bb39fd70e8897e8ed3ae28b71/snailfit_gui.png)
_Traces and detected APs from example data file._

Then you go to "AP Browser" tab to check if the parameters of detected spikes are calculated correctly (changes to algorhitm are possible in Options, after changes press "Detect APs" again). 
![ap_browser](https://github.com/asenicos/snailfit/blob/c81397afe3ea657bb39fd70e8897e8ed3ae28b71/snailfit_ap_browser.png)
_Example window of AP Browser_

In "Passive Properties" tab, if you have current channel and markers are set correctly, you can calculate Tau for you hyperpolarizing step by exponential fit (Rin calculated from steady-state region). 
![passive](https://github.com/asenicos/snailfit/blob/563900bc15ac6718282d0783d8353c7af4672ad5/snailfit_passive.png)
_Example window of Passive Properties_

All the way there are options to save figures for current results, and finally, if you are satisfied with results, save final table with "Save CSV" button.

## Analysis
For further analysis here are R scripts uploaded, they reading final CSV table and analyze it.

![snail](https://github.com/asenicos/snailfit/blob/d09d74e1aec6b405a88a162c43a9e49b9ccfbd69/fig2.png)
_Example of analysis of snail **_Helix lucorum_** giant neurons_

![rats](https://github.com/asenicos/snailfit/blob/d09d74e1aec6b405a88a162c43a9e49b9ccfbd69/fig3.png)
_Example of analysis of rats' neurons_

![cardio](https://github.com/asenicos/snailfit/blob/d09d74e1aec6b405a88a162c43a9e49b9ccfbd69/fig5.png)
_Example of analysis of mice cardiomyocytes APs by Snailfit alone_

![dros](https://github.com/asenicos/snailfit/blob/d09d74e1aec6b405a88a162c43a9e49b9ccfbd69/fig6.png)
_Example of analysis of Drosophila extracellular recordings of sensory neurons APs by Snailfit alone_

![multiparameter](https://github.com/asenicos/snailfit/blob/c3e497a623b5eb3bbce0b8129e644a15e781360b/multiparameter.png)
_Example of R script multiparameter analysis (9 of 60 parameters shown for groups split by condition)_

## File repository
**https://doi.org/10.5281/zenodo.25454257**
