# POMES

(PO)wer (MES)sungen: Power measurements in a system and using AI to predict
its state/behaviour or lifetime etc.

## Structure

- pompei: models, datasets usw.
- reporter: binary to analyze the log file (CSV) from PPK2 Desktop App
- daemon: application that will run the model and control PPK2

## Workflow

The project has 3 modules, indicating 3 things this project does. First, user
generates a model and output the model weights. Then the daemon will take the
model and the weights and execute it in an embedded device or SoC. The reporter
will take the PPK2 log file and output accumulated statistics about the
particular _Run_.

Each of these are isolated and included as submodules. The pinned submodules
in this parent repo is meant to run with each other without any known issues.
Any major changes in any submodules will be added as a tag with major version
number incremented.

> this repository uses SemVer for tagged versions
