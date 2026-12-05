# First-time run guide (Windows + VS Code)
1. Install Python 3.11 (python.org, tick "Add python.exe to PATH"). In VS Code install the "Python" extension.
2. Unzip wifi_capstone_ml.zip (e.g. D:\wifi_capstone_ml) and extract your UT-HAR zip (e.g. D:\UT_HAR; it must contain data and label folders).
3. VS Code: File > Open Folder > wifi_capstone_ml. Terminal > New Terminal. Run: pip install -r requirements.txt
4. Run the commands in README section 4 in order. Replace <..> by "D:\UT_HAR". Use `--train-frac 0.3` for a quick trial; drop it for real runs.
5. NEVER run --final before the Dec 12 freeze.
