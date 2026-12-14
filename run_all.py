import subprocess, sys
for s in ["src/01_load_and_clean.py", "src/02_sql_analysis.py", "src/03_model.py"]:
    print(f"\n######## {s}"); subprocess.run([sys.executable, s], check=True)
