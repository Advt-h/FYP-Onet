import os
import subprocess

print("=== FOLDER STRUCTURE ===")
skip = {"venv", "__pycache__", ".git", "node_modules", ".venv"}
for root, dirs, files in os.walk("."):
    dirs[:] = [d for d in dirs if d not in skip]
    depth = root.count(os.sep)
    if depth <= 2:
        print(root)
        for f in files:
            print(f"  {f}")

print("\n=== INSTALLED PACKAGES ===")
subprocess.run(["pip", "freeze"])

for fname in ["roles_skills.csv", "roles_skills_train.csv", "technical_skills.csv"]:
    if os.path.exists(fname):
        print(f"\n=== {fname} (first 5 lines) ===")
        with open(fname, encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
            for line in lines[:5]:
                print(line.strip())
        print(f"Total lines: {len(lines)}")
    else:
        print(f"\n=== {fname} NOT FOUND in current directory ===")

print("\n=== KEY PACKAGE CHECK ===")
for pkg in ["sentence-transformers", "POT", "spacy"]:
    result = subprocess.run(["pip", "show", pkg], capture_output=True, text=True)
    print(f"\n--- {pkg} ---")
    print(result.stdout if result.stdout else "NOT INSTALLED")