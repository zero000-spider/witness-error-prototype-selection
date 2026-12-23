import argparse
from pathlib import Path
import pandas as pd
from benchmark import summarize

parser = argparse.ArgumentParser(description="Combine and summarize the fixed-capacity comparisons.")
parser.add_argument("results", type=Path)
args = parser.parse_args()
folder = args.results
combined = pd.concat([pd.read_csv(folder / "per_seed.csv"),
                      pd.read_csv(folder / "spfixedis.csv")], ignore_index=True)
assert len(combined) == 40
combined.to_csv(folder / "all_per_seed.csv", index=False, lineterminator="\n")
summarize(folder / "all_per_seed.csv", folder)
