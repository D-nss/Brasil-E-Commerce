import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from . import config as C
 
plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10})

ORDER = ["Constante (π)", "Logística ingênua", "Logística Ridge (L2)", "Logística Lasso (L1)", "CART",
         "SVM linear + Platt", "SVM linear + isotônica", "Random Forest", "LightGBM"]
COLORS = dict(zip(ORDER, ["#999999", "#BBBBBB", "#4C72B0", "#64B5CD", "#C44E52", "#8172B2", "#B39DDB", "#55A868", "#DD8452"]))

def save_table(df: pd.DataFrame, name: str):
    df.to_csv(C.TAB_DIR / f"{name}.csv", index=False, float_format="%.4f", encoding="utf-8")

def savefig(fig, name):
    fig.savefig(C.FIG_DIR / f"{name}.png")
    plt.close(fig)
