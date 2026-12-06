from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "archive"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"

SEED = 42

SUBSET_STATE = "RJ"
SUBSET_YEAR = 2018
VAL_FRAC, TEST_FRAC = 0.15, 0.15

C_FN = 5.0
C_FP = 1.0
C_VP = 1.0
C_VN = 0.0
# Limiar otimo de Bayes para estes custos (0,20)
TAU_STAR = (C_FP - C_VN) / ((C_FP - C_VN) + (C_FN - C_VP))
TAU_NAIVE = 0.5

CONSTANT = "Constante (π)"
NAIVE = "Logística ingênua"
RIDGE = "Logística Ridge (L2)"
LASSO = "Logística Lasso (L1)"

N_BOOT = 1000

BR_LAT = (-33.75, 5.27)
BR_LNG = (-73.99, -34.79)

# Nao mude a ordem das colunas: a amostragem de atributos do RF e a ordem de otimizacao do liblinear dependem dela
NUM_SKEWED = ["price_total", "freight_total", "weight_total_g", "volume_total_cm3"]
NUM_PLAIN = [
    "n_items", "n_sellers", "distance_km", "promised_days",
    "posting_window_days", "carrier_slack_days",
    "purchase_hour", "purchase_day",
    "customer_lat", "customer_lng", "seller_lat", "seller_lng",
]
ORDINAL = ["n_installments"]
CATEGORICAL = ["payment_type", "seller_state", "product_category", "purchase_month", "purchase_weekday"]
NUMERIC = NUM_SKEWED + NUM_PLAIN + ORDINAL
FEATURES = NUMERIC + CATEGORICAL
TARGET = "late"

FEATURE_LABELS = {
    "price_total": "Preço total (R$)",
    "freight_total": "Frete total (R$)",
    "n_items": "Nº de itens",
    "n_sellers": "Nº de vendedores",
    "weight_total_g": "Peso total (g)",
    "volume_total_cm3": "Volume total (cm³)",
    "distance_km": "Distância vendedor–cliente (km)",
    "promised_days": "Prazo prometido (dias)",
    "n_installments": "Nº de parcelas",
    "payment_type": "Forma de pagamento",
    "seller_state": "UF do vendedor",
    "product_category": "Categoria do produto",
    "purchase_month": "Mês da compra",
    "purchase_weekday": "Dia da semana",
    "posting_window_days": "Janela de postagem (dias)",
    "carrier_slack_days": "Folga da transportadora (dias)",
    "purchase_hour": "Hora da compra",
    "purchase_day": "Dia do mês da compra",
    "customer_lat": "Latitude do cliente",
    "customer_lng": "Longitude do cliente",
    "seller_lat": "Latitude do vendedor",
    "seller_lng": "Longitude do vendedor",
}
