import numpy as np
import pandas as pd

INPUT_FILE = "input_linguistic_data.xlsx"
INPUT_SHEET = "Fuzzy_data"
OUTPUT_FILE = "full_reproduction_results.xlsx"

T = 2
ALPHA = 0.85
BETA = 0.92
GAMMA = 2.25
LAMBDA = 0.50

criteria = [f"C{i}" for i in range(1, 7)]


def rank_desc(values):
    arr = np.asarray(values, dtype=float)
    sorted_desc = sorted(arr, reverse=True)
    return [sorted_desc.index(v) + 1 for v in arr]


def tsf_einstein_weighted_interactive_average(df_alt, criterion, t=2):
    w = df_alt["Expert_weight"].to_numpy(dtype=float)
    m = df_alt[f"{criterion}_m"].to_numpy(dtype=float)
    i = df_alt[f"{criterion}_i"].to_numpy(dtype=float)
    n = df_alt[f"{criterion}_n"].to_numpy(dtype=float)

    A = np.prod((1 + m**t) ** w)
    B = np.prod((1 - m**t) ** w)
    C = np.prod((1 + i**t) ** w)
    D = np.prod((1 - i**t) ** w)
    E = np.prod((1 - m**t - i**t) ** w)
    F = np.prod((1 - m**t - i**t - n**t) ** w)

    m_agg = ((A - B) / (A + B)) ** (1 / t)
    i_agg = ((C - D) / (C + D)) ** (1 / t)
    n_agg = ((2 * (E - F)) / (A + B)) ** (1 / t)
    crisp = abs((m_agg ** t) - (n_agg ** t))

    return m_agg, i_agg, n_agg, crisp


df = pd.read_excel(INPUT_FILE, sheet_name=INPUT_SHEET)

required_cols = ["Expert", "Expert_weight", "Alternative"]
for crit in criteria:
    required_cols.extend([f"{crit}_m", f"{crit}_i", f"{crit}_n"])

missing_cols = [c for c in required_cols if c not in df.columns]
if missing_cols:
    raise ValueError(f"Missing required columns: {missing_cols}")

alternatives = list(df["Alternative"].dropna().unique())

aggregate_rows = []
for alt in alternatives:
    df_alt = df[df["Alternative"] == alt].copy()
    row = {"Alternative": alt}
    for crit in criteria:
        m_agg, i_agg, n_agg, crisp = tsf_einstein_weighted_interactive_average(df_alt, crit, t=T)
        row[f"{crit}_m"] = m_agg
        row[f"{crit}_i"] = i_agg
        row[f"{crit}_n"] = n_agg
        row[f"{crit}_crisp"] = crisp
    aggregate_rows.append(row)

aggregate_df = pd.DataFrame(aggregate_rows)

decision_df = pd.DataFrame({"Alternative": alternatives})
for crit in criteria:
    decision_df[crit] = aggregate_df[f"{crit}_crisp"].values

print("\n=== CRISP AGGREGATE MATRIX ===")
print(decision_df.round(6))

normalized_df = decision_df.copy()
for crit in criteria:
    normalized_df[crit] = decision_df[crit].astype(float) / decision_df[crit].astype(float).max()

log_df = normalized_df.copy()
for crit in criteria:
    log_df[crit] = np.abs(np.log(normalized_df[crit].astype(float)))

avg_log = log_df[criteria].mean(axis=1)
Si = np.log(avg_log + 1)
sum_log = log_df[criteria].sum(axis=1)

reduced_log_df = pd.DataFrame({"Alternative": alternatives})
distance_df = pd.DataFrame({"Alternative": alternatives})

for crit in criteria:
    reduced_log_df[crit] = np.log(((sum_log - log_df[crit]) / 12) + 1)
    distance_df[crit] = np.abs(Si - reduced_log_df[crit])

Ej = distance_df[criteria].sum(axis=0)
Wj = Ej / Ej.sum()

weighted_df = pd.DataFrame({"Alternative": alternatives})
for crit in criteria:
    weighted_df[crit] = normalized_df[crit] * Wj[crit]

average_solution = weighted_df[criteria].mean(axis=0)

pda_df = pd.DataFrame({"Alternative": alternatives})
nda_df = pd.DataFrame({"Alternative": alternatives})

for crit in criteria:
    pda_df[crit] = (
        np.maximum(0, (weighted_df[crit] - average_solution[crit]) / average_solution[crit])
    ) ** ALPHA

    nda_df[crit] = (
        np.maximum(0, (average_solution[crit] - weighted_df[crit]) / average_solution[crit]) ** BETA
    ) / GAMMA

pda_sum = pda_df[criteria].sum(axis=1)
pda_normal = pda_sum / pda_sum.max()

nda_sum = nda_df[criteria].sum(axis=1)
nda_normal = 1 - (nda_sum / nda_sum.max())

final_score = (LAMBDA * pda_normal) + ((1 - LAMBDA) * nda_normal)
final_rank = rank_desc(final_score)

final_df = pd.DataFrame({
    "Alternative": alternatives,
    "AS": final_score,
    "Rank": final_rank,
}).sort_values("Rank").reset_index(drop=True)

print("\n=== WEIGHTS ===")
print(pd.DataFrame({"Criterion": criteria, "Wj": [Wj[c] for c in criteria]}).round(10))

print("\n=== FINAL RESULTS ===")
print(final_df.round(10))

with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
    aggregate_df.to_excel(writer, sheet_name="Aggregate_All", index=False)
    decision_df.to_excel(writer, sheet_name="Step1_Crisp_Matrix", index=False)
    normalized_df.to_excel(writer, sheet_name="Step2_Normalized", index=False)
    log_df.to_excel(writer, sheet_name="Step3_Log", index=False)
    reduced_log_df.to_excel(writer, sheet_name="Step4_Reduced_Log", index=False)
    distance_df.to_excel(writer, sheet_name="Step4_Distance", index=False)
    pd.DataFrame({"Criterion": criteria, "Ej": [Ej[c] for c in criteria]}).to_excel(
        writer, sheet_name="Step5_Ej", index=False
    )
    pd.DataFrame({"Criterion": criteria, "Wj": [Wj[c] for c in criteria]}).to_excel(
        writer, sheet_name="Step6_Wj", index=False
    )
    weighted_df.to_excel(writer, sheet_name="Step7_Weighted", index=False)
    pd.DataFrame({"Criterion": criteria, "Average_Solution": [average_solution[c] for c in criteria]}).to_excel(
        writer, sheet_name="Step8_Average", index=False
    )
    pda_df.to_excel(writer, sheet_name="Step9a_PDA", index=False)
    nda_df.to_excel(writer, sheet_name="Step9b_NDA", index=False)
    final_df.to_excel(writer, sheet_name="Final_Result", index=False)

print(f"\nAll results exported to: {OUTPUT_FILE}")