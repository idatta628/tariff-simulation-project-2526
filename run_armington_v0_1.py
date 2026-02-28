# ============================================================
# Run script for Armington upgrade (model_v0_1 / agents_v0_1)
#
# 1) Confirms import path
# 2) Initializes the Armington model (domestic vs import + tariff schedule)
# 3) Runs the simulation for T periods
# 4) Extracts model-level time series and agent-level panel data
# 5) Splits agents into Firm vs Consumer tables
# 6) Saves CSV outputs and prints quick previews
# ============================================================

import model_v0_1
print("IMPORTING FROM:", model_v0_1.__file__)

from model_v0_1 import Model

# ------------------------------------------------------------
# 1) Initialize the model (adjust params here)
# ------------------------------------------------------------
m = Model(
    consumer_num=100,
    firm_num_domestic=1,
    firm_num_import=1,
    seed=1,
    # Armington preference params
    theta=0.6,      # domestic preference weight (0..1)
    sigma=4.0,      # elasticity of substitution (>1 typical)
    alpha=0.67,     # utility curvature on composite
    income=100.0,   # per-period income
    # Tariff schedule
    tau_base=0.0,   # baseline tariff
    tau_shock=0.25, # additional tariff during shock window (e.g., 25%)
    shock_start=10, # start period index (inclusive)
    shock_end=30,   # end period index (exclusive)
    # Optional dynamics
    carry_wealth=False,
    carry_firm_cash=False,
)

# ------------------------------------------------------------
# 2) Run the simulation for T time steps (periods)
# ------------------------------------------------------------
T = 50
for t in range(T):
    m.step()

print("Simulation finished.")

# ------------------------------------------------------------
# 3) Get model-level data (one row per time step)
# ------------------------------------------------------------
df_model = m.datacollector.get_model_vars_dataframe()

print("\nModel-level data preview:")
print(df_model.head())

# ------------------------------------------------------------
# 4) Get agent-level data (panel: one row per agent per time step)
# reset_index() converts Step and AgentID from index into columns
# ------------------------------------------------------------
df_agent = m.datacollector.get_agent_vars_dataframe().reset_index()

print("\nAgent columns:")
print(df_agent.columns.tolist())

# ------------------------------------------------------------
# 5) Split the agent panel by agent type
# ------------------------------------------------------------
df_firm = df_agent[df_agent["type"] == "Firm"].copy()
df_cons = df_agent[df_agent["type"] == "Consumer"].copy()

# Keep only the most relevant columns for each type
firm_cols = ["Step", "AgentID", "origin", "firm_price", "firm_profit", "money"]
cons_cols = ["Step", "AgentID", "cons_utility", "last_Cd", "last_Cm", "money"]

# If some columns are missing due to reporter names, comment these out
df_firm = df_firm[firm_cols]
df_cons = df_cons[cons_cols]

# ------------------------------------------------------------
# 6) Save outputs to CSV files
# ------------------------------------------------------------
df_model.to_csv("model_data_v0_1.csv", index=False)
df_firm.to_csv("firm_data_v0_1.csv", index=False)
df_cons.to_csv("consumer_data_v0_1.csv", index=False)

print("\nSaved model_data_v0_1.csv, firm_data_v0_1.csv and consumer_data_v0_1.csv")

# ------------------------------------------------------------
# 7) Quick sanity checks (print previews)
# ------------------------------------------------------------
print("\nFirm preview (first 5 rows):")
print(df_firm.head())

print("\nFirm preview (last 5 rows):")
print(df_firm.tail())

print("\nConsumer preview (first 5 rows):")
print(df_cons.head())

print("\nConsumer preview (last 5 rows):")
print(df_cons.tail())

# ------------------------------------------------------------
# 8) Extra checks (optional): verify sizes
# ------------------------------------------------------------
print("\nRow counts:")
print("Firm rows:", len(df_firm))
print("Consumer rows:", len(df_cons))
