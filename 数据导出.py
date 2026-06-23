import wandb
import pandas as pd

api = wandb.Api()
runA = api.run("/nann2003-fudan-university/calvin_act/runs/axptjzn1")
evalA = api.run("/nann2003-fudan-university/calvin_act/runs/0te7ra8m")
runABC = api.run("/nann2003-fudan-university/calvin_act/runs/xz76ddwy")
evalABC = api.run("/nann2003-fudan-university/calvin_act/runs/jbawb852")

historyA = runA.history()
evalhistoryA = evalA.history()
historyABC = runABC.history()
evalhistoryABC = evalABC.history()

historyA.to_csv("wandb_history_data_A.csv", index=False)
evalhistoryA.to_csv("wandb_eval_history_data_A.csv", index=False)
historyABC.to_csv("wandb_history_data_ABC.csv", index=False)
evalhistoryABC.to_csv("wandb_eval_history_data_ABC.csv", index=False)