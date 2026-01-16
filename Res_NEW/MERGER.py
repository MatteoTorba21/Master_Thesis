import pandas as pd
import numpy as np


# Path to results
path = '/Users/matteotorba/Library/CloudStorage/OneDrive-PolitecnicodiMilano/0_THESIS/Res_NEW'

# STRESS TYPES LIST
STRESS_TYPES = ['Base',
                'DATE_1','DATE_2','DATE_3','DATE_4','DATE_5', 'DATE_6',
                'AMTZ_PROF_1','AMTZ_PROF_2','AMTZ_PROF_3','AMTZ_PROF_4','AMTZ_PROF_5','AMTZ_PROF_6',
                'BETA_1','BETA_2','BETA_3','BETA_4']

# STRESS_TYPE = 'Base'          # No Stress - Base Case
# STRESS_TYPE = 'DATE_1'        # Stress by selecting the date "2025-03-11"
# STRESS_TYPE = 'DATE_2'        # Stress by selecting the date "2024-12-03"
# STRESS_TYPE = 'DATE_3'        # Stress by selecting the date "2025-03-05"
# STRESS_TYPE = 'DATE_4'        # Stress by selecting the date "2025-03-03"
# STRESS_TYPE = 'DATE_5'        # Stress by selecting the date "2025-02-03"
# STRESS_TYPE = 'DATE_6'        # Stress by selecting the date "2025-01-31"
# STRESS_TYPE = 'AMTZ_PROF_1'   # Stress by modifying the Amortizing profile with a 10% reduction of the average maturity with a 10% reduction on each bucket
# STRESS_TYPE = 'AMTZ_PROF_2'   # Stress by modifying the Amortizing profile with a 20% reduction of the average maturity with a 10% reduction on each bucket
# STRESS_TYPE = 'AMTZ_PROF_3'   # Stress by modifying the Amortizing profile with a 50% reduction of the average maturity with a 10% reduction on each bucket
# STRESS_TYPE = 'AMTZ_PROF_4'   # Stress by modifying the Amortizing profile with a 10% reduction of the average maturity with an increase in the first 5 years buckets
# STRESS_TYPE = 'AMTZ_PROF_5'   # Stress by modifying the Amortizing profile with a 20% reduction of the average maturity with an increase in the first 5 years buckets
# STRESS_TYPE = 'AMTZ_PROF_6'   # Stress by modifying the Amortizing profile with a 50% reduction of the average maturity with an increase in the first 5 years buckets
# STRESS_TYPE = 'BETA_1'        # Stress by modifying the Beta parameter with a 10% reduction
# STRESS_TYPE = 'BETA_2'        # Stress by modifying the Beta parameter with a 20% reduction
# STRESS_TYPE = 'BETA_3'        # Stress by modifying the Beta parameter with a 50% reduction
# STRESS_TYPE = 'BETA_4'        # Stress by modifying the Beta parameter with a 100% reduction

# Model Name
MODEL_NAME = 'ONE4C_P_EV'

# Scenario Names
scenarios = ['Parallel_up',
             'Parallel_down',
             'Flattening',
             'Steepening',
             'Short_rates_up']

# Initialize empty dataframe to store results
EV_results_by_component = pd.DataFrame()

# Set the columns to be equal to: STRESS_TYPE, Scenario, EV_NOTIONAL, EV_INTEREST, EV_IRO, EV_TOTAL, 'DELTA_PERC_EV_NOTIONAL', 'DELTA_PERC_EV_INTEREST', 'DELTA_PERC_EV_IRO', 'DELTA_PERC_EV_TOTAL'
EV_results_by_component = EV_results_by_component.reindex(columns=['STRESS_TYPE', 'Scenario', 'EV_NOTIONAL', 'EV_INTEREST', 'EV_IRO', 'EV_TOTAL', 'DELTA_PERC_EV_NOTIONAL', 'DELTA_PERC_EV_INTEREST', 'DELTA_PERC_EV_IRO', 'DELTA_PERC_EV_TOTAL'])

# iterare over stress types
for STRESS_TYPE in STRESS_TYPES:

    # Analysis Date
    # date="2025-07-31"
    if STRESS_TYPE == 'DATE_1':
        date = "20250311" # "2025-03-11"

    elif STRESS_TYPE == 'DATE_2':
        date = "20241203" # "2024-12-03"

    elif STRESS_TYPE == 'DATE_3':
        date = "20250305"

    elif STRESS_TYPE == 'DATE_4':
        date = "20250303"

    elif STRESS_TYPE == 'DATE_5':
        date = "20250203"

    elif STRESS_TYPE == 'DATE_6':
        date = "20250131"

    else:
        date = "20250731"

    # read the csv file
    df_temp = pd.read_excel(f'{path}/{STRESS_TYPE}/{STRESS_TYPE}_{MODEL_NAME}_{date}.xlsx', sheet_name='Summary')

    # Compute the EV scenario by scenario
    for scenario in scenarios:
        # filter the dataframe for the scenario
        # Take the column PV_Replicating Notional where Scenario == scenario and RateScen == scenario
        # df_scenario = df_temp.loc[:, (df_temp['Scenario'] == scenario) & (df_temp['RateScen'] == scenario)].copy()
        mask1 = (df_temp['Scenario'] == 'Baseline') & (df_temp['RateScen'] == 'Baseline')
        mask2 = (df_temp['Scenario'] == 'Baseline') & (df_temp['RateScen'] == scenario)
        

        df_scenario_baseline = df_temp.loc[mask1, ['PV_Replicating Notional', 'PV_Replicating Interest', 'PV_Replicating IRO', 'PV']].copy()
        df_scenario_r_shocked = df_temp.loc[mask2, ['PV_Replicating Notional', 'PV_Replicating Interest', 'PV_Replicating IRO', 'PV']].copy()

        baseline_EV_Notional = df_scenario_r_shocked['PV_Replicating Notional'].values[0] - df_scenario_baseline['PV_Replicating Notional'].values[0]
        baseline_EV_Interest = df_scenario_r_shocked['PV_Replicating Interest'].values[0] - df_scenario_baseline['PV_Replicating Interest'].values[0]
        baseline_EV_IRO = df_scenario_r_shocked['PV_Replicating IRO'].values[0] - df_scenario_baseline['PV_Replicating IRO'].values[0]
        baseline_EV_Total = df_scenario_r_shocked['PV'].values[0] - df_scenario_baseline['PV'].values[0]

        mask3 = (df_temp['Scenario'] == scenario) & (df_temp['RateScen'] == scenario)
        df_scenario_add_ons = df_temp.loc[mask3, ['Add-On_Replicating Notional + O/N', 'Add-On_Replicating Interest', 'Add-On_Replicating IRO', 'Add-On']].copy()
        EV_Notional = baseline_EV_Notional + df_scenario_add_ons['Add-On_Replicating Notional + O/N'].values[0]
        EV_Interest = baseline_EV_Interest + df_scenario_add_ons['Add-On_Replicating Interest'].values[0]
        EV_IRO = baseline_EV_IRO + df_scenario_add_ons['Add-On_Replicating IRO'].values[0]
        EV_Total = baseline_EV_Total + df_scenario_add_ons['Add-On'].values[0]

        
        try:
            delta_perc_ev_notional = (EV_Notional - EV_results_by_component.loc[(EV_results_by_component['STRESS_TYPE'] == 'Base') & (EV_results_by_component['Scenario'] == scenario), 'EV_NOTIONAL'].values[0]) / EV_results_by_component.loc[(EV_results_by_component['STRESS_TYPE'] == 'Base') & (EV_results_by_component['Scenario'] == scenario), 'EV_NOTIONAL'].values[0] if EV_results_by_component.loc[(EV_results_by_component['STRESS_TYPE'] == 'Base') & (EV_results_by_component['Scenario'] == scenario), 'EV_NOTIONAL'].values[0] != 0 else 0
            delta_perc_ev_interest = (EV_Interest - EV_results_by_component.loc[(EV_results_by_component['STRESS_TYPE'] == 'Base') & (EV_results_by_component['Scenario'] == scenario), 'EV_INTEREST'].values[0]) / EV_results_by_component.loc[(EV_results_by_component['STRESS_TYPE'] == 'Base') & (EV_results_by_component['Scenario'] == scenario), 'EV_INTEREST'].values[0] if EV_results_by_component.loc[(EV_results_by_component['STRESS_TYPE'] == 'Base') & (EV_results_by_component['Scenario'] == scenario), 'EV_INTEREST'].values[0] != 0 else 0
            delta_perc_ev_iro = (EV_IRO - EV_results_by_component.loc[(EV_results_by_component['STRESS_TYPE'] == 'Base') & (EV_results_by_component['Scenario'] == scenario), 'EV_IRO'].values[0]) / EV_results_by_component.loc[(EV_results_by_component['STRESS_TYPE'] == 'Base') & (EV_results_by_component['Scenario'] == scenario), 'EV_IRO'].values[0] if EV_results_by_component.loc[(EV_results_by_component['STRESS_TYPE'] == 'Base') & (EV_results_by_component['Scenario'] == scenario), 'EV_IRO'].values[0] != 0 else 0
            delta_perc_ev_total = (EV_Total - EV_results_by_component.loc[(EV_results_by_component['STRESS_TYPE'] == 'Base') & (EV_results_by_component['Scenario'] == scenario), 'EV_TOTAL'].values[0]) / EV_results_by_component.loc[(EV_results_by_component['STRESS_TYPE'] == 'Base') & (EV_results_by_component['Scenario'] == scenario), 'EV_TOTAL'].values[0] if EV_results_by_component.loc[(EV_results_by_component['STRESS_TYPE'] == 'Base') & (EV_results_by_component['Scenario'] == scenario), 'EV_TOTAL'].values[0] != 0 else 0
        except IndexError:
            delta_perc_ev_notional = 0
            delta_perc_ev_interest = 0
            delta_perc_ev_iro = 0
            delta_perc_ev_total = 0

        # append to the results dataframe
        row = {
            'STRESS_TYPE': STRESS_TYPE,
            'Scenario': scenario,
            'EV_NOTIONAL': EV_Notional,
            'EV_INTEREST': EV_Interest,
            'EV_IRO': EV_IRO,
            'EV_TOTAL': EV_Total,
            'DELTA_PERC_EV_NOTIONAL': delta_perc_ev_notional*100,
            'DELTA_PERC_EV_INTEREST': delta_perc_ev_interest*100,
            'DELTA_PERC_EV_IRO': delta_perc_ev_iro*100,
            'DELTA_PERC_EV_TOTAL': delta_perc_ev_total*100

        }

        EV_results_by_component = pd.concat(
                                                [EV_results_by_component, pd.DataFrame([row])],
                                                ignore_index=True
                                            )
        
# Save the results to an excel file
EV_results_by_component.to_excel(f'{path}/EV_results_by_component_{MODEL_NAME}.xlsx', index=False)