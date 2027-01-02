import xarray as xr
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import stats_tools
import crop_domain
from scipy import stats 
import matplotlib.ticker as ticker
matplotlib.use('Agg')  # use non-interactive backend

def main():
    #test_date = "20050601T1200"
    #test_date = "20050801T1200"
    #test_date = "20050601T0000"
    #test_date = "20050601"
    #test_date = 'Season 2005 JJA'
    #test_date = 'Season 2003 JJA'
    test_date = 'Day 20030815T1200' 
    #model = 'HCLIM'
    #model = 'CNN'
    #model = 'SRGAN_test'
    #model = 'SRGAN_TAS_WSM_SCALETIME_GPUFIX_NSTD0.03_BS50_ERAI'
    #model = 'SRGAN_TAS_WSM_SCALETIMESAVED_GPUFIX_BS50_DLR1E-5_ERAI'
    #model = 'SRGAN_T_WSMT_SCALETIME_BS50_LAMB01_ERAI_pred_2009_v2'
    #model = 'SRGAN_T_WSM_EP100_prelut_vg_adv001_m09_ERAI_2003_ATOS'
    #model = 'SRGAN_T_WSM_EP100_prelut_vg_adv001_m09_ERAI_2003_ARRHENIUS'
    #model = 'SRGAN_T_WSM_EP100_prelut_vg_adv001_m09_v2_ERAI_2003_ARRHENIUS'
    model = 'SRGAN_T_WSM_EP50_prelut_vg_adv001_m09_ERAI_2003_ARRHENIUS'
    #model = 'SRGAN_T_WSM_EP50_prelut_vg_adv001_m09_v2_ERAI_2003_ARRHENIUS'
    #model = 'SRGAN_T_WSM_EP50_prelut_vg_adv001_m09_v3_ERAI_2003_ARRHENIUS'
    #model = 'SRGAN_T_WSM_EP50_prelut_vg_adv001_m09_v4_ERAI_2003_ARRHENIUS'
    #model = 'SRGAN_T_WSM_EP50_prelut_vh_adv001_m09_ERAI_2003_ARRHENIUS'
    #model = 'SRGAN_T_WSM_EP50_prelut_vf_adv001_m09_ERAI_2003_ARRHENIUS'
    #model = 'SRGAN_T_WSM_EP50_prelut_vf_adv001_m09_v2_ERAI_2003_ARRHENIUS'

    basedir, x_file, y_file = get_file(model, test_date)
    print('basedir, x_file, y_file', basedir, x_file, y_file)
    lat_min, lat_max, lon_min, lon_max, outdir_fig, label_def, title_def, var_names = \
        get_parameters(model, test_date)
    if 'HCLIM' in model and '20030815' in test_date:
        var1_flat, var2_flat = get_data_predefined()
    else:
        var1_flat, var2_flat = get_data_by_file(basedir, x_file, y_file, var_names, lat_min, lat_max, lon_min, lon_max, model, test_date)
    plot_scat(var1_flat, var2_flat, model, test_date, label_def, title_def, outdir_fig, var_names)

def get_file(model, test_date):

    basedir = ''
    # for paper
    ##basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsmt_scale_time_stdscaler_gpufix_bs50_ERAI_atos/"
    ##basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsmt_scale_time_stdscaler_gpufix_bs50_ERAI_atos_v2/"
    ##basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsmt_scale_time_stdscaler_gpufix_bs50_ERAI_pred_atos/"

    ##basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsmt_scale_time_save_bs50_val0.1_ERAI_atos/"
    ##basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsmt_scale_time_presaved_bs50_val0.1_ERAI_pred_atos/"

    if 'Season' in test_date and '2003' in test_date:
        basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsm_scale_time_stdscaler_gpufix_lnoise0.1_bs50_2003_ERAI_atos/"
        #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsmt_scale_time_stdscaler_gpufix_bs50_ERAI_atos/"
        x_file = f"predictor_1.nc"
        if 'HCLIM12' in model:
            basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/ARRHENIUS/EPOCH100_tas_wsmto_ERAI_2003_arrhenius/"
            #y_file = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsmt_scale_time_stdscaler_gpufix_bs50_ERAI_atos/predictor_1.nc"
            #y_file = f"predictant_ytest_1.nc"
            y_file = f"predictor_1.nc"
        elif 'HCLIM3' in model:
            y_file = f"predictant_ytest_1.nc"
        elif 'SRGAN' in model:
            y_file = f"predictant_ypred_1.nc"

    elif 'Season' in test_date and '2005' in test_date:
        SM_FILE = "EPOCH100_tas_wsm_lnoise0.1_ECEHis_atos"
        SRGAN_EXP = "EPOCH100_tas_wt_worog_ECEHist_atos"
        #SRGAN_EXP = "EPOCH100_tas_wsmto_ECEHist_arrhenius"

        if 'HCLIM12' in model:
            x_file = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/ECE/{SM_FILE}/predictor_1.nc"
            y_file = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/ECE/{SRGAN_EXP}/predictor_1.nc"
        elif 'HCLIM3' in model:
            x_file = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/ECE/{SM_FILE}/predictor_1.nc"
            y_file = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/ECE/{SRGAN_EXP}/predictant_ytest_1.nc"
        elif 'SRGAN' in model:
            x_file = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/ECE/{SM_FILE}/predictor_1.nc"
            y_file = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/ECE/{SRGAN_EXP}/predictant_ypred_1.nc"

    elif 'Season' in test_date and '2050' in test_date:
        basedir = ''
        SM_FILE = 'EPOCH100_tas_wsm_lnoise0.1_ECEFutMC_atos'
        SRGAN_EXP = 'EPOCH100_tas_wt_worog_ECEFutMC_atos'
        #SRGAN_EXP = 'EPOCH100_tas_wsmto_ECEFutMC_arrhenius'
        if 'HCLIM12' in model:
            x_file = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/ECE/{SM_FILE}/predictor_1.nc"
            y_file = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/ECE/{SRGAN_EXP}/predictor_1.nc"
        elif 'HCLIM3' in model:
            x_file = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/ECE/{SM_FILE}/predictor_1.nc"
            y_file = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/ECE/{SRGAN_EXP}/predictant_ytest_1.nc"
        elif 'SRGAN' in model:
            x_file = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/ECE/{SM_FILE}/predictor_1.nc"
            y_file = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/ECE/{SRGAN_EXP}/predictant_ypred_1.nc"

    elif '20030815' in test_date:
        #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsm_scale_time_presaved_stdscaler_gpufix_lnoise0.1_bs50_ERAI_pred_atos/"
        # paper revision Aug 2026
        if 'HCLIM12' in model:
            basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/cropped/Emulator_HCLIM_Experiment_r1/12km/6hr/"
            x_file = f"mrsol_12km_PDP_6hr_200306010000-200306050600.nc"
            y_file = f"tas_12km_PDP_6hr_200306010000-200306050600.nc"
        elif 'HCLIM3' in model:
            basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/cropped/Emulator_HCLIM_Experiment_r1/3km/6hr/"
            #x_file = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/cropped/Emulator_HCLIM_Experiment_r1/12km/6hr/mrsol_12km_PDP_6hr_200306010000-200306050600.nc"
            x_file = f"mrsol_3km_PDP_6hr_200306010000-200306050600.nc"
            y_file = f"tas_ALP3_3km_PDP_6hr_200306010000-200306050600.nc"
        elif 'SRGAN' in model: #.split():
            # used in submitted manuscript, EPOCH100_tas_wsm_scale_time_presaved_stdscaler_gpufix_lnoise0.1_bs50_ERAI_pred_atos
            #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsm_scale_time_presaved_stdscaler_gpufix_lnoise0.1_bs50_ERAI_pred_atos/"
            #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsmt_bs50_ERAI_pred_paper_r1_atos/"
            #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsmt_bs50_ERAI_pred_paper_r1_v3_atos/"
            #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/ARRHENIUS/EPOCH100_tas_wsmto_ERAI_2003_predonly_arrhenius/"
            #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/ARRHENIUS/EPOCH100_tas_wsmo_tile_lnoise0.1_ERAI_2003_predonly_arrhenius/"
            #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/ARRHENIUS/EPOCH100_tas_wsmo_tile_lnoise0.1_v2_ERAI_2003_predonly_arrhenius/" # OK 2026 Aug 30
            #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/ARRHENIUS/EPOCH100_tas_wsm_prelut_vg_adv001_m09_ERAI_2003_predonly_arrhenius" # 
            #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/ARRHENIUS/EPOCH100_tas_wsm_prelut_vg_adv001_m09_v2_ERAI_2003_predonly_arrhenius" # 
            basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/ARRHENIUS/tas/EPOCH50_tas_wsm_prelut_vf_adv001_m09_ERAI_2003_predonly_arrhenius" # 
            #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/ARRHENIUS/EPOCH50_tas_wsm_prelut_vf_adv001_m09_v2_ERAI_2003_predonly_arrhenius" # 
            #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/ARRHENIUS/tas/EPOCH50_tas_wsm_prelut_vg_adv001_m09_ERAI_2003_predonly_arrhenius" # 
            #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/ARRHENIUS/EPOCH50_tas_wsm_prelut_vg_adv001_m09_v2_ERAI_2003_predonly_arrhenius" # 
            #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/ARRHENIUS/EPOCH50_tas_wsm_prelut_vg_adv001_m09_v3_ERAI_2003_predonly_arrhenius" # 
            #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/ARRHENIUS/tas/EPOCH50_tas_wsm_prelut_vg_adv001_m09_v4_ERAI_2003_predonly_arrhenius" # 
            #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/ATOS/EPOCH100_tas_wsm_prelut_vg_adv001_m09_ERAI_2003_predonly_atos" # 
            #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/ARRHENIUS/EPOCH100_tas_wsm_prelut_vh_adv001_m09_ERAI_2003_predonly_arrhenius" # 
            #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/ARRHENIUS/EPOCH100_tas_wsmo_tile_v2_ERAI_2003_predonly_arrhenius/"
            #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/ARRHENIUS/EPOCH100_tas_wsmo_tile_v3_ERAI_2003_predonly_arrhenius/"
            #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/ARRHENIUS/EPOCH100_tas_wsmo_lnoise0.1_ERAI_2003_predonly_arrhenius/" 
            #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/ARRHENIUS/EPOCH100_tas_wsmo_lnoise0.1_v2_ERAI_2003_predonly_arrhenius/" #OK 2026 Aug 30
            x_file = f"predictor_1.nc"
            y_file = f"predictant_ypred_1.nc"
            #x_file = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/cropped/Emulator_HCLIM_Experiment_r1/12km/6hr/mrsol_12km_PDP_6hr_200306010000-200306050600.nc"

    # other tests
    #basedir = f"/nobackup/rossby27/users/sm_yicwa/PROJECTS/01-PROJ_emulator/01-rampal2021-unet/Emulator_ECEARTH_T_withSM_whus/"
    #tas_ds = xr.open_dataset(basedir+f"03-inference_comp/simple_cnn_prediction_normalized_{test_date}.nc")

    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_mrsol_val0.1_pred_atos/"
    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_with_sm_val0.1_atos/"
    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_mrsol_val0.1_pred_ERAI_atos/"

    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_with_sm_ERAI_corrlamda0_val0.1_atos/"
    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_with_sm_ERAI_corrlamda0_val0.1_pred_atos/"

    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_scale_time_bs50_wsm_ERAI_val0.1_pred_atos/"
    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_scale_time_bs50_wsm_ERAI_val0.1_atos/"

    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsmt_scale_time_bs50_lamb0.1_ERAI_val0.1_atos/"
    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsmt_scale_space_bs50_lamb0.1_ERAI_val0.1_pred_atos/"

    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsmt_scale_time_bs50_lamb0.1_ERAI_val0.1_v1_atos/"
    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsmt_scale_space_bs50_lamb0.1_ERAI_val0.1_v1_pred_atos/"

    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsmt_scale_time_bs50_lamb0.1_ERAI_val0.1_v2_atos/"
    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsmt_scale_space_bs50_lamb0.1_ERAI_val0.1_v2_pred_atos/"
    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsmt_scale_time_bs50_lamb0.1_ERAI_val0.1_v2_pred_atos/"
    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsmt_scale_time_bs50_lamb0.1_ERAI_val0.1_v2_pred_2009_atos/"

    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsmt_scale_time_bs50_lamb0.1_dr0.1_ERAI_val0.1_atos/"
    #basedir1 = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_mrsol_scale_time_val0.1_batch50_lamb0.1_wtm_atos/"

    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsm_scale_time_bs50_val0.1_atos/"
    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsm_scale_time_bs50_val0.1_v2_atos/"
    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsm_scale_time_bs50_ERAI_val0.1_pred_atos/"
    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsm_scale_time_bs50_ERAI_val0.1_pred_v2_atos/"
    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsm_scale_space_bs50_ERAI_val0.1_pred_v2_atos/"

    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_mrsol_wsmt_scale_time_bs50_ERAI_val0.1_pred_atos/"
    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_mrsol_wsmt_scale_space_bs50_ERAI_val0.1_pred_atos/"

    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsm_scale_time_save_bs50_ERAI_val0.1_atos/"
    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsm_scale_time_presaved_bs50_ERAI_val0.1_pred_atos/"

    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsm_scale_time_save_bs50_lambda0.1_ERAI_val0.1_atos/"
    #basedir1 = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsm_scale_time_presaved_bs50_lambda0.1_ERAI_val0.1_pred_atos/"


    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tsm_wsmt_scale_time_save_bs60_val0.1_ERAI_atos/"
    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tsm_wsmt_scale_time_presaved_bs60_val0.1_ERAI_pred_atos/"

    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tsm_wsmt_scale_time_presaved_bs60_lambda0.1_ERAI_pred_atos/"
    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsmt_scale_time_presaved_bs50_lambda0.1_ERAI_pred_atos/"

    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsmt_scale_time_save_bs50_dr0.1_ERAI_atos/"
    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsmt_scale_time_presaved_bs50_dr0.1_ERAI_pred_atos/"

    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsmt_scale_time_save_bs50_lambda0.1_dr0.1_ERAI_atos/"
    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsmt_scale_time_presaved_bs50_lambda0.1_dr0.1_ERAI_pred_atos/"

    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsmt_scale_time_save_bs50_lambda0.1_dr0.2_ERAI_atos/"
    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsmt_scale_time_presaved_bs50_lambda0.1_dr0.2_ERAI_pred_atos/"

    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsmt_scale_time_presaved_bs50_lr1e-3_ERAI_pred_atos/"
    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsmt_scale_time_presaved_bs50_lr1e-5_ERAI_pred_atos/"

    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsm_scale_time_stdscaler_gpufix_dlr1e-5_bs100_2003_ERAI_atos/"
    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsm_scale_time_presaved_stdscaler_gpufix_dlr1e-5_bs50_ERAI_pred_atos/"

    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH50_tas_wsm_scale_time_stdscaler_gpufix_bs50_2003_ERAI_atos/"
    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsm_scale_time_presaved_stdscaler_gpufix_bs50_ERAI_pred_atos/"

    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsm_scale_time_presaved_mnxscaler_gpufix_bs50_ERAI_pred_atos/"

    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsm_scale_time_stdscaler_gpufix_nstd0.03_bs50_2003_ERAI_atos/"
    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsm_scale_time_presaved_stdscaler_gpufix_nstd0.03_bs50_ERAI_pred_atos/"

    #if 'HCLIM12' in model:
    #    #basedir = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsmto_ERAI_2003_arrhenius/"
    #    y_file = f"predictor_1.nc"
    #elif 'HCLIM3' in model:
    #    y_file = f"predictant_ytest_1.nc"
    #elif 'SRGAN' in model:
    #    y_file = f"predictant_ypred_1.nc"
    #x_file = f"predictor_1.nc"

    # CNN
    if 'CNN' in model:
        basedir = f"/nobackup/rossby27/users/sm_yicwa/DATA_shared/Climulator/Emulator_HCLIM_CRM_T_withSM_whus/"
        if 'Season' in test_date and '2003' in test_date:
            #y_file = f"{basedir}simple_cnn_prediction_normalized_normal2009.nc"
            y_file = f"{basedir}simple_cnn_prediction_normalized.nc"
            x_file = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/EPOCH100_tas_wsm_scale_time_stdscaler_gpufix_nstd0.03_bs50_2003_ERAI_atos/predictor_1.nc"
        elif 'Season' in test_date and '2005' in test_date:
            #y_file = f"{basedir}simple_cnn_prediction_normalized_normal2009.nc"
            y_file = f"/nobackup/rossby27/users/sm_yicwa/DATA_shared/Climulator/Emulator_ECEARTH_T_withSM_whus/simple_cnn_prediction_normalized.nc"
            x_file = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/ECE/EPOCH100_tas_wsm_lnoise0.1_ECEHis_atos/predictor_1.nc"
        elif 'Season' in test_date and '2050' in test_date:
            #y_file = f"{basedir}simple_cnn_prediction_normalized_normal2009.nc"
            y_file = f"/nobackup/rossby27/users/sm_yicwa/DATA_shared/Climulator/Emulator_ECEARTH_T_withSM_whus/simple_cnn_prediction_normalized_2050.nc"
            x_file = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/SG/SRGAN_OUT/ECE/EPOCH100_tas_wsm_lnoise0.1_ECEFutMC_atos/predictor_1.nc"
        else:
            #y_file = f"{basedir}simple_cnn_prediction_normalized_20030815T1200.nc"
            #x_file = f"{basedir}training_singleday/JJA2003_20030815T1200_mrsol_whus_time.nc"
            y_file = f"/nobackup/rossby27/users/sm_yicwa/DATA_shared/AIES_revision_aug2026/TAS_pdp_r1/simple_cnn_prediction_normalized_20030815T1200_r1_v2.nc"
            x_file = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/cropped/Emulator_HCLIM_Experiment_r1/12km/6hr/mrsol_12km_PDP_6hr_200306010000-200306050600.nc"
            #y_file = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/cropped/Emulator_HCLIM_Experiment_r1/CNN/simple_cnn_prediction_normalized_20030815T1200_r1_19_steps.nc"
            #x_file = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/cropped/Emulator_HCLIM_Experiment_r1/CNN/mrsol_simple_cnn_prediction_normalized_20030815T1200_r1_19_steps.nc"
            basedir = ''
    #dir_fuxing_org = f'/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/cropped/ICHEC-EC-EARTH/3km/6hr/mrsol/'
    #y_file = f"mrsol_3km_6hr_199501010000-200512311800.nc"
    #y_file = f'training_data_fuxing_ecearth_withSM/combined_12km_6hr_199501010000-200512311800_withmrsol.nc'
    return basedir, x_file, y_file


def get_parameters(model, test_date):

    if 'SRGAN' in model or 'HCLIM' in model:
        var_names = {'var1':'mrsol', 'var2':'tas'}
    elif 'CNN' in model:
        var_names = {'var1':'mrsol', 'var2':'test'}

    if 'Season' in test_date:
        if 'HCLIM' in model:
            number_def = '(a)'
        elif 'SRGAN' in model:
            number_def = '(b)'
        elif 'CNN' in model:
            number_def = '(c)'
    else:
        if 'HCLIM' in model:
            number_def = '(d)'
        elif 'SRGAN' in model:
            number_def = '(e)'
        elif 'CNN' in model:
            number_def = '(f)'

    outdir_fig = f"/nobackup/rossby26/users/sm_fuxwa/AI/Emilia_Romagna/statistic_figs/scatter/"
    label_def = {'xlabel': "Soil Moisture at Top 1cm (m3/m3)", 'ylabel': "2-m Air Temperature (K)"}
    #title_def = f"{number_def} {model} {var_names['var2']} vs. {var_names['var1']} ({test_date})"
    title_def = f"{number_def} {model}"

    # --- Define the bounding box for Northern Italy ---
    lat_min = 44.0
    lat_max = 45.5
    lon_min = 7.0
    lon_max = 12.0

    return lat_min, lat_max, lon_min, lon_max, outdir_fig, label_def, title_def, var_names


def get_data_predefined():

    #default, wilt, 0.25, 0.5, 0.75, wfc,
    #var2_flat = 308.8893313310637, 309.518309484528, 307.257674357539, 305.96053128505747, 304.98528263858714, 304.43120795097695 
    #var1_flat = 1.4436505505179038, 1.4183043405669469, 1.84877401629906, 2.3317794237727125, 2.900406614128705, 3.4201614482288254

    # Define var2_flat (e.g., Temperature values)
    var2_flat = np.array([
        308.8893313310637, 309.518309484528, 307.257674357539, 
        305.96053128505747, 304.98528263858714, 304.43120795097695
    ])

    # Define var1_flat (e.g., Soil Moisture values)
    var1_flat = np.array([
        1.4436505505179038, 1.4183043405669469, 1.84877401629906, 
        2.3317794237727125, 2.900406614128705, 3.4201614482288254
    ])
 
    return var1_flat, var2_flat


def get_data_by_file(basedir, x_file, y_file, var_names, lat_min, lat_max, lon_min, lon_max, model, test_date):

    # --------------------
    if 'CNN' in model:
        var1_ds = xr.open_dataset(x_file) 
        var2_ds = xr.open_dataset(y_file)
        if '20030815' in test_date:
            var2_ds = var2_ds.isel(time=slice(0, 19))

    #elif 'HCLIM12' in model and 'JJA' in test_date:
    #    var1_ds = xr.open_dataset(basedir + x_file) 
    #    var2_ds = xr.open_dataset(y_file)
    #elif 'HCLIM3' in model and '20030815' in test_date:
    #    var1_ds = xr.open_dataset(x_file) 
    #    var2_ds = xr.open_dataset(basedir + y_file)
    #elif 'SRGAN' in model and '20030815' in test_date:
    #    var1_ds = xr.open_dataset(x_file) 
    #    var2_ds = xr.open_dataset(basedir + y_file)
    else:
        var1_ds = xr.open_dataset(basedir + '/' + x_file) 
        var2_ds = xr.open_dataset(basedir + '/' + y_file)
    print("-1 var2_ds=", var2_ds)
    print("-1 var1_ds=", var1_ds)

    # --- Replace 0 with NaN everywhere in the Dataset ---
    var1_ds = var1_ds.where(var1_ds != 0 and var1_ds < 1e20 )

    # --- regrid variable from coarse to fine resolution ---
    var1_np = var1_ds[var_names['var1']].values
    if var1_ds.sizes != var2_ds.sizes:
        var1_np_refined = stats_tools.upsample_2d_array(var1_np, upscale_factor = 4)
    else:
        var1_np_refined = np.copy(var1_np)

    var1_ds = xr.Dataset(
        data_vars={
            # 1. The main refined data variable
            'mrsol': (('time', 'y', 'x'), var1_np_refined),
            # 2. Add high-resolution 'lon' as a Data Variable
            'lon': (('y', 'x'), var2_ds['lon'].values), 
            # 3. Add high-resolution 'lat' as a Data Variable
            'lat': (('y', 'x'), var2_ds['lat'].values)
        },
        coords={
            # Only 1D grid coordinates remain in the 'coords' dictionary
            'time': var1_ds['time'], 
            'x': var2_ds['x'],           # High-resolution 1D 'x' coordinate
            'y': var2_ds['y'],          # High-resolution 1D 'y' coordinate
        }
    ) 

    print("0 var2_ds=", var2_ds)
    print("0 var1_ds=", var1_ds)

    # --- Mask var2_ds using NaNs from refined var1_ds ---
    # Extract the raw boolean data array from mrsol
    mask_data = var1_ds[var_names['var1']].notnull().values

    # Extract only the 1D coordinates (time, x, y) from the target dataset (tas_ds)
    dimension_coords = {
        dim: var2_ds.coords[dim] 
        for dim in var2_ds[var_names['var2']].dims # 'time', 'y', 'x'
    }

    aligned_mask = xr.DataArray(
        mask_data,
        coords=dimension_coords, # Use ONLY the 1D coordinates for alignment
        dims=var2_ds[var_names['var2']].dims   # Ensure dimensions are named correctly
    )

    # Extract the data variable(s) you want to mask from tas_ds
    var2_only = var2_ds[var_names['var2']].to_dataset() # Create a temporary Dataset with only 'tas'

    # Apply the mask to the temporary dataset (tas_only)
    # This results in a masked data variable 'tas' with 1D coordinates.
    var2_mask_ds = var2_only.where(aligned_mask)

    # Re-attach the original 2D lat/lon Data Variables from tas_ds
    # We use the original tas_ds['lat'] and tas_ds['lon'] DataArrays,
    # which preserve the (y, x) dimensions.
    var2_mask_ds = var2_mask_ds.assign({
        'lat': var2_ds['lat'],
        'lon': var2_ds['lon']
    })

    print("1 var1_ds =", type(var1_ds), np.max(var1_ds[var_names['var1']]), np.min(var1_ds[var_names['var1']]),) # var1_ds[var_names['var1']])
    print("1 var2_ds =", type(var2_ds), np.max(var2_ds[var_names['var2']]), np.min(var2_ds[var_names['var2']]),) # var2_ds[var_names['var2']])

    # --- Crop over a predefined domain ---
    var2_crop_ds = crop_domain.crop_latlon_box(var2_mask_ds, lat_min, lat_max, lon_min, lon_max)
    var1_crop_ds = crop_domain.crop_latlon_box(var1_ds, lat_min, lat_max, lon_min, lon_max)
    print("2 var1_crop_ds =", type(var1_crop_ds), np.max(var1_crop_ds[var_names['var1']]), np.min(var1_crop_ds[var_names['var1']]), ) #var1_crop_ds[var_names['var1']])
    print("2 var2_crop_ds =", type(var2_crop_ds), np.max(var2_crop_ds[var_names['var2']]), np.min(var2_crop_ds[var_names['var2']]), ) #var2_crop_ds[var_names['var2']])

    # Extract tas and mrsol (replace variable names if they are different)
    var2 = var2_crop_ds[var_names['var2']]  # shape: (time, lat, lon) or (lat, lon)
    var1 = var1_crop_ds[var_names['var1']]  # shape: (time, lat, lon) or (lat, lon)

    # Ensure spatial dimensions match
    print('var1 all ', var1.shape, np.max(var1), np.min(var1))
    print('var2 all ', var2.shape, np.max(var2), np.min(var2))
    if 'Season' in test_date:
        season = test_date.split()[-1]
        var1 = var1.where(var1['time'].dt.season == season, drop=True)
        var2 = var2.where(var2['time'].dt.season == season, drop=True)
        if 'CNN' not in model:
            var2, var1 = xr.align(var2, var1, join='inner')

    print('var1 ', var1)
    print('var2 ', var2)
    print('var1 3d', var1.shape, np.max(var1), np.min(var1))
    print('var2 3d', var2.shape, np.max(var2), np.min(var2))
    print('var1 3d time', var1['time'])
    print('var2 3d time', var2['time'])

    # --- Average over space ---
    spatial_dims = [d for d in var2.dims if d not in ["time"]]
    var2 = var2.mean(dim=spatial_dims) #, skipna=True)
    var1 = var1.mean(dim=spatial_dims) #, skipna=True)
    print('spatial_dims', spatial_dims)
    print('var1 ave', var1.shape, np.max(var1), np.min(var1), var1)
    print('var2 ave', var2.shape, np.max(var2), np.min(var2), var2)

    # Flatten the data
    var2_flat = var2.values.flatten()
    var1_flat = var1.values.flatten()
    print('var2_flat:', np.shape(var2_flat), np.max(var2_flat), np.min(var2_flat))
    print('var1_flat:', np.shape(var1_flat), np.max(var1_flat), np.min(var1_flat))

    has_nan = np.isnan(var2_flat).any()
    print("Contains NaN:", has_nan)

    # 2. Count how many NaN values exist
    nan_count = np.isnan(var2_flat).sum()
    print(f"Total NaN count: {nan_count} out of {len(var2_flat)}")

    # 3. Find the exact indices where NaNs are located
    nan_indices = np.where(np.isnan(var2_flat))[0]
    print("NaN timestep indices:", nan_indices)

    return var1_flat, var2_flat

def plot_scat(var1_flat, var2_flat, model, test_date, label_def, title_def, outdir_fig, var_names):

    unit_convert = 0.1 # from kg/m2 to m3/m3
    var1_flat = var1_flat * unit_convert

    # Calculate Pearson correlation and p-value
    r_value, p_value = stats.pearsonr(var1_flat, var2_flat)

    print(f"Pearson Correlation (r): {r_value:.4f}")
    print(f"P-value: {p_value:.4f}")

    # --- Fit line (1st degree polynomial) ---
    slope, intercept = np.polyfit(var1_flat, var2_flat, 1)
    y_fit = slope * var1_flat + intercept
    print(f'slope:{slope}')

    # Fit a 2nd degree polynomial (quadratic)
    # Returns coefficients [a, b, c] for ax^2 + bx + c
    coeffs = np.polyfit(var1_flat, var2_flat, 2)
    a, b, c = coeffs
    #y_fit2 = a * var1_flat * var1_flat + b * var1_flat + c 
    #print(f'a:{a}, b:{b}, c:{c}')
    # If you plot using 'x', your curve will look jagged if data is unsorted
    x_fit2 = np.linspace(var1_flat.min(), var1_flat.max(), len(var1_flat))
    # Use np.poly1d to create a function from the coefficients
    poly_func = np.poly1d(coeffs)
    y_fit2 = poly_func(x_fit2)

    #if 'JJA' in test_date:
    #    n = 907 # 15 Aug 2003, 12 UTC
    #else:
    if 'HCLIM' in model and '20030815' in test_date:
        n = 0 # 15 Aug 2003, 12 UTC
    else:
        n = 0 #len(var1_flat) - 1 # 303 - 1 # 15 Aug 2003, 12 UTC
    # --- Create scatter plot ---
    plt.figure(figsize=(6, 6))
    plt.scatter(var1_flat, var2_flat, alpha=0.3, s=16)
    #plt.xlim(0.7, 3.3)
    print('n, var1_flat[n], var2_flat[n]:', n, var1_flat[n], var2_flat[n])
    plt.scatter(var1_flat[n], var2_flat[n], alpha=1, s=20,color="black")
    plt.plot(var1_flat, y_fit, color="blue", label=f"Fit: y = {slope:.3f}x + {intercept:.2f}")
    plt.plot(x_fit2, y_fit2, color="orange", label=f"Fit: $y = {a:.3f}x^{2} + {b:.3f}x + {c:.2f}$")
    textstr = f'$r = {r_value:.3f}$\n$p = {p_value:.3e}$'
    plt.text(0.7, 0.1, textstr, transform=plt.gca().transAxes,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    plt.legend()
    plt.xlabel(label_def['xlabel'])
    plt.ylabel(label_def['ylabel'])
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)
    plt.gca().xaxis.set_major_locator(ticker.MultipleLocator(0.05))
    plt.title(title_def)
    plt.grid(True)
    plt.tight_layout()
    #plt.show()

    combined_test_date = '_'.join(test_date.split()) if " " in test_date else test_date
    plt.savefig(f"{outdir_fig}/Scatter_{model}_{var_names['var1']}_{var_names['var2']}_{combined_test_date}.png", dpi=300, bbox_inches='tight')


if __name__ == "__main__":
    main()
