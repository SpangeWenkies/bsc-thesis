import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from GarchSim import GARCHSim
from Plot import Plot
from arch.univariate import ZeroMean
from arch.univariate import GARCH
from arch.univariate import Normal
from arch.univariate import StudentsT
import scipy.optimize as opt
from utils import cslScorefunction
import datetime

def mainv3():
    # Cleaning
    plt.close('all')



    # Magic numbers
    iT = 2500
    sPlot = 'line'
    iSeed = 1234
    dOmega = np.array([0.1])
    vAlpha = np.array([0.1])  # np.array([0.1]) #np.array([0.05, 0.1])
    vBeta = np.array([0.6])
    vGARCHParams = np.hstack((dOmega, vAlpha, vBeta))
    iP = len(vAlpha)

    weightFuncEnd = 4.5 * 3.14  # higher means more dist switches and less gradual change in weights
    x1 = np.linspace(0, weightFuncEnd, iT)
    vW = 0.5 * np.sin(x1) + 0.5
    # vWones = np.ones(iT)

    # Set seed
    np.random.seed(iSeed)

    # White noise
    # WhiteNoiseSim(iT,vDistrParams,sDistrName,sPlot)

    # GARCH(1,1)
    vY1 = GARCHSim(iT, vGARCHParams, iP, np.array([0]), 'normal', sPlot)
    vY2 = GARCHSim(iT, vGARCHParams, iP, np.array([6]), 't', sPlot)

    # Mixture
    vY = np.zeros(iT)
    for t in range(0, iT):
        vY[t] = vW[t]*vY1[t] + (1-vW[t])*vY2[t]

    Plot(vY, "Normal Garch(1,1) + Student-t Garch(1,1) (d=6)", True)

    start = datetime.datetime.now()
    # Now we estimate ML params for Normal Garch(1,1) + Student-t Garch(1,1)

    MlRange = 750
    Tw = 750

    vMlOmegaNormal = np.zeros(MlRange)
    vMlAlphaNormal = np.zeros(MlRange)
    vMlBetaNormal = np.zeros(MlRange)

    vMlNu = np.zeros(MlRange)
    vMlOmegaStudent = np.zeros(MlRange)
    vMlAlphaStudent = np.zeros(MlRange)
    vMlBetaStudent = np.zeros(MlRange)

    f_hat_mixture = np.zeros(Tw)

    forecasts_normal = {}
    forecasts_student = {}


    for t in range(0, MlRange):
        # MLRANGE times ML estimation based on first ... obs

        am_normal = ZeroMean(vY)
        am_normal.distribution = Normal()
        am_normal.volatility = GARCH()
        res_normal = am_normal.fit(first_obs=t+1, last_obs=t+MlRange+1, disp="off")
        f_hat_normal = res_normal.forecast(horizon=1, reindex=False).variance
        fcast_normal = f_hat_normal.iloc[0]
        forecasts_normal[fcast_normal.name] = fcast_normal
        # print("\nDistribution: ", "Normal", "\nParameter estimates (MLE): ", res_normal.params)


        vMlOmegaNormal[t] = res_normal.params[0]
        vMlAlphaNormal[t] = res_normal.params[1]
        vMlBetaNormal[t] = res_normal.params[2]

        am_student = ZeroMean(vY)
        am_student.distribution = StudentsT()
        am_student.volatility = GARCH()
        res_student = am_student.fit(first_obs=t + 1, last_obs=t + MlRange + 1, disp="off")
        f_hat_student = res_student.forecast(horizon=1, reindex=False).variance
        fcast_student = f_hat_student.iloc[0]
        forecasts_student[fcast_student.name] = fcast_student

        vMlNu[t] = res_student.params[3]
        vMlOmegaStudent[t] = res_student.params[0]
        vMlAlphaStudent[t] = res_student.params[1]
        vMlBetaStudent[t] = res_student.params[2]


    # plt.plot(vY[750:1501], color="black")
    # plt.plot(pd.DataFrame(forecasts_normal).T.values, color="blue")
    # plt.plot(pd.DataFrame(forecasts_student).T.values, color="red")
    # plt.show()

    # Check if the forecasts we get are the values needed for f_hat

    # forecasts_normal = pd.DataFrame(forecasts_normal).T.to_numpy()
    # forecasts_student = pd.DataFrame(forecasts_student).T.to_numpy()
    #
    # # Here we create the CSL Score function
    # # Now in utils
    # res[i] = opt.minimize(cslScorefunction, 0.5, args=(vY[MlRange:MlRange+Tw], forecasts_normal, forecasts_student, vMlNu, 10), method="Nelder-Mead", bounds=[[0, 1]])
    # print(res.x)
    #
    # finish = datetime.datetime.now()
    #
    # print(finish-start)

    plt.plot(vY[750:2500], color='blue')
    plt.plot(vW[750:2500], color='black')
    plt.plot(pd.DataFrame(forecasts_normal).T.values, color="blue")
    plt.plot(pd.DataFrame(forecasts_student).T.values, color="red")
    plt.show()



###########################################################
### start main
mainv3()