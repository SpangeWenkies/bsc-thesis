import numpy as np
from Plot import Plot
from WhiteNoise import WhiteNoiseSim

# First simulate time series


def GARCHSim(iT, vGARCHParams, iP, vDistrParams, sDistrName, sPlot):
    """
    Purpose:
        Simulate GARCH(p,q)

    Inputs:
        iT              sample size
        vGARCHParams    GARCH parameters: dOmega, vAlpha, vBeta
        iP              length vAlpha
        vDistrParams    distributional params
        sDistrName      distribution name
        sPlot           plot type: 'line' or 'hist'

    Return value:
        vY              realised time series

    Output:
        Plot realisations process

    """
    dOmega = vGARCHParams[0]
    vAlpha = vGARCHParams[1:iP + 1]
    vBeta = vGARCHParams[iP + 1:]

    iQ = len(vBeta)
    iR = max(iP, iQ)

    vEps = WhiteNoiseSim(iT + iR, vDistrParams, sDistrName, False)

    vSig2 = np.zeros(iT + iR)
    dSig20 = dOmega / (1 - np.sum(vAlpha) - np.sum(vBeta))
    vSig2[0:iR] = np.repeat(dSig20, iR)

    vY = np.zeros(iT + iR)
    dY0 = 0
    vY[0:iR] = np.repeat(dY0, iR)

    for t in range(iR, iT):
        vSig2[t] = dOmega + vAlpha @ vY[t - iP:t][::-1] ** 2 + vBeta @ vSig2[t - iQ:t][::-1]
        vY[t] = vEps[t] * np.sqrt(vSig2[t])

    vY = vY[iR:]

    sTitle = "GARCH(%d, %d)" % (iP, iQ)
    if (sPlot == 'line'):
        Plot(vY, sTitle, True)
    elif (sPlot == 'hist'):
        Plot(vY, sTitle, False)
    return vY


