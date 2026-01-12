import numpy as np
import scipy.optimize as opt
import scipy.special

def AvgNLnLGARCHNormal(vGARCHParams, iP, vY):
    """
    Purpose:
        Compute negative average loglikelihood of GARCH(p,q) [normal]

    Inputs:
        vGARCHParams    GARCH parameters: dOmega, vAlpha, vBeta
        iP              length vAlpha
        vY              data

    Return value:
        dNALL           negative average loglikelihood
    """

    dOmega = vGARCHParams[0]
    vAlpha = vGARCHParams[1:iP + 1]
    vBeta = vGARCHParams[iP + 1:]

    iT = len(vY)
    iQ = len(vBeta)
    iR = max(iP, iQ)

    vSig2 = np.zeros(iT + 1)
    dSig20 = dOmega / (1 - np.sum(vAlpha) - np.sum(vBeta))
    vSig2[0:iR] = np.repeat(dSig20, iR)
    for t in range(iR, iT + 1):
        vSig2[t] = dOmega + vAlpha @ vY[t - iP:t][::-1] ** 2 + vBeta @ vSig2[t - iQ:t][::-1]

    vLL = -0.5 * (np.log(2 * np.pi) + np.log(vSig2[0:-1]) + (vY ** 2) / vSig2[0:-1])

    dALL = np.mean(vLL, axis=0)

    return -dALL

def AvgNLnLGARCHStudent(vGARCHParams, iP, vY):
    """
    Purpose:
        Compute negative average loglikelihood of GARCH(p,q) [normal]

    Inputs:
        vGARCHParams    GARCH parameters: dOmega, vAlpha, vBeta
        iP              length vAlpha
        vY              data

    Return value:
        dNALL           negative average loglikelihood
    """

    vNu = vGARCHParams[0]
    dOmega = vGARCHParams[1]
    vAlpha = vGARCHParams[2:iP + 2]
    vBeta = vGARCHParams[iP + 2:]

    iT = len(vY)
    iQ = len(vBeta)
    iR = max(iP, iQ)

    vSig2 = np.zeros(iT + 1)
    dSig20 = dOmega / (1 - np.sum(vAlpha) - np.sum(vBeta))
    vSig2[0:iR] = np.repeat(dSig20, iR)
    for t in range(iR, iT + 1):
        vSig2[t] = dOmega + vAlpha @ vY[t - iP:t][::-1] ** 2 + vBeta @ vSig2[t - iQ:t][::-1]


    vLL = (np.log(scipy.special.gamma((vNu + 1) / 2) / (np.sqrt(np.pi * (vNu - 2)) * scipy.special.gamma(vNu / 2)))
           - 0.5 * np.log(vSig2[0:-1]) - 0.5 * (vNu + 1) * np.log(1 + (vY ** 2) / (vSig2[0:-1] * (vNu - 2))))

    dALL = np.mean(vLL, axis=0)

    return -dALL

def AvgNLnLGARCHTrNormal(vGARCHParamsTr, iP, vY):
    """
    Purpose:
        Provide wrapper around AvgNLnLGARCH(), accepting transformed parameters

    Inputs:
        vGARCHParamsTr    transformed parameters, with vGARCHParamsTr=log(vGARCHParams)
        vY                data

    Return value:
        dNALL             negative average loglikelihood
    """

    vGARCHParams = np.copy(vGARCHParamsTr)
    vGARCHParams = np.exp(vGARCHParamsTr)
    return AvgNLnLGARCHNormal(vGARCHParams, iP, vY)

###########################################################
### dLL= AvgNLnLRegrTr(vPTr, vY, mX)
def AvgNLnLGARCHTrStudent(vGARCHParamsTr, iP, vY):
    """
    Purpose:
        Provide wrapper around AvgNLnLGARCH(), accepting transformed parameters

    Inputs:
        vGARCHParamsTr    transformed parameters, with vGARCHParamsTr=log(vGARCHParams)
        vY                data

    Return value:
        dNALL             negative average loglikelihood
    """
    vGARCHParams = np.copy(vGARCHParamsTr)
    vGARCHParams = np.exp(vGARCHParamsTr)
    return AvgNLnLGARCHStudent(vGARCHParams, iP, vY)


def GARCHEstim(vGARCHParams0, iP, vY, distEstim):
    """
    Purpose:
        Estimate GARCH(p,q)

    Inputs:
        vGARCHParams0   initial parameters
        vY              data

    Return value:
        vY              realised time series
    """

    iT = len(vY)

    if distEstim == "normal":
        vGARCHParams0Tr = np.log(vGARCHParams0)
        res = opt.minimize(AvgNLnLGARCHTrNormal, vGARCHParams0Tr, args=(iP, vY), method="BFGS")
    elif distEstim == "t":
        vGARCHParams0Tr = np.log(vGARCHParams0)
        res = opt.minimize(AvgNLnLGARCHTrStudent, vGARCHParams0Tr, args=(iP, vY), method="COBYLA")

    vGARCHParamsStarTr = np.copy(res.x)
    vGARCHParamsStar = np.exp(vGARCHParamsStarTr)

    sMess = res.message

    dLL = -iT * res.fun

    print("\nDistribution: ", distEstim, "\nresults in ", sMess, "\nParameter estimates (MLE): ", vGARCHParamsStar
          , "\nLog-likelihood= ", dLL, ", f-eval= ", res.nfev)

    return vGARCHParamsStar
