import numpy as np
from scipy.integrate import quad
from scipy.special import gamma

def ScoreIndicator(list_of_nums, single_y, left_tail):

    indicator = np.array([1 if single_y < np.percentile(list_of_nums, left_tail) else 0])

    return indicator

def logScoreNormal(y, fcast_var_normal):
    # y is the value of vY at time t
    # fcast_var_normal is the forecast of sig2 at time_t, based of time t-1

    score = -0.5 * (np.log(2 * np.pi) + np.log(fcast_var_normal) + (y ** 2) / fcast_var_normal)

    return score

def logScoreStudent(y, fcast_var_student, estim_nu):

    score = np.log((gamma(0.5 * (estim_nu + 1))) - 0.5 * (np.sqrt((np.pi * (estim_nu - 2))) - gamma(0.5 * estim_nu))) \
            - 0.5 * np.log(fcast_var_student) \
            - (0.5 * (estim_nu + 1)) * np.log(1 + ((y ** 2) / (fcast_var_student * (estim_nu - 2))))


    return score


def pdfCondNormal(y, fcast_var_normal):

    pdf = (fcast_var_normal * 2 * np.pi) ** (-0.5) * np.exp(-0.5 * y ** 2 / fcast_var_normal)

    return pdf


def pdfCondStudent(y, fcast_var_student, estim_nu):

    pdf = gamma(0.5 * (estim_nu + 1)) / (np.sqrt((estim_nu - 2) * np.pi) * gamma(0.5 * estim_nu)) * (1 / np.sqrt(fcast_var_student)) \
          * (1 + (y ** 2) / ((estim_nu - 2) * fcast_var_student)) ** (-0.5 * (estim_nu + 1))

    return pdf

def cslScorefunction(weight, vY_subset, forecasts_normal, forecasts_student, mlNu, quantile):
    # vY filled in here is not the whole dataset vY
    # tau affects window size

    cslScoreNormal = np.zeros(len(vY_subset))
    cslScoreStudent = np.zeros(len(vY_subset))

    # find right range here
    for t in range(0, len(vY_subset)):
        # y is a single realization
        y = vY_subset[t]


        fcast_var_normal = forecasts_normal[t]
        fcast_var_student = forecasts_student[t]

        cdf_normal, cdf_normal_error = quad(pdfCondNormal, np.percentile(vY_subset, quantile), np.inf, args=fcast_var_normal)
        cdf_student, cdf_student_error = quad(pdfCondStudent, np.percentile(vY_subset, quantile), np.inf, args=(fcast_var_student, mlNu[t]))

        # cslScoreNormal[t] = weight * (ScoreIndicator(vY_subset, y, quantile) * logScoreNormal(y, fcast_var_normal)
        #                            + (1 - ScoreIndicator(vY_subset, y, quantile)) * np.log(cdf_normal))
        # cslScoreStudent[t] = (1 - weight) * (ScoreIndicator(vY_subset, y, quantile) * logScoreStudent(y, fcast_var_student, mlNu[t])
        #                             + (1 - ScoreIndicator(vY_subset, y, quantile)) * np.log(cdf_student))

        cslScoreNormal[t] = weight * (ScoreIndicator(vY_subset, y, quantile) * pdfCondNormal(y, fcast_var_normal)
                                      + (1 - ScoreIndicator(vY_subset, y, quantile)) * cdf_normal)
        cslScoreStudent[t] = (1 - weight) * (
                    ScoreIndicator(vY_subset, y, quantile) * pdfCondStudent(y, fcast_var_student, mlNu[t])
                    + (1 - ScoreIndicator(vY_subset, y, quantile)) * cdf_student)

    cslScoreTotal = np.sum(np.log(cslScoreNormal + cslScoreStudent))

    return -cslScoreTotal

# weight1 = 0.4
# vY_subset1 = np.array([-0.1, 0.3, 0.4, -0.3, -0.35, -1, 1.2, 0.2, -0.8, 0.4])
# forecasts_normal1 = np.array([0.111, 0.2, 0.478, 0.34, 0.354, 0.5, 0.7, 0.11, 0.81, 0.14])
# forecasts_student1 = np.array([0.111, 0.2, 0.478, 0.34, 0.354, 0.5, 0.7, 0.11, 0.81, 0.14])
# estim_nu1 = 6.7
# quantile1 = 25
#
# print(cslScorefunction(weight1, vY_subset1, forecasts_normal1, forecasts_student1, estim_nu1, quantile1))