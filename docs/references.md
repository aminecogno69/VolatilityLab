# References and citation

## Cite VolatilityLab

Use "Cite this repository" on [GitHub](https://github.com/aminecogno69/VolatilityLab), which reads
[CITATION.cff](https://github.com/aminecogno69/VolatilityLab/blob/main/CITATION.cff) and gives the reference in APA and
BibTeX. Name the version that you used, because the forecasts can change from one version to the next:

```bibtex
@software{volatilitylab,
  author  = {Boulainine, Amine},
  title   = {VolatilityLab},
  version = {X.Y.Z},
  url     = {https://github.com/aminecogno69/VolatilityLab}
}
```

Cite the authors of the method too, and those of your data. The estimates of the GARCH family come from the
[arch](https://github.com/bashtage/arch) library of Kevin Sheppard and its contributors.

The publications below describe the methods that the library uses, or the limits that its pages quote. A reference here does
not mean that its authors know or approve this project.

## Models of the variance

- **ARCH**. Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation. *Econometrica*, 50(4), 987-1007. [doi](https://doi.org/10.2307/1912773)
- **GARCH**, `GARCHModel`. Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*, 31(3), 307-327. [doi](https://doi.org/10.1016/0304-4076%2886%2990063-1)
- **Student t shocks**, `distribution="t"`. Bollerslev, T. (1987). A conditionally heteroskedastic time series model for speculative prices and rates of return. *Review of Economics and Statistics*, 69(3), 542-547. [doi](https://doi.org/10.2307/1925546)
- **Level of the variance**, `match_variance=True`. Fan, J., Qi, L. and Xiu, D. (2014). Quasi-maximum likelihood estimation of GARCH models with heavy-tailed likelihoods. *Journal of Business & Economic Statistics*, 32(2), 178-191. [doi](https://doi.org/10.1080/07350015.2013.840239)
- **GJR-GARCH**, `GJRGARCHModel`. Glosten, L. R., Jagannathan, R. and Runkle, D. E. (1993). On the relation between the expected value and the volatility of the nominal excess return on stocks. *Journal of Finance*, 48(5), 1779-1801. [doi](https://doi.org/10.1111/j.1540-6261.1993.tb05128.x)
- **EGARCH**, `EGARCHModel`. Nelson, D. B. (1991). Conditional heteroskedasticity in asset returns: a new approach. *Econometrica*, 59(2), 347-370. [doi](https://doi.org/10.2307/2938260)
- **Limits of EGARCH**, its search. Wintenberger, O. (2013). Continuous invertibility and stable QML estimation of the EGARCH(1,1) model. *Scandinavian Journal of Statistics*, 40(4), 846-867. [doi](https://doi.org/10.1111/sjos.12038)
- **APARCH**, `APARCHModel`. Ding, Z., Granger, C. W. J. and Engle, R. F. (1993). A long memory property of stock market returns and a new model. *Journal of Empirical Finance*, 1(1), 83-106. [doi](https://doi.org/10.1016/0927-5398%2893%2990006-D)
- **HAR**, `HARModel`. Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*, 7(2), 174-196. [doi](https://doi.org/10.1093/jjfinec/nbp001)

## Measures of the variance

- **Daily range**, `range_variance`. Parkinson, M. (1980). The extreme value method for estimating the variance of the rate of return. *Journal of Business*, 53(1), 61-65. [doi](https://doi.org/10.1086/296071)
- **Limits of a range**, `range_variance`. Martens, M. and van Dijk, D. (2007). Measuring volatility with the realized range. *Journal of Econometrics*, 138(1), 181-207. [doi](https://doi.org/10.1016/j.jeconom.2006.05.019)
- **Realized variance**, `realized_variance`. Andersen, T. G., Bollerslev, T., Diebold, F. X. and Labys, P. (2003). Modeling and forecasting realized volatility. *Econometrica*, 71(2), 579-625. [doi](https://doi.org/10.1111/1468-0262.00418)
- **Noise of squared returns**, `squared_returns`. Andersen, T. G. and Bollerslev, T. (1998). Answering the skeptics: yes, standard volatility models do provide accurate forecasts. *International Economic Review*, 39(4), 885-905. [doi](https://doi.org/10.2307/2527343)
- **Choice of 5 minutes**, `step="5min"`. Liu, L. Y., Patton, A. J. and Sheppard, K. (2015). Does anything beat 5-minute RV? A comparison of realized measures across multiple asset classes. *Journal of Econometrics*, 187(1), 293-311. [doi](https://doi.org/10.1016/j.jeconom.2015.02.008)

## Machine learning

- **Boosted trees**, `BoostedModel`. Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. *Annals of Statistics*, 29(5), 1189-1232. [doi](https://doi.org/10.1214/aos/1013203451)
- **Boosting a GARCH**, `BoostedModel`. Audrino, F. and Bühlmann, P. (2009). Splines for financial volatility. *Journal of the Royal Statistical Society B*, 71(3), 655-670. [doi](https://doi.org/10.1111/j.1467-9868.2009.00696.x)
- **Evidence in favour**. Christensen, K., Siggaard, M. and Veliyev, B. (2023). A machine learning approach to volatility forecasting. *Journal of Financial Econometrics*, 21(5), 1680-1727. [doi](https://doi.org/10.1093/jjfinec/nbac020)
- **Evidence against**. Branco, R. R., Rubesam, A. and Zevallos, M. (2024). Forecasting realized volatility: does anything beat linear models? *Journal of Empirical Finance*, 78, 101524. [doi](https://doi.org/10.1016/j.jempfin.2024.101524)

## Regimes and breaks

- **Regimes**, `RegimeModel`. Hamilton, J. D. (1989). A new approach to the economic analysis of nonstationary time series and the business cycle. *Econometrica*, 57(2), 357-384. [doi](https://doi.org/10.2307/1912559)
- **Estimation**, `RegimeModel`. Baum, L. E., Petrie, T., Soules, G. and Weiss, N. (1970). A maximization technique occurring in the statistical analysis of probabilistic functions of Markov chains. *Annals of Mathematical Statistics*, 41(1), 164-171. [doi](https://doi.org/10.1214/aoms/1177697196)
- **Regimes with Student t shocks**, `distribution="t"`. Bulla, J. (2011). Hidden Markov models with t components. Increased persistence and other aspects. *Quantitative Finance*, 11(3), 459-475. [doi](https://doi.org/10.1080/14697681003685563)
- **Regimes of daily returns**. Rydén, T., Teräsvirta, T. and Åsbrink, S. (1998). Stylized facts of daily return series and the hidden Markov model. *Journal of Applied Econometrics*, 13(3), 217-244. [Page](https://econpapers.repec.org/RePEc:jae:japmet:v:13:y:1998:i:3:p:217-244)
- **Number of regimes**, limits. Garcia, R. (1998). Asymptotic null distribution of the likelihood ratio test in Markov switching models. *International Economic Review*, 39(3), 763-788. [doi](https://doi.org/10.2307/2527399)
- **Number of regimes**, BIC. Psaradakis, Z. and Spagnolo, N. (2003). On the determination of the number of regimes in Markov-switching autoregressive models. *Journal of Time Series Analysis*, 24(2), 237-252. [doi](https://doi.org/10.1111/1467-9892.00305)
- **Number of regimes**, limits. Pohle, J., Langrock, R., van Beest, F. M. and Schmidt, N. M. (2017). Selecting the number of states in hidden Markov models: pragmatic solutions illustrated using animal movement. *Journal of Agricultural, Biological and Environmental Statistics*, 22(3), 270-293. [doi](https://doi.org/10.1007/s13253-017-0283-8)
- **Ignored breaks**, `BreakModel`. Lamoureux, C. G. and Lastrapes, W. D. (1990). Persistence in variance, structural change, and the GARCH model. *Journal of Business & Economic Statistics*, 8(2), 225-234. [doi](https://doi.org/10.1080/07350015.1990.10509794)
- **Search of the dates**, `BreakModel`. Bai, J. and Perron, P. (2003). Computation and analysis of multiple structural change models. *Journal of Applied Econometrics*, 18(1), 1-22. [doi](https://doi.org/10.1002/jae.659)
- **Number of breaks**, `BreakModel`. Yao, Y.-C. (1988). Estimating the number of change-points via Schwarz' criterion. *Statistics & Probability Letters*, 6(3), 181-189. [doi](https://doi.org/10.1016/0167-7152%2888%2990118-6)
- **Precision of a date**, `BreakModel`. Eo, Y. and Morley, J. (2015). Likelihood-ratio-based confidence sets for the timing of structural breaks. *Quantitative Economics*, 6(2), 463-497. [doi](https://doi.org/10.3982/QE186)
- **Test of a break**, comparison only. Inclán, C. and Tiao, G. C. (1994). Use of cumulative sums of squares for retrospective detection of changes of variance. *Journal of the American Statistical Association*, 89(427), 913-923. [doi](https://doi.org/10.1080/01621459.1994.10476824)
- **Test of a break**, comparison only. Shao, X. and Zhang, X. (2010). Testing for change points in time series. *Journal of the American Statistical Association*, 105(491), 1228-1240. [doi](https://doi.org/10.1198/jasa.2010.tm10103)
- **Breaks or long memory**, limits. Granger, C. W. J. and Hyung, N. (2004). Occasional structural breaks and long memory with an application to the S&P 500 absolute stock returns. *Journal of Empirical Finance*, 11(3), 399-421. [doi](https://doi.org/10.1016/j.jempfin.2003.03.001)

## Evaluation of forecasts

- **Losses for a noisy proxy**, `qlike`, `squared_error`. Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*, 160(1), 246-256. [doi](https://doi.org/10.1016/j.jeconom.2010.03.034)
- **Level of a proxy**, `rescaled`. Hansen, P. R. and Lunde, A. (2005). A forecast comparison of volatility models: does anything beat a GARCH(1,1)? *Journal of Applied Econometrics*, 20(7), 873-889. [doi](https://doi.org/10.1002/jae.800)
- **Test of equal accuracy**, `diebold_mariano`. Diebold, F. X. and Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253-263. [doi](https://doi.org/10.1080/07350015.1995.10524599)
- **Variance of the gap**, `diebold_mariano`. Lazarus, E., Lewis, D. J., Stock, J. H. and Watson, M. W. (2018). HAR inference: recommendations for practice. *Journal of Business & Economic Statistics*, 36(4), 541-559. [doi](https://doi.org/10.1080/07350015.2018.1506926)
- **Estimated models**, `expanding=False`. Giacomini, R. and White, H. (2006). Tests of conditional predictive ability. *Econometrica*, 74(6), 1545-1578. [doi](https://doi.org/10.1111/j.1468-0262.2006.00718.x)
- **Small samples**, not used, and why. Harvey, D., Leybourne, S. and Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, 13(2), 281-291. [doi](https://doi.org/10.1016/S0169-2070%2896%2900719-4)
- **Extreme returns**, `subsampling_test`. Frederiksen, J. F., Matsui, M. and Pedersen, R. S. (2026). Heavy tails and predictive ability testing. Preprint. [arXiv](https://arxiv.org/abs/2605.16866)
- **Subsampling**, `subsampling_test`. Politis, D. N. and Romano, J. P. (1994). Large sample confidence regions based on subsamples under minimal assumptions. *Annals of Statistics*, 22(4), 2031-2050. [doi](https://doi.org/10.1214/aos/1176325770)
- **Overlapping horizons**, `subsampling_test`. Britten-Jones, M., Neuberger, A. and Nolte, I. (2011). Improved inference in regression with overlapping observations. *Journal of Business Finance & Accounting*, 38(5-6), 657-683. [doi](https://doi.org/10.1111/j.1468-5957.2011.02244.x)
- **Confidence set**, `model_confidence_set`. Hansen, P. R., Lunde, A. and Nason, J. M. (2011). The model confidence set. *Econometrica*, 79(2), 453-497. [doi](https://doi.org/10.3982/ECTA5771)
- **Many comparisons**, GARCH benchmark. Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65-70.
- **Kernel with a fixed bandwidth**, comparison only. Kiefer, N. M. and Vogelsang, T. J. (2005). A new asymptotic theory for heteroskedasticity-autocorrelation robust tests. *Econometric Theory*, 21(6), 1130-1164. [doi](https://doi.org/10.1017/S0266466605050565)
- **Means of long groups**, comparison only. Ibragimov, R. and Müller, U. K. (2010). t-statistic based correlation and heterogeneity robust inference. *Journal of Business & Economic Statistics*, 28(4), 453-468. [doi](https://doi.org/10.1198/jbes.2009.08046)
- **Self-normalized test**, comparison only. Lobato, I. N. (2001). Testing that a dependent process is uncorrelated. *Journal of the American Statistical Association*, 96(455), 1066-1076. [doi](https://doi.org/10.1198/016214501753208726)
- **Self-normalized test**, comparison only. Shao, X. (2010). A self-normalized approach to confidence interval construction in time series. *Journal of the Royal Statistical Society B*, 72(3), 343-366. [doi](https://doi.org/10.1111/j.1467-9868.2009.00737.x)
- **Limits of every test**. Bahadur, R. R. and Savage, L. J. (1956). The nonexistence of certain statistical procedures in nonparametric problems. *Annals of Mathematical Statistics*, 27(4), 1115-1122. [doi](https://doi.org/10.1214/aoms/1177728077)
- **Limits of the corrections**. Müller, U. K. (2014). HAC corrections for strongly autocorrelated time series. *Journal of Business & Economic Statistics*, 32(3), 311-322. [doi](https://doi.org/10.1080/07350015.2014.931238)

A method marked "comparison only" is in the scripts of the [studies on invented markets](benchmarks.md), and not in the public
API.

## Data

- **Stocks of the [GARCH benchmark](garch-benchmark.md).**
  [Data library of Kenneth R. French](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html).
- **Euro and yen of the same benchmark.** European Central Bank,
  [euro reference rates](https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/html/index.en.html).
- **[Bitcoin benchmark](https://github.com/aminecogno69/VolatilityLab/blob/main/benchmarks/bitcoin/README.md).**
  [Minute prices of Bitstamp](https://github.com/ff137/bitstamp-btcusd-minute-data).
- **VOLARE.** No result here uses it. A [reader](data.md#realized-measures) takes your own files. Cipollini, F., Cruciani, G.,
  Gallo, G. M., Insana, A., Otranto, E. and Spagnolo, F. (2026). VOLatility Archive for Realized Estimates (VOLARE).
  Preprint. [arXiv](https://arxiv.org/abs/2602.19732)

We checked the DOI, the title, the journal and the volume of the articles above in the DOI registry on 25 December 2026. Holm
(1979) has no DOI.
