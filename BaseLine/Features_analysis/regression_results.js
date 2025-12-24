window.regressionData = {
  "equation": "Difficulty = (1.7760 * Unknown_Ratio) + (-2.8973 * Linearity_Score) + (-0.0767 * Timex_Count) + 2.2563",
  "r_squared": 0.6502358723915682,
  "adj_r_squared": 0.5802830468698819,
  "f_pvalue": 0.001020490558638376,
  "coefficients": {
    "const": {
      "value": 2.2562710742653045,
      "p_value": 0.36533002970526696
    },
    "unknown_ratio": {
      "value": 1.77599401066423,
      "p_value": 0.5438242805643436
    },
    "linearity_score": {
      "value": -2.8972801469541425,
      "p_value": 0.33219201141189336
    },
    "timex_count": {
      "value": -0.07674175366296863,
      "p_value": 0.38500113152525284
    }
  },
  "scatter_data": [
    {
      "x": -0.5637662274510523,
      "y": -0.7563570300024756,
      "doc": "ABC19980114.1830.0611"
    },
    {
      "x": 0.6984385716105286,
      "y": 0.3162927931120236,
      "doc": "ABC19980304.1830.1636"
    },
    {
      "x": -1.677346897352838,
      "y": -0.42549892645402965,
      "doc": "APW19980227.0468"
    },
    {
      "x": -0.9784559780276514,
      "y": -0.8042726124310834,
      "doc": "APW19980227.0476"
    },
    {
      "x": -1.0046247394390881,
      "y": -0.7639083522757781,
      "doc": "APW19980227.0489"
    },
    {
      "x": 0.6138131854973998,
      "y": 0.8819254662889875,
      "doc": "APW19980308.0201"
    },
    {
      "x": -1.1038061818447857,
      "y": -0.7913091253873594,
      "doc": "APW19980418.0210"
    },
    {
      "x": 0.7363644186734788,
      "y": 0.6892264230892374,
      "doc": "CNN19980126.1600.1104"
    },
    {
      "x": 0.9842557177406681,
      "y": 0.021491455480829175,
      "doc": "CNN19980222.1130.0084"
    },
    {
      "x": -0.1383057522428361,
      "y": 0.6358834848128042,
      "doc": "CNN19980223.1130.0960"
    },
    {
      "x": 0.990417243997378,
      "y": 0.8083898739488072,
      "doc": "ea980120.1830.0456"
    },
    {
      "x": -0.3178889190329239,
      "y": -0.13444852896974546,
      "doc": "NYT19980212.0019"
    },
    {
      "x": -0.5722028297143297,
      "y": -0.7235661322736358,
      "doc": "PRI19980115.2000.0186"
    },
    {
      "x": -0.7109871599736737,
      "y": -0.7731011780118471,
      "doc": "PRI19980121.2000.2591"
    },
    {
      "x": 1.3539333543593144,
      "y": 1.3832331999994865,
      "doc": "PRI19980205.2000.1890"
    },
    {
      "x": 0.024586838420201564,
      "y": -0.27137502191998,
      "doc": "PRI19980205.2000.1998"
    },
    {
      "x": 1.1734495306504724,
      "y": 0.4966649429398707,
      "doc": "PRI19980213.2000.0313"
    },
    {
      "x": 0.37728805912402325,
      "y": 0.8424327600426387,
      "doc": "PRI19980216.2000.0170"
    },
    {
      "x": 0.4233726756443857,
      "y": -0.32316858134999066,
      "doc": "PRI19980306.2000.1675"
    }
  ],
  "summary_html": "<table class=\"simpletable\">\n<caption>OLS Regression Results</caption>\n<tr>\n  <th>Dep. Variable:</th>      <td>difficulty_Z</td>   <th>  R-squared:         </th> <td>   0.650</td>\n</tr>\n<tr>\n  <th>Model:</th>                   <td>OLS</td>       <th>  Adj. R-squared:    </th> <td>   0.580</td>\n</tr>\n<tr>\n  <th>Method:</th>             <td>Least Squares</td>  <th>  F-statistic:       </th> <td>   9.295</td>\n</tr>\n<tr>\n  <th>Date:</th>             <td>Wed, 24 Dec 2025</td> <th>  Prob (F-statistic):</th>  <td>0.00102</td>\n</tr>\n<tr>\n  <th>Time:</th>                 <td>13:29:11</td>     <th>  Log-Likelihood:    </th> <td> -14.182</td>\n</tr>\n<tr>\n  <th>No. Observations:</th>      <td>    19</td>      <th>  AIC:               </th> <td>   36.36</td>\n</tr>\n<tr>\n  <th>Df Residuals:</th>          <td>    15</td>      <th>  BIC:               </th> <td>   40.14</td>\n</tr>\n<tr>\n  <th>Df Model:</th>              <td>     3</td>      <th>                     </th>     <td> </td>   \n</tr>\n<tr>\n  <th>Covariance Type:</th>      <td>nonrobust</td>    <th>                     </th>     <td> </td>   \n</tr>\n</table>\n<table class=\"simpletable\">\n<tr>\n         <td></td>            <th>coef</th>     <th>std err</th>      <th>t</th>      <th>P>|t|</th>  <th>[0.025</th>    <th>0.975]</th>  \n</tr>\n<tr>\n  <th>const</th>           <td>    2.2563</td> <td>    2.417</td> <td>    0.934</td> <td> 0.365</td> <td>   -2.895</td> <td>    7.408</td>\n</tr>\n<tr>\n  <th>unknown_ratio</th>   <td>    1.7760</td> <td>    2.859</td> <td>    0.621</td> <td> 0.544</td> <td>   -4.318</td> <td>    7.870</td>\n</tr>\n<tr>\n  <th>linearity_score</th> <td>   -2.8973</td> <td>    2.891</td> <td>   -1.002</td> <td> 0.332</td> <td>   -9.060</td> <td>    3.265</td>\n</tr>\n<tr>\n  <th>timex_count</th>     <td>   -0.0767</td> <td>    0.086</td> <td>   -0.895</td> <td> 0.385</td> <td>   -0.260</td> <td>    0.106</td>\n</tr>\n</table>\n<table class=\"simpletable\">\n<tr>\n  <th>Omnibus:</th>       <td> 1.539</td> <th>  Durbin-Watson:     </th> <td>   2.436</td>\n</tr>\n<tr>\n  <th>Prob(Omnibus):</th> <td> 0.463</td> <th>  Jarque-Bera (JB):  </th> <td>   0.474</td>\n</tr>\n<tr>\n  <th>Skew:</th>          <td>-0.350</td> <th>  Prob(JB):          </th> <td>   0.789</td>\n</tr>\n<tr>\n  <th>Kurtosis:</th>      <td> 3.329</td> <th>  Cond. No.          </th> <td>    183.</td>\n</tr>\n</table><br/><br/>Notes:<br/>[1] Standard Errors assume that the covariance matrix of the errors is correctly specified."
};