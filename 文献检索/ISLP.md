

(2.1) $Y = f(X) + \epsilon$ 

(2.2) $\hat{Y} = \hat{f}(X)$ 

(2.3) 
$$
\begin{align} \text{E}(Y - \hat{Y})^2  &= \text{E}[f(X) + \epsilon - \hat{f}(X)]^2  \\ &= \underbrace{[f(X) - \hat{f}(X)]^2}_\text{Reducible} + \underbrace{Var(\epsilon)}_\text{Irreducible} \end{align}
$$
where $\text{E}(Y - \hat{Y})^2$  represents the average, or expected value, of the squared difference between the predicted and actual value of $Y$ 

### 2.1.2 How Do We Estimate $f$ ?

示例：$\overbrace{ 0,\cdot\cdot\cdot,0 }^{i-1\text{个}}$ 

#### Parametric Methods

Parametric methods involve a two-step model-based approach.

First, we make an assumption about the functional form, or shape, of $f$. For example, one very simple **assumption** is that $f$ is linear in $X$:
$$
f(X) = \beta_0 + \beta_1 X_1 + \beta_2 X_2 + \dots + \beta_p X_p . \tag{2.4}
$$
Instead of having to estimate an entirely arbitrary $p$-dimensional function $f(X)$, one only needs to estimate the $p+1$ coefficients $\beta_0, \beta_1, \dots, \beta_p$.

After a model has been selected, we need <u>a procedure</u> that uses the training data to fit or train the model. In the case of the linear model (2.4), we need to estimate the parameters $\beta_0, \beta_1, \dots, \beta_p$. That is, we want to find values of these parameters such that
$$
Y = \beta_0 + \beta_1 X_1 + \beta_2 X_2 + \dots + \beta_p X_p .
$$
The most common approach to fitting the model (2.4) is referred to as ***least squares***, 

#### Non-Parametric Methods

But non-parametric approaches do suffer from a major disadvantage: since they do not reduce the problem of estimating $f$ to a small number of parameters, a very large number of observations (far more than is typically needed for a parametric approach) is required in order to obtain an accurate estimate for $f$. 

This approach does not impose any pre-specified model on $f$. It instead attempts to produce an estimate for $f$ that is as close as possible to the observed data, subject to the fit 

In order to fit a thin-plate **spline**, the data analyst must select a level of smoothness.

### 2.2.1 Measuring the Quality of Fit

In the regression setting, the most commonly-used measure is ***the mean squared error*** (MSE), given by
$$
\text{MSE} = \frac{1}{n}\sum_{i=1}^n \left(y_i - \hat{f}(x_i)\right)^2\tag{2.5}
$$
(2.6) 
$$
\text{Ave}\left(y_0 - \hat{f}(x_0)\right)^2\tag{2.6}
$$
(2.7) 
$$
\text{E}(y_0 - \hat{f}(x_0))^2 = \text{Var}(\hat{f}(x_0)) + [\text{Bias}(\hat{f}(x_0))]^2 + \text{Var}(\epsilon).\tag{2.7}
$$
Here the notation $\text{E}(y_0 - \hat{f}(x_0))^2$ defines the *expected test MSE* at $x_0$, and refers to the average test MSE that we would obtain if we repeatedly estimated $f$  using a large number of training sets, and tested each at $x_0$. 

### 2.2.2 The Bias-Variance Trade-Off

### 2.2.3 The Classification Setting

 <a id="Formula2.8"></a>
$$
\frac{1}{n}\sum_{i=1}^n I(y_i \neq \hat{y}_i)
\\
I(y_i \neq \hat{y}_i) = 
\left \{
\begin{array}{c}
1 ,&if& y_i \ne \hat{y}_i
\\
0, &if& y_i = \hat{y}_i
\end{array}
\right .\tag{2.8}
$$
Equation [2.8](#equation2.8) is referred to as ***the training error rate*** because it is computed based on the data that was used to train our classifier.

<a id="Formula2.9"></a>

$$
\text{Ave}(I(y_0 \neq \hat{y}_0))\tag{2.9}
$$
A good classifier is one for which ***the test error*** [(2.9)](#Formula2.9) is smallest.

<a id="Formula2.10"></a>
$$
\text{Pr}(Y = j | X = x_0) \tag{2.10}
$$
It is the probability that $Y = j$ ,given the observed predictor vector $x_0$.

Since the Bayes classifier will always choose the class for which [(2.10)](#Formula2.10) is largest, the error rate will be $1−\mathop{\text{max}}\limits_{j} \space \text{Pr}(Y = j|X=x_0)$ at $X=x_0$. In general, the overall Bayes error rate is given by
$$
1 - E(\mathop{\text{max}}\limits_{j} \space \text{Pr}(Y = j|X))\tag{2.11}
$$
where the *expectation* averages the probability over all possible values of $X$.

Many approaches attempt <u>to estimate the conditional distribution of $Y$ given $X$,</u> and then classify a given observation to the class with highest estimated probability. One such method is ***the K-nearest neighbors*** (KNN) classifier. Given a positive integer $K$ and a test observation $x_0$, the KNN classifier first identifies the $K$ points in the training data that are closest to $x_0$, represented by $\mathcal{N_0}$. It then estimates the conditional probability for class $j$ as the fraction of points in $\mathcal{N_0}$ whose response values equal $j$:

<a id="Formula2.12"></a>
$$
\text{Pr}(Y = j | X=x_0) = \frac{1}{K} \sum\limits_{i \in \mathcal{N}_0} \space I(y_i = j)\tag{2.12}
$$

Finally, KNN classifies the test observation $x_0$ to the class with the largest probability from [(2.12)](#Formula2.12).

KNN can often produce classifiers that are surprisingly close to the optimal Bayes classifier.

Figure 2.15 displays the KNN decision boundary, using $K = 10$, when applied to the larger simulated data set from Figure 2.13. Notice that even though the true distribution is not known by the KNN classifier, the KNN decision boundary is very close to that of the Bayes classifier. The test error rate using KNN is 0.1363, which is close to the Bayes error rate of 0.1304.

On this simulated data set, neither $K = 1$ nor $K = 100$ give good predictions: they have test error rates of 0.1695 and 0.1925, respectively.

As $1/K$ increases, the method becomes more flexible.

## 2.3 Lab: Introduction to Python



```python
x = np.array([[1, 2], [3, 4]])
```

x.ndim

x.dtype

np.array ([[1, 2], [3, 4]], float).dtype

np.array? # 在jupyter lab的环境下

x.shape

x.sum() or np.sum(x)

```
x_reshape = x.reshape((2, 3))
x_reshape [0, 0]
x_reshape [1, 2]
```

np.sqrt(x) or x**0.5

x**2

np.corrcoef(x, y)

rng = np.random.default_rng (1303) # set a random seed

rng.normal(scale=5, size=2)

np.mean(y), y.mean() # mean

np.var(y), y.var(), np.mean ((y - y.mean ())**2) # variance

np.sqrt(np.var(y)), np.std(y) # standard deviation

seq1 = np.linspace (0, 10, 11)

### 3.1.3 Assessing the Accuracy of the Model

The quality of a linear regression fit is typically assessed using two related quantities: the ***residual standard error*** (RSE) and the $R^2$ statistic.
$$
\text{RSE} = \sqrt{\frac{1}{n-p}\text{RSS}} \tag{3.15}
$$

$$
\text{RSS} = \sum_{i=1}^n (y_i - \hat y_i)^2 \tag{3.16}
$$

$$
R^2 = \dfrac{\text{TSS}-\text{RSS}}{\text{TSS}} = 1 -\frac{\text{RSS}}{\text{TSS}} \tag{3.17}
$$
where $\text{TSS}=\sum(y_i - \bar{y})^2$ is the total sum of squares, and RSS is defined in (3.16).

## 3.2 Multiple Linear Regression

However, the approach of fitting a separate simple linear regression model for each predictor is not entirely satisfactory. First of all, it is unclear how to make a single prediction of sales given the three advertising media budgets, since each of the budgets is associated with a separate regression equation. Second, each of the three regression equations ignores the other two media in forming estimates for the regression coefficients.



$$
\hat{y} = \hat{\beta }_0  + \hat{\beta}_1x_1 + \hat{\beta}_2x_2 + \dots  + \hat{\beta}_px_p.\tag{3.21}
$$

the multiple regression coefficient estimates have somewhat complicated forms that are most easily represented using matrix algebra.
$$
W = [\hat{\beta }_0, \hat{\beta }_1, \hat{\beta }_2, \dots, \hat{\beta }_p]^T 
\\
X = [1, x_1, x_2, \dots, x_p]^T
\\
\hat{y} = W^TX \tag{3.21}
$$

## 3.5 Comparison of Linear Regression with K-Nearest Neighbors

Given a value for $K$ and a prediction point $x_0$, KNN regression first identifies the $K$ training observations that are closest to $x_0$, represented by $\mathcal{N_0}$. It then estimates $f(x_0)$ using <u>**the average of all the training responses**</u> in $\mathcal{N_0}$. In other words,
$$
\hat{f}(x_0) = \frac{1}{K}\sum\limits_{x_i \in \mathcal{N_0}}  y_i. 
$$


### 3.6.7 Qualitative Predictors

![屏幕截图 2024-11-19 210009](C:\Users\13002\Pictures\Screenshots\屏幕截图 2024-11-19 210009.png)

![屏幕截图 2024-11-19 210057](C:\Users\13002\Pictures\Screenshots\屏幕截图 2024-11-19 210057.png)

![屏幕截图 2024-11-19 210022](C:\Users\13002\Pictures\Screenshots\屏幕截图 2024-11-19 210022.png)

![屏幕截图 2024-11-19 210159](C:\Users\13002\Pictures\Screenshots\屏幕截图 2024-11-19 210159.png)

## 4.3 Logistic Regression

### 4.3.1 The Logistic Model

To avoid this problem, we must model $p(X)$ using a function that gives outputs between $0$ and $1$ for all values of $X$. Many functions meet this description. In logistic regression, we use ***the logistic function***,

<a id="Formula4.2"></a>
$$
p(X) = \text{Pr}(Y=1|X) = \frac{e^{\beta_0+\beta_1X}}{1+e^{\beta_0+\beta_1X}}\tag{4.2}
$$

### 4.3.2 Estimating the Regression Coefficients

In other words, we try to find $\hat{\beta}_0$ and $\hat{\beta}_1$ such that plugging these estimates into the model for $p(X)$, given in [(4.2)](#Formula4.2), yields a number close to one for all individuals who defaulted, and a number close to zero for all individuals who did not. This intuition can be formalized using a mathematical equation called **a likelihood function**:
$$
\ell (\beta_0, \beta_1)=\prod \limits_{i:y_i=1}p(x_i)\prod \limits_{i':y_{i'}=0}\left ( 1 - p(x_{i'})\right)\tag{4.5}
$$

The estimates $\hatβ_0$ and $\hatβ_1$ are chosen to maximize this likelihood function.

### 4.3.4 Multiple Logistic Regression

<a id="Formula4.6"></a>
$$
\log\left(\frac{p(X)}{1-p(X)}\right) = \beta_0+\beta_1X_1+\beta_2X_2+\dots+\beta_pX_p\tag{4.6}
$$
where $X = (X_1, \dots, X_p)$ are p predictors. Equation [(4.6)](#Formula4.6) can be rewritten as
$$
p(X)=\frac{e^{\beta_0+\beta_1X_1+\beta_2X_2+\dots+\beta_pX_p}}{1+e^{\beta_0+\beta_1X_1+\beta_2X_2+\dots+\beta_pX_p}}\tag{4.7}
$$


### 4.3.5 Multinomial Logistic Regression

We sometimes wish to classify a response variable that has more than two classes.

It turns out that it is possible to extend the two-class logistic regression approach to the setting of $K > 2$ classes. This extension is sometimes known as ***multinomial logistic regression***.

In the softmax coding, rather than selecting a baseline class, we treat all $K$ classes symmetrically, and assume that for $k = 1, \dots, K
$,
$$
\text{Pr}(Y=k|X=x) = \displaystyle{\frac{e^{\beta_{k0}+\beta_{k1}X_1+\beta_{k2}X_2+\dots+\beta_{kp}X_p}}{\sum_{l=1}^K e^{\beta_{l0}+\beta_{l1}X_1+\beta_{l2}X_2+\dots+\beta_{lp}X_p}}}\tag{4.13}
$$

## 4.4 Generative Models for Classification

In statistical jargon, we model the conditional distribution of the response $Y$, given the predictor(s) $X$. We now consider an alternative and less direct approach to estimating these probabilities. In this new approach, we model the distribution of the predictors $X$ separately in each of the response classes (i.e. for each value of $Y$).

Let $\pi_k$ represent the overall or *prior probability* that a randomly chosen observation comes from the $k$th class. Let $f_k(X) ≡ \text{Pr}(X|Y = k)$ denote the density function of $X$ for an observation that comes from the $k$th class. In other words, $f_k(x)$ is relatively large if there is a high probability that an observation in the $k$th class has $X \approx  x$, and $f_k(x)$ is small if it is very unlikely that an observation in the $k$th class has $X \approx  x$. Then Bayes’ theorem states that

<a id="Formula4.15"></a>
$$
\begin{align}
p(A \mid B) = \frac{p(B \mid A)p(A)}{p(B)} 
\\
\\
\text{Pr}(Y = k \mid X=x) = \frac{\pi_kf_k(x)}{\sum_{l=1}^K \pi_lf_l(x)}\tag{4.15} 
\end{align}
$$

- $p(A\mid B)$ 是在事件B发生的条件下，事件A发生的概率，称为后验概率（Posterior Probability）。
- $p(B\mid A)$是在事件A发生的条件下，事件B发生的概率，称为似然度（Likelihood）。
- $p(A)$ 是事件A发生的先验概率（Prior Probability）。
- $p(B)$ 是事件B发生的概率，通常作为归一化常数。

In general, estimating $\pi_k$ is easy if we have a random sample from the population: we simply compute the fraction of the training observations that belong to the kth class. However, estimating the density function $f_k(x)$ is much more challenging. As we will see, to estimate $f_k(x)$, we will typically have to make some simplifying assumptions.

In the following sections, we discuss three classifiers that use different estimates of $f_k(x)$ in [(4.15)](#Formula4.15) to approximate the Bayes classifier: *linear discriminant analysis*, *quadratic discriminant analysis*, and *naive Bayes.*

### 4.4.1 Linear Discriminant Analysis for p = 1

For now, assume that $p$ = 1——that is, we have only one predictor.

To estimate $f_k(x)$, we will first make some assumptions about its form.

In particular, we assume that $f_k(x)$ is *normal* or *Gaussian*. In the one-dimensional setting, the normal density takes the form

<a id="Formula4.16"></a>
$$
f_k(x)=\frac{1}{\sqrt[]{2\pi}\sigma_k } \exp \left( -\frac{1 }{2\sigma_k^2 }(x-\mu _k)^2 \right)\tag{4.16}
$$
#### A log-normal distribution

$$
f(x) = \frac{1}{x \times  \sigma \times \sqrt{2π}}  \exp\left(-\frac{1}{2\sigma^2}(\log(x) - μ)^2\right)
$$

where $\mu$ and $\sigma$ are the parameters of the distribution.

#### Power-law distribution

$$
f(x) = c  x^{-α}
$$

#### Pareto distribution


$$
{\displaystyle f_{X}(x)={\begin{cases}{\frac {\alpha x_{\mathrm {m} }^{\alpha }}{x^{\alpha +1}}}&x\geq x_{\mathrm {m} },\\0&x<x_{\mathrm {m} }.\end{cases}}}
$$

$$
f(x) = \frac{\alpha x_m^\alpha}{x^{\alpha + 1}}
$$

where $x_m$ is the minimum value of $x$ and $\alpha$ is a shape parameter. 

where $\mu_k$ and $\sigma_k^2$ are the mean and variance parameters for the $k$th class. For now, let us further assume that $\sigma_1^2=\dots=\sigma_K^2$ : that is, there is a shared variance term across all $K$ classes, which for simplicity we can denote by $\sigma^2$. Plugging [(4.16)](#Formula4.16) into [(4.15)](#Formula4.15), we find that

<a id="Formula4.17"></a>
$$
p_k(x)=\displaystyle\frac{\pi_k\frac{1}{\sqrt[]{2\pi}\sigma } \exp \left( -\frac{1 }{2\sigma^2 }(x-\mu _k)^2 \right)}{\sum_{l=1}^K \pi_l\frac{1}{\sqrt[]{2\pi}\sigma } \exp \left( -\frac{1 }{2\sigma^2 }(x-\mu_l)^2 \right)}\tag{4.17}
$$
The Bayes classifier involves assigning an observation $X=x$ to the class for which [(4.17)](#Formula4.17) is largest. Taking the log of [(4.17)](#Formula4.17) and rearranging the terms, it is not hard to show that this is equivalent to assigning the observation to the class for which

<a id="Formula4.18"></a>
$$
\delta_k(x) = x \frac{\mu_k}{\sigma^2} - \frac{\mu_k^2}{2\sigma^2}+\log(\pi_k)\tag{4.18}
$$
is largest. For instance, if $K = 2$ and $\pi_1=\pi_2$, then the Bayes classifier assigns an observation to class $1$ if $2x (\mu_1 − \mu_2) > \mu_1^2 − \mu_2^2$, and to class $2$ otherwise. The Bayes decision boundary is the point for which $\delta_1(x) = \delta_2(x)$; one can show that this amounts to
$$
x = \frac{\mu_1^2 − \mu_2^2}{2 (\mu_1 − \mu_2)}=\frac{\mu_1+\mu_2}{2}\tag{4.19}
$$
​	Note that in this case, we can compute the Bayes classifier because we know that $X$ is drawn from a Gaussian distribution within each class, and we know *all of the parameters involved*. In a real-life situation, we are not able to calculate the Bayes classifier. 

​	In practice, even if we are quite certain of our assumption that $X$ is drawn from a Gaussian distribution within each class, to apply the Bayes classifier <u>we still have to estimate the parameters</u> $\mu_1, \dots , \mu_K$, $\pi_1, . . . , \pi_K$, and $\sigma^2$. ***The linear discriminant analysis*** (LDA) method approximates the Bayes classifier by plugging estimates for $\pi_k$, $\mu_k$, and $\sigma^2$ into [(4.18)](#Formula4.18). In particular, the following estimates are used:

<a id="Formula4.20"></a>
$$
\begin{array}{l}
\hat{\mu}_k = \frac{1}{n_k} \sum\limits_{i:y_i=k}x_i
\\
\hat{\sigma}^2 = \frac{1}{n-K} \sum \limits_{k=1}^K  \sum\limits_{i:y_i=k}  (x_i - \hat{\mu}_k)^2
\\
\hat{\pi}_k = {n_k}/{n}
\end{array}\tag{4.20}
$$
where $n$ is the total number of training observations, and $n_k$ is the number of training observations in the $k$th class. The estimate for $\mu_k$ is simply the average of all the training observations from the $k$th class, while $\sigma^2$ can be seen as a weighted average of the sample variances for each of the $K$ classes. Sometimes we have knowledge of the class membership probabilities $\pi_1, . . . , \pi_K$, which can be used directly.
$$
\hat{\delta}_k(x) = x \frac{\hat{\mu}_k}{\hat{\sigma}^2} - \frac{\hat{\mu}_k^2}{2\hat{\sigma}^2}+\log(\hat{\pi}_k)\tag{4.22}
$$
To implement LDA, we began by estimating $\pi_k$, $\mu_k$, and $\sigma^2$ using [(4.20)](#Formula4.20). 

### 4.4.2 Linear Discriminant Analysis for p >1

To do this, we will assume that $X = (X_1, X_2, \dots , X_p)$ is drawn from *a multivariate Gaussian* (or multivariate normal) distribution, with a class-specific mean vector and a common covariance matrix.

​	To indicate that a $p$-dimensional random variable $X$ has a multivariate Gaussian distribution, we write $X \sim N (\mu, \Sigma)$. Here $\text{E}(X) = \mu$ is the mean of $X$ (a vector with $p$ components), and $\text{Cov}(X) = \Sigma$ is the $p \times p$ covariance matrix of $X$. Formally, *the multivariate Gaussian density* is defined as
$$
f(x) = \frac{1}{\left(2\pi\right)^{p/2}\left | \Sigma \right |^{1/2} }\exp\left(-\frac{1}{2}(x-\mu)^T \Sigma^{-1}(x-\mu)\right).\tag{4.23}
$$
<a id="Formula4.24"></a>
$$
\delta_k(x) = x^T {\mu_k}{\Sigma^{-1}} - \frac{1}{2}{\mu_k^T}{\Sigma^{-1}}\mu_k+\log(\pi_k)\tag{4.24}
$$
Once again, we need <u>to estimate the unknown parameters</u> $\mu_1, \dots , \mu_K$, $\pi_1, . . . , \pi_K$, and $\Sigma$; the formulas are similar to those used in the one-dimensional case, given in [(4.20)](#Formula4.20). To assign a new observation $X = x$, LDA plugs these estimates into [(4.24)](#Formula4.24) to obtain quantities $\hat\delta_k(x)$, and classifies to the class for which $\hat\delta_k(x)$ is largest.

### 4.4.3 Quadratic Discriminant Analysis

​	Like LDA, the QDA classifier results from assuming that the observations from each class are drawn from *a Gaussian distribution*, and plugging estimates for the parameters into Bayes’ theorem in order to perform prediction. However, unlike LDA, QDA assumes that each class has its own covariance matrix. That is, it assumes that an observation from the $k$th class is of the form $X \sim N (\mu_k, \Sigma_k)$, where $\Sigma_k$ is a covariance matrix for the $k$th class. Under this assumption, the Bayes classifier assigns an observation $X = x$ to the class for which

<a id="Formula4.28"></a>
$$
\begin{array}{l}
\delta_k(x) &=& -\frac{1}{2}(x-\mu_k)^T ({x-\mu_k}){\Sigma_k^{-1}} - \frac{1}{2}\log\left|\Sigma_k\right|+\log(\pi_k)
\\
\\
&=& -\frac{1}{2}x^T{\Sigma_k^{-1}}x+x^T{\Sigma_k^{-1}}\mu_k-\frac{1}{2}\mu_k^T{\Sigma_k^{-1}}\mu_k-\frac{1}{2}\log\left|\Sigma_k\right|+\log(\pi_k)
\end{array}
\tag{4.28}
$$
is largest. So the QDA classifier involves plugging estimates for $\Sigma_k$, $\mu_k$, and $\pi_k$ into [(4.28)](#Formula4.28), and then assigning an observation $X = x$ to the class for which this quantity is largest.

### 4.4.4 Naive Bayes

​	The naive Bayes classifier takes a different tack for estimating $f_1(x), \dots , f_K (x)$. Instead of assuming that these functions belong to a particular family of distributions (e.g. multivariate normal), we instead make a single assumption:
$$
\text{Within the kth class, the p predictors are independent.}
$$
Stated mathematically, this assumption means that for $k = 1, \dots , K$,  

<a id="Formula4.29"></a>
$$
f_k(x) = f_{k1}(x_1) \times f_{k2}(x_2) \times \dots \times f_{kp}(x_p),\tag{4.29}
$$
where $f_{kj}$ is the density function of the $j$th predictor among observations in the $k$th class.

​	Once we have made the naive Bayes assumption, we can plug [(4.29)](#Formula4.29) into [(4.15)](#Formula4.15) to obtain an expression for the posterior probability,
$$
Pr(Y=k|X=x)= \frac{\pi_k \times f_{k1}(x_1) \times f_{k2}(x_2) \times \dots \times f_{kp}(x_p)}{\sum_{l=1}^K \pi_l \times f_{l1}(x_1) \times f_{l2}(x_2) \times \dots \times f_{lp}(x_p)}\tag{4.30}
$$
for $k = 1, \dots, K$.

## 4.5 A Comparison of Classification Methods

## 4.6 Generalized Linear Models

However, we may sometimes be faced with situations in which $Y$ is neither qualitative nor quantitative, and so neither linear regression from Chapter $3$ nor the classification approaches covered in this chapter is applicable. 

As a concrete example, we consider the Bikeshare data set. The response is bikers, the number of hourly users of a bike sharing program in Washington, DC. This response value is neither qualitative nor quantitative: instead, it takes on non-negative integer values, or counts. We will consider counts  predicting bikers using the covariates *mnth* (month of the year), *hr* (hour of the day, from $0$ to $23$), *workingday* (an indicator variable that equals $1$ if it is neither a weekend nor a holiday), *temp* (the normalized temperature, in Celsius), and *weathersit* (a qualitative variable that takes on one of four possible values: clear; misty or cloudy; light rain or light snow; or heavy rain or heavy snow.)

​	In the analyses that follow, we will treat *mnth*, *hr*, and *weathersit* as qualitative variables.

### 4.6.2 Poisson Regression on the Bikeshare Data

Before we can talk about Poisson regression, we must first introduce the Poisson distribution.

​	Suppose that a random variable Y takes on nonnegative integer values, i.e. $Y \in \{0, 1, 2, \dots\}$. If $Y$ follows the Poisson distribution, then
$$
\text{Pr}(Y=k)=\frac{e^{-\lambda}\lambda^k}{k!} \space\space \text{for} \space k=0, 1, 2,\dots.\tag{4.35}
$$
Here, $\lambda \gt 0$ is the expected value of $Y$ , i.e. $\text{E}(Y)$. It turns out that $\lambda$ also equals the variance of $Y$ , i.e. $\lambda = \text{E}(Y) = \text{Var}(Y)$. This means that if Y follows the Poisson distribution, then the larger the mean of $Y$ , the larger its variance.

So rather than modeling the number of bikers, $Y$ , as a Poisson distribution with a fixed mean value like $\lambda = 5$, we would like to allow the mean to vary as a function of the covariates. In particular, we consider the following model for the mean $\lambda = \text{E}(Y)$, which we now write as $\lambda(X_1, \dots , X_p)$ to emphasize that it is a function of the covariates $X_1, \dots , X_p$:
$$
\log\left(\lambda(X_1, X_2, \dots , X_p)\right) = \beta_0+\beta_1X_1+\beta_2X_2+\dots+\beta_pX_p\tag{4.36}
$$
or equivalently
$$
\lambda(X_1, X_2, \dots , X_p) = e^{\beta_0+\beta_1X_1+\beta_2X_2+\dots+\beta_pX_p}.\tag{4.37}
$$
Here, $\beta_0,\beta_1,\dots,\beta_p$ are parameters to be estimated.

To estimate the coefficients β0, β1, . . . , βp, we use the same maximum likelihood approach that we adopted for logistic regression in Section 4.3.2. Specifically, given $n$ independent observations from the Poisson regression model, the likelihood takes the form
$$
\ell(\beta_0,\beta_1,\dots,\beta_p) = \prod \limits_{i=1}^n \frac{e^{-\lambda(x_i)}\lambda(x_i)^{y_i}}{y_i!} \tag{4.38},
$$

# 6 Linear Model Selection  and Regularization

reduce the variance at the cost of a negligible increase in bias. This can lead to substantial improvements in the accuracy with which we can predict the response for observations not used in model training.

Including such irrelevant variables leads to unnecessary complexity in the resulting model. By removing these variables -- that is, by <u>setting the corresponding coefficient estimates to $0$</u> -- we can obtain a model that is more easily interpreted. Now ***least squares*** is extremely unlikely to yield any coefficient estimates that are exactly $0$. In this chapter, we see some approaches for automatically performing *feature selection* or variable selection -- that is, for excluding irrelevant variables from a multiple regression model.

*Subset Selection*.

*Shrinkage*. This approach involves fitting a model involving all $p$ predictors. However, the estimated coefficients are shrunken towards $0$ relative to the least squares estimates. This shrinkage, a.k.a. ***regularization***, has the effect of reducing variance. 

Dimension Reduction. This approach involves projecting the $p$ predictors into an $M$-dimensional subspace, where $M \lt p$. This is achieved by computing $M$ different linear combinations, or projections, of the variables. Then these $M$ projections are used as predictors to fit a linear regression model by least squares. 

### 6.1.1 Best Subset Selection

The problem is that a low $\text{RSS}$ or a high $R^2$ indicates a model with a low training error, whereas we wish to choose a model that has a low test error.


## 10.1 Single Layer Neural Networks

$$
\begin{array}{l}
f(X) &=& \beta_0 + \sum_{k=1}^{K} \beta_k h_k(X)
\\ 
&=& \beta_0 + \sum_{k=1}^{K} \beta_k g(w_{k0} + \sum_{j=1}^p w_{kj}X_j).
\end{array} \tag{10.1}
$$


$$
A_k = h_k(X) = g\left(w_{k0} + \sum_{j=1}^p w_{kj} X_j\right),\tag{10.2}
$$

$$
f(X) = \beta_0 + \sum_{k=1}^K \beta_k A_k, \tag{10.3}
$$
In the early instances of neural networks, the ***sigmoid*** activation function was favored,
$$
\sigma(x) = \frac{1}{1 + e^{-x}}
$$
The preferred choice in modern neural networks is the ReLU (***rectified linear unit***) activation function, which takes the form
$$
\text{ReLU}(x) = \max(0, x)
$$
A ReLU activation can be computed and stored more efficiently than a sigmoid activation.

values of the activations $A_k = h_k(X)$ close to one are firing, while those close to zero are silent (using the sigmoid activation function).

Fitting a neural network requires estimating the unknown parameters in (10.1). For a quantitative response, typically squared-error loss is used, so that the parameters are chosen to minimize


$$
\begin{array}{l}
A_k^{(1)} &=& h_k^{(1)}(X)
\\
&=& g\left(w_{k0}^{(1)} + \sum_{j=1}^p w_{kj}^{(1)}X_j\right)
\end{array}
$$

$$
\begin{array}{l}
A_\ell ^{(2)} &=& h_\ell^{(2)}(X)
\\
&=& g\left(w_{\ell 0}^{(2)} + \sum_{k=1}^{K_1} w_{\ell k}^{(2)}A_k^{(1)}\right)
\end{array}
$$

$$
\begin{array}{l}
Z_m  &=& \beta_{m0} + \sum_{\ell=1}^{K_2} \beta_{m\ell}h_\ell^{(2)}(X)
\\
&=& \beta_{m0} + \sum_{\ell=1}^{K_2} \beta_{m\ell} A_\ell^{(2)}
\end{array}
$$

$$
f_m(X) = \text{Pr}(Y=m \mid X) = \frac{e^{Z_m}}{\sum_{\ell=0}^9 e^{Z_\ell}}
$$

$$
-\sum_{i=1}^n\sum_{m=0}^9y_{im}\log (f_m(x_i))
$$



### 12.2.1 What Are Principal Components?

​	For instance, if we can obtain a two-dimensional representation of the data that captures most of the information, then we can plot the observations in this low-dimensional space.

​	PCA provides a tool to do just this.

The first principal component of a set of features $X_1, X_2, \dots, X_p$ is the normalized linear combination of the features
$$
Z_{1} = \phi_{11} 1X_1 + \phi_{21} X_2 + \dots  + \phi_{p1}X_p. \tag{12.1}
$$
that has the largest variance. By *normalized*, we mean that $\sum_{j=1}^p \phi_{j1}^2 = 1$. We refer to the elements $\phi_{11}, \dots, \phi_{p1}$ as ***the loadings*** of the first principal component; together, the loadings make up the principal component loading vector, $\phi_1 = (\phi_{11} \space \phi_{21} \space \dots \space \phi_{p1})^T$. We constrain the loadings so that their sum of squares is equal to one, since otherwise setting these elements to be arbitrarily large in absolute value could result in an arbitrarily large variance.

Given an $n \times p$ data set $X$, how do we compute the first principal component? Since we are only interested in variance, we assume that each of the variables in $X$ has been centered to have mean zero (that is, the column means of $X$ are zero). 

(12.1)==(12.2)
$$
z_{i1} = \phi_{11} 1X_{i1} + \phi_{21} X_{i2} + \dots  + \phi_{p1}X_{ip}. \tag{12.2}
$$
In other words, the first principal component loading vector solves the optimization problem
$$
\mathop{\text{maximize}}\limits_{\phi_{11}, \dots, \phi_{p1}} 
\left\{ \frac{1}{n}\sum_{i=1}^n \left( \sum_{j=1}^p \phi_{j1}x_{ij} \right)^2 \right\} \space
\text{subject to} \space \sum_{j=1}^p \phi_{j1}^2 = 1. \tag{12.3}
$$
From (12.2) we can write the objective in (12.3) as $\frac{1}{n}\sum_{i=1}^n z_{i1}^2$. Since $\frac{1}{n}\sum_{i=1}^n x_{ij} = 0$, the average of the $z_{11}, \dots, z_{n1}$ will be zero as well. 
