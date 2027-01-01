# Shock matching: training world models in the space of their shocks

**Status, 2027-01-01: proposal, not agreed by the authors.** A training method for partly known world models, with the results that explain it. An independent review on 2027-01-01 found errors in an earlier version of Theorems 1, 2, 3, 5, 6, 8 and 9. This version has the corrections. Numerical checks: [`shock_matching_checks.py`](shock_matching_checks.py). Lean proofs: [`lean/`](lean/README.md). Benchmarks: [`ml-contributions/shock-matching/`](../ml-contributions/shock-matching/README.md).

## The problem

A world model is trained on what happens at the end of a rollout. Near a tipping point, or over a long horizon, a tiny change in a parameter moves the outcome a lot. The gradient of any loss on outcomes carries that amplification. A few critical examples then drown the rest. At a jump the loss itself is discontinuous.

## The method

Score a rollout by **the shock that would explain its error**. If the model says 0.31 and the truth is 0.40, ask how much larger the shock would have had to be for the model to say 0.40.

Let $y_\theta(c)$ be the model's outcome when every shock is shifted by $c$, and $s_\theta=\partial y_\theta/\partial c$ at $c=0$.

$$\mathcal L(\theta)=\mathbb E\,\frac{|y_\theta-y^{\rm obs}|}{\operatorname{sg}(s_\theta)}\qquad(\text{sg: no gradient})$$

- **Cost:** one extra forward derivative. The known rules supply it, so there is nothing new to learn or tune.
- **Discrete events:** when outcomes are piecewise constant, $s_\theta=0$ almost everywhere, and we use the exact shock residual instead (Theorem 4). It needs no rollout.

## Setting

$x_{t+1}=F_t(x_t,c,\theta)$ with $x\in\mathbb R^n$, and an outcome $y=h(x_T)$ with $\nabla h\ge0$. The step combines known rules with learned parts.

- **(M) Order.** $\partial_xF\ge0$ and $\partial_cF\ge0$. More shock never lowers any state. This holds for the fire sales, contagion, epidemic and cooperative systems used here, once learned responses are built to be monotone. Check it from the signs of the Jacobians.
- **(P) Ports.** $|\partial_{\theta}F_j|\le\Lambda\,\partial_cF_j$ for every coordinate $j$. A learned part acts only where a shock can act. The designer meets it by choosing which inputs $c$ shifts.

Write $\rho_{r,j}=\partial_\theta F_{r,j}/\partial_cF_{r,j}$ for the **one-step ratio**: how much shock a change in $\theta$ is worth at step $r$.

## Results

### Theorem 1. The gradient is an average

Under (M), and if $\partial_cF_j=0$ only where $\partial_\theta F_j=0$, for every outcome with $\partial_cy>0$ and every horizon,

$$\frac{\partial_\theta y}{\partial_c y}=\sum_{r<T}\sum_j w_{r,j}\,\rho_{r,j},\qquad w\ge0,\quad\sum w=1.$$

So under (P) the gradient of the shock loss is at most $\Lambda$, **at every horizon**. $\Lambda$ can still contain the size of the cascade (see "Starting against spreading").

**Proof.** Both sensitivities obey the same linear recursion, $a_{t+1}=J_ta_t+\partial_\theta F$ and $s_{t+1}=J_ts_t+\partial_cF$ with $J_t\ge0$. Unrolling gives $a_T=\sum_rG_r\,\partial_\theta F_r$ and $s_T=\sum_rG_r\,\partial_cF_r$ with the same $G_r\ge0$. Put $w_{r,j}=G_{r,j}\partial_cF_{r,j}/s_T$. $\square$

**Equilibria.** If $x=g(x,c,\theta)$ is solved to its fixed point, the same holds with $G=(I-J)^{-1}\ge0$. The amplification $(I-J)^{-1}$ is in both and cancels. For the outcome loss it stays.

### Theorem 2. Without order

Drop (M). Let $m_t$ be the response of the *majorant* system, $m_{t+1}=|J_t|m_t+|\partial_cF|$. Read it out with $|\nabla h|$. Then $|\partial_\theta y|\le\Lambda m$. Dividing by $m$ bounds the gradient for any model. For monotone systems $m=s$. Otherwise the bound can be loose, and the gradient can vanish.

**The likelihood alternative.** With an independent shock at each step, a Kalman-type likelihood divides by $p=(\sum_rg_r^2)^{1/2}$, where $g_r$ is the response to shock $r$. For a scalar ordered system that leaves $|\partial_\theta y|\le\Lambda\sqrt T\,p$, and $\sqrt T$ is attained. With several coordinates and mixed signs, shocks can cancel in the outcome while a parameter change does not, and no such bound holds. If shocks really are independent at each step, $1/p$ is the efficient weight.

### Theorem 3. The exact residual has no jumps

The shifts that explain an outcome $y$ form an interval from $v^-=\inf\{c:y_\theta(u+c)\ge y\}$ to $v^+=\sup\{c:y_\theta(u+c)\le y\}$. Let $v_\theta(u,y)$ be its signed distance from zero: zero if the model already gives $y$, infinite if no shift does. If a change $\theta\to\theta'$ moves each step by a shock shift of at most $\omega$, then both residuals are infinite or

$$|v_\theta(u,y)-v_{\theta'}(u,y)|\le\omega$$

for every outcome, at every horizon, through every discontinuity. For the outcome loss no such bound exists: it can move by a full jump $J$ for any $\omega>0$.

**Proof.** The one-step shift lifts to whole rollouts by [Theorem A](backward-error.md), giving $y_\theta(u-\omega)\le y_{\theta'}(u)\le y_\theta(u+\omega)$. So both ends of the interval move by at most $\omega$, and so does its distance from zero. $\square$

**Not claimed for the loss we train.** $|y_\theta-y|/s_\theta$ linearises $|v|$ and can still jump where $s_\theta$ does.

### Theorem 4. Exact cascades can be trained without simulating them

Agents $i=0,1,\dots$ sorted by threshold $h_i$ sell $q_i$ each once the drop reaches $h_i$. Impact is $L\ge0$, and $Q_i=\sum_{j<i}q_j$. The first $k$ agents all sell if and only if

$$u\ \ge\ \max_{i<k}\,(h_i-LQ_i).$$

The right side is the smallest shock that makes at least $k$ agents sell. It is a sort and a running maximum. Where the maximum is unique its derivative is exact: $1$ on the threshold of the agent who set it, $-Q_i$ on $L$. The derivative of the simulated outcome is zero almost everywhere.

### Theorem 5. The training loss bounds the outcome error

Given everything else in the context, let the shock $u$ have density at most $\bar p$, and let $y_\theta$ be increasing and absolutely continuous in $u$ with range $R$. If $|y_\theta-y^{\rm obs}|\le R$, then

$$\mathbb E\,|y_\theta-y^{\rm obs}|\ \le\ R\sqrt{\bar p\,\mathcal L(\theta)}.$$

No horizon, branching ratio or slope appears. Dividing by $s$ does not hide large errors, because a model can only be very sensitive at few shocks.

**Proof.** Let $e$ be the error. The slope integrates to at most the range, so $\mathbb E[|e|s]\le R\,\bar p\int s\,du\le R^2\bar p$. By Cauchy-Schwarz $\mathbb E|e|\le(\mathbb E[|e|/s])^{1/2}(\mathbb E[|e|s])^{1/2}$. $\square$ A uniform shock, constant slope and an error of $R$ everywhere attain it.

**For the exact residual**, which covers discrete cascades, $\mathbb E|v|\le\varepsilon$ gives $\mathbb E|y_\theta-y^{\rm true}|\le2R\sqrt{\bar p\,\varepsilon}$ when the truth lies in the model's range. Fix a level $\ell$ that the model crosses at $a_\ell$. Model and truth lie on different sides only if $|u-a_\ell|\le|v(u)|$. If that has probability $m$, then $\varepsilon\ge m^2/(4\bar p)$. Integrate over levels. This is the usual comparison of Kolmogorov and Wasserstein distances (Ross 2011). A truth that is wrong exactly on an interval around one step attains it. That truth is not monotone; for a monotone one the constant is $\sqrt2$.

### Theorem 6. The weights are the efficient ones

Suppose a scalar outcome is $y_{\theta_0}(u+\xi)$ with a shock error $\xi$ of median zero and the same density $f(0)>0$ at zero in every context. Among all weighted absolute-error losses, shock matching has the smallest asymptotic variance, $\frac1{4f(0)^2}\mathbb E[\bar\rho\bar\rho^\top]^{-1}$ with $\bar\rho=\partial_\theta y/\partial_cy$.

**Why.** The outcome's density at its median is $f(0)/s$, and weighting by that density is efficient for median regression (Newey and Powell 1990). This is their theorem. Ours is that the known rules give the weight for free.

**How much is lost.** For a scalar parameter plain absolute error is worse by $\mathrm{RE}=\mathbb E[s^2\bar\rho^2]\,\mathbb E[\bar\rho^2]/\mathbb E[s\bar\rho^2]^2$.

**Corollary 1. Starting against spreading.** Take $x=\alpha u+\lambda x$ with fixed $u$, and let $\lambda$ have density proportional to $(1-\lambda)^a$ on $[0,1-1/t]$, $a>-1$. A larger $a$ means that near-critical cases are rarer.

| Parameter | Governs | RE for uniform $\lambda$ ($a=0$) | Unbounded as $t\to\infty$ exactly when |
| --- | --- | --- | --- |
| $\alpha$ | How a cascade starts | $t(1-1/t)^2/\log^2t$ | $a\le1$ |
| $\lambda$ | How it spreads | $\frac43\frac{t^2+t+1}{(t+1)^2}<\frac43$ | $1\le a\le3$ |

**Proof.** With $\zeta=1-\lambda$, $\mathrm{RE}_\alpha=\mathbb E\zeta^{-2}/(\mathbb E\zeta^{-1})^2$ and $\mathrm{RE}_\lambda=\mathbb E\zeta^{-4}\,\mathbb E\zeta^{-2}/(\mathbb E\zeta^{-3})^2$. Each moment is a truncated power integral. Absorbing $\zeta^{-2}$ into the density gives $\mathrm{RE}_\lambda(a)=\mathrm{RE}_\alpha(a-2)$ as a formula. For $-1<a<1$, $\mathrm{RE}_\lambda\to(2-a)^2/((3-a)(1-a))$. $\square$

An outcome loss fails when near-critical cases dominate its gradient but not the information. Starting errors: that happens when such cases are common. Spreading errors: common near-critical cases also hold most of the information, so little is lost, and it fails when they are rarer. An earlier version of this file gave only the uniform case and read it as a general cap of 4/3. That was wrong.

### Theorem 7. Accurate one-step fits can be wrong

Let $x=\alpha u+\lambda x+e$, where $\alpha$ is known and $e$ is noise in the shock. Regressing $x-\alpha u$ on $x$ returns

$$\hat\lambda=\lambda+(1-\lambda)\frac{\mathbb E e^2}{\alpha^2\mathbb Eu^2+\mathbb Ee^2},$$

at any sample size. The noise moves the outcome, and the outcome is also the input. This is simultaneity bias (Haavelmo 1943). Shock matching takes its gradient at the model's own rollout, which does not contain $e$, so it is consistent.

### Theorem 8. A certificate that survives a change of regime

Take held-out outcomes, compute their exact shock residuals $v_i$ (the shift at which the model reaches the outcome), and let $r$ be the $\lceil(1-\alpha)(n+1)\rceil$-th smallest $|v_i|$. For a new context with shock $u$ report

$$I=\big[y_\theta(u-r),\;y_\theta(u+r)\big].$$

- **Same regime.** $I$ covers with probability at least $1-\alpha$. This is split conformal prediction with $|v|$ as the score. Order makes the set of outcomes with $|v|\le r$ an interval.
- **Any other regime.** Let the truth be $y^*(u+\xi)$, with $\xi$ of the same law in both regimes. Let the model be within shock distance $\omega$ of the truth in both, and let $y^*$ increase strictly with the shock in the calibration regime. Then the interval for $r+2\omega$ covers with probability at least $1-\alpha$, whatever the amplification in the new regime.

**Why.** The shift $\xi$ explains the true outcome, so the true system's residual is at most $|\xi|$, and equal to it where $y^*$ increases strictly. By Theorem 3, $|\xi|\le|v|+\omega$ in calibration and $|v|\le|\xi|+\omega$ in the new regime.

**What can go wrong.** On a plateau the calibrated residuals are zero while $\xi$ is not, so $r$ is too small. And $\omega$ is not observed: in practice we report $r$ and measure what is lost.

A constant-width interval fails once amplification has grown enough. The width of $I$ is the certificate: it is narrow where the shock error cannot start a cascade and wide where it can.

### Theorem 9. Exact rules against a learned simulator

Let the true outcome be nondecreasing in the shock and jump by $J$. Let every surrogate be $L$-Lipschitz in the shock, as a network of bounded weights is.

- Any such surrogate has an outcome that is wrong by at least $J^2/(4L)$ in total over the shocks around the jump, and an exact shock residual of at least $J/(2L)$ somewhere.
- A model with the exact rules and behaviour within shock distance $\omega$ has shock residual at most $\omega$ everywhere, and it can jump.

The surrogate's floor does not fall with more data, only with a larger $L$. The hybrid's slope comes from the rules, so it has no such floor. A threshold misplaced by $\omega$ costs it an outcome error of $J\omega$, so it wins while $\omega<J/(4L)$. Both floors are proved in [`backward-error.md`](backward-error.md) (Lean: `lipschitz_average_floor`, `radius_floor`).

### Starting against spreading

In the same model, errors $\delta\alpha$ and $\delta\lambda$ move

| | by |
| --- | --- |
| the outcome | $\dfrac{u\,\delta\alpha+x\,\delta\lambda}{1-\lambda-\delta\lambda}$ |
| the shock residual | $\dfrac{u\,\delta\alpha+x\,\delta\lambda}{\alpha+\delta\alpha}$ |

The outcome gradient in $\lambda$ grows like $(1-\lambda)^{-2}$. The shock gradient is $x/\alpha$, which grows like $(1-\lambda)^{-1}$ unless the cascade is limited by what can be sold. **One factor cancels, not both.** The method removes the amplification, not the size of the event.

## What it does not do

- **It needs a shock direction.** Theorem 6 holds if the noise really acts along it. If the noise is added to outcomes, ordinary absolute error is the efficient one.
- **It needs order for its best guarantee.** For chaotic or oscillating systems only Theorem 2 holds.
- **When nothing is amplified it changes nothing.** If $s$ is constant, the two losses are the same.
- **It does not make training convex.**

## Novelty

Searched on 2026-12-31: about 80 arXiv queries and several web searches, in machine learning, physics-based learning, neuroscience, econometrics, control and simulation. Many narrow queries returned nothing, which is weak evidence.

**Not found anywhere:** a rollout loss divided by the model's own shock sensitivity; the averaging identity of Theorem 1; the closed-form explaining shock of a threshold cascade used as a training loss; a conformal interval pushed through a simulator from shock residuals, with the transfer statement of Theorem 8.

**Closest, and to be cited:**

| Work | What it has | What differs |
| --- | --- | --- |
| Holl, Koltun and Thuerey, NeurIPS 2022 ([2109.15048](https://arxiv.org/abs/2109.15048)) | Replaces a simulator's gradient by an inverse solve in the network's outputs | Inverts what the network controls, through a *known* simulator. We invert an exogenous scalar, through a partly learned one |
| Schnell, Holl and Thuerey, ICLR 2022 ([2203.10131](https://arxiv.org/abs/2203.10131)) | Half-inverse gradients, a batch Jacobian to the power -1/2 | A second-order optimizer. No loss, no bound across horizons |
| Schnell and Thuerey, ICLR 2024 ([2405.02041](https://arxiv.org/abs/2405.02041)) | Stops part of the gradient through time | Changes the gradient. Ours is exact for a different loss |
| Eisenmann et al., NeurIPS 2023 ([2310.17561](https://arxiv.org/abs/2310.17561)) | Loss jumps at bifurcations, avoided by teacher forcing | Needs observed states |
| Bianchini et al., L4DC 2022 ([2112.06881](https://arxiv.org/abs/2112.06881)) | One-step error measured in inputs as well as outputs, near contact | One step, no rollout |
| Newey and Powell 1990 | The efficient weight for median regression | **Theorem 6 is theirs.** Ours is that the simulator supplies the weight |
| Haavelmo 1943 | Simultaneity bias | **Theorem 7 is his** |
| Ross 2011 | Kolmogorov distance at most $\sqrt{2C\,W_1}$ under a density bound $C$ | The step behind Theorem 5 for the exact residual |
| Lei et al. 2018 ([1604.04173](https://arxiv.org/abs/1604.04173)) | Conformal scores divided by a local scale | Our practical loss has that form as a score. The exact residual and the transfer do not appear there |
| Crandall and Tartar 1980 | Order-preserving maps are nonexpansive | The tool behind Theorem 3 |
| Gopakumar et al., ICML 2025 ([2502.04406](https://arxiv.org/abs/2502.04406)) | Conformal intervals from PDE residuals | The score is a violation of the equations, and the bounds stay in residual space. Ours is a shock, mapped back to outcomes |
| Farzaneh et al. 2026 ([2601.20090](https://arxiv.org/abs/2601.20090)) | Conformal sets for counterfactuals by inferring exogenous noise | Same mechanism in a language-model setting; no order, no transfer |
| Weak-constraint data assimilation, input-error identification | Explain data by the smallest input disturbance | They fit a disturbance per step. Theorem 2 shows what independent disturbances cost |

**What may be claimed:** the loss, Theorems 1 to 5 in this form, Corollary 1, and the transfer part of Theorem 8. Each proof is short. The claim is the package and what it does, not hard mathematics.
