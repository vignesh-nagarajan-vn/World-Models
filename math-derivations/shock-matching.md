# Shock matching: training world models in the space of their shocks

**Status, 2026-12-31: proposal, not agreed by the authors.** A training method for partly known world models, with the results that explain it. Numerical checks: [`shock_matching_checks.py`](shock_matching_checks.py). Lean proofs: [`lean/`](lean/README.md). Benchmarks: [`ml-contributions/shock-matching/`](../ml-contributions/shock-matching/README.md).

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

- **(M) Order.** $\partial_xF\ge0$ and $\partial_cF\ge0$. More shock never lowers any state. This holds for fire sales, contagion, epidemics, congestion and cooperative circuits.
- **(P) Ports.** $|\partial_{\theta}F_j|\le\Lambda\,\partial_cF_j$ for every coordinate $j$. A learned part acts only where a shock can act. The designer meets it by choosing which inputs $c$ shifts.

Write $\rho_{r,j}=\partial_\theta F_{r,j}/\partial_cF_{r,j}$ for the **one-step ratio**: how much shock a change in $\theta$ is worth at step $r$.

## Results

### Theorem 1. The gradient is an average

Under (M), for every outcome and horizon,

$$\frac{\partial_\theta y}{\partial_c y}=\sum_{r<T}\sum_j w_{r,j}\,\rho_{r,j},\qquad w\ge0,\quad\sum w=1.$$

So under (P) the gradient of the shock loss is at most $\Lambda$, **at every horizon and every branching ratio**. It cannot explode, and it cannot vanish unless the one-step ratios cancel.

**Proof.** Both sensitivities obey the same linear recursion, $a_{t+1}=J_ta_t+\partial_\theta F$ and $s_{t+1}=J_ts_t+\partial_cF$ with $J_t\ge0$. Unrolling gives $a_T=\sum_rG_r\,\partial_\theta F_r$ and $s_T=\sum_rG_r\,\partial_cF_r$ with the same $G_r\ge0$. Put $w_{r,j}=G_{r,j}\partial_cF_{r,j}/s_T$. $\square$

**Equilibria.** If $x=g(x,c,\theta)$ is solved to its fixed point, the same holds with $G=(I-J)^{-1}\ge0$. The amplification $(I-J)^{-1}$ is in both and cancels. For the outcome loss it stays.

### Theorem 2. Without order

Drop (M). Let $m_t$ be the response of the *majorant* system, $m_{t+1}=|J_t|m_t+|\partial_cF|$. Then $|\partial_\theta y|\le\Lambda m$. Dividing by $m$ bounds the gradient for any model. For monotone systems $m=s$. Otherwise the bound can be loose, and the gradient can vanish.

**The likelihood alternative is worse.** With an independent shock at each step, a Kalman-type likelihood divides by $p=(\sum_rg_r^2)^{1/2}$, where $g_r$ is the response to shock $r$. That leaves $|\partial_\theta y|\le\Lambda\sqrt T\,p$, and $\sqrt T$ is attained.

### Theorem 3. No jumps in the loss

Let $v_\theta(u,y)$ be the exact shock residual: the response reaches $y$ just above $u+v$ and not below. If a change $\theta\to\theta'$ moves each step by a shock shift of at most $\omega$, then

$$|v_\theta(u,y)-v_{\theta'}(u,y)|\le\omega$$

for every outcome, at every horizon, through every discontinuity. For the outcome loss no such bound exists: it can move by a full jump $J$ for any $\omega>0$.

**Proof.** The one-step shift lifts to whole rollouts by [Theorem A](backward-error.md), giving $y_\theta(u-\omega)\le y_{\theta'}(u)\le y_\theta(u+\omega)$. Invert both monotone responses. $\square$

### Theorem 4. Exact cascades can be trained without simulating them

Agents $i=0,1,\dots$ sorted by threshold $h_i$ sell $q_i$ each once the drop reaches $h_i$. Impact is $L$, and $Q_i=\sum_{j<i}q_j$. The first $k$ agents all sell if and only if

$$u\ \ge\ \max_{i<k}\,(h_i-LQ_i).$$

The right side is the shock that explains an outcome of $k$ sales. It is a sort and a running maximum. Its derivative is exact: $1$ on the threshold of the one agent who set the maximum, $-Q_i$ on $L$. The derivative of the simulated outcome is zero almost everywhere.

### Theorem 5. Small shock loss, small outcome error

Let $u$ have density at most $\bar p$, and let the model's outcome be monotone in $u$ with range $R$. If the truth is explained by shock residuals with mean $\mathbb E|v|=\varepsilon$, then

$$\mathbb E\,|y_\theta-y^{\rm true}|\ \le\ 2R\sqrt{\bar p\,\varepsilon}.$$

No horizon, branching ratio or slope appears. The bound is attained by one misplaced jump.

**Proof.** Fix a level $\ell$ that the model crosses at shock $a_\ell$. Model and truth lie on different sides of $\ell$ only if $|u-a_\ell|\le|v(u)|$. If this happens with probability $m$, then $\varepsilon\ge\mathbb E[|u-a_\ell|;\text{it happens}]\ge m^2/(4\bar p)$, because a density of at most $\bar p$ cannot put more mass closer to $a_\ell$. So $m\le2\sqrt{\bar p\varepsilon}$. Integrate over the $R$ levels. $\square$

This improves [Theorem C](backward-error.md), which needs the *largest* residual. Here the training loss itself is enough.

### Theorem 6. The weights are the efficient ones

Suppose outcomes are $y_{\theta_0}(\xi)$ with a shock error $\xi$ of median zero and density $f(0)$ at zero. Among all weighted absolute-error losses, shock matching has the smallest asymptotic variance, $\frac1{4f(0)^2}\mathbb E[\bar\rho\bar\rho^\top]^{-1}$ with $\bar\rho=\partial_\theta y/\partial_cy$.

**Why.** The outcome's density at its median is $f(0)/s$, and weighting by that density is efficient for median regression (Newey and Powell 1990). This is their theorem. Ours is that the known rules give the weight for free.

**The loss is unbounded.** Take $y=\alpha u/(1-\lambda)$ with $\lambda$ uniform on $[0,1-\epsilon]$. The second moment of the outcome gradient is $1/\epsilon-1$, up to a constant. As $\epsilon\to0$ it diverges, and the outcome-loss estimator loses its $\sqrt n$ rate. The shock gradient stays at $u/\alpha$.

### Theorem 7. Accurate one-step fits can be wrong

Let $x=\alpha u+\lambda x+e$, where $e$ is noise in the shock. Fitting the one-step equation by least squares returns

$$\hat\lambda=\lambda+(1-\lambda)\frac{\mathbb E e^2}{\alpha^2\mathbb Eu^2+\mathbb Ee^2},$$

at any sample size. The noise moves the outcome, and the outcome is also the input. This is simultaneity bias (Haavelmo 1943). Shock matching takes its gradient at the model's own rollout, which does not contain $e$, so it is consistent.

### Theorem 8. A certificate that survives a change of regime

Take held-out outcomes, compute their exact shock residuals $v_i$ (the shift at which the model reaches the outcome), and let $r$ be the $\lceil(1-\alpha)(n+1)\rceil$-th smallest $|v_i|$. For a new context with shock $u$ report

$$I=\big[y_\theta(u-r),\;y_\theta(u+r)\big].$$

- **Same regime.** $I$ covers with probability at least $1-\alpha$. This is split conformal prediction with $|v|$ as the score. Order makes the set of outcomes with $|v|\le r$ an interval.
- **Any other regime.** Let the truth be $y^*(u+\xi)$, with $\xi$ of the same law in both regimes, and let the model be within shock distance $\omega$ of the truth in both. Then the interval for $r+2\omega$ covers with probability at least $1-\alpha$, whatever the amplification in the new regime.

**Why.** By Theorem 3, $|v-\xi|\le\omega$ in both regimes. So $|v|\le r$ in calibration implies $|\xi|\le r+\omega$, and $|\xi|\le r+\omega$ in the new regime implies $|v|\le r+2\omega$.

A constant-width interval fails once amplification has grown enough. The width of $I$ is the certificate: it is narrow where the shock error cannot start a cascade and wide where it can.

### Theorem 9. Exact rules against a learned simulator

Let the true outcome jump by $J$ at some shock. Let every surrogate be $L$-Lipschitz in the shock, as a network of bounded weights is.

- Any such surrogate has an outcome that is wrong by at least $J^2/(4L)$ in total over the shocks around the jump, and an exact shock residual of at least $J/(2L)$ somewhere.
- A model with the exact rules and behaviour within shock distance $\omega$ has shock residual at most $\omega$ everywhere, and it can jump.

The two share everything but the rules. The first floor does not fall with more data. It falls only with $L$, which has to grow. Both floors are proved in [`backward-error.md`](backward-error.md) (Lean: `lipschitz_average_floor`, `radius_floor`).

### Starting a cascade against spreading it

In the same model, errors $\delta\alpha$ and $\delta\lambda$ move

| | by |
| --- | --- |
| the outcome | $\dfrac{u\,\delta\alpha+x\,\delta\lambda}{1-\lambda-\delta\lambda}$ |
| the shock residual | $\dfrac{u\,\delta\alpha+x\,\delta\lambda}{\alpha+\delta\alpha}$ |

The multiplier is gone from the second. A branching error costs $x/u$ times as much as a start error, where $x/u$ is the multiplier that *occurred*. Since $x=\alpha u/(1-\lambda)$, the outcome gradient in $\lambda$ grows like $(1-\lambda)^{-2}$ and the shock gradient like $(1-\lambda)^{-1}$, or stays bounded when the cascade is limited by what can be sold.

**So the method removes the amplification, not the size of the event.** Its $\Lambda$ in Theorem 1 contains $x$.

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
| Crandall and Tartar 1980 | Order-preserving maps are nonexpansive | The tool behind Theorem 3 |
| Gopakumar et al., ICML 2025 ([2502.04406](https://arxiv.org/abs/2502.04406)) | Conformal intervals from PDE residuals | The score is a violation of the equations, and the bounds stay in residual space. Ours is a shock, mapped back to outcomes |
| Farzaneh et al. 2026 ([2601.20090](https://arxiv.org/abs/2601.20090)) | Conformal sets for counterfactuals by inferring exogenous noise | Same mechanism in a language-model setting; no order, no transfer |
| Weak-constraint data assimilation, input-error identification | Explain data by the smallest input disturbance | They fit a disturbance per step. Theorem 2 shows what independent disturbances cost |

**What may be claimed:** the loss, Theorems 1 to 4, Theorem 5 in this form, and the transfer part of Theorem 8. Each proof is short. The claim is the package and what it does, not hard mathematics.
