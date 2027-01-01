# Fragility memory: a world model whose hidden state is who fails next

**Status, 2027-01-01: proposal, not agreed by the authors.** Theory for the architecture in [`ml-contributions/fragility-memory/`](../ml-contributions/fragility-memory/README.md). Every statement below is checked numerically by [`fragility_memory_checks.py`](fragility_memory_checks.py) and its main inequality is proved in Lean ([`lean/FragilityMemory/`](lean/README.md#fragility-memory)). The proofs are short. The claim is the architecture and what it guarantees, not new mathematics.

## The problem

Forced selling happens when a price crosses someone's private limit. Nobody sees the limits. They see prices, totals, and what failed.

A sequence model trained on such data learns "a fall of this size gives failures of that size". Crashes are rare, so it has to guess what happens at sizes it never saw. The fix is to change what the model remembers. **Remember the people, not the past prices.**

## The layer

The hidden state is a population: $M_t(\ell)\ge0$ is the share of the open total held by agents who fail when the signal reaches level $\ell$. One step, given the signal's path and the observed total:

| Operation | Rule | Learned |
| --- | --- | --- |
| **Read** | Agents the signal crossed fail with probability $\pi$: $y_t=\pi_t\sum_{\ell\ \text{crossed}}M_t(\ell)$ | $\pi$: a scale, a speed law against the running price of the last 5 and 30 minutes, and a level learned from past failures (Theorem 6) |
| **Erase** | Exactly the mass that failed leaves | nothing |
| **Correct** | What failed, $y$, against what should have, $o$, rescales the crowd near the level reached by $(a+y)/(a+o)$, fading with distance | the strength $a$ and the reach |
| **Decay** | Survivors leave quietly | a rate per distance |
| **Move** | The price moves; every distance changes with it | nothing |
| **Write** | New mass enters so that the total matches the observed total | a kernel $K$ over distances |

It has 106 parameters and none belongs to a single market. Distances are not stored per agent: they follow from where the agent entered and where the signal is now.

## Results

Notation: $q_t(\ell)$ is the share of agents at $\ell$ still there after step $t$, $k_t(\ell)$ the share that fails, $k+q\le1$. $w_s$ is the mass written at $s$ and $b_s$ the signal level then.

### Theorem 1. The layer is attention over past entries, and every entry is spent at most once

$$y_t=\sum_{s<t}w_s\,A_{t,s},\qquad A_{t,s}=\sum_\ell K(b_s-\ell)\,k_t(\ell)\!\!\prod_{s<r<t}\!q_r(\ell),\qquad \sum_tA_{t,s}\le1 .$$

If failure is certain and nobody leaves, $A_{t,s}=F(D_{s,t})-F(D_{s,t-1})$, where $D_{s,t}$ is the running drawdown since $s$ and $F$ the cumulative kernel.

**Proof.** Unroll $M_{t+1}=q_tM_t+w_tK(b_t-\cdot)$ and exchange the sums. For the last part, $k\prod q$ telescopes because $k\le1-q$. $\square$

Softmax attention normalises over what is looked at. Here the sum runs over time for each memory: what has failed cannot fail again.

### Theorem 2. Long rollouts do not blow up

Let those who fail or leave be replaced by fresh draws from $K$, and let at most a share $c<1$ survive a step. Two states driven by the same signal satisfy $\lVert M_{t+1}-M'_{t+1}\rVert_1\le c\,\lVert M_t-M'_t\rVert_1$. If each step adds an error of at most $e$, the distance stays below $e/(1-c)$ at every horizon, up to a vanishing part of the initial one. Every stress test read from the state has an error of at most that distance.

**Proof.** The difference $d$ sums to zero. Write $a=\sum qd$. Then $\sum|qd-aK|\le\sum q|d|+|a|=\sum q(|d|\pm d)\le c\sum(|d|\pm d)=c\sum|d|$. $\square$

### Theorem 3. Calm data determine crashes

**(a) A crash is a composition of calm moves.** With nothing written in between, a fall through $A\cup B$ makes the same mass fail as a fall through $A$ and then $B$.

**(b) What a slow decline shows.** If the signal falls one level per step, the failures are $y_t=\sum_{s<t}w_sK(t-s)$: step $i$ shows distance $i$ for the first time.

**(c) Calm to crash.** Fit $\hat K$ on one slow decline of $m$ levels with an error of at most $\varepsilon$ per step. The decline starts from an empty state into which $w_0$ enters at the top, moves one level per step, failure is certain when a level is crossed, and nobody leaves quietly. Let $w_0$ outweigh the mass added on the way down by $\gamma>0$. Then on **every** later path that presents distances $1,\dots,m$, including a fall of $n$ levels in one step,

$$|\hat y-y|\ \le\ n\,\frac{\varepsilon}{\gamma}\,\sum_sw_s .$$

**Proof.** (b) gives a lower-triangular system in $K$ with diagonal $w_0$. By induction on the distance, $w_0|e_i|\le\varepsilon+(w_0-\gamma)\,\varepsilon/\gamma$, so $|e_i|\le\varepsilon/\gamma$. Theorem 1 is linear in $K$ with weights at most one, so each crossed level adds at most $\varepsilon/\gamma$ per unit written. $\square$

The error grows with the *size* of the crash, not with how far it lies outside the training data. A free-form model has no such bound: calm data say nothing about what it does at a step size it never saw.

**What the theorem needs and what the data give.** Failure is certain in the theorem. With a known constant failure probability $\pi$ for those crossed, $\varepsilon$ becomes $\varepsilon/\pi$. On the exchange data $\pi$ grows with crossing speed and crash speeds are above every calm speed, so the speed law is an extrapolation that the theorem does not cover. Depth is covered. The condition on $\gamma$ is sufficient, not necessary, and is not checked on real data.

### Theorem 4. With feedback

Let failures push the signal by $L$ per unit of mass and let $D(d)$ be where the cascade stops after a shock $d$. If two maps differ by at most $e$ in the push they give at every depth, then $\hat D(d-e)\le D(d)\le\hat D(d+e)$. With Theorem 3, $e=L\,n\,\varepsilon/\gamma\cdot\sum w$. No condition on the branching ratio is needed.

**Proof.** The bracket for amount errors in [Theorem B](backward-error.md). $\square$

Near a wall the two ends can be far apart. That is honest: a small error in the map can decide whether the cascade runs. The exchange benchmark takes the price path as given, so this result is not tested there.

### Theorem 5. Small failures in calm times repair a wrong crowd

Let the true crowd be $\xi$ times the modelled one, for an unknown $\xi$. The layer expects $o_t$ to fail, sees $y_t=\xi_to_t$, and rescales by $(a+y_t)/(a+o_t)$. Then

$$\xi_T-1=(\xi_0-1)\prod_{t<T}\frac{a}{a+y_t},\qquad|\xi_T-1|\le\frac{|\xi_0-1|}{1+\sum_ty_t/a}.$$

**Proof.** $\xi\,\frac{a+o}{a+\xi o}-1=(\xi-1)\frac{a}{a+\xi o}$. Multiply over steps, and use $\prod(1+x_t)\ge1+\sum x_t$. $\square$

Theorem 3 says the kernel learned in calm times carries over to a crash. Theorem 5 covers what Theorem 3 cannot: a crowd that has changed since training. Its error shrinks with everything that has failed since, and small falls are enough. The rule is the posterior mean of a Gamma-Poisson model, which is standard. The theorem treats the whole crowd as off by one factor, sees failures without noise and writes no new mass. The layer's correction fades with distance.

### Theorem 6. One crash must not decide the level for months

The layer scales its failure probability by a level, $\rho=(a+Y)/(a+B)$: failures seen over failures expected. Both sums gain $y_t$ and $b_t$ at each step and are then multiplied by $e^{-cb_t}$, so evidence fades with *exposure*, not only with time.

- **(a)** $B\le1/c$ always. No event can outweigh everything else.
- **(b)** If the market has level $r$ from now on, then after an exposure of $E$
$$|\rho-r|\ \le\ \frac{a\,|1-r|+e^{-cE}\,|Y_0-rB_0|}{a+B}.$$
- **(c)** With $c=0$ and a crash of exposure $B_0$ at level one, in a market whose level is zero from then on, $\rho\ge\frac12$ until the exposure since reaches $a+B_0$.

**Proof.** (a) $(1/c+b)\,e^{-cb}\le1/c$ because $1+cb\le e^{cb}$. (b) $Y-rB$ gains nothing and is multiplied by $e^{-cb_t}$ at each step. (c) $Y$ stays at $B_0$ and $B$ grows by the exposure. $\square$

This came from a failure. In the first version one crash filled the evidence, and the layer went on predicting forced sales for days in a market that had none. The statement is elementary, and discounting evidence is standard. What it explains is why the discount has to run in exposure.

## What this is not

- **Not a forecast of prices.** The model answers: given this price path, who fails? That is a stress test.
- **Not identification of single traders.** Only the distribution is recovered, and only where past falls reached.

## Novelty log (searched 2027-01-01: about 65 arXiv queries and three web searches, across ML, finance, physics and population biology)

| Prior work | What it has | What it does not have |
| --- | --- | --- |
| [First Passage Attention](https://arxiv.org/abs/2610.22714) (Liu, October 2026) | **Closest.** Attention whose keys die when a learned walk dips below their level; a head-dimension lower bound; language models | A distribution over levels, output of what dies, conservation, totals as input, any guarantee from calm to extreme data |
| [Preisach Attention](https://arxiv.org/abs/2605.23603) and [The Extremum Stack](https://arxiv.org/abs/2606.05245) (Frydrych, 2026) | Relays with learned fixed thresholds as a sequence layer; the extremum stack as minimal memory | A state that is written over time, conservation, experiments |
| [MC-LSTM](https://arxiv.org/abs/2101.05186) (Hoedt et al., ICML 2021) | **A recurrent layer whose state conserves mass**, with peak flows in hydrology as its success | Any order among the cells: no distance to failure, no signal that sweeps through them, no bound from calm to extreme data |
| [Hidden spiking neurons](https://arxiv.org/abs/2205.13493) (Wang et al., 2022), and the population equations behind it | A latent population of unobserved units whose output is the share that fires | A threshold population that meets a known signal, entries from observed totals, forecasts of extremes |
| Preisach models and networks ([review](https://arxiv.org/abs/2611.23240)) | Hysteresis as a fixed density of thresholds | Entries, exits, population accounting |
| Industry liquidation heatmaps ([Coinglass](https://www.coinglass.com/LiquidationHeatMap/PERP), [Bookmap](https://bookmap.com/blog/liquidation-maps-explained-crypto-futures)) | The same picture, drawn with assumed leverage | Learning, validation, exits. We run it as an ablation |
| [Grinblatt and Han](https://www.nber.org/papers/w8734) | A turnover-weighted average purchase price | A distribution of failure levels, failures as data |
| Threshold contagion and its learnability ([2205.03750](https://arxiv.org/abs/2205.03750)) | Learning thresholds on a graph from node states | Aggregates only, entries over time |
| Particles interacting through hitting times ([1805.11678](https://arxiv.org/abs/1805.11678), [2307.10800](https://arxiv.org/abs/2307.10800)) | The same feedback as a mean-field equation | Learning, data |
| Tipping-point extrapolation ([2207.00521](https://arxiv.org/abs/2207.00521), [2312.06283](https://arxiv.org/abs/2312.06283)) | Extrapolating smooth dynamics in a known parameter | Hidden populations |
| Liquidation cascades in perpetuals ([2608.03616](https://arxiv.org/abs/2608.03616), [2607.27070](https://arxiv.org/abs/2607.27070)) | Measuring branching and warning signals | A predictive model of who fails |

**Claimed, as a package:** a recurrent layer whose state is a population ordered by distance to failure, swept by a known signal, whose output is what fails; learned from totals alone; run blind through a stress path; with a calm-to-crash bound. **Not claimed:** a conserved recurrent state as such (MC-LSTM), latent populations whose output is what fires (neuroscience), attention by running extrema, memory lower bounds, the heatmap picture, triangular inversion, contraction of Markov kernels, or discounting evidence.

A second search on 2027-01-01 (18 arXiv queries on the blind run, the speed law, exposure discounting and conserved recurrent states) found MC-LSTM and hidden spiking neurons, which the first search had missed. They narrowed the claim.
