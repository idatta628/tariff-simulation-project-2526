# Overview

This is the final version of our model that we (the ROP 2025-26 team) settled on, after some iterations. In this model, households and firms make economic choices under realistic market frictions and incomplete information, and the government levies a tariff.

## Model

There are three agent types: Household, Firm, and Government. There are a large finite number of Households, each with a slightly different factor endowment to capture the diversity of responses from consumers. There is a single Firm agent to represent a monopolistic firm - a choice made for its tractability and its relative accuracy to many industries being oligopolistic or monopolistic. And there is a single Government with a baked-in tariff choice.

Time passes in a set of discrete periods (integer values starting from 1). In each time period, Households supply their factor endowments (labor and capital) to the Firm. The Firm choose prices and the production of a domestic and international version of a "target good" and "composite good" (four goods in total), labeled $x_d, x_m, y_d, y_m$. Households then make consumption choices on these goods. (Factor prices are assumed to be fixed for tractability.) If applicable, the Government collects taxes and distributes them back into the economy (to reflect the value of government services and transfers). At the end of each period, Households and Firms adjust their expectations and information in preparation for the next period.

## Agents

### Households

Every household starts with an endowment of labor and capital $L_0, K_0 > 0$. The household's choice is given in two parts. First, they maximize the per-period utility function
$$u_t(x_d, x_m, y_d, y_m)=A(x_d, x_m)^\gamma A(y_d, y_m)^{1-\gamma}$$

subject to $\sum\limits_{g\in G} p_g g\leq I$ where $G=\{x_d, x_m, y_d, y_m\}$ and $I\geq0$ is an arbitrary income value. Here, $\gamma\in (0, 1)$ represents the income split between domestic and international spending, while $A(\cdot)$ is the Armington goods aggregator function given by 
$$A(g_d, g_m)=[\delta_g g_d^{\frac{\sigma_g-1}{\sigma_g}}+(1-\delta_g)g_m^{\frac{\sigma_g-1}{\sigma_g}}]^{\frac{\sigma_g}{\sigma_g-1}}$$

Here, $\delta_g\in (0, 1)$ represents the bias for domestic goods - higher values indicate higher preference for domestic goods. $\sigma_g\geq0$ represents the elasticity of substitution between $g_d$ and $g_m$. (Note, $g$ is an arbitrary good - we would plug in $x, y$ in this case.)

Solving this maximization problem gives the following formulas:

* $x_d = \frac{\delta_x p_{x_d}^{-\sigma_x}}{\delta_x p_{x_d}^{1-\sigma_x}+(1-\delta_x)p_{x_m}^{1-\sigma_x}}\cdot (\gamma I)$

* $x_m = \frac{(1-\delta_x) p_{x_d}^{-\sigma_x}}{\delta_x p_{x_d}^{1-\sigma_x}+(1-\delta_x)p_{x_m}^{1-\sigma_x}}\cdot (\gamma I)$

* $y_d = \frac{\delta_y p_{y_d}^{-\sigma_y}}{\delta_y p_{y_d}^{1-\sigma_y}+(1-\delta_y)p_{y_m}^{1-\sigma_y}}\cdot ((1-\gamma) I)$

* $y_d = \frac{(1-\delta_y) p_{y_d}^{-\sigma_y}}{\delta_y p_{y_d}^{1-\sigma_y}+(1-\delta_y)p_{y_m}^{1-\sigma_y}}\cdot ((1-\gamma) I)$

The second part of the choice involves setting $I$ for the period. As a heuristic, the Household keeps track of changes in their income in $\hat \pi_I$ (this is initially set at 0). Each period, the Household adjusts this expectation using $\hat \pi_I'=\lambda_I \pi_I+(1-\lambda_I) \hat \pi_I$ where $\pi_I$ is the most recent observed change in income. Notice that with perfect information update ($\lambda_I=1$), wage change updates are immediately calibrated to present changes. Thus, they forecast their income after the current period to be $\hat Y=(1+\hat \pi_I) Y$. The household then heuristically smooths out consumption over a defined lookback period $l\in \mathbb{N}$ so that $Y_{(l)}=\frac{1}{l+1}(Y+l\cdot \hat Y)$. The household finally chooses $I=\phi Y_{(l)}$, where $\phi$ is the marginal propensity to consume (by default, set it to 1). The household then consumes up to this threshold $I$, or up until they exhaust all their money. (The split between goods is established above.)


### Firms

Let $L_{tot}, K_{tot}$ be the total amount of labor and capital in the economy respectively. In each period, the firm has a maximum production capacity of $$Q_{max}=zL_{tot}^{\beta_L} K_{tot}^{\beta_K}$$ where $z>0$ represents total factor productivity (default value $z=1$) and $0 < \beta_L, \beta_K < 1$ are parameters representing the weight of factors in production (default $\beta_L=\beta_K=0.5$). Factors command fixed prices $w, r>0$ for labor and capital respectively (by default $w=r=1$).

For each good $g$, firms can choose how many goods of each type to produce. In doing so, the firm faces a marginal cost (in terms of units of production) given by
$$MC_g(q_g)=c[e^{-(\frac{1}{a}q_g+b)}+(\frac{1}{a}q_g+b)^4]$$

where $a>0, b\in \mathbb{R}, c>0$ are parameters to adjust the functional form. Here, we set our default parameters to $a=5, b=-1.5, c=1$. This gives us a convex function which looks rather like a lopsided upward-facing parabola with a minimum around $q_g=10$. We can then define
$$TC_g(q_g)=F_g+\int\limits_0^{q_g} MC_g(t)dt$$
where $F_g\geq 0$ is the fixed cost of producing good $g$ (by default, let all $F_g=0$). Let $Q=\sum\limits_g TC_g(q_g)$ be the total amount of production used to produce goods. The firm then only pays for the amount of production value used, i.e. $C=\frac{Q}{Q_{max}} (wL_{tot}+rK_{tot})$.

Firms also set prices for each good $g$. Naturally, revenue is given by $R_g=p_g \hat q_g$, where $\hat q_g=\max(q_g, d_g)$ is the amount of good $g$ sold on the market (either bottlenecked by chosen production or market demand). For simplicity's sake, we assume that firms do not carry over inventories and that they are able to directly observe $d_g$ irrespective of supply-demand imbalances. Thus, net profit per good is given by $$\pi_g (q_g)=R_g(q_g)-TC_g(q_g)$$
which has derivative $\pi'_g(q_g)=p_g-MC_g(q_g)$.

To adjust towards net zero inventories and net zero profits, the Firm alternates between adjusting production quantities and production prices. On odd-numbered periods, for each good $g$, the Firm chooses a new level of production $$q_g'=q_g+\eta_q \pi_g'(q_g) \cdot \text{sign}[\pi_g(q_g)]$$ where $\eta_q$ is the learning rate for quantities (by default it's 0.1).

If $\sum\limits_{g\in G} TC_g(q_g')>Q_{max}$, reduce all $q_g'$ by a small factor (e.g. 0.99) until the production is within total capacity. On even-numbered periods, the firm notices $I_g=q_g-d_g$ where $d_g$ is the amount of goods demanded for that period. New prices are determined by $$p_g'=p_g\times (1+\eta_p \tanh(I_g))$$ where $\eta_p$ is the learning rate for prices (by default it's 0.05).

## Government

The government has $\tau_x, \tau_y$ to refer to the tariff rate on the target good ($x$) and composite good ($y$). (By default, set $\tau_x=\tau_y=0.25$.) The government also has $START, END \in \mathbb{N}$ to refer to when the tariff starts and ends. Finally, the Government has an efficiency parameter $E\in [0, 1]$ that determines what percentage of tax revenue is returned as transfers (the rest is used for government services and the like). If $END$ is not defined but $START$ is, the tariff lasts indefinitely once enacted.

While a tariff on good $g$ is active, the marginal cost for the international version of good $g$ is uniformly multiplied by $1+\tau_g$. For example, with $\tau_x=0.25$, we get $MC_x(q_x) \to MC'_x(q_x)=1.25 MC_x (q_x)$.