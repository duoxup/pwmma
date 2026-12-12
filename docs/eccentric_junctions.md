# 偏心波导结的模式耦合系数

`RecWG` 和 `CirWG` 的 `x0, y0` 指定截面中心在同一个横向坐标系中的位置，单位为米。各段的轴线平行，矩形边分别平行于 $x,y$ 轴。每个接头要求一侧完整包含另一侧，允许内切。下文的包含情形用 $s$ 表示小孔径、$L$ 表示外波导，定义位移 $\boldsymbol d=\boldsymbol c_s-\boldsymbol c_L$。小孔径内的点 $\boldsymbol u$ 在外波导的局部坐标是 $\boldsymbol u+\boldsymbol d$。

## 四个模式块

项目的实值横向模场采用 $\boldsymbol e_H=\hat{\boldsymbol z}\times\nabla H$（TE）和 $\boldsymbol e_E=-\nabla F$（TM）。标量势包含 `waveguides` 的归一化常数，以及圆波导的模式符号 `plus_dir`。以小孔径模式为行时，几何耦合系数为

$$
C_{ij}(\boldsymbol d)=\int_{S_s}
\boldsymbol e_{s,i}(\boldsymbol u)\cdot
\boldsymbol e_{L,j}(\boldsymbol u+\boldsymbol d)\,dA .
$$

在小孔径的金属边界上，$\partial_n H_s=0$，$F_s=0$。分部积分得到以下四式。$k_s,k_L$ 分别是该对模式的横向截止波数，$\partial_\tau$ 是沿小孔径边界逆时针方向的切向导数，所有大波导势函数均在平移后的位置求值。

$$
\begin{aligned}
C_{HH}&=k_s^2\int_{S_s}H_s H_L\,dA, &
C_{EE}&=k_L^2\int_{S_s}F_s F_L\,dA,\\
C_{HE}&=\oint_{\partial S_s}F_L\,\partial_\tau H_s\,ds, &
C_{EH}&=0 .
\end{aligned}
$$

因此偏心可以激发同心对称性所禁止的耦合，但小孔径 TM 到外波导 TE 的几何重叠仍为零。交换端口时，公开接口返回 $C^T$。各段的模式阻抗由求解器在构造广义散射矩阵时引入。[Shen 与 MacPhie，偏心圆波导结，式 (5) 起](https://doi.org/10.1109/22.473192)

## 小矩形入大圆

MacPhie 与 Wu 处理了任意横向位移。把大圆的柱谐波写成角向平面波叠加，小矩形内的两个积分即可分离。沿用代码的负指数约定，令 $\hat{\boldsymbol k}_\alpha=(\cos\alpha,\sin\alpha)$，矩形局部左下角在圆坐标系中的位置为 $\boldsymbol p=\boldsymbol d-(a/2,b/2)$。每个角向采样项中的位置因子为

$$
\exp[-i k_L\hat{\boldsymbol k}_\alpha\cdot\boldsymbol p] .
$$

令 $G(v)=e^{-iv/2}\sin(v/2)/(v/2)$，$G(0)=1$。对一个边长归一化到 $[0,1]$ 的方向，余弦和正弦的积分分别为

$$
I_m^c(v)=\tfrac12[G(v-m\pi)+G(v+m\pi)],\qquad
I_m^s(v)=\tfrac1{2i}[G(v-m\pi)-G(v+m\pi)] .
$$

例如，外侧 TE 余弦极化、角向阶数为 $q$ 时，设 $v_x=k_L a\cos\alpha,\ v_y=k_L b\sin\alpha$，归一化因子乘积为 $N_sN_L$，则

$$
C_{HH}\simeq k_s^2 N_sN_L\,ab\,\frac{i^q}{P}
\sum_{\ell=0}^{P-1}\cos(q\alpha_\ell)
 e^{-ik_L\hat{\boldsymbol k}_{\alpha_\ell}\cdot\boldsymbol p}
 I_m^c(v_x)I_n^c(v_y),\qquad \alpha_\ell=2\pi\ell/P .
$$

代码取 $P=1000$，正弦极化用 $\sin(q\alpha_\ell)$。仅角向求和涉及离散近似，矩形内的积分有解析值，包括 $m=v=0$ 时的 $I_0^c=1$ 和 $I_0^s=0$。[MacPhie 与 Wu，1995](https://doi.org/10.1109/22.414538)

## 小圆入大圆

设小圆坐标为 $(r,\phi)$，位移的极坐标为 $(d,\theta)$，$U_q(\boldsymbol x)=J_q(k_L|\boldsymbol x|)e^{iq\arg\boldsymbol x}$。用 Graf 加法定理平移外圆的模式，有

$$
U_q(\boldsymbol d+\boldsymbol u)=\sum_{h=-\infty}^{\infty}
 J_{q-h}(k_Ld)e^{i(q-h)\theta}
 J_h(k_L r)e^{ih\phi}.
$$

与阶数为 $p$ 的小圆模式作角向积分时，仅需 $h=\pm p$ 两个谐波（$p=0$ 时只有常数项）。取实部和虚部给出余弦和正弦极化。因而 TE–TE 和 TM–TM 共用相同的角向投影，全部平移因子的自变量都是 **外圆模式的** $k_L d$。TE–TM 的边界项用 $\partial_\phi\cos(p\phi)=-p\sin(p\phi)$ 或 $\partial_\phi\sin(p\phi)=p\cos(p\phi)$。径向面积因子是 Lommel 积分 $\int_0^{R_s}r J_p(k_s r)J_p(k_L r)\,dr$，代码在截止波数相等时取解析极限。该处理适用于任意位移方位。[Shen 与 MacPhie，1995](https://doi.org/10.1109/22.473192)

## 小圆入大矩形

Wade 与 MacPhie 给出了居中圆孔的闭式模式匹配系数。这里的偏心推广来自矩形驻波的平移：将矩形模式展开为至多四项平面波，每项的波矢为 $\boldsymbol k=(\pm m\pi/a_L,\pm n\pi/b_L)$，其在小圆局部坐标下多出因子 $e^{i\boldsymbol k\cdot\boldsymbol d}$。等价地，把原有的矩形中心相位 $m\pi/2,n\pi/2$ 分别换为

$$
m\pi(1/2+d_x/a_L),\qquad n\pi(1/2+d_y/b_L).
$$

波矢的模长保持为 $k_L$，因此可直接复用原来的圆孔角向投影与 Lommel 积分。[Wade 与 MacPhie，1986](https://doi.org/10.1109/TMTT.1986.1133503)

## 小矩形入大矩形

取大矩形左下角为原点。小孔径的 $x$ 积分区间为 $[d_x+(a_L-a_s)/2,\ d_x+(a_L+a_s)/2]$，$y$ 区间将 $a,d_x$ 换成 $b,d_y$。例如 $C_{HH}$ 的 $x$ 向因子为

$$
\int_0^{a_s}\cos(m_s\pi t/a_s)\cos[m_L\pi(t+x_{\min})/a_L]\,dt .
$$

两个方向的积化和差积分给出闭式系数。实现用 sinc 函数计算和频与差频项，两个横向空间频率相等或极为接近时也能直接求值。偏移同时进入边界项的四条边。[Safavi-Naini 与 MacPhie，1982](https://doi.org/10.1109/TMTT.1982.1131379)
