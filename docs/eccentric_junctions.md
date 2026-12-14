# 偏心波导结的模式耦合系数

`RecWG` 和 `CirWG` 的 `x0, y0` 指定截面中心在同一个横向坐标系中的位置，单位为米。各段的轴线平行，矩形边分别平行于 $x,y$ 轴。两圆截面允许部分重叠，涉及矩形的接头要求一侧完整包含另一侧，允许内切。下文的包含情形用 $s$ 表示小孔径、$L$ 表示外波导，定义位移 $\boldsymbol d=\boldsymbol c_s-\boldsymbol c_L$。小孔径内的点 $\boldsymbol u$ 在外波导的局部坐标是 $\boldsymbol u+\boldsymbol d$。

## 部分重叠的圆波导

设两圆半径为 $R_1,R_2$，圆心距为 $d$。当 $|R_1-R_2|<d<R_1+R_2$ 时，两段在同一平面直接对接，公共孔径 $\Omega$ 为两圆交集，其余部分默认为理想导体。有限电导率端面见[端面损耗模型](junction_surface_loss.md)。外切或分离时没有开口。内切和嵌套情形使用下文的圆孔公式。

沿圆心连线取公共区间中点为原点，该区间半长为 $a=(R_1+R_2-d)/2$。以两圆交点分隔积分弧段，将参考圆盘按各方向的边界半径缩放到 $\Omega$。映射 $F$ 的雅可比矩阵为 $J$，参考圆模式 $\boldsymbol w_k$ 按 $\boldsymbol u_k(F(\boldsymbol x))=J^{-T}\boldsymbol w_k(\boldsymbol x)$ 变换以保持孔径边缘的零切向电场。两侧的投影矩阵分别为

$$
(P_i)_{mk}=\int_\Omega \boldsymbol e_{im}\cdot\boldsymbol u_k\,dA,\qquad
W=\begin{bmatrix}Z_1^{-1/2}P_1\\ Z_2^{-1/2}P_2\end{bmatrix}.
$$

其中 $Z_i$ 为对角模式阻抗矩阵。用同一组孔径基函数检验切向磁场连续性，按项目的波幅约定得到结面散射矩阵

$$
S=\overline{2 W (W^T W)^{-1} W^T-I}.
$$

程序以线性求解实现该式。孔径场为实值基函数，式中的转置为普通转置。投影只随几何与截断变化，扫频时可复用。默认孔径阶数取两端较小模式数的 $5/8$ 向上取整，窄孔径时按 $a$ 和两端保留的最大横向波数限制阶数，并尽可能保留成对极化。

在半径 4.2 mm、每段长 5 mm 的等半径接头上，26 GHz 的双极化反射已与 CST 对比。小偏移下的弱反射对截断敏感，例如沿 $y$ 偏移 0.1 mm 时，每端 513 个模式下 TE$_{11}^{S}$ 幅度比 CST 低约 2.57 dB，增至 2048 个模式后差约 0.60 dB。不同半径及大偏移场景应单独检查收敛性。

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

CPU 和 GPU 使用相同的实数矩阵乘法计算角向求和。令 $s_\pm=\mathrm{sinc}[(v\pm m\pi)/(2\pi)]$，其中 $\mathrm{sinc}(x)=\sin(\pi x)/(\pi x)$。提取方向积分的相位后，

$$
I_m^c(v)=e^{-iv/2}i^m\frac{s_-+(-1)^m s_+}{2},\qquad
I_m^s(v)=e^{-iv/2}i^{m-1}\frac{s_--(-1)^m s_+}{2}.
$$

两个方向的中点相位与左下角相位合并，剩下中心偏移 $\xi=k_L\hat{\boldsymbol k}_\alpha\cdot\boldsymbol d$。记 $p=q+m+n$，$\operatorname{Re}(i^p e^{-i\xi})$ 按 $p\bmod 4$ 依次取 $\cos\xi,\sin\xi,-\cos\xi,-\sin\xi$。TM–TM 项还需乘 $-1$，因为两个正弦积分各带一个 $i^{-1}$。同心时 $\sin\xi=0$，这部分求和可直接省略。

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
