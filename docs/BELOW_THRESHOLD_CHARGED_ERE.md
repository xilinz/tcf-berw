# Below-threshold continuation of the charged effective-range function

A calibration with a bound level constrains the smooth remainder on both
sides of threshold. This note derives the continuation of the charged
effective-range function used by the [separable solver](../tcf_berw/core/separable_free_K.py).
Phase shifts are reported only for positive relative energy.

## 1. Above-threshold convention

With `k = sqrt(2 M_R E)`, `eta = M_R alpha_c / k`, `rho = k r`, the code uses
*rescaled* Coulomb functions (`coulomb_funcs.mycoulfg_rescaled`)

    f_L(eta,rho) = F_L(eta,rho) / C_L(eta) * eta^(L+1)
    g_L(eta,rho) = G_L(eta,rho) * C_L(eta) / eta^L

where `C_L(eta)` is the Coulomb barrier factor (`mp.coulombc`).  For the
separable potential with form factor `g~(r)` the free-space solver builds

    O      = <g~ | f_L>_outer
    Re_Jc  = -(4/alpha_c) <g~ g_L | <g~ f_L>_inner >_outer
    Im_Jc  = -(2 M_R / k) C_L^2(eta) eta^(-2L-2) O^2
    cot d  = (1 - lam Re_Jc) / (lam Im_Jc)

and assembles the effective-range function as

    K_C = C_scale * cot d + H_term
    C_scale = [C_L(eta) (2L+1)!!]^2 k^(2L+1)
    H_term  = k^(2L+1) * 2 eta * v_L(eta) * Re h(eta)
    v_L(eta) = prod_{j=1..L} (1 + eta^2/j^2)
    h(eta)   = psi(i eta) + 1/(2 i eta) - log(i eta)

## 2. The identity that removes `C_L` from the problem

The ratio that actually multiplies the dynamics is

    C_scale / Im_Jc
      = [C_L (2L+1)!!]^2 k^(2L+1) / [ -(2 M_R/k) C_L^2 eta^(-2L-2) O^2 ]
      = -[(2L+1)!!]^2 (k eta)^(2L+2) / (2 M_R O^2)

and because `k * eta = M_R alpha_c` is **energy-independent**,

    C_scale / Im_Jc = -[(2L+1)!!]^2 (M_R alpha_c)^(2L+2) / (2 M_R O^2)     (*)

`C_L(eta)` cancels identically and no explicit `k^(2L+1)` survives.  Verified
against the code at L = 0, 2 and E = 0.5 - 20 MeV: relative agreement
`<= 1.6e-16`.  Equivalent closed form of the whole observable:

    K_C = -[(2L+1)!!]^2 (M_R alpha_c)^(2L+2) / (2 M_R O^2) * (1/lam - Re_Jc)
          + H_term                                                        (**)

We continue the rescaled expression below threshold through `O`, `Re_Jc` and
`H_term`. This avoids evaluating the Coulomb barrier factor at complex momentum.

## 3. Below threshold

Set

    kappa    = sqrt(2 M_R |E|),   k    = i kappa
    eta_k    = M_R alpha_c / kappa,  eta = -i eta_k
    rho_k    = kappa r

Each ingredient continues to a **manifestly real** object.

### 3.1 Regular solution

    phi_L(r) = (eta_k rho_k)^(L+1) e^(rho_k) 1F1(L+1-eta_k, 2L+2, -2 rho_k)

By Kummer's transformation this equals `(eta_k/2)^(L+1) M_{-eta_k,L+1/2}(2 rho_k)`,
i.e. the Whittaker-M solution — regular at the origin like `r^(L+1)`.

*Check.* `f_L(+|E|)` and `phi_L(-|E|)` are one analytic function evaluated at
`+/-E`, so they must agree at threshold and differ at first order in `|E|`.
Measured at r = 1.5 fm: relative difference 3.25e-2, 3.21e-3, 3.20e-4, 3.20e-5
at |E| = 1, 0.1, 0.01, 0.001 MeV (L=0) — clean linear scaling, confirming the
continuation.

### 3.2 Irregular solution and its normalization

The Wronskian of the rescaled pair above threshold is, remarkably,

    W_r[f_L, g_L] = -M_R alpha_c

**independent of both E and L** (measured `-0.2777777378` = `-M_R alpha_c` at
every L and E tested) — the rescaling in Sec. 1 was constructed to make it so.
Imposing the *same* constant below threshold fixes the irregular solution with
no matching fudge:

    chi_L(r) = N_L(eta_k) W_{-eta_k, L+1/2}(2 rho_k)
    N_L(eta_k) = 2^L eta_k^(-L) Gamma(L+1+eta_k) / Gamma(2L+2)             (***)

`W` is the exponentially decaying Whittaker function, so `chi_L` is the
bound-state-like irregular solution.

*Checks.* `N_L` obtained numerically from `W_r[phi,chi] = -M_R alpha_c` agrees
with (***) to `<= 3.5e-31` for L = 0..4 at |E| = 0.5 and 4 MeV, and is
r-independent to 15 digits (r = 0.5 - 8 fm) — i.e. the Wronskian is genuinely
constant, as required for two solutions of the same ODE.

### 3.3 The remaining scalar factors

    h(-i eta_k) = psi(eta_k) + 1/(2 eta_k) - log(eta_k)        exactly real
    v_L(-i eta_k) = prod_{j=1..L} (1 - eta_k^2/j^2)            real
    k^(2L+1) eta = (-1)^(L+1) kappa^(2L+1) eta_k               real

Measured `|Im h| = 0` identically at eta_k = 0.3, 1, 3, 8.
Note `v_L` below threshold can *vanish* (eta_k = j) and change sign — that is
physical, not a failure.

### 3.4 Assembled result

    O_k   = <g~ | phi_L>_outer
    J_k   = -(4/alpha_c) <g~ chi_L | <g~ phi_L>_inner >_outer
    K_C(E<0) = -[(2L+1)!!]^2 (M_R alpha_c)^(2L+2) / (2 M_R O_k^2)
               * (1/lam - J_k)  +  H_k
    H_k   = Re[ (i kappa)^(2L+1) * 2 (-i eta_k) * v_L * h ]

Everything is real; no `C_L` and no complex Coulomb functions are needed.
Implementation takes `Re[...]` of the complex expression rather than tracking
`(-1)^L` signs by hand, and asserts `|Im| / |Re|` is negligible.

## 4. Behaviour at a bound state

For the separable potential the bound state sits where `1 - lam J_k = 0`, i.e.
`1/lam = J_k`.  There the first term of (**) vanishes and

    K_C(E_B) = H_k(E_B)

finite and smooth.  `K_C` therefore does **not** diverge at a bound state — it
simply passes through the pure-Coulomb value, which is the below-threshold
analogue of `cot d = 0`.  A bound calibration level is thus an ordinary,
well-behaved data point.

## 5. Scope of the continuation

The separable calibration solver evaluates the continued function from its
form factor. A calibration-based extraction can then include application
levels below threshold if the calibration brackets them. The neutral analytic
method can use shallow bound levels without calibration. In both cases the
extracted function and a direct free-space reference are distinct quantities.
The general application solver `tb.solvers.free_K` is documented for positive
energies. See the [bound-state instructions](USER_GUIDE.md#bound-states).

## 6. Calibration strength

The repulsive default calibration has no bound state. Use an attractive
coupling (`lam < 0`) for a bound calibration level. The examples below illustrate
the sensitivity to the range and strength.

Calculated lowest trapped level at omega = 4.79 MeV, L = 0:

| R_cal | lam_cal | lowest level (MeV) |
|---|---|---|
| 1.0 | -3  | -7.34 |
| 1.5 | -3  | -1.57 |
| 3.0 | -10 | -3.02 |

The choice R = 1.5 fm and lam = −3 places a
level just below threshold, which is precisely where `U_corr` is
otherwise least constrained.

## The zero-energy limit

For repulsive point Coulomb define $a=M_R\alpha_c$, $x=ar$,
$z=\sqrt{8x}$, $\nu=2L+1$ and $A=\Gamma(2L+2)/2^{L+1/2}$.
The exact zero-energy radial solutions in the normalization used here are

$$
\phi=A\sqrt{x}\,I_\nu(z), \qquad
\chi=\frac{2}{A}\sqrt{x}\,K_\nu(z).
$$

Here $I_\nu$ and $K_\nu$ are modified Bessel functions. The small-argument
limit gives $\phi\sim x^{L+1}$. Their Wronskian with respect to $r$ is $-a$.
The Coulomb subtraction term tends to zero as $k^2$. These limits determine
the separable reference at zero energy without introducing an energy offset.
For positive energies where the Coulomb barrier factor would underflow, the
calculation cancels that factor analytically before forming the effective-range
function. The phase shift remains defined only at positive energies.
