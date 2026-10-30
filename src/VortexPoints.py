# This file is part of the openvort2D project.
#
# Copyright (C) 2024 Emil Varga and superfluid lab, MFF CUNI
#
# openvort2D is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# openvort2D is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with openvort2D. If not, see <https://www.gnu.org/licenses/>.

import numpy as np
from numpy.random import rand, randn

import taichi as ti

kappa = 9.96e-4


@ti.kernel
def update_velocity_ti(xs: ti.types.ndarray(), ys: ti.types.ndarray(), signs: ti.types.ndarray(),
                       vx: ti.types.ndarray(), vy: ti.types.ndarray(), shifts: ti.types.ndarray()):
    N = xs.shape[0]
    S = shifts.shape[0]
    D = ti.cast(shifts[2], float)
    inv_D = 1.0 / D
    k_2pi = ti.cast(kappa / (2.0 * ti.math.pi), float)
    for j in range(N):
        if signs[j] == 0:
            vx[j] = 0.0
            vy[j] = 0.0
            continue
        vx_j = ti.cast(0.0, float)
        vy_j = ti.cast(0.0, float)
        xj = ti.cast(xs[j], float)
        yj = ti.cast(ys[j], float)
        for k in range(N):
            sk = signs[k]
            if sk == 0:
                continue
            fac = k_2pi * ti.cast(sk, float)
            dx0 = xj - ti.cast(xs[k], float)
            dy0 = yj - ti.cast(ys[k], float)
            dx0 -= ti.round(dx0 * inv_D) * D
            dy0 -= ti.round(dy0 * inv_D) * D
            for xshift in range(S):
                sx = ti.cast(shifts[xshift], float)
                for yshift in range(S):
                    sy = ti.cast(shifts[yshift], float)
                    if k == j and sx == 0.0 and sy == 0.0:
                        continue
                    x_jk = dx0 + sx
                    y_jk = dy0 + sy
                    r2_jk = x_jk * x_jk + y_jk * y_jk
                    if r2_jk == 0.0:
                        continue
                    ir2 = fac / r2_jk
                    vx_j -= y_jk * ir2
                    vy_j += x_jk * ir2
        vx[j] = vx_j
        vy[j] = vy_j

@ti.kernel
def update_velocity_walls_ti(xs: ti.types.ndarray(), ys: ti.types.ndarray(), signs: ti.types.ndarray(),
                             vx: ti.types.ndarray(), vy: ti.types.ndarray(), D_in: float):
    N = xs.shape[0]
    D = ti.cast(D_in, float)
    inv_D = 1.0 / D
    k_2pi = ti.cast(kappa / (2.0 * ti.math.pi), float)
    for j in range(N):
        if signs[j] == 0:
            vx[j] = 0.0
            vy[j] = 0.0
            continue
        vx_j = ti.cast(0.0, float)
        vy_j = ti.cast(0.0, float)
        xj = ti.cast(xs[j], float)
        yj = ti.cast(ys[j], float)
        for k in range(N):
            sk = signs[k]
            if sk == 0:
                continue
            fac = k_2pi * ti.cast(sk, float)
            dx0 = xj - ti.cast(xs[k], float)
            dx0 -= ti.round(dx0 * inv_D) * D
            yk = ti.cast(ys[k], float)
            y0 = yj - yk
            y_up = yj - (2.0 * D - yk)
            y_dn = yj + yk
            y0_2 = y0 * y0
            yup_2 = y_up * y_up
            ydn_2 = y_dn * y_dn
            for xshift in ti.static(range(-1, 2)):
                x_jk = dx0 + xshift * D
                x2 = x_jk * x_jk

                # no shift
                if k != j or xshift != 0:
                    r2_jk = x2 + y0_2
                    if r2_jk > 0.0:
                        ir2 = fac / r2_jk
                        vx_j -= y0 * ir2
                        vy_j += x_jk * ir2

                #shift up
                r2_up = x2 + yup_2
                if r2_up > 0.0:
                    ir2_up = fac / r2_up
                    vx_j += y_up * ir2_up
                    vy_j -= x_jk * ir2_up
                
                #shift down
                r2_dn = x2 + ydn_2
                if r2_dn > 0.0:
                    ir2_dn = fac / r2_dn
                    vx_j += y_dn * ir2_dn
                    vy_j -= x_jk * ir2_dn
        vx[j] = vx_j
        vy[j] = vy_j

@ti.kernel
def calculate_velocity_walls_ti(vort_xs: ti.types.ndarray(), vort_ys: ti.types.ndarray(), signs: ti.types.ndarray(),
                                xs: ti.types.ndarray(), ys: ti.types.ndarray(),
                                vx: ti.types.ndarray(), vy: ti.types.ndarray(), D_in: float):
    N = vort_xs.shape[0]
    M = xs.shape[0]
    D = ti.cast(D_in, float)
    inv_D = 1.0 / D
    k_2pi = ti.cast(kappa / (2.0 * ti.math.pi), float)
    for j in range(M):
        vx_j = ti.cast(0.0, float)
        vy_j = ti.cast(0.0, float)
        xj = ti.cast(xs[j], float)
        yj = ti.cast(ys[j], float)
        for k in range(N):
            sk = signs[k]
            if sk == 0:
                continue
            fac = k_2pi * ti.cast(sk, float)
            dx0 = xj - ti.cast(vort_xs[k], float)
            dx0 -= ti.round(dx0 * inv_D) * D
            yk = ti.cast(vort_ys[k], float)
            y0 = yj - yk
            y_up = yj - (2.0 * D - yk)
            y_dn = yj + yk
            y0_2 = y0 * y0
            yup_2 = y_up * y_up
            ydn_2 = y_dn * y_dn
            for xshift in ti.static(range(-1, 2)):
                x_jk = dx0 + xshift * D
                x2 = x_jk * x_jk

                # no shift
                r2_jk = x2 + y0_2
                if r2_jk > 0.0:
                    ir2 = fac / r2_jk
                    vx_j -= y0 * ir2
                    vy_j += x_jk * ir2

                #shift up
                r2_up = x2 + yup_2
                if r2_up > 0.0:
                    ir2_up = fac / r2_up
                    vx_j += y_up * ir2_up
                    vy_j -= x_jk * ir2_up
                
                #shift down
                r2_dn = x2 + ydn_2
                if r2_dn > 0.0:
                    ir2_dn = fac / r2_dn
                    vx_j += y_dn * ir2_dn
                    vy_j -= x_jk * ir2_dn
        vx[j] = vx_j
        vy[j] = vy_j

@ti.kernel
def annihilate_ti(xs: ti.types.ndarray(), ys: ti.types.ndarray(),
                  vx: ti.types.ndarray(), vy: ti.types.ndarray(),
                  signs: ti.types.ndarray(dtype=ti.int64), shifts: ti.types.ndarray(),
                  a0_in: float, dt_in: float, to_annihilate: ti.types.ndarray()) -> int:
    N = xs.shape[0]
    D = ti.cast(shifts[2], float)
    inv_D = 1.0 / D
    a0 = ti.cast(a0_in, float)
    dt = ti.cast(dt_in, float)
    a0_sq = a0 * a0

    for j in range(N):
        to_annihilate[j] = 0

    # ti.loop_config(serialize=True)
    for j in range(N):
        sj = signs[j]
        if sj == 0:
            continue
        xj = ti.cast(xs[j], float)
        yj = ti.cast(ys[j], float)
        vxj = ti.cast(vx[j], float)
        vyj = ti.cast(vy[j], float)
        move_on = False
        for k in range(j+1, N):
            sk = signs[k]
            if sk == 0 or sj == sk:
                continue
            y_jk = ti.cast(ys[k], float) - yj
            y_jk -= ti.round(y_jk * inv_D) * D
            dy_step = (ti.cast(vy[k], float) - vyj) * dt
            if ti.abs(y_jk) > a0 + ti.abs(dy_step):
                continue
            x_jk = ti.cast(xs[k], float) - xj
            x_jk -= ti.round(x_jk * inv_D) * D
            dx_step = (ti.cast(vx[k], float) - vxj) * dt
            if ti.abs(x_jk) > a0 + ti.abs(dx_step):
                continue
            d2 = dx_step * dx_step + dy_step * dy_step
            tau = ti.cast(0.0, float)
            if d2 > 0.0:
                tau = ti.math.clamp((x_jk * dx_step + y_jk * dy_step) / d2, 0.0, 1.0)
            r2_min = (x_jk - tau * dx_step)**2 + (y_jk - tau * dy_step)**2
            if r2_min < a0_sq:
                ti.atomic_add(to_annihilate[j], 1)
                ti.atomic_add(to_annihilate[k], 1)
                move_on = True
                break
        if move_on:
            continue
    
    OK = True
    for j in range(N):
        if to_annihilate[j] > 1:
            OK = False

    if OK:
        for j in range(N):
            if to_annihilate[j] > 0:
                signs[j] = 0
    else:
        ti.loop_config(serialize=True)
        for j in range(N):
            sj = signs[j]
            if sj == 0 or to_annihilate[j] == 0:
                continue
            xj = ti.cast(xs[j], float)
            yj = ti.cast(ys[j], float)
            vxj = ti.cast(vx[j], float)
            vyj = ti.cast(vy[j], float)
            move_on = False
            for k in range(N):
                if k == j:
                    continue
                sk = signs[k]
                if sk == 0 or sj == sk:
                    continue
                y_jk = ti.cast(ys[k], float) - yj
                y_jk -= ti.round(y_jk * inv_D) * D
                dy_step = (ti.cast(vy[k], float) - vyj) * dt
                if ti.abs(y_jk) > a0 + ti.abs(dy_step):
                    continue
                x_jk = ti.cast(xs[k], float) - xj
                x_jk -= ti.round(x_jk * inv_D) * D
                dx_step = (ti.cast(vx[k], float) - vxj) * dt
                if ti.abs(x_jk) > a0 + ti.abs(dx_step):
                    continue
                d2 = dx_step * dx_step + dy_step * dy_step
                tau = ti.cast(0.0, float)
                if d2 > 0.0:
                    tau = ti.math.clamp((x_jk * dx_step + y_jk * dy_step) / d2, 0.0, 1.0)
                r2_min = (x_jk - tau * dx_step)**2 + (y_jk - tau * dy_step)**2
                if r2_min < a0_sq:
                    signs[j] = 0
                    signs[k] = 0
                    move_on = True
                    break
            if move_on:
                continue
    return OK

@ti.kernel
def annihilate_walls_ti(xs: ti.types.ndarray(), ys: ti.types.ndarray(),
                        vx: ti.types.ndarray(), vy: ti.types.ndarray(),
                        signs: ti.types.ndarray(dtype=ti.int64), shifts: ti.types.ndarray(),
                        a0_in: float, dt_in: float, to_annihilate: ti.types.ndarray()) -> int:
    N = xs.shape[0]
    D = ti.cast(shifts[2], float)
    inv_D = 1.0 / D
    a0 = ti.cast(a0_in, float)
    dt = ti.cast(dt_in, float)
    a0_sq = a0 * a0

    for j in range(N):
        to_annihilate[j] = 0

    for j in range(N):
        sj = signs[j]
        if sj == 0:
            continue
        xj = ti.cast(xs[j], float)
        yj = ti.cast(ys[j], float)
        vxj = ti.cast(vx[j], float)
        vyj = ti.cast(vy[j], float)
        move_on = False
        for k in range(j+1, N):
            sk = signs[k]
            if sk == 0 or sj == sk:
                continue
            y_jk = ti.cast(ys[k], float) - yj
            dy_step = (ti.cast(vy[k], float) - vyj) * dt
            if ti.abs(y_jk) > a0 + ti.abs(dy_step):
                continue
            x_jk = ti.cast(xs[k], float) - xj
            x_jk -= ti.round(x_jk * inv_D) * D
            dx_step = (ti.cast(vx[k], float) - vxj) * dt
            if ti.abs(x_jk) > a0 + ti.abs(dx_step):
                continue
            d2 = dx_step * dx_step + dy_step * dy_step
            tau = ti.cast(0.0, float)
            if d2 > 0.0:
                tau = ti.math.clamp((x_jk * dx_step + y_jk * dy_step) / d2, 0.0, 1.0)
            r2_min = (x_jk - tau * dx_step)**2 + (y_jk - tau * dy_step)**2
            if r2_min < a0_sq:
                ti.atomic_add(to_annihilate[j], 1)
                ti.atomic_add(to_annihilate[k], 1)
                move_on = True
                break
        if move_on:
            continue
    
    OK = True
    for j in range(N):
        if to_annihilate[j] > 1:
            OK = False

    if OK:
        for j in range(N):
            if to_annihilate[j] > 0:
                signs[j] = 0
    else:
        ti.loop_config(serialize=True)
        for j in range(N):
            sj = signs[j]
            if sj == 0 or to_annihilate[j] == 0:
                continue
            xj = ti.cast(xs[j], float)
            yj = ti.cast(ys[j], float)
            vxj = ti.cast(vx[j], float)
            vyj = ti.cast(vy[j], float)
            move_on = False
            for k in range(N):
                if k == j:
                    continue
                sk = signs[k]
                if sk == 0 or sj == sk:
                    continue
                y_jk = ti.cast(ys[k], float) - yj
                dy_step = (ti.cast(vy[k], float) - vyj) * dt
                if ti.abs(y_jk) > a0 + ti.abs(dy_step):
                    continue
                x_jk = ti.cast(xs[k], float) - xj
                x_jk -= ti.round(x_jk * inv_D) * D
                dx_step = (ti.cast(vx[k], float) - vxj) * dt
                if ti.abs(x_jk) > a0 + ti.abs(dx_step):
                    continue
                d2 = dx_step * dx_step + dy_step * dy_step
                tau = ti.cast(0.0, float)
                if d2 > 0.0:
                    tau = ti.math.clamp((x_jk * dx_step + y_jk * dy_step) / d2, 0.0, 1.0)
                r2_min = (x_jk - tau * dx_step)**2 + (y_jk - tau * dy_step)**2
                if r2_min < a0_sq:
                    signs[j] = 0
                    signs[k] = 0
                    move_on = True
                    break
            if move_on:
                continue
    
    #now annihilate on walls
    for k in range(N):
        if signs[k] == 0:
            continue
        yk = ti.cast(ys[k], float)
        if yk < a0 or D - yk < a0:
            signs[k] = 0
    return OK
        

class VortexPoints:
    def __init__(self, N:int|None=None, D:float=1, a0:float=1e-5,
                 polarization:float=0, polarization_type:str='none',
                 walls:bool=False, vpin:float=0, pin_type='threshold',
                 probe_type:str = 'uniform', probe_v:float=0, probe_v_freq:float=0,
                 probe_grid=None, probe_grid_v=0,
                 gridx=None, gridy=None, grid_div=None):
        self.walls = walls
        self.a0 = a0 # annihilation distance, in cm
        self.N = N
        self.D = D
        self.xs = np.zeros(N)
        self.ys = np.zeros(N)
        self.xs += rand(N)*D
        self.ys += rand(N)*D
        self.vx = np.zeros_like(self.xs)
        self.vy = np.zeros_like(self.ys)
        self.signs = np.zeros(N, dtype=int)
        n_half = int(N // 2)
        self.signs[:n_half] = 1
        self.signs[n_half:2*n_half] = -1
        self.vpin = vpin
        self.pin_type = pin_type

        self.probe_type = probe_type
        self.probe_v = probe_v
        self.probe_v_freq = probe_v_freq
        self.probe_grid = probe_grid
        self.probe_grid_v = probe_grid_v

        match probe_type:
            case 'uniform':
                self._probe_v = self.uniform_probe_v
            case 'grid':
                self._probe_v = self.grid_probe_v
            case 'combined':
                self._probe_v = self.combined_probe_v
            case _:
                raise ValueError(f"Unknown probe type {probe_type}")

        match polarization_type:
            case 'none':
                pass
            case 'jet':
                print(f"initializing polarized {polarization_type}, {polarization}")
                npos = int(0.5*polarization*N)
                nneg = npos
                nrest_half = int((N - npos - nneg) // 2)
                self.xs[:npos] = (rand(npos) + 1)*D/2
                self.signs[:npos] = +1
                self.xs[npos:(npos+nneg)] = rand(nneg)*D/2
                self.signs[npos:(npos+nneg)] = -1
                self.signs[(npos+nneg):(npos+nneg+nrest_half)] = +1
                self.signs[(npos+nneg+nrest_half):(npos+nneg+2*nrest_half)] = -1
                self.signs[(npos+nneg+2*nrest_half):] = 0
            case 'dipole':
                print("initializing dipole")
                n2 = int(N*polarization) // 2
                N_dipole = 2 * n2
                n_rand_half = int((N - N_dipole) // 2)

                #the polarized part
                x0 = D*np.sqrt(2)/3/2
                self.xs[:n2] = D/2 - x0 + randn(n2)*D/10
                self.ys[:n2] = D/2 - x0 + randn(n2)*D/10
                self.signs[:n2] = 1
                self.xs[n2:N_dipole] = D/2 + x0 + randn(n2)*D/10
                self.ys[n2:N_dipole] = D/2 + x0 + randn(n2)*D/10
                self.signs[n2:N_dipole] = -1

                #the random part, positions are already random
                self.signs[N_dipole:(N_dipole + n_rand_half)] = +1
                self.signs[(N_dipole + n_rand_half):(N_dipole + 2*n_rand_half)] = -1
                self.signs[(N_dipole + 2*n_rand_half):] = 0

                self.coerce()
                self.trim()
            case 'grid':
                n_bunch = int(N // (gridx * gridy))
                sigma_x = D/gridx
                sigma_y = D/gridy
                n = 0
                for j in range(gridy):
                    sign = 1 - 2*int(j % 2)
                    for k in range(gridx):
                        cy = (j + 0.5)*sigma_y
                        cx = (k + 0.5)*sigma_x
                        self.xs[n:(n+n_bunch)] = cx + randn(n_bunch)*sigma_x/grid_div
                        self.ys[n:(n+n_bunch)] = cy + randn(n_bunch)*sigma_y/grid_div
                        self.signs[n:(n+n_bunch)] = sign
                        sign *= -1
                        n += n_bunch
                self.signs[n:] = 0
                self.coerce()
                self.trim()
            case 'pairs':
                sigma = D/grid_div
                npos = int(N // 2)
                nneg = npos
                self.xs[:npos] = rand(npos)*D
                self.xs[npos:(2*npos)] = self.xs[:npos] + randn(nneg)*sigma
                self.ys[:npos] = rand(npos)*D
                self.ys[npos:(2*npos)] = self.ys[:npos] + randn(nneg)*sigma
                self.signs[:npos] = +1
                self.signs[npos:(2*npos)] = -1
                self.signs[(2*npos):] = 0
                self.coerce()
                self.trim()
            case _:
                raise ValueError("Unknown polarization type.")
        self.shifts = np.array([-D, 0, D])
        self.to_annihilate = np.zeros(N, dtype=int)
        self.t = 0
        self.step_n = 0
        self.last_dt = 0.0
        self.omega = 0
        self.A = 0
        self.coerce()
        self.annihilate()
    
    def uniform_probe_v(self):
        probe_vx = self.probe_v*np.cos(2*np.pi*self.probe_v_freq*self.t)
        return np.repeat(probe_vx, len(self.vx)), np.zeros_like(self.vy)
    
    def grid_probe_v(self):
        amplitude = self.probe_grid_v*np.cos(2*np.pi*self.probe_v_freq*self.t)
        n, k = self.probe_grid
        spatial_x = k*np.sin(np.pi/self.D*n*self.xs)*np.cos(np.pi/self.D*k*self.ys)
        spatial_y = -n*np.cos(np.pi/self.D*n*self.xs)*np.sin(np.pi/self.D*k*self.ys)
        return amplitude*spatial_x, amplitude*spatial_y
    
    def combined_probe_v(self):
        vxu, vyu = self.uniform_probe_v()
        vxg, vyg = self.grid_probe_v()
        return vxu+vxg, vyu+vyg

    def plot(self, ax):
        ixp = self.signs > 0
        ixn = self.signs < 0
        ax.scatter(self.xs[ixp], self.ys[ixp], color='r')
        ax.scatter(self.xs[ixn], self.ys[ixn], color='b')
    
    def update_velocity(self):
        if self.walls:
            update_velocity_walls_ti(self.xs, self.ys, self.signs, self.vx, self.vy, self.D)
        else:
            update_velocity_ti(self.xs, self.ys, self.signs, self.vx, self.vy, self.shifts)
        
        probe_vx, probe_vy = self._probe_v()
        active = self.signs != 0
        self.vx = np.where(active, self.vx + probe_vx, 0.0)
        self.vy = np.where(active, self.vy + probe_vy, 0.0)
    
    def dissipation(self, alpha=0.1, alphap=0):
        if self.pin_type == 'none' or self.vpin <= 0:
            if self.pin_type not in ('threshold', 'drag', 'none'):
                raise ValueError(f"Unknown pin type, {self.pin_type}.")
            mf_vx = self.vx + alpha*self.vy*self.signs - alphap*self.vx
            mf_vy = self.vy - alpha*self.vx*self.signs - alphap*self.vy
            self.vx = mf_vx
            self.vy = mf_vy
            return

        v2 = self.vx**2 + self.vy**2
        inv_beta2 = v2/self.vpin**2
        depinned = inv_beta2 > 1
        if self.pin_type == 'threshold':
            mf_vx = np.where(depinned, self.vx + alpha*self.vy*self.signs - alphap*self.vx, 0)
            mf_vy = np.where(depinned, self.vy - alpha*self.vx*self.signs - alphap*self.vy, 0)
        elif self.pin_type == 'drag':
            # x = 1/Gamma
            x = np.sqrt(np.where(depinned, inv_beta2 - 1, 0))
            denom = alpha**2 + 2*alpha*x + alphap**2 - 2*alphap + x**2 + 1
            alpha_hat = x*(alpha**2 + alpha*x + alphap**2 - 2*alphap + 1) / denom
            alphap_hat = (alpha**2 + 2*alpha*x + alphap**2 + alphap*x**2 - 2*alphap + 1) / denom
            mf_vx = np.where(depinned, self.vx + alpha_hat*self.vy*self.signs - alphap_hat*self.vx, 0)
            mf_vy = np.where(depinned, self.vy - alpha_hat*self.vx*self.signs - alphap_hat*self.vy, 0)
        else:
            raise ValueError(f"Unknown pin type, {self.pin_type}.")

        self.vx = mf_vx
        self.vy = mf_vy
    
    def annihilate(self):
        dt = getattr(self, 'last_dt', 0.0)
        if len(self.to_annihilate) != len(self.xs):
            self.to_annihilate = np.zeros(len(self.xs), dtype=int)
        if self.walls:
            annihilate_walls_ti(self.xs, self.ys, self.vx, self.vy, self.signs, self.shifts, self.a0, dt, self.to_annihilate)
        else:
            annihilate_ti(self.xs, self.ys, self.vx, self.vy, self.signs, self.shifts, self.a0, dt, self.to_annihilate)
        self.last_dt = 0.0
    
    def inject(self, npairs):
        stepping = self.D/(2*npairs)
        posy = np.linspace(0, self.D-stepping, npairs) + np.random.randn(npairs)*self.D/100
        negy = np.linspace(stepping, self.D, npairs) + np.random.randn(npairs)*self.D/100
        if self.walls:
            posy = np.clip(posy, self.a0, self.D - self.a0)
            negy = np.clip(negy, self.a0, self.D - self.a0)
        else:
            posy = np.mod(posy, self.D)
            negy = np.mod(negy, self.D)

        free = np.sum(self.signs == 0)
        if free >= 2*npairs:
            ixfree = np.where(self.signs == 0)[0]
            self.ys[ixfree[:npairs]] = posy
            self.ys[ixfree[npairs:(2*npairs)]] = negy
            self.xs[ixfree[:(2*npairs)]] = self.D/2
            self.vx[ixfree[:(2*npairs)]] = 0
            self.vy[ixfree[:(2*npairs)]] = 0
            self.signs[ixfree[:npairs]] = 1
            self.signs[ixfree[npairs:(2*npairs)]] = -1
            return
        
        #otherwise we need to expand the arrays
        self.xs = np.append(self.xs, np.zeros(len(posy) + len(negy)) + self.D/2)
        self.ys = np.append(self.ys, posy)
        self.ys = np.append(self.ys, negy)
        
        self.vx = np.append(self.vx, np.zeros(len(posy) + len(negy)))
        self.vy = np.append(self.vy, np.zeros(len(posy) + len(negy)))

        self.signs = np.append(self.signs, np.ones_like(posy, dtype=int))
        self.signs = np.append(self.signs, -np.ones_like(negy, dtype=int))

        self.N += 2*npairs
        self.to_annihilate = np.zeros(self.N, dtype=int)

    def step(self, dt):
        self.xs += self.vx*dt
        self.ys += self.vy*dt
        self.t += dt
        self.last_dt = dt
        self.step_n += 1
        if self.step_n % 100 == 0:
            self.cleanup()
    
    def coerce(self):
        """
        Adjusts the coordinates of points to ensure they remain within the bounds [0, D) for both x and y axes.
        This method iterates over all points and, if any coordinate (x or y) falls outside the interval [0, D),
        it wraps the coordinate around by adding or subtracting D as necessary. The process repeats until all
        coordinates are within bounds.
        Attributes used:
            self.xs (list or array): The x-coordinates of the points.
            self.ys (list or array): The y-coordinates of the points.
            self.N (int): The number of points.
            self.D (float): Simulation domain size
        """
        # This function ensures all point coordinates are wrapped into the [0, D) interval, 
        # simulating periodic boundaries (like a torus).

        self.xs = np.mod(self.xs, self.D)
        if not self.walls:
            self.ys = np.mod(self.ys, self.D)
    
    def cleanup(self):
        """
        Removes points that are not active (i.e., have zero vorticity).
        """
        ix_nonzero = abs(self.signs) > 0
        self.xs = self.xs[ix_nonzero]
        self.ys = self.ys[ix_nonzero]
        self.vx = self.vx[ix_nonzero]
        self.vy = self.vy[ix_nonzero]
        self.signs = self.signs[ix_nonzero]
        self.N = len(self.xs)
        self.to_annihilate = np.zeros(self.N, dtype=int)
    
    def trim(self):
        """
        Trims the points, which the random initial condition placed outside of the simulation domain.
        """
        self.xs = np.mod(self.xs, self.D)
        if self.walls:
            out_of_bounds = (self.ys > self.D) | (self.ys < 0)
            self.signs[out_of_bounds] = 0
        else:
            self.ys = np.mod(self.ys, self.D)
    
    def check(self):
        if not self.walls:
            v = int(self.signs.sum())
            if abs(v) > 0:
                raise RuntimeError("nonzero vorticity")
