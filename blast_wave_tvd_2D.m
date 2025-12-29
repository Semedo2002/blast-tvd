%% fvm 2D Euler Blast Wave with tvd
%  Unsplit Finite Volume with MUSCL Van Leer Limiter


clear; clc; close all;

%% INITIALIZATION
fprintf('Initializing 2D Simulation...\n');

% --- Config ---
L = 1.0;
N = 200;
dx = L / N; dy = L / N;
[x, y] = meshgrid(linspace(dx/2, L-dx/2, N), linspace(dx/2, L-dx/2, N));

% --- Physics ---
gamma = 1.4;
CFL = 0.4;
t_final = 2;
time = 0;

% --- ICs ---
r = sqrt((x - 0.5).^2 + (y - 0.5).^2);

% middle circle 
rho = 0.125 * ones(N, N);
p   = 0.1   * ones(N, N);
u   = zeros(N, N);
v   = zeros(N, N);

mask_blast = r < 0.1;
rho(mask_blast) = 1.0;
p(mask_blast)   = 10.0;

E = p./(gamma-1) + 0.5.*rho.*(u.^2 + v.^2);

U1 = rho
U2 = rho .* u;
U3 = rho .* v;
U4 = E;
% --- Viz ---
figure('Name', '2D Blast Wave', 'Color', 'w', 'Position', [100, 100, 700, 600]);
hPlot = imagesc(x(1,:), y(:,1), rho);
axis square;
colorbar;
caxis([0.1 1.0]); 
colormap('jet');
title('Density: t = 0');
xlabel('X'); ylabel('Y');
set(gca, 'YDir', 'normal');
drawnow;

fprintf('Grid: %dx%d. Starting Time Loop...\n', N, N);

%% SOLVER
psi = @(r) (r + abs(r)) ./ (1 + abs(r)); % Van Leer

iter = 0;
while time < t_final
    
    % ---CFL---
    rho = U1; u = U2./rho; v = U3./rho; p = (gamma-1)*(U4 - 0.5*rho.*(u.^2 + v.^2));
    a = sqrt(gamma * max(p, 1e-6) ./ max(rho, 1e-6));
    max_speed = max(max(abs(u) + abs(v) + a));
    dt = CFL * dx / max_speed;
    if time+dt > t_final, dt = t_final - time; end
    
    % ---Flux---
    % X
    [F_flux] = compute_interface_flux(U1, U2, U3, U4, 2, gamma, psi, dx, dt);
    
    % Y
    [G_flux_T] = compute_interface_flux(U1', U3', U2', U4', 1, gamma, psi, dy, dt);
    G_flux = permute(G_flux_T, [2, 1, 3]);

    tmp = G_flux(:,:,2);
    G_flux(:,:,2) = G_flux(:,:,3);
    G_flux(:,:,3) = tmp;

    dF = diff(F_flux, 1, 2) / dx;
    dG = diff(G_flux, 1, 1) / dy;
    
    U1 = U1 - dt * (dF(:,:,1) + dG(:,:,1));
    U2 = U2 - dt * (dF(:,:,2) + dG(:,:,2));
    U3 = U3 - dt * (dF(:,:,3) + dG(:,:,3));
    U4 = U4 - dt * (dF(:,:,4) + dG(:,:,4));
    
    % ---Monitor ---
    time = time + dt;
    iter = iter + 1;
    
    if mod(iter, 20) == 0
        set(hPlot, 'CData', U1);
        title(sprintf('Density | t = %.4f | Iter: %d', time, iter));
        drawnow;
    end
end
fprintf('Done.\n');


%% LOCAL FUNCTIONS

function [Flux_Out] = compute_interface_flux(r, mu, mv, E, dim, g, psi, h, dt)

    rho = r;
    u_n = mu ./ r;
    u_t = mv ./ r;
    p   = (g-1) * (E - 0.5*rho.*(u_n.^2 + u_t.^2));
    w = cat(3, rho, u_n, u_t, p); 
    
    % --- REFLECTIVE BC ---
    w_Left_Ghost = w(:, 1, :);
    w_Left_Ghost(:,:,2) = -w_Left_Ghost(:,:,2); % u_n = -u_n

    w_Right_Ghost = w(:, end, :);
    w_Right_Ghost(:,:,2) = -w_Right_Ghost(:,:,2); % u_n = -u_n

    w_pad = cat(2, w_Left_Ghost, w, w_Right_Ghost);
    % -------------------------------------------
    
    % MUSCL
    dw_L = w_pad(:, 2:end-1, :) - w_pad(:, 1:end-2, :);
    dw_R = w_pad(:, 3:end, :)   - w_pad(:, 2:end-1, :);
    
    eps = 1e-10;
    ratio = dw_L ./ (dw_R + eps);
    limiter = psi(ratio);
    
    delta = 0.5 * limiter .* dw_R;

    w_L = w + delta; 
    w_R = w(:, [2:end, end], :) - delta(:, [2:end, end], :); 
    
    w_R_Wall = w(:, end, :);
    w_R_Wall(:,:,2) = -w_R_Wall(:,:,2);

    w_Right_State_at_Interface = circshift(w - delta, [0, -1]);
    w_Right_State_at_Interface(:,end,:) = w_R_Wall; % reflective BC

    [F_L, s_L] = flux_calc(w_L, g);
    [F_R, s_R] = flux_calc(w_Right_State_at_Interface, g);
    
    s_max = max(s_L, s_R);
    
    U_L = prim2cons(w_L, g);
    U_R = prim2cons(w_Right_State_at_Interface, g);
    
    Flux = 0.5 * (F_L + F_R) - 0.5 * s_max .* (U_R - U_L);

    w_L_Ghost = w(:, 1, :);
    w_L_Ghost(:,:,2) = -w_L_Ghost(:,:,2);
    
    [F_Ghost, s_G] = flux_calc(w_L_Ghost, g);
    [F_First, s_F] = flux_calc(w(:,1,:), g);
    s_wall = max(s_G, s_F);
    U_Ghost = prim2cons(w_L_Ghost, g);
    U_First = prim2cons(w(:,1,:), g);
    
    F_LeftWall = 0.5 * (F_Ghost + F_First) - 0.5 * s_wall .* (U_First - U_Ghost);
    
    Flux_Out = cat(2, F_LeftWall, Flux); 
end

function [F, s_max] = flux_calc(w, g)
    rho = w(:,:,1); u = w(:,:,2); v = w(:,:,3); p = w(:,:,4);
    E_vol = p/(g-1) + 0.5*rho.*(u.^2 + v.^2);

    F = zeros(size(w));
    F(:,:,1) = rho .* u;
    F(:,:,2) = rho .* u.^2 + p;
    F(:,:,3) = rho .* u .* v;
    F(:,:,4) = u .* (E_vol + p);
    
    c = sqrt(g * max(p, 1e-5)./max(rho, 1e-5));
    s_max = abs(u) + c;
end

function U = prim2cons(w, g)
    rho = w(:,:,1); u = w(:,:,2); v = w(:,:,3); p = w(:,:,4);
    U = zeros(size(w));
    U(:,:,1) = rho;
    U(:,:,2) = rho.*u;
    U(:,:,3) = rho.*v;
    U(:,:,4) = p/(g-1) + 0.5*rho.*(u.^2+v.^2);
end